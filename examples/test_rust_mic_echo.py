import unittest
from asyncio import Event
from types import SimpleNamespace

import grpc
from rust_mic_echo import RATE, SILENCE, Audio, Echo, Playback, echo_messages, run_conversation, wire

from vox.grpc.vox_pb2_grpc import (
    ConversationServiceServicer,
    ConversationServiceStub,
    add_ConversationServiceServicer_to_server,
)


class PlaybackTest(unittest.TestCase):
    def setUp(self):
        self.playback = Playback()
        self.playback.start("reply")
        self.pcm = b"\x01\x00" * (len(SILENCE) // 2)
        self.playback.append(wire.ConversationAudioDelta(response_id="reply", sample_rate=RATE, audio=self.pcm))
        self.suspend = wire.ConversationAudioSuspend(response_id="reply", candidate_id=9)
        self.output = bytearray(len(SILENCE))

    def test_suspend_silences_without_draining_and_requires_a_matching_resume(self):
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm)
        self.playback.append(wire.ConversationAudioDelta(response_id="reply", sample_rate=RATE, audio=self.pcm))
        self.playback.suspend(self.suspend, 12.5)
        self.assertEqual(self.playback.render(self.output), 12.5)
        self.assertEqual(self.output, SILENCE)
        self.playback.resume(wire.ConversationAudioResume(response_id="reply", candidate_id=8))
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, SILENCE)
        self.playback.resume(wire.ConversationAudioResume(response_id="reply", candidate_id=9))
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm)

    def test_suspend_before_playout_does_not_report_a_transition_to_silence(self):
        self.playback.suspend(self.suspend, 12.5)
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, SILENCE)

    def test_suspend_then_clear_between_device_callbacks_still_reports_quiet(self):
        self.playback.render(self.output)
        self.playback.suspend(self.suspend, 12.5)
        self.playback.clear("reply")
        self.assertEqual(self.playback.render(self.output), 12.5)
        self.assertEqual(self.output, SILENCE)
        self.assertIsNone(self.playback.render(self.output))

    def test_clear_discards_old_audio_even_after_late_resume_or_delta(self):
        self.playback.suspend(self.suspend, 12.5)
        self.playback.clear("reply")
        self.playback.resume(wire.ConversationAudioResume(response_id="reply", candidate_id=9))
        self.playback.append(wire.ConversationAudioDelta(response_id="reply", sample_rate=RATE, audio=self.pcm))
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)

    def test_short_pcm_is_joined_and_padded_in_one_device_frame(self):
        self.playback.render(self.output)
        for size in (8, 24):
            self.playback.append(
                wire.ConversationAudioDelta(response_id="reply", sample_rate=RATE, audio=self.pcm[:size])
            )
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm[:32] + SILENCE[32:])

    def test_replacement_does_not_inherit_the_old_hold(self):
        self.playback.suspend(self.suspend, 12.5)
        self.playback.start("next")
        self.playback.clear("reply")
        self.playback.append(wire.ConversationAudioDelta(response_id="next", sample_rate=RATE, audio=self.pcm))
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, self.pcm)


class EchoFixture(ConversationServiceServicer):
    def __init__(self, reject_first=False, clear_first=False):
        self.started = Event()
        self.echo = []
        self.reject_first = reject_first
        self.clear_first = clear_first
        self.rejected = None

    async def Converse(self, request_iterator, context):
        async for message in request_iterator:
            match message.WhichOneof("msg"):
                case "session_update":
                    yield wire.ConverseServerMessage(session_created=wire.ConversationSessionCreated())
                case "audio_append" if not self.started.is_set():
                    self.started.set()
                    yield wire.ConverseServerMessage(
                        transcript_delta=wire.ConversationTranscriptDelta(delta="not the final")
                    )
                    yield wire.ConverseServerMessage(
                        transcript_done=wire.ConversationTranscriptDone(transcript="Correct.")
                    )
                case "response_start":
                    self.echo.append(message)
                    generation = message.response_start.generation_id
                    if self.reject_first and self.rejected is None:
                        self.rejected = generation
                        yield wire.ConverseServerMessage(
                            error=wire.ConversationError(
                                code="response_rejected_user_speech", recoverable=True, generation_id=generation
                            )
                        )
                        yield wire.ConverseServerMessage(
                            transcript_done=wire.ConversationTranscriptDone(transcript="Tuesday.")
                        )
                    else:
                        yield wire.ConverseServerMessage(
                            response_created=wire.ConversationResponseCreated(
                                response_id="reply", generation_id=generation
                            )
                        )
                        if self.clear_first and self.rejected is None:
                            self.rejected = generation
                            yield wire.ConverseServerMessage(
                                audio_clear=wire.ConversationAudioClear(
                                    response_id="reply", generation_id=generation, reason="interrupted"
                                )
                            )
                            yield wire.ConverseServerMessage(
                                error=wire.ConversationError(
                                    code="response_stale_generation", recoverable=True, generation_id=generation
                                )
                            )
                            yield wire.ConverseServerMessage(
                                transcript_done=wire.ConversationTranscriptDone(transcript="Tuesday.")
                            )
                case "response_delta" | "response_commit":
                    self.echo.append(message)
                    if message.WhichOneof("msg") == "response_commit":
                        return


class ReplayClientTest(unittest.IsolatedAsyncioTestCase):
    async def run_echo_fixture(self, fixture):
        import asyncio

        server = grpc.aio.server()
        add_ConversationServiceServicer_to_server(fixture, server)
        port = server.add_insecure_port("127.0.0.1:0")
        await server.start()
        captions = []
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                call = ConversationServiceStub(channel).Converse(timeout=3)
                update = wire.ConversationSessionUpdate(sample_rate=RATE)
                await call.write(wire.ConverseClientMessage(session_update=update))
                self.assertEqual((await call.read()).WhichOneof("msg"), "session_created")
                audio = Audio(asyncio.get_running_loop(), captions.append)
                audio.frames.put_nowait(SILENCE)
                with self.assertRaisesRegex(RuntimeError, "closed the conversation"):
                    await run_conversation(call, audio, SimpleNamespace(active=True), False)
        finally:
            await server.stop(0)
        return captions

    async def test_only_final_text_is_echoed_on_the_bidirectional_stream(self):
        fixture = EchoFixture()
        captions = await self.run_echo_fixture(fixture)
        self.assertEqual(captions, ["Correct."])
        commands = fixture.echo
        self.assertEqual(
            [msg.WhichOneof("msg") for msg in commands], ["response_start", "response_delta", "response_commit"]
        )
        self.assertEqual(commands[1].response_delta.delta, "Correct.")
        self.assertEqual(commands[0].response_start.generation_id, commands[2].response_commit.generation_id)

    async def test_rejected_echo_does_not_send_text_and_next_turn_can_echo(self):
        fixture = EchoFixture(reject_first=True)
        captions = await self.run_echo_fixture(fixture)
        self.assertIn("Tuesday.", captions)
        self.assertEqual(
            [msg.WhichOneof("msg") for msg in fixture.echo],
            ["response_start", "response_start", "response_delta", "response_commit"],
        )
        self.assertNotEqual(fixture.echo[2].response_delta.generation_id, fixture.rejected)
        self.assertEqual(fixture.echo[2].response_delta.delta, "Tuesday.")

    async def test_stale_write_after_matching_audio_clear_does_not_end_the_call(self):
        fixture = EchoFixture(clear_first=True)
        self.assertIn("Tuesday.", await self.run_echo_fixture(fixture))
        self.assertEqual(fixture.echo[-2].response_delta.delta, "Tuesday.")

    def test_long_reply_streams_the_echo_before_the_test_passage(self):
        echo = Echo(text="Correct.", generation="reply", deadline=0)
        commands = list(echo_messages(echo, long_reply=True))
        self.assertEqual(commands[0].response_delta.delta, "Correct.")
        self.assertIn("Start talking", commands[1].response_delta.delta)


if __name__ == "__main__":
    unittest.main()
