import unittest
from asyncio import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import grpc
from rust_mic_echo import RATE, SILENCE, Audio, Echo, EchoQueue, Playback, echo_messages, run_conversation, wire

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
        self.add_audio()
        self.suspend = wire.ConversationAudioSuspend(response_id="reply", candidate_id=9)
        self.output = bytearray(len(SILENCE))

    def add_audio(self, *, response="reply", pcm=None):
        return self.playback.append(wire.ConversationAudioDelta(
            response_id=response, sample_rate=RATE, audio=self.pcm if pcm is None else pcm
        ))

    def begin_playback(self):
        self.add_audio()
        self.add_audio()
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm)

    def test_suspend_silences_without_draining_and_requires_a_matching_resume(self):
        self.begin_playback()
        self.playback.suspend(self.suspend, 12.5)
        self.assertEqual(self.playback.render(self.output).quiet_from, 12.5)
        self.assertEqual(self.output, SILENCE)
        self.playback.resume(wire.ConversationAudioResume(response_id="reply", candidate_id=8))
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, SILENCE)
        self.playback.resume(wire.ConversationAudioResume(response_id="reply", candidate_id=9))
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm)

    def test_jitter_does_not_start_playback_until_audio_can_be_played_continuously(self):
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)
        for _ in range(2):
            self.add_audio()
        for _ in range(3):
            self.playback.render(self.output)
            self.assertEqual(self.output, self.pcm)

    def test_tunnel_packet_burst_fits_without_losing_audio(self):
        self.playback = Playback(prefill_ms=120)
        self.playback.start("reply")
        for _ in range(5):
            self.assertEqual(self.add_audio(), 0)
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)
        for _ in range(6):
            self.assertEqual(self.add_audio(), 0)
        self.playback.finish("reply")
        for _ in range(11):
            self.playback.render(self.output)
            self.assertEqual(self.output, self.pcm)
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)

    def test_sustained_overrun_skips_only_the_oldest_audio_and_keeps_playing(self):
        newer = b"\x02\x00" * (len(self.pcm) // 2)
        for _ in range(5):
            self.assertEqual(self.add_audio(), 0)
        for _ in range(10):
            self.assertEqual(self.add_audio(pcm=newer), 0)
        self.assertEqual(self.add_audio(pcm=newer), len(self.pcm) // 2)
        self.playback.finish("reply")
        for expected in [self.pcm] * 5 + [newer] * 11:
            self.playback.render(self.output)
            self.assertEqual(self.output, expected)
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)

    def test_short_reply_drains_once_the_server_marks_it_done(self):
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)
        self.playback.finish("reply")
        self.assertTrue(self.playback.draining_finished_reply())
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm)
        self.assertFalse(self.playback.draining_finished_reply())
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)

    def test_underrun_reports_once_and_refills_without_dropping_samples(self):
        self.begin_playback()
        self.playback.render(self.output)
        self.playback.render(self.output)
        self.add_audio(pcm=self.pcm[:16])
        self.assertTrue(self.playback.render(self.output).underrun)
        self.assertEqual(self.output, SILENCE)
        self.add_audio()
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, SILENCE)
        self.add_audio(pcm=b"\x02\x00" * len(self.pcm))
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm)
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm[:16] + b"\x02\x00" * ((len(self.pcm) - 16) // 2))

    def test_suspend_before_playout_does_not_report_a_transition_to_silence(self):
        self.playback.suspend(self.suspend, 12.5)
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, SILENCE)

    def test_suspend_then_clear_between_device_callbacks_still_reports_quiet(self):
        self.begin_playback()
        self.playback.suspend(self.suspend, 12.5)
        self.playback.clear("reply")
        self.assertEqual(self.playback.render(self.output).quiet_from, 12.5)
        self.assertEqual(self.output, SILENCE)
        self.assertIsNone(self.playback.render(self.output))

    def test_clear_discards_old_audio_even_after_late_resume_or_delta(self):
        self.playback.suspend(self.suspend, 12.5)
        self.playback.clear("reply")
        self.playback.resume(wire.ConversationAudioResume(response_id="reply", candidate_id=9))
        self.add_audio()
        self.playback.render(self.output)
        self.assertEqual(self.output, SILENCE)

    def test_short_pcm_is_joined_and_padded_in_one_device_frame(self):
        self.playback.start("reply")
        for size in (8, 24):
            self.add_audio(pcm=self.pcm[:size])
        self.playback.finish("reply")
        self.playback.render(self.output)
        self.assertEqual(self.output, self.pcm[:32] + SILENCE[32:])

    def test_replacement_does_not_inherit_the_old_hold(self):
        self.playback.suspend(self.suspend, 12.5)
        self.playback.start("next")
        self.playback.clear("reply")
        self.add_audio(response="next")
        self.playback.finish("reply")
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, SILENCE)
        self.playback.finish("next")
        self.assertIsNone(self.playback.render(self.output))
        self.assertEqual(self.output, self.pcm)

    def test_device_render_can_cross_network_frame_boundaries(self):
        self.add_audio(pcm=self.pcm * 2)
        size = len(self.pcm) + 32
        output = bytearray(size)
        self.playback.render(memoryview(output))
        self.assertEqual(output, (self.pcm * 2)[:size])


class AudioTest(unittest.TestCase):
    def test_device_capture_sends_20_ms_frames_across_callback_boundaries(self):
        audio = Audio(None)
        pcm = b"\x01\x00" * (len(SILENCE) // 2)
        audio.capture(pcm[:32], 12.5)
        self.assertTrue(audio.frames.empty())
        audio.capture(pcm[32:] + SILENCE, 12.6)
        self.assertEqual(audio.capture_time(20), 12.52)
        self.assertEqual(audio.frames.get_nowait(), pcm)
        self.assertEqual(audio.frames.get_nowait(), SILENCE)


class EchoFixture(ConversationServiceServicer):
    def __init__(
        self, reject_first=False, clear_first=False, finish_first=False, rejection_code=None, reject_delta=False,
        effective_output=None,
    ):
        self.started = Event()
        self.echo = []
        self.reject_first = reject_first
        self.clear_first = clear_first
        self.finish_first = finish_first
        self.finished = Event()
        self.rejected = None
        self.rejection_code = rejection_code or "response_rejected_user_speech"
        self.reject_delta = reject_delta
        self.effective_output = effective_output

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
                                code=self.rejection_code, recoverable=True, generation_id=generation
                            )
                        )
                        yield wire.ConverseServerMessage(
                            transcript_done=wire.ConversationTranscriptDone(transcript="Tuesday.")
                        )
                    else:
                        yield wire.ConverseServerMessage(
                            response_created=wire.ConversationResponseCreated(
                                response_id="reply", generation_id=generation, output=self.effective_output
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
                    if self.reject_delta and self.rejected is None and message.HasField("response_delta"):
                        self.rejected = message.response_delta.generation_id
                        yield wire.ConverseServerMessage(
                            error=wire.ConversationError(
                                code="command_invalid", message="response input is busy or closed",
                                recoverable=True, generation_id=self.rejected,
                            )
                        )
                        continue
                    if message.WhichOneof("msg") == "response_commit":
                        if self.reject_delta and message.response_commit.generation_id == self.rejected:
                            continue
                        if self.finish_first and not self.finished.is_set():
                            yield wire.ConverseServerMessage(audio_delta=wire.ConversationAudioDelta(
                                response_id="reply", sample_rate=RATE, audio=b"\x01\x00" * (len(SILENCE) // 2)
                            ))
                            yield wire.ConverseServerMessage(response_done=wire.ConversationResponseDone(
                                response_id="reply", generation_id=message.response_commit.generation_id
                            ))
                            yield wire.ConverseServerMessage(transcript_done=wire.ConversationTranscriptDone(
                                transcript="Tuesday."
                            ))
                            self.finished.set()
                            continue
                        return
                case "response_cancel" if self.reject_delta:
                    self.echo.append(message)
                    yield wire.ConverseServerMessage(
                        audio_clear=wire.ConversationAudioClear(
                            response_id="reply", generation_id=message.response_cancel.generation_id
                        )
                    )
                    yield wire.ConverseServerMessage(
                        transcript_done=wire.ConversationTranscriptDone(transcript="Tuesday.")
                    )


class ReplayClientTest(unittest.IsolatedAsyncioTestCase):
    async def test_chatterbox_requests_and_verifies_the_configured_voice(self):
        output = wire.ConversationResponseOutput(model="chatterbox-tts-turbo:0.1.7", voice="configured")
        fixture = EchoFixture(effective_output=output)
        captions = await self.run_echo_fixture(fixture, tts="chatterbox")
        self.assertEqual(fixture.echo[0].response_start.output, output)
        self.assertIn("Vox TTS: chatterbox-tts-turbo:0.1.7 (configured).", captions)

    async def test_chatterbox_never_accepts_an_acknowledged_kokoro_fallback(self):
        output = wire.ConversationResponseOutput(model="kokoro-tts:v1.0", voice="af_heart")
        fixture = EchoFixture(effective_output=output)
        await self.run_echo_fixture(
            fixture, tts="chatterbox", expected_error="Vox did not select the requested Chatterbox voice"
        )
        self.assertEqual([item.WhichOneof("msg") for item in fixture.echo], ["response_start"])

    async def agent_reply_after_rejection(self, fixture):
        observed = []

        async def stream(messages):
            observed.append(tuple(message["content"] for message in messages))
            yield "The reply."

        model = SimpleNamespace(stream=stream, close=AsyncMock())
        with patch("rust_mic_agent.LiteLLM", return_value=model):
            captions = await self.run_echo_fixture(fixture, agent_key="synthetic-key")
        self.assertEqual(observed, [("Correct.",), ("Correct.", "Tuesday.")])
        self.assertEqual(fixture.echo[-2].response_delta.delta, "The reply.")
        return captions

    async def test_agent_recovers_from_response_scoped_tts_failure(self):
        fixture = EchoFixture(reject_first=True, rejection_code="response_failed")
        captions = await self.agent_reply_after_rejection(fixture)
        self.assertIn("Reply skipped: response_failed.", captions)

    async def test_agent_cancels_rejected_text_without_ending_the_call(self):
        fixture = EchoFixture(reject_delta=True)
        captions = await self.agent_reply_after_rejection(fixture)
        self.assertIn("Reply skipped: command_invalid (response text queue was busy or closed).", captions)
        cancellations = [message.response_cancel.generation_id for message in fixture.echo
                         if message.HasField("response_cancel")]
        self.assertEqual(cancellations, [fixture.rejected])

    async def test_reply_finishing_during_commit_write_keeps_its_buffered_tail(self):
        playback = Playback()
        playback.start("first")
        playback.append(wire.ConversationAudioDelta(response_id="first", sample_rate=RATE, audio=SILENCE))
        replies = EchoQueue()
        commands = []

        async def write(command):
            kind = command.WhichOneof("msg")
            commands.append(kind)
            if kind == "response_start":
                replies.acknowledge(command.response_start.generation_id, True)
            if kind == "response_commit":
                playback.finish("first")
                replies.enqueue("Second.")

        call = SimpleNamespace(write=write)
        replies.enqueue("First.")
        await replies.send_ready(call, False, playback)
        await replies.send_ready(call, False, playback)
        self.assertEqual(commands, ["response_start", "response_delta", "response_commit"])
        playback.render(bytearray(len(SILENCE)))
        await replies.send_ready(call, False, playback)
        self.assertEqual(commands[-1], "response_start")

    async def run_echo_fixture(
        self, fixture, exercise=None, *, agent_key=None, tts="kokoro", expected_error="closed the conversation"
    ):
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
                session = asyncio.create_task(
                    run_conversation(call, audio, SimpleNamespace(active=True), False, agent_key=agent_key, tts=tts)
                )
                try:
                    if exercise is not None:
                        await exercise(audio)
                    with self.assertRaisesRegex(RuntimeError, expected_error):
                        await session
                finally:
                    if not session.done():
                        session.cancel()
                        await asyncio.gather(session, return_exceptions=True)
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

    async def test_next_echo_waits_until_naturally_finished_audio_drains(self):
        import asyncio

        fixture = EchoFixture(finish_first=True)

        async def play_finished_audio(audio):
            await asyncio.wait_for(fixture.finished.wait(), timeout=1)
            async with asyncio.timeout(1):
                while not audio.playback.draining_finished_reply():
                    await asyncio.sleep(.01)
            audio.frames.put_nowait(SILENCE)
            await asyncio.sleep(.15)
            self.assertEqual(len(fixture.echo), 3)
            output = bytearray(len(SILENCE))
            audio.playback.render(output)
            self.assertEqual(output, b"\x01\x00" * (len(SILENCE) // 2))
            audio.frames.put_nowait(SILENCE)

        await self.run_echo_fixture(fixture, play_finished_audio)
        self.assertEqual(fixture.echo[-2].response_delta.delta, "Tuesday.")

    def test_long_reply_streams_the_echo_before_the_test_passage(self):
        echo = Echo(text="Correct.", generation="reply", deadline=0)
        commands = list(echo_messages(echo, long_reply=True))
        self.assertEqual(commands[0].response_delta.delta, "Correct.")
        self.assertIn("Start talking", commands[1].response_delta.delta)


if __name__ == "__main__":
    unittest.main()
