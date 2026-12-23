import asyncio
import json
import unittest
from types import SimpleNamespace

import httpx
from rust_mic_agent import BASE_URL, HISTORY_TURNS, MODEL, Agent, LiteLLM
from rust_mic_echo import RATE, SILENCE, Audio, EchoQueue, Playback, wire


class ControlledModel:
    def __init__(self):
        self.started = asyncio.Queue()
        self.cancelled = asyncio.Queue()

    async def stream(self, messages):
        transcript = messages[-1]["content"]
        answer = asyncio.get_running_loop().create_future()
        chunks = asyncio.Queue()
        processed = asyncio.Event()
        finished = asyncio.Event()
        answer.add_done_callback(lambda _: chunks.put_nowait(None))
        self.started.put_nowait(
            SimpleNamespace(
                transcript=transcript, messages=messages, answer=answer,
                chunks=chunks, processed=processed, finished=finished,
            )
        )
        try:
            while (chunk := await chunks.get()) is not None:
                yield chunk
                processed.set()
            if final := answer.result():
                yield final
        except asyncio.CancelledError:
            self.cancelled.put_nowait(transcript)
            raise
        finally:
            answer.cancel()
            finished.set()

    async def close(self):
        return None


class DraftTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = ControlledModel()
        self.replies = EchoQueue()
        self.agent = Agent(self.model, self.replies, lambda _: None, previews=True)

    async def asyncTearDown(self):
        await self.replies.close()
        await self.agent.close()

    async def started(self):
        return await asyncio.wait_for(self.model.started.get(), timeout=1)

    def commit(self, text, *, preview_id=None):
        final = wire.ConversationTranscriptDone(transcript=text)
        if preview_id is not None:
            final.preview_id = preview_id
        self.agent.commit(final, 1.0)

    async def draw_reply(self):
        playback = Playback()
        commands = []

        async def write(message):
            commands.append(message)
            if message.HasField("response_start"):
                self.replies.acknowledge(message.response_start.generation_id, True)

        call = SimpleNamespace(write=write)
        await self.replies.send_ready(call, False, playback)
        await self.replies.send_ready(call, False, playback)
        return commands

    async def test_prepared_reply_is_not_enqueued_until_matching_final(self):
        self.agent.preview(wire.ConversationTurnPreview(preview_id=1, transcript="Hello."))
        request = await self.started()
        request.answer.set_result("Good morning.")
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        self.assertEqual(await self.draw_reply(), [])
        self.commit("Hello.", preview_id=1)
        commands = await self.draw_reply()
        self.assertEqual(
            [msg.WhichOneof("msg") for msg in commands], ["response_start", "response_delta", "response_commit"]
        )
        self.assertEqual(commands[1].response_delta.delta, "Good morning.")
        self.assertTrue(self.model.started.empty())

    async def test_revocation_cancels_the_model_request_and_ignores_stale_work(self):
        self.agent.preview(wire.ConversationTurnPreview(preview_id=1, transcript="Hello."))
        await self.started()
        self.agent.revoke(1)
        self.assertEqual(await asyncio.wait_for(self.model.cancelled.get(), timeout=1), "Hello.")
        self.commit("Hello, Alex.")
        request = await self.started()
        self.assertEqual(request.messages, ({"role": "user", "content": "Hello, Alex."},))

    async def test_same_id_with_different_text_cannot_reuse_draft(self):
        self.agent.preview(wire.ConversationTurnPreview(preview_id=1, transcript="Tomorrow."))
        await self.started()
        self.commit("Today.", preview_id=1)
        self.assertEqual(await asyncio.wait_for(self.model.cancelled.get(), timeout=1), "Tomorrow.")
        self.assertEqual((await self.started()).transcript, "Today.")

    async def test_preview_off_starts_the_model_only_on_final(self):
        self.agent.previews = False
        self.agent.preview(wire.ConversationTurnPreview(preview_id=1, transcript="Hello."))
        await asyncio.sleep(0)
        self.assertTrue(self.model.started.empty())
        self.commit("Hello.")
        self.assertEqual((await self.started()).transcript, "Hello.")

    async def test_uncommitted_speech_does_not_cancel_a_previous_committed_reply(self):
        self.commit("Hello.")
        request = await self.started()
        self.agent.speech_resumed()
        request.answer.set_result("Good morning.")
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        commands = await self.draw_reply()
        self.assertEqual(commands[1].response_delta.delta, "Good morning.")

    async def test_preview_model_failure_retries_only_after_the_final(self):
        self.agent.preview(wire.ConversationTurnPreview(preview_id=1, transcript="Hello."))
        request = await self.started()
        request.answer.set_exception(RuntimeError("temporary error"))
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        self.assertTrue(self.model.started.empty())
        self.commit("Hello.", preview_id=1)
        self.assertEqual((await self.started()).transcript, "Hello.")

    async def test_followup_includes_finalized_user_text_and_completed_reply(self):
        self.commit("My dog is named Maple.")
        request = await self.started()
        request.answer.set_result("Maple is a lovely name.")
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        commands = await self.draw_reply()
        reply = self.replies.finish(commands[-1].response_commit.generation_id)
        self.agent.reply_finished(reply)
        self.agent.preview(wire.ConversationTurnPreview(preview_id=2, transcript="What is her name?"))
        self.assertEqual(
            (await self.started()).messages,
            (
                {"role": "user", "content": "My dog is named Maple."},
                {"role": "assistant", "content": "Maple is a lovely name."},
                {"role": "user", "content": "What is her name?"},
            ),
        )

    async def test_interrupted_reply_is_not_in_later_history_and_late_done_is_ignored(self):
        self.commit("Tell me about Mars.")
        request = await self.started()
        request.answer.set_result("A long reply.")
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        commands = await self.draw_reply()
        generation = commands[-1].response_commit.generation_id
        self.replies.retire(generation)
        self.assertIsNone(self.replies.finish(generation))
        self.commit("How cold is it?")
        self.assertEqual(
            (await self.started()).messages,
            (
                {"role": "user", "content": "Tell me about Mars."},
                {"role": "user", "content": "How cold is it?"},
            ),
        )

    async def test_matching_final_waits_for_the_whole_model_reply_before_starting_vox(self):
        self.agent.preview(wire.ConversationTurnPreview(preview_id=1, transcript="Tell me about Mars."))
        request = await self.started()
        request.chunks.put_nowait("Mars is cold.")
        await asyncio.wait_for(request.processed.wait(), timeout=1)
        self.assertEqual(await self.draw_reply(), [])
        self.commit("Tell me about Mars.", preview_id=1)
        self.assertEqual(await self.draw_reply(), [])
        request.answer.set_result(" It has two moons.")
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        commands = await self.draw_reply()
        self.assertEqual(
            [msg.WhichOneof("msg") for msg in commands], ["response_start", "response_delta", "response_commit"]
        )
        self.assertEqual(commands[1].response_delta.delta, "Mars is cold. It has two moons.")

    async def test_call_history_keeps_only_recent_turns(self):
        for index in range(HISTORY_TURNS + 2):
            self.commit(f"Turn {index}.")
            await self.started()
        self.commit("Follow-up.")
        request = await self.started()
        self.assertEqual(
            [message["content"] for message in request.messages],
            [*(f"Turn {index}." for index in range(2, HISTORY_TURNS + 2)), "Follow-up."],
        )

    async def test_failed_stream_never_starts_vox_and_allows_the_next_turn(self):
        self.commit("First question.")
        request = await self.started()
        request.chunks.put_nowait("Unfinished reply.")
        await asyncio.wait_for(request.processed.wait(), timeout=1)
        self.assertEqual(await self.draw_reply(), [])
        request.answer.set_exception(RuntimeError("Synthetic stream failed"))
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        self.assertEqual(await self.draw_reply(), [])
        self.commit("Next question.")
        followup = await self.started()
        self.assertEqual([message["content"] for message in followup.messages], ["First question.", "Next question."])

    async def test_multibyte_reply_over_the_wire_limit_never_starts_vox(self):
        self.commit("First question.")
        request = await self.started()
        request.answer.set_result("語" * 1400)
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        self.assertEqual(await self.draw_reply(), [])

    async def test_invalid_unicode_reply_is_skipped_without_ending_the_call(self):
        self.commit("First question.")
        request = await self.started()
        request.answer.set_result("\ud800")
        await asyncio.wait_for(request.finished.wait(), timeout=1)
        self.assertEqual(await self.draw_reply(), [])
        self.commit("Next question.")
        self.assertEqual((await self.started()).transcript, "Next question.")


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_delta_is_reported_as_a_sanitized_gateway_failure(self):
        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text='data: {"choices":[{"delta":null}]}\n\n',
        )
        model = LiteLLM("synthetic-test-key", transport=httpx.MockTransport(lambda _: response))
        self.addAsyncCleanup(model.close)
        with self.assertRaisesRegex(RuntimeError, "^LiteLLM osiris/foundation reply stream failed$"):
            _ = [part async for part in model.stream([])]

    async def test_pinned_gateway_streams_only_the_foundation_model(self):
        def respond(request):
            self.assertEqual(str(request.url), BASE_URL + "chat/completions")
            self.assertEqual(request.headers["Authorization"], "Bearer synthetic-test-key")
            body = json.loads(request.read())
            self.assertEqual(body["model"], MODEL)
            self.assertTrue(body["stream"])
            self.assertEqual(body["messages"][-1], {"role": "user", "content": "Hello"})
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream; charset=utf-8"},
                text='data: {"choices":[{"delta":{"content":"Hi."}}]}\n\ndata: [DONE]\n\n',
            )

        model = LiteLLM("synthetic-test-key", transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(model.close)
        self.assertEqual([part async for part in model.stream([{"role": "user", "content": "Hello"}])], ["Hi."])

    async def test_gateway_error_does_not_expose_body_or_try_paid_fallback(self):
        models = []

        def respond(request):
            models.append(json.loads(request.read())["model"])
            return httpx.Response(503, text="synthetic-sensitive-error-body")

        model = LiteLLM("synthetic-test-key", transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(model.close)
        with self.assertRaisesRegex(RuntimeError, "^LiteLLM osiris/foundation returned HTTP 503$"):
            _ = [part async for part in model.stream([])]
        self.assertEqual(models, [MODEL])


class SpeakerTimingTests(unittest.TestCase):
    def test_capture_survives_a_bounded_transport_stall(self):
        audio = Audio(None)
        for frame in range(12):
            audio.capture(SILENCE, frame * 0.02)
        self.assertEqual(audio.frames.qsize(), 12)
        self.assertEqual(audio.capture_time(240), 0.24)

    def test_speaker_time_is_bound_to_matching_reply_and_first_non_silent_sample(self):
        playback = Playback()
        playback.start("reply", 12.5)
        sample = b"\x01\x00"
        pcm = bytes(12) + sample * (len(SILENCE) // 2 - 6)
        playback.append(wire.ConversationAudioDelta(response_id="old", sample_rate=RATE, audio=pcm))
        self.assertIsNone(playback.render(bytearray(len(SILENCE))))
        playback.append(wire.ConversationAudioDelta(response_id="reply", sample_rate=RATE, audio=pcm))
        playback.finish("reply")
        event = playback.render(bytearray(len(SILENCE)))
        self.assertEqual(event.speech_end, 12.5)
        self.assertEqual(event.audible_offset, 6)
        self.assertIsNone(playback.render(bytearray(len(SILENCE))))
