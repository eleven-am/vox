import argparse
import asyncio
import os
import sys
from collections import deque
from dataclasses import dataclass
from functools import partial
from queue import Empty, Full, Queue
from threading import Lock
from time import monotonic
from typing import TYPE_CHECKING
from uuid import uuid4

import grpc

from vox.grpc import vox_pb2 as wire
from vox.grpc.vox_pb2_grpc import ConversationServiceStub

if TYPE_CHECKING:
    from rust_mic_agent import Draft, HistoryTurn

RATE = 48_000
FRAME = RATE // 50
FRAME_BYTES = FRAME * 2
SILENCE = bytes(FRAME_BYTES)
DEFAULT_PREFILL_MS = 60
PLAYBACK_LIMIT_MS = 320
CAPTURE_QUEUE_FRAMES = 24
MAX_RECENT_CANCELLATIONS = 8
CHATTERBOX_MODEL = "chatterbox-tts-turbo:0.1.7"
CHATTERBOX_VOICE = "configured"
COMMAND_REJECTION_REASONS = {
    "expected a nonempty response delta of at most 4 KiB before commit": "invalid text delta or already committed",
    "response input is busy or closed": "response text queue was busy or closed",
    "response input is closed": "response text queue was closed",
    "response text limit exceeded": "response text exceeded Vox's total limit",
    "generation identity limit exceeded": "session generation limit reached",
    "expected a complete PCM16 packet of at most 200 ms": "invalid PCM frame size",
    "PCM sample rate must match session_update": "PCM sample rate did not match the session",
}


def rejection_details(error):
    if error.code == "command_invalid":
        reason = COMMAND_REJECTION_REASONS.get(error.message, "unrecognized command rejection")
        return f"{error.code} ({reason})"
    return error.code
TEST_REPLY = (
    "This is the interruption test. Start talking while I am reading this reply. "
    "You should hear me stop, then hear your new words echoed back. "
    "If you make a brief sound without speaking, I should keep going."
)


def milliseconds(seconds):
    return round(seconds * 1000)


@dataclass(frozen=True)
class PlaybackEvent:
    quiet_from: float | None = None
    underrun: bool = False
    speech_end: float | None = None
    audible_offset: int = 0


class Playback:
    def __init__(self, prefill_ms=DEFAULT_PREFILL_MS):
        if not 20 <= prefill_ms <= PLAYBACK_LIMIT_MS // 2:
            raise ValueError(f"playback prefill must be between 20 and {PLAYBACK_LIMIT_MS // 2} ms")
        self.prefill_bytes = prefill_ms * RATE * 2 // 1000
        self.limit_bytes = PLAYBACK_LIMIT_MS * RATE * 2 // 1000
        self.lock = Lock()
        self.frames = deque()
        self._reset()

    def start(self, response, speech_end=None):
        with self.lock:
            self._reset(response)
            self.speech_end = speech_end

    def _reset(self, response=None):
        self.response = response
        self.hold = None
        self.pending_quiet = None
        self.frames.clear()
        self.buffered = 0
        self.was_audible = False
        self.speech_end = None
        self.started = False
        self.finished = False

    def append(self, delta):
        with self.lock:
            if delta.response_id != self.response or self.finished:
                return 0
            audio = delta.audio
            if delta.sample_rate != RATE or not audio or len(audio) % 2:
                raise RuntimeError("Vox sent audio outside the negotiated PCM format")
            self.frames.append(audio)
            self.buffered += len(audio)
            overflow = max(self.buffered - self.limit_bytes, 0)
            if overflow:
                self._consume(overflow)
            return overflow // 2

    def finish(self, response):
        with self.lock:
            if response == self.response:
                self.finished = True

    def draining_finished_reply(self):
        with self.lock:
            return self.finished and self.buffered > 0

    def suspend(self, event, onset):
        with self.lock:
            if event.response_id == self.response and self.hold is None:
                self.hold = event.candidate_id
                self.pending_quiet = onset if self.was_audible else None

    def resume(self, event):
        with self.lock:
            if event.response_id == self.response and event.candidate_id == self.hold:
                self.hold = None
                self.pending_quiet = None

    def clear(self, response):
        with self.lock:
            if response == self.response:
                onset = self.pending_quiet
                self._reset()
                self.pending_quiet = onset

    def render(self, outdata):
        with self.lock:
            ready, event = self._prepare_render(len(outdata))
            written = self._consume(len(outdata), outdata) if ready else 0
            if written < len(outdata):
                outdata[written:] = bytes(len(outdata) - written)
            self.was_audible = written > 0 and any(outdata)
            if self.was_audible and self.speech_end is not None:
                pcm = memoryview(outdata).cast("h")
                offset = next(index for index, sample in enumerate(pcm) if sample)
                event = PlaybackEvent(speech_end=self.speech_end, audible_offset=offset)
                self.speech_end = None
            return event

    def _prepare_render(self, size):
        if self.hold is not None or self.pending_quiet is not None:
            onset, self.pending_quiet = self.pending_quiet, None
            return False, PlaybackEvent(quiet_from=onset) if onset is not None else None
        if self.finished:
            self.started = self.buffered > 0
        elif self.started and self.buffered < size:
            self.started = False
            return False, PlaybackEvent(underrun=True)
        elif not self.started:
            self.started = self.buffered >= max(size, self.prefill_bytes)
        return self.started, None

    def _consume(self, size, output=None):
        consumed = 0
        while self.frames and consumed < size:
            chunk = self.frames.popleft()
            count = min(len(chunk), size - consumed)
            if output is not None:
                output[consumed : consumed + count] = chunk[:count]
            consumed += count
            if count < len(chunk):
                self.frames.appendleft(chunk[count:])
        self.buffered -= consumed
        return consumed


class Audio:
    def __init__(self, loop, report=print, *, prefill_ms=DEFAULT_PREFILL_MS):
        self.loop = loop
        self.report = report
        self.frames = Queue(maxsize=CAPTURE_QUEUE_FRAMES)
        self.playback = Playback(prefill_ms)
        self.origin = None
        self.capture_tail = bytearray()

    def capture(self, pcm, capture_time):
        if self.origin is None:
            self.origin = capture_time
        self.capture_tail.extend(pcm)
        while len(self.capture_tail) >= FRAME_BYTES:
            try:
                self.frames.put_nowait(bytes(self.capture_tail[:FRAME_BYTES]))
            except Full as error:
                raise RuntimeError("Microphone queue overflowed; timing is invalid") from error
            del self.capture_tail[:FRAME_BYTES]

    def render(self, output, render_time):
        event = self.playback.render(output)
        if event is None:
            return
        if event.underrun:
            self.loop.call_soon_threadsafe(self.report, "Playback underrun: Vox audio ran short; buffering again.")
        elif event.quiet_from is not None:
            self.loop.call_soon_threadsafe(
                self.report,
                f"VAD onset → device silence: {milliseconds(render_time - event.quiet_from)} ms (estimated)",
            )
        elif event.speech_end is not None:
            latency = render_time + event.audible_offset / RATE - event.speech_end
            self.loop.call_soon_threadsafe(
                self.report,
                f"Last word → first speaker audio: {milliseconds(latency)} ms (estimated)",
            )

    def capture_time(self, audio_ms):
        return None if self.origin is None else self.origin + audio_ms / 1000


@dataclass
class Echo:
    text: str
    generation: str
    deadline: float
    accepted: bool | None = None
    speech_end: float | None = None
    draft: "Draft | None" = None
    turn: "HistoryTurn | None" = None
    committed_at: float | None = None

    def acknowledge(self, generation, accepted):
        if self.generation == generation and self.accepted is None:
            self.accepted = accepted


def echo_messages(echo, long_reply):
    yield wire.ConverseClientMessage(
        response_delta=wire.ConversationResponseDelta(generation_id=echo.generation, delta=echo.text)
    )
    if long_reply:
        yield wire.ConverseClientMessage(
            response_delta=wire.ConversationResponseDelta(generation_id=echo.generation, delta=f" {TEST_REPLY}")
        )
    yield wire.ConverseClientMessage(response_commit=wire.ConversationResponseCommit(generation_id=echo.generation))


async def receive_vox(call, audio, pending_echo, agent=None):
    onset = None
    while (message := await call.read()) is not grpc.aio.EOF:
        match message.WhichOneof("msg"):
            case "speech_started":
                onset = audio.capture_time(message.speech_started.timestamp_ms)
                if agent is not None:
                    agent.speech_resumed()
            case "turn_preview" if agent is not None:
                agent.preview(message.turn_preview)
            case "turn_preview_revoked" if agent is not None:
                agent.revoke(message.turn_preview_revoked.preview_id)
            case "transcript_done":
                final = message.transcript_done
                end = audio.capture_time(final.end_ms)
                received_at = monotonic()
                if end is not None:
                    audio.report(f"Vox speech end → final text: {milliseconds(received_at - end)} ms (estimated)")
                audio.report(final.transcript)
                if agent is None:
                    pending_echo.enqueue(final.transcript, speech_end=end)
                else:
                    agent.commit(final, end, received_at=received_at)
            case "response_created":
                response = message.response_created
                pending_echo.verify_output(response, audio.report)
                audio.playback.start(response.response_id, pending_echo.speech_end(response.generation_id))
                pending_echo.acknowledge(response.generation_id, True)
            case "audio_delta":
                dropped = audio.playback.append(message.audio_delta)
                if dropped:
                    audio.report(f"Playback overrun: skipped {milliseconds(dropped / RATE)} ms of older audio.")
            case "response_done":
                done = message.response_done
                audio.playback.finish(done.response_id)
                reply = pending_echo.finish(done.generation_id)
                if agent is not None and reply is not None:
                    agent.reply_finished(reply)
            case "audio_suspend":
                audio.playback.suspend(message.audio_suspend, onset)
            case "audio_resume":
                audio.playback.resume(message.audio_resume)
            case "audio_clear":
                clear = message.audio_clear
                audio.playback.clear(clear.response_id)
                pending_echo.retire(clear.generation_id)
            case "response_cancelled":
                pending_echo.retire(message.response_cancelled.generation_id)
            case "error":
                error = message.error
                if pending_echo.was_retired(error):
                    continue
                details = rejection_details(error)
                if not pending_echo.reject(error, agent_mode=agent is not None):
                    raise RuntimeError(f"Vox rejected the call: {details}")
                audio.report(f"Reply skipped: {details}.")
    raise RuntimeError("Vox closed the conversation")


class EchoQueue:
    def __init__(self, *, tts="kokoro"):
        self._turns = asyncio.Queue(maxsize=2)
        self._active = None
        self._committing = None
        self._cancel_generation = None
        self._retired = deque(maxlen=MAX_RECENT_CANCELLATIONS)
        self._output = (
            wire.ConversationResponseOutput(model=CHATTERBOX_MODEL, voice=CHATTERBOX_VOICE) if tts == "chatterbox" else None
        )

    def verify_output(self, response, report):
        if self._output is not None:
            if (response.output.model, response.output.voice) != (self._output.model, self._output.voice):
                raise RuntimeError("Vox did not select the requested Chatterbox voice")
            report(f"Vox TTS: {response.output.model} ({response.output.voice}).")

    def enqueue(self, text, *, speech_end=None):
        self._enqueue(Echo(text, uuid4().hex, 0, speech_end=speech_end))

    def enqueue_draft(self, draft, *, turn, speech_end, committed_at):
        self._enqueue(
            Echo("", uuid4().hex, 0, speech_end=speech_end, draft=draft, turn=turn, committed_at=committed_at)
        )

    def _enqueue(self, echo):
        try:
            self._turns.put_nowait(echo)
        except asyncio.QueueFull as error:
            if echo.draft is not None:
                echo.draft.cancel()
            raise RuntimeError("Final transcripts exceeded the echo queue") from error

    def acknowledge(self, generation, accepted):
        if self._active is not None:
            self._active.acknowledge(generation, accepted)

    def reject(self, error, *, agent_mode):
        if not error.recoverable:
            return False
        generation = error.generation_id
        if error.code == "response_rejected_user_speech":
            self.acknowledge(generation, False)
            return True
        if not agent_mode or error.code not in (
            "response_already_active", "response_busy", "response_failed", "command_invalid"
        ):
            return False
        known_generation = generation and (
            generation in self._retired
            or any(reply is not None and reply.generation == generation for reply in (
                self._active, self._committing,
            ))
        )
        if known_generation:
            if error.code == "command_invalid" and generation not in self._retired:
                self._cancel_generation = generation
            self.retire(generation)
            return True
        return False

    def speech_end(self, generation):
        if self._active is not None and self._active.generation == generation:
            return self._active.speech_end
        return None

    def discard_waiting(self):
        skipped = 0
        while not self._turns.empty():
            echo = self._turns.get_nowait()
            if echo.draft is not None:
                echo.draft.cancel()
                skipped += 1
        return skipped

    def retire(self, generation):
        if generation and generation not in self._retired:
            self._retired.append(generation)
        if self._active is not None and self._active.generation == generation and self._active.draft is not None:
            self._active.acknowledge(generation, False)
            self._active.draft.cancel()
        self.finish(generation)

    def finish(self, generation):
        response = self._committing
        if response is not None and response.generation == generation:
            self._committing = None
            return response
        return None

    async def close(self):
        waiting = []
        while not self._turns.empty():
            waiting.append(self._turns.get_nowait())
        if self._active is not None:
            waiting.append(self._active)
        self._active = self._committing = None
        await asyncio.gather(*(echo.draft.close() for echo in waiting if echo.draft is not None))

    def was_retired(self, error):
        return error.recoverable and error.code == "response_stale_generation" and error.generation_id in self._retired

    async def send_ready(self, call, long_reply, playback, report=print):
        loop = asyncio.get_running_loop()
        if self._cancel_generation is not None:
            generation, self._cancel_generation = self._cancel_generation, None
            cancel = wire.ConversationResponseCancel(generation_id=generation)
            await asyncio.wait_for(call.write(wire.ConverseClientMessage(response_cancel=cancel)), timeout=2)
        if self._active is not None:
            echo = self._active
            if echo.accepted is None:
                if loop.time() < echo.deadline:
                    return
                raise RuntimeError("Vox did not acknowledge the echo response")
            if echo.accepted:
                for message in echo_messages(echo, long_reply):
                    if echo.generation in self._retired:
                        break
                    if echo.draft is not None and message.HasField("response_commit"):
                        self._committing = echo
                    await asyncio.wait_for(call.write(message), timeout=2)
            self._active = None
        if self._cancel_generation is not None or self._committing is not None or playback.draining_finished_reply():
            return
        echo = self._next_ready(report)
        if echo is not None:
            self._active = echo
            self._active.deadline = loop.time() + 2
            start = wire.ConversationResponseStart(generation_id=self._active.generation, output=self._output)
            await asyncio.wait_for(call.write(wire.ConverseClientMessage(response_start=start)), timeout=2)

    def _next_ready(self, report):
        if self._turns.empty():
            return None
        echo = self._turns.get_nowait()
        draft = echo.draft
        if draft is None:
            return echo
        try:
            text = draft.completed_text()
        except RuntimeError as error:
            report(f"Reply skipped: {error}.")
            return None
        if text is None:
            self._turns.put_nowait(echo)
            return None
        echo.text = text
        head_start = milliseconds(max(0, echo.committed_at - draft.started))
        after_final = milliseconds(max(0, draft.ready_at - echo.committed_at))
        report(f"Agent draft: head start {head_start} ms; final text → complete reply text {after_final} ms.")
        return echo


async def send_vox(call, audio, stream, pending_echo, long_reply):
    while stream.active:
        await pending_echo.send_ready(call, long_reply, audio.playback, audio.report)
        try:
            pcm = await asyncio.to_thread(audio.frames.get, True, 0.1)
        except Empty:
            continue
        message = wire.ConverseClientMessage(audio_append=wire.ConversationAudioAppend(pcm16=pcm, sample_rate=RATE))
        await asyncio.wait_for(call.write(message), timeout=2)
    raise RuntimeError("Microphone or playback fell behind; timing is invalid")


async def converse(port, long_reply, prefill_ms, *, agent_key=None, previews=False, tts="kokoro"):
    from rust_mic_echo_macos import VoiceAudio

    audio = Audio(asyncio.get_running_loop(), partial(print, flush=True), prefill_ms=prefill_ms)
    key = os.environ.get("VOX_API_KEY")
    metadata = (("authorization", f"Bearer {key}"),) if key else ()
    async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
        call = ConversationServiceStub(channel).Converse(metadata=metadata)
        try:
            start = wire.ConverseClientMessage(
                session_update=wire.ConversationSessionUpdate(sample_rate=RATE, turn_previews=previews)
            )
            await asyncio.wait_for(call.write(start), timeout=5)
            created = await asyncio.wait_for(call.read(), timeout=5)
            if created is grpc.aio.EOF or created.WhichOneof("msg") != "session_created":
                raise RuntimeError("Vox did not create a conversation")
            if created.session_created.turn_previews != previews:
                raise RuntimeError("Vox did not negotiate the requested preview mode")
            with VoiceAudio(RATE, audio.capture, audio.render) as stream:
                print("Microphone live. macOS echo cancellation enabled. Press Ctrl-C to disconnect.", flush=True)
                await run_conversation(call, audio, stream, long_reply, agent_key=agent_key, previews=previews, tts=tts)
        finally:
            call.cancel()


async def run_conversation(call, audio, stream, long_reply, *, agent_key=None, previews=False, tts="kokoro"):
    pending_echo = EchoQueue(tts=tts)
    agent = None
    if agent_key is not None:
        from rust_mic_agent import Agent, LiteLLM

        agent = Agent(LiteLLM(agent_key), pending_echo, audio.report, previews=previews)
    tasks = (
        asyncio.create_task(send_vox(call, audio, stream, pending_echo, long_reply)),
        asyncio.create_task(receive_vox(call, audio, pending_echo, agent)),
    )
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await pending_echo.close()
        if agent is not None:
            await agent.close()


def main():
    parser = argparse.ArgumentParser(description="Private Rust Vox gRPC microphone and echo check")
    parser.add_argument("--port", type=int, default=50051, help="loopback tunnel port")
    parser.add_argument("--long-reply", action="store_true", help="append a passage for practicing barge-in")
    parser.add_argument("--prefill-ms", type=int, default=DEFAULT_PREFILL_MS, help="playback prefill for tunnel jitter")
    parser.add_argument("--agent", action="store_true", help="use the private LiteLLM test agent")
    parser.add_argument("--tts", choices=("kokoro", "chatterbox"), default="kokoro", help="test synthesis engine")
    parser.add_argument("--previews", choices=("on", "off"), help="start agent drafts before final text")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be a valid TCP port")
    if args.previews == "on" and not args.agent:
        parser.error("--previews on requires --agent")
    if args.agent and args.long_reply:
        parser.error("--long-reply is only available in echo mode")
    agent_key = os.environ.get("OPENAI_API_KEY") if args.agent else None
    if args.agent and (not agent_key or not agent_key.strip()):
        parser.error("Set OPENAI_API_KEY before starting the LiteLLM test agent")
    if sys.byteorder != "little":
        parser.error("little-endian PCM is required")
    try:
        asyncio.run(converse(
            args.port, args.long_reply, args.prefill_ms,
            agent_key=agent_key, previews=args.agent and args.previews != "off", tts=args.tts,
        ))
    except KeyboardInterrupt:
        return
    except (TimeoutError, RuntimeError, ValueError, OSError, ImportError, grpc.RpcError) as error:
        parser.exit(1, f"Mic test ended: {error}\n")


if __name__ == "__main__":
    main()
