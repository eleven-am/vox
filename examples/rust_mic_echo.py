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
from uuid import uuid4

import grpc

from vox.grpc import vox_pb2 as wire
from vox.grpc.vox_pb2_grpc import ConversationServiceStub

RATE = 48_000
FRAME = RATE // 50
SILENCE = bytes(FRAME * 2)
QUEUE_FRAMES = 8
MAX_RECENT_CANCELLATIONS = 8
TEST_REPLY = (
    "This is the interruption test. Start talking while I am reading this reply. "
    "You should hear me stop, then hear your new words echoed back. "
    "If you make a brief sound without speaking, I should keep going."
)


def milliseconds(seconds):
    return round(seconds * 1000)


class Playback:
    def __init__(self):
        self.lock = Lock()
        self.response = None
        self.hold = None
        self.pending_quiet = None
        self.frames = deque()
        self.buffered = 0
        self.was_audible = False

    def start(self, response):
        with self.lock:
            self._reset(response)

    def _reset(self, response=None):
        self.response = response
        self.hold = None
        self.pending_quiet = None
        self.frames.clear()
        self.buffered = 0
        self.was_audible = False

    def append(self, delta):
        with self.lock:
            if delta.response_id != self.response:
                return
            audio = delta.audio
            if delta.sample_rate != RATE or not audio or len(audio) % 2:
                raise RuntimeError("Vox sent audio outside the negotiated PCM format")
            if self.buffered + len(audio) > QUEUE_FRAMES * len(SILENCE):
                raise RuntimeError("Vox audio exceeded the playback buffer; timing is invalid")
            self.frames.append(audio)
            self.buffered += len(audio)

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
            outdata[:] = SILENCE
            if self.hold is not None or self.pending_quiet is not None:
                onset, self.pending_quiet = self.pending_quiet, None
                self.was_audible = False
                return onset
            written = 0
            while self.frames and written < len(outdata):
                chunk = self.frames.popleft()
                count = min(len(chunk), len(outdata) - written)
                outdata[written : written + count] = chunk[:count]
                written += count
                if count < len(chunk):
                    self.frames.appendleft(chunk[count:])
            self.buffered -= written
            self.was_audible = written != 0 and outdata[:] != SILENCE


class Audio:
    def __init__(self, loop, report=print):
        self.loop = loop
        self.report = report
        self.frames = Queue(maxsize=QUEUE_FRAMES)
        self.playback = Playback()
        self.origin = None

    def callback(self, indata, outdata, frames, clock, status):
        now = monotonic()
        if status or frames != FRAME:
            self.stop_on_device_error(outdata)
            return
        if self.origin is None:
            self.origin = now + (clock.inputBufferAdcTime - clock.currentTime)
        onset = self.playback.render(outdata)
        if onset is not None:
            dac_time = now + (clock.outputBufferDacTime - clock.currentTime)
            self.loop.call_soon_threadsafe(
                self.report,
                f"VAD onset → device silence: {milliseconds(dac_time - onset)} ms (estimated)",
            )
        try:
            self.frames.put_nowait(bytes(indata))
        except Full:
            self.stop_on_device_error(outdata)

    def stop_on_device_error(self, outdata):
        import sounddevice

        outdata[:] = bytes(len(outdata))
        raise sounddevice.CallbackAbort

    def capture_time(self, audio_ms):
        return None if self.origin is None else self.origin + audio_ms / 1000


@dataclass
class Echo:
    text: str
    generation: str
    deadline: float
    accepted: bool | None = None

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


async def receive_vox(call, audio, pending_echo):
    onset = None
    while (message := await call.read()) is not grpc.aio.EOF:
        match message.WhichOneof("msg"):
            case "speech_started":
                onset = audio.capture_time(message.speech_started.timestamp_ms)
            case "transcript_done":
                final = message.transcript_done
                end = audio.capture_time(final.end_ms)
                if end is not None:
                    audio.report(f"Vox speech end → final text: {milliseconds(monotonic() - end)} ms (estimated)")
                audio.report(final.transcript)
                pending_echo.enqueue(final.transcript)
            case "response_created":
                response = message.response_created
                audio.playback.start(response.response_id)
                pending_echo.acknowledge(response.generation_id, True)
            case "audio_delta":
                audio.playback.append(message.audio_delta)
            case "audio_suspend":
                audio.playback.suspend(message.audio_suspend, onset)
            case "audio_resume":
                audio.playback.resume(message.audio_resume)
            case "audio_clear":
                clear = message.audio_clear
                audio.playback.clear(clear.response_id)
                pending_echo.retire(clear.generation_id)
            case "error":
                error = message.error
                if pending_echo.was_retired(error):
                    continue
                if not error.recoverable or error.code != "response_rejected_user_speech":
                    raise RuntimeError(f"Vox rejected the call: {error.code}")
                pending_echo.acknowledge(error.generation_id, False)
                audio.report("Echo skipped: you had already started speaking again.")
    raise RuntimeError("Vox closed the conversation")


class EchoQueue:
    def __init__(self):
        self._turns = asyncio.Queue(maxsize=2)
        self._active = None
        self._retired = deque(maxlen=MAX_RECENT_CANCELLATIONS)

    def enqueue(self, text):
        try:
            self._turns.put_nowait(text)
        except asyncio.QueueFull as error:
            raise RuntimeError("Final transcripts exceeded the echo queue") from error

    def acknowledge(self, generation, accepted):
        if self._active is not None:
            self._active.acknowledge(generation, accepted)

    def retire(self, generation):
        if generation:
            self._retired.append(generation)

    def was_retired(self, error):
        return error.recoverable and error.code == "response_stale_generation" and error.generation_id in self._retired

    async def send_ready(self, call, long_reply):
        loop = asyncio.get_running_loop()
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
                    await asyncio.wait_for(call.write(message), timeout=2)
            self._active = None
        if not self._turns.empty():
            self._active = Echo(self._turns.get_nowait(), uuid4().hex, loop.time() + 2)
            start = wire.ConversationResponseStart(generation_id=self._active.generation)
            await asyncio.wait_for(call.write(wire.ConverseClientMessage(response_start=start)), timeout=2)


async def send_vox(call, audio, stream, pending_echo, long_reply):
    while stream.active:
        await pending_echo.send_ready(call, long_reply)
        try:
            pcm = await asyncio.to_thread(audio.frames.get, True, 0.1)
        except Empty:
            continue
        message = wire.ConverseClientMessage(audio_append=wire.ConversationAudioAppend(pcm16=pcm, sample_rate=RATE))
        await asyncio.wait_for(call.write(message), timeout=2)
    raise RuntimeError("Microphone or playback fell behind; timing is invalid")


async def converse(port, long_reply):
    import sounddevice

    audio = Audio(asyncio.get_running_loop(), partial(print, flush=True))
    key = os.environ.get("VOX_API_KEY")
    metadata = (("authorization", f"Bearer {key}"),) if key else ()
    async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
        call = ConversationServiceStub(channel).Converse(metadata=metadata)
        try:
            start = wire.ConverseClientMessage(session_update=wire.ConversationSessionUpdate(sample_rate=RATE))
            await asyncio.wait_for(call.write(start), timeout=5)
            created = await asyncio.wait_for(call.read(), timeout=5)
            if created is grpc.aio.EOF or created.WhichOneof("msg") != "session_created":
                raise RuntimeError("Vox did not create a conversation")
            with sounddevice.RawStream(
                samplerate=RATE,
                blocksize=FRAME,
                channels=1,
                dtype="int16",
                latency="low",
                callback=audio.callback,
            ) as stream:
                print("Microphone live. Wear headphones. Press Ctrl-C to disconnect.", flush=True)
                await run_conversation(call, audio, stream, long_reply)
        finally:
            call.cancel()


async def run_conversation(call, audio, stream, long_reply):
    pending_echo = EchoQueue()
    tasks = (
        asyncio.create_task(send_vox(call, audio, stream, pending_echo, long_reply)),
        asyncio.create_task(receive_vox(call, audio, pending_echo)),
    )
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description="Private Rust Vox gRPC microphone and echo check")
    parser.add_argument("--port", type=int, default=50051, help="loopback tunnel port")
    parser.add_argument("--long-reply", action="store_true", help="append a passage for practicing barge-in")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be a valid TCP port")
    if sys.byteorder != "little":
        parser.error("little-endian PCM is required")
    try:
        asyncio.run(converse(args.port, args.long_reply))
    except KeyboardInterrupt:
        return
    except (TimeoutError, RuntimeError, ValueError, OSError, ImportError, grpc.RpcError) as error:
        parser.exit(1, f"Mic test ended: {error}\n")


if __name__ == "__main__":
    main()
