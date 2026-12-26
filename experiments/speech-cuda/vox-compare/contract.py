import argparse
import hashlib
import http.client
import json
import os
import struct
import uuid
from dataclasses import dataclass
from enum import Enum
from functools import partial
from math import isfinite
from pathlib import Path

from transcript import words


RECORDING_MODEL = "parakeet-stt:tdt-0.6b-v3"
KOKORO_MODEL = "kokoro-tts:v1.0"
CHATTERBOX_MODEL = "chatterbox-tts-turbo:0.1.7"
EXPECTED_MODELS = {RECORDING_MODEL: "stt", KOKORO_MODEL: "tts"}
MODEL_FIELDS = ("name", "type", "format", "architecture", "size_bytes", "description")
VOICE_FIELDS = ("id", "name", "language", "gender", "description", "is_cloned")
SPEECH_TEXT = "This is the Vox compatibility check."
MAX_FIXTURE_BYTES = 16 * 1024 * 1024
MAX_REFERENCE_BYTES = 64 * 1024
HTTP_CAPTURE_TIMEOUT = 90
GRPC_RECORDING_TIMEOUT = 90


class Server(Enum):
    RUST = "rust"
    PYTHON = "python"

    def check_annotations(self, entities, topics):
        if self is Server.RUST and (entities != [] or topics != []):
            raise ValueError("Rust must return empty entities and topics annotation arrays")


@dataclass(frozen=True)
class RecordingFixture:
    filename: str
    audio: bytes
    expected_words: list[str]
    server: Server = Server.RUST


def request(connection, method, route, payload=None, headers=None, capture_limit=1024 * 1024, *, api_key=None):
    headers = dict(headers or {})
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    connection.request(method, route, body=payload, headers=headers)
    response = connection.getresponse()
    captured = bytearray()
    while block := response.read(64 * 1024):
        remaining = capture_limit - len(captured)
        if remaining:
            captured.extend(block[:remaining])
    return response.status, response.headers, bytes(captured)


def model_discovery(rows, *, chatterbox=False):
    observed = {}
    text_fields = ("name", "type", "format", "architecture", "description")
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(MODEL_FIELDS):
            raise ValueError("Invalid model discovery fields")
        name = row["name"]
        if not all(isinstance(row[field], str) for field in text_fields):
            raise ValueError("Invalid model discovery strings")
        size = row["size_bytes"]
        if not name or name in observed or type(size) is not int or size < 0:
            raise ValueError("Invalid or duplicated model discovery entry")
        observed[name] = row["type"]
    expected = EXPECTED_MODELS | ({CHATTERBOX_MODEL: "tts"} if chatterbox else {})
    required = {name: observed.get(name) for name in expected}
    if required != expected:
        mismatches = sorted(name for name, kind in required.items() if kind != expected[name])
        raise ValueError(f"Missing model or wrong model type: {mismatches}")
    return required


def preset_discovery(rows, *, grpc=False):
    required_fields = set(VOICE_FIELDS) | ({"model"} if grpc else set())
    matched = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != required_fields:
            raise ValueError("Invalid filtered voice discovery fields")
        if grpc and row["model"] != "":
            raise ValueError("Filtered gRPC voices must omit the model")
        if not all(isinstance(row[field], str) and row[field] for field in ("id", "name")):
            raise ValueError("Voice discovery is missing an ID or display name")
        optional = (row["language"], row["gender"], row["description"])
        if not all(value is None or isinstance(value, str) for value in optional):
            raise ValueError("Invalid voice metadata")
        if type(row["is_cloned"]) is not bool:
            raise ValueError("Voice discovery is missing the clone flag")
        if row["id"] == "af_heart":
            matched.append(row)
    if len(matched) != 1 or matched[0]["is_cloned"]:
        raise ValueError("Expected one af_heart preset in filtered voice discovery")
    return {"id": "af_heart", "is_cloned": False}


def wav_observation(audio):
    if len(audio) < 44 or audio[:4] != b"RIFF" or audio[8:16] != b"WAVEfmt ":
        raise ValueError("Speech did not begin with a RIFF WAV header")
    if audio[36:40] != b"data":
        raise ValueError("Expected the streaming WAV data chunk")
    encoding, channels, rate, _, _, bits = struct.unpack_from("<HHIIHH", audio, 20)
    if not any(audio[44:]):
        raise ValueError("Speech WAV has no audible samples in the probe window")
    return {
        "encoding": encoding,
        "channels": channels,
        "sample_rate": rate,
        "bits": bits,
        "unknown_riff_size": audio[4:8] == b"\xff" * 4,
        "unknown_data_size": audio[40:44] == b"\xff" * 4,
    }


def http_speech(send, *, model, voice=None, response_format=None):
    payload = {"input": SPEECH_TEXT, "model": model}
    if voice is not None:
        payload["voice"] = voice
    if response_format is not None:
        payload["response_format"] = response_format
    status, headers, audio = send(
        "POST", "/v1/audio/speech", json.dumps(payload),
        {"Content-Type": "application/json"}, capture_limit=64 * 1024,
    )
    if status != 200:
        raise ValueError(f"HTTP {model} {response_format or 'default'} speech failed with {status}")
    return {
        "content_type": headers.get_content_type(),
        "attachment": headers.get("Content-Disposition"),
    }, audio


def observe_http(host, port, fixture, *, tls=False, api_key=None, chatterbox=False):
    if api_key and not tls:
        raise ValueError("An API key requires TLS")
    connection_type = http.client.HTTPSConnection if tls else http.client.HTTPConnection
    connection = connection_type(host, port, timeout=HTTP_CAPTURE_TIMEOUT)
    send = partial(request, connection, api_key=api_key)
    try:
        probes = {}
        for route in ("/health", "/healthz", "/v1/health", "/readyz"):
            status, _, body = send("GET", route)
            probes[route] = {"status": status, "body": json.loads(body)}
        status, _, body = send("GET", "/v1/models")
        if status != 200:
            raise ValueError(f"HTTP model discovery failed with {status}")
        models = model_discovery(json.loads(body)["models"], chatterbox=chatterbox)
        status, _, body = send("GET", "/v1/audio/voices?model=kokoro-tts%3Av1.0")
        if status != 200:
            raise ValueError(f"HTTP filtered voice discovery failed with {status}")
        voice = preset_discovery(json.loads(body)["voices"])
        wav, audio = http_speech(send, model=KOKORO_MODEL, voice="af_heart")
        speech = wav | wav_observation(audio)
        article, mp3 = http_speech(send, model=KOKORO_MODEL, voice="af_heart", response_format="mp3")
        if article["content_type"] != "audio/mpeg" or not mp3.startswith((b"ID3", b"\xff")):
            raise ValueError("Article speech did not return MP3")
        raw, pcm = http_speech(send, model=KOKORO_MODEL, voice="af_heart", response_format="pcm")
        if raw["content_type"] != "audio/l16" or len(pcm) % 2 or not any(pcm):
            raise ValueError("Speech did not return non-silent PCM16")
        extra = {}
        if chatterbox:
            headers, audio = http_speech(send, model=CHATTERBOX_MODEL)
            extra["chatterbox_speech"] = headers | wav_observation(audio)
        return {
            "probes": probes,
            "models": models,
            "filtered_voice": voice,
            "speech": speech,
            "article_speech": article,
            "raw_speech": raw,
            **extra,
            **({"recording": observe_recordings(connection, fixture, api_key=api_key)} if fixture else {}),
        }
    finally:
        connection.close()


def load_recording_fixture(fixture):
    with fixture.open("rb") as file:
        audio = file.read(MAX_FIXTURE_BYTES + 1)
    if not audio or len(audio) > MAX_FIXTURE_BYTES:
        raise ValueError("Expected a nonempty public fixture no larger than 16 MiB")
    filename = fixture.name
    if not filename or any(character in filename for character in '\r\n"'):
        raise ValueError("Invalid fixture filename")
    return filename, audio


def load_reference(path):
    with path.open("rb") as file:
        contents = file.read(MAX_REFERENCE_BYTES + 1)
    if len(contents) > MAX_REFERENCE_BYTES:
        raise ValueError("Reference transcript exceeds 64 KiB")
    reference = words(contents.decode("utf-8"))
    if not reference:
        raise ValueError("A nonempty reference transcript is required for recording acceptance")
    return reference


def readable_recording_payload(filename, audio, boundary, speech_context, *, response_format="json"):
    prefix = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    fields = {
        "model": RECORDING_MODEL,
        "language": "en",
        "response_format": response_format,
        "temperature": "0",
        "speech_context": "true" if speech_context else "false",
    }
    if response_format == "verbose_json":
        fields["timestamp_granularities[]"] = "segment,word"
    suffix = "".join(
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}'
        for name, value in fields.items()
    )
    return prefix + audio + (suffix + f"\r\n--{boundary}--\r\n").encode()


def observe_recordings(connection, fixture, *, api_key=None):
    return {
        "audio_sha256": hashlib.sha256(fixture.audio).hexdigest(),
        "reference_sha256": hashlib.sha256(" ".join(fixture.expected_words).encode()).hexdigest(),
        "plain": observe_recording(connection, fixture, speech_context=False, api_key=api_key),
        "with_context": observe_recording(connection, fixture, speech_context=True, api_key=api_key),
        "text": observe_recording(connection, fixture, response_format="text", api_key=api_key),
        "verbose": observe_recording(connection, fixture, response_format="verbose_json", api_key=api_key),
    }


def observe_recording(connection, fixture, *, speech_context=False, response_format="json", api_key=None):
    boundary = uuid.uuid4().hex
    status, headers, raw = request(
        connection,
        "POST",
        "/v1/audio/transcriptions",
        readable_recording_payload(
            fixture.filename, fixture.audio, boundary, speech_context, response_format=response_format,
        ),
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        api_key=api_key,
    )
    content_type = "text/plain" if response_format == "text" else "application/json"
    if status != 200 or headers.get_content_type() != content_type:
        raise ValueError(f"HTTP {response_format} transcription did not return {content_type} with status 200")
    if response_format == "text":
        if words(raw.decode("utf-8")) != fixture.expected_words:
            raise ValueError("Text transcription did not match the normalized reference")
        return {"content_type": content_type, "matches_reference": True}
    recording = json.loads(raw)
    if response_format == "verbose_json":
        return verbose_recording_observation(recording, fixture.expected_words, server=fixture.server)
    return recording_observation(recording, fixture.expected_words, speech_context=speech_context)


def recording_observation(recording, expected_words, *, speech_context):
    transcript = recording.get("text") if isinstance(recording, dict) else None
    if not isinstance(transcript, str) or not expected_words or words(transcript) != expected_words:
        raise ValueError("Recording transcription did not match the normalized reference")
    wanted = {"text", "speech_context"} if speech_context else {"text"}
    if recording.keys() != wanted:
        raise ValueError("Unexpected fields in plain recording JSON")
    observation = {"keys": sorted(recording), "matches_reference": True}
    if speech_context:
        observation["context"] = context_observation(recording["speech_context"])
    return observation


def verbose_recording_observation(recording, expected_words, *, server=Server.RUST):
    required = {"model", "text", "language", "duration", "processing_ms", "segments", "words"}
    optional = {"entities", "topics"}
    if not isinstance(recording, dict) or not required <= recording.keys() <= required | optional:
        raise ValueError("Unexpected verbose recording JSON fields")
    if recording["model"] != RECORDING_MODEL or recording["language"] != "en":
        raise ValueError("Unexpected verbose recording model or language")
    text = recording["text"]
    if not isinstance(text, str) or not expected_words or words(text) != expected_words:
        raise ValueError("Verbose transcription did not match the normalized reference")
    duration = recording["duration"]
    processing = recording["processing_ms"]
    if (
        type(duration) not in (int, float)
        or not isfinite(duration)
        or duration <= 0
        or type(processing) is not int
        or processing < 0
    ):
        raise ValueError("Invalid verbose recording duration or processing time")

    segments = timed_transcript(recording["segments"], "text", duration, expected_words)
    word_times = timed_transcript(recording["words"], "word", duration, expected_words)
    if not any(start < end for start, end in word_times):
        raise ValueError("Verbose recording has no positive word timing interval")
    if not all(
        any(lower <= start <= end <= upper for lower, upper in segments)
        for start, end in word_times
    ):
        raise ValueError("Verbose word timing exceeds its segment")
    if any(not isinstance(recording.get(field, []), list) for field in optional):
        raise ValueError("Invalid retired annotation fields")
    server.check_annotations(recording.get("entities"), recording.get("topics"))
    return {"keys": sorted(required), "matches_reference": True, "word_timings": True}


def timed_transcript(entries, text_field, duration, expected_words):
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Missing timed transcription entries: {text_field}")
    times = []
    texts = []
    previous_end = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid timed transcription entry: {text_field}")
        text, start, end = (entry.get(field) for field in (text_field, "start", "end"))
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing timed transcription text: {text_field}")
        if (
            any(type(value) not in (int, float) for value in (start, end))
            or not previous_end <= start <= end <= duration
        ):
            raise ValueError(f"Invalid transcription timing: {text_field}")
        times.append((start, end))
        texts.append(text)
        previous_end = end
    if words(" ".join(texts)) != expected_words:
        raise ValueError(f"Timed transcription did not match the normalized reference: {text_field}")
    return times


def integer_value(value, *, protobuf):
    return type(value) is int or (protobuf and type(value) is float and value.is_integer())


def context_observation(context, *, protobuf=False, duration_ms=None):
    version = context.get("schema_version") if isinstance(context, dict) else None
    if not integer_value(version, protobuf=protobuf) or version != 2:
        raise ValueError("Missing or invalid speech context schema")
    if context.get("status") != "complete" or context.get("unavailable", []) != []:
        raise ValueError("Required speech context analyzers did not complete")
    tracks = ("emotions", "vocal", "sounds")
    if context.keys() - {"schema_version", "status", "unavailable", *tracks}:
        raise ValueError("Unexpected speech context fields")
    for track in tracks:
        spans = context.get(track)
        if not isinstance(spans, list):
            raise ValueError(f"Missing speech context track: {track}")
        for span in spans:
            fields = {"label", "start_ms", "end_ms"}
            if track == "sounds":
                fields.add("score")
            if not isinstance(span, dict) or span.keys() != fields:
                raise ValueError(f"Invalid speech context span: {track}")
            label, start, end = (span.get(field) for field in ("label", "start_ms", "end_ms"))
            valid_times = all(integer_value(value, protobuf=protobuf) for value in (start, end))
            if not isinstance(label, str) or not label.strip() or not valid_times or not 0 <= start < end:
                raise ValueError(f"Invalid speech context span: {track}")
            if duration_ms is not None and end > duration_ms:
                raise ValueError(f"Speech context span exceeds recording duration: {track}")
            if track == "sounds":
                score = span.get("score")
                if type(score) not in (int, float) or not 0 <= score <= 1:
                    raise ValueError("Invalid sound confidence")
    return {"schema_version": 2, "status": "complete", "tracks": ["emotions", "sounds", "vocal"]}


def grpc_recording_observation(response, expected_words, *, server=Server.RUST):
    from google.protobuf.json_format import MessageToDict

    server.check_annotations(list(response.entities), list(response.topics))
    if response.model != RECORDING_MODEL or response.language != "en":
        raise ValueError("Unexpected gRPC recording model or language")
    if not expected_words or words(response.text) != expected_words:
        raise ValueError("gRPC recording did not match the normalized reference")
    if response.duration_ms <= 0 or response.processing_ms < 0 or not response.segments:
        raise ValueError("gRPC recording has no valid duration or segments")
    segment_text = []
    previous_segment_end = 0
    has_timing_span = False
    for segment in response.segments:
        if not segment.text.strip() or not previous_segment_end <= segment.start_ms <= segment.end_ms <= response.duration_ms:
            raise ValueError("Invalid gRPC segment timing")
        previous_segment_end = segment.end_ms
        segment_text.append(segment.text)
        aligned_words = []
        previous_word_end = segment.start_ms
        for word in segment.words:
            if (
                not word.word.strip()
                or not segment.start_ms <= word.start_ms <= word.end_ms <= segment.end_ms
                or word.start_ms < previous_word_end
            ):
                raise ValueError("Invalid gRPC word timing")
            if word.HasField("confidence") and not 0 <= word.confidence <= 1:
                raise ValueError("Invalid gRPC word confidence")
            aligned_words.append(word.word)
            previous_word_end = word.end_ms
            has_timing_span |= word.end_ms > word.start_ms
        if words(" ".join(aligned_words)) != words(segment.text):
            raise ValueError("gRPC word timings do not match their segment text")
    if words(" ".join(segment_text)) != expected_words:
        raise ValueError("gRPC segments do not match the reference")
    if not has_timing_span:
        raise ValueError("gRPC recording has no positive word timing interval")
    if not response.HasField("speech_context"):
        raise ValueError("gRPC recording is missing requested speech context")
    context = context_observation(
        MessageToDict(response.speech_context), protobuf=True, duration_ms=response.duration_ms,
    )
    return {
        "model": response.model,
        "language": response.language,
        "matches_reference": True,
        "word_timings": True,
        "context": context,
    }


def grpc_speech(synthesis, wire, model, voice=""):
    audio = synthesis.Synthesize(wire.SynthesizeRequest(model=model, voice=voice, input=SPEECH_TEXT), timeout=30)
    rates = set()
    non_silent = False
    final = False
    for chunk in audio:
        if final or len(chunk.audio) % 4:
            raise ValueError("Invalid gRPC audio frame or audio after final")
        rates.add(chunk.sample_rate)
        non_silent |= any(chunk.audio)
        final = chunk.is_final
    if not non_silent or not final or len(rates) != 1 or 0 in rates:
        raise ValueError("gRPC synthesis did not complete as a non-silent float32 stream")
    return {"sample_rate": rates.pop(), "final": final}


def observe_grpc(address, fixture=None, *, tls=False, api_key=None, chatterbox=False):
    import grpc

    from vox.grpc import vox_pb2 as wire
    from vox.grpc import vox_pb2_grpc as services

    if api_key and not tls:
        raise ValueError("An API key requires TLS")
    if tls:
        credentials = grpc.ssl_channel_credentials()
        if api_key:
            credentials = grpc.composite_channel_credentials(credentials, grpc.access_token_call_credentials(api_key))
        connection = grpc.secure_channel(address, credentials)
    else:
        connection = grpc.insecure_channel(address)

    with connection as channel:
        health = services.HealthServiceStub(channel).Health(wire.HealthRequest(), timeout=10)
        models = services.ModelServiceStub(channel).List(wire.ListModelsRequest(), timeout=10)
        synthesis = services.SynthesisServiceStub(channel)
        voices = synthesis.ListVoices(wire.ListVoicesRequest(model=KOKORO_MODEL), timeout=30)
        speech = grpc_speech(synthesis, wire, KOKORO_MODEL, "af_heart")
        extra = {"chatterbox_speech": grpc_speech(synthesis, wire, CHATTERBOX_MODEL)} if chatterbox else {}
        model_rows = [{field: getattr(row, field) for field in MODEL_FIELDS} for row in models.models]
        voice_rows = [
            {field: getattr(row, field) for field in (*VOICE_FIELDS, "model")}
            for row in voices.voices
        ]
        recording = {}
        if fixture is not None:
            transcription = services.TranscriptionServiceStub(channel)
            response = transcription.Transcribe(
                wire.TranscribeRequest(
                    audio=fixture.audio, model=RECORDING_MODEL, language="en",
                    word_timestamps=True, speech_context=True,
                ),
                timeout=GRPC_RECORDING_TIMEOUT,
            )
            recording["recording"] = grpc_recording_observation(response, fixture.expected_words, server=fixture.server)
        return {
            "health": health.status,
            "models": model_discovery(model_rows, chatterbox=chatterbox),
            "filtered_voice": preset_discovery(voice_rows, grpc=True),
            "speech": speech,
            **extra,
            **recording,
        }


def differences(left, right, path=""):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            field = f"{path}.{key}" if path else key
            if key not in left or key not in right:
                yield field
            else:
                yield from differences(left[key], right[key], field)
    elif left != right:
        yield path


def main():
    parser = argparse.ArgumentParser()
    subcommands = parser.add_subparsers(dest="action", required=True)
    capture = subcommands.add_parser("capture")
    capture.add_argument("--server", choices=[server.value for server in Server], default=Server.RUST.value)
    capture.add_argument("--host", default="127.0.0.1")
    capture.add_argument("--http-port", type=int, default=11435)
    capture.add_argument("--grpc-port", type=int, default=9090)
    capture.add_argument("--tls", action="store_true", help="Use HTTPS and gRPC over TLS")
    capture.add_argument("--chatterbox", action="store_true", help="Require Chatterbox discovery and default synthesis")
    capture.add_argument("--fixture", type=Path)
    capture.add_argument("--reference", type=Path, help="UTF-8 expected transcript for the public fixture")
    compare = subcommands.add_parser("compare")
    compare.add_argument("python", type=Path)
    compare.add_argument("rust", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        if bool(args.fixture) != bool(args.reference):
            parser.error("--fixture and --reference must be used together")
        api_key = os.environ.get("VOX_CONTRACT_API_KEY")
        if api_key and not args.tls:
            parser.error("VOX_CONTRACT_API_KEY requires --tls")
        if api_key and any(not 33 <= ord(character) <= 126 for character in api_key):
            parser.error("VOX_CONTRACT_API_KEY must contain only visible ASCII without spaces")
        fixture = None
        if args.fixture:
            filename, audio = load_recording_fixture(args.fixture)
            fixture = RecordingFixture(filename, audio, load_reference(args.reference), Server(args.server))
        options = {"tls": args.tls, "api_key": api_key, "chatterbox": args.chatterbox}
        print(json.dumps({
            "http": observe_http(args.host, args.http_port, fixture, **options),
            "grpc": observe_grpc(f"{args.host}:{args.grpc_port}", fixture, **options),
        }, sort_keys=True))
        return 0
    python, rust = (json.loads(path.read_text()) for path in (args.python, args.rust))
    changed = list(differences(python, rust))
    print(json.dumps({"different_fields": changed}))
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
