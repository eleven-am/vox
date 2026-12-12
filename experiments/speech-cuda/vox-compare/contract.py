import argparse
import http.client
import json
import struct
import uuid
from pathlib import Path

import grpc

from vox.grpc import vox_pb2 as wire
from vox.grpc import vox_pb2_grpc as services


EXPECTED_MODELS = {"parakeet-stt:tdt-0.6b-v3", "kokoro-tts:v1.0"}
SPEECH_TEXT = "This is the Vox compatibility check."
MAX_FIXTURE_BYTES = 16 * 1024 * 1024


def request(connection, method, route, payload=None, headers=None, capture_limit=1024 * 1024):
    connection.request(method, route, body=payload, headers=headers or {})
    response = connection.getresponse()
    captured = bytearray()
    while block := response.read(64 * 1024):
        remaining = capture_limit - len(captured)
        if remaining:
            captured.extend(block[:remaining])
    return response.status, response.headers, bytes(captured)


def model_names(rows, name):
    names = {name(row) for row in rows}
    if not EXPECTED_MODELS <= names:
        raise ValueError(f"Missing comparison models: {sorted(EXPECTED_MODELS - names)}")
    return sorted(names & EXPECTED_MODELS)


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


def observe_http(host, port, fixture):
    connection = http.client.HTTPConnection(host, port, timeout=30)
    try:
        probes = {}
        for route in ("/health", "/healthz", "/v1/health", "/readyz"):
            status, _, body = request(connection, "GET", route)
            probes[route] = {"status": status, "body": json.loads(body)}
        status, _, body = request(connection, "GET", "/v1/models")
        if status != 200:
            raise ValueError(f"HTTP model discovery failed with {status}")
        models = model_names(json.loads(body)["models"], lambda model: model["name"])
        status, _, body = request(
            connection, "GET", "/v1/audio/voices?model=kokoro-tts%3Av1.0"
        )
        if status != 200 or not any(voice["id"] == "af_heart" for voice in json.loads(body)["voices"]):
            raise ValueError("Selected Kokoro voice is missing from filtered discovery")
        status, headers, audio = request(
            connection,
            "POST",
            "/v1/audio/speech",
            json.dumps({"input": SPEECH_TEXT, "model": "kokoro-tts:v1.0", "voice": "af_heart"}),
            {"Content-Type": "application/json"},
            capture_limit=64 * 1024,
        )
        if status != 200:
            raise ValueError(f"HTTP speech failed with {status}")
        speech = {
            "content_type": headers.get_content_type(),
            "attachment": headers.get("Content-Disposition"),
            **wav_observation(audio),
        }
        status, headers, mp3 = request(
            connection,
            "POST",
            "/v1/audio/speech",
            json.dumps({
                "input": SPEECH_TEXT,
                "model": "kokoro-tts:v1.0",
                "voice": "af_heart",
                "response_format": "mp3",
            }),
            {"Content-Type": "application/json"},
            capture_limit=64 * 1024,
        )
        if status != 200 or not (mp3.startswith(b"ID3") or mp3.startswith(b"\xff")):
            raise ValueError(f"Article MP3 synthesis failed with {status}")
        return {
            "probes": probes,
            "models": models,
            "filtered_voice_found": True,
            "speech": speech,
            "article_speech": {"content_type": headers.get_content_type()},
            **({"recording": observe_recording(connection, fixture)} if fixture else {}),
        }
    finally:
        connection.close()


def readable_recording_payload(fixture, boundary):
    with fixture.open("rb") as file:
        audio = file.read(MAX_FIXTURE_BYTES + 1)
    if not audio or len(audio) > MAX_FIXTURE_BYTES:
        raise ValueError("Expected a nonempty public fixture no larger than 16 MiB")
    filename = fixture.name
    if not filename or any(character in filename for character in '\r\n"'):
        raise ValueError("Invalid fixture filename")
    prefix = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode()
    fields = {
        "model": "parakeet-stt:tdt-0.6b-v3",
        "language": "en",
        "response_format": "json",
        "temperature": "0",
        "speech_context": "false",
    }
    suffix = "".join(
        f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}'
        for name, value in fields.items()
    )
    return prefix + audio + (suffix + f"\r\n--{boundary}--\r\n").encode()


def observe_recording(connection, fixture):
    boundary = uuid.uuid4().hex
    status, _, raw = request(
        connection,
        "POST",
        "/v1/audio/transcriptions",
        readable_recording_payload(fixture, boundary),
        {"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    if status != 200:
        raise ValueError(f"Readable-style transcription request failed with {status}")
    recording = json.loads(raw)
    transcript = recording.get("text")
    if not isinstance(transcript, str) or not transcript.strip():
        raise ValueError("Recording transcription did not deliver nonempty text")
    return {"keys": sorted(recording), "nonempty_text": True}


def observe_grpc(address):
    with grpc.insecure_channel(address) as channel:
        health = services.HealthServiceStub(channel).Health(wire.HealthRequest(), timeout=10)
        models = services.ModelServiceStub(channel).List(wire.ListModelsRequest(), timeout=10)
        audio = services.SynthesisServiceStub(channel).Synthesize(
            wire.SynthesizeRequest(model="kokoro-tts:v1.0", voice="af_heart", input=SPEECH_TEXT),
            timeout=30,
        )
        rates = set()
        samples = 0
        final = False
        for chunk in audio:
            if final or len(chunk.audio) % 4:
                raise ValueError("Invalid gRPC audio frame or audio after final")
            rates.add(chunk.sample_rate)
            samples += len(chunk.audio) // 4
            final = chunk.is_final
        if not samples or not final or len(rates) != 1:
            raise ValueError("gRPC synthesis did not complete as a float32 stream")
        return {
            "health": health.status,
            "models": model_names(models.models, lambda model: model.name),
            "speech": {"sample_rate": rates.pop(), "final": final},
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
    capture.add_argument("--host", default="127.0.0.1")
    capture.add_argument("--http-port", type=int, default=11435)
    capture.add_argument("--grpc-port", type=int, default=9090)
    capture.add_argument("--fixture", type=Path)
    compare = subcommands.add_parser("compare")
    compare.add_argument("python", type=Path)
    compare.add_argument("rust", type=Path)
    args = parser.parse_args()
    if args.action == "capture":
        print(json.dumps({
            "http": observe_http(args.host, args.http_port, args.fixture),
            "grpc": observe_grpc(f"{args.host}:{args.grpc_port}"),
        }, sort_keys=True))
        return 0
    python, rust = (json.loads(path.read_text()) for path in (args.python, args.rust))
    changed = list(differences(python, rust))
    print(json.dumps({"different_fields": changed}))
    return int(bool(changed))


if __name__ == "__main__":
    raise SystemExit(main())
