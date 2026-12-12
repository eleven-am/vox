# Rust Vox HTTP audio

The Rust server exposes the OpenAI Audio request shapes using local Vox models.
HTTP and the existing live conversation gRPC service share one runtime and
one CUDA scheduler. Recording transcription and HTTP narration use background
admission; they do not get the live conversation slots. No cloud API is called.

## Start the server

The existing `vox serve` and `vox serve-bundled` commands still take the gRPC
listen address as their final argument. `VOX_HTTP_LISTEN` defaults to
`127.0.0.1:11435`. If either listener binds a non-loopback address, configure
`VOX_API_KEY` and terminate TLS on a trusted proxy. Supply it with
`Authorization: Bearer …` or `X-API-Key`; the same check applies to both
transports. There is no API for issuing keys.

On `serve-bundled`, set `VOX_VOICE_DIRECTORY` to enable stored Chatterbox
voices, or `VOX_CHATTERBOX_REFERENCE_WAV` to mount a consented default as
`configured`. The bundled model is selectable only when a reference or voice
storage is configured. The bundle never contains a speaker reference.
The directory must live on a private persistent volume for voices to survive
container replacement. Its parent must already exist; Vox creates the
directory with mode 0700 and the SQLite database with mode 0600. Keep it
outside the model bundle and use one Vox instance per local database. A
configured `VOX_API_KEY` is required even if both listeners use loopback.

Chatterbox Turbo handles English text and loads its own CUDA worker on the
first synthesis request. The worker starts outside the inference queue, so
live work can still run, though startup competes for the same hardware.
`VOX_CHATTERBOX_MIN_FREE_VRAM_MIB` and `VOX_CHATTERBOX_MIN_FREE_RAM_MIB` set
the minimum measured free memory before startup (defaults 6144 and 3072 MiB).
These are conservative admission floors, not peak measurements or hard memory
caps. Chatterbox refuses startup if it cannot measure sufficient headroom.
After `VOX_CHATTERBOX_IDLE_SECONDS` without pending phrases (default 60),
Vox stops its worker and the next request reloads it. Parakeet and Kokoro
remain warm. The Linux `measure_bundled_vox` workflow reports compressed
per-layer sizes without publishing the image.

`GET /v1/health`, `/health`, and `/healthz` report process liveness.
Use `/readyz` to check the default speech engines. It returns 503 with
`unhealthy_models` when a default engine is unavailable. Neither probe runs
inference. Optional Chatterbox does not affect readiness. See the
[Python compatibility inventory](rust-python-compatibility.md) for what has
and has not been verified against the Python server.

## Discover models and voices

`GET /v1/models` returns the configured Parakeet, Kokoro, and (if enabled)
Chatterbox engines using the Vox model-list response shape. A missing size is
reported as `0`; discovery does not start a GPU worker. `GET /v1/audio/voices`
lists the Kokoro presets and, where configured, saved Chatterbox IDs and the
mounted reference. Add `?model=<Vox model ID>` to list only that model's voices.

## Transcribe a recording

`POST /v1/audio/transcriptions` takes multipart `file` plus an optional
`model` (defaults to `parakeet-stt:tdt-0.6b-v3`) and `response_format`
(`json` or `text`). The default response is `{"text":"…"}`. Use the whole
recording, including M4A or MP4 with a supported audio track. Vox stages the
compressed upload into a private, seekable temporary file; the recording
engine decodes and stitches it in bounded windows. It does not wait for live
turn detection.

Set `VOX_MAX_UPLOAD_BYTES` for the file-size limit (default 512 MiB; maximum
16 GiB). There are two concurrent upload/transcription slots and a five-minute
upload deadline. Place the process temporary directory on a volume with
adequate space. Uploads are removed when the request ends. A decode error
does not return a partial transcript as success.

Parakeet uses automatic recognition even when a client supplies a language
hint. Prompts, word timestamps, diarization, subtitle formats, `verbose_json`, and SSE
transcription are not supported. `temperature=0` and `stream=false` are
accepted defaults.

## Generate speech

`POST /v1/audio/speech` takes JSON `input`, plus optional `model`, `voice`,
`speed`, `language`, and `response_format`. The defaults are
`kokoro-tts:v1.0`, `af_heart`, speed 1, and WAV. Use model
and voice IDs from Vox, not OpenAI model IDs. Select
`chatterbox-tts-turbo:0.1.7` with voice `configured` when a default
reference is mounted; omitting the voice selects that same reference.
Stored voices may instead be selected by ID, as described below.
The speed range is 0.5–2.0.

Formats are `mp3`, `wav`, `pcm` (24 kHz mono signed PCM16, little-endian),
`flac`, and `opus` (Opus in Ogg). As in Python Vox, WAV, PCM, and MP3 are
delivered incrementally whether or not the request sets `stream`. The WAV
header uses an unknown-length marker. FLAC and Ogg Opus complete first;
completed files use temporary storage and a 256 MiB cap.
There are four HTTP speech response slots, held until the response ends or
is discarded. Speech request input and response preparation have separate
five-minute deadlines. After streaming starts, a 30-second wait for the next
audio packet ends the stream. If synthesis fails after audio has started, the stream fails;
the preceding audio is partial. `stream_format=audio` is supported; SSE,
and voice instructions are not.

## Chatterbox voice cloning

`POST /v1/audio/voices` accepts multipart `name`, `audio_sample` and
`consent_attested=true`. The sample must be a mono signed PCM16 WAV at
8–48 kHz, with 1–3 seconds of audible audio and at most 512 KiB. Upload only
a recording you have permission to use for synthesis. Vox stores the validated
recording, not a separate model. The registry holds up to 128 voices.

```sh
curl -H "Authorization: Bearer $VOX_API_KEY" \
  -F 'name=My narrator' -F 'audio_sample=@reference.wav;type=audio/wav' \
  -F 'consent_attested=true' http://127.0.0.1:11435/v1/audio/voices
```

`GET /v1/audio/voices?model=chatterbox-tts-turbo:0.1.7` lists voice metadata and
never includes or links to the recordings. Authenticated
`GET /v1/audio/voices/{id}/reference` downloads a stored reference without
allowing caching. `DELETE /v1/audio/voices/{id}`
removes the stored reference. A synthesis that already acquired that
reference can finish; later requests (including replies on an existing live
call) cannot acquire it. Deletion does not erase past audio or backups.

Pass `"model":"chatterbox-tts-turbo:0.1.7","voice":{"id":"voice_…"}` to HTTP speech.
The same ID can be passed as a string to live gRPC in `voice` or to HTTP for
Vox clients that use string IDs. The existing Rust SQLite voice database is
reused as-is: saved names, IDs, and reference WAVs stay the same. This does
not import a Python voice store. Omitting the model in HTTP selects Kokoro.

The HTTP speech voice object follows OpenAI's shape. Voice registration is
a Vox extension that accepts an explicit consent attestation instead of
OpenAI's separate consent-recording ID. The registry is shared by clients
authenticated with this instance's API key; it does not provide tenant
isolation. Do not mount the SQLite database on a shared multi-writer volume.

## Browser conversation

The Rust server accepts the existing RTC bootstrap at `POST /v1/rtc/sessions`
and the PondSocket control route `/v1/socket`, channel `/rtc/{session_id}`.
Backend applications can instead use `RtcService.CreateSession` and
`RtcService.Control`. Assistant audio and microphone audio use WebRTC Opus;
native data-channel messages carry events, not audio bytes. See
[conversation events](conversation-events.md) for signaling and preview
semantics. Configure `VOX_CORS_ORIGINS` for the cross-origin browser test, and
`VOX_RTC_UDP_BIND` to choose a server bind address instead of automatic UDP
addresses and ports. Keep the API key on the application's backend in deployed
clients.

For an isolated speaker check, use `examples/rtc-browser-client.html` with
**Smart Turn (Rust)**. Check that speaker playback completes without mic speech,
short interruptions do not clear a response, and real barge-in does. For a
latency comparison, keep the same backend model, voice and playback path and
pair previews on/off on the same recorded inputs. Compare last word to first
audible reply, not the timestamp of an early draft or the first RTP silence
packet. Report cutoffs and wrong final transcripts separately.

On cancellation, Rust WebRTC reports a conservative assistant prefix through
`response.spoken_text.resolved`. It counts PCM accepted by the paced RTC
sender before clear, not audio queued for synthesis or confirmed playback at
the listener's speakers. It can reuse the loaded Parakeet for one bounded
partial-span decode on otherwise available GPU capacity. It never waits for
that decode to clear audio or release the next user final. Plain gRPC without
server-observed playout reports `playout_unavailable`.

The worker considers at most three seconds of captured PCM from the
unfinished span; captures that exceed this limit are discarded. The optional
decode shares the existing non-preemptible CUDA worker, so work that arrives
after a decode starts can still contend for the GPU.

## OpenAI SDK verification

On an isolated GPU deployment, point an unmodified SDK at the HTTP listener.
Use a sufficiently long public recording to exercise more than one decode
window. The SDK and Vox use the local key, not an OpenAI key:

```python
import os
from pathlib import Path

from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:11435/v1",
    api_key=os.environ["VOX_API_KEY"],
)

with Path("recording.m4a").open("rb") as audio:
    transcript = client.audio.transcriptions.create(
        file=audio, model="parakeet-stt:tdt-0.6b-v3"
    )
assert transcript.text.strip()

for fmt in ("mp3", "wav", "pcm"):
    with client.audio.speech.with_streaming_response.create(
        model="kokoro-tts:v1.0",
        voice="af_heart",
        input="This is an isolated Rust Vox test.",
        response_format=fmt,
    ) as response:
        response.stream_to_file(f"speech.{fmt}")
```

Run the ignored Linux `http_audio` test with `VOX_HTTP_TEST_ASSETS`,
`VOX_HTTP_TEST_SILERO`, and `VOX_CUDA_TEST_BIN_DIR` pointed at the bundled
assets, Silero file and CUDA workers. Make the OpenAI SDK available to `python3`
and put `ffmpeg` and `curl` on PATH. The test exercises both listeners in one
process, including an SDK file upload, HTTP speech, and a gRPC turn with reply audio.
The `compatibility-test` Docker target packages this test with public fixtures.
Run the ordinary Linux workspace tests for HTTP parsing, authentication,
encoder response headers, and cancellation before the isolated GPU test.

The ignored Linux `voices` test uses the same three asset variables plus
`VOX_VOICE_TEST_REFERENCE_A` and `VOX_VOICE_TEST_REFERENCE_B` pointing to
distinct consented samples. It tests HTTP registration, recreation of the
runtime over the same store, HTTP and live gRPC synthesis, and revocation.
The isolated `voice-test` image bundles the models and sets the three
asset paths. Mount the two consented test references read-only; do not put
them in the image.
