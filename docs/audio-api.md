# Vox HTTP audio

The Vox server exposes the OpenAI Audio request shapes using local Vox models.
HTTP and the existing live conversation gRPC service share one runtime and
one CUDA scheduler. Recording transcription and HTTP narration use background
admission; they do not get the live conversation slots. No cloud API is called.

## Build and image selection

The [Cargo workspace](../rust/Cargo.toml)
builds one `vox` server with the STT and TTS crates and their worker binaries.
Build on Linux with the [Vox workflow](../.github/workflows/rust.yml)
and [Dockerfile](../rust/Dockerfile). Every push to `main` and every pull request
that touches the server checks formatting and clippy; a pull request then builds
the `release` target once for amd64, which runs the tests and checks the model
bundle, and checks that the GPU acceptance test binaries and the Chatterbox
worker build. The publishable test images are built on a manual run. The
[CI workflow](../.github/workflows/ci.yml) decides which of these tiers a change
needs and reports one `ci-ok` check, which passes only when every needed tier
passed. The serving targets package the same HTTP, gRPC and WebRTC server.

| Target | Use |
| --- | --- |
| `bundled` | Standard standalone image. Includes Parakeet, Kokoro, Chatterbox Turbo, Silero, Smart Turn and the SenseVoice-Small and CED-small speech-context models. Run `vox serve`. |
| `compatibility` | Alias of `bundled` for existing compatibility workflows. |
| `service` | `bundled` without the model weights, including the Chatterbox worker. Mount the models at `/opt/vox/models` and run `vox serve`. |
| `vox` | Runtime without the bundled model weights. Mount assets and run `vox serve --models <dir>`. |
| `release` | CI build target derived from `bundled`. Publish the explicitly selected `bundled` target for deployment. |

The runtime targets run as the non-root user `vox` (UID 10001) and start
`vox serve --host 0.0.0.0`, so the container **requires `VOX_ISIS_AUDIENCE` and `VOX_ISIS_TRUSTED_PROXIES`**;
without it the server refuses to start. They expose HTTP on 11435 and gRPC
on 9090, keep `VOX_HOME` (saved voices) in the volume `/home/vox/.vox`, and
report container health from `GET /v1/health`. [rust/compose.yaml](../rust/compose.yaml)
runs the `bundled` target with a GPU, both ports and a named volume:

```sh
VOX_ISIS_AUDIENCE=https://vox.example VOX_ISIS_TRUSTED_PROXIES=10.244.0.0/16 docker compose -f rust/compose.yaml up --build
```

The [Chatterbox worker](../rust/vox-chatterbox/README.md) builds in its own
Cargo workspace. The [standalone CUDA probes](../experiments/speech-cuda/README.md)
are not alternative serving builds. The [compatibility inventory](python-compatibility.md)
tracks the remaining compatibility work.

## Start the server

`vox serve` takes Python Vox's flags: `--port` (HTTP, default 11435),
`--grpc-port` (default 9090, `0` disables gRPC), `--host` (default
`127.0.0.1`, where Python binds `0.0.0.0`; a non-loopback address needs
`VOX_ISIS_AUDIENCE` and `VOX_ISIS_TRUSTED_PROXIES`, so the default without ISIS stays on loopback), `--device` (`auto` or `cuda`; `cpu` and `mps` are refused),
`--ttl` (Chatterbox idle seconds, default 300, `0` keeps it warm; env
`VOX_CHATTERBOX_IDLE_SECONDS`), `--preload <model>` (repeatable; env
`VOX_PRELOAD`), `--preload-vad` and `--preload-turn-detector`. As in Python, an
unknown `--preload` model or turn detector is logged as a warning and skipped.
`--max-loaded`
and `--idle-trim-ttl` are accepted for compatibility; all three bundled models
stay resident. `--models` (env `VOX_MODELS`, default `/opt/vox/models`) names a
directory with `parakeet/`, `kokoro/`, `chatterbox/` and `smart-turn.onnx`.
Register one protected ISIS resource at the Vox public origin root. Set
`VOX_ISIS_AUDIENCE` to that exact origin and `VOX_ISIS_ISSUER` to the HTTPS
issuer URL (default `https://isis.maix.ovh`). Put public health endpoints on
a separate gateway route. Keep `GET /v1/socket` behind ISIS and enable
WebSocket upgrades with ext_authz in the upgrade filter chain. Preserve the
public path and method and the client’s `Connection`, `Upgrade` and
`Sec-WebSocket-Protocol` headers through the ISIS check. The gateway must
apply ISIS’s request header replacements and removals. Redact the protocol
header from logs at every hop before the gate. Disable retries of the
authorization check and upgrade. See the [ISIS v0.0.30 socket setup](https://github.com/eleven-am/isis/blob/v0.0.30/README.md#one-time-websocket-tokens).

Services may call Vox directly over a protected connection using
`Authorization: Bearer <ISIS access token>` in HTTP headers, gRPC metadata
or the WebSocket upgrade. Vox verifies the access token type, signature,
issuer, expiry and audience. Obtain a signed access token for
`VOX_ISIS_AUDIENCE` (for example `https://vox.horus.maix.ovh`) even when
dialing `vox-service.vox.svc.cluster.local:9090`. Personal keys and browser
socket tokens still require the gateway. Vox accepts OAuth access tokens for
both services and users (authorization-code grants). Both paths use the same
scope table.

Direct verification uses neither introspection nor a replay store. A copied
or revoked Bearer token remains usable until expiry, including clock leeway.
Issue short-lived tokens and restrict direct access with network policy or
mutual TLS.

If `x-isis-assertion` is present, Vox ignores `Authorization` completely.
Only the assertion can identify the caller or grant permissions. An invalid
assertion or untrusted assertion peer fails without a Bearer fallback.

ISIS forwards a signed `x-isis-assertion` for service OAuth credentials
and personal keys. Interactive sessions receive HTTP 403 (gRPC
`PERMISSION_DENIED`). Each assertion needs a replay ID and must match the
request method and public URL. Route gateway HTTP and gRPC at the same scheme,
host, and port configured as `VOX_ISIS_AUDIENCE`. Preserve the original
method and path, including the gRPC service and method path. HTTP `HEAD`
uses the corresponding `GET` route's capability. A gateway assertion
for that request must bind to `HEAD`.

The SDK uses a 30-second clock leeway. Run one Vox replica because the
replay store is local to the process and shared by HTTP and gRPC.

| ISIS scope | Operations |
| --- | --- |
| `vox:transcribe` | Recording and streaming transcription, gRPC annotation |
| `vox:speak` | Speech synthesis and voice listing |
| `vox:converse` | Live conversations, RTC sessions and the WebSocket control upgrade |
| `vox:admin` | Voice creation, deletion and reference download, model mutations and system trim |
| Any of the four | Model listing, details and loaded status, system memory, OpenAPI and gRPC reflection |

`VOX_ISIS_TRUSTED_PROXIES` must list the Envoy Gateway peer networks
as comma-separated CIDRs when a listener binds off loopback. Use the
gateway pod or service addresses Vox actually sees. This setting restricts
only peers presenting assertions. Direct Bearer requests can come from any
peer. Terminate public TLS at the gateway and protect internal connections
carrying credentials.

Vox fetches signing keys from `/.well-known/jwks.json` at the configured
issuer. When signing keys or replay protection are unavailable, gated calls
answer 503 (gRPC `UNAVAILABLE`). `/health` stays public and reports
`detail: "isis keys not loaded"` when the keys are unavailable.

Vox checks the credential when a stream opens. Connected streams can outlive
its expiry, and each new connection needs a valid credential. Without
`VOX_ISIS_AUDIENCE`, the listeners must bind to loopback and voice storage is
off. `VOX_CORS_ORIGINS` controls browser cross-origin access independently
of ISIS admission. The credentialed examples go through the ISIS-fronted
origin (`https://vox.example`).

The application backend creates an RTC session with `POST /v1/rtc/sessions`
using its ISIS service access token with `vox:converse`. The response contains
the session ID and ICE settings. For the browser, authenticate and authorize
the user in the application first. Exchange that same backend service token
at ISIS for a one-time socket credential with `vox:converse` and the Vox
origin-root resource. Return only the socket credential and session details
to the browser over HTTPS with `Cache-Control: no-store`. Keep service
credentials on the backend. The [ISIS v0.0.30 exchange contract](https://github.com/eleven-am/isis/blob/v0.0.30/docs/contract.md#socket-token-exchange)
specifies the form fields and a [server-side example](https://github.com/eleven-am/isis/blob/v0.0.30/examples/socketclient/example_test.go)
shows the exchange.

Open `wss://vox.example/v1/socket` with `vox.v1` and
`isis.socket.<socket_token>` in the WebSocket subprotocol offer. The gateway
redeems the credential once within 60 seconds, removes it from the offer, and
forwards a request-bound assertion. Vox requires and selects `vox.v1`.
Vox refuses the upgrade if an ISIS socket credential is still in the offer.
Reconnect with a fresh socket credential even when the previous upgrade
failed. Service clients offer `vox.v1` and send their ISIS Bearer credential
in the `Authorization` header. Open loopback clients also offer `vox.v1`.
Existing RTC SDK versions that send `api_key` in the socket URL need an
updated transport before connecting through ISIS. A PCM conversation opens
the same socket with `vox:converse` and joins
`/conversation/{session_id}` without creating an RTC session. RTC sessions
can be attached only by the caller that created them.

TURN credentials follow coturn's
REST scheme: the username is `<expiry>:<subject>`, and the credential lasts
24 hours from issuance. TURN URLs require `VOX_RTC_TURN_SECRET`. Remove
`VOX_RTC_TURN_CREDENTIAL_TTL_SECONDS` from deployments because Vox
refuses this retired variable at startup.

With ISIS enabled, stored Chatterbox voices live in
`$VOX_HOME/voices` (default `~/.vox/voices`), as in Python Vox;
`VOX_VOICE_DIRECTORY` overrides the location. Without ISIS voice storage is
off; Vox creates a missing `$VOX_HOME`. A Chatterbox request without a voice
speaks with the default reference, which is also the `reference` voice ID, the
same ID Python uses. The bundled image ships Chatterbox Turbo's built-in voice as
`chatterbox/default-voice.wav` in the models directory, and Vox uses it unless
`VOX_CHATTERBOX_REFERENCE_WAV` names a different WAV (mono PCM16, 1 to
10 seconds). Chatterbox is selectable whenever such a default exists or voice
storage is configured. A models directory without the file, such as the mounted
directory of the weights-free `service` image, has no default: without
`VOX_CHATTERBOX_REFERENCE_WAV`, a request without a voice fails with a 400.
The directory must live on a private persistent volume for voices to survive
container replacement. An explicit `VOX_VOICE_DIRECTORY`'s parent must
already exist; Vox creates the
directory with mode 0700 and the SQLite database with mode 0600. Keep it
outside the model bundle and use one Vox instance per local database. A
configured `VOX_ISIS_AUDIENCE` is required even if both listeners use loopback.
The gRPC voice RPCs also refuse (`UNAVAILABLE`) when the gRPC
listener is embedded without ISIS. An empty deletion ID is
invalid; a missing saved voice is reported as not found.

Chatterbox Turbo handles English text and loads its own CUDA worker on the
first synthesis request. The worker starts outside the inference queue, so
live work can still run, though startup competes for the same hardware.
`VOX_CHATTERBOX_MIN_FREE_VRAM_MIB` and `VOX_CHATTERBOX_MIN_FREE_RAM_MIB` set
the minimum measured free memory before startup (defaults 6144 and 3072 MiB).
These are conservative admission floors, not peak measurements or hard memory
caps. Chatterbox refuses startup if it cannot measure sufficient headroom.
After `--ttl` seconds without pending phrases (default 300, Python's model
TTL), Vox stops the Chatterbox worker and the next request
reloads it. `--ttl 0` keeps Chatterbox warm: Vox starts loading it at startup
and never unloads it for idleness; `--preload chatterbox` only starts loading it
early. Parakeet and Kokoro remain warm. The Linux `measure_bundled_vox` workflow reports compressed
per-layer sizes without publishing the image.

`GET /v1/health`, `/health`, and `/healthz` report process liveness.
Use `/readyz` to check the default speech engines. It returns 503 with
`unhealthy_models` when a default engine is unavailable. Neither probe runs
inference. Optional Chatterbox does not affect readiness. See the
[Python compatibility inventory](python-compatibility.md) for what has
and has not been verified against the Python server.

## Logs, request IDs and shutdown

Vox writes logs to stdout. `VOX_LOG_LEVEL` is `DEBUG`, `INFO` (the default),
`WARNING` or `ERROR`; Python's numeric levels also work. `VOX_LOG_FORMAT` is
`plain`, `color`, `json` or `auto` (the default: `color` on a terminal,
otherwise `plain`). As in Python Vox, an unrecognized value falls back to the
default rather than failing. A plain line reads
`2026-12-23T10:15:00 INFO     vox.server.request [rid=4f1c2a9b7d3e] GET /v1/models -> 200 (2 ms)`;
a JSON line has the keys `ts`, `level`, `logger`, `message` and `rid`.
Timestamps are UTC. Libraries other than Vox log only warnings and errors.
As in Python Vox, the values of `api_key`, `access_token`, `client_token`,
`media_token` and `token` query parameters are replaced by `[REDACTED]` on
every line.

Every HTTP response, including errors, carries an `X-Request-ID` header. Vox
keeps a caller's non-blank `X-Request-ID` (trimmed) and otherwise generates 12
hex characters. The ID appears as `rid` on that request's log lines, and every
request except the health probes logs one completion line with its method,
path, status and duration. A request whose handler panics also logs an error
line `METHOD /path failed after N ms`; panicked and cancelled requests report
status 500. Query strings and credential headers are not logged. gRPC calls
do not yet read `x-request-id` metadata or log a completion line.

On `SIGTERM` or `SIGINT` both listeners stop accepting connections and
in-flight HTTP requests and gRPC calls get 30 seconds to finish (Python Vox's
default shutdown timeout). gRPC response streams still open 5 seconds after
the signal (Python's gRPC grace) end with `UNAVAILABLE`, which also ends
`Converse` and RTC signaling streams. A second signal stops waiting at once.
Vox then stops admitting work to its models and exits with status 0. Requests
still running at that point are cut off when the process exits. WebSocket
sessions are not part of the drain and end without a close frame when the
process exits.

## Discover the API

Fetch `/openapi.json` with any Vox scope for the [HTTP contract](../rust/vox-runtime/vox/src/http/openapi.json).
The document lists WebSocket entry points separately; use the
[conversation protocol](conversation-events.md) for signaling and event payloads.
gRPC v1alpha reflection accepts any Vox scope; discovering an RPC
does not authorize calling it.

The assembled HTTP server applies `VOX_CORS_ORIGINS` to both audio and RTC
routes. An allowed browser origin can read the `x-request-id` response header,
including on rejected requests.

## Discover models and voices

`GET /v1/models` lists configured models and their installed asset sizes.
`GET /v1/models/{name}` returns the model's config and layers, including the
filename, pinned SHA-256 digest (`sha256-…`), and size of each worker asset.
The gRPC model service uses the same catalog. Sizes describe files on disk,
not RAM or VRAM, and discovery does not start a GPU worker. Startup rejects
missing assets for configured models. Bundled models cannot be deleted at
runtime. Pulling a bundled model name or alias returns a single
`{"status":"success"}` record, as Python does for a model already present; an
unknown name returns 404.

For recording transcription, speech synthesis, and filtered voice discovery, a
model absent from the bundle returns HTTP `404` or gRPC `NOT_FOUND`. An installed
model of the wrong type returns HTTP `400` or gRPC `INVALID_ARGUMENT`. Neither
case falls back to the default model.

Live conversation setup also validates both requested models against the
bundle. An invalid per-response model override returns a recoverable
`command_invalid` for the attempted generation. If that command tried to
replace a reply, the active reply is left in place.

`GET /v1/models/loaded` and gRPC `ListLoaded` enumerate live model workers rather
than installed assets. `GET /v1/system/memory` reports device-wide free and total
VRAM when the driver provides them, plus current and peak RSS for the server
and each resident worker. Container memory is reported separately where
available. It does not attribute GPU memory to individual workers:
HTTP uses `null` for that measurement, and the existing gRPC number defaults to
zero. This is not a measurement of zero VRAM use.

`POST /v1/models/unload_idle` can release the Chatterbox worker without deleting
weights or voice data. It skips work in use, and the next request can reload the
worker. The default Parakeet and Kokoro workers stay warm. No bundled worker
supports trimming allocations while retaining its weights. `idle_trim_seconds`
is zero; the Chatterbox idle-unload timeout is a separate setting.
`POST /v1/system/trim`
with `{"min_idle_seconds":0}` returns an empty `trimmed` list and the memory
snapshot. A named trim reports success only if that model is bundled and not
resident; it rejects a resident model without stopping it and returns 404 for
a model the bundle does not hold.

`GET /v1/audio/voices` lists the Kokoro presets and, where configured, saved
Chatterbox IDs and the mounted reference. Add `?model=<Vox model ID>` to list
only that model's voices.

## Transcribe a recording

`POST /v1/audio/transcriptions` takes multipart `file` plus an optional
`model` (defaults to `parakeet-stt:tdt-0.6b-v3`) and `response_format`
(`json`, `text`, `verbose_json`, or `vtt`). The default response is `{"text":"…"}`. Use the whole
recording, including M4A or MP4 with a supported audio track. Vox stages the
compressed upload into a private, seekable temporary file; the recording
engine decodes and stitches it in bounded windows. It does not wait for live
turn detection.

The last window of a file uses up to 15 seconds of real audio ending at EOF.
Recording streams use the same rule within their configured window size,
including at chunk checkpoints. Each checkpoint commits a seam before
Vox knows whether more audio will arrive. Restoring full context there
can increase decoding work for streams requesting more than one second
of overlap. Vox reconciles words on the recording clock.

At EOF Silero checks the last window for a trailing pause. Vox omits words
starting in that pause and clips a stretched final word only if it ends
more than 112 ms past the detected boundary (one Parakeet timing step plus
one Silero frame). The recording duration stays unchanged. Without a
detected speech boundary, Vox retains the transcript. A faint or very short
final word after a pause of 400 ms or longer may be lost if Silero misses it.

Set `VOX_MAX_UPLOAD_BYTES` for the file-size limit (default 512 MiB; maximum
16 GiB). There are two concurrent upload/transcription slots and a five-minute
upload deadline. Place the process temporary directory on a volume with
adequate space. Uploads are removed when the request ends. A decode error
does not return a partial transcript as success.
If the Parakeet worker exits and can be restarted, Vox waits up to eight
seconds for it to become ready and retries the current window once. Already
committed text is not decoded or emitted again. This applies to recording
uploads and the recording WebSocket; partial live scans do not retry.

Unary gRPC `Transcribe` uses that configured limit up to 64 MiB per recording.
It authenticates and admits at most two transcription-service requests before
decoding their protobuf bodies. Audio is staged to disk before model work.
Use HTTP multipart or the recording WebSocket for files above the unary cap.

Parakeet uses automatic recognition even when a client supplies a language
hint. The verbose response and gRPC transcription report a supplied language
hint; without one they do not claim a detected language. `verbose_json`
includes segment timings by default. Request `word`, `segment`, or both with
`timestamp_granularities[]`; gRPC recording transcription uses `word_timestamps`.
Word bounds are derived from aligned token times and model token durations
when available, not an independent acoustic measurement of word endings.
As in Python Vox, the verbose segment's empty token list and zero confidence
statistics are schema placeholders, not measurements.
No extra inference runs for timestamps. As in Python's Parakeet adapter,
recording requests accept finite `temperature` values without changing the
decode. gRPC accepts an optional `format_hint` for the supported file containers;
an empty hint and HTTP uploads use automatic detection. Prompts, diarization,
and SSE transcription are not supported. `stream=false` is the HTTP default.

Use `response_format=vtt` for WebVTT subtitles. The response has content type
`text/vtt; charset=utf-8` and starts with `WEBVTT` followed by a blank line.
Cues have no identifiers and always use `HH:MM:SS.mmm` timestamps. The header
is the entire response for an empty transcript. Vox collapses blank lines in
cue text and turns any run of two or more hyphens before `>` into a single
`->` arrow. Other `>` characters, `<` and `&` are escaped as `&gt;`, `&lt;`
and `&amp;` after line wrapping. Each escaped character counts as one displayed
Unicode scalar value toward the 42-character line limit.

Vox uses both segment and word timings for WebVTT regardless of
`timestamp_granularities[]`. Vox wraps whole words across recognition window boundaries into
cues of up to seven seconds with up to two lines of 42 Unicode scalar values
per line. An oversized word stays unbroken on its own line. A word lasting
more than seven seconds gets its own cue. A gap strictly greater than 1,000 ms
between words forces a new cue, measured in samples. Each cue starts at
its first word's start and ends at its last word's end. As in `verbose_json`,
file-relative timestamps round down to whole milliseconds. Leading silence
and gaps between cues stay clear.

If a retained word lacks its end time, Vox omits word timings for that
segment. WebVTT requires timings for every nonempty segment and returns
HTTP 500 if any are missing. A word with zero duration may share a cue
with other words. A cue that still has no positive duration in milliseconds
returns HTTP 500. Vox never pads a cue.
`speech_context=true` with `vtt` returns HTTP 400, as do `srt` and unknown
transcription formats.

Entity and topic extraction has been retired. Verbose HTTP responses,
final streaming and RTC transcripts, and gRPC transcription retain the
`entities` and `topics` fields as empty lists. gRPC `Annotate` returns an
empty successful response for an admitted caller. The protobuf schema retains
the original field numbers and RPC. Plain JSON and text transcription keep
their existing response shapes.

Speech context runs inside the server on the CPU, with no Python worker and
no `VOX_SPEECH_CONTEXT_*` settings. It is on when the models directory holds a
`speech-context/` directory (`sense-voice/` for SenseVoice-Small emotion and
vocal events, `sounds/` for CED-small sound tags and the AudioSet ontology);
the `bundled` and `compatibility` images ship it. The server loads both models
at startup and fails to start if the directory is incomplete. One analysis runs
at a time; a turn that arrives while another is analysing, or that misses its
live budget or the 12-second request deadline, returns failed context tracks. A
track whose model fails is reported unavailable while the other track is kept.
Without the directory, requested context is reported as failed.

The sound reducer's frame and peak score thresholds (0.15 and 0.25) were tuned
for CED-small on ESC-50, scoring every clip with the shipped pipeline
(0.96 s frames, 0.48 s hop, the reducer's top-three rule, run joining and
ancestor suppression) and sweeping both thresholds offline. Fold 1 (400 clips)
chose the values; fold 2 (400 clips) held them out. Of each fold's clips, 312
carry a label the reducer can report; the other 88 (human-voice categories and
the five with no clean AudioSet class) measure only stray spans. Recall is the
share of the 312 with a span for a class mapped to the clip's label; false
spans are spans per clip for classes unrelated to it. The unconstrained best
recall (0.01 and 0.05) is 0.853 on fold 1 but with 6.3 false spans per clip;
the earlier YAMNet values (0.05 and 0.2) give 0.792 and 3.06. The chosen pair
was the one with the fewest false spans that keeps recall at or above 0.75:
0.750 and 1.88 on fold 1, and 0.683 and 1.89 on fold 2 (0.744 and 3.18 with
the old values), with 2.2 spans per clip on the 88 unreportable clips (4.2
before). Raising the thresholds trades recall of brief sounds, which only the
peak threshold admits, for fewer spurious tags; ESC-50 recordings contain
background classes beyond their label, so the false-span figures are relative,
not absolute.

Recording speech context uses the audio already decoded for transcription.
It stages at most five minutes of mono PCM16 in a private temporary WAV and
waits at most 50 seconds for analysis. An over-limit or unavailable analysis
returns failed context tracks; it does not truncate the transcript.

## Transcribe live audio

Connect to `/v1/audio/stream` and send `config`. After `ready`, send binary
mono PCM16 at the configured sample rate (default 16 kHz), then send `end`
to flush the last transcript and receive `done`. gRPC `StreamTranscribe`
also accepts raw Opus packets and separately decodable container frames in
the same stream. A gRPC PCM frame can override the configured rate (8–48 kHz).
An encoded frame is limited to 512 KiB and two seconds of decoded audio.

Final transcripts are authoritative for each detected utterance.
`partials` enables optional rolling decodes using background GPU admission:
under backlog, Vox can skip a partial rather than delay a final. The
`partial_window_ms` and `partial_stride_ms` defaults are 1500 and 700
respectively, with each configurable from 250 to 10000 ms. Those values
control provisional inference, not when a turn ends. Request
`include_word_timestamps` for alignment and `speech_context` for the
final v2 context payload. When context is requested but not available,
the final contains failed context tracks without discarding the transcript.

## Transcribe a recording over a WebSocket

Connect to `/v1/audio/transcriptions/stream` with the same ISIS identity (`vox:transcribe`). Send a
`config` message, wait for `ready`, and send audio as binary messages. The
default is mono PCM16 at 16 kHz, with complete samples in every message.
Set `input_format` to `wav`, `flac`, `mp3`,
`ogg`, or `webm` to send encoded audio; each message must be independently
decodable. Use the multipart route if you have one file that needs seeking
or can't fit in one message.

`chunk_ms` and `overlap_ms` control progress checkpoints and default to 30 and
1 seconds. Parakeet still uses bounded internal inference windows; checkpoint
windows end at the configured sample position, independent of message boundaries.
Vox sends `progress` while receiving audio, with uploaded and processed
durations in milliseconds. One message can advance several checkpoints and
report their cumulative count. Send `{"type":"end"}` to receive one `done` message containing
the full text, its segments, and requested `word_timestamps` or `speech_context`.
The route shares recording admission and the configured upload byte limit
with file transcription, bounds each message to 8 MiB and 120 seconds of
decoded audio, and closes idle sessions. Like the live transcription and
narration WebSockets, it sends a normal WebSocket close after its terminal
`done` or `error` message. An `error` message still means the operation failed;
the close code reports the transport shutdown, not the result.

## Narrate over a WebSocket

Connect to `/v1/audio/speech/stream` with the same ISIS identity (`vox:speak`). Send a `config`
message with optional `model`, `voice`, `language`, `speed`, `chunk_chars` and
`response_format` (`pcm16`, raw `opus`, or `mp3`). Wait for `ready`, send
`text` messages, then send `end`. Vox starts synthesis after `end`, sends
`audio_start` before binary audio, publishes `progress` as each text chunk
completes, and sends `done` after the encoder flushes. Opus binary messages
are individual 20 ms packets, not an Ogg stream. A disconnected client stops
the narration and releases its response slot.

The route buffers at most 1 MiB of text and uses the same bounded background
synthesis queue as HTTP narration. `chunk_chars=0` keeps one progress unit;
the engine still splits long text internally to fit its inference limits.
For other caps, Vox prefers sentence, clause, and word boundaries without
splitting graphemes. Exact chunk boundaries can differ from Python.

## Generate speech

`POST /v1/audio/speech` takes JSON `input`, plus optional `model`, `voice`,
`speed`, `language`, and `response_format`. The defaults are
`kokoro-tts:v1.0`, `af_heart`, speed 1, and WAV. Use model
and voice IDs from Vox, not OpenAI model IDs. Select
`chatterbox-tts-turbo:0.1.7` with voice `reference` when a default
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

HTTP speech and gRPC Synthesize buffer each Kokoro phoneme sequence until
its PCM is complete. If the worker exits mid-piece, Vox discards incomplete
samples, waits up to eight seconds for the restart and queues that piece
once more. Previously delivered audio is never replayed. A listener may
hear a gap covering the restart, queue and synthesis time. If recovery fails,
check the HTTP transfer error or the final gRPC status before using the file.
This recovery does not apply to WebSocket narration, Converse or RTC.

### gRPC speech formats

`vox.SynthesisService/Synthesize` accepts a `format` on the request. Omit
it for the original mono float32 little-endian PCM stream at 24 kHz.

| SpeechFormat | Audio bytes | sample_rate |
| --- | --- | --- |
| `SPEECH_FORMAT_PCM` (0) | Float32 PCM | 24000 |
| `SPEECH_FORMAT_MP3` (1) | MP3 at 128 kb/s | 24000 |
| `SPEECH_FORMAT_OPUS` (2) | Ogg Opus | 48000 |

Unknown values return `INVALID_ARGUMENT`. Check the echoed `format` on
each `AudioChunk` before decoding. Older servers return PCM even if the
request asks for compression. Feed the bytes in order to one decoder.
Chunks can split frames or Ogg pages. Both encoders stream while synthesis
runs. Only the last chunk sets `is_final`. Treat a failed RPC as partial
audio, even if earlier chunks played. An error discards the chunk held back
to mark the end (up to 8 KiB for compressed audio). An encoded stream that
cannot produce or deliver another chunk within 30 seconds stops with
`DEADLINE_EXCEEDED`. A stalled client sees that status when it resumes reading.

## Chatterbox voice cloning

`POST /v1/audio/voices` accepts multipart `name`, `audio_sample` and optional
`language`, `gender`, and `reference_text`. gRPC `CreateVoice` registers a voice
through the same operation from `name`, `audio`, `language`, `gender` and
`reference_text`; it requires ISIS like `DeleteVoice` and ignores
`format_hint`, since the decoder detects the container.
The sample can be a WAV at 8–48 kHz or another supported recording format
such as FLAC, MP3 or M4A. It must contain 1–30 seconds of audible audio and
fit within 8 MiB. Upload only a recording you have permission to use for synthesis.
Vox preserves supported WAV uploads and canonicalizes other formats to mono
16 kHz WAV for downloads. Chatterbox uses only a separate excerpt of at most
ten seconds, the loudest window of the upload; it accepts and stores the reference
text but does not condition on it. The registry
holds up to 128 voices.

```sh
curl -H "Authorization: Bearer $ISIS_KEY" \
  -F 'name=My narrator' -F 'audio_sample=@reference.wav;type=audio/wav' \
  https://vox.example/v1/audio/voices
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
Vox clients that use string IDs. Existing voice SQLite databases are upgraded
in place; saved IDs and reference WAVs stay the same. Omitting the model in
HTTP selects Kokoro.

To migrate saved voices from the retired Python Vox, use a **private,
read-only snapshot** of the Python store's `voices/` directory and a separate
destination voice directory. The import needs no GPU and does not change the snapshot:

```sh
vox import-python-voices /snapshot/voices /voices
```

The importer preserves the short IDs, original WAV downloads, and metadata.
For Chatterbox it prepares a mono PCM16 excerpt of up to ten seconds from
each supported reference. It accepts WAVs of 1–30 seconds at 8–48 kHz, with
up to eight channels. A bad input or conflicting ID rolls back the batch;
rerunning an identical snapshot does not duplicate rows. Run it before
starting the destination server, point `VOX_VOICE_DIRECTORY` at the destination,
and verify representative voices afterwards. The same saved reference
does not guarantee identical audio between the retired Python engines and Vox.

The HTTP speech voice object follows OpenAI's shape. Voice registration is
a Vox extension. The registry is shared by clients
holding `vox:admin` on this instance; it does not provide tenant
isolation. Do not mount the SQLite database on a shared multi-writer volume.

## Browser conversation

The Vox server accepts the existing RTC bootstrap at `POST /v1/rtc/sessions`
and the PondSocket control route `/v1/socket`, channel `/rtc/{session_id}`.
Backend applications can instead use `RtcService.CreateSession` and
`RtcService.Control`. Assistant audio and microphone audio use WebRTC Opus;
native data-channel messages carry events, not audio bytes. See
[conversation events](conversation-events.md) for signaling and preview
semantics. Guarded WebSocket upgrades that send `Origin` must send exactly
one real origin. Vox accepts the registered public origin or an explicit
`VOX_CORS_ORIGINS` entry. Open loopback mode also accepts the matching
HTTP origin for `localhost`, `127.0.0.1`, or `[::1]`, including the port.
The HTTP CORS wildcard does not grant WebSocket access, and `Origin: null`
is refused. Service clients may omit `Origin`. Set `VOX_RTC_UDP_BIND` to
choose a server bind address instead of automatic UDP addresses and ports.

Browser clients can negotiate the `vox-control` data channel. After the ICE
path and channel connect, Vox sends `rtc.control.ready` and closes the setup
WebSocket. Use the data channel for call control, including hang-up and
signaling a replacement peer for an in-band ICE restart. Vox keeps the
old media path until the replacement is ready. If the media path or control
channel fails, the creator has 15 seconds to rejoin the same session through
`/v1/socket` with a fresh ISIS socket credential. An admitted rescue gets a
separate 15-second restart deadline. Vox closes the rescue socket after the
same peer's ICE restart and `vox-control` handoff complete. WebSocket events
emitted before the rescue join is acknowledged are not replayed. See the
[data-channel control and rescue contract](conversation-events.md#data-channel-call-control-and-rescue).

Set `include_word_timestamps` on a conversation session to receive `words`
on the completed transcript, in session-relative milliseconds. Vox uses
the same Parakeet result that supplies the committed text. This does not
run another decode or attach word timings to a preview. The default is off.

For an isolated speaker check, use `examples/rtc-browser-client/` with
**Smart Turn (Vox)**. Serve that folder over HTTP(S), for example with
`python3 -m http.server 8000`. For an open loopback Vox, set the Vox HTTP
base and allow the page’s origin in `VOX_CORS_ORIGINS`. For protected Vox,
serve the example from the application and set its **Application backend
path** to a same-origin POST endpoint. That endpoint must return the RTC
bootstrap fields plus `vox_origin` and the fresh `socket_token`. The
example opens its WebSocket at that backend-provided origin. If the
application is served from a different origin, list the application's
origin in `VOX_CORS_ORIGINS`. Vox returns HTTP 403 for upgrades from a
separate application origin that is absent from the list.

Check that speaker playback completes without mic speech,
short interruptions do not clear a response, and real barge-in does. For a
latency comparison, keep the same backend model, voice and playback path and
pair previews on/off on the same recorded inputs. Compare last word to first
audible reply, not the timestamp of an early draft or the first RTP silence
packet. Report cutoffs and wrong final transcripts separately.

On cancellation, Vox WebRTC reports a conservative assistant prefix through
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
    base_url="https://vox.example/v1",
    api_key=os.environ["ISIS_KEY"],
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
        input="This is an isolated Vox test.",
        response_format=fmt,
    ) as response:
        response.stream_to_file(f"speech.{fmt}")
```

Run the ignored Linux `http_audio` test with `VOX_HTTP_TEST_ASSETS`,
`VOX_HTTP_TEST_SILERO`, and `VOX_CUDA_TEST_BIN_DIR` pointed at the bundled
assets, Silero file and CUDA workers. Make the OpenAI SDK available to `python3`
and put `ffmpeg` and `curl` on PATH. The test keeps a gRPC call open during
the SDK file upload and HTTP synthesis. It checks the reference transcript,
complete reply audio, and return of recording, call, and synthesis capacity
after disconnect. This checks concurrent service use, not simultaneous GPU
kernels or audible browser playout.
The `compatibility-test` Docker target packages this test with public fixtures.
Run the ordinary Linux workspace tests for HTTP parsing, authentication,
encoder response headers, and cancellation before the isolated GPU test.

The ignored Linux `voices` test uses the same three asset variables plus
`VOX_VOICE_TEST_REFERENCE_A` and `VOX_VOICE_TEST_REFERENCE_B` pointing to
distinct samples. It tests HTTP and gRPC registration, recreation of the
runtime over the same store, HTTP and live gRPC synthesis, and revocation.
The isolated `voice-test` image bundles the models and sets the three
asset paths. Mount the two test references read-only; do not put
them in the image.
