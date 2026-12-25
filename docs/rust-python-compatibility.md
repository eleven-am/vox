# Python to Rust Vox compatibility

The cutover criterion is changing only the Vox endpoints in unmodified
Readable and Ferret. Matching a route name or registering a gRPC service
does not establish that its inputs, errors, lifecycle, or defaults match.
The table describes source coverage; the verification section records what
actually ran. Neither is approval to cut over.

## Integrated application

`codex/rust-turn-replay` already contains the complete `codex/rust-stt` and
`codex/rust-tts` histories. The standalone Kokoro CUDA probe has no server
changes to import. See [build and image selection](rust-audio-api.md#build-and-image-selection)
for the single workspace and image family.

The serving path combines Parakeet for recordings and live STT, Kokoro for
default TTS, optional Chatterbox Turbo for voice cloning, Silero VAD and Smart
Turn for turn detection. Vox owns phrase-based synthesis, paced RTC playout,
barge-in, turn previews and confirmed spoken-prefix reporting. The app still
owns its agent and conversation history. The `compatibility` target adds the
text-annotation worker without creating another serving implementation. Speech context is native in
every image that carries its models.

The baseline sources are the [Python HTTP and WebSocket routes](../src/vox/server/routes),
[PondSocket gateway](../src/vox/server/pondsocket_gateway.py),
[protobuf](../proto/vox.proto), and [conversation events](conversation-events.md).
The isolated comparison harness pins Python Vox v0.2.137 by digest in
[`job.py`](../experiments/speech-cuda/vox-compare/job.py). Verify that baseline
against the configuration used by the consumers before interpreting differences.

| Python surface | Rust coverage in source | What prevents a drop-in claim |
| --- | --- | --- |
| `GET /health`, `/healthz`, `/v1/health`, `/readyz`; gRPC `Health` | Liveness aliases return `{"status":"ok"}`. Readiness reports unavailable default engines separately. | Verify actual worker recovery and probe status on both servers. Python probes its configured scheduler; Rust probes its default engines. |
| Authenticated HTTP, WebSocket, gRPC and PondSocket | Rust takes only the ISIS proxy's signed `x-isis-assertion` header on HTTP, WebSocket and gRPC, with the scope table in [the Rust API guide](rust-audio-api.md); browsers open `/v1/socket` with the single-use `socket_ticket` from `POST /v1/rtc/sessions`, or from `POST /v1/socket/tickets` for a PCM conversation. Python's bearer, header-key and query-key forms are not accepted. Rust's assembled HTTP server applies configured CORS to API and RTC routes, exposes `x-request-id`, and includes it on error responses. | Verify browser preflights and actual requests on Linux, plus rejected status/close payloads, query precedence and socket-ticket expiry with the fixed clients. |
| `vox serve` flags and environment | Rust takes Python's flags and environment variables. `--host` defaults to `127.0.0.1` where Python binds `0.0.0.0`: Rust refuses a non-loopback bind without `VOX_ISIS_AUDIENCE`, so the default without ISIS stays on loopback, and the container images pass `--host 0.0.0.0` and require ISIS. Rust refuses to start while `VOX_API_KEY`, `VOX_RTC_TURN_USERNAME` or `VOX_RTC_TURN_CREDENTIAL` is set. An unknown `--preload` model or `--preload-turn-detector` name is logged as a warning and skipped, as in Python. `--ttl` takes any number of seconds, and `VOX_PRELOAD_VAD` is read as Click reads a boolean flag. Every environment setting is checked before the listeners bind or any model loads, so an invalid value stops `vox serve` at once with the same message. | A deployment that relied on Python's `0.0.0.0` default without a key must pass `--host` and set `VOX_ISIS_AUDIENCE`. |
| `POST /v1/audio/transcriptions`; gRPC `Transcribe`, `Annotate` | HTTP JSON/text/`verbose_json` and gRPC transcription use one bounded recording decoder. Word timings reuse aligned tokens. Opt-in context uses the existing JSON/protobuf shape. Recording accepts finite temperature without changing the Parakeet decode; gRPC supports container hints and authenticates and admits unary requests before protobuf decoding. The `compatibility` target reuses Python's entity and topic extraction for HTTP verbose, gRPC transcription, and standalone `Annotate`. | These changes need Linux and isolated acceptance. Smaller decode windows can yield different segment boundaries. Rust reports a supplied language hint but does not detect a language label. The annotation worker stages Python's default English model; other languages use the existing fallback unless the corresponding model is installed. Rust caps annotation at 64 KiB, unary gRPC audio at the configured upload limit or 64 MiB (whichever is lower), and recording context at five minutes without truncating the transcription. |
| `POST /v1/audio/speech`; gRPC `Synthesize` | HTTP defaults to WAV, with incremental WAV/PCM/MP3 and complete FLAC/Ogg Opus; gRPC sends float32 PCM. Like Python, HTTP ignores request fields it does not use, clamps speed to 0.5–2.0, compares language tags without regard to case, waits for a free synthesis slot before answering 429, and reports Kokoro voice gender. Kokoro lists Python's English, Spanish, French, Hindi, Italian and Portuguese presets (not Japanese or Chinese; `em_santa`, speaker 53 only in later revisions of the voice table, is left out until the bundled revision is confirmed to contain it). The mounted Chatterbox reference uses Python's `reference` ID. Chatterbox accepts Python's `params.max_new_tokens` (1–4096) and `params.repetition_penalty` (0.01–10) on HTTP, gRPC, narration and conversation replies; Kokoro rejects any `params`. | Verify effective model/voice against deployment config, supported request parameters, errors, first audio, final chunks and format interoperability. |
| `GET/POST /v1/audio/voices`, `GET /v1/audio/voices/{id}/reference`, `DELETE /v1/audio/voices/{id}`; gRPC voice methods | Rust supports offline import of a Python snapshot. It preserves IDs, metadata, and WAV downloads, and new registrations accept Python metadata and bounded encoded audio. Chatterbox uses a separate reference excerpt. Reference download requires auth and is not cacheable. Both delete entry points require configured credentials and distinguish invalid empty IDs from missing voices. | Verify migration, synthesis, and revocation on isolated Linux. Rust caps new references at 8 MiB, preserves suitable WAV uploads, and converts other containers to 16 kHz mono. `reference_text` is retained but not used by Chatterbox. |
| `GET /v1/models`; gRPC `ModelService.List` | Both Rust transports use the configured model list and report the sum of each model's asset sizes. Transcription, synthesis, and voice discovery also use this catalog to distinguish missing models from installed models of the wrong type. The paired probe checks row shape, unique IDs, and the required STT/TTS types without assuming identical assets. | Python lists its installed catalog; Rust lists its bundle. Verify each consumer's configured IDs and the negative status cases in isolation. |
| `GET/DELETE /v1/models/{name}`, `POST /v1/models/pull` and gRPC model detail/management | Rust returns the `name`, `config`, and `layers` shape for bundled models, with the same digest and media type conventions and exact installed asset sizes. Aliases preserve the requested name. Pulling a bundled model reports success at once and an unknown name returns 404; delete still rejects changes to the immutable bundle. | Layer digests are the worker's pinned checksums; workers verify them at load. The Rust config describes its ONNX bundle, not Python adapter runtime metadata. Mutable installation and deletion are not yet supported; Linux and isolated acceptance must verify discovery. |
| `GET /v1/models/loaded`, `GET /v1/system/memory`, `POST /v1/models/unload_idle`; gRPC `ListLoaded` | Rust reports live workers, admitted references, startup and last-use times, device-wide free/total VRAM, and Linux current and peak process/worker/cgroup RAM. It can unload idle Chatterbox and reload it for the next request. `idle_trim_seconds` is zero because automatic cache trim is not enabled. | Per-worker VRAM is not attributed: HTTP reports null, and the unchanged protobuf uses its zero default. Parakeet and Kokoro stay warm. Requires Linux and isolated acceptance. |
| `POST /v1/system/trim`, `POST /v1/models/{name}/trim` | The idle request returns an empty `trimmed` list plus a memory snapshot. A nonresident bundled model is a successful no-op; a resident model explicitly rejects trim, and an unknown model returns 404. Neither route unloads workers. | No bundled Rust worker offers live cache reclamation while retaining weights. Confirm the no-op and rejection shapes on isolated Linux. |
| `/v1/audio/stream`; gRPC `StreamTranscribe` | Rust supports PCM16, optional rolling partials, word timings, and final speech context; gRPC also accepts PCM rate overrides, raw Opus and independently decodable container frames within one stream. | Requires Linux and isolated acceptance. Partial text and emission cadence are best effort and can differ from Python. Rust bounds PCM rates to 8–48 kHz and frames to two seconds (and 512 KiB for containers). |
| `/v1/audio/speech/stream` | Long-form WebSocket narration accepts config, text and end, then returns PCM16, MP3 or raw Opus with the existing ready/audio/progress/done events. | Requires Linux and isolated codec/lifecycle acceptance. Rust keeps grapheme boundaries and bounds input size; exact progress chunk boundaries can differ from Python. |
| `/v1/audio/transcriptions/stream` | Rust decodes PCM16 or separately encoded WAV, FLAC, MP3, Ogg, and WebM messages during upload. It emits progress and returns a final transcript with segments and optional words and speech context. | Needs Linux and isolated acceptance. Rust can coalesce progress updates from one message and emits only after decoding the corresponding audio. Parakeet uses bounded internal windows, so exact segment boundaries may differ. Rust returns a supplied language hint, not a detected label; context uses the recording analysis cap. |
| gRPC `Converse`, `RtcService`, `POST /v1/rtc/sessions`, PondSocket `/v1/socket`, RTC events and Opus | Rust has the existing SDK entry points, previews, cancellation, and confirmed spoken-prefix reporting on server-paced RTC. Opt-in final word timings reuse the committed Parakeet decode. Live finals and recording windows retry once after a recoverable Parakeet exit. A successful decode restores the worker's restart budget; another exit without a successful decode leaves STT unavailable. Speech context runs natively in the server on the CPU (SenseVoice-Small and CED-small), in the standard image as well as `compatibility`; only text annotation still uses the Python worker in `compatibility`. | Verify final words and real speech context through both consumers, defaults, event ordering, reconnect/replacement, post-recovery calls and recordings, audible playout, and resources. Without the speech-context models, the Rust server opens the session and reports speech context as failed with `speaker` and `sounds` unavailable, as Python does. |
| Logging, `X-Request-ID` and graceful shutdown | `VOX_LOG_LEVEL` and `VOX_LOG_FORMAT` accept Python's values and fall back the same way; plain and JSON lines use Python's layout and `rid`, and credential query parameters are redacted. HTTP keeps or generates the request ID, echoes it on every response, and logs one completion line per non-probe request, plus a failure line for panicked handlers. `SIGTERM`/`SIGINT` drain HTTP and gRPC for 30 seconds, end gRPC streams after Python's 5-second grace, and a second signal stops at once. | Rust timestamps are UTC, not local time. gRPC does not yet honor `x-request-id` metadata or log per-call lines as Python's interceptor does. WebSocket sessions end without a close frame, and RTC sessions are not closed explicitly before exit. |
| gRPC reflection | Rust serves unauthenticated v1alpha reflection from the shared protobuf and only advertises RTC on servers that mount it. | Verify with a dynamic client on Linux. Tonic returns a single descriptor per response, with imports fetched by filename, and closes reflection streams on an unknown symbol. Python serves dependency descriptors together and reports lookup errors in-band. |
| HTTP OpenAPI/docs | Rust serves the authenticated OpenAPI 3.1 description at `/openapi.json`. It distinguishes WebSocket protocols from ordinary HTTP and lists operations that reject model mutation without claiming support. | Linux route verification is pending. Rust does not yet serve FastAPI's Swagger UI, OAuth redirect helper, or ReDoc pages. |

## Verified on isolated Vox

The Linux WebRTC regression failed on the original distinct-ICE offer and
passed after the fix. On the 5060 Ti, the unchanged browser SDK (0.2.5 through
the server SDK 0.2.8) connected, received a remote audio track and opened its
data channel. The unchanged Rust server SDK (0.3.5) received an SDP answer to
the same captured browser offer; that probe did not own a media endpoint.
These checks ran against `ce1a402`, not a production deployment.

Both aiortc 1.16 offer modes (`BALANCED` and `MAX_BUNDLE`) completed signaling,
received a remote audio track, opened a data channel and closed cleanly. The
legacy aiortc 1.14 `BALANCED` offer also tested distinct initial ICE credentials:
Rust now answers and establishes the peer connection, but the data channel
still fails for both 1.14 modes. aiortc 1.14 keys its stream ID to the ICE role;
[aiortc 1.16](https://github.com/aiortc/aiortc/blob/1.16.0/docs/changelog.rst)
corrected the role handling. The successful 1.16 `BALANCED` run does not
prove full data-channel compatibility with the distinct-credential legacy offer.

## What remains before cutover

1. Run the actual unchanged Readable and Ferret builds against isolated
   `compatibility` Vox. Test whole-file transcription, a WebRTC call with
   speech context, configured model and voice discovery, and Readable MP3.
   A direct SDK probe is not a substitute. Determine whether any consumer
   actually uses aiortc 1.14 as a client before treating that gap as a cutover
   blocker.
2. Verify same-call continuation and real-speaker behavior with the exact
   candidate: no duplicate finals, preview revoke on resumed speech, genuine
   barge-in versus echo, and first audible reply. Run mixed recording, speech
   and call traffic to verify admission, memory use and worker recovery.
3. Keep the unsupported surfaces explicit. Prioritize only options used by
   real clients (such as structured transcripts or streaming operations).
   Decide separately whether to retain Python's mutable model management and
   memory endpoints.
   Keep saved voice migration separate from the connection and audio API test.

## Unchanged consumer contracts

- Readable source at
  [`499edbe`](https://github.com/eleven-am/readable/commit/499edbe6b066145404802c10ca2ea652d66689f3)
  uses Go RTC SDK 0.2.7 and the JS RTC client 0.2.5 range. Its upload client
  always sends the multipart `speech_context` boolean and expects JSON
  `text`. Article synthesis requests MP3 and removes optional ID3 metadata.
  Its call manager explicitly enables speech context and derives agent context
  from the returned emotion, vocal-event, and sound spans.
- Ferret source at
  [`654096a`](https://github.com/eleven-am/ferret/commit/654096ae5bba66f0ef7bba3601cb6f2fb866b027)
  uses RTC server 0.2.8 and client 0.2.5. Before starting a call it requires
  the configured STT model, TTS model and voice to be present in discovery.
  It requests speech context on every call and uses the returned spans in
  the agent. Its recording upload expects JSON `text`.

Speech context runs natively inside the Rust server on the CPU, with
SenseVoice-Small for emotion and vocal events and CED-small for sound tags;
the standard images ship both models and no Python is involved. Rust captures
up to 30 seconds of normalized, uncompressed VAD windows for enabled calls.
Uncovered gaps between those windows are zero-filled, as in Python's chunk
assembler, so the timeline is preserved but ambient sound during an
uncovered gap is not classified. No call audio leaves the process. Vox admits
one context analysis at a time; it does not wait for analysis before
barge-in. The final transcript can wait at most 750 ms for the v2 payload,
then reports failed tracks rather than inventing classification or blocking
further turns. A timed-out live request still holds the one analysis slot
until the analysis finishes or reaches its 12-second request deadline;
subsequent requests report unavailable context during that interval instead
of queueing. This is a delivery cap, not an endpointing rule. None of the
unchanged applications has been run against this candidate; measure
analysis success rate and first-reply latency on their actual calls before
enabling the image for them. Recording uploads reuse the same analyzer
without decoding audio twice. The recorder writes only new samples to a
private 16 kHz WAV, capped at five minutes (~9.2 MiB). The one analyzer slot
limits how much staged audio is analysed at once. Recording context can wait
up to 50 seconds; live calls do not queue behind it. A missing or busy
analyzer, failed spool, timeout, or recording over the cap returns failed
tracks without dropping text. Text-form responses reject the context option.

Rust validates requested conversation models against the installed bundle
before it opens a session or accepts a response override. For an invalid
replacement, it emits a recoverable `command_invalid` for the attempted
generation and preserves the active reply. Python may instead create the
replacement and report `response_failed` when its synthesis task acquires the
model. Paired client acceptance still needs to verify recovery from these
different failure sequences.

PondSocket session configuration now uses canonical-field precedence for
model, detector, profile, and policy aliases. The Rust acceptance test uses
the real JSON control channel to verify that mixed-field input still creates
a session with the selected model IDs and the expected 48 kHz PCM metadata.
It also exercises reply supersession, commit, and PCM output with mixed root
and nested reply fields on the PondSocket PCM channel. Those checks do not
establish SDP or WebRTC media parity; the browser SDK probe and the unchanged
applications must still exercise those paths.

Live final transcripts carry the configured conversation language rather
than an empty string. A response-scoped language override does not change it.
Effective `response.created` output echoes the Chatterbox `params` that were
set (`max_new_tokens`, `repetition_penalty`), or an empty object. Conversation and realtime STT enrich
completed transcripts through the compatibility image's existing annotation
worker. The live annotation budget is 750 ms after transcript finalization
begins. It runs in parallel with speech context and does not gate barge-in.
Busy, unavailable or late annotation is omitted without losing the text. A
new completed turn can flush an older pending final without metadata to
preserve delivery order. This does not change turn endpointing.

## Required acceptance runs

1. Run Linux workspace checks, then compare the pinned Python and candidate
   Rust images in isolation. Record the image digests, model IDs, fixture
   identities, response statuses and headers, field presence, and stream
   termination. Ignore only explicitly nondeterministic values such as IDs
   and timestamps; preserve units, monotonicity and ownership checks.
   The [wire comparison probe](../experiments/speech-cuda/vox-compare/README.md#wire-contract-probe)
   has paired isolated job recipes for the pinned Python server and Rust's
   `compatibility` image. It checks each server against the same independent
   recording transcript, with and without HTTP speech context and via unary
   gRPC with aligned words and speech context. It also checks
   filtered Kokoro voice discovery over HTTP and gRPC: the voice is a preset
   and the model is omitted when a filter already identifies it. Its output
   does not contain the recording, transcript, or context labels.
   Python's NeMo adapter can forward a word end beyond the segment duration;
   the probe rejects out-of-range timings on either server. Whether this
   occurs on the pinned public recording requires the isolated run.
2. Use unchanged Readable and Ferret builds, pinned to their current SDK
   versions. Change only the Vox endpoint, with equivalent test credentials
   and fixtures. Exercise each app's actual call sites and user flows rather
   than assuming that a direct SDK or curl smoke test represents them.
   The [voiced SDK probe](../experiments/speech-cuda/vox-compare/README.md#unchanged-sdks-connection-and-voiced-turn)
   can isolate a WebRTC regression earlier: it checks one reference-matched
   final, complete speech context, reply PCM on the browser track, and close.
   It does not test either app's history, agent, or real speaker playout.
3. Use separate voice storage or a copy of the references. Confirm that
   existing selections still play the correct voices, not merely that the
   endpoint returns audio. Verify references, deletion, and missing-voice
   errors without publishing the source audio.
4. On an isolated GPU, combine recording transcription, synthesis and a live
   call. Verify full-text delivery, no duplicate finals, previews revoked on
   resumed speech, genuine interruption versus echo or cough, saved spoken
   prefixes, worker recovery, and resource admission. Measure last word to
   first audible reply; do not use draft timing as a substitute.

Keep Python serving its existing consumers until the required acceptance
runs pass and any intentional incompatibilities have been agreed. This phase
does not deploy a replacement or modify either application.
