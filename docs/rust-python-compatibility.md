# Python to Rust Vox compatibility

The cutover criterion is changing only the Vox endpoints in unmodified
Readable and Ferret. Matching a route name or registering a gRPC service
does not establish that its inputs, errors, lifecycle, or defaults match.
The inventory below describes the source implementations; it does not report
a successful isolated deployment or approve a cutover.

The baseline sources are the [Python HTTP and WebSocket routes](../src/vox/server/routes),
[PondSocket gateway](../src/vox/server/pondsocket_gateway.py),
[protobuf](../proto/vox.proto), and [conversation events](conversation-events.md).
The isolated comparison harness pins Python Vox v0.2.137 by digest in
[`job.py`](../experiments/speech-cuda/vox-compare/job.py). Verify that baseline
against the configuration used by the consumers before interpreting differences.

| Python surface | Rust coverage in source | What prevents a drop-in claim |
| --- | --- | --- |
| `GET /health`, `/healthz`, `/v1/health`, `/readyz`; gRPC `Health` | Liveness aliases return `{"status":"ok"}`. Readiness reports unavailable default engines separately. | Verify actual worker recovery and probe status on both servers. Python probes its configured scheduler; Rust probes its default engines. |
| Authenticated HTTP, WebSocket, gRPC and PondSocket | Bearer, header key, and HTTP query key support; ordinary gRPC uses headers. | Confirm rejected status/close payloads, query precedence and RTC ticket expiry with the fixed clients. |
| `POST /v1/audio/transcriptions`; gRPC `Transcribe`, `Annotate` | HTTP JSON/text and gRPC transcription use the same bounded long-recording decoder. Opt-in context is returned in JSON or the existing protobuf field. Parakeet automatically recognizes language regardless of the supplied hint. | `verbose_json`, optional word timestamps, decoder format hints and annotation are incomplete. Unary gRPC is limited to 16 MiB. Recording context is limited to 30 seconds; longer recordings are still fully transcribed. |
| `POST /v1/audio/speech`; gRPC `Synthesize` | HTTP defaults to WAV, with incremental WAV/PCM/MP3 and complete FLAC/Ogg Opus; gRPC sends float32 PCM. | Verify effective model/voice against deployment config, supported request parameters, errors, first audio, final chunks and format interoperability. |
| `GET/POST /v1/audio/voices`, `GET /v1/audio/voices/{id}/reference`, `DELETE /v1/audio/voices/{id}`; gRPC voice methods | Rust lists its own stored and preset voices. Reference download requires auth and is not cacheable. HTTP registration requires consent. The existing protobuf cannot carry that attestation. | Legacy IDs, references, metadata, input formats and limits do not carry over. gRPC `CreateVoice` explicitly rejects. Prove import of a consented, read-only snapshot into separate storage before claiming saved-voice compatibility. |
| `GET /v1/models`; gRPC `ModelService.List` | Both Rust transports use the actual configured model list. | Python lists its installed catalog; Rust lists its bundle. Verify the IDs actually configured in each consumer. |
| `GET/DELETE /v1/models/{name}`, `POST /v1/models/pull` and gRPC model detail/management | Both transports distinguish unknown models from bundled models. Pull ends with an explicit error and does not install. | No model manifest or mutable model store. Distinguish truthful bundled-mode behavior from compatibility. |
| `GET /v1/models/loaded`, `GET /v1/system/memory`, `POST /v1/system/trim`, `POST /v1/models/{name}/trim`, `POST /v1/models/unload_idle`; gRPC `ListLoaded` | Rust has internal admission, readiness and worker lifecycle controls, not Python's public management contract. | No matching residency/eviction responses. Do not invent memory figures or report unsupported no-ops as success. |
| `/v1/audio/stream`; gRPC `StreamTranscribe` | Basic PCM16 config/ready/audio/end and final transcript lifecycle; gRPC also accepts raw Opus packets. | Verify request limits and timing fields. Encoded containers, partials, word timestamps and context are not supported. |
| `/v1/audio/transcriptions/stream`, `/v1/audio/speech/stream` | Not ported. | These are standalone bidirectional operations, distinct from realtime STT and conversations. |
| gRPC `Converse`, `RtcService`, `POST /v1/rtc/sessions`, PondSocket `/v1/socket`, RTC events and Opus | Rust has the existing SDK entry points, previews, cancellation, and confirmed spoken-prefix reporting on server-paced RTC. Reaped Parakeet exits have a bounded retry for live finals. The `compatibility` target reuses the Python speech-context workers in a separate CPU process. | Verify real speech context through both consumers, defaults, event ordering, reconnect/replacement, post-recovery calls, audible playout, and resources. The standard Rust image still rejects speech context unless an analyzer is configured. |
| gRPC reflection; HTTP OpenAPI/docs | No equivalent Rust discovery verified. | Treat descriptors/docs as separate compatibility surfaces for dynamic clients and operator tooling. |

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

The isolated `compatibility` image pins and reuses the original SenseVoice
and YAMNet workers and reducer. Rust captures up to 30 seconds of normalized,
uncompressed VAD windows for enabled calls. Uncovered gaps between those
windows are zero-filled, as in Python's chunk assembler, so the timeline is
preserved but ambient sound during an uncovered gap is not classified.
No call audio leaves the process boundary except into a private temporary WAV
read by these local workers. Vox admits one context analysis at a time; it does
not wait for analysis before barge-in. The final transcript can wait at most
750 ms for the v2 payload, then reports failed tracks rather than inventing
classification or blocking further turns. A timed-out live request still
holds the one analysis slot until the worker replies or is stopped by its
12-second request deadline; subsequent requests report unavailable context
during that interval instead of queueing. This is a delivery cap, not an
endpointing rule. None of the unchanged applications has been run against
this candidate; measure analysis success rate and first-reply latency on
their actual calls before enabling the image for them. Recording uploads
reuse the same analyzer and timeline capture without decoding audio twice.
Recording context allows a longer analysis budget than live context; a missing
or overloaded analyzer or out-of-budget recording returns failed tracks, not
an empty success. Text-form responses reject the context option.

## Required acceptance runs

1. Run Linux workspace checks, then compare the pinned Python and candidate
   Rust images in isolation. Record the image digests, model IDs, fixture
   identities, response statuses and headers, field presence, and stream
   termination. Ignore only explicitly nondeterministic values such as IDs
   and timestamps; preserve units, monotonicity and ownership checks.
2. Use unchanged Readable and Ferret builds, pinned to their current SDK
   versions. Change only the Vox endpoint, with equivalent test credentials
   and fixtures. Exercise each app's actual call sites and user flows rather
   than assuming that a direct SDK or curl smoke test represents them.
3. Use separate voice storage or a copy of consented references. Confirm that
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
