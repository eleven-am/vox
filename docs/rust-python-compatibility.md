# Python to Rust Vox compatibility

The deployment baseline is the digest-pinned Python Vox v0.2.137 image used
by the [paired comparison harness](../experiments/speech-cuda/vox-compare/README.md).
The old server source is available at `1a1d78a` in Git. The shared
[protobuf schema](../proto/vox.proto) and
[conversation events](conversation-events.md) describe the client contract.

## Replacement behavior

| Surface | Rust behavior |
| --- | --- |
| HTTP, gRPC, and RTC authorization | Clients present service credentials through ISIS. Browser WebRTC and PCM WebSockets use one-time ISIS socket tokens. Service clients send ISIS Bearer credentials on upgrade. Update older SDKs before switching their endpoint. |
| Transcription | Parakeet provides plain JSON, text, verbose JSON with word and segment timings, streaming, and gRPC. A supplied language hint is echoed. Automatic language labeling and exact Python segment boundaries are not guaranteed. |
| Synthesis | The bundle provides Kokoro and Chatterbox Turbo, HTTP WAV, MP3, PCM, FLAC and Opus, and gRPC float32 PCM. Validate configured presets and pronunciation in the languages your clients use. |
| Entity and topic extraction | The legacy text analyzer is retired. Verbose HTTP, streaming and RTC, and gRPC keep their entity and topic fields empty. The gRPC `Annotate` RPC returns an empty response. Speech context remains available independently. |
| Model catalog and residency | The Rust catalog is bundled and immutable. Model IDs and versions outside the bundle, adapter installation, deletion, and resident-worker cache trimming differ from Python. Idle Chatterbox can unload and reload. |
| Saved voices | Use `vox import-python-voices` with a read-only snapshot and a separate Rust voice store. Verify each selected voice through synthesis. |

## Acceptance

The isolated browser SDK and aiortc 1.16 connection checks previously passed
against `ce1a402`. aiortc 1.14 connected but failed to open the data channel
in both offer modes. Check whether a client uses that version. Repeat the
checks with the candidate image and its ISIS socket-token flow.

Before switching endpoints, compare the pinned Python release and the Rust
candidate using the same recording and client configuration. Check Readable
upload transcription and MP3, Ferret model and voice discovery, and a live
call with speech context through the actual clients. On an isolated GPU check
concurrent recording and synthesis, final transcript delivery, barge-in,
worker recovery, and latency through audible playback. Use a separate test
voice store, including any saved voice relied on in production.

The [cutover card](rust-cutover.md) specifies how to stage GPU acceptance and
restore Python if the change fails.
