# Compatibility with the retired Python Vox

The retired Python Vox v0.2.137 image is the compatibility baseline used
by the [paired comparison harness](../experiments/speech-cuda/vox-compare/README.md).
The old server source is available at `1a1d78a` in Git. The shared
[protobuf schema](../proto/vox.proto) and
[conversation events](conversation-events.md) describe the client contract.

## Replacement behavior

| Surface | Vox behavior |
| --- | --- |
| HTTP, gRPC, and RTC authorization | Clients present service credentials through ISIS. Browser WebRTC and PCM WebSockets use one-time ISIS socket tokens. Service clients send ISIS Bearer credentials on upgrade. Update older SDKs to send ISIS credentials. |
| Transcription | Parakeet provides plain JSON, text, verbose JSON with word and segment timings, streaming, and gRPC. A supplied language hint is echoed. Automatic language labeling and exact Python segment boundaries are not guaranteed. |
| Synthesis | The bundle provides Kokoro and Chatterbox Turbo, HTTP WAV, MP3, PCM, FLAC and Opus, and gRPC float32 PCM (default), MP3 and Ogg Opus. Validate configured presets and pronunciation in the languages your clients use. |
| Entity and topic extraction | The legacy text analyzer is retired. Verbose HTTP, streaming and RTC, and gRPC keep their entity and topic fields empty. The gRPC `Annotate` RPC returns an empty response. Speech context remains available independently. |
| Model catalog and residency | The Vox catalog is bundled and immutable. Model IDs and versions outside the bundle, adapter installation, deletion, and resident-worker cache trimming differ from the retired Python Vox. Idle Chatterbox can unload and reload. |
| Saved voices | Use `vox import-python-voices` with a read-only snapshot and a separate Vox voice store. Verify each selected voice through synthesis. |

## Acceptance

Vox replaced the retired Python Vox, and this document records the
compatibility it keeps. Before relying on a surface listed above, check it
with the actual clients: Readable upload transcription and MP3, Ferret model
and voice discovery, and a live call with speech context. On an isolated GPU,
check concurrent recording and synthesis, final transcript delivery,
barge-in, worker recovery, and latency through audible playback. Browser
clients on aiortc 1.14 connect but fail to open the data channel in both offer
modes, so check which version a client uses. Use a separate test voice store,
including any saved voice relied on in production.
