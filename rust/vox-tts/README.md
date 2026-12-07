# Rust Vox synthesis

`vox::Vox` starts Parakeet and Kokoro on one CUDA device with one shared inference queue. Both model workers, the typed Rust service, the `vox check-models` diagnostic, and the gRPC conversation server are packaged by `rust/Dockerfile` into one image. The diagnostic requires both models and exits after startup validation. During use, failure or shutdown of one engine does not close the other's scheduler or worker.

## Live gRPC

Run `vox serve <parakeet-dir> <warmup-wav> <silero-onnx> <kokoro-dir> <smart-turn-onnx> <listen-address>` with pinned assets. Mount the Smart Turn v3.2 int8 model used by the [turn replay](../../experiments/speech-cuda/turn-replay/README.md). Startup verifies its hash and warms all three models. Start on loopback or configure `VOX_API_KEY`; use trusted TLS termination for traffic outside the host. There is no model download, WebRTC, WebSocket, HTTP transcription endpoint, or application migration in this slice.

The existing `vox.ConversationService/Converse` RPC accepts `session_update` first and then mono little-endian PCM16 packets up to 200 ms, including silence. Feed and read concurrently. The default profile supports English Parakeet, Silero, Smart Turn and Kokoro preset voices, with 8–48 kHz input and output at the negotiated rate. Custom numerical turn policy, other profiles, speech context, and word timestamps are unsupported. Stable partial transcripts are not published; the optional early decode supplies interruption evidence only.

Silero onset during an interruptible reply sends `audio_suspend` for that response. Matching evidence sends `audio_clear` and cancels that generation; weak or absent evidence releases the hold without losing queued frames. The client must implement suspend, resume and clear using the supplied IDs. The server paces emitted audio, but it does not observe client playout. A cancellation therefore returns `playout_unavailable`, not guessed spoken text. A stale generation cannot alter its replacement. A supersede that cannot reserve synthesis capacity returns `response_busy` and does not clear the active generation.

## Synthesize

The `Synthesizer` trait describes a loaded adapter: report capabilities, validate a request, prepare bounded pieces, and synthesize PCM for a piece. `Tts` owns buffering, admission, scheduling, and final output events. New models implement the same contract; Pocket and Chatterbox are not installed or implemented here.

- `Tts::open` returns independent text and audio handles. Send UTF-8 fragments up to 4 KiB, and consume audio events as they arrive. `flush_boundary` tells Vox the text so far is ready to speak even if more text may follow. `finish` flushes and closes the text stream. `Tts::from_text` uses the same path for a complete string up to 1 MiB. Longer text can be streamed.
- `Audio` contains ordered mono float PCM blocks at the reported sample rate. `Completed { samples }` is emitted once on success. A stream can return an error after emitting audio; downstream must treat those samples as partial output. Drop either unfinished handle to cancel. A GPU chunk already running finishes or times out; its output is discarded on cancellation.
- Kokoro v1.0 uses 24 kHz PCM and named English presets, defaulting to `af_heart`. American and British voices use their corresponding eSpeak NG dialect. Unsupported voice IDs, languages, and reference voices fail explicitly. eSpeak is a CPU frontend; Sherpa/ONNX runs the model on CUDA. It retains terminal punctuation for prosody, but its internal clause punctuation and pronunciation are not guaranteed equivalent to the Python adapter. Listen to the quality fixtures before changing defaults in an application.

## Assets and resources

Supply the Sherpa [Kokoro v1.0 FP32 assets at the pinned revision](https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/tree/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b): `model.onnx`, `voices.bin`, and `tokens.txt`. The worker hashes each before loading. Do not mix weights and voice tables from different exports. Supply the existing [Parakeet assets](../vox-stt/README.md) separately. Neither image build nor synthesis downloads weights. Use read-only, preferably local, asset mounts.

The shared queue alternates live STT finals and the first Kokoro audio of a reply when both are waiting. After three interactive pieces, it admits waiting background work. There is one non-preemptible inference at a time; follow-on speech, articles, and file transcription yield between their pieces. A slow output consumer holds its own bounded buffer, not the CUDA lane. The memory limits on ORT arenas are not process-wide VRAM limits.

## Verification

The combined Linux workflow builds and runs the workspace tests and checks that both model workers refuse to start without NVIDIA CUDA. On an isolated GPU, set `VOX_STT_CUDA_TEST_ASSETS` and `VOX_KOKORO_CUDA_TEST_ASSETS` to the verified asset directories, and `VOX_CUDA_TEST_BIN_DIR` to the directory containing both worker executables. From `rust/`, run `cargo test -p vox --release --test mixed_cuda -- --ignored --nocapture`. This exercises warm mixed load and reports the time from the fixture's input end to the live final and first audio for replies and articles. The fixture explicitly ends the input; last spoken word to final during a real call is a separate endpointing measurement. Sample process RSS, cgroup memory, and VRAM across repeated runs. Compare with current Vox on names, numbers, initials, abbreviations, and questions before judging voice parity.

For the gRPC integration test in the same suite, also set `VOX_SMART_TURN_TEST_ONNX` to the pinned model. It exercises a silence-delimited final, interruption of a real Kokoro reply, stale audio rejection, replacement, and admission cleanup. This does not measure when a browser's speakers went quiet.
