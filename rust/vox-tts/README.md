# Rust Vox synthesis

`vox::Vox` starts Parakeet and Kokoro on one CUDA device with one shared inference queue. Both model workers, the typed Rust service, and the `vox check-models` diagnostic are packaged by `rust/Dockerfile` into one image. The diagnostic requires both models and exits after startup validation; there is no network server in this phase. During use, failure or shutdown of one engine does not close the other's scheduler or worker.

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
