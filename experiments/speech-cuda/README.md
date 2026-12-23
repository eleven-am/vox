# Standalone speech CUDA probes

These are model experiments, not the Vox server. The first Kokoro-only probe
stays on `codex/kokoro-cuda-probe`; production Kokoro is owned by
[`vox-tts`](../../rust/vox-tts/README.md). For the integrated server, including
the bundled and speech-context targets, see the [Rust Vox build guide](../../docs/rust-audio-api.md#build-and-image-selection).

The probe image runs either model alone in Rust with Sherpa-ONNX 2.0.3 and ONNX Runtime 1.28.2. It contains no model weights, Python, PyTorch, or Vox dependencies. GitHub CI builds it; only a `speech-cuda-probes-vX.Y.Z` tag publishes the standalone GHCR package.

The job fetches the selected model into a temporary volume using `fetch-speech-model <model> /output/model` before running the probe with `<model> /output/model`. The downloads pin revisions and check SHA-256. Run the jobs sequentially on `talos-cluster-cp-0`, with the NVIDIA runtime, one GPU allocation, no retries, a deadline, and a writable `/output` volume. No production service is involved. The job checks free VRAM before launching and stops its own process if headroom falls below 768 MiB. The per-session CUDA memory arena limits are not whole-process VRAM limits.

- Pocket uses the [community FP32 export](https://huggingface.co/csukuangfj2/sherpa-onnx-pocket-tts-2026-01-26) and the included public demo reference (`bria.wav`), capped at three seconds. It generates the same sentence as the Kokoro probe, with a fixed seed and two flow steps. Warm timings include reuse of one voice embedding; first inference includes encoding the reference.
- Parakeet uses the [community FP16 export of NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/Yiivgeny/parakeet-tdt-0.6b-v3-sherpa-onnx-fp16) and Sherpa's [public example fixture](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/nemo-transducer-models.html), converted to 16 kHz. The probe checks the normalized transcript and the count, ordering, and bounds of token timestamps. This is offline transcription, not first-partial latency.

The probe reports model load, first inference, and the median of ten warm runs before profiling a separate inference. Each ONNX session must produce its own trace in the pinned Sherpa session creation order. Checked compute includes convolutions, matrix multiplies, attention, and recurrent operations. Small shape and bookkeeping operations need not run on the GPU. Missing traces or checked compute outside CUDA fail verification.

## Integrated Vox tests

The [Rust Vox workflow](../../.github/workflows/rust-stt.yml) builds `live-grpc-test`
once per replay run. The [Python/Rust replay client](vox-compare/README.md) layers
onto that tested image; it does not rebuild the server separately. On pushes to
`codex/rust-turn-replay`, CI validates both paths without publishing. A manual
run with no inputs runs the core checks only. Select at most one isolated
operation and dispatch it from `codex/rust-turn-replay`. `publish_live_grpc_v2` and
`publish_vox_comparison` keep their separate test tags; `prepare_rtc_sdk_binary`
stages a checksummed Linux binary without building replay images or publishing
to GHCR. None of these test targets is a production deployment.

## Real-time STT replay

`nemotron-replay` and `parakeet-replay` run separately, each with a model and fixture directory. CI converts the pinned [Nemotron 3.5 0.6B 160 ms export](https://huggingface.co/csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-2026-06-11) to FP16 while preserving Sherpa's FP32 tensor interfaces. The tagged CI run stores this conversion in a short-lived Actions artifact, not in GHCR. Verify its SHA256SUMS before launching the probe.

Both runs use the same individually hash-pinned clips from [LibriSpeech test-clean and test-other](https://huggingface.co/datasets/openslr/librispeech_asr) and [AMI headset recordings](https://huggingface.co/datasets/edinburghcstr/ami), eight each. CI verifies repeatable PCM and stores the fixture checksums and rendered WAVs in a short-lived artifact. A frame's RMS defines onset and end at the lower of 0.01 and 25% of the clip's peak 20 ms RMS. This preserves quieter clips at their original level and keeps interior pauses. The harness delivers each frame at the corresponding real-time deadline and measures wall time to the first matching leading word that is not subsequently revised and agrees with the final transcript. Only pre-end emissions count. Report miss counts alongside median and p90 on clips with a qualifying partial. Final word error rate sums word insertions, deletions, and substitutions across the reference words; it ignores case and punctuation except internal apostrophes.

Parakeet's baseline uses the default 1,500 ms opening window and a 700 ms stride. The aggressive schedule uses 320 ms then 160 ms, keeping the same 1,800 ms rolling tail after it fills. The replay scores the first word only; it retains the latest leading word after that region has left the rolling tail. Both schedules decode the whole clip at its end. Nemotron maintains streaming state and flushes its last chunk after the final frame. This measures the recognizers and Parakeet's opening/stride policy; it does not include Vox's VAD, endpointing, RTC, worker queue, or time to interruption.

The wrapper samples per-process GPU memory via NVML and peak RSS via procfs and records the container cgroup memory high-water mark. It covers warmup, replay, and the separate CUDA placement check. Per-process VRAM is sampled rather than an exact hardware high-water counter.

## Pocket vs Kokoro reply benchmark

The `publish_pocket_comparison` workflow-dispatch input on `codex/rust-turn-replay` publishes only the isolated `pocket-compare-<commit>` tag. Use its verified image digest. Before running any arm, stage the assets with `fetch-speech-model pocket /assets/pocket` and `fetch-speech-model kokoro /assets/kokoro`; the files and public Pocket reference are pinned and checksummed. Run these invocations in separate containers on the same isolated GPU, one at a time:

```sh
run-speech-probe tts-benchmark /assets/pocket pocket-2
run-speech-probe tts-benchmark /assets/pocket pocket-1
run-speech-probe tts-benchmark /assets/kokoro kokoro
```

The three arms use identical opening, names/numbers, and sustained reply texts, 24 kHz output and speed 1.0. Pocket uses Bria and a fixed seed; Kokoro uses `af_heart` and eSpeak NG. Each arm records cold model load, first native callback, first non-silent callback, completion, speech duration, and real-time factor. Kokoro timing includes phonemization. Exclude iteration 0 from warm summaries. Pocket's native decoder callback is not browser playout or live Vox first-audio latency. Separate processes provide per-arm RSS and VRAM attribution; require 6 GiB free before launch and abort only the benchmark if less than 2 GiB remains.

A pass requires correct CUDA placement, finite/non-silent 24 kHz audio, duration bounds, agreement between callback and returned sample counts, no callback PCM after cancellation, and a valid next reply on the same engine. The cut is requested at the first audible callback; it does not prove pre-audio cancellation or live barge-in. Matched WAVs from iteration 0 can be listened to for missing words and pronunciation; timing, level and duration checks are not a transcript or listening-quality gate. Do not select one flow step on speed alone. Retain the logs and WAVs only for the comparison, not in GHCR or the application.

On the RTX 5060 Ti, in three separate worker processes per arm, Kokoro produced first non-silent callbacks in about 174 ms for the opening and 257 ms for the sustained reply (warm medians). Pocket's two-step medians were 419 ms and 934 ms; it used about 1,132 MiB of sampled process VRAM versus Kokoro's 1,182 MiB. Keep Kokoro as the latency baseline. Shorter Pocket opening synthesis does not by itself establish reliable pronunciation or live reply parity.

### Fantine quality comparison

Use the [public Fantine reference](https://huggingface.co/kyutai/tts-voices/blob/main/vctk/p244_023_enhanced.wav), source SHA-256 `5f07d4e2a3f20a15572aae885156b43ef3fc12ef3812996fd135680d9956448b`. Stage the exact previously tested three-second, 24 kHz mono PCM16 `fantine.wav` (SHA-256 `4839f109cad9a3d3a6edca2c74690b3cadf7cb5183f72be1abc94cd371c84150`) alongside the Pocket model. To prepare the second excerpt, run:

```sh
ffmpeg -nostdin -n -ss 0.710 -i p244_023_enhanced.wav -t 3 -map_metadata -1 \
  -ac 1 -ar 24000 -c:a pcm_s16le -fflags +bitexact fantine-pause.wav
```

The pause excerpt spans 0.710–3.710 s of the source. Its final 70 ms peaks at −49.4 dBFS, compared with −9.7 dBFS in the original excerpt. The pause WAV SHA-256 is `ca25a3de16c70427c166ae763a90a046bd2276534f43fd3349a3cf97a152f1ea`; the bare PCM16 payload SHA-256 is `bbd5936b1eb4b60410c59700ee2fede80770264dfdb6a3020984800871819dba`. Verify the audio payload if container metadata differs. The two excerpts control for the speaker and duration, not for the words or audio in the reference.

```sh
run-speech-probe tts-benchmark /assets/pocket fantine-original
run-speech-probe tts-benchmark /assets/pocket fantine-pause
run-speech-probe tts-benchmark /assets/pocket fantine-pause-low-temp
run-speech-probe tts-benchmark /assets/kokoro kokoro-quality
```

The first two Fantine arms use two flow steps, seed 42, and Sherpa's default temperature of 0.7; the third changes only temperature to 0.3. All four arms render the same short reply, café sentence, and two-sentence reply. The existing arms keep their original fixtures. Each arm saves the first successful render as little-endian float32 PCM and a listening WAV from the **same render**. Fantine also saves `*.decoder.f32le` from the callbacks before Sherpa applies its default silence scaling; `*.f32le` is the returned PCM after scaling and before WAV conversion. This preserves the Pocket worker's silence scaling for the comparison instead of disabling it to make callback counts agree. Capture is off for warm timing runs. Use `ffplay -f f32le -ar 24000 -ac 1 <file>.f32le` to check for onset bursts and discontinuities. The capture is from a standalone Sherpa synthesis call, not WebRTC or the running Vox process.

Listen for roughness, missing words, and awkward sentence boundaries before comparing warm completion medians and sampled peak RAM/VRAM. Pocket's Vox worker waits for the full result, so benchmark completion is the closer latency measure; the first decoder callback is not first audio in a live call. The café sentence is the comparable reproduction; the two-sentence fixture is one benchmark call, not a replay of Vox's sentence splitting. Rerun a preferred candidate through live Vox separately before changing service defaults.

## Parakeet opening policy

The `parakeet-replay-vX.Y.Z` tag publishes the isolated `parakeet-replay-X.Y.Z` image and does not prepare a Nemotron model. One run replays all three Parakeet schedules with the same recognizer and clips. The 500/850 ms schedule counts from the RMS-marked onset, includes up to 300 ms of original pre-roll in the partial window, and uses the next 20 ms frame after 850 ms for its only possible retry. Zero or one word at the first scan stands in for an unresolved interruption candidate; a recent RMS speech check stands in for more detected speech. The 700 ms stride runs from the most recent decode, so the first steady scan is at 1,200 ms without the retry and 1,560 ms with it. Both baselines retain their historical trimmed-audio input, so this compares the combined opening policy rather than isolating pre-roll. Final decoding uses the same speech samples across all schedules. The report counts partial decodes, total audio reprocessed, and elapsed time spent in partial decoding; the last metric includes runtime overhead and is not GPU kernel time.

CI checks interruption decisions separately using Vox's existing detector, acoustic echo comparison, and reversible output hold. It compares final-only, early unguarded, and early echo-guarded decisions with scripted 500 ms and 850 ms hypotheses over public speech, a delayed copy of assistant audio, and synthetic brief noise. These fixtures assume VAD has already opened a candidate. They do not measure VAD false-trigger rates, ASR behavior on the interruption cases, or client playout. A nonzero false-cancel count is a reason not to ship, not a harness failure.
