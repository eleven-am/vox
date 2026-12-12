# Chatterbox Turbo, isolated Rust CUDA probe

The standalone benchmark image is not the Vox server image. Both build the
same CUDA adapter crate in its own Cargo workspace, separate from Vox's
Sherpa/ONNX stack. It uses Resemble AI's MIT-licensed
Chatterbox Turbo ONNX revision `d21799bd0354adb85e348b8a0442a8405110a2cf`,
the `chatterbox-rs` 0.2.0 Rust crate, and the Linux ONNX Runtime 1.31.0
CUDA 12 build. Chatterbox uses the pinned NVIDIA cuDNN 9.28.1 runtime;
the Pocket and Kokoro baselines use the original Vox CUDA runtime. The
model weights are not embedded in the benchmark image. The serving bundle
includes the required weights but no voice references.
`bash /usr/local/share/vox-chatterbox/fetch.sh /models/chatterbox` fetches
and verifies just the required files (roughly 2.2 GB). Stage the existing
Pocket and Kokoro model folders under `/models` with the same model fetcher
used by the Rust Vox bundle.

Use an isolated GPU allocation with one visible NVIDIA GPU; don't run beside
changing GPU workloads if comparing memory. Use the same consented mono
PCM16 WAV (1–3 seconds, up to 512 KiB) for both cloning engines.
Kokoro uses its built-in `af_heart` voice.

```sh
python3 /usr/local/share/vox-chatterbox/measure.py \
  /models /inputs/reference.wav /results/run --gpu-uuid GPU-…
```

Run one arm at a time: one cold short reply followed by ten warm repetitions
of each of three texts. The baseline uses the existing Vox TTS core and
workers. Chatterbox currently returns a complete waveform rather than a live
stream, so first playable audio equals full rendering time. All Chatterbox
timings include encoding the reference again on each request; they don't
represent a future cached-reference implementation.

Readiness and cold request timing are reported separately and as a sum.
Warm timing is measured in the engine interface, not at a speaker.
`sampled_process_tree_rss_mib` sums resident memory across the probe and
its workers; shared pages may be counted more than once.
`sampled_device_delta_mib` is sampled **device-wide** above a pre-run
baseline, not exact per-process VRAM. Brief peaks between samples can be missed.

The separate placement pass uses ORT's per-session optimized graph
assignment logs. It requires CUDA assignments in the speech encoder,
language model and conditional decoder, and CPU-only assignment in token
embedding. It reports mixed placement, not a claim that every operator ran
on CUDA. The logs, JSONL timings, and first successful WAVs stay in the
provided output directory. Review the WAVs before making any voice-quality
or latency recommendation. Do not upload consented references or private
listening outputs to GitHub or GHCR.
