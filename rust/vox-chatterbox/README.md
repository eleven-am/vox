# Chatterbox Turbo CUDA worker

This crate builds `vox-chatterbox-cuda-worker`, the Chatterbox process that the
Rust Vox server starts on demand, plus the standalone `chatterbox` and
`baseline` benchmark binaries. The `chatterbox-build` stage of
[rust/Dockerfile](../Dockerfile) builds the worker for the `bundled`,
`compatibility` and `voice-test` images. The [Dockerfile](Dockerfile) in this
directory builds the standalone benchmark image, which is not the Vox server
image.

## Why this is a separate Cargo workspace

`rust/vox-chatterbox` has its own empty `[workspace]` table and its own
`Cargo.lock`, and it is not a member of [rust/Cargo.toml](../Cargo.toml).
`chatterbox-rs` 0.2.0 pins `ort =2.0.0-rc.14`, while `vox-stt` (Parakeet) uses
`ort 2.0.0-rc.12`. Both `ort-sys` 2.0.0-rc.12 and rc.14 declare
`links = "onnxruntime"`, and Cargo allows only one package with a given `links`
value in a dependency graph, so the two cannot share one lock file. Moving
Parakeet to rc.14 would remove the conflict, but that upgrade must first be
validated on a GPU. Until then the worker builds here, against the same
`vox-runtime` and `vox-tts` path crates, and talks to the server only through
its process protocol.

Build and test it from this directory:

```sh
cargo check --locked --bins
cargo test --locked --no-default-features --bin vox-chatterbox-cuda-worker
```

## Standalone benchmark

The benchmark uses the same adapter crate, separate from Vox's
Sherpa/ONNX stack. It uses Resemble AI's MIT-licensed
Chatterbox Turbo ONNX revision `d21799bd0354adb85e348b8a0442a8405110a2cf`,
the `chatterbox-rs` 0.2.0 Rust crate, and the Linux ONNX Runtime 1.31.0
CUDA 12 build. Chatterbox uses the pinned NVIDIA cuDNN 9.28.1 runtime;
the Kokoro baseline uses the original Vox CUDA runtime. The
model weights are not embedded in the benchmark image. The serving bundle
includes the required weights but no voice references.
`bash /usr/local/share/vox-chatterbox/fetch.sh /models/chatterbox` fetches
and verifies just the required files (roughly 2.2 GB). Stage the existing
Kokoro model folder under `/models` with the same model fetcher
used by the Rust Vox bundle.

Use an isolated GPU allocation with one visible NVIDIA GPU; don't run beside
changing GPU workloads if comparing memory. Use the same consented mono
PCM16 WAV (1–10 seconds, up to 1 MiB) for Chatterbox.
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

## Cluster listening check (10 s reference)

New saved voices now keep a synthesis excerpt of up to ten seconds, the
loudest window of the upload, instead of three seconds. The reference limit
rose from 1–3 s and 512 KiB to 1–10 s and 1 MiB. Voices saved before the change
keep their existing excerpt. Run this check by ear on the next cluster run. If
the 10 s voice sounds worse than the 3 s voice, revert the change to the 10 s
excerpt.

### Create both voices

1. Record one consented, clean speech sample of 10–12 seconds: one speaker,
   no music, little room noise, speech throughout. Keep it private; do not
   upload it or any output to GitHub or GHCR.
2. Make the 10 s file and a 3 s cut of the same recording. An excerpt keeps
   whichever is shorter, the upload or ten seconds, so uploading the 3 s cut
   recreates the old behaviour. Take the 3 s cut from a stretch of continuous,
   loud speech, because the old excerpt was the loudest 3 s window:

   ```sh
   ffmpeg -i sample.wav -ac 1 -t 10 reference-10s.wav
   ffmpeg -i sample.wav -ac 1 -ss <start-seconds> -t 3 reference-3s.wav
   ```

3. Start the `bundled` image with `VOX_API_KEY` set and a persistent volume for
   `/home/vox/.vox` (see [rust/compose.yaml](../compose.yaml)), then register
   both voices with the same metadata:

   ```sh
   for length in 10s 3s; do
     curl --fail -H "Authorization: Bearer $VOX_API_KEY" \
       -F "name=listening-check-$length" \
       -F "audio_sample=@reference-$length.wav;type=audio/wav" \
       -F 'language=en' -F 'consent_attested=true' \
       http://127.0.0.1:11435/v1/audio/voices
   done
   ```

   Each response contains the voice `id`. Note both.

### Synthesize the same sentences with each voice

Use these sentences for both voices:

1. `Hello, this is a short check of the new reference voice.`
2. `The quick brown fox jumps over the lazy dog, then naps in the afternoon sun.`
3. `Could you remind me what time the meeting starts tomorrow? I think it was at half past nine.`
4. `Numbers like 42, 1999 and 3.14 should sound natural, and so should names like Siobhan and Nguyen.`
5. `Wait. Stop. Let me think about that for a moment before we continue.`

```sh
curl --fail -H "Authorization: Bearer $VOX_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-tts-turbo:0.1.7","voice":"<voice id>","input":"<sentence>","response_format":"wav"}' \
  -o "<length>-<sentence number>.wav" -w '%{time_starttransfer} %{time_total}\n' \
  http://127.0.0.1:11435/v1/audio/speech
```

Synthesize each sentence once to warm the worker, then once more for the
recording you judge. Alternate the voices for each sentence, so both see the
same server state.

### What to listen for

Compare each pair blind if possible, with the same headphones and volume:

- **Speaker similarity:** which output sounds more like the original speaker
  (timbre, pitch, voice quality).
- **Accent:** whether the speaker's accent is kept or drifts.
- **Artifacts and noise:** hiss, buzz, metallic or robotic tone, room noise or
  breaths copied from the reference, repeated or garbled words.
- **Prosody:** natural rhythm, stress and intonation, especially the question in
  sentence 3 and the pauses in sentence 5.
- **Start and end clipping:** the first and last syllables are complete, with
  no cut-off or click.
- **Latency:** time to first byte and total time printed by `curl`. A longer
  reference costs more conditioning work, so expect some increase; note it.

### Decide

Revert to the 3 s excerpt if the 10 s voice is worse on speaker similarity,
accent, artifacts or clipping in two or more of the five sentences, or if its
latency increase is unacceptable for live replies. Otherwise keep the 10 s
excerpt. Record the result and both latency figures in the project notes.
Delete the two test voices afterwards with `DELETE /v1/audio/voices/{id}`.
