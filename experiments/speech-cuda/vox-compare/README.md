# Isolated Python and Rust Vox comparison

The client uses the same gRPC protocol, paced mono 16 kHz PCM and 118 fixtures for both servers. Python uses the pinned, unmodified v0.2.137 image with the browser profile and its default LiveKit detector. Current Rust uses the only supported profile, its existing Smart Turn policy and turn previews. Both request Parakeet v3, Kokoro and `af_heart`; the underlying model adapters need not be identical. This is a whole-system comparison, not a controlled comparison of programming languages.

The client records correct final delivery and the first non-silent reply PCM received, not speaker playout. It sends the same fixed reply after a final that neither arrives early nor matches a truncated continuation, with no external agent or LLM latency. A final received before the fixture's last word counts as a cutoff in both arms. A strict reference prefix received later on a continuation is reported separately as a suspected cutoff, because it could also be an ASR omission. Rust's speech-end timestamp gives an additional boundary diagnostic; Python reports a padded segment end, so that timestamp is recorded but not treated as equivalent. The report checks a digest of every input, compares latency on matching correct clips, and reports wrong, missing, and duplicate finals separately.

Use `python -B job.py <assets|preflight|python-runtime|python|rust> <comparison-image@sha256:digest> <run-id>` with a fresh run ID and the same image digest throughout. Create the temporary benchmark claim with `assets`, then run `preflight` while Vox is online and require it to complete. It validates the original checksums, exercises the same copy to scratch as the replay, and verifies `nvidia-smi` runs in the stock Python image with the cluster's NVIDIA runtime. The preflight needs one allocatable GPU slot, even if its workloads do not consume GPU memory.

Run `python-runtime` into the benchmark claim (or a separate fresh benchmark claim) before running Python. It provisions the stock Kokoro Torch adapter in a process that has not preloaded spaCy for NER, avoiding a cold-start import collision without modifying Python Vox. Use `--python-runtime-id <run-id>` on the Python arm to point at that completed preflight. Both arms reuse the staged inputs. Stock Python Vox still pulls its own model variants into per-job scratch during startup.

Run Python then Rust, one at a time, only with at least 6 GiB free on the 5060 Ti before each. Each server rechecks headroom before loading and stops only its own replay if free VRAM drops below 2 GiB. Nothing mounts production storage. Capture both `replay` logs before the job TTL expires, compare using `replay.py compare <python.log> <rust.log>`, and remove the temporary claim after the jobs terminate.

## Wire contract probe

With each isolated server started and its Parakeet and Kokoro models staged,
run `contract capture` in the comparison client, using loopback in the same pod
or explicit isolated ports. Save each run's JSON on the operator side, then run
`contract compare python.json rust.json`. This checks liveness and readiness
shapes, the required model IDs, Ferret-style filtered voice discovery,
Readable-style article MP3, the HTTP WAV default, and gRPC audio framing
without recording the speech payload. Pass `--fixture` with the same public
recording for both runs to also check Readable's multipart recording upload.
The probe uses public fixed text and expects
the benchmark server's private, keyless listener. This probe does not replace
the unmodified application checks.

## Bundled Rust arm

Run `job.py bundled <bundle-digest> <run-id> --client-image <existing-comparison-digest>` with a temporary ConfigMap named `vox-compare-bundled-<run-id>` containing this directory's `serve.sh` and `replay.py`. Only the isolated Vox server requests CUDA. The init containers stage the pinned replay clips and generate a local eSpeak test reference; the model-bundled server mounts no model store or private recording. Use the same input fingerprint when comparing to a stored baseline.

The bundled arm measures cutoffs and missing finals even though the Smart Turn-only policy permits both. Two controls check that a known positive score releases promptly and a known negative score remains open without an automatic silence commit. After all 118 clips, the same-call synthesis smoke test plays Kokoro, selects Chatterbox, cancels after first PCM, and plays Chatterbox and Kokoro again. The final completion marker includes these checks. GPU samples and container peak RAM are emitted separately by the server, not attributed to the replay client. Remove the temporary job and ConfigMap after collecting their logs.
