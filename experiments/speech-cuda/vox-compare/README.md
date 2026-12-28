# Isolated comparison of the retired Python Vox and Vox

The client uses the same gRPC protocol, paced mono 16 kHz PCM and 118 fixtures for both servers. Python uses the pinned, unmodified v0.2.137 image with the browser profile and its default LiveKit detector. Current Rust uses the only supported profile, its existing Smart Turn policy and turn previews. Both request Parakeet v3, Kokoro and `af_heart`; the underlying model adapters need not be identical. This is a whole-system comparison, not a controlled comparison of programming languages.

The client records correct final delivery and the first non-silent reply PCM received, not speaker playout. It sends the same fixed reply after a final that neither arrives early nor matches a truncated continuation, with no external agent or LLM latency. A final received before the fixture's last word counts as a cutoff in both arms. A strict reference prefix received later on a continuation is reported separately as a suspected cutoff, because it could also be an ASR omission. Rust's speech-end timestamp gives an additional boundary diagnostic; Python reports a padded segment end, so that timestamp is recorded but not treated as equivalent. The report checks a digest of every input, compares latency on matching correct clips, and reports wrong, missing, and duplicate finals separately.

Use `python -B job.py <assets|preflight|python-runtime|python|rust> <comparison-image@sha256:digest> <run-id>` with a fresh run ID and the same image digest throughout. Create the temporary benchmark claim with `assets`, then run `preflight` while Vox is online and require it to complete. It validates the original checksums, exercises the same copy to scratch as the replay, and verifies `nvidia-smi` runs in the stock Python image with the cluster's NVIDIA runtime. The preflight needs one allocatable GPU slot, even if its workloads do not consume GPU memory.

Run `python-runtime` into the benchmark claim (or a separate fresh benchmark claim) before running Python. It provisions the stock Kokoro Torch adapter in a process that has not preloaded spaCy for NER, avoiding a cold-start import collision without modifying Python Vox. Use `--python-runtime-id <run-id>` on the Python arm to point at that completed preflight. Both arms reuse the staged inputs. Stock Python Vox still pulls its own model variants into per-job scratch during startup.

Run Python then Rust, one at a time, only with at least 6 GiB free on the 5060 Ti before each. Each server rechecks headroom before loading and stops only its own replay if free VRAM drops below 2 GiB. Nothing mounts production storage. Capture both `replay` logs before the job TTL expires, compare using `replay.py compare <python.log> <rust.log>`, and remove the temporary claim after the jobs terminate.

## Wire contract probe

After the standard `preflight` and `python-runtime` jobs have completed, render
the paired wire-only jobs with the same comparison-client digest and staged
fixture ID:

```sh
python -B job.py wire-python "$comparison_image" "$run_id" --python-runtime-id "$python_runtime_id"
python -B job.py wire-rust "$comparison_image" "$run_id" --compatibility-image "$compatibility_image"
```

Use the digest of the Rust `bundled` image. The `compatibility` target
is an alias for the same image, and the `--compatibility-image` option
accepts either digest. Render both
manifests before starting either job. Run them one at a time with the replay
GPU headroom above. Both wire jobs use the staged, checksum-pinned public
Parakeet WAV and require the expected transcript independently of server
output. Collect the JSON from each `replay` container. The jobs do not mount
an application or production storage; the staged input claim is read-only.

With each isolated server started and its Parakeet and Kokoro models staged,
the manual equivalent is `contract capture` in the comparison client, using loopback in the same pod
or explicit isolated ports. Use `--server python` for the pinned baseline.
The default `--server rust` requires empty `entities` and `topics` arrays in
verbose HTTP and empty repeated fields in gRPC when probing a recording.
The baseline can omit or populate annotations. Neither report includes
annotation contents. Save each run's JSON on the operator side, then run
`contract compare python.json rust.json`. This checks liveness and readiness
shapes, the required model IDs and types, Ferret-style filtered voice
discovery (including the omitted model field on both transports),
Readable-style article MP3, the HTTP WAV default, raw PCM16, and gRPC audio
framing. Add `--chatterbox` to both captures when each server has
`chatterbox-tts-turbo:0.1.7` available with its default voice. The probe then
checks model discovery and synthesis over HTTP and gRPC. Reports omit the
speech payload. Pass `--fixture` with the same public
recording, with `--reference expected.txt` pointing to its independently
verified UTF-8 transcript, on both runs. The probe sends the same bytes over
HTTP (text, verbose JSON with word and segment timings, and JSON with speech
context off and on) and unary gRPC (with speech context and word timings).
All transcripts must match the reference after case and punctuation
normalization. Verbose HTTP and gRPC segments and words must also match the
reference and have ordered word timings within each server's segments. The context requests
must return all three v2 tracks in a complete response. Use a short public
fixture within the analyzer and recording limits. Reports include input and
reference hashes. Use the bundled image with configured context
analyzers for the Rust arm. This probe does not replace checks in the
unmodified applications.

To check an isolated ISIS-fronted route, provide its service key through
`VOX_CONTRACT_API_KEY` and use the route's TLS ports:

```sh
python -B contract.py capture --tls --host "$vox_host" --http-port 443 --grpc-port 443 \
  --fixture "$public_recording" --reference "$transcript_reference"
```

The probe presents the key as a bearer credential to the proxy on both
transports. It uses normal certificate validation and omits the key from the
report. A capture with the recording fixture needs `vox:speak` and
`vox:transcribe`, which also grant model discovery. A keyless loopback
capture can still use the default ports.

## Unchanged SDKs: connection and voiced turn

The RTC diagnostic keeps its connection-only invocation:
`vox-rtc-check <isolated-vox-http-url>`. Add a public, tightly trimmed WAV
and its independently verified UTF-8 transcript to run a voiced turn:
`vox-rtc-check <isolated-vox-http-url> <public.wav> <expected.txt>`.
Use the same short utterance (15 seconds maximum) and reference on both arms.
The Rust arm must run the image with the speech-context analyzers.
The isolated Rust server runs on loopback without `VOX_ISIS_AUDIENCE`.
The aiortc probe opens `/v1/socket` directly with the `vox.v1` subprotocol.
The pinned SDK harnesses need a transport that offers `vox.v1` before using
this candidate. Through the public gateway, they also need an ISIS credential
on the upgrade.

The existing browser and server SDKs send the WAV over WebRTC, require one
correct final and complete speech-context v2, then send a fixed Kokoro
`af_heart` reply. The test requires the matching response to finish, decoded
non-silent reply audio on the browser track, and a closed gateway session.
The report keeps fixture hashes and estimates elapsed time from the end of
the trimmed capture to the first non-silent browser audio. This is measured
on the browser track, not at a speaker, and does not include real agent
inference. It is still an SDK probe, not the unchanged Readable/Ferret run.

## Bundled Rust arm

Run `job.py bundled <bundle-digest> <run-id> --client-image <existing-comparison-digest>` with a temporary ConfigMap named `vox-compare-bundled-<run-id>` containing this directory's `serve.sh`, `replay.py`, and `transcript.py`. Include `transcript.py` with the harness overrides for adaptive and latency jobs as well. Only the isolated Vox server requests CUDA. The init containers stage the pinned replay clips and generate a local eSpeak test reference; the model-bundled server mounts no model store or private recording. Use the same input fingerprint when comparing to a stored baseline.

The bundled arm measures cutoffs and missing finals even though the Smart Turn-only policy permits both. Two controls check that a known positive score releases promptly and a known negative score remains open without an automatic silence commit. After all 118 clips, the same-call synthesis smoke test plays Kokoro, selects Chatterbox, cancels after first PCM, and plays Chatterbox and Kokoro again. The final completion marker includes these checks. GPU samples and container peak RAM are emitted separately by the server, not attributed to the replay client. Remove the temporary job and ConfigMap after collecting their logs.
