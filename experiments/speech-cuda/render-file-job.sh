#!/usr/bin/env bash
set -euo pipefail

probe_image=$1
[[ "$probe_image" =~ ^ghcr\.io/eleven-am/speech-cuda-probes:parakeet-file-compare-[0-9.]+@sha256:[0-9a-f]{64}$ ]]

sed "s|PROBE_IMAGE_BY_DIGEST|$probe_image|g" "$(dirname "$0")/parakeet-final-job.yaml" |
    kubectl create --dry-run=client -f - -o json |
    jq --arg stage 'fetch-speech-model parakeet /output/onnx
fetch-speech-model parakeet-nemo /output/nemo
cp /usr/local/bin/run-speech-probe /usr/local/share/speech-replay/*.py /output/
umask 077
mkdir /output/upload
printf "ready_for_private_input=1\n"
for attempt in $(seq 1 300); do
  if [[ -f /output/upload/ready ]]; then exit 0; fi
  sleep 2
done
echo "Waiting for the private input timed out" >&2
exit 1' --arg compare 'umask 077
if ! run-speech-probe parakeet-final-file /output/onnx /output/fixtures > /output/onnx.log 2>&1; then
  echo "Rust CUDA decode failed" >&2
  exit 1
fi
grep -Fqx "cuda_validation=pass" /output/onnx.log
printf "rust_cuda_validated=1\n"
speech-cuda-probes parakeet-score-file /output/fixtures /output/nemo.log /output/onnx.log 2>/output/scorer.errors' '
    .metadata.name = "vox-parakeet-file-compare" |
    .spec.ttlSecondsAfterFinished = 300 |
    .spec.template.spec.initContainers[0].args[0] = $stage |
    .spec.template.spec.initContainers[1].args[0] |= sub("/output/run-speech-probe parakeet-final-nemo[\\s\\S]*"; "umask 077\nif ! ffmpeg -nostdin -loglevel error -i /output/upload/input.m4a -map 0:a:0 -map_metadata -1 -map_chapters -1 -ac 1 -ar 16000 -c:a pcm_s16le /output/source.wav >/output/prepare.log 2>&1 || ! python /output/prepare-file-fixtures.py /output/source.wav /output/fixtures >>/output/prepare.log 2>&1; then\n  echo \"Private audio preparation failed\" >&2\n  exit 1\nfi\nif ! /output/run-speech-probe parakeet-final-nemo /output/nemo/parakeet-tdt-0.6b-v3.nemo /output/fixtures > /output/nemo.log 2>&1; then\n  echo \"NeMo CUDA decode failed\" >&2\n  exit 1\nfi\ngrep -q \"^nemo_device=\" /output/nemo.log\nprintf \"nemo_cuda_validated=1\\n\"") |
    .spec.template.spec.containers[0].args[0] = $compare |
    if (.spec.template.spec.initContainers[1].args[0] | contains(">/output/prepare.log")) and
       ([.spec.template.spec.initContainers[], .spec.template.spec.containers[]] |
         all(.args[0] | contains("tee /output") | not))
    then .
    else error("Private job failed to replace the raw-log command")
    end
    '
