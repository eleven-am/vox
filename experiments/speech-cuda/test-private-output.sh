#!/usr/bin/env bash
set -euo pipefail

probe_image=$1
docker run --rm --runtime=runc --env NVIDIA_VISIBLE_DEVICES=void --entrypoint /bin/bash "$probe_image" -euo pipefail -c '
    mkdir /tmp/private-fixtures
    cd /tmp/private-fixtures
    sox -n -r 16000 -c 1 -b 16 segment-0001.wav synth 1 sine 440
    printf "segment-0001\tprivate\t\n" > clips.tsv
    printf "1\n" > final-passes
    printf "final_decode=%s\n" "{\"id\":\"segment-0001\",\"pass\":1,\"samples\":16000,\"decode_ms\":8.0,\"text\":\"nemo_private_canary\"}" > nemo.log
    printf "final_decode=%s\n" "{\"id\":\"segment-0001\",\"pass\":1,\"samples\":16000,\"decode_ms\":9.0,\"text\":\"onnx_private_canary\"}" > onnx.log
    report=$(speech-cuda-probes parakeet-score-file . nemo.log onnx.log)
    if [[ "$report" == *private_canary* ]]; then
      echo "Private report exposed a transcript" >&2
      exit 1
    fi
    printf "%s\n" "$report" | sed -n "s/^final_summary=//p" |
      jq -se "length == 2 and all(.[]; .score | .accuracy == null and .clips == 1 and .median_total_decode_ms > 0)"
    printf "%s\n" "$report" | sed -n "s/^final_disagreement=//p" |
      jq -e ".start_seconds == 0 and .end_seconds == 1 and .word_edits_between_backends == 1"
'
