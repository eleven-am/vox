#!/usr/bin/env bash
set -euo pipefail

root=/opt/vox-gpu-fixtures
assets=/assets

stage() {
    check_fixtures
    stage_endpoint_model
    bash "$root/fetch-model.sh" parakeet "$assets/parakeet"
    local kokoro=https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/resolve/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b
    mkdir -p "$assets/kokoro"
    for file in model.onnx voices.bin tokens.txt; do
        curl -fsSL --retry 2 --max-time 300 "$kokoro/$file" -o "$assets/kokoro/$file"
    done
    sha256sum --check --strict --status <<SUMS
b40f62b166ac8164b0627ef48a0b358eda0985e272fb03ef5252e7206305da11  $assets/kokoro/model.onnx
1c5a5b983d3d50d8586d437a51f3faa2da7919ce76a013c081e65671a3447c29  $assets/kokoro/voices.bin
6ebb6bb288f20f3ae8d004d3c2ca27697da27c037d75e81a60e2a6a663f95425  $assets/kokoro/tokens.txt
SUMS
}

stage_endpoint_model() {
    local model=https://huggingface.co/videosdk-live/Namo-Turn-Detector-v1-Multilingual/resolve/59245aac1f0a0f170277ebecc32ddaea418083b4
    mkdir -p "$assets/namo"
    for file in model_quant.onnx tokenizer.json; do
        curl -fsSL --retry 2 --max-time 300 "$model/$file" -o "$assets/namo/$file"
    done
}

check_fixtures() {
    bash "$root/turn-replay/stage.sh" "$assets" --endpoint-holdout
    python3 -B - "$assets/replay" <<'PYTHON'
import json
import sys
import wave
from collections import Counter
from pathlib import Path

import numpy

root = Path(sys.argv[1])
english = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
multilingual = [json.loads(line) for line in (root / "multilingual.jsonl").read_text().splitlines()]
holdout = [json.loads(line) for line in (root / "endpoint-holdout.jsonl").read_text().splitlines()]
assert len(english) == 58, len(english)
assert {row["cohort"] for row in multilingual} == {
    f"{language}_{kind}" for language in ("es", "fr") for kind in ("complete", "paired", "natural_hold")
}, multilingual
assert len(holdout) == 54, len(holdout)
assert Counter(row["cohort"] for row in holdout) == {
    f"{language}_{kind}": 9
    for language in ("en", "es", "fr") for kind in ("complete", "natural_hold")
}
assert len({row["id"] for row in english + multilingual + holdout}) == 118
for trial in english + multilingual + holdout:
    with wave.open(str(root / (trial["id"] + ".wav")), "rb") as wav:
        assert wav.getnframes() == trial["last_word"], trial["id"]
        samples = numpy.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype("int32")
        assert numpy.max(numpy.abs(samples)) >= 32, f"audio has no usable speech: {trial['id']}"
PYTHON
}

gpu_free() {
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits |
        awk 'NR == 1 && $1 ~ /^[0-9]+$/ { free=$1 } END { if (NR != 1 || free == "") exit 1; print free }'
}

require_gpu_headroom() {
    local phase=$1 minimum=$2
    local free
    if ! free=$(gpu_free); then
        printf 'GPU memory telemetry unavailable %s\n' "$phase" >&2
        return 75
    fi
    if (( free < minimum )); then
        printf 'GPU memory %s: %s MiB free, %s MiB required\n' "$phase" "$free" "$minimum" >&2
        return 75
    fi
}

terminate_replay() {
    local pid=$1
    kill -TERM -- "-$pid" 2>/dev/null || kill -TERM -- "$pid" 2>/dev/null || true
}

run() {
    require_gpu_headroom 'at startup' 6144 || return $?
    if ! nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader; then
        printf 'GPU device details unavailable after the startup memory check\n' >&2
        return 75
    fi
    export VOX_STT_CUDA_TEST_ASSETS="$assets/parakeet"
    export VOX_KOKORO_CUDA_TEST_ASSETS="$assets/kokoro"
    export VOX_CUDA_TEST_BIN_DIR=/usr/local/bin
    export VOX_SMART_TURN_TEST_ONNX="$assets/smart-turn.onnx"
    export VOX_LIVE_GRPC_FIXTURES="$assets/replay"
    export VOX_LIVE_GRPC_SILERO=/usr/local/share/vox-stt/silero_vad.onnx
    export VOX_LIVE_GRPC_TRACE_EVIDENCE=1

    run_arm guard || return $?
    require_gpu_headroom 'before candidate arm' 6144 || return $?
    run_arm multilingual
}

run_arm() {
    local arm=$1
    printf 'VOX_ENDPOINT_ARM %s\n' "$arm"
    VOX_ENDPOINT_REPLAY_ARM="$arm" VOX_TRANSCRIPT_COMPLETION_MODEL="$assets/namo" \
        setsid vox-live-grpc-test --ignored --exact grpc_final_then_interruption_clears_reply_and_accepts_replacement --nocapture &
    local test_pid=$!
    trap 'terminate_replay "$test_pid"' TERM INT
    while kill -0 "$test_pid" 2>/dev/null; do
        if ! require_gpu_headroom 'during replay' 2048; then
            echo 'Stopping only the Vox replay' >&2
            terminate_replay "$test_pid"
            wait "$test_pid" || true
            return 75
        fi
        sleep 1
    done
    wait "$test_pid"
}

case "${1:-}" in
    check-fixtures) check_fixtures ;;
    check-endpoint-model)
        stage_endpoint_model
        VOX_TRANSCRIPT_COMPLETION_MODEL="$assets/namo" exec vox-live-grpc-test --ignored --exact multilingual_model_scores_transcripts --nocapture
        ;;
    stage) stage ;;
    run) run ;;
    *) echo 'Usage: live-grpc.sh check-fixtures|check-endpoint-model|stage|run' >&2; exit 2 ;;
esac
