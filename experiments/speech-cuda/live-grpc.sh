#!/usr/bin/env bash
set -euo pipefail

root=/opt/vox-gpu-fixtures
assets=/assets

stage() {
    check_fixtures
    bash "$root/fetch-model.sh" parakeet "$assets/parakeet"
    bash "$root/fetch-model.sh" kokoro "$assets/kokoro"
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
    stage) stage ;;
    run) run ;;
    *) echo 'Usage: live-grpc.sh check-fixtures|stage|run' >&2; exit 2 ;;
esac
