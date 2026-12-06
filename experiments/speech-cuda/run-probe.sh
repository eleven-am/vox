#!/usr/bin/env bash
set -euo pipefail

check_headroom() {
    local free_mib
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= $1 ))
}

if [[ "$#" != 2 ]]; then
    echo 'Usage: run-speech-probe <pocket|parakeet> <model-directory>' >&2
    exit 2
fi

case "$1" in
    pocket) startup_mib=2600 ;;
    parakeet) startup_mib=3200 ;;
    *) echo "Unsupported probe model: $1" >&2; exit 2 ;;
esac

if ! check_headroom "$startup_mib"; then
    echo "Speech CUDA probe stopped: NVIDIA GPU unavailable or less than ${startup_mib} MiB free" >&2
    exit 1
fi

speech-cuda-probes "$@" &
probe_pid=$!
trap 'kill -TERM "$probe_pid" 2>/dev/null || true' TERM INT

while kill -0 "$probe_pid" 2>/dev/null; do
    if ! check_headroom 768 && kill -0 "$probe_pid" 2>/dev/null; then
        echo 'Speech CUDA probe stopped: less than 768 MiB of GPU headroom remains or GPU query failed' >&2
        kill -TERM "$probe_pid" 2>/dev/null || true
        wait "$probe_pid" || true
        exit 1
    fi
    sleep 0.25
done

wait "$probe_pid"
