#!/usr/bin/env bash
set -euo pipefail

check_headroom() {
    local free_mib
    free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    [[ "$free_mib" =~ ^[0-9]+$ ]] && (( free_mib >= $1 ))
}

if [[ "$#" != 2 && "$#" != 3 ]]; then
    echo 'Usage: run-speech-probe <pocket|parakeet|nemotron-replay|parakeet-replay|tts-benchmark> <model-directory> [fixture-directory|tts-arm]' >&2
    exit 2
fi

case "$1" in
    pocket) startup_mib=2600 ;;
    tts-benchmark)
        if [[ "$#" != 3 || ( "$3" != pocket-1 && "$3" != pocket-2 && "$3" != kokoro ) ]]; then
            echo 'TTS arm must be pocket-1, pocket-2, or kokoro' >&2
            exit 2
        fi
        startup_mib=6144
        ;;
    parakeet) startup_mib=3200 ;;
    nemotron-replay|parakeet-replay) startup_mib=3200 ;;
    *) echo "Unsupported probe model: $1" >&2; exit 2 ;;
esac

if ! check_headroom "$startup_mib"; then
    echo "Speech CUDA probe stopped: NVIDIA GPU unavailable or less than ${startup_mib} MiB free" >&2
    exit 1
fi

minimum_free_mib=768
[[ "$1" != tts-benchmark ]] || minimum_free_mib=2048

speech-cuda-probes "$@" &
probe_pid=$!
trap 'kill -TERM "$probe_pid" 2>/dev/null || true' TERM INT
peak_gpu_mib=0
peak_rss_kib=0

while kill -0 "$probe_pid" 2>/dev/null; do
    if ! check_headroom "$minimum_free_mib" && kill -0 "$probe_pid" 2>/dev/null; then
        echo "Speech CUDA probe stopped: less than $minimum_free_mib MiB of GPU headroom remains or GPU query failed" >&2
        kill -TERM "$probe_pid" 2>/dev/null || true
        wait "$probe_pid" || true
        exit 1
    fi
    gpu_mib=$(nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits |
        awk -F, -v pid="$probe_pid" '$1 == pid { print $2 + 0; exit }') || gpu_mib=
    rss_kib=$(awk '/^VmHWM:/ { print $2 }' "/proc/$probe_pid/status" 2>/dev/null) || rss_kib=
    if [[ "$gpu_mib" =~ ^[0-9]+$ ]] && (( gpu_mib > peak_gpu_mib )); then
        peak_gpu_mib=$gpu_mib
    fi
    if [[ "$rss_kib" =~ ^[0-9]+$ ]] && (( rss_kib > peak_rss_kib )); then
        peak_rss_kib=$rss_kib
    fi
    sleep 0.1
done

status=0
wait "$probe_pid" || status=$?
if [[ "$1" == tts-benchmark && "$peak_gpu_mib" == 0 ]]; then
    peak_gpu_mib=unavailable
fi
if [[ "$1" == tts-benchmark && "$peak_rss_kib" == 0 ]]; then
    peak_rss_kib=unavailable
fi
printf 'peak_process_vram_mib=%s\npeak_process_rss_kib=%s\n' "$peak_gpu_mib" "$peak_rss_kib"
if [[ -r /sys/fs/cgroup/memory.peak ]]; then
    printf 'peak_container_ram_bytes=%s\n' "$(< /sys/fs/cgroup/memory.peak)"
fi
exit "$status"
