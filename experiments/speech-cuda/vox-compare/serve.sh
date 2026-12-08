#!/usr/bin/env bash
set -euo pipefail

arm=${1:?expected python or rust}
marker=/assets/server-ready
pid=
pull_pid=
startup_deadline=$(( SECONDS + 1200 ))
cleanup() {
    local status=$?
    if [[ -n "$pull_pid" ]]; then
        kill -TERM "$pull_pid" 2>/dev/null || true
        wait "$pull_pid" || true
    fi
    if [[ -n "$pid" ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        wait "$pid" || true
    fi
    if (( status != 0 )); then
        mark failed
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

mark() {
    printf '%s\n' "$1" > "$marker.tmp"
    mv "$marker.tmp" "$marker"
}

gpu_free() {
    nvidia-smi --query-gpu=name,memory.free --format=csv,noheader,nounits |
        awk -F ', *' 'NR == 1 && $1 ~ /5060 Ti/ && $2 ~ /^[0-9]+$/ { free=$2 } END { if (NR != 1 || free == "") exit 1; print free }'
}

require_headroom() {
    local floor=$1 free
    free=$(gpu_free) || return 75
    if (( free < floor )); then
        printf 'Isolated replay stopped: %s MiB free, %s MiB required\n' "$free" "$floor" >&2
        return 75
    fi
}

[[ ! -e "$marker" ]] || exit 75
require_headroom 6144
case "$arm" in
    python)
        export VOX_HOME=/assets/python-home
        export HF_HOME=/assets/python-hf
        export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub" HF_XET_CACHE="$HF_HOME/xet"
        vox=/home/vox/app/.venv/bin/vox
        setsid /usr/local/bin/vox-entrypoint.sh "$vox" serve --host 127.0.0.1 --port 11435 --grpc-port 9090 \
            --device cuda --max-loaded 2 --ttl 7200 --preload-vad --preload-turn-detector livekit &
        ;;
    rust)
        setsid /usr/local/bin/vox serve /assets/parakeet /assets/parakeet/source.wav \
            /usr/local/share/vox-stt/silero_vad.onnx /assets/kokoro /assets/smart-turn.onnx 127.0.0.1:9090 &
        ;;
    *) exit 2 ;;
esac
pid=$!

while (( SECONDS < startup_deadline )); do
    kill -0 "$pid"
    require_headroom 2048
    if (printf '' > /dev/tcp/127.0.0.1/9090) 2>/dev/null &&
        { [[ "$arm" != python ]] || curl -fsS --max-time 1 http://127.0.0.1:11435/v1/health >/dev/null 2>&1; }; then
        break
    fi
    sleep 1
done
(( SECONDS < startup_deadline ))
if [[ "$arm" == python ]]; then
    for model in parakeet-stt:tdt-0.6b-v3 kokoro-tts:v1.0; do
        remaining=$(( startup_deadline - SECONDS ))
        (( remaining > 0 ))
        timeout "$remaining" "$vox" --host http://127.0.0.1:11435 pull "$model" &
        pull_pid=$!
        while kill -0 "$pull_pid" 2>/dev/null; do
            kill -0 "$pid"
            require_headroom 2048
            sleep 1
        done
        wait "$pull_pid"
        pull_pid=
    done
fi
mark ready
while kill -0 "$pid" 2>/dev/null; do
    [[ ! -e /assets/client-done ]] || exit 0
    require_headroom 2048
    sleep 1
done
wait "$pid" || exit $?
exit 1
