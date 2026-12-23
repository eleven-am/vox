#!/usr/bin/env bash
set -euo pipefail

arm=${1:?expected python, rust, bundled, or compatibility}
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
min_free=$(gpu_free)
peak_ram=unavailable
peak_vox_vram=unavailable
memory_peak=/sys/fs/cgroup/memory.peak
chatterbox_seen=false
idle_reclaimed=false
idle_samples=0

sample_bundle_resources() {
    local free workers vox_vram chatterbox_mib ram_now
    [[ "$arm" == bundled ]] || return 0
    free=$(gpu_free)
    if (( free < min_free )); then min_free=$free; fi
    workers=$(nvidia-smi --query-compute-apps=process_name,used_gpu_memory --format=csv,noheader,nounits)
    vox_vram=$(awk -F ', *' '$1 ~ /vox-(stt|kokoro|chatterbox)-cuda-worker$/ && $2 ~ /^[0-9]+$/ { total += $2; found=1 } END { if (found) print total }' <<<"$workers")
    chatterbox_mib=$(awk -F ', *' '$1 ~ /vox-chatterbox-cuda-worker$/ && $2 ~ /^[0-9]+$/ { total += $2 } END { print total+0 }' <<<"$workers")
    ram_now=unavailable
    if [[ -r /sys/fs/cgroup/memory.current ]]; then read -r ram_now </sys/fs/cgroup/memory.current; fi
    if (( chatterbox_mib > 0 )) && [[ "$chatterbox_seen" == false ]]; then
        chatterbox_seen=true
        printf 'VOX_BUNDLE_RESIDENCY state=loaded free_gpu_mib=%s chatterbox_mib=%s cgroup_current_bytes=%s\n' "$free" "$chatterbox_mib" "$ram_now"
    elif [[ -e /assets/chatterbox-idle-start ]] && (( chatterbox_mib == 0 )) &&
            [[ -n "$vox_vram" && "$chatterbox_seen" == true && "$idle_reclaimed" == false ]]; then
        idle_samples=$(( idle_samples + 1 ))
        if (( idle_samples >= 3 )); then
            idle_reclaimed=true
            printf 'VOX_BUNDLE_RESIDENCY state=released free_gpu_mib=%s cgroup_current_bytes=%s\n' "$free" "$ram_now"
            touch /assets/chatterbox-released
        fi
    else
        idle_samples=0
    fi
    if [[ -n "$vox_vram" ]] && { [[ "$peak_vox_vram" == unavailable ]] || (( vox_vram > peak_vox_vram )); }; then
        peak_vox_vram=$vox_vram
    fi
    if [[ -r "$memory_peak" ]]; then read -r peak_ram < "$memory_peak"; fi
}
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
    bundled)
        export VOX_CHATTERBOX_REFERENCE_WAV=/assets/chatterbox-smoke.wav
        setsid /usr/local/bin/vox serve-bundled 127.0.0.1:9090 &
        ;;
    compatibility)
        test -x "${VOX_SPEECH_CONTEXT_PYTHON:?the compatibility image must configure speech context}"
        test -r "${VOX_SPEECH_CONTEXT_BRIDGE:?the compatibility image must stage the analyzer bridge}"
        export VOX_HTTP_LISTEN=127.0.0.1:11435
        setsid /usr/local/bin/vox serve-bundled 127.0.0.1:9090 &
        ;;
    *) exit 2 ;;
esac
pid=$!

http_ready() {
    case "$arm" in
        python) curl -fsS --max-time 1 http://127.0.0.1:11435/v1/health >/dev/null 2>&1 ;;
        compatibility)
            "$VOX_SPEECH_CONTEXT_PYTHON" -B -c 'from urllib.request import urlopen; urlopen("http://127.0.0.1:11435/readyz", timeout=1).close()' >/dev/null 2>&1
            ;;
        *) return 0 ;;
    esac
}

while (( SECONDS < startup_deadline )); do
    kill -0 "$pid"
    require_headroom 2048
    sample_bundle_resources
    if (printf '' > /dev/tcp/127.0.0.1/9090) 2>/dev/null && http_ready; then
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
    sample_bundle_resources
    if [[ "$arm" == bundled && -e /assets/client-done ]]; then
        printf 'VOX_BUNDLE_RESOURCES min_gpu_free_mib=%s sampled_vox_gpu_mib=%s container_peak_ram_bytes=%s chatterbox_idle_reclaimed=%s\n' \
            "$min_free" "$peak_vox_vram" "$peak_ram" "$idle_reclaimed"
    fi
    [[ ! -e /assets/client-done ]] || exit 0
    require_headroom 2048
    sleep 1
done
wait "$pid" || exit $?
exit 1
