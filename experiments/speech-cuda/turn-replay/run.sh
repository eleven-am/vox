set -euo pipefail

scripts=/work/fixtures/turn-replay
assets=/usr/local/share/vox-turn-replay
gpu_free() {
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) || return 1
    [[ "$free" =~ ^[0-9]+$ ]] || return 1
    (( free >= "$1" ))
}

run_guarded() {
    local pid
    gpu_free 6144 || { echo 'Less than 6 GiB free GPU memory' >&2; return 75; }
    "$@" &
    pid=$!
    trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
    while kill -0 "$pid" 2>/dev/null; do
        if ! gpu_free 2048 && kill -0 "$pid" 2>/dev/null; then
            echo 'Benchmark stopped: less than 2 GiB GPU headroom or telemetry unavailable' >&2
            kill -TERM "$pid" 2>/dev/null || true
            wait "$pid" || true
            return 75
        fi
        sleep 1
    done
    wait "$pid"
}

case "${1:-}" in
    stage)
        [[ "$#" == 2 ]]
        bash "$scripts/stage.sh" "$2" --multilingual
        bash /work/fixtures/fetch-model.sh parakeet "$2/parakeet"
        PYTHONPATH="$2" python3 -B "$scripts/parity.py" /usr/local/bin/vox-turn-replay \
            "$2/smart-turn.onnx" "$2/replay"
        ;;
    baseline|smart-turn)
        [[ "$#" == 2 ]]
        run_guarded vox-turn-replay "$1" "$2/replay" "$2/parakeet" "$2/parakeet/source.wav" \
            "$assets/silero.onnx" /usr/local/bin/vox-stt-cuda-worker "$2/smart-turn.onnx"
        ;;
    compare)
        [[ "$#" == 3 ]]
        exec vox-turn-replay compare "$2" "$3"
        ;;
    sweep)
        [[ "$#" == 2 ]]
        exec vox-turn-replay sweep "$2"
        ;;
    recording-regression)
        [[ "$#" == 2 ]]
        export VOX_STT_CUDA_TEST_ASSETS="$2/parakeet"
        export VOX_STT_CUDA_TEST_WORKER=/usr/local/bin/vox-stt-cuda-worker
        export VOX_STT_CUDA_TEST_SILERO="$assets/silero.onnx"
        run_guarded vox-stt-cuda-test --ignored --exact reused_worker_transcribes_varied_lengths_up_to_the_recording_window_limit --nocapture
        ;;
    *)
        echo 'Usage: stage|baseline|smart-turn|recording-regression <asset-directory>; compare <baseline.log> <smart-turn.log>; or sweep <smart-turn.log>' >&2
        exit 2
        ;;
esac
