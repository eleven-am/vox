#!/usr/bin/env bash
set -euo pipefail

case "${1:-}" in
    stage)
        arm=${2:?expected python or rust}
        cp /opt/vox-compare/serve.sh /assets/compare-serve.sh
        case "$arm" in
            python) bash /opt/vox-gpu-fixtures/live-grpc.sh check-fixtures ;;
            rust) bash /opt/vox-gpu-fixtures/live-grpc.sh stage ;;
            *) exit 2 ;;
        esac
        ;;
    check)
        python -B -m unittest -v test_replay test_contract
        bash /opt/vox-gpu-fixtures/live-grpc.sh check-fixtures
        ;;
    python|rust)
        trap 'touch /assets/client-done' EXIT
        python -B /opt/vox-compare/replay.py "$1" /assets/replay
        ;;
    wire-contract)
        trap 'touch /assets/client-done' EXIT
        python -B -c 'import asyncio; from replay import wait_for_server; asyncio.run(wait_for_server())'
        reference=$(mktemp /assets/wire-reference.XXXXXX)
        printf '%s\n' 'Ask not what your country can do for you. Ask what you can do for your country.' > "$reference"
        python -B /opt/vox-compare/contract.py capture --server "${2:?expected python or rust}" --fixture /assets/source.wav --reference "$reference"
        ;;
    compare) shift; exec python -B /opt/vox-compare/replay.py compare "$@" ;;
    contract) shift; exec python -B /opt/vox-compare/contract.py "$@" ;;
    *) echo 'Usage: run.sh stage <arm>|check|python|rust|wire-contract <python|rust>|compare <python.log> <rust.log>|contract <capture|compare>' >&2; exit 2 ;;
esac
