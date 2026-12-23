#!/usr/bin/env bash
set -euo pipefail

speech_model_script=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

fetch_manifest_assets() {
    local model=$1 source=$2 directory=$3
    local manifest="$speech_model_script/$model.sha256"
    if [[ ! -r "$manifest" ]]; then
        manifest="$speech_model_script/../../rust/vox-runtime/src/cuda/$model.sha256"
    fi
    local digest filename
    while read -r digest filename; do
        download "$source/$filename" "$digest" "$directory/$filename"
    done < "$manifest"
}

download() {
    local url=$1 checksum=$2 target=$3
    curl --fail --silent --show-error --location --retry 2 --max-time 150 \
        "$url" --output "$target"
    printf '%s  %s\n' "$checksum" "$target" | sha256sum --check --status
}

fetch_pocket() (
    local directory=$1 include_probe_voice=$2
    local artifact=sherpa-onnx-pocket-tts-2026-01-26
    local temporary
    temporary=$(mktemp -d)
    trap 'rm -f -- "$temporary/pocket.tar.bz2"; rmdir -- "$temporary"' EXIT
    download "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/$artifact.tar.bz2" \
        cb2eab02aa70db813129d6d601cd5134ab0fcf55b557d0ee12460f2332200321 "$temporary/pocket.tar.bz2"
    cd -- "$directory"
    local name
    local -a members=()
    while read -r _ name; do
        members+=("$artifact/$name")
    done <<< "$POCKET_BUNDLE_FILES"
    tar -xjf "$temporary/pocket.tar.bz2" --strip-components=1 -- "${members[@]}"
    printf '%s\n' "$POCKET_BUNDLE_FILES" | sha256sum --check --strict --status
    if [[ "$include_probe_voice" == true ]]; then
        tar -xOjf "$temporary/pocket.tar.bz2" -- "$artifact/test_wavs/bria.wav" > bria.wav
        printf '%s\n' '4ff24b228cd0e44e9174689ce5c4aa8c00a570554aed39044cb76d9640e6896d  bria.wav' |
            sha256sum --check --strict --status
    fi
)

POCKET_BUNDLE_FILES='79c013a554a54e63319c33c0cc8830cbbedc9b7e448ae7e26f7923ae11f9873e  lm_flow.onnx
255d1a9263c5abdf36034abfc19c11d21cc5f40f0f87d8361288e972cbd5c578  lm_main.onnx
e8f2f6d301ffb96e398b138a7dc6d3038622d236044636b73d920bab85890260  encoder.onnx
f267880fde6c58b17b0a8f3647eaf8dcfad321f833f32d583ebc2fb2d1a15f10  decoder.onnx
0b84e837d7bfaf2c896627b03e3f080320309f37f4fc7df7698c644f7ba5e6b1  text_conditioner.onnx
6fb646346cf931016f70c4921aab0900ce7a304b893cb02135c74e294abfea01  vocab.json
5be2f278caf9b9800741f0fd82bff677f4943ec764c356f907213434b622d958  token_scores.json
fe7b4ce83b8381cc5b216bbb4af73c570688d1b819c73bbaed8ca401f4677cd6  LICENSE'

fetch_parakeet() {
    local source='https://huggingface.co/Yiivgeny/parakeet-tdt-0.6b-v3-sherpa-onnx-fp16/resolve/936b807b9cd28d5811710c3e0c7b1b1c172e80ec/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-fp16'
    fetch_manifest_assets parakeet "$source" "$1"
    download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/en.wav' \
        148b936b43ce7c546a866e64da059f0458aee2d65e617f16e9d94f06e8d99ed6 "$1/source.wav"
}

fetch_kokoro() {
    local source='https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/resolve/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b'
    fetch_manifest_assets kokoro "$source" "$1"
}

fetch_nemotron_source() {
    local source='https://huggingface.co/csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-2026-06-11/resolve/44d1e59cb0f8d6f91dc32cb2af4a76b6130393f6'
    download "$source/encoder.onnx" e714a7cdd4a804dba85aea4cb0cffa5c0daef46752050d2738d1b502d4b4ab58 "$1/encoder.onnx"
    download "$source/encoder.data" 7584f85df76bc9ae6fbdfa53aa8d97b07a842525d1c501d536d77fd9e4f57ac7 "$1/encoder.data"
    download "$source/decoder.onnx" f9c59ee6fa130bc2ba349dbcbba7c74a4a960a98d4196295ba4e8e5d6bde6b68 "$1/decoder.onnx"
    download "$source/joiner.onnx" a6bd74c0a31cbde0da0368c1e29d171752108c7ad1231630e079a7d97ceee6f0 "$1/joiner.onnx"
    download "$source/tokens.txt" 729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a "$1/tokens.txt"
}

fetch_model() {
    if [[ "$#" != 2 ]]; then
        echo 'Usage: fetch-speech-model <pocket|kokoro|parakeet|nemotron-source> <model-directory>' >&2
        return 2
    fi
    mkdir -p "$2"
    case "$1" in
        pocket) fetch_pocket "$2" true ;;
        kokoro) fetch_kokoro "$2" ;;
        parakeet)
            fetch_parakeet "$2"
            sox "$2/source.wav" -r 16000 "$2/speech.wav"
            ;;
        nemotron-source) fetch_nemotron_source "$2" ;;
        *) echo "Unsupported probe model: $1" >&2; return 2 ;;
    esac
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    fetch_model "$@"
fi
