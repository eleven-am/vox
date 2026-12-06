#!/usr/bin/env bash
set -euo pipefail

download() {
    local url=$1 checksum=$2 target=$3
    curl --fail --silent --show-error --location --retry 2 --max-time 150 \
        "$url" --output "$target"
    printf '%s  %s\n' "$checksum" "$target" | sha256sum --check --status
}

fetch_pocket() {
    local source='https://huggingface.co/csukuangfj2/sherpa-onnx-pocket-tts-2026-01-26/resolve/5a22659f9d846e970383c8efdb80d9b705a191ee'
    download "$source/lm_flow.onnx" 79c013a554a54e63319c33c0cc8830cbbedc9b7e448ae7e26f7923ae11f9873e "$1/lm_flow.onnx"
    download "$source/lm_main.onnx" 255d1a9263c5abdf36034abfc19c11d21cc5f40f0f87d8361288e972cbd5c578 "$1/lm_main.onnx"
    download "$source/encoder.onnx" e8f2f6d301ffb96e398b138a7dc6d3038622d236044636b73d920bab85890260 "$1/encoder.onnx"
    download "$source/decoder.onnx" f267880fde6c58b17b0a8f3647eaf8dcfad321f833f32d583ebc2fb2d1a15f10 "$1/decoder.onnx"
    download "$source/text_conditioner.onnx" 0b84e837d7bfaf2c896627b03e3f080320309f37f4fc7df7698c644f7ba5e6b1 "$1/text_conditioner.onnx"
    download "$source/vocab.json" 6fb646346cf931016f70c4921aab0900ce7a304b893cb02135c74e294abfea01 "$1/vocab.json"
    download "$source/token_scores.json" 5be2f278caf9b9800741f0fd82bff677f4943ec764c356f907213434b622d958 "$1/token_scores.json"
    download "$source/test_wavs/bria.wav" 4ff24b228cd0e44e9174689ce5c4aa8c00a570554aed39044cb76d9640e6896d "$1/bria.wav"
}

fetch_parakeet() {
    local source='https://huggingface.co/Yiivgeny/parakeet-tdt-0.6b-v3-sherpa-onnx-fp16/resolve/936b807b9cd28d5811710c3e0c7b1b1c172e80ec/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-fp16'
    download "$source/encoder.onnx" f0dafda301c6524b5aaef10323179915802811d44f9b39471c64d2e3eea2742d "$1/encoder.onnx"
    download "$source/decoder.onnx" 4ce6dc314db45c8c89e07b91eb1ab99415936f4c8ae158e827bb3a1e4ea2d286 "$1/decoder.onnx"
    download "$source/joiner.onnx" 453533b4f6ce029c184cdd75d73038d4f811094201a6467126a9df7e11b18b1f "$1/joiner.onnx"
    download "$source/tokens.txt" d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d "$1/tokens.txt"
    download 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/en.wav' \
        148b936b43ce7c546a866e64da059f0458aee2d65e617f16e9d94f06e8d99ed6 "$1/source.wav"
    sox "$1/source.wav" -r 16000 "$1/speech.wav"
}

fetch_parakeet_nemo() {
    local source='https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/1b6821cbe889fcf82347cb95c3f8f0c7515a60e9'
    local checkpoint='parakeet-tdt-0.6b-v3.nemo'
    curl --fail --silent --show-error --location --retry 2 --max-time 600 \
        "$source/$checkpoint" --output "$1/$checkpoint"
    printf '%s  %s\n' 3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d "$1/$checkpoint" |
        sha256sum --check --status
}

fetch_nemotron_source() {
    local source='https://huggingface.co/csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-160ms-2026-06-11/resolve/44d1e59cb0f8d6f91dc32cb2af4a76b6130393f6'
    download "$source/encoder.onnx" e714a7cdd4a804dba85aea4cb0cffa5c0daef46752050d2738d1b502d4b4ab58 "$1/encoder.onnx"
    download "$source/encoder.data" 7584f85df76bc9ae6fbdfa53aa8d97b07a842525d1c501d536d77fd9e4f57ac7 "$1/encoder.data"
    download "$source/decoder.onnx" f9c59ee6fa130bc2ba349dbcbba7c74a4a960a98d4196295ba4e8e5d6bde6b68 "$1/decoder.onnx"
    download "$source/joiner.onnx" a6bd74c0a31cbde0da0368c1e29d171752108c7ad1231630e079a7d97ceee6f0 "$1/joiner.onnx"
    download "$source/tokens.txt" 729cc103155bafa785f9cd45746cd41cabe97eab7182fc04d594129587958f8a "$1/tokens.txt"
}

if [[ "$#" != 2 ]]; then
    echo 'Usage: fetch-speech-model <pocket|parakeet|parakeet-nemo|nemotron-source> <model-directory>' >&2
    exit 2
fi

mkdir -p "$2"
case "$1" in
    pocket) fetch_pocket "$2" ;;
    parakeet) fetch_parakeet "$2" ;;
    parakeet-nemo) fetch_parakeet_nemo "$2" ;;
    nemotron-source) fetch_nemotron_source "$2" ;;
    *) echo "Unsupported probe model: $1" >&2; exit 2 ;;
esac
