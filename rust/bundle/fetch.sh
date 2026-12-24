#!/usr/bin/env bash
set -euo pipefail

source /work/fetch-model.sh

models=/opt/vox/models
licenses=/usr/local/share/vox/licenses
mkdir -p "$models"/{parakeet,kokoro,chatterbox} "$licenses"
fetch_parakeet "$models/parakeet"
fetch_kokoro "$models/kokoro"
bash /work/chatterbox/fetch.sh "$models/chatterbox"
printf '%s  %s\n' 5a0abfa4eae210ecacdad1d6ab01f66c73754deba03460756b93e1a0bc8895e1 /work/chatterbox-default-voice.wav |
    sha256sum --check --strict --status
install -m 0644 /work/chatterbox-default-voice.wav "$models/chatterbox/default-voice.wav"

turn_manifest=/work/fixtures.json
turn_url=$(jq -er .smart_turn.model "$turn_manifest")
turn_digest=$(jq -er .smart_turn.sha256 "$turn_manifest")
download "$turn_url" "$turn_digest" "$models/smart-turn.onnx"

download 'https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_0/raw/f7b96bb6bef5c5da4d3aa4f4e0498fbbf62dc78b/LICENSE' \
    cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 "$licenses/Kokoro-Apache-2.0.txt"
download 'https://raw.githubusercontent.com/pipecat-ai/smart-turn/24c720337e17befe0413bbc93b3504036c3a3bdc/LICENSE' \
    0d66364067f678c08586ebb60a16a2aed4fa081ec11057df35585759ce0e774f "$licenses/Smart-Turn-BSD-2-Clause.txt"
download 'https://raw.githubusercontent.com/snakers4/silero-vad/caddb3b7ce1dee88a14d5621a0e9a8fdeb2c2c48/LICENSE' \
    2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b "$licenses/Silero-MIT.txt"
download 'https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v2.0.3/LICENSE' \
    cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30 "$licenses/Sherpa-ONNX-Apache-2.0.txt"
download 'https://raw.githubusercontent.com/microsoft/onnxruntime/refs/tags/v1.28.2/LICENSE' \
    2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c "$licenses/ONNX-Runtime-MIT.txt"
download 'https://raw.githubusercontent.com/microsoft/onnxruntime/refs/tags/v1.28.2/ThirdPartyNotices.txt' \
    0e07b95f3a8d6230037707c5c4a2b554d12c4cb67369669ac255635528ffcee2 "$licenses/ONNX-Runtime-ThirdPartyNotices.txt"
download 'https://raw.githubusercontent.com/resemble-ai/chatterbox/master/LICENSE' \
    4248e910a928849fe5815a0f9236e17fa07768d95b9193212752c464b93d6caa "$licenses/Chatterbox-MIT.txt"
cp /work/THIRD_PARTY.md "$licenses/"

cd -- "$models"
find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > "$licenses/MODELS.SHA256SUMS"
