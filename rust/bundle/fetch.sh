#!/usr/bin/env bash
set -euo pipefail

source /work/fetch-model.sh

SENSE_VOICE_ARCHIVE=sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17
SENSE_VOICE_FILES='f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc  tokens.txt
c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51  model.int8.onnx'
CED_ARCHIVE=sherpa-onnx-ced-small-audio-tagging-2024-04-19
CED_FILES='cdd1049833c4b86127c2773ac0d14a2754b6a6d0d1798002ed5c66e699708429  class_labels_indices.csv
ccb9f661014c047e5878a140eda1d816b5579a9ac32a196f062240872e32f489  model.int8.onnx'

extract_archive_files() {
    local archive=$1 root=$2 files=$3 directory=$4 name
    local -a members=()
    while read -r _ name; do
        members+=("$root/$name")
    done <<< "$files"
    tar -xjf "$archive" -C "$directory" --strip-components=1 -- "${members[@]}"
    (cd -- "$directory" && printf '%s\n' "$files" | sha256sum --check --strict --status)
}

fetch_speech_context() (
    local directory=$1
    local releases=https://github.com/k2-fsa/sherpa-onnx/releases/download
    local scratch
    scratch=$(mktemp -d)
    trap 'rm -rf -- "$scratch"' EXIT
    mkdir -p "$directory"/{sense-voice,sounds}
    download "$releases/asr-models/$SENSE_VOICE_ARCHIVE.tar.bz2" \
        7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e "$scratch/sense-voice.tar.bz2"
    extract_archive_files "$scratch/sense-voice.tar.bz2" "$SENSE_VOICE_ARCHIVE" "$SENSE_VOICE_FILES" "$directory/sense-voice"
    download "$releases/audio-tagging-models/$CED_ARCHIVE.tar.bz2" \
        a3c9ef3e7f8dcf2720b148bb3c32a882a896a4abb00450a6c091772c54d11ef5 "$scratch/ced.tar.bz2"
    extract_archive_files "$scratch/ced.tar.bz2" "$CED_ARCHIVE" "$CED_FILES" "$directory/sounds"
    download 'https://raw.githubusercontent.com/audioset/ontology/v1/ontology.json' \
        9c685f4403eecc3ca9be37fd7285cf212feaaea6ff7229d3e7ca89e0d1f2d15d "$directory/sounds/ontology.json"
)

models=/opt/vox/models
licenses=/usr/local/share/vox/licenses
mkdir -p "$models"/{parakeet,kokoro,chatterbox,speech-context} "$licenses"
fetch_parakeet "$models/parakeet"
fetch_kokoro "$models/kokoro"
fetch_speech_context "$models/speech-context"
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
