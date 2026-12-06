#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" != 1 ]]; then
    echo 'Usage: fetch-speech-replay <fixture-directory>' >&2
    exit 2
fi

target=$1
mkdir -p "$target"
manifest="$target/clips.tsv"
: > "$manifest"
while IFS=$'\t' read -r corpus row id digest reference; do
    case "$corpus" in
        clean|other) dataset='openslr%2Flibrispeech_asr'; format=flac ;;
        ihm) dataset='edinburghcstr%2Fami'; format=wav ;;
        *) echo "Unsupported corpus: $corpus" >&2; exit 1 ;;
    esac
    metadata=$(curl -fsSL --retry 2 --max-time 30 \
        "https://datasets-server.huggingface.co/rows?dataset=$dataset&config=$corpus&split=test&offset=$row&length=1")
    printf '%s' "$metadata" | jq -e --arg id "$id" --arg reference "$reference" \
        '.rows[0].row | ((.id // .audio_id) == $id) and (.text == $reference)' > /dev/null
    url=$(printf '%s' "$metadata" | jq -er '.rows[0].row.audio[0].src')
    curl -fsSL --retry 2 --max-time 30 "$url" --output "$target/source"
    printf '%s  %s\n' "$digest" "$target/source" | sha256sum --check --status
    sox -D -t "$format" "$target/source" -r 16000 -c 1 -b 16 "$target/$id.wav"
    printf '%s\t%s\t%s\n' "$id" "$corpus" "$reference" >> "$manifest"
done < "${SPEECH_REPLAY_MANIFEST:-/usr/local/share/speech-replay/clips.tsv}"
rm "$target/source"
cd "$target"
sha256sum clips.tsv ./*.wav | sha256sum
