set -euo pipefail

scripts=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ "$#" != 2 || ( "$1" != fixtures && "$1" != reference ) ]]; then
    echo 'Usage: stage.sh <fixtures|reference> <directory>' >&2
    exit 2
fi
target=$2
mkdir -p "$target"
manifest="$scripts/fixtures.json"

download() {
    curl -fsSL --retry 2 --max-time 300 "$1" -o "$3"
    printf '%s  %s\n' "$2" "$3" | sha256sum --check --status
}

download "$(jq -er .smart_turn.model "$manifest")" \
    "$(jq -er .smart_turn.sha256 "$manifest")" "$target/smart-turn.onnx"

if [[ "$1" == fixtures ]]; then
    download "$(jq -er .smart_turn.extractor "$manifest")" \
        "$(jq -er .smart_turn.extractor_sha256 "$manifest")" "$target/pipecat_features.py"
    dataset=$(jq -er .dataset "$manifest")
    revision=$(jq -er .revision "$manifest")
    inputs=()
    while IFS=$'\t' read -r name digest; do
        download "$dataset/resolve/$revision/data/en/$name" "$digest" "$target/$name"
        inputs+=("$target/$name")
    done < <(jq -er '.parquet | to_entries[] | [.key,.value] | @tsv' "$manifest")
    SPEECH_REPLAY_MANIFEST="$scripts/../replay-clips.tsv" \
        bash "$scripts/../fetch-replay.sh" "$target/original"
    python3 -B "$scripts/../rust-turn-fixtures.py" "$target/original" "$target/replay" "${inputs[@]}"
fi
