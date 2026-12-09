set -euo pipefail

scripts=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ "$#" != 1 && ( "$#" != 2 || ( "${2:-}" != --multilingual && "${2:-}" != --endpoint-holdout && "${2:-}" != --adaptive ) ) ]]; then
    echo 'Usage: stage.sh <directory> [--multilingual|--endpoint-holdout|--adaptive]' >&2
    exit 2
fi
target=$1
multilingual=${2:-}
mkdir -p "$target"
manifest="$scripts/fixtures.json"

download() {
    if [[ -f "$3" ]] && printf '%s  %s\n' "$2" "$3" | sha256sum --check --status; then
        return
    fi
    curl -fsSL --retry 2 --max-time 300 "$1" -o "$3"
    printf '%s  %s\n' "$2" "$3" | sha256sum --check --status
}

download "$(jq -er .smart_turn.model "$manifest")" \
    "$(jq -er .smart_turn.sha256 "$manifest")" "$target/smart-turn.onnx"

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
language_inputs=()
if [[ -n "$multilingual" ]]; then
    while IFS=$'\t' read -r language digest; do
        name=validation-00000-of-00001.parquet
        path="$target/$language-$name"
        download "$dataset/resolve/$revision/data/$language/$name" "$digest" "$path"
        language_inputs+=(--language "$language" "$path")
    done < <(jq -er '.multilingual_parquet | to_entries[] | [.key,.value] | @tsv' "$manifest")
fi
holdout=()
if [[ "$multilingual" == --endpoint-holdout || "$multilingual" == --adaptive ]]; then
    holdout+=(--holdout)
fi
if [[ "$multilingual" == --adaptive ]]; then
    holdout+=(--fresh --calibration-per-language "$(jq -er .adaptive.calibration_per_language "$manifest")")
fi
python3 -B "$scripts/../rust-turn-fixtures.py" "$target/original" "$target/replay" "${inputs[@]}" "${language_inputs[@]}" "${holdout[@]}"
reference_sha=$(jq -er '.live_grpc_baseline.reference_sha256' "$manifest")
actual_reference_sha=$(jq -sc '[.[] | [.id, .cohort, .expected, (.pause_ms // 0)]] | sort_by(.[0])' \
    "$target/replay/manifest.jsonl" | sha256sum)
if [[ "${actual_reference_sha%% *}" != "$reference_sha" ]]; then
    echo 'Staged clip IDs, cohorts, reference transcripts, or pause labels differ from the live gRPC baseline' >&2
    exit 1
fi
jq -e '.live_grpc_baseline' "$manifest" > "$target/replay/live-grpc-baseline.json"
