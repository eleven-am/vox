#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: bash fetch.sh <model-directory>" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "$0")" && pwd)
manifest=$root/model.sha256
if [[ ! -f "$manifest" ]]; then
    manifest=$root/../../../rust/vox-runtime/src/cuda/chatterbox.sha256
fi
test -r "$manifest"
revision=d21799bd0354adb85e348b8a0442a8405110a2cf
source="https://huggingface.co/ResembleAI/chatterbox-turbo-ONNX/resolve/$revision"
mkdir -p "$1/onnx"
cd -- "$1"

while read -r digest file; do
    if printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status; then
        continue
    fi
    curl --fail --silent --show-error --location --retry 2 --max-time 600 "$source/$file" --output "$file.part"
    printf '%s  %s\n' "$digest" "$file.part" | sha256sum --check --status
    mv -- "$file.part" "$file"
done < "$manifest"

sha256sum --check --strict "$manifest"
