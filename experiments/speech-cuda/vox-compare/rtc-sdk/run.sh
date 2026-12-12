#!/bin/bash
set -euo pipefail

work=$(mktemp -d)
trap 'rm -f -- "$work/offer.json"; rmdir -- "$work"' EXIT

url=${1:?Vox HTTP URL is required}
timeout 35s node browser.mjs "$url" "$work/offer.json"
if [[ ! -s "$work/offer.json" ]]; then
    echo 'Browser did not emit an offer; cannot run the paired SDK probe.' >&2
    exit 1
fi
timeout 25s vox-rtc-sdk-check "$url" "$work/offer.json"
