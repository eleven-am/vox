#!/bin/bash
set -euo pipefail

work=$(mktemp -d)
trap 'rm -f -- "$work/offer.json"; rmdir -- "$work"' EXIT

url=${1:?Vox HTTP URL is required}
shift
browser_limit=35s
if (( $# == 2 )); then browser_limit=75s; fi
browser_status=0
timeout "$browser_limit" node browser.mjs "$url" "$work/offer.json" "$@" || browser_status=$?
if [[ ! -s "$work/offer.json" ]]; then
    echo 'Browser did not emit an offer; cannot run the paired SDK probe.' >&2
    exit 1
fi
timeout 25s vox-rtc-sdk-check "$url" "$work/offer.json"
exit "$browser_status"
