#!/bin/sh
# Runtime-LoRA helpers (inkconvert lora-check / lora-merge, tools/inkconvert/lora.go). The adapter is read as data.
#
#   scripts/lora.sh check BASE.gguf ADAPTER_DIR [OFFICIAL.safetensors]
#       map every adapter matrix onto its GGUF tensor and check shapes; with the official checkpoint (or a slice of
#       it), compare the GGUF's attention rows with the official ones (orientation and row order).
#   scripts/lora.sh merge BASE.gguf ADAPTER_DIR [OUT.gguf]
#       the merge alternative to INK_LORA: W + (alpha/r) B A in fp32, attention q/k/v/o re-quantized to Q8_0, with a
#       report of how much of the update survives (Q8_0 and BF16). Without OUT it only reports.
set -eu
[ $# -ge 3 ] || { sed -n '2,10p' "$0" >&2; exit 2; }
cmd=$1 base=$2 adapter=$3 extra=${4:-}
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
(cd "$root/tools/inkconvert" && go build -o "$tmp/inkconvert" .)
case $cmd in
check) if [ -n "$extra" ]; then "$tmp/inkconvert" lora-check -in "$base" -adapter "$adapter" -official "$extra"; else "$tmp/inkconvert" lora-check -in "$base" -adapter "$adapter"; fi ;;
merge) if [ -n "$extra" ]; then "$tmp/inkconvert" lora-merge -in "$base" -adapter "$adapter" -out "$extra"; else "$tmp/inkconvert" lora-merge -in "$base" -adapter "$adapter"; fi ;;
*) echo "unknown command $cmd (check or merge)" >&2; exit 2 ;;
esac
