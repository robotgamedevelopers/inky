#!/usr/bin/env bash
# scripts/refcheck-slice-end.sh — the window-boundary repro of scripts/refcheck.sh, no llama.cpp needed.
#
#   scripts/refcheck-slice-end.sh [MODES]      (MODES default "kv8 kv4 exact")
#
# Fixtures (tools/refcheck/fixtures/slice-end): the first N tokens of the long2k refcheck prompt (long2k.ids, as
# `inky reftok` renders it) and stock llama.cpp 18264f8's row (f16 cache, Metal) for the last prompt position.
# A row at position p is the vocabulary row after token p, predicting token p+1; NAME.tokens holds the real token
# p+1, so nll_* below are each side's NLL of the real text.
#   p1024  1024-token prompt, one prefill span, row 1023      (the bad case: window full, ring slots 0..1023)
#   p2048  2048-token prompt, row 2047                         (the shifted boundary)
#   p1023, p1025  rows 1022 and 1024                           (non-boundary controls)
#   d1024  1023-token prefill, then row 1023 through the pooled decode step (decode path, same position)
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
model=${MODEL:-$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf}
fx="$here/tools/refcheck/fixtures/slice-end"
out=$(mktemp -d)
clang++ -std=c++17 -O2 "$here/tools/refcheck/refcmp.cpp" -o "$out/refcmp"
if [[ -z "${INKY:-}" ]]; then
    (cd "$here" && cargo build --profile ci --locked -q)
    INKY="$here/target/ci/inky"
fi
printf 'case\tmode\tpos\tkind\tkl(llama||inky)\ttop_llama\ttop_inky\tnext\tnll_llama\tnll_inky\n'
for c in ${1:-kv8 kv4 exact}; do
    for f in p1023 p1024 p1025 p2048 d1024; do
        INK_REFDUMP_OUT="$out/$f.$c" nice -n 10 "$INKY" refdump -m "$model" --ref "$fx/$f" "--$c" 2>/dev/null
        "$out/refcmp" "$fx/$f" "$fx/$f.logits" "$out/$f.$c.logits" "$f" "$out/$f.$c.tsv" > /dev/null
        tail -1 "$out/$f.$c.tsv" | awk -F'\t' -v f="$f" -v c="$c" 'BEGIN{OFS="\t"} {print f, c, $1, $2, $3, $4, $5, $8, $9, $10}'
    done
done
