#!/bin/sh
# Checks the packed weight reader against a real file: every tensor binds, and its tokenizer, settings and unquantized
# tensors match an Inkling 2 Mini GGUF, and its experts re-lay exactly. Run it by hand after changing src/gguf/packed.rs. The weights have their own
# licence, so no CI runner holds them. tokenizer.json must sit beside the packed file.
#   tests/packed-model.sh packed.weights inkling.gguf
set -eu
[ $# -eq 2 ] && [ -f "$1" ] && [ -f "$2" ] || { echo "usage: $0 packed.weights inkling.gguf" >&2; exit 2; }
for test in gguf::packed::tests::a_real_packed_file_prepares engine::expert_words::tests::a_real_packed_file_relays_exactly; do
out=$(INKY_PACKED_MODEL=$1 INKY_REFERENCE_GGUF=$2 cargo test --locked --release --bin inky \
    "$test" -- --ignored --exact --nocapture 2>&1) || { printf '%s\n' "$out"; exit 1; }
printf '%s\n' "$out"
printf '%s\n' "$out" | grep -Eq '^test result: ok\. 1 passed; 0 failed;' || { echo "expected 1 passed; 0 failed" >&2; exit 1; }
done
