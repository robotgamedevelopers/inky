#!/bin/sh
# Checks a real packed weight file. Run it by hand after changing src/gguf/packed.rs or src/engine/packed*: the weights
# have their own licence, so no CI runner holds them. tokenizer.json must sit beside the packed file.
#   tests/packed-model.sh packed.weights inkling.gguf              every tensor binds; the tokenizer, settings and
#                                                                  unquantized tensors match an Inkling 2 Mini GGUF
#   tests/packed-model.sh packed.weights inkling.gguf unpacked.gguf   also: whole prompts, one packed part added at a time,
#                                                                  against the same weights in a GGUF (M5)
# With INKY_REFERENCE_OUTPUTS set to greedy outputs of the reference runtime, how closely the packed model follows them.
# With INKY_PACKED_GOLDEN set to golden experts of the file (see expert_words_equal_the_golden_experts), those too.
set -eu
[ $# -ge 2 ] && [ $# -le 3 ] || { echo "usage: $0 packed.weights inkling.gguf [unpacked.gguf]" >&2; exit 2; }
for f in "$@"; do [ -f "$f" ] || { echo "no file $f" >&2; exit 2; }; done
check() {
    out=$(INKY_PACKED_MODEL=$packed INKY_REFERENCE_GGUF=$reference INKY_UNPACKED_GGUF=$unpacked cargo test --locked --release \
        --bin inky "$1" -- --ignored --exact --nocapture 2>&1) || { printf '%s\n' "$out"; exit 1; }
    printf '%s\n' "$out"
    printf '%s\n' "$out" | grep -Eq '^test result: ok\. 1 passed; 0 failed;' || { echo "expected 1 passed; 0 failed" >&2; exit 1; }
}
packed=$1 reference=$2 unpacked=${3:-}
check gguf::packed::tests::a_real_packed_file_prepares
[ -z "$unpacked" ] || check engine::packed::tests::a_packed_model_runs_whole_prompts_like_its_gguf
[ -z "${INKY_REFERENCE_OUTPUTS:-}" ] || check engine::packed::tests::a_packed_model_follows_reference_outputs
[ -z "${INKY_PACKED_GOLDEN:-}" ] || check engine::packed::experts::tests::expert_words_equal_the_golden_experts
