# Offline token quality screen

Use these diagnostics alongside successful cards/hour when evaluating a lossy change. Teacher-forced predictions can diverge while a card still passes. A repeat in generated code can also be intentional.

## Compare predictions on the same prefix

The script reads a pair of existing native `inky check` dumps. Each dump stem has a `.tokens` file containing the actual forced input IDs, one decimal ID per line, and a `.logits` file containing the corresponding terminal rows of little-endian float32 logits. Take the vocabulary size from the model metadata. Use the same tokenizer and special-token ID map, model, context, and prefix on both arms, changing only the feature under test. Retain both builds, configuration, model and tokenizer digests with the experiment.

```sh
python3 tools/quality/token_screen.py compare private/control private/experiment --vocab 65536
```

The vocabulary size above is an example. Native `INK_CHECK_DUMP` writes both files. Inky's `check` path must exercise the feature under study for its dumps to say anything about that feature. The script reads one row at a time, validates identical input IDs and coverage, and compares every vocabulary ID, including special tokens with identical decoded text. It reports greedy mismatches, the first divergent prediction with its one-based prefix length, and mean and maximum full-vocabulary forward KL in nats. Equal logits use the first ID. A trimmed dump's first prefix length is reported explicitly.

Use `--require-argmax-parity` for an exactness check. The command writes its report and exits 1 for a greedy mismatch. Without that option a valid comparison exits 0. Missing or malformed inputs exit 2.

## Inspect long generated turns

```sh
python3 tools/quality/token_screen.py repeats private/turns.jsonl
```

Use native v2 Inky records with `output.token_ids` and explicit `output.server_inserted`. Only generated IDs participate, and server-inserted spans split the sequence. Each result identifies the record by its one-based input line. The report includes the number of eligible turns with at least 256 contiguous generated IDs. Short turns remain visible. Missing generated IDs from older records, empty outputs, and unknown insertion provenance count as unscorable.

Each witness is the earliest qualifying window, with zero-based start, exclusive end and the shortest period on a tie. For periods 1–512, the window spans at least four periods and at least 256 tokens. An exact witness matches every pair spaced one period apart. A near-or-exact witness requires at least 90% matching pairs. This detects periodicity across recorded generation, including legitimate repetitive code. Use the native grade and channel context to interpret a hit. Insertions or deletions that shift the period can escape the screen.

Keep dumps and native records private. The command emits counts, positions, divergence IDs and a hash of the forced input, without quoting prompts or generated text. Unit tests use synthetic data only.

The token-ID comparison, matched-prefix design and repetition screen draw on lbotinelly's ROCm benchmark and its validity review. The implementation reads Inky's native formats and compares the full vocabulary. [Upstream benchmark](https://github.com/lbotinelly/inkling-SoG-ROCm/tree/1788e40b699f2179001b17b808d960594e09ab06) · [Benchmark validity review](https://github.com/lbotinelly/inkling-SoG-ROCm/blob/1788e40b699f2179001b17b808d960594e09ab06/revisions/02-benchmark-validity.md)
