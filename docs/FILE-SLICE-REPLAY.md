# Native cartridge reuse on file slices

A 9,504-token Rust source cartridge reduced cold prefill from **8,902 to 2,802 ms** for a full-file read and from **5,298 to 2,445 ms** for an interior slice. An edit in the middle still permitted two verified matches. Changing the identifier on every line produced zero matches. On immediate identical repeats, ordinary exact-prefix reuse was faster than restitching. These are single-lane mechanism measurements on a separate M5 Mini with 64 GiB, using the Inkling-2-Mini Q4_K_M GGUF. Fleet throughput and patch correctness were outside this experiment.

## Measurements

Each cell contains one request. All 16 requests completed with four generated tokens. Each (case, cartridge) combination started a fresh process. The warm request immediately repeated the cold request byte-for-byte. Both arms enabled native K/V stitching. Only the mounted arm had a cartridge. The service had no other requests, so the change in its authenticated stitch counters is attributable to that individual request. Cold describes process cache state. The OS file cache was not flushed.

| Source in request | Tokens | Cache | Prefill ms without → with cartridge | Request wall s without → with | Exact prefix tokens without → with | Stitched tokens without → with | Hits without → with |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Full | 9,527 | Cold | 8,902 → 2,802 | 9.012 → 3.074 | 0 → 0 | 0 → 6,848 | 0 → 1 |
| Full | 9,527 | Warm | 194 → 2,782 | 0.285 → 3.041 | 9,472 → 0 | 0 → 6,848 | 0 → 1 |
| Interior slice | 5,855 | Cold | 5,298 → 2,445 | 5.405 → 2.630 | 0 → 0 | 0 → 3,200 | 0 → 1 |
| Interior slice | 5,855 | Warm | 153 → 2,446 | 0.242 → 2.613 | 5,824 → 0 | 0 → 3,200 | 0 → 1 |
| Edited midpoint | 9,527 | Cold | 9,582 → 5,662 | 9.693 → 5.882 | 0 → 0 | 0 → 4,224 | 0 → 2 |
| Edited midpoint | 9,527 | Warm | 195 → 5,869 | 0.288 → 6.072 | 9,472 → 0 | 0 → 4,224 | 0 → 2 |
| Lookalike | 9,527 | Cold | 9,769 → 9,810 | 9.879 → 9.925 | 0 → 0 | 0 → 0 | 0 → 0 |
| Lookalike | 9,527 | Warm | 193 → 193 | 0.284 → 0.284 | 9,472 → 9,472 | 0 → 0 | 0 → 0 |

The matched full-file, slice and edited requests saved 5.94, 2.77 and 3.81 seconds of cold request wall time. A standalone pack of the 22,880-byte UTF-8 source took **17.066 seconds of process wall time**, including model loading and warmup. The packer reported 8,831 ms of prefill, 643 ms of writing, 16 stripped sink tokens and 149 KV4 pages. The signed cartridge was 80,613,376 bytes (76.88 MiB). At this particular cold full-file saving, three independent cold exposures cover the measured pack wall time; that calculation excludes mount time, storage costs, and subsequent warm repeats.

The lookalike miss shows that repeated structure alone did not qualify. The matched intervals must retain the left and right healing margins. The native matcher requires a 2,688-token shared span and reserves 1,024 and 1,536 tokens, respectively; short slices can miss. After approximate stitching, Inky deliberately excludes the resulting blocks and checkpoints from the exact prefix cache. That explains why the repeated mounted reads reported zero exact-prefix tokens and stitched again. [Matcher and retention rules](../src/serve/block_cache.rs)

**Quality limit.** The prompt asked for “OK”. The recorded run counted completion tokens and did not retain reply text, so even acknowledgement correctness was unverified. A source-dependent quality check should require the same correct answer with and without the cartridge, including the changed value in the edited region and a needle in a stitched interval. Neither a stitch hit nor lower prefill time establishes that result.

## Reproduction

The fixture has 352 numbered Rust functions. The slice takes lines 69–284 inclusive. The edit replaces `wrapping_add(2176)` with `wrapping_sub(2177)`. The lookalike replaces `field_` with `table_` throughout. The runner packs the original file once, alternates which arm runs first across cases, and shuts down each of its own listeners after the warm request. Request settings are `temperature=0`, seed 113, `reasoning_effort=none`, and `max_tokens=4`. Server settings are default mode, KV4, 1 lane, queue depth 1, 16,384-token context, and an ephemeral keyed loopback port. [Experiment runner](../scripts/check-file-slice-cartridges.py)

On an idle reserved Mac with an authorized local GGUF, build and run from the repository checkout. Supply a fresh output directory.

```sh
cargo build --locked --profile ci --bin inky
nova-reserve run --wait 30s --why file-slice-native -- \
  python3 -I scripts/check-file-slice-cartridges.py \
    --binary target/ci/inky --model "$MODEL_PATH" --room "$NEW_RUN_DIR"
```

The runner writes `results.jsonl` with pack cost and per-request measurements. It generates temporary keys in process memory. The measured binary SHA-256 was `22513d23d30d79b431ff8b0ba6892ee62985d57225ebbbf1a127a7981dee6c49` and the source fixture SHA-256 was `f4e9fd422987ab26cf052f5e4aa77928d5eaafba248634ab9e364d442f3a8a52`.

The model-free regression exercises the production catalog, matcher, asynchronous stage, and stitched-token counter with signed synthetic KV pages. It checks the declared donor file and compares the exact source and recipient token slices for each staged block range. In its byte-token fixture, the full, interior and edited cold requests applied 4,672, 1,536 and 2,048 fixture tokens respectively. Short, lookalike and line-numbered reads applied zero. These counts use a test vocabulary and differ from the GGUF measurements above. Reproduce with `cargo test --locked --profile ci --bin inky file_slice_cartridge_pairs -- --ignored --nocapture`. [Matcher regression](../src/serve/block_cache/tests/file_slice.rs)
