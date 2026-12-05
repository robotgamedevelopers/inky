# Fast-path audit (sprint-bench/fast @ db68d85)

Every place where one setting, mode, model property or environment variable switches a speed path off, checked
against the code on `sprint-bench/fast` at `db68d85` (2026-12-03), not against PR descriptions. Line numbers are
for that commit.

`inky serve` defaults: non-exact, **KV4** cache (`src/main.rs:895-905`: no `--kv8` and no `--exact` means
`kv4 = true`), `--sparse-topk 128` from 64K tokens (`src/main.rs:53`, `src/engine.rs:263`), `--kv-stitch` on,
Metal 4 tensor (MPP) kernels on M5.

Column "Kind": **real** = a correctness or arithmetic constraint (the fast path would change results the mode
promises, or cannot exist); **missing** = nobody wrote the kernel or the wiring yet; **measured** = the fast path
exists and was measured slower, so off is the right default; **dev** = a developer A/B switch that should never be
set in a scored run.

The runtime report (`fast_paths` on `/health`, `[fast-paths]` block at `inky serve` startup) is computed by
`engine::fast_paths::report` (`src/engine/fast_paths.rs`) from the same gate functions the engine calls when it picks
kernels; the ids in the first column are the ids in that report. Rows without a runtime id (`gemm_decode_specialised`,
`small_t_gemm`, `kv4_dc`, `decode_splits`, `prefill_chunk`) are per-step, off-M5, or quality/dev knobs and are not
reported.

### Using the report in a run gate

- `/health` -> `fast_paths`: `{"paths": {id: {"on", "kind", "reason"}}, "off": N, "unaccepted": [ids], "require",
  "opt_out"}`. `kind` is `opt_out` (a switch naming the path), `default_off` (measured default, turning it on is an
  arm), `mode` (another setting, mode or the hardware rules it out) or `missing` (not implemented for this
  combination or weight format). A gate checks `unaccepted == []`; a `/health` without `fast_paths` is a binary
  older than the report and fails the gate. The object is computed once at startup and does not change while the
  server runs; ids are stable (`engine::fast_paths::IDS`), `reason` is prose for people, not for matching.
- `INK_REQUIRE_FAST_PATHS=1`: refuse to start (exit 2) while `unaccepted` is non-empty. Default: a `WARNING` line in
  the startup block and the server starts (existing tests unchanged).
- `INK_FAST_PATH_OPT_OUT=id,id`: accept these ids as deliberate (e.g. `--exact` runs:
  `tc_prefill_attn,tc_decode_attn,sparse_topk,kv_stitch`). Unknown ids exit 2.
- Environment variables, not flags: AGENTS.md rule 2 forbids new user-facing flags; `INK_*` is the house form.
- An on-by-default path's explicit opt-out (`INK_TC_ATTN_DEC=0`) is reported as `opt_out` naming the variable, which `INK_REQUIRE_FAST_PATHS=1` accepts.

## 1. Gates that switch a speed path off

| id | Where | Fast path lost | Switched off by | Kind | Cost when off | Fix |
|---|---|---|---|---|---|---|
| `mpp_tensor` | `src/engine.rs:3660` `effective_use_mpp_for_tuning`; `src/tuning.rs:80` | Every Metal 4 tensor kernel: `k_gemm_t`, `k_moe_gemm_t`, fp16 prefill (`hgemm`), tensor-core attention, grouped MoE decode | `--no-mpp`, `INKY_DISABLE_MPP=1`, `INK_NO_TENSOR`, tuning `use_mpp = false` (M1-M4, both m3-ultra tunings) | real off M5 (no tensor units); dev on M5 | everything below; whole-model multiples | none on M5; report it |
| `hgemm` | `src/engine/model.rs:234`, `:276-282` (`layout_ok` fallback, `src/engine.rs:4999`) | fp16 prefill GEMMs, half q/gate, and everything gated on `hgemm`: TC prefill attention, tail trim, grouped MoE decode, prefill MoE specialisations | `INK_NO_HGEMM`; MPP off; tensor accumulator layout probe failing on this GPU/OS (prints one line, "using the slower prefill path") | dev / real (layout) | large; prefill path is the slow fallback | already logs; now in the report |
| `tc_prefill_attn` | `src/engine.rs:12149` `prefill_tc_attn`, used at `:8652` and `:3694` | Tensor-core prefill attention `k_attn_tc_fixed_b` / `_blk` | `--exact`; `INK_NO_TC_ATTN`; `hgemm` off. **Not** `--kv8` any more: #234 (`ab40d02`) added KV8; the brief's `tc_attn = hatt && !kv8` is stale | real for `--exact` (prefill must write decode's bits, `decode_kv_exact_ceiling`) | +46..66 % prefill on a 21K prompt (`2c39775`); ~2.5x on KV8 before #234 | none for exact; report it |
| `tc_decode_attn` | `src/engine/fast_paths.rs` `tc_decode_attn_gate`, used in `src/engine.rs` `encode_layer`, `split_attn` and `tc_dec_attn` | Tensor-core decode attention `k_attn_tc_dec`, `_solo`, `k_attn_tc_sparse_dec`, `k_attn_tc_grp_dec` | **On by default for FP16 and KV8** since `rowan/tc-dec-default`; **off by default for KV4** (`default_off`): it fails the M5 defaultgate (long1600:dec0 KL 2.09 vs limit 0.5, max_abs 16.9 vs 6.0; with `INK_TC_ATTN_DEC=0` mean KL 0.095, worst 0.450, max_abs 4.90, as v3.0.2; Stella at `241e1355`). `INK_TC_ATTN_DEC=1` forces it on in every format. Off with `INK_TC_ATTN_DEC=0` (explicit opt-out, accepted by `INK_REQUIRE_FAST_PATHS`), `INK_NO_TC_ATTN` (opts out of tensor-core attention, prefill and decode), `--exact` (mode) or `hgemm` off. KV8 has its own kernel bodies (#268: int8 straight into `matmul2d` in solo/grouped, 0 ULP from KV8 TC prefill on sealed rows; fp16-staged in L2/sparse) | real for `--exact`; explicit opt-out otherwise | #268 M5 Max, 24-lane W24 decode control: 241.70 -> 256.69 rows/s vs the #294 simdgroup decode (+6.2%), 223.15 -> 256.69 vs v3.0.x (+15%), p50 step 99.2 -> 93.5 ms, KL inside the relative bound. No scored correct-cards/h run with it on yet | none; `ArithKnobs::tc_dec` keeps `decode_exact_ceiling` at 0 (no whole-step crosspath gate covers a TC decode step) |
| `tail_trim` | `src/engine.rs` (`encode_spans_x`, `TailPlan`), `fast_paths::tail_trim_step` | Last-layer tail trim (queries/attention/O-proj/FFN of the last layer only on each span's last 8 rows; one span in place, several gathered into compact rows) | `INK_NO_TAIL`; `hgemm` off; any verify step (`verify_k`, DSpark / prompt lookup: needs every row's logits, real); a span of `t <= 16` keeps all its rows | real for verify | one layer's query side of each prefill step, single- or multi-span | done (multi-span: `rowan/fast-multilane-tail-trim`) |
| `mixed_tail_trim` | `src/engine.rs` (`encode_spans_x`, `TailPlan::for_step`, the decode FFN post-conv into the compact output), `fast_paths::mixed_tail_trim_gate` / `tail_trim_step` | Last-layer tail trim on a mixed step's prefill spans; its one-row decode rows keep their row, at compact row `si` = batch row `si`, where the fused decode kernels read and write it | On by default; `INK_MIXED_TAIL_TRIM=0` opts out; `INK_NO_TAIL`, `hgemm` off or `INK_MIXED_STEPS=0` take it with them; verify steps as `tail_trim`; a runtime LoRA batch (`INK_LORA`) keeps every multi-span step untrimmed (its q / o jobs address batch rows, a pre-existing gap of the multi-span trim found in review) | opt-out | the last layer's query side over every prefill row of each mixed step | not yet measured on M5; bit-identity gate `mixed_tail_trim_matches_untrimmed_mixed_step_bit_for_bit_on_m5` (nightly m5-full) not yet run |
| `batched_span_logits` | `src/engine.rs` (`Engine::span_logits_batched`, `span_logits_gemms`), `fast_paths::span_logits_batch_step` | One LM-head GEMM over every logits row of a multi-span prefill step (the ~380 MiB output matrix read once, not once per span that reads logits); rows land in `b.lg` directly when the spans reading logits are `0..m`, else through the idle MoE scratch (`b.yd`) and a `k_rowcopy` scatter | `INK_PER_SPAN_LOGITS`; `hgemm` off (the f32 head is a matrix-vector per span); a single span (`ar.logits`); decode and verify have their own heads | dev (A/B switch) | one output-matrix read per extra logits span in a prefill step | not yet measured on M5 (`rowan/fast-batched-span-logits`) |
| `sep_comb` | `src/engine/model.rs:235`; serve refuses at `src/engine.rs:4816` | Separate split-combine pass (needed by batched decode) | `INK_FUSE_COMB` | dev; serve refuses to start | n/a (refused) | none |
| `fused_topk` | `src/engine/model.rs:236`, `src/engine.rs:11759`, `:11778` | Router top-k fused into the router kernel | `INK_SEP_TOPK` | dev | small | none |
| `grouped_decode_attn` | `src/engine.rs:7957`, `build_decode_groups` `:12240` | Shared-K/V grouped decode attention (`k_attn_grp_dec`: one K/V tile read for up to 8 lanes) | `INK_NO_GRP_DEC`; a single decoding lane (`n <= 1`, nothing to share) | dev | grows with lanes sharing a prefix (`4e5d9bd`) | none |
| `grouped_moe_decode` | `src/engine.rs:9609-9611`, `:6176` `want_decode_sized` | Right-sized single-read grouped MoE decode (`k_moe_dec_sg4/sg8`) | `INK_OLD_MOE_DEC`; `INK_NO_GRP_MOE` (cnt=1 tiles); `hgemm` off; more than `MAX_SPANS` (128) rows in the step | dev; 128 rows is a buffer bound | `41fe720`: 1.82x at 16 lanes, 2.94x at 32, 3.75x at 64 | none |
| `decode_gemm` | `src/engine.rs` `gemm_h_dec` | Decode-sized dense fp16 GEMMs (`k_gemm_dec_sg4*`) | `INK_OLD_MOE_DEC`; rows > 128 | dev | small (one GEMM per loop) | none. Fixed on `rowan/fast-dspark-sparse`: the controller-down GEMM of a verify step now takes `want_decode_sized` like QKV / output / router |
| `small_t_gemm` | `src/engine.rs:4851` | Metal 3 small-batch GEMMs (`k_gemm_dec`, `k_moe_gemm_dec`) | Only on the non-tensor path; `INK_NO_GEMM_DEC` | n/a on M5 (tensor path has its own kernels) | none on M5 | none |
| `batched_mix` | `src/engine.rs:5924` | Concurrent batched mixer jobs (`k_mix_b_*`) | `INK_OLD_MIXB` | dev | unknown | none |
| `moe_prefill_specialised` | `src/engine.rs:293-317` `moe_sg_kernel_for` | Format-specialised prefill MoE (`k_moe_sg8_gu_q4k`, ...) | `INK_GENERIC_MOE=1`; an expert type the loader accepts (`src/engine/model.rs:402-403`: gate/up Q4_K, Q8_0, NV4, MX8, Q3_K, Q2_K, Q3_0; down Q8_0, Q5_0, NV4, MX8, Q3_0) but with no instance: **Q3_K, Q2_K, Q3_0** | dev / **missing** (low-bit formats) | per-token format branches in the hottest prefill kernel | add instances if a served file uses those formats |
| `moe_decode_specialised` | `src/engine.rs:339` `moe_dec_sg4_kernel` | Format-specialised sg4 decode MoE | expert type outside Q4_K / Q5_0 / Q8_0 / Q6_K: **NV4 and MX8 (the native formats), Q3_K, Q2_K, Q3_0 fall to the generic `k_moe_dec_sg4_4k`** | **missing** | unknown; decode MoE is the decode hot path | add NV4 / MX8 instances (the runtime report names the formats of the loaded file) |
| `moe_decode_rg` | `src/engine.rs` `moe_dec_rg_kernel`, `MoeRgDec::pick` | Register-fed MoE decode for class 1 (1..=64 tokens per expert): `k_moe_dec_rg1_*` dequantize straight into the matmul's right-input cooperative tensor, no threadgroup staging or barriers; bit-identical to `k_moe_dec_sg4*` | `INK_OLD_MOE_RG=1`; grouped MoE decode off; a part (gate/up or down) of a type outside Q4_K / Q8_0 / Q5_0 keeps the sg4 kernel | dev / **missing** (other formats) | see the PR (kbench and `inky prof` on M5) | add instances if a served file uses other formats |
| `gemm_decode_specialised` | `src/engine.rs:325` `gemm_dec_sg4_kernel` | Format-specialised dense decode GEMM | more than one segment in the GEMM (fused QKV), or a type outside Q4_K / Q6_K / Q8_0 / BF16 | **missing** | unknown | multi-segment specialisation when all segments share a type |
| `sparse_topk` | `src/main.rs` CLI parsers and `fast_paths::default_sparse_topk_dropped_by`; `src/engine.rs` `encode_verify_sparse_rows` | Sparse decode above `--sparse-min-ctx` (65,536 by default) | KV8 defaults off; `--sparse-topk K` opts in. KV4 defaults to K128/A16. `--exact` and `--full-attn-budget` select dense attention. | **measured** off for KV8 | M5 Max, Inkling-2-Mini Q4KM-attnQ8, `e33d99b3`, 70,000 prompt tokens, identical dense prefill and 128 teacher-forced decode tokens. All 128 sparse tasks executed. Across 129 logit comparisons the mean KL was 0.00394, p99.9 and maximum were 0.09239, five exceeded 0.05 (zero allowed), and 99.2% of top tokens agreed. | Requalify sparse decode on the long-context KL gate. |
| `sparse_prefill` | `src/engine/fast_paths.rs` `sparse_prefill_gate`, used by `Engine::encode_spans` (`encode_sparse_prefill_select`); `src/engine/sparse_prefill.rs` | SSA-style sparse top-k prefill attention: per 64-row query block past `INK_SPARSE_PREFILL_MIN_CTX` (65,536 tokens by default), top-k key blocks by the sparse-decode sketches, masked tiles in `k_attn_tc_fixed_blk` | **Off by default** (`default_off`; tried on in #305, turned back off). `INK_SPARSE_PREFILL=1` opts in; then it needs tensor-core prefill attention, the `--sparse-topk` sketches and no `--full-attn-budget`, and a missing prerequisite reports that prerequisite's kind | **measured** off | M5, Stella at `e8bca79d`, 70K production-model probe: it ran (72 sparse passes, 27.2% of causal blocks kept, no dense fallbacks) but prefill was slower (62.2 s vs 54.0 s dense) and long-context KL failed (mean 0.01314 vs limit 0.01, max 0.58772 at token 70052 vs limit 0.10, 6 positions over 0.05). Decode retrieval is controlled separately by `--sparse-topk` | a selection that is faster than dense and holds the KL limit |
| `tc_exp2` | `src/engine/fast_paths.rs` `tc_exp2_gate`, used by `tc_softmax_defines` (`src/engine.rs`) when `into_engine_mode` builds the KV8 library | `exp2` softmax in `k_attn_tc_fixed_b` / `_blk` (`TC_ATT_EXP2`: scores in log2 units, `log2(e)` folded into K's row scale) | **Off by default** (`default_off`): under `--kv8` it fails the M5 TC-vs-simdgroup confident-KL criterion (two confident positions at KL ~0.0019 vs 1e-4; with both reorderings off worst 0.017 vs the scalar reference 0.061, 48/48 top-1; Stella at `241e1355`). `INK_TC_EXP2=1` opts in under `--kv8`. FP16 and KV4 never take it ("KV8 only"); moot when tensor-core prefill attention is off | **measured** off (M5 quality gate); inexact reordering (#271) | one multiply per score for `exp`. Speed not measured on M5 | a reordering that holds the confident-KL bound |
| `tc_lazy_rescale` | `src/engine/fast_paths.rs` `tc_lazy_rescale_gate`, used by `tc_softmax_defines` | FlashAttention-4 conditional rescale (`TC_ATT_LAZY_RESCALE`, threshold 8): most tiles skip the `O *= alpha` pass | **Off by default** (`default_off`): under `--kv8` it fails the M5 TC-vs-simdgroup confident-KL criterion (step 17 KL 0.01277 vs 1e-4; with both reorderings off worst 0.017 vs the scalar reference 0.061, 48/48 top-1; Stella at `241e1355`). `INK_TC_LAZY_RESCALE=1` opts in under `--kv8`. FP16 and KV4 never take it ("KV8 only"); moot when tensor-core prefill attention is off | **measured** off (M5 quality gate); inexact reordering (#271) | the `O *= alpha` pass on tiles whose max moved by less than 8. Speed not measured on M5 | a reordering that holds the confident-KL bound |
| `mixed_steps` | `src/engine/fast_paths.rs` `mixed_steps_gate`; `src/serve.rs` `allow_mixed`; `src/scheduler.rs` `plan_step` | Mixed prefill+decode steps: decoders ride a prefill step as leading 1-token rows instead of freezing behind it (bit-identical to homogeneous steps in `--exact`, `--kv4`, `--kv8`) | On by default; `INK_MIXED_STEPS=0` opts out; per step, a runnable LoopCD lane. Under speculative verify (`--dspark`, `INK_PROMPT_LOOKUP=1`) a rider decodes one plain token in the mixed step and drafts again on the next decode step; with prompt lookup off by default, a default serve has no verify runtime, so mixed steps no longer meet that draft-on-next-step path unless one of those is set | opt-out | decoders frozen for every prefill step (24.9 % of W24 plateau lane capacity, v3.0.0 profile) | verify spans (1+k rows) inside a mixed step, so a rider also drafts there: needs the verify head and rollback on the mixed layout |
| `prefill_through_checkpoints` | `src/engine/fast_paths.rs` `prefill_through_checkpoints_gate`; `src/serve/checkpoint.rs` `step_pf_target`; `Engine::keep_span_states` | A prefill span runs through its start-point checkpoints (EVERY, PROMPT) and the step keeps the conv state at each (bit for bit the split steps' state), so a prompt's last partial block rides the body's step | On by default; `INK_PREFILL_CKPT_SPLIT=1` restores the split | opt-out | 28 % of W24 plateau prefill steps carried only a tail (475 s GPU, 6.6 % of the plateau, every decoder frozen) | none |
| `retain_reuse_rank` | `src/engine/fast_paths.rs` `retain_reuse_rank_gate`; `src/serve/block_cache.rs` `EvictionRank`, `select_eviction_victims`, `host_trim_victim`, `enforce_approx_scope_cap` | Retained start points evicted by demonstrated reuse per byte (prompt tokens their binds skipped, current epoch full and previous half, per host + slot byte) under the card lease, with creation grace for a new start; ported from #173 | On by default; `INK_RETAIN_LRU=1` evicts by plain LRU under the lease, as before. `/metrics` `reuse_evictions_ranked_over_lru_total` counts evictions where the ranking kept a start LRU would have evicted | opt-out | prefix recompute when LRU evicts a hot shared head for a newer one-off. #173's +50 % M5 replay predates the card lease, superseded-start release and this port: not measured | re-measure on M5 at width (`docs/LINKED-REPLAY.md`), ranked against `INK_RETAIN_LRU=1` on the same build |
| `messages_echo_thinking` | `src/engine/fast_paths.rs` `messages_echo_thinking_gate`; `src/serve/messages.rs` `echoed_thinking` | `/v1/messages` renders a thinking block inky signed (text unchanged) back into the prompt, so the next turn could reuse the lane's K/V to the end of the previous reply | **Off by default** (`default_off`; on in #239, turned back off); `INK_MESSAGES_ECHO_THINKING=1` opts in. Off drops sent thinking blocks, as before #239 | **measured** off | matched M5 pair (Stella): the echo ran (`messages_thinking_echoed_total` 0 -> 1) but the prompt grew 7,783 -> 8,014 tokens with the restored prefix unchanged at 7,680, fresh rows 103 -> 334, TTFT 120 -> 209 ms, and the visible answers were byte-identical: cost with no reuse or answer benefit shown (#239's fixture had claimed 8,000 of 8,029 reused) | a case where the echo restores more prefix than it adds |
| `tc_attn_row_blocks` | `src/engine.rs:12155` `prefill_attn_grid` | 16 query rows per tensor-core attention threadgroup (shared K/V reads) | `--full-attn-budget` (any value) drops to 1 row per threadgroup | **missing** | 16x more K/V reads in TC prefill attention | budget-aware row blocks |
| `kv_stitch` | `src/main.rs:890`, `:953`; `src/serve.rs:10115` | Approximate Zero-RoPE stitched K/V reuse across turns / cartridges | `--exact` (real: approximate), `--no-kv-stitch` | real / explicit opt-out | whole-prefix re-prefill on reuse | none |
| `attn_proj_plain` | `src/engine.rs` `lora_apply`, called after the QKV and WO GEMMs of `layer_b_ex`; `src/lora.rs` | Attention projections as the GGUF's GEMMs alone | `INK_LORA=<adapter dir>` (experiment arm: runtime LoRA, `y += scale * B (A x)` in fp32 beside q / k / v / o) | explicit opt-out | 2 extra dispatches after each projection group (4 per layer pass, 192 per token step); rank-32 fp32 work about 1 % of a token's FLOPs | none; no other path is gated by it (the single-stream `layer_ex` / `layer_db` dev paths refuse an adapter) |
| `kv4_dc` | `src/engine.rs:2764` | KV4 key DC-mean calibration | `INK_NO_KV4_DC` | dev (quality, not speed) | quality | none |
| `decode_splits` | `src/engine.rs:4781` | Tuned decode split target | `INK_SPLITS` | dev | unknown | none |
| `prefill_chunk` | `src/engine/model.rs:308` | Default prefill chunk | `INK_CHUNK` | dev | unknown | none |

Things that look like gates but are not speed losses at today's defaults:

- `--kv4` + `--kv8`, `--exact` + `--kv4/--kv8`: mutually exclusive cache formats, real.
- `tc_attn_dispatch_grid` (`src/engine.rs:12177`): KV4 keeps the split-major grid because the row-major grid measured
  slower for KV4 (#258). A per-mode choice, not a lost path.
- `MAX_SPANS = 128` (`src/engine.rs:54`): the batch-arena bound; `--lanes` above `decode_span_limit` is refused at
  start (`check_serve_decode`), never silently slowed.
- `--kv-disk` exclusions (`--kv8`, `--kv4`, `--sparse-topk`, `--loopcd`, `--full-attn-budget`): `inky run` / `check`
  only; serve has no `--kv-disk`.
- `INK_DEC_SPLITK` (named in the brief): does not exist on this branch.

## 2. Speed features that were default OFF

Since `rowan/tc-dec-default` (Glenn, 2026-12-04: worth trying means on by default; a default that loses is turned
back off) every one that needs no input file is on by default with an explicit `=0` opt-out. Every on/off `INK_*`
switch that picks a performance path or a serve behaviour takes `0` or `1` (`src/engine/switches.rs`, the defaults
in one table); anything else, empty included, is refused before any command runs. Exposure counters in `/metrics`: `fast_path_tc_decode_attn_dispatches_total`,
`fast_path_tc_prefill_attn_dispatches_total`, `fast_path_tc_exp2_dispatches_total`,
`fast_path_tc_lazy_rescale_dispatches_total`, `fast_path_sparse_prefill_passes_total`. Turned back off after M5
quality gates (Stella, `241e1355`, `e8bca79d`): tensor-core decode under `--kv4`, `INK_TC_EXP2` / `INK_TC_LAZY_RESCALE`, sparse prefill, `/v1/messages` thinking echo, and prompt lookup.
Prompt lookup has `/health` `prompt_lookup`, superseded starts `reuse_evictions_superseded_total`.

Left off on purpose: `INK_CARD_LEASE_SECS`, `INK_PREFILL_STEP_CAP` and `INK_KV_WINDOW_PCT` are numbers with no
measured value to default to (the window split already defaults from the tuning); `--dspark` needs a drafter GGUF;
`INK_LORA` an adapter; `--kv4` / `--kv8` / `--exact` are cache and mode choices; `INK_REQUEST_FAIRNESS`,
`INK_DISPATCH_TRACE` and the profilers are telemetry; `--sparse-topk` was already on in serve (the `bench` and
`check` diagnostics keep their dense baseline); mixed steps are not on `main` (`rowan/mixed-steps` never merged).

| Switch | Read at | What it does | Evidence for | Evidence against | Verdict |
|---|---|---|---|---|---|
| `INK_PROMPT_LOOKUP` | `src/main.rs` `ink_prompt_lookup`, `src/prompt_lookup.rs` | n-gram drafting on the verify path, incl. open tool-call JSON | #259 replay: 41-46 % acceptance at k=1..4; 59-68 % on tool-call JSON; exact (token-for-token the output without it) | two M5 pairs (Stella): release 3.0.2 output 14.08 -> 12.56 tok/s (-10.7 %); #308 `009289d9` 15.72 -> 15.51 tok/s (-1.34 %), 3,871 of 11,224 draft tokens accepted over 1,102 verify steps; no throughput win in either | **Off by default** (on in #305, turned back off); `INK_PROMPT_LOOKUP=1` opts in |
| `INK_FILE_REUSE` | retired | Identical cartridge file re-reads of a card stay on the warm path | arm switch (#198) | it never changed anything: the cache read it only as `approx_retain || file_reuse`, and serve turns `approx_retain` on whenever a cartridge can be mounted (`--ikv-dir`, and `--kv-stitch`; `serve::approx_retain_for`), so `INK_FILE_REUSE=0` was a no-op in production (Stella, on #305) | **Retired**: the behaviour is part of approximate retention. `INK_FILE_REUSE=1` prints a note, `=0` and other values are refused with the reason. Exposure: `/metrics` `reuse_approx_start_matches_total` |
| `INK_RELEASE_SUPERSEDED_STARTS` | `src/main.rs` `apply_ink_switches` | Frees 16 window slots per superseded approximate start | #246 unit fixture, KV8 64 GiB 24 lanes: window use 1,963 -> 1,146 of 1,966, pool-pressure evictions 105 -> 0, card 0 resumes at 7,040 instead of 0 | no M5 run | **On by default** since `rowan/tc-dec-default`; `INK_RELEASE_SUPERSEDED_STARTS=0` opts out |
| `INK_PREFILL_STEP_CAP` | `src/main.rs`, `apply_ink_switches` | Caps contended prefill steps while a decoder waits | arm switch (#198, #217) | latency/throughput trade, no merged verdict | Arm it |
| `INK_CARD_LEASE_SECS` | `apply_ink_switches` | Lease protects a card's latest starts from LRU | #195/#199/#203 | none merged | Arm it |
| `INK_KV_WINDOW_PCT` | `apply_ink_switches` | Window/full pool split (default 15 % from tuning) | #257 fixtures: 1,966 / 3,276 / 3,932 window slots at 15/25/30 % | none on M5 | Arm with `INK_RELEASE_SUPERSEDED_STARTS` |
| `--dspark` (flag) | `src/serve.rs` | DSpark speculative decode | DSPARK.md | none (keeps sparse top-k since `rowan/fast-dspark-sparse`) | Arm it |

Diagnostics that are off by default and should stay off in scored runs: `INK_DISPATCH_TRACE`,
`INK_REQUEST_FAIRNESS`, `INK_SERVE_PROF`, `INK_PROF_KERNELS`, every `INK_*_SABOTAGE`, `INK_DB_*`.

## 3. Biggest findings

1. The brief's KV8 example is fixed (#234): KV8 prefill is on the tensor cores, and since #268 and
   `rowan/tc-dec-default` KV8 decode is too, by default, like FP16 and KV4.
2. `--dspark` silently switches off the default sparse top-k attention (`src/main.rs:926`). Any DSpark arm at
   > 64K context runs dense full attention. Missing implementation, not a constraint. Prompt lookup kept the flag
   but its verify rows attended densely too. Both fixed on `rowan/fast-dspark-sparse`.
3. Native NV4 / MX8 expert formats take the generic decode MoE kernel (`src/engine.rs:339`), and Q3_K / Q2_K / Q3_0
   experts take the generic prefill MoE kernel (`:310`). If the served file's experts are NV4/MX8, every decode step is on the generic
   path.
4. ~~Multi-span prefill steps never take the last-layer tail trim.~~ Done: several spans gather their tails into compact
   rows (`TailPlan`), bit-identical to the untrimmed layer (`inky spans --exact`, whose lanes alone now run untrimmed).
   Mixed steps took none ("its decode rows go through the decode post-conv in the batch layout"), a fake exclusion:
   since `rowan/mixed-tail-trim` they trim their prefill spans and keep each decode row at its own batch row
   (`TailPlan::for_step`), `INK_MIXED_TAIL_TRIM=0` opting out.
5. `--full-attn-budget` drops TC prefill attention to 1 row per threadgroup (`src/engine.rs:12156`).
6. ~~`INK_TC_ATTN_DEC`'s "a third as fast" verdict predates the solo/grouped TC decode kernels.~~ Re-measured in #268
   (+6.2% decode rows/s at 24 lanes over the simdgroup KV8 decode, M5 Max); on by default for FP16 and KV8 since
   `rowan/tc-dec-default`, off for KV4 (fails the M5 defaultgate), `INK_TC_ATTN_DEC=0` / `=1`.
