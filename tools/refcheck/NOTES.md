# refcheck: where it stands (Rowan child, 2026-12-03, updated 14:25 ET)

## Done
- Harness: scripts/refcheck.sh (llama.cpp 18264f8 vs inky, same GGUF, same ids), scripts/refcheck-slice-end.sh (no llama.cpp),
  tools/refcheck/{ref_dump.cpp,refcmp.cpp,make_prompts.py}, dev commands `inky refdump` / `inky reftok`.
- Tokenization: identical (18 text parts and 5 full renders).
- First results (M3 Ultra, non-tensor): ~/work/inky-refcheck/run1/summary.txt on the studio.

## KV8 "row 1023" finding: NOT a window/ring index bug (studio, 13:30 ET)
- The bad row moves with the CONTENT, not the position: delete token 5 from the prompt and the same text lands at row 1022,
  which goes bad (KL(exact||kv8) 3.46); row 1023 of that shifted prompt is fine (1.4e-7). Insert a token and row 1024 goes bad.
- Other 1024-boundary rows are fine in kv8: 3071 (1.7e-6), 4095 (6e-5), 6143 (2e-4) on long8k.
- kv8 also has bad rows off the boundary (long8k 3967, 4223, 4735, 5887, 7295, 7807), and the contiguous (`inky check`)
  path gives the same KL (3.5337) as the pooled one, through both prefill and decode: the error is in the stored values.
- Simulated rounding of the fp16 cache (`INK_KVQ`, decode path) at row 1023: per-vector int8 K alone moves the row,
  while 9-10 bit K or V-only rounding barely does. The row is a knife-edge that KV8's K precision (per-128-vector absmax,
  3-bit-mantissa scale, the low bits of bytes 0..7 holding the scale code) tips over. KV4 (WHT-rotated) holds it (0.034).
- CAUTION: the INK_KVQ runs were not reproducible run to run (8,16 gave 0.534, 0.0197 and 0.0070 on three runs).
  Check the determinism of `check` + INK_KVQ before relying on those numbers.

## Next
1. Confirm root cause: is it K precision? Which layer or slot? (Restrict INK_KVQ to slots; WHT-rotated sim is code 300+b in
   kv_quant_sim, added on this branch, uncommitted-quality dev code.)
2. Candidate fix: rotate K (WHT with signs, as KV4 does) before the KV8 per-vector quantisation, or a finer scale. That is a
   kernel-format change (kvprep writers, every KV8 reader incl. k_attn_tc_fixed_b/_blk on M5 and the
   k_attn_dec_solo/grp_dec decode readers), and it needs M5 timing.
3. llama.cpp CPU-backend run at 8K (ref_dump --cpu 1), NLL bands, 16K + short prompts, then the PR.

## 14:25 ET: mechanism (studio M3 Ultra; data in ~/work/inky-refcheck/exp/{kv,dense,shift,dec})
- Not a position bug (see above). Not a KV8 writer bug: on real data, the KV8 rows of the first cache slot match the
  reference quantizer (kv_code/kv_quant) applied to the --exact run's fp16 rows. Median relative row error is 0.88% for
  K and 2.3% for V, identical to the CPU quantization of the same rows (exp/kv/kvcmp.cpp, `inky kvdump` with
  INK_KVDUMP_IDS, a kvdump lane fix, and INK_KVDUMP_DECODE).
- The model amplifies small perturbations. --exact prefill vs --exact decode (3e-4 relative differences in slot 0) grow
  to 14% p99 relative K/V difference by slot 11. KV8's ~1% grows to 35-40% p99. At a few positions this flips a
  confident prediction. Which positions flip depends on the rounding realization: KV8 prefill (any chunk, even 1) and
  pooled decode flip row 1023; contiguous `check --kv8` decode does not. (An earlier note also cited INK_KVQ=800,800 here. That run went through the
  float-format branch of kv_quant_sim, not the KV8 emulation, so it is withdrawn; see 15:05 below.)
- Dense check, 1100 real-text positions of long2k, pooled decode. Mean NLL of the real next token: llama.cpp 2.503,
  inky --exact 2.522, inky --kv8 2.516. KL>1 vs llama.cpp: exact 22 rows, kv8 32 rows; on those rows each side is
  right about half the time.
- Collapses (reference NLL<0.1 on the real token, candidate NLL>1): llama->exact 2, exact->llama 3, llama->kv8 6,
  exact->kv8 7, kv8->exact 3, kv8->llama 2. So KV8 collapses about 4 more confident-correct predictions per 1100
  positions (~0.4%) than fp16 does. That is the KV8-specific harm; small sample.
- Fix candidates, to measure by collapses per 1000 positions and mean NLL vs --exact: WHT-rotate K/V before int8 (as KV4
  does; KV4 holds row 1023); per-32-dim-group scales; a scale stored outside the bytes (frees the parity-coded first 8
  dims). V error (2.3%) is 2.6x K's, so V first.

## 14:35 ET: 8K dense NLL and the llama.cpp CPU backend (exp/d8k)
8,464 real-text positions of long8k; inky rows from the pooled decode step at every position.
```
band           llama-metal   llama-cpu       exact         kv8         kv4
[0,1024)            2.5319      2.5389      2.5506      2.5355      2.5477
[1024,2048)         3.4238      3.4610      3.4356      3.3926      3.4581
[2048,4096)         2.0413      1.9938      1.9911      1.9628      2.0838
[4096,8192)         1.6311      1.6080      1.6160      1.5598      1.5823
[8192,8464)         0.5970      0.4853      0.5304      0.4834      0.5512
all                 2.0230      2.0021      2.0051      1.9625      2.0143
collapses per 1000 (row from, column to)
llama-metal              -        7.80        6.85        8.03       12.29
llama-cpu            11.70           -       10.63       10.28       13.11
exact                10.99       10.04           -        9.81       13.59
kv8                  15.12       12.29       13.82           -       15.71
kv4                  16.66       12.41       13.94       12.29           -
```
- Two correct implementations (llama.cpp CPU vs inky --exact) collapse ~10 per 1000 each way at 8K. exact->kv8 (9.8)
  sits inside that envelope; kv8's mean NLL is the lowest of all. At 8K, KV8 is not measurably worse than fp16.
- llama.cpp Metal is the outlier on the long-range rows. Its CPU backend agrees with inky: row 4223 NLL Metal 5.62 /
  CPU 0.27 / inky exact 0.0002; row 7295 Metal 3.18 / CPU 0.0069; row 7167 Metal 3.13 / CPU 0.39. llama.cpp Metal vs
  CPU strided KL max 11 @7295.

## 15:05 ET: fix screening by simulation is NOT usable yet
- `kv_quant_sim` (INK_KVQ) had a dispatch bug: every code >= 100 went to the float-format branch, so the earlier
  INK_KVQ=800 / 300+b runs were not what they claimed. Fixed: the float branch is 100..300 now.
- With the dispatch fixed, the KV8-format variants (800 current format, 801 scale beside the row, 802 WHT + 801,
  803 WHT + current format) hit non-finite logits partway through the decode on the --exact contiguous path, and not
  always at the same position (run to run). 801 ran clean once and failed later. Some rows the sim touches hold
  fp16 inf/NaN words (slot 18 pos 95: a constant vector of ~1e5 in every head), so kv_quant_sim probably addresses
  rows that are not live K/V for some slots. It needs fixing before any fix candidate can be scored this way.
- Because the 8K dense result (14:35) puts KV8 inside the implementation-noise envelope, the case for a format
  change rests on the 2K sample alone. Re-score at 8K and 16K before investing in the kernels.
- Memory cost of the candidates (analytic): scale beside the row = +2 bytes per 128-byte row (+1.6% of the KV8
  cache; +0.8% with a 1-byte code); WHT rotation in the current format = 0 bytes (rotate K and V on write, q before
  attention, the attention output back once per head; KV4 already does exactly this with its Rademacher signs).

## 20:00 ET: the INK_KVQ diagnostic fixed (root cause: single-stream decode, not the sim)
- `inky check` without INK_KVQ was already nondeterministic: every single-stream decode step (`encode_step`) differed
  run to run from position 0 (KL 0.5-12 against the decode-step path at the same position) and was sometimes
  non-finite. Present at v2.0.4 too. The serving path (`encode_decode`) was never affected.
- Localized with `stop` / `skip`: skipping C_CTRLA made it deterministic. `k_ctrl_apply` (the loop controller of
  `ctrl_dec`, single-stream only) ran each job's RMSNorm in the last threadgroup to arrive (atomic counter), reading
  the other 71 threadgroups' outputs from device memory in the same dispatch. On the M3 Ultra those reads are stale.
- Fix: `k_ctrl_norm`, its own dispatch after a barrier (same summation order). Red-first unit test
  `ctrl_dec_norm_matches_reference_on_every_repeat` (failed at repeat 0, a planted NaN survived the norm). After:
  `check --exact` bit-identical across runs, KL 8.6e-6 against `encode_decode` at the same position.
- The sim itself now runs on pooled lanes too (`refdump` + INK_KVQ, `--exact`): rows go through
  `snapshot_kv_positions` / `restore_kv_pos`; one row function `kvq_round_row` with unit tests (800 equals the CPU
  KV8 row; 802/803 rotate with KV4's Rademacher signs, then WHT). Two INK_KVQ=800,800 refdump runs: identical bits.
- The same pattern (last threadgroup reads others' device writes) remains in k_mv / k_mvb's fused router top-k
  (post == 1, serving path too) and k_attn's fused combine (INK_FUSE_COMB, off). The router has a unit test now
  (`router_fused_topk_reads_every_threadgroups_logits`, NaN planted in the logits before each of 200 repeats): it
  passes on the M3 Ultra, and serving runs are bit-identical run to run, so it is left as it is.

## 22:50 ET: candidates scored at 8K and 16K (data: ~/NexusWorkspaces/rowan/work/inky-refcheck-exp/{d8k,d16k,rc16})
- refdump --exact + INK_KVQ on the dense prompts: 800,800 (control), 801,801 (scale beside), 800,803 (WHT V),
  803,803 (WHT K+V); real exact / kv8 / kv4 beside them. At 8K, exact->sim800 9.7 vs exact->kv8 9.8 per 1000: the sim
  is a fair stand-in for real KV8.
- exact->candidate collapses per 1000, 8K / 16K: kv8 9.8 / 12.6, sim 9.7 / 11.2, (a) 10.9 / 11.4, (b) V 12.1 / 12.8,
  (b) K+V 9.3 / 9.2. Envelope (exact<->CPU) 10.0-10.6 / 11.1-13.2; noise about +-1.
- Decision: no format change earns kernel work. KV8 is inside the fp16 envelope at length. WHT K+V (0 bytes) leans
  best at both lengths and is the one to take if a KV8 gap ever shows on the M5; scale-beside buys nothing; V-only
  WHT is the worst. KV4 (serving default) is the arm outside the envelope at 16K (exact->kv4 16.3, KL vs CPU 0.42).
- Short prompts + 16K strided: rc16/summary.txt (in the PR).

## 23:10 ET: the engine fix was already on sprint-bench/fast (#276, merged 13:26 ET today, after this branch's base)
- #276 fixes the same race with `coherent(device)` pointers for k_ctrl_apply's norm and the router top-k, and has its
  own test with a negative control. This branch's k_ctrl_norm fix (c5da4c3) is reverted and #276 cherry-picked, so
  #282 carries no competing engine change. On #276: ctrl_tests (NaN plant, 200 repeats) pass, and check --exact gives
  the same bits as k_ctrl_norm did (hash 149922892aba798f, KL 8.6e-6 vs encode_decode). 822 unit tests pass.
- Remaining last_tg reader: k_attn's fused combine (INK_FUSE_COMB dev switch only; documented as not race-free on fast;
  serve refuses it). No other last_tg users in kernels.metal or prefill.metal.
