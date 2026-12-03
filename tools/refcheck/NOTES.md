# refcheck: where it stands (Rowan child, 2026-12-03 13:37 ET)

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
