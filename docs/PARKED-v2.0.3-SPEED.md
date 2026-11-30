# Parked v2.0.3 Speed & Tensor-Core Order Notes (`emma/v2.0.3-park`)

*Date: 2026-11-29*

Parked per the `v2.0.3` narrow-scope decision (`--exact` frozen as the lossless deterministic reference on the pre-`v2.0.2` prefill path; speed work reopens only with a measured reason on the `nova-sprint` benchmark).

## 1. What this branch contains

1. **Row-fastest MoE indirect decode grid `(cb_blocks, ntiles, 1)` (`k_moe_topk_route_dec` + `k_moe_dec_sg`)**:
   - Places column-blocks (`144` gate/up or `128` down) on `grid.x` and active expert tiles (`ntiles`) on `grid.y` so concurrent threadgroups stream all row-blocks of one active expert contiguously instead of interleaving 80+ sparse `7.5 MiB` expert slabs.
   - Note on `dbatch` solo control (`src/main.rs:5631/5655`): `dbatch` forces `eng.set_no_grp_moe(true)` (`a.no_grp != 0`) for the solo reference and runs grouped MoE (`a.no_grp == 0`) for multi-lane batches. Both branches in `k_moe_topk_route_dec` write `(cb_blocks, ntiles, 1, ntiles)` so `ind[3]` (`b.ind + c * 4 + 3`) always holds `ntiles` for both `moe_layer` and `Engine::moe_dec_tiles` (`src/engine.rs:4418`).
2. **`4 KiB` single-tile register-prefetched ring (`dec_wring_4k`) + `(WTYPE, SITU)` `sg4` specializations**:
   - Cuts `k_moe_dec_sg4` threadgroup memory from `8 KiB` (`sa[2][2048]`) to `4 KiB` (`sa[1][2048]`), doubling the Apple M5 shader-core threadgroup occupancy ceiling from 4 to 8 TGs/core (`1,024` threads), and removes runtime `wtype`/`situ` branches and cross-barrier `WHead` live ranges across `Q4_K`, `Q5_0`, `Q8_0`, `Q6_K`, with `k_moe_dec_sg4_4k` handling `NV4`.
3. **Inline `BF16` staging + specialized `k_gemm_dec_sg4` + coalesced `gemm_h_dec` batched `lm_head`**:
   - Adds `wtype == 30` (`BF16`) to `wstage_16x128` and routes `encode_decode_logits_head` through 18-barrier coalesced `gemm_h_dec` (`lm_head`: `2.5–3.0 ms -> 1.63–1.76 ms` at 16 lanes on M5 Pro).
4. **Stella's cold-review fixes folded**:
   - Fixed `Engine::moe_dec_tiles` (`src/engine.rs:4418`) to read `ntiles` at `b.ind + c * 4 + 3` (`ind[3]`) instead of `ind[0]` (`cb_blocks`).
   - Hardened `decode_sg4_4k_and_specialized_kernels_match_generic_bit_for_bit` with distinct `want`/`got` output poisons (`0x7fc0_dead` / `0x7fc0_beef`), `.all(|&u| u != poison)`, 64-word trailing `0x7fc0_cafe` guard checks, `Engine::assert_cmd_ok`, and a `T_NV4` (`gs_lo` per-expert scale) parity + sabotage fixture.

## 2. Measured M5 Pro (`mini-m5`, 64 GiB, mains, cool) results

### A. 20,480-ctx `--exact` `perfgate` (`ABBA` mirrored rounds, `Inkling-2-Mini-Q4_K_M.gguf`)

| ctx | `--exact` lanes | `v2.0.2` R1 / R2 (tok/s) | `v2.0.3-park` R1 / R2 (tok/s) | Mean delta |
|---:|---:|---:|---:|---:|
| 20,480 | 1 | 49.8 / 49.8 | 49.9 / 50.0 | +0.3% |
| 20,480 | 8 | 89.1 / 87.1 | 96.7 / 96.8 | **+9.8%** |
| 20,480 | 16 | 119.4 / 116.9 | 127.8 / 127.1 | **+7.9%** |
| 20,480 | 24 | 136.5 / 133.0 | 143.7 / 142.6 | **+6.2%** |
| 20,480 | 32 | 152.0 / 148.5 | 159.7 / 156.6 | **+5.3%** |
| 20,480 | 40 | 165.7 / 162.8 | 172.0 / 167.4 | **+3.3%** |

Per-class `inky prof --exact` at 16 lanes / 20K on `mini-m5`: `MoE experts` `65.60 -> 59.31 ms` (`-9.6%`), `lm_head` `2.49–3.01 -> 1.63–1.76 ms` (`-35%`), `attention` already at `268 GB/s` (`98.2%` of M5 Pro's `273 GB/s` peak DRAM bandwidth).

### B. Screened & eliminated branches on `mini-m5`
- `emma/moe-bus-256-all` (`f6b9880`): 256-thread `sg8` variants regressed `kbench` by 20–30% (`142.0 -> 112.4..128.3 GB/s`); `sg4` hoist alone tied `v2.0.2`.
- `emma/dec-tile-fill` (`69dde08`..`649e5e3`): 64-thread `w2_sg2` (`16 KiB` TG) regressed 16-lane decode by 34% (`135.88 -> 182.28 ms`).

### C. M5 Pro `matmul2d` hardware accumulation order (`origin/rowan/tc-decode` `4755220`)
Verified `scratch/tc-matmul-probe` on `mini-m5` (`Apple M5 Pro`), matching M5 Max 100%:
- `Q x K` (`half x half`, sequential `(t[2i]+t[2i+1]) + (t[2i+8]+t[2i+9])` per 16-dim block): `131,072 / 131,072` (`nr=16, nk=32`), `8,192 / 8,192` (`nr=1, nk=32`), `21,760 / 21,760` (`nr=5, nk=17`).
- `P x V` (`float x half`, sequential `fma(P[k], V[k][d], acc)` over `k`): `524,288 / 524,288` (`nr=16, nk=32`), `32,768 / 32,768` (`nr=1, nk=32`).
