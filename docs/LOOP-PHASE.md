# Loop-phase weight sharing (inky v3 study)

Status: **design studied and rejected.** At a fixed lane count it reads more weight bytes per token than today's step, not fewer. No engine change was made. The design, the byte estimate, the TLA+ model of the scheduler (`specs/LoopPhase.tla`) and a test-only planner with a pass-event trace (`src/loop_phase.rs`) are on `rowan/loop-phase-weights` so the reasoning can be checked. Nothing here is measured. Every number is counted from the model file and the kernels.

## 1. The idea

The idea was that Inkling 2 Mini reads each looped layer's weights once per loop pass, so several times per decode step. Suppose lanes were split into phase groups, offset by one loop pass. Then group A's pass *p* and group B's pass *p+1* would run the same physical layer in the same dispatch, and those weights would be read once for both. Each row's arithmetic stays as it is (batch invariance). Only the set of rows that share a weight read changes.

## 2. What the engine actually runs

From `src/engine.rs` (`encode_spans_x`, `slot_of`, constants at the top):

- There are 24 physical layers, but they are not all run twice. The prelude (layers `0..6`) runs **once**. The loop body (layers `6..18`) runs **`N_PASS = 3`** times. The coda (`18..24`) runs **once**. That makes 6 + 3 x 12 + 6 = 48 layer executions, and `N_SLOT = 48` K/V and ShortConv slots, one per execution (`slot_of(pass, ip)`).
- Pass 0 of the loop has no controller. Passes 1 and 2 mix in the message bank `(blocks[prelude+1], cur)` from the previous pass and run the `loop_*_ctrl` low-rank controllers (`ctrl_b`). Every pass restarts the depth-mix list from the prelude's blocks.
- A decode step runs every lane through all 48 executions. In each one, every lane's row goes through one batched dispatch: QKV/gate/rel/sink GEMM, router, `k_moe_topk_route_dec`, then `k_moe_dec_sg4`/`sg8` gate-up and down, then `k_postconv_state_dec`. In those dispatches a weight (dense matrix or expert) is read once for every row in it. Attention (`k_kvprep_dec`, `k_attn_dec_solo` / `k_attn_grp_dec` / `k_attn_sparse_dec`, `k_attn_combine_dec`) reads each row's own K/V for that execution's slot. `pass_idx` and `cs_slot` are **per-dispatch uniforms**.

## 3. The flaw: phasing moves rows between reads, it does not add rows

How many bytes a weight read costs per token depends only on how many rows that read serves. Today, with `N` decoding lanes, every loop-layer dispatch carries `N` rows, one per lane, and it happens 3 times per step.

Split the same `N` lanes into `G` phase groups, each advancing one pass per step:

| | lockstep (today) | phased, `G = 3` |
|---|---|---|
| tokens completed per step | `N` | `N/3` |
| loop-layer dispatches per step | 36, `N` rows each | 12, `N` rows each (`N/3` per pass, three passes) |
| loop rows per weight read | `N` | `N` (same) |
| prelude / coda rows per weight read | `N` | `N/3` |
| LM head rows per read | `N` | `N/3` |

So in the loop body a weight read still serves exactly the `N` lanes there are. The work has only been moved across steps. In the prelude, the coda and the LM head, each read now serves a third as many rows. Since `N` is fixed by memory (38 lanes fit at 256K), phasing cannot raise the rows per read anywhere. The test `loop_phase::tests::rows_per_weight_read_do_not_grow` checks this identity on the planner: over whole tokens with 30 lanes, the loop layers serve 30 rows per read and the prelude and coda serve 10.

The same split with `G = 2` (the original pass-1 / pass-2 framing) is no better. A model that ran every layer twice would show the same identity.

The idea assumed "each layer's weights are read once per loop pass, so twice per step." In fact each of those reads is already shared by every lane in that pass. Halving the lanes per read to halve the reads per step changes nothing.

## 4. Byte estimate (counted, not measured)

Sizes come from `Inkling-2-Mini-Q4_K_M.gguf` (the M5 baseline model). Each looped layer's experts take 4.81 MB (Q4_K gate-up + Q5_0 down) or 5.81 MB (Q8_0 down). The dense projections take 15.2 to 16.5 MiB per layer. Loop controllers add 4.5 MiB bf16 (9 MiB as F32 in the GGUF). The output head is 362 MiB (Q6_K). Expert reads per dispatch are counted as distinct experts hit, `D(R) = 128 * (1 - (120/128)^R)` for `R` rows under **uniform** routing. That is an upper bound, because real routing is skewed. `D(32) = 111.8`.

Per decode step at 32 lanes (`tools/loop-phase/layer_bytes.py tools <model.gguf>` for the per-layer sizes, `est.py` per step, `est2.py` per token):

| stream | bytes / step | notes |
|---|---|---|
| experts | 28.0 GB | 48 executions x 111.8 experts x ~5.3 MB |
| dense projections + router + controllers | 0.9 GB | |
| LM head | 0.38 GB | read once for all lanes |
| **weights total** | **29.3 GB** | |
| Full K/V, `--kv4 --sparse-topk 128` | 2.49 GB | 144 blocks x 540,672 B x 32 lanes |
| WHT-2bit sketch scan at 256K | 2.28 GB | 4,096 blocks x 17,408 B x 32 (1.14 GB at 128K) |
| SWA K/V | 1.38 GB | 16 blocks x 2,703,360 B x 32 |
| ShortConv state read + write | 0.25 GB | 48 x 6,656 ch x 3 x 4 B x 2 x 32 |
| **KV total** | **6.4 GB at 256K**, 5.3 GB at 128K | |

So **weights are ~82% of the counted DRAM bytes at 256K** (85% at 128K), more than the 2/3 the idea assumed. Experts alone are 78%. At the measured 111 ms step, 35.7 GB is about 320 GB/s, roughly half of the M5 Max's peak. So the step is not purely bandwidth bound, and the M5 profile must say where the rest goes.

Per token, phased against lockstep, weights only:

| lanes | lockstep GB/token | phased `G=3` GB/token |
|---|---|---|
| 4 | 2.15 | 2.47 (+15%) |
| 8 | 1.78 | 2.00 (+12%) |
| 16 | 1.37 | 1.56 (+14%) |
| 32 | 0.92 | 1.12 (+22%) |

## 5. Latency effect

A phased lane completes one token every `G` steps. Suppose the step stays bandwidth bound with the bytes above (32 lanes, 256K). Then per-token bytes go from 1.12 GB to 1.32 GB (KV is unchanged per token). The phased step is ~44 ms, and a lane's token takes 3 steps, ~131 ms, against 111 ms today: about **18% slower per token, and about 244 tok/s instead of 288 tok/s**. A new lane's first decode token arrives after 3 phased steps (~131 ms) plus up to one step of waiting to join (≤ 44 ms, against ≤ 111 ms today). That is a small time-to-join gain bought with a slower token rate. Every step's fixed cost (encode, commit, wait, sampling setup) is paid 3 times per token.

**At 1 lane** there is no other row to share with. The phased scheme is then three one-pass steps, which is lockstep plus two extra step overheads. The rule would have to be: never phase a lane that is alone. Since phasing never wins at any lane count, the rule is simply "never phase".

## 6. What a phased step would have needed (for the record)

In case a variant comes back (section 8), these are the engine changes the design required:

- **Shareable as is:** the per-row arithmetic of the QKV/gate/rel/sink GEMM (`gemm_h_dec`), the router, `k_moe_topk_route_dec` and `k_moe_dec_sg*`. These see only row inputs and a physical layer's weights, and rows of different passes are just different rows. Their row-set invariance is what `inky dbatch` / `inky binv` already show for rows of different lanes. Nothing in them depends on the pass.
- **Must become per-row:** `pass_idx`, `cs_slot` and the KV4 slot (`swa >> 8`, combine `pad[0]`) in `k_kvprep_dec`, `k_update_full_sketch_dec`, the sketch scorer, `k_attn_dec_solo` / `k_attn_grp_dec` / `k_attn_sparse_dec`, `k_attn_combine_dec` and `k_postconv_state_dec`. They would move into `DecodeSpanDesc`. A `DecAttnGroup` may group only lanes at the same slot (shared-KV grouping is per slot).
- **Pass-dependent paths:** pass-0 rows take the plain attention-input mix, and pass 1/2 rows take the mix plus message plus controller (`ctrl_b`). One loop-layer dispatch would carry both kinds, so it needs a row-masked controller, or two mix dispatches feeding one GEMM.
- **Per-lane state across steps:** the prelude output, its depth-mix block list, and the bank pair `(blocks[prelude+1], cur)`. That is a few `E`-float vectors per lane, kept in the decode-batch region instead of the step-local `VecAlloc`.
- **Not phaseable without care:** the loop-CD weak coda after pass 0 (`run_loopcd`), sketch-valid commits (`paged_sketch_updates`, which must commit only after the token's last full-attention pass), `--kv-disk` tiering and the chunked commit (`ChunkedCommit.tla`). All of these assume one step per token.

## 7. Scheduler model (TLA+)

`specs/LoopPhase.tla` models the planner as a state machine. Each lane carries its own stage (prelude, loop passes, coda). Lanes can join, leave or cancel, pause and resume. Each step runs every active lane through its own stage. The 48 slots are abstracted to `NPass + 2` stages. Groups are not state: a lane never has to match another lane's phase.

The model checks four properties:

- `PassOrder`: a lane's stages run 1..S in order, none skipped or doubled.
- `KvInStep`: every slot's K/V advances exactly one position per token.
- `InputsSolo`: each row reads exactly what a solo run would read. That means its own slot's K/V holding positions `0..k-1`, the activations of its own previous stage, and its own slot rather than a neighbour's.
- `NoStarve`: an active lane never stays at one stage forever (with `WF(Step)`).

TLC (`tla2tools v1.8.0 40a7882`, studio) on `Lanes = {1,2,3}, NPass = 2, Tokens = 2, MaxRows = 3`: no violation. 613,264 states generated, 109,402 distinct, depth 18 (115 s through `specs/run_tlc.zsh`). Reversed witnesses, each red on the named property:

| config | bug | fails |
|---|---|---|
| `LoopPhaseJoinMid` | joining lane takes an active lane's stage ("in phase" with its group) | `PassOrder` (skips stages) |
| `LoopPhaseResume` | paused lane resumes at its new group's stage | `PassOrder` (stage 1 run twice) |
| `LoopPhaseUniformSlot` | every row reads the lowest lane's slot (today's uniform `pass_idx`) | `InputsSolo` |
| `LoopPhaseStarve` | a step fires only when some lane starts a token | `NoStarve` |

All five are registered in `specs/run_tlc.zsh`.

`src/loop_phase.rs` is a test-only planner. It is not linked into the binary. It emits the pass-event trace format of Stella's review checker (`tick arrival|join|pass|emit|leave|cancel ...`), and checks the same serial-order rules in Rust on an odd-occupancy run: joins after work starts, a mid-token cancel, slot reuse and a one-lane drain. `cargo test loop_phase -- --nocapture` prints the trace, and `specs/LoopPhaseTrace.txt` is that output. Stella's `inky-loop-phase-review.py` accepts it (`arrival_to_join [0, 1, 0, 0]`, `join_to_first_emit [2, 2, 2]`, `inter_emit [3]`). It rejects the trace with an early emission, a doubled pass or a missing release. That trace comes from the planner, not from a GPU run: no phased GPU step exists, so there is no per-row KV, conv or logit parity to report.

## 8. What would actually reduce weight bytes per token, and what M5 run decides it

Weight bytes per token fall only when one weight read serves more rows. These are the ways to get that:

1. **More lanes.** Memory bounds this: 38 lanes fit at 256K with `--kv4`.
2. **More rows per lane per step.** DSpark verify carries `1 + k` rows per lane (`spans * (1 + k) <= 128`). At 32 lanes with `k = 2`, an expert read is shared across 96 rows instead of 32 (`D(96) = 127.7` against `D(32) = 111.8` experts read for 3x the rows). This is the lever the loop-phase idea was reaching for.
3. **Fewer distinct experts per dispatch.** Real routing is skewed, so the uniform bound overstates expert bytes.

The M5 runs that decide where v3 effort goes (when the M5 is free; none were made for this study):

- On the 32-lane, 256K, `--kv4 --sparse-topk 128` step: per-kernel GPU time, split into MoE gate-up/down, dense GEMM, attention, sketch and the rest. Also the step's achieved bytes/s against peak. That tells whether the 82% of bytes that are weights are also most of the 111 ms.
- On the same step: the real distinct experts per layer dispatch, read from the routing kernel's tile counts (`b.ind`), against the uniform `D(32) = 111.8`.
- DSpark verify at 32 lanes with `k = 1, 2, 3`: tok/s and acceptance. Section 4's bytes say this is where the weight-sharing upside is, if acceptance holds.

No M5 measurement can make the phased schedule read fewer bytes at a fixed lane count. That is the identity of section 3, not a performance claim.
