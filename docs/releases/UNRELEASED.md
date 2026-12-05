Changes on `main` since `v3.0.2`, for the next release's notes.

Fast paths on by default, each with an explicit opt-out (`=0`) that `INK_REQUIRE_FAST_PATHS=1` accepts:

| feature | old default | new default | opt-out | measured |
|---|---|---|---|---|
| Tensor-core decode attention (FP16, KV8) | off (`INK_TC_ATTN_DEC=1` opted in) | on for FP16 and KV8; off for KV4 (fails the M5 defaultgate: long1600:dec0 KL 2.09 vs 0.5); `=1` forces it on | `INK_TC_ATTN_DEC=0` | M5 Max, 24-lane W24 decode: 241.70 → 256.69 rows/s vs #294 (+6.2%), 223.15 → 256.69 vs v3.0.x (+15%), p50 99.2 → 93.5 ms, KL within the relative bound (#268) |
| Release superseded starts | off | on | `INK_RELEASE_SUPERSEDED_STARTS=0` | #246 fixture: pool-pressure evictions 105 → 0 |

`INK_TC_EXP2` and `INK_TC_LAZY_RESCALE` (KV8-only softmax reorderings) were tried on by default and turned back off: under `--kv8` each fails the M5 TC-vs-simdgroup confident-KL criterion (lazy rescale: step 17 KL 0.01277 vs 1e-4; exp2: two confident positions at ~0.0019). `=1` opts in.

Sparse top-k prefill (`INK_SPARSE_PREFILL`) was tried on by default and turned back off: on a 70K-token M5 probe it was slower (prefill 62.2 s vs 54.0 s dense) and failed long-context KL (mean 0.01314 vs 0.01, max 0.588 vs 0.10). `=1` opts in. `--sparse-topk` decode retrieval is unchanged.

`/v1/messages` thinking echo (`INK_MESSAGES_ECHO_THINKING`, #239) is off by default: on a matched M5 pair the prompt grew 7,783 -> 8,014 tokens with the restored prefix unchanged, TTFT went 120 -> 209 ms and the answers were byte-identical. `=1` opts in.

Prompt-lookup drafting (`INK_PROMPT_LOOKUP`) was tried on by default and turned back off: two M5 pairs lost output tok/s (release 3.0.2: 14.08 -> 12.56, -10.7%; #308: 15.72 -> 15.51, -1.34%, 3,871 of 11,224 drafts accepted). `=1` opts in. Mixed steps stay on; without a verify runtime they no longer meet the draft-on-next-step path by default.

No scored correct-cards/h run has been done with these on yet; a default that loses goes back off.

- Every on/off `INK_*` switch that picks a performance path or a serve behaviour takes `0` or `1`; anything else is refused at startup (the bench, gate and test-only switches of single subcommands keep their own readers). Before, several were read by presence, so `INK_TC_ATTN_DEC=0` turned tensor-core decode on.
- `INK_FILE_REUSE` is retired: a cartridge file's checkpoint was already kept whenever approximate retention is on (`--kv-stitch` or `--ikv-dir`), so the switch never changed anything. `=1` prints a note; `=0` is refused with the reason.
- `/metrics` counts dispatches of each on-by-default attention path (`fast_path_*_total`).
