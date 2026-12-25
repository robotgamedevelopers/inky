# Packed expert kernels: one pipeline a rate

Experiment, not wired into the engine. `n2_trellis.metal` holds the packed-expert kernels: the general one with a `switch` on rate
(`k_n2_moe_*`), one pipeline a rate (`k_n2_one{0,1}_{rate}_{gu,dn}`), decode-only floors, and a two-simdgroup form (`k_n2_pc*`, slower).
`rate_bench.mm` times them on random bytes against today's Q4_K/Q5_0 kernels and compares outputs; `alu.*` times single instructions.
It concatenates `src/kernels.metal`, `src/prefill.metal` and `n2_trellis.metal` from the folder given as its first argument.

On an M5 Pro, 24 lanes: the general kernel is level with Q4_K/Q5_0, one pipeline a rate is 1.17 to 1.25 times as fast, outputs bit-identical.
