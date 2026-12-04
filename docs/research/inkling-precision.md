# Does inky's production file match Inkling 2 Mini's trained precision?

Rowan child, 2026-12-04. Research only; nothing changed.

## Answer

No, not for the routed experts. About 90% of the weights are routed experts. Thinking Machines trained and shipped them in
NVFP4 (layers 0-19) and MXFP8 (layers 20-23). Our file `Inkling-2-Mini-Q4KM-attnQ8.gguf` (sha256 `364127f0…`) still
carries LM Studio's Q4_K_M experts. Those are a K-quant re-rounding of the released values, so none of the 48 expert
tensors is exact. The worst case is layers 20-23, which shipped at **8 bits** and which we run as Q4_K (gate/up) and
Q5_0 (down in 21 and 22). The non-expert choices (8-bit attention and embedding, Q6_K head) are close to lossless
re-quantizations of BF16 and are fine.

inky can already hold the release losslessly. It has the NV4 and MX8 types and `tools/inkconvert`, ported from Chad's
erisinky `native-q8rest-o6` (commit 502ed87). For our production file the converter was run in the "base experts"
mode, which keeps the Q4_K_M experts, so the file has Chad's 8-bit attention but not his native experts.

## 1. What the release ships

Source: `thinkingmachines/Inkling-2-Mini` `hf_quant_config.json` (fetched 2026-12-04), corroborated by the TML post and model card.

| Tensors | Shipped format |
|---|---|
| Routed experts w13 (gate+up, interleaved) and w2 (down), **layers 0-19** | **NVFP4**: E2M1 codes; `weight_block_shape [1,16]`; one FP8 E4M3 scale per 16 weights; per-expert FP32 `amax` global scale (`weight_scale_format: amax_denominator`). Required activation quant: NVFP4 per-token, block 16, E4M3 scales, `scale_selection_rule: fouroversix_mae` |
| Routed experts w13 and w2, **layers 20-23** | **MXFP8**: E4M3 values; `weight_block_shape [32,32]`; UE8M0 (power-of-two) scales. Required activation quant: MXFP8 block 32 |
| Attention (q/k/v/o "wq_du…wo_ud", gate_attn, rel_logits_proj, attn_sink_proj, sconv), embedding, router `mlp.gate.weight`, loop controllers | BF16 (`weight_transform: cast`) |
| Unembed (output head) | BF16, fp32 output |
| attn_res queries, router bias | F32 |

Quotes:
- TML, "Inkling 2 Mini" post: "Most of Inkling 2 Mini's weights were trained and are deployed natively in NVFP4, with
  the last four layers in MXFP8." "We use 4-bit NVFP4 precision in the expert layers on all forward passes from
  pretraining through RL." "deployed in the same numeric precision they were trained on … so there is no conversion
  loss from quantization." https://thinkingmachines.ai/news/inkling-2-mini/
- Model card: "a single checkpoint of about 20GB, in mixed NVFP4 and MXFP8 precisions."
  https://www.thinkingmachines.ai/model-card/inkling-2-mini/
- NVIDIA NeMo AutoModel: "Expert weights: NVFP4 in layers 0-19, MXFP8 in layers 20-23"; "FP32 router gates" in training.
  https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini
- Tim Kellogg's sentence ("ships expert weights in the mixed 4-bit and 8-bit precision it trained with") cites the TML
  post and agrees with it. https://timkellogg.me/blog/2026/12/04/qwen4-ngram-memory

## 2. Our file's tensor table

I could not read the production file directly. It is only on the MacBook; the production model directory does not
exist on the machine that ran this analysis. The table below combines three sources:
- the base file, read with `gguf` 0.x in a scratch directory: `lmstudio-community/Inkling-2-Mini-Q4_K_M.gguf`, 704 tensors;
- the decode-profile kernel names from a production run:
  `k_moe_dec_sg4_4k_gu_q4k`, `…_dn_q8_0`, `…_dn_q5_0`, `k_gemm_dec_sg4_q8_0 [wo]`, `k_gemm_dec_sg4_q6k [lm_head]`,
  `k_gemm_dec_sg4_bf16 [router]`;
- the mapped size. inky reports "16.8 GiB mapped". The base is 16.28 GiB, plus 0.31 GiB for all attention projections
  going from Q4_K to Q8_0 and 0.22 GiB for the embedding going from Q4_K to Q8_0, which gives 16.80 GiB.

Read the production file with `gguf` on the MacBook to confirm.

| Class | Ours | Shipped | Exact? |
|---|---|---|---|
| ffn_gate_up_exps L0-19 | Q4_K | NVFP4 | **No.** Q4_K's uniform 16-level grid with 6-bit scale and min per 32 cannot represent E2M1's non-uniform grid {0,.5,1,1.5,2,3,4,6} with two E4M3 scales per 32 |
| ffn_gate_up_exps L20-23 | **Q4_K** | **MXFP8** | **No: 8-bit weights run at 4 bits** |
| ffn_down_exps L0-19 | Q8_0 (L0-5, 8, 11, 14, 17), Q5_0 (the rest) | NVFP4 | No. Q8_0 is near-exact; Q5_0 is lossy (its step 0.4·s cannot hit 0.5·s) |
| ffn_down_exps L20-23 | Q8_0 (20, 23), **Q5_0 (21, 22)** | MXFP8 | No. Q5_0 loses 3 bits on 8-bit weights |
| attention q/k/v/o/gate/rel/sink, conv_proj | Q8_0 | BF16 | Near-lossless |
| token_embd | Q8_0 | BF16 | Near-lossless |
| output (head) | Q6_K | BF16 | Lossy but cheap (Chad: +0.001 KL) |
| router ffn_gate_inp, controllers, norms | F32 (router served as bf16) | BF16 / F32 | Exact |

## 3. Lossless options and kernel support

- **inky native (NV4/MX8), from `tools/inkconvert convert -experts native`.**
  - NV4 is 18 bytes per 32 weights: two E4M3 scale bytes, then 16 code bytes. It holds NVFP4 bit for bit, with the
    per-expert global scale kept as an F32 `.gscale` tensor.
  - MX8 is an fp16 copy of the exact power-of-two scale, then 32 E4M3 bytes, so it is MXFP8 bit for bit.
  - Supported in inky's loader (`src/gguf.rs` T_NV4=200, T_MX8=201), in the decode kernels (`dot_nv4` and `dot_mx8`
    in `src/kernels.metal`) and in prefill (per-format kernels, #245).
  - **Gap:** there is no format-specialised decode MoE instance. `moe_dec_sg4_kernel` sends NV4 and MX8 to the generic
    `k_moe_dec_sg4_4k`, and `docs/fast-path-audit.md` row `moe_decode_specialised` marks this "missing". It is still
    missing on origin/main c2ee171. So `INK_REQUIRE_FAST_PATHS=1`, which the release uses, would refuse this file, or
    it would decode on the slow path.
  - llama.cpp cannot load NV4 or MX8.
- **ggml-org `Inkling-2-Mini-NVFP4.gguf`** (17.63 GB). I parsed its header.
  - Experts in layers 0-19 use GGML_TYPE_NVFP4 (40), with a per-expert F32 `.scale`.
  - **Experts in layers 20-23 are Q8_0**, a re-quantization of MXFP8 (near-exact, not bit-exact).
  - Attention, embedding and **head** are all Q8_0.
  - Stock llama.cpp supports NVFP4 on Metal (`mul_mv`, `mul_mm`, `mul_mm_tensor` kernels). That makes it a ready
    cross-check on llama.cpp.
  - inky does not accept type 40. Its block is 64 weights with 4 scales, a different packing from NV4, though the
    numbers convert one-to-one.

## 4. Quality, memory, speed

**Quality.** These numbers are Chad's (erisinky `NATIVE.md`, M5 Max): teacher-forced against llama.cpp Q8_0 on three
~3K-token agent prompts.
- Q4_K_M: mean KL 0.19-0.26, top-1 agreement 85-90%.
- `native-q8rest-o6`: KL 0.087-0.089, top-1 94%.
- Noise floor between engines: KL 0.10-0.13.
- In the bit ablation, swapping **Q4_K_M's experts** into native-q8rest added **+0.059 KL**. That swap is exactly our
  file's recipe. It is the largest single term left once attention is 8-bit.
- So our file is estimated at KL ~0.145, above the noise floor, against ~0.09 for native.
- Chad's 12-task Go agent eval: native-q8rest passed 12/12 with 31% fewer output tokens than Q4_K_M.

None of this is inky data. inky's own reference check (PR #282) measured KV8, not weights.

**Memory.** A native file with attention and embedding at Q8_0 and the head at Q6_K has 14.71 GiB of experts against
our 15.19 GiB, so it is about **0.47 GiB smaller** (about 16.3 GiB mapped). The NVFP4 down projections are 4.5 bpw
against our 5.5/8.5 bpw; the MXFP8 gate/up in layers 20-23 is 8.5 bpw against 4.5.

**Speed.**
- Expert bytes streamed per token fall about **8%** (1.76 vs 1.91 GiB over 48 layer visits with top-8).
- Chad's single-stream decode with native experts alone was −2.7% against Q4_K_M, but that was before his 4-lane
  NV4/MX8 decode layout, and his tuned kernels recovered speed.
- At our width, the generic decode MoE kernel is the risk. Port Chad's NV4/MX8 sg4 decode layout first (the
  fast-path rule: no fake exclusion, implement the combination), then time on the M5.
- Prefill already has specialised NV4 kernels.

**Activations.** In training, the expert layers ran W4A4 (NVFP4 activations) and W8A8 (MXFP8). inky, llama.cpp and
the Q8_0 reference all keep activations at fp16/fp32. That is higher precision than trained and not a known harm. It
could be a later arm, but it is not part of this fix.

## Decision and recommended test

**Decision: serve the release's own expert numbers.**

Build `Inkling-2-Mini-native-q8rest-o6.gguf` with
`inkconvert convert -official model-00001-of-00001.safetensors -base Q4_K_M.gguf -q8 <ggml-org Q8_0> -q8-tensors '<the attention+embedding set used for attnQ8>' -q6-tensors '^output\.weight$' -experts native`,
then run `inkconvert verify` against Q8_0.

This file differs from production **only in the experts**.

Test steps (not run):
0. Prerequisite: specialised NV4/MX8 `k_moe_dec_sg4_4k_{gu,dn}_{nv4,mx8}` instances, so that
   `INK_REQUIRE_FAST_PATHS=1` accepts the file. Bit-exact against the generic kernel.
1. Cheap gate: teacher-forced KL and top-1 of both files against a BF16 or Q8_0 reference on the #282 fixture and a
   few agent transcripts. Expect a KL drop of about 0.05.
2. Arm: an ABBA run on the MacBook (M5 Max, AC) with the frozen 96-card panel and the v3.0.0 serve flags
   (W24, kv8, kv-stitch, 131072), production file against the native file. Score: **correct cards/hour**. Also
   record output tokens per card (Chad saw −31%) and peak memory.
3. Optional cross-check: ggml-org NVFP4 GGUF on stock llama.cpp Metal.

## Sources

- https://thinkingmachines.ai/news/inkling-2-mini/
- https://www.thinkingmachines.ai/model-card/inkling-2-mini/
- https://huggingface.co/thinkingmachines/Inkling-2-Mini (`config.json`, `hf_quant_config.json`)
- https://docs.nvidia.com/nemo/automodel/model-coverage/vision-language-models/thinkingmachines/Inkling-2-Mini
- https://timkellogg.me/blog/2026/12/04/qwen4-ngram-memory
- https://github.com/chadlyb/erisinky (`NATIVE.md`, `CHANGES.md`)
- https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF (`Inkling-2-Mini-NVFP4.gguf` header)
- llama.cpp `ggml/include/ggml.h` (GGML_TYPE_NVFP4 = 40), `ggml-common.h` (`block_nvfp4`), `ggml-metal/kernels/mul_mv.metal`
- inky: `src/gguf.rs`, `src/kernels.metal` (`dot_nv4`, `dot_mx8`), `src/engine.rs` (`moe_dec_sg4_kernel`),
  `tools/inkconvert/`, `docs/fast-path-audit.md`, `docs/releases/v3.0.0.md`, commit 502ed87
- Scratch work: local scratch directory (`base.txt`, `nvfp4/nvfp4.txt`, `hf/`), not included
