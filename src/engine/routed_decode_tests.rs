use super::*;
use crate::blocks::{f16_bits_to_f32, f32_to_f16_bits};
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

// A single nonzero Q8_0 coefficient per output row makes the expected output
// exactly representable in half, independently of Metal's GEMM implementation.
fn sparse_q8_weights(
    experts: usize,
    rows: usize,
    k: usize,
    coefficient: impl Fn(usize, usize) -> (usize, u8),
) -> Vec<u8> {
    let row_bytes = (k / 32) * 34;
    let mut weights = vec![0; experts * rows * row_bytes];
    for (i, row) in weights.chunks_exact_mut(row_bytes).enumerate() {
        let (column, value) = coefficient(i / rows, i % rows);
        let block = &mut row[column / 32 * 34..];
        block[..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        block[2 + column % 32] = value;
    }
    weights
}

fn cpu_topk_weights(logits: &[f32; TOPK]) -> [f32; TOPK] {
    let probs: [f32; TOPK] = std::array::from_fn(|k| 1.0f32 / (1.0f32 + (-logits[k]).exp()));
    let wsum: f32 = probs.iter().copied().sum();
    std::array::from_fn(|k| probs[k] / (wsum + 1e-20f32))
}

fn cpu_scattered_row(input_value: f32, experts: &[usize; TOPK], weights: &[f32; TOPK]) -> Vec<u32> {
    (0..E)
        .map(|col| {
            let mut sum = 0.0f32;
            for k in 0..TOPK {
                let expert = experts[k];
                let up = input_value * (1 + expert + (FF + col % FF) % 13) as f32;
                let act_h = f16_bits_to_f32(f32_to_f16_bits((4.0 * weights[k]) * up));
                let yd_h = f16_bits_to_f32(f32_to_f16_bits((expert + 1) as f32 * act_h));
                sum += yd_h;
            }
            sum.to_bits()
        })
        .collect()
}

#[test]
#[ignore = "requires Apple M5 Metal 4 GPU"]
fn routed_sg4_decode_matches_token_order_reference() {
    const TOKENS: usize = 2;
    const ASSIGNMENTS: usize = TOKENS * TOPK;
    const INPUT: usize = 128;
    const ACTIVE_CAP: usize = 16;

    // Partially overlapping top-8 expert sets in shuffled rank order across 4 simdgroup lanes:
    //   - 4 shared experts `{3, 6, 10, 15}` (grouped tile count = 2, at distinct ranks & weights per token)
    //   - 4 token-0-only experts `{1, 5, 9, 12}` (grouped tile count = 1)
    //   - 4 token-1-only experts `{0, 4, 8, 13}` (grouped tile count = 1)
    //   => 12 active experts total in grouped mode (`no_grp == false`), 16 tiles in ungrouped mode (`no_grp == true`).
    const TOKEN_EXPERTS: [[usize; TOPK]; TOKENS] = [
        [9, 3, 15, 1, 6, 12, 10, 5],
        [13, 6, 0, 15, 8, 3, 4, 10],
    ];
    const TOKEN_LOGITS: [[f32; TOPK]; TOKENS] = [
        [3.5, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5, 0.0],
        [3.8, 3.2, 2.6, 1.9, 1.3, 0.7, 0.2, -0.4],
    ];
    const EXPECTED_GROUPED_TILES: [(u32, u32, u32); 12] = [
        (0, 0, 1),
        (1, 1, 1),
        (3, 2, 2),
        (4, 4, 1),
        (5, 5, 1),
        (6, 6, 2),
        (8, 8, 1),
        (9, 9, 1),
        (10, 10, 2),
        (12, 12, 1),
        (13, 13, 1),
        (15, 14, 2),
    ];

    let expected_weights: [[f32; TOPK]; TOKENS] = [
        cpu_topk_weights(&TOKEN_LOGITS[0]),
        cpu_topk_weights(&TOKEN_LOGITS[1]),
    ];
    let expected_combined: [Vec<u32>; TOKENS] = [
        cpu_scattered_row(1.0, &TOKEN_EXPERTS[0], &expected_weights[0]),
        cpu_scattered_row(2.0, &TOKEN_EXPERTS[1], &expected_weights[1]),
    ];
    // Negative-control expectation if a buggy router read only token 0's logits for both tokens.
    let token0_only_row1 = cpu_scattered_row(2.0, &TOKEN_EXPERTS[0], &expected_weights[0]);
    assert!(
        expected_combined[1].iter().zip(&token0_only_row1).all(|(a, b)| a != b),
        "token-1 scattered reference must differ from token-0-only routing on every output column"
    );

    let dev = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device required");
    assert!(dev.name().to_string().contains("M5"), "routed decode parity requires an M5");
    let source = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let gpu = Gpu::new_with_lang(
        &source,
        &[
            "k_moe_topk_route_dec",
            "k_tohalf",
            "k_moe_dec_sg4",
            "k_moe_dec_sg4_4k_gu_q8_0",
            "k_moe_dec_sg4_4k_dn_q8_0",
            "k_moe_comb_h",
        ],
        true,
    );
    // Gate coefficient 64 gives gt >= 64, where tanh(gt / 4) and sigm(gt) are bit-exact 1.0 in f32.
    let gate_up = gpu.buffer_with(&sparse_q8_weights(ACTIVE_CAP, 2 * FF, INPUT, |expert, row| {
        (0, if row < FF { 64 } else { (1 + expert + row % 13) as u8 })
    }));
    let down = gpu.buffer_with(&sparse_q8_weights(ACTIVE_CAP, E, FF, |expert, row| (row % FF, (expert + 1) as u8)));
    let bias = gpu.buffer_with(&[0u8; NEXP * 4]);

    let mut words = 0;
    let mut alloc = |n: usize| {
        let off = words;
        words += n;
        off as u32
    };
    let logits = alloc(TOKENS * NEXP);
    let sel = alloc(TOKENS * 2 * TOPK);
    let perm = alloc(ASSIGNMENTS);
    let inv = alloc(ASSIGNMENTS);
    let aw = alloc(ASSIGNMENTS);
    let tiles = [alloc(ASSIGNMENTS * 4), alloc(ASSIGNMENTS * 4)];
    let ind = alloc(NTC_DEC * 2 * 4);
    let input = alloc(TOKENS * INPUT / 2);
    let gathered = alloc(ASSIGNMENTS * INPUT / 2);
    let act = alloc(ASSIGNMENTS * FF / 2);
    let yd = alloc(ASSIGNMENTS * E / 2);
    let combined = alloc(TOKENS * E);
    let guard = alloc(16);

    let run_pipeline = |no_grp: bool, specialized: bool, duplicate_tok0_logits: bool| -> (Vec<u32>, Vec<u32>) {
        let poison = if specialized { 0x7e01_fe02 } else { 0xfe03_7e04 };
        let mut initial = vec![poison; words];
        initial[logits as usize..sel as usize].fill((-20.0f32).to_bits());
        for token in 0..TOKENS {
            let src_tok = if duplicate_tok0_logits { 0 } else { token };
            for (rank, &expert) in TOKEN_EXPERTS[src_tok].iter().enumerate() {
                initial[logits as usize + token * NEXP + expert] = TOKEN_LOGITS[src_tok][rank].to_bits();
            }
            let h = u32::from(f32_to_f16_bits((token + 1) as f32));
            let first = input as usize + token * INPUT / 2;
            initial[first..first + INPUT / 2].fill(h << 16 | h);
        }
        let arena = gpu.buffer_with(unsafe { std::slice::from_raw_parts(initial.as_ptr().cast(), initial.len() * 4) });
        let route = TopkRouteDecArgs {
            logits_off: logits,
            sel_off: sel,
            t: TOKENS as u32,
            wscale: 1.0,
            perm_off: perm,
            inv_off: inv,
            aw_off: aw,
            ind_off: ind,
            tiles_off: tiles,
            gu_y: (FF / 8) as u32,
            dn_y: (E / 16) as u32,
            no_grp: no_grp as u32,
            ..Default::default()
        };
        let cmd = gpu.cmd();
        let enc = Enc::new(&cmd);
        enc.pso(&gpu.pso("k_moe_topk_route_dec"));
        enc.buf(&bias, 0, 1);
        enc.buf(&arena, 0, 2);
        enc.bytes(&route, 5);
        enc.dispatch((1, 1, 1), 1024);
        enc.end();
        cmd.commit();
        cmd.waitUntilCompleted();
        Engine::assert_cmd_ok(&cmd, "routed decode parity router");

        let read_words =
            || unsafe { std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u32>(), words).to_vec() };
        let routed = read_words();

        let cmd = gpu.cmd();
        let enc = Enc::new(&cmd);
        enc.buf(&arena, 0, 2);
        enc.pso(&gpu.pso("k_tohalf"));
        enc.bytes(
            &ToHalfArgs {
                src_off: input,
                dst_off: gathered,
                k: INPUT as u32,
                rows: ASSIGNMENTS as u32,
                perm_off: perm,
                gather: 3,
                src_stride: INPUT as u32,
                dst_stride: INPUT as u32,
            },
            5,
        );
        enc.dispatch((1, ASSIGNMENTS, 1), 256);
        enc.barrier();
        for (projection, (weights, k, rows, x, output, stride)) in
            [(&gate_up, INPUT, 2 * FF, gathered, act, FF), (&down, FF, E, act, yd, E)].into_iter().enumerate()
        {
            let situ = projection == 0;
            let row_bytes = (k / 32) * 34;
            let kernel = if specialized { moe_dec_sg4_kernel(T_Q8_0, situ) } else { "k_moe_dec_sg4" };
            enc.pso(&gpu.pso(kernel));
            enc.buf(weights, 0, 0);
            enc.bytes(
                &MoeGemmHArgs {
                    expert_bytes: (rows * row_bytes) as u32,
                    row_bytes: row_bytes as u32,
                    wtype: T_Q8_0,
                    nrows: rows as u32,
                    k: k as u32,
                    xh_off: x,
                    tiles_off: tiles[1],
                    ntiles_off: ind + 7,
                    out_off: output,
                    ldo: stride as u32,
                    situ: situ as u32,
                    aw_off: aw,
                    beta: 4.0,
                    ..Default::default()
                },
                5,
            );
            let record = ind as usize + (projection * NTC_DEC + 1) * 4;
            enc.dispatch_indirect(&arena, record * 4, 128);
            enc.barrier();
        }
        enc.pso(&gpu.pso("k_moe_comb_h"));
        enc.bytes(&MoeCombArgs { yd_off: yd, inv_off: inv, sel_off: sel, out_off: combined }, 5);
        enc.dispatch((TOKENS, E.div_ceil(1024), 1), 256);
        enc.end();
        cmd.commit();
        cmd.waitUntilCompleted();
        Engine::assert_cmd_ok(&cmd, "routed decode parity projections + scatter");
        let result = read_words();
        assert!(result[guard as usize..].iter().all(|&word| word == poison));
        (routed, result)
    };

    let mut first_combined: Option<Vec<u32>> = None;
    for no_grp in [false, true] {
        for specialized in [false, true] {
            let (routed, result) = run_pipeline(no_grp, specialized, false);
            let ntiles = if no_grp { ASSIGNMENTS } else { EXPECTED_GROUPED_TILES.len() };
            for (projection, rows) in [FF / 8, E / 16].into_iter().enumerate() {
                let offset = ind as usize + projection * NTC_DEC * 4;
                assert_eq!(&routed[offset..offset + 4], &[0, 0, 1, 0]);
                assert_eq!(&routed[offset + 4..offset + 8], &[rows as u32, ntiles as u32, 1, ntiles as u32]);
            }
            if no_grp {
                for tile in 0..ASSIGNMENTS {
                    let offset = tiles[1] as usize + 4 * tile;
                    let exp = TOKEN_EXPERTS[tile / TOPK][tile % TOPK] as u32;
                    assert_eq!(&routed[offset..offset + 3], &[exp, tile as u32, 1]);
                }
            } else {
                for (tile, &(exp, off, cnt)) in EXPECTED_GROUPED_TILES.iter().enumerate() {
                    let offset = tiles[1] as usize + 4 * tile;
                    assert_eq!(&routed[offset..offset + 3], &[exp, off, cnt]);
                }
            }

            let mut seen = [false; ASSIGNMENTS];
            let mut all_weights = Vec::with_capacity(ASSIGNMENTS);
            for assignment in 0..ASSIGNMENTS {
                let slot = routed[inv as usize + assignment] as usize;
                assert!(!std::mem::replace(&mut seen[slot], true));
                let token = assignment / TOPK;
                let rank = assignment % TOPK;
                let expert = TOKEN_EXPERTS[token][rank];
                let sel_exp_bits = routed[sel as usize + 2 * TOPK * token + rank];
                let sel_w_bits = routed[sel as usize + 2 * TOPK * token + TOPK + rank];
                assert_eq!(sel_exp_bits, (expert as f32).to_bits());
                assert_eq!(routed[perm as usize + slot], token as u32);
                assert_eq!(routed[aw as usize + slot], sel_w_bits);
                let gpu_w = f32::from_bits(sel_w_bits);
                let cpu_w = expected_weights[token][rank];
                assert!(
                    (gpu_w - cpu_w).abs() < 1e-6,
                    "router weight mismatch at token={token} rank={rank}: gpu={gpu_w} cpu={cpu_w}"
                );
                if rank > 0 {
                    let prev_w = f32::from_bits(routed[sel as usize + 2 * TOPK * token + TOPK + rank - 1]);
                    assert!(prev_w > gpu_w, "weights must strictly descend within token {token}");
                }
                all_weights.push(sel_w_bits);
            }
            for i in 0..all_weights.len() {
                for j in (i + 1)..all_weights.len() {
                    assert_ne!(all_weights[i], all_weights[j], "routing weights must be pairwise distinct ({i} vs {j})");
                }
            }

            for assignment in 0..ASSIGNMENTS {
                let slot = routed[inv as usize + assignment] as usize;
                let token = assignment / TOPK;
                let rank = assignment % TOPK;
                let expert = TOKEN_EXPERTS[token][rank];
                let weight = expected_weights[token][rank];
                let input_value = (token + 1) as f32;
                let half = u32::from(f32_to_f16_bits(input_value));
                let start = gathered as usize + slot * INPUT / 2;
                assert!(
                    result[start..start + INPUT / 2].iter().all(|&word| word == (half << 16 | half)),
                    "incorrect gathered input at assignment={assignment} slot={slot}"
                );
                for row in 0..FF {
                    let up = input_value * (1 + expert + (FF + row) % 13) as f32;
                    let act_bits = f32_to_f16_bits((4.0 * weight) * up);
                    let index = slot * FF + row;
                    let got = (result[act as usize + index / 2] >> ((index % 2) * 16)) as u16;
                    assert_eq!(
                        got, act_bits,
                        "act mismatch: no_grp={no_grp} specialized={specialized} assignment={assignment} row={row}"
                    );
                }
                for row in 0..E {
                    let up = input_value * (1 + expert + (FF + row % FF) % 13) as f32;
                    let act_val = f16_bits_to_f32(f32_to_f16_bits((4.0 * weight) * up));
                    let yd_bits = f32_to_f16_bits((expert + 1) as f32 * act_val);
                    let index = slot * E + row;
                    let got = (result[yd as usize + index / 2] >> ((index % 2) * 16)) as u16;
                    assert_eq!(
                        got, yd_bits,
                        "yd mismatch: no_grp={no_grp} specialized={specialized} assignment={assignment} row={row}"
                    );
                }
            }

            let got_combined = &result[combined as usize..combined as usize + TOKENS * E];
            for token in 0..TOKENS {
                assert_eq!(
                    &got_combined[token * E..(token + 1) * E],
                    expected_combined[token].as_slice(),
                    "scattered output mismatch at token={token} no_grp={no_grp} specialized={specialized}"
                );
            }
            if let Some(ref baseline) = first_combined {
                assert_eq!(got_combined, baseline.as_slice(), "grouped/ungrouped and specialized/generic must match bit-for-bit");
            } else {
                first_combined = Some(got_combined.to_vec());
            }
        }
    }

    // Hardware negative control: if the router read only token 0's logits for every row, grouped tile count
    // collapses from 12 to 8 and token 1's scattered output mismatches on every single column.
    let (buggy_routed, buggy_result) = run_pipeline(false, true, true);
    assert_eq!(buggy_routed[ind as usize + 5], TOPK as u32);
    let buggy_tok1 = &buggy_result[combined as usize + E..combined as usize + 2 * E];
    assert_eq!(buggy_tok1, token0_only_row1.as_slice());
    assert!(buggy_tok1.iter().zip(&expected_combined[1]).all(|(bad, good)| bad != good));
}
