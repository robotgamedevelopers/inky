use super::*;
use crate::blocks::f32_to_f16_bits;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

// A single nonzero Q8_0 coefficient per output row makes the expected output
// exactly representable in half, independently of Metal's GEMM implementation.
fn sparse_q8_weights(rows: usize, k: usize, coefficient: impl Fn(usize, usize) -> (usize, u8)) -> Vec<u8> {
    let row_bytes = (k / 32) * 34;
    let mut weights = vec![0; TOPK * rows * row_bytes];
    for (i, row) in weights.chunks_exact_mut(row_bytes).enumerate() {
        let (column, value) = coefficient(i / rows, i % rows);
        let block = &mut row[column / 32 * 34..];
        block[..2].copy_from_slice(&f32_to_f16_bits(1.0).to_le_bytes());
        block[2 + column % 32] = value;
    }
    weights
}

#[test]
#[ignore = "requires Apple M5 Metal 4 GPU"]
fn routed_sg4_decode_matches_token_order_reference() {
    const TOKENS: usize = 2;
    const ASSIGNMENTS: usize = TOKENS * TOPK;
    const INPUT: usize = 128;
    let dev = objc2_metal::MTLCreateSystemDefaultDevice().expect("Metal device required");
    assert!(dev.name().to_string().contains("M5"), "routed decode parity requires an M5");
    let source = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    let gpu = Gpu::new_with_lang(
        &source,
        &["k_moe_topk_route_dec", "k_tohalf", "k_moe_dec_sg4", "k_moe_dec_sg4_4k_gu_q8_0", "k_moe_dec_sg4_4k_dn_q8_0"],
        true,
    );
    let gate_up = gpu.buffer_with(&sparse_q8_weights(2 * FF, INPUT, |expert, row| {
        (0, if row < FF { 32 } else { (1 + expert + row % 13) as u8 })
    }));
    let down = gpu.buffer_with(&sparse_q8_weights(E, FF, |expert, row| (row % FF, (expert + 1) as u8)));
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
    let guard = alloc(16);
    for no_grp in [false, true] {
        for specialized in [false, true] {
            let poison = if specialized { 0x7e01_fe02 } else { 0xfe03_7e04 };
            let mut initial = vec![poison; words];
            // Equal probabilities choose experts 0..TOPK in index order, weighted exactly 1/TOPK.
            initial[logits as usize..sel as usize].fill(0);
            for token in 0..TOKENS {
                let h = u32::from(f32_to_f16_bits((token + 1) as f32));
                let first = input as usize + token * INPUT / 2;
                initial[first..first + INPUT / 2].fill(h << 16 | h);
            }
            let arena =
                gpu.buffer_with(unsafe { std::slice::from_raw_parts(initial.as_ptr().cast(), initial.len() * 4) });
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

            // Inspect the GPU-produced descriptors before letting Metal consume them.
            let read_words =
                || unsafe { std::slice::from_raw_parts(arena.contents().as_ptr().cast::<u32>(), words).to_vec() };
            let routed = read_words();
            let ntiles = if no_grp { ASSIGNMENTS } else { TOPK };
            for (projection, rows) in [FF / 8, E / 16].into_iter().enumerate() {
                let offset = ind as usize + projection * NTC_DEC * 4;
                assert_eq!(&routed[offset..offset + 4], &[0, 0, 1, 0]);
                assert_eq!(&routed[offset + 4..offset + 8], &[rows as u32, ntiles as u32, 1, ntiles as u32]);
            }
            for tile in 0..ntiles {
                let offset = tiles[1] as usize + 4 * tile;
                let count = if no_grp { 1 } else { TOKENS };
                assert_eq!(&routed[offset..offset + 3], &[(tile % TOPK) as u32, (tile * count) as u32, count as u32]);
            }
            let mut seen = [false; ASSIGNMENTS];
            for assignment in 0..ASSIGNMENTS {
                let slot = routed[inv as usize + assignment] as usize;
                assert!(!std::mem::replace(&mut seen[slot], true));
                let token = assignment / TOPK;
                let expert = assignment % TOPK;
                assert_eq!(routed[sel as usize + 2 * TOPK * token + expert], (expert as f32).to_bits());
                assert_eq!(routed[perm as usize + slot], token as u32);
                assert_eq!(routed[aw as usize + slot], (1.0 / TOPK as f32).to_bits());
            }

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
            enc.end();
            cmd.commit();
            cmd.waitUntilCompleted();
            Engine::assert_cmd_ok(&cmd, "routed decode parity projections");
            let result = read_words();
            assert!(result[guard as usize..].iter().all(|&word| word == poison));
            for assignment in 0..ASSIGNMENTS {
                let slot = routed[inv as usize + assignment] as usize;
                let expert = assignment % TOPK;
                let input_value = (assignment / TOPK + 1) as f32;
                let half = u32::from(f32_to_f16_bits(input_value));
                let start = gathered as usize + slot * INPUT / 2;
                assert!(result[start..start + INPUT / 2].iter().all(|&word| word == (half << 16 | half)),
                    "incorrect gathered input at assignment={assignment} slot={slot}");
                for (offset, width) in [(act, FF), (yd, E)] {
                    for row in 0..width {
                        // Gates of 32 and 64 round sigmoid and tanh(gate / 4) to one at half precision.
                        let up_row = row % FF;
                        let up = input_value * (1 + expert + (FF + up_row) % 13) as f32;
                        let activation = (4.0 / TOPK as f32) * up;
                        let expected = if offset == yd { (expert + 1) as f32 * activation } else { activation };
                        let index = slot * width + row;
                        let got = (result[offset as usize + index / 2] >> ((index % 2) * 16)) as u16;
                        assert_eq!(
                            got,
                            f32_to_f16_bits(expected),
                            "no_grp={no_grp} specialized={specialized} assignment={assignment} row={row} offset={offset}"
                        );
                    }
                }
            }
        }
    }
}
