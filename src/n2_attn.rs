//! Dispatch arguments of `n2_attn.metal` (packed FV51 rotation and attention projections), the kernel choice by token
//! count, and the one matrix the loader has to prepare: the low-rank down projection, rotated once and transposed.

/// `N2RotArgs`. One threadgroup per token, `n * block / 16` threads.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct N2RotArgs {
    pub in_off: u32,
    pub out_off: u32,
    pub sg_off: u32,
    pub q_off: u32,
    pub n: u32,
    pub block: u32,
    pub t: u32,
    pub inverse: u32,
    pub stride_in: u32,
    pub stride_out: u32,
    pub in_half: u32,
    pub out_float: u32,
    pub b_off: u32,
    pub g_off: u32,
    pub rank: u32,
    pub pad0: u32,
}

/// `N2Seg`: one packed matrix of a dispatch.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct N2Seg {
    pub pay_lo: u32,
    pub pay_hi: u32,
    pub sc_lo: u32,
    pub sc_hi: u32,
    pub bits: u32,
    pub nrows: u32,
    pub k: u32,
    pub tile_start: u32,
    pub xh_off: u32,
    pub out_off: u32,
    pub ldo: u32,
    pub hout: u32,
    pub a_lo: u32,
    pub a_hi: u32,
    pub g_off: u32,
    pub rank: u32,
}

/// `N2GemmArgs`. All segments of one dispatch share a bit width and a column split; `tile_start` counts 16-row tiles.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct N2GemmArgs {
    pub nseg: u32,
    pub t: u32,
    pub split: u32,
    pub pad1: u32,
    pub seg: [N2Seg; 10],
}

/// 16-row tiles of a packed matrix. The kernels write whole tiles, so any other row count is refused here.
pub fn row_tiles(nrows: u32) -> u32 {
    assert!(nrows > 0 && nrows.is_multiple_of(16), "packed matrix of {nrows} rows: the kernels need a multiple of 16");
    nrows / 16
}

/// How many runs the columns of a `k`-wide matrix are summed in. It fixes the order of the additions, so it depends on the matrix
/// alone and never on the token count: 6 for the 3072-wide output projection, 3 for the 2304-wide ones.
pub fn column_split(k: u32) -> u32 {
    if k >= 3072 { 6 } else { 3 }
}

impl N2GemmArgs {
    /// `segs` as one dispatch: sets every `tile_start`, returns the arguments and the tile count for [`gemm_kernel`].
    pub fn new(t: u32, segs: &[N2Seg]) -> (N2GemmArgs, usize) {
        let mut a = N2GemmArgs { nseg: segs.len() as u32, t, split: segs.first().map_or(0, |s| column_split(s.k)), ..Default::default() };
        assert!(!segs.is_empty() && segs.len() <= a.seg.len() && segs.iter().all(|s| s.bits == segs[0].bits && column_split(s.k) == a.split));
        let mut tiles = 0;
        for (d, s) in a.seg.iter_mut().zip(segs) {
            assert!(s.k.is_multiple_of(128), "packed matrix of {} columns: the kernels need a multiple of 128", s.k);
            *d = N2Seg { tile_start: tiles, ..*s };
            tiles += row_tiles(s.nrows);
        }
        (a, tiles as usize)
    }
}

/// The kernel for `a`, with its grid over `tiles` 16-row tiles and its threads per threadgroup. A tensor multiply costs its full token
/// rows whatever the token count is, so 16 and 32 token forms cover decode; above 32 the staged kernel shares one unpacked tile
/// between four simdgroups. All of them give the same bits.
pub fn gemm_kernel(a: &N2GemmArgs, tiles: usize) -> (&'static str, (usize, usize, usize), usize) {
    let (bits, t, split) = (a.seg[0].bits, a.t as usize, a.split);
    let name = match (bits, t, split) {
        (4, 33.., _) => return ("k_n2_gemm4", (t.div_ceil(64), tiles, 1), 128),
        (5, 33.., _) => return ("k_n2_gemm5", (t.div_ceil(64), tiles, 1), 128),
        (4, 0..=16, 3) => "k_n2_gemm_rg4_16_3",
        (4, _, 3) => "k_n2_gemm_rg4_32_3",
        (4, 0..=16, 6) => "k_n2_gemm_rg4_16_6",
        (4, _, 6) => "k_n2_gemm_rg4_32_6",
        (5, 0..=16, 3) => "k_n2_gemm_rg5_16_3",
        (5, _, 3) => "k_n2_gemm_rg5_32_3",
        _ => panic!("no packed attention kernel for {bits} bits, column split {split}"),
    };
    (name, (tiles, 1, 1), 32 * split as usize)
}

/// Rotate one row the way the packed weights expect their input: signs, orthonormal Hadamard per block, then `q` over blocks.
pub fn rotate(row: &[f32], sg: &[f32], q: &[f32], block: usize) -> Vec<f32> {
    let n = row.len() / block;
    assert!(block.is_power_of_two() && n * block == row.len() && sg.len() == row.len() && q.len() == n * n);
    let mut h: Vec<f32> = row.iter().zip(sg).map(|(x, s)| x * s).collect();
    for b in h.chunks_exact_mut(block) {
        let mut s = 1;
        while s < block {
            for i in (0..block).filter(|i| i & s == 0) {
                let (x, y) = (b[i], b[i + s]);
                b[i] = x + y;
                b[i + s] = x - y;
            }
            s *= 2;
        }
    }
    let nrm = 1.0 / (block as f32).sqrt();
    let mut out = vec![0.0; row.len()];
    for c in 0..n {
        for a in 0..n {
            for i in 0..block {
                out[c * block + i] += q[c * n + a] * h[a * block + i] * nrm;
            }
        }
    }
    out
}

/// `b` ([rank][k], original space) as the rotation kernel reads it: rotated, then transposed to [k][rank].
/// `A (B x) = A (B' x')` because the rotation is orthogonal, so the engine never needs the unrotated input.
pub fn low_rank_down(b: &[f32], sg: &[f32], q: &[f32], block: usize) -> Vec<f32> {
    let k = sg.len();
    let rank = b.len() / k;
    let mut out = vec![0.0; b.len()];
    for (j, row) in b.chunks_exact(k).enumerate() {
        for (c, v) in rotate(row, sg, q, block).into_iter().enumerate() {
            out[c * rank + j] = v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argument_layouts_match_the_shader() {
        assert_eq!(std::mem::size_of::<N2RotArgs>(), 64);
        assert_eq!(std::mem::size_of::<N2Seg>(), 64);
        assert_eq!(std::mem::size_of::<N2GemmArgs>(), 16 + 640);
    }

    #[test]
    fn rotation_keeps_dot_products() {
        let (n, block) = (3usize, 8usize);
        let (c, s) = (0.6f32, 0.8f32);
        let q = [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0];
        let sg: Vec<f32> = (0..n * block).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let x: Vec<f32> = (0..n * block).map(|i| (i as f32 * 0.7).sin()).collect();
        let y: Vec<f32> = (0..n * block).map(|i| (i as f32 * 1.3).cos()).collect();
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f32>();
        let (rx, ry) = (rotate(&x, &sg, &q, block), rotate(&y, &sg, &q, block));
        assert!((dot(&x, &y) - dot(&rx, &ry)).abs() < 1e-5);
        assert!((dot(&x, &x) - dot(&rx, &rx)).abs() < 1e-5);
        // the first basis vector lands where the definition puts it: column 0 of Q times a constant block, negated by its sign
        let mut e = vec![0.0; n * block];
        e[0] = 1.0;
        let r = rotate(&e, &sg, &q, block);
        for (i, v) in r.iter().enumerate() {
            assert!((v + q[(i / block) * n] / (block as f32).sqrt()).abs() < 1e-6);
        }
        // the low-rank down matrix gives the same product from the rotated input
        let b: Vec<f32> = x.iter().chain(&y).copied().collect();
        let bt = low_rank_down(&b, &sg, &q, block);
        for j in 0..2 {
            let g: f32 = (0..n * block).map(|k| bt[k * 2 + j] * rx[k]).sum();
            assert!((g - dot(&b[j * n * block..(j + 1) * n * block], &x)).abs() < 1e-5);
        }
    }

    #[test]
    fn every_token_count_has_a_kernel() {
        for (bits, k) in [(4, 2304), (5, 2304), (4, 3072)] {
            for t in [1, 16, 17, 24, 32, 33, 64, 65, 2048] {
                let (a, tiles) = N2GemmArgs::new(t, &[N2Seg { bits, nrows: 160, k, ..Default::default() }]);
                assert_eq!(tiles, 10);
                let (name, grid, threads) = gemm_kernel(&a, tiles);
                assert!(name.starts_with("k_n2_gemm") && name.contains(&bits.to_string()));
                let covered = if threads == 128 { grid.0 * 64 } else if name.contains("_16_") { 16 } else { 32 };
                assert!(covered >= t as usize, "{name} covers {covered} of {t}");
                assert!(threads == 128 || threads == 32 * a.split as usize);
            }
        }
    }

    // ---- on the GPU, against plain Rust, on synthetic weights
    use crate::metal::{Enc, Gpu};

    const ROT: [&str; 3] = ["k_n2_rot", "k_n2_unpack4", "k_n2_unpack5"];
    const GEMM: [&str; 8] = [
        "k_n2_gemm4", "k_n2_gemm5", "k_n2_gemm_rg4_16_3", "k_n2_gemm_rg4_32_3", "k_n2_gemm_rg4_16_6", "k_n2_gemm_rg4_32_6", "k_n2_gemm_rg5_16_3",
        "k_n2_gemm_rg5_32_3",
    ];

    fn gpu(mpp: bool) -> Gpu {
        let src = format!(
            "{}{}\n{}\n{}",
            if mpp { "" } else { "#define NO_MPP 1\n" },
            include_str!("kernels.metal"),
            include_str!("prefill.metal"),
            include_str!("n2_attn.metal")
        );
        let names: Vec<&str> = ROT.into_iter().chain(GEMM.into_iter().filter(|_| mpp)).collect();
        Gpu::new_with_lang(&src, &names, mpp)
    }

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn unit(&mut self) -> f32 {
            (self.next() % 20001) as f32 / 10000.0 - 1.0
        }
    }

    fn f16_bits(x: f32) -> u16 {
        // round to nearest even through the exact spacing of the target binade; the tests stay in the finite range
        let a = x.abs();
        let e = if a < 2f32.powi(-14) { -14 } else { a.log2().floor() as i32 };
        let q = (a as f64 / 2f64.powi(e - 10)).round_ties_even() as u32;
        let bits = if e == -14 && q < 1024 { q } else { (((e + 15) as u32) << 10) + (q - 1024) };
        (bits as u16) | if x.is_sign_negative() { 0x8000 } else { 0 }
    }

    fn f16_val(b: u16) -> f32 {
        let (e, m) = (((b >> 10) & 31) as i32, (b & 1023) as f32);
        let a = if e == 0 { m * 2f32.powi(-24) } else { (1024.0 + m) * 2f32.powi(e - 25) };
        if b & 0x8000 != 0 { -a } else { a }
    }

    /// The level tables, read from the shader so the test cannot drift from it.
    fn levels(bits: u32) -> Vec<f32> {
        let src = include_str!("n2_attn.metal");
        let at = src.find(&format!("N2_L{bits}[{}] = {{", 1 << bits)).unwrap();
        let body = &src[at + src[at..].find('{').unwrap() + 1..];
        body[..body.find('}').unwrap()].split(',').map(|v| v.trim().trim_end_matches('f').parse().unwrap()).collect()
    }

    /// One weight by the written format: tiles of 32 rows x 128 columns, nibbles low first in chunks of 32 columns; at 5 bits two
    /// halves of 64 columns, the top bits after the nibbles.
    fn weight(lv: &[f32], pay: &[u8], sc: &[u16], bits: u32, k: usize, r: usize, c: usize) -> u16 {
        let (tile, rr, cc) = ((r / 32) * (k / 128) + c / 128, r % 32, c % 128);
        let (code, s) = if bits == 4 {
            let b = pay[tile * 2048 + (cc / 32) * 512 + rr * 16 + (cc % 32) / 2];
            ((b >> (4 * (cc % 2))) & 15, sc[tile * 32 + rr])
        } else {
            let (h, x) = (cc / 64, cc % 64);
            let base = tile * 2560 + h * 1280;
            let lo = (pay[base + (x / 32) * 512 + rr * 16 + (x % 32) / 2] >> (4 * (x % 2))) & 15;
            let hi = (pay[base + 1024 + rr * 8 + x / 8] >> (x % 8)) & 1;
            (lo | (hi << 4), sc[tile * 64 + h * 32 + rr])
        };
        f16_bits(lv[code as usize] * f16_val(s))
    }

    fn bytes<T>(v: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
    }

    unsafe fn read<T: Copy>(b: &crate::metal::Buf, off: usize, n: usize) -> Vec<T> {
        use objc2_metal::MTLBuffer;
        std::slice::from_raw_parts((b.contents().as_ptr() as *const u8).add(off).cast(), n).to_vec()
    }

    fn run(g: &Gpu, w: &crate::metal::Buf, pb: &crate::metal::Buf, a: &crate::metal::Buf, f: impl FnOnce(&Enc)) {
        let cb = g.cmd();
        let e = Enc::new(&cb);
        for (i, b) in [w, pb, a].into_iter().enumerate() {
            e.buf(b, 0, i);
        }
        f(&e);
        e.end();
        use objc2_metal::MTLCommandBuffer;
        cb.commit();
        crate::metal::wait_completed(&cb, "n2 test", 0).unwrap();
    }

    struct Packed {
        w: crate::metal::Buf,
        seg: N2Seg,
        pay: Vec<u8>,
        sc: Vec<u16>,
        up: Vec<u16>,
    }

    /// A random matrix in the packed format, with a random rank-32 up projection behind it.
    fn packed(g: &Gpu, rng: &mut Rng, bits: u32, nrows: usize, k: usize) -> Packed {
        let pay: Vec<u8> = (0..nrows * k * bits as usize / 8).map(|_| rng.next() as u8).collect();
        let sc: Vec<u16> = (0..nrows * k / if bits == 4 { 128 } else { 64 }).map(|_| f16_bits(0.01 + rng.unit().abs() * 0.05)).collect();
        let up: Vec<u16> = (0..nrows * 32).map(|_| f16_bits(rng.unit() * 0.1)).collect();
        let all = [&pay[..], bytes(&sc), bytes(&up)].concat();
        let seg = N2Seg {
            sc_lo: pay.len() as u32,
            bits,
            nrows: nrows as u32,
            k: k as u32,
            ldo: nrows as u32,
            a_lo: (pay.len() + sc.len() * 2) as u32,
            ..Default::default()
        };
        Packed { w: g.buffer_with(&all), seg, pay, sc, up }
    }

    fn rotation_and_unpack(g: &Gpu) {
        let mut rng = Rng(1224);
        let none = g.buffer(16);
        for (n, block) in [(9usize, 256usize), (3, 1024), (9, 128)] {
            let (k, t) = (n * block, 3usize);
            // an orthogonal Q: a Householder reflection
            let v: Vec<f32> = (0..n).map(|_| rng.unit() + 1.5).collect();
            let vv: f32 = v.iter().map(|x| x * x).sum();
            let q: Vec<f32> = (0..n * n).map(|i| (i / n == i % n) as u32 as f32 - 2.0 * v[i / n] * v[i % n] / vv).collect();
            let sg: Vec<f32> = (0..k).map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
            let x: Vec<f32> = (0..k * t).map(|_| rng.unit()).collect();
            let down: Vec<f32> = (0..32 * k).map(|_| rng.unit() * 0.1).collect();
            let bt: Vec<u16> = low_rank_down(&down, &sg, &q, block).into_iter().map(f16_bits).collect();
            let pb = g.buffer_with(&[bytes(&sg), bytes(&q), &[0u8; 12][..(4 - n * n % 4) % 4 * 4], bytes(&bt)].concat());
            let b_off = (k + (n * n).next_multiple_of(4)) as u32;
            let a = g.buffer_with(bytes(&[&x[..], &vec![0.0; 2 * k * t + 32 * t]].concat()));
            let base = N2RotArgs { q_off: k as u32, n: n as u32, block: block as u32, t: t as u32, stride_in: k as u32, stride_out: k as u32, out_float: 1, ..Default::default() };
            let kt = (k * t) as u32;
            let go = |e: &Enc, r: N2RotArgs| {
                e.pso(&g.pso("k_n2_rot"));
                e.bytes(&r, 5);
                e.dispatch((t, 1, 1), k / 16);
                e.barrier();
            };
            run(g, &none, &pb, &a, |e| {
                go(e, N2RotArgs { out_off: kt, b_off, g_off: 3 * kt, rank: 32, ..base });
                go(e, N2RotArgs { in_off: kt, out_off: 2 * kt, inverse: 1, ..base });
            });
            let out: Vec<f32> = unsafe { read(&a, k * t * 4, 2 * k * t + 32 * t) };
            for i in 0..t {
                let xi = &x[i * k..(i + 1) * k];
                let want = rotate(xi, &sg, &q, block);
                for c in 0..k {
                    assert!((out[i * k + c] - want[c]).abs() < 1e-5, "{n}x{block} rotation, token {i}, channel {c}");
                    assert!((out[(t + i) * k + c] - xi[c]).abs() < 1e-5, "{n}x{block} inverse, token {i}, channel {c}");
                }
                for j in 0..32 {
                    let g0: f32 = (0..k).map(|c| down[j * k + c] * xi[c]).sum();
                    assert!((out[2 * k * t + i * 32 + j] - g0).abs() < 5e-3, "{n}x{block} low rank, token {i}, row {j}");
                }
            }
        }
        for bits in [4, 5] {
            let (nrows, k) = (96usize, 384usize);
            let p = packed(g, &mut rng, bits, nrows, k);
            let out = g.buffer(nrows * k * 2);
            run(g, &p.w, &none, &out, |e| {
                e.pso(&g.pso(if bits == 4 { "k_n2_unpack4" } else { "k_n2_unpack5" }));
                e.bytes(&p.seg, 5);
                e.dispatch((k / 16, nrows, 1), 1);
            });
            let got: Vec<u16> = unsafe { read(&out, 0, nrows * k) };
            let lv = levels(bits);
            for r in 0..nrows {
                for c in 0..k {
                    assert_eq!(got[r * k + c], weight(&lv, &p.pay, &p.sc, bits, k, r, c), "{bits} bit weight, row {r}, column {c}");
                }
            }
        }
    }

    /// Machines without tensor units, and `--no-mpp`, still compile the file and run what does not need them.
    #[test]
    fn rotation_and_unpack_without_tensor_units() {
        if crate::engine::sampling_tests::metal_device_runs_compute() {
            rotation_and_unpack(&gpu(false));
        }
    }

    #[test]
    #[ignore = "requires a Metal 4 GPU with MetalPerformancePrimitives"]
    fn packed_gemm_kernels_agree_bit_for_bit() {
        let g = gpu(true);
        rotation_and_unpack(&g);
        let mut rng = Rng(9);
        for (bits, nrows, k) in [(4u32, 96usize, 640usize), (5, 96, 640), (4, 32, 3072)] {
            let p = packed(&g, &mut rng, bits, nrows, k);
            let lv = levels(bits);
            let wt: Vec<f32> = (0..nrows * k).map(|i| f16_val(weight(&lv, &p.pay, &p.sc, bits, k, i / k, i % k))).collect();
            for t in [1usize, 15, 16, 17, 31, 32, 33, 64] {
                let x: Vec<u16> = (0..t * k).map(|_| f16_bits(rng.unit())).collect();
                let low: Vec<f32> = (0..t * 32).map(|_| rng.unit()).collect();
                let (xf, gf, of) = ((t * k).div_ceil(2), t * 32, t * nrows);
                let mut arena = vec![0u8; (xf + gf + of) * 4];
                arena[..x.len() * 2].copy_from_slice(bytes(&x));
                arena[xf * 4..(xf + gf) * 4].copy_from_slice(bytes(&low));
                for (hout, rank) in [(0u32, 0u32), (1, 0), (0, 32), (1, 32)] {
                    let seg = N2Seg { out_off: (xf + gf) as u32, g_off: xf as u32, hout, rank, ..p.seg };
                    let (args, tiles) = N2GemmArgs::new(t as u32, &[seg]);
                    let staged = (if bits == 4 { "k_n2_gemm4" } else { "k_n2_gemm5" }, (t.div_ceil(64), tiles, 1), 128);
                    let rg = |n: usize| {
                        let name = match (bits, args.split) {
                            (4, 3) => ["k_n2_gemm_rg4_16_3", "k_n2_gemm_rg4_32_3"],
                            (4, _) => ["k_n2_gemm_rg4_16_6", "k_n2_gemm_rg4_32_6"],
                            _ => ["k_n2_gemm_rg5_16_3", "k_n2_gemm_rg5_32_3"],
                        }[n];
                        (name, (tiles, 1, 1), 32 * args.split as usize)
                    };
                    // every form that holds this many tokens; above 32 the staged one, which must also not depend on the tokens beside it
                    let mut forms = vec![staged, gemm_kernel(&args, tiles)];
                    forms.extend((0..2).filter(|n| t <= 16 << n).map(rg));
                    let mut first: Option<Vec<u32>> = None;
                    for (name, grid, threads) in forms {
                        let a = g.buffer_with(&arena);
                        run(&g, &p.w, &p.w, &a, |e| {
                            e.pso(&g.pso(name));
                            e.bytes(&args, 5);
                            e.dispatch(grid, threads);
                        });
                        let out: Vec<u32> = unsafe { read(&a, (xf + gf) * 4, of) };
                        let Some(want) = &first else { first = Some(out); continue };
                        assert_eq!(&out, want, "{name}: {t} tokens, half out {hout}, rank {rank}");
                    }
                    let got = first.unwrap();
                    for i in 0..t {
                        for r in 0..nrows {
                            let mut y: f64 = (0..k).map(|c| f16_val(x[i * k + c]) as f64 * wt[r * k + c] as f64).sum();
                            if rank != 0 {
                                y += (0..32).map(|j| f16_val(p.up[r * 32 + j]) as f64 * low[i * 32 + j] as f64).sum::<f64>();
                            }
                            let n = i * nrows + r;
                            let v = if hout != 0 { f16_val((got[n / 2] >> (16 * (n % 2))) as u16) } else { f32::from_bits(got[n]) };
                            assert!((v as f64 - y).abs() < 4e-3, "{bits} bit, {t} tokens, half out {hout}, rank {rank}, token {i}, row {r}: {v} for {y}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "multiple of 16")]
    fn a_partial_row_tile_is_refused() {
        N2GemmArgs::new(1, &[N2Seg { bits: 4, nrows: 40, k: 128, ..Default::default() }]);
    }
}
