//! Deep-prefetch sg4 decode kernels (`dec_pipe` in prefill.metal, the `_pf2/_pf4/_pf8` kernels).
//!
//! `dec_pipe` only changes when each thread's weights are loaded (D k-steps ahead, raw, in registers); the dequantized
//! values and the order of the matmuls are those of the one-step kernels. So every `_pf` kernel must give the
//! one-step kernel's output bit for bit: across formats, k-step counts below, at and above D (the FIFO prologue and
//! tail), row counts that are not a multiple of 16, token counts 1..=64 and both output kinds. Planted slips in the
//! FIFO and a flipped weight byte must each be caught. These run wherever Metal 4 and MetalPerformancePrimitives run
//! (an M3 Ultra executes the tensor ops on its ALUs).

use super::*;

const PFS: [usize; 3] = [2, 4, 8];
const POISON: u32 = 0x7fc0_dead;
const GUARD: u32 = 0x7fc0_cafe;
const GUARD_LEN: usize = 64;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// half-precision activations in [0.25, 0.5)
    fn xh(&mut self, words: usize) -> Vec<u32> {
        (0..words).map(|_| (0x3400 | (self.next() as u32 & 0x3ff)) | (0x3400 | ((self.next() >> 16) as u32 & 0x3ff)) << 16).collect()
    }
}

/// `rows` rows of `k` weights of `wtype` with finite scales; returns (bytes, row_bytes)
fn weights(rng: &mut Rng, wtype: u32, rows: usize, k: usize) -> (Vec<u8>, usize) {
    let (blk, bytes) = match wtype {
        T_Q8_0 => (32, 34),
        T_Q5_0 => (32, 22),
        T_Q4_K => (256, 144),
        T_Q6_K => (256, 210),
        T_NV4 => (32, 18),
        T_BF16 => (1, 2),
        _ => unreachable!(),
    };
    let row_bytes = k / blk * bytes;
    let mut w: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next() as u8).collect();
    let f16 = |r: &mut Rng| (0x1800u16 | (r.next() as u16 & 0x03ff) | (((r.next() >> 11) as u16 & 1) << 15)).to_le_bytes();
    for b in w.chunks_mut(bytes) {
        match wtype {
            T_Q8_0 | T_Q5_0 => b[0..2].copy_from_slice(&f16(rng)),
            T_Q4_K => {
                b[0..2].copy_from_slice(&f16(rng));
                b[2..4].copy_from_slice(&f16(rng));
            }
            T_Q6_K => {
                b[208..210].copy_from_slice(&f16(rng));
                for sc in &mut b[192..208] {
                    *sc = ((rng.next() % 9) as i8 - 4) as u8;
                }
            }
            T_NV4 => {
                b[0] = 0x20 | (rng.next() as u8 & 0x17);
                b[1] = 0x20 | ((rng.next() >> 8) as u8 & 0x17);
            }
            T_BF16 => {
                let bf = 0x3dc0u16.wrapping_add((rng.next() & 0x3f) as u16) | (((rng.next() >> 8) as u16 & 1) << 15);
                b.copy_from_slice(&bf.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    (w, row_bytes)
}

/// run one kernel over an arena whose `[out, out + n_out)` words start poisoned and are followed by a guard; returns
/// the output words, having checked that every one was written and the guard was not
fn run(gpu: &Gpu, kname: &str, w: &[u8], arena: &[u32], out: usize, n_out: usize, args: &[u8], grid: (usize, usize, usize)) -> Vec<u32> {
    let mut ar = arena.to_vec();
    ar[out..out + n_out].fill(POISON);
    ar[out + n_out..out + n_out + GUARD_LEN].fill(GUARD);
    let wbuf = gpu.buffer_with(w);
    let abuf = gpu.buffer_with(unsafe { std::slice::from_raw_parts(ar.as_ptr() as *const u8, ar.len() * 4) });
    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.pso(&gpu.pso(kname));
    e.buf(&wbuf, 0, 0);
    e.buf(&wbuf, 0, 1);
    e.buf(&abuf, 0, 2);
    e.bytes_slice(args, 5);
    e.dispatch(grid, 128);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    Engine::assert_cmd_ok(&cb, kname);
    let p = abuf.contents().as_ptr() as *const u32;
    let o = unsafe { std::slice::from_raw_parts(p.add(out), n_out).to_vec() };
    let g = unsafe { std::slice::from_raw_parts(p.add(out + n_out), GUARD_LEN) };
    assert!(o.iter().all(|&u| u != POISON), "{kname} left an output word unwritten");
    assert!(g.iter().all(|&u| u == GUARD), "{kname} wrote past its output");
    o
}

fn as_bytes<T>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v as *const T as *const u8, std::mem::size_of::<T>()) }
}

/// One dense decode GEMM case: segments of (wtype, rows, k) laid out back to back in one weight buffer.
struct Dense {
    w: Vec<u8>,
    arena: Vec<u32>,
    args: GemmHArgs,
    out: usize,
    n_out: usize,
    tiles: usize,
}

fn dense(rng: &mut Rng, segs: &[(u32, usize, usize)], t: usize, hout: u32) -> Dense {
    let mut a = GemmHArgs { nseg: segs.len() as u32, t: t as u32, ..Default::default() };
    let (mut w, mut words, mut tiles) = (Vec::new(), 0usize, 0u32);
    let mut xs = Vec::new();
    for (i, &(wtype, rows, k)) in segs.iter().enumerate() {
        let (wb, row_bytes) = weights(rng, wtype, rows, k);
        let xh = rng.xh((t * k).div_ceil(2));
        a.seg[i] = HSeg {
            w_lo: w.len() as u32,
            row_bytes: row_bytes as u32,
            wtype,
            nrows: rows as u32,
            k: k as u32,
            xh_off: words as u32,
            ldo: rows as u32,
            hout,
            tile_start: tiles,
            ..Default::default()
        };
        w.extend_from_slice(&wb);
        while w.len() % 16 != 0 {
            w.push(0);
        }
        words += xh.len().next_multiple_of(4);
        xs.push(xh);
        tiles += rows.div_ceil(16) as u32;
    }
    let out = words;
    let mut n_out = 0;
    for (i, &(_, rows, _)) in segs.iter().enumerate() {
        a.seg[i].out_off = (out + n_out) as u32;
        n_out += if hout != 0 { (t * rows).div_ceil(2).next_multiple_of(2) } else { t * rows };
    }
    let mut arena = vec![0u32; out + n_out + GUARD_LEN];
    for (i, x) in xs.iter().enumerate() {
        let o = a.seg[i].xh_off as usize;
        arena[o..o + x.len()].copy_from_slice(x);
    }
    Dense { w, arena, args: a, out, n_out, tiles: tiles as usize }
}

fn dense_run(gpu: &Gpu, kname: &str, d: &Dense) -> Vec<u32> {
    run(gpu, kname, &d.w, &d.arena, d.out, d.n_out, as_bytes(&d.args), (1, d.tiles, 1))
}

struct Moe {
    w: Vec<u8>,
    arena: Vec<u32>,
    args: MoeGemmHArgs,
    out: usize,
    n_out: usize,
    grid: (usize, usize, usize),
}

/// experts of the real shapes (gate/up: 2 FF x E, down: E x FF), one tile per expert of `counts` tokens
fn moe(rng: &mut Rng, wtype: u32, situ: bool, counts: &[usize]) -> Moe {
    let (k, nrows, ldo) = if situ { (E, 2 * FF, FF) } else { (FF, E, E) };
    let nexp = counts.len();
    let (mut w, row_bytes) = weights(rng, wtype, nexp * nrows, k);
    let gs_lo = w.len() as u32;
    for e in 0..nexp {
        w.extend_from_slice(&(0.0625f32 * (1.0 + 0.25 * e as f32)).to_le_bytes());
    }
    let total: usize = counts.iter().sum();
    let xh = rng.xh((total * k).div_ceil(2));
    let tl = xh.len().next_multiple_of(4);
    let ntiles = tl + nexp * 4;
    let aw = ntiles + 4;
    let out = (aw + total).next_multiple_of(4);
    let n_out = (total * ldo).div_ceil(2);
    let mut arena = vec![0u32; out + n_out + GUARD_LEN];
    arena[..xh.len()].copy_from_slice(&xh);
    let mut as0 = 0;
    for (i, &c) in counts.iter().enumerate() {
        arena[tl + i * 4..tl + i * 4 + 3].copy_from_slice(&[i as u32, as0 as u32, c as u32]);
        for j in 0..c {
            arena[aw + as0 + j] = (0.125f32 + 0.03 * j as f32).to_bits();
        }
        as0 += c;
    }
    arena[ntiles] = nexp as u32;
    let args = MoeGemmHArgs {
        expert_bytes: (nrows * row_bytes) as u32,
        row_bytes: row_bytes as u32,
        wtype,
        nrows: nrows as u32,
        k: k as u32,
        tiles_off: tl as u32,
        ntiles_off: ntiles as u32,
        out_off: out as u32,
        ldo: ldo as u32,
        situ: situ as u32,
        aw_off: aw as u32,
        beta: 4.0,
        lbeta: 25.0,
        gs_lo: if wtype == T_NV4 { gs_lo } else { 0 },
        ..Default::default()
    };
    Moe { w, arena, args, out, n_out, grid: (if situ { FF / 8 } else { E / 16 }, nexp, 1) }
}

fn moe_run(gpu: &Gpu, kname: &str, m: &Moe) -> Vec<u32> {
    run(gpu, kname, &m.w, &m.arena, m.out, m.n_out, as_bytes(&m.args), m.grid)
}

fn src() -> String {
    format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"))
}

const DENSE_TYPES: [u32; 6] = [T_Q4_K, T_Q6_K, T_Q8_0, T_Q5_0, T_BF16, T_NV4];
const MOE_TYPES: [u32; 5] = [T_Q4_K, T_Q5_0, T_Q8_0, T_Q6_K, T_NV4];

/// The kernel names select by format and depth, and `INK_DEC_PF=1` keeps the one-step kernels.
#[test]
fn decode_pf_kernel_names_follow_format_and_depth() {
    for wtype in DENSE_TYPES {
        for single in [false, true] {
            let base = gemm_dec_sg4_kernel(wtype, single);
            assert_eq!(gemm_dec_sg4_kernel_pf(wtype, single, 1), base);
            for pf in PFS {
                assert_eq!(gemm_dec_sg4_kernel_pf(wtype, single, pf), format!("{base}_pf{pf}"));
            }
        }
        for situ in [false, true] {
            let base = moe_dec_sg4_kernel(wtype, situ);
            assert_eq!(moe_dec_sg4_kernel_pf(wtype, situ, 1, false), base);
            assert_eq!(moe_dec_sg4_kernel_pf(wtype, situ, 1, true), base, "the 8 KiB ring is a deep-prefetch variant only");
            for pf in PFS {
                assert_eq!(moe_dec_sg4_kernel_pf(wtype, situ, pf, false), format!("{base}_pf{pf}"));
                assert_eq!(moe_dec_sg4_kernel_pf(wtype, situ, pf, true), format!("{}_pf{pf}", base.replace("_4k", "_8k")));
            }
        }
    }
    // the default depth's kernels are built at load
    for wtype in DENSE_TYPES {
        assert!(KERNELS.contains(&gemm_dec_sg4_kernel_pf(wtype, true, DEC_PF_DENSE_DEFAULT)));
        assert!(KERNELS.contains(&gemm_dec_sg4_kernel_pf(wtype, false, DEC_PF_DENSE_DEFAULT)));
        for situ in [false, true] {
            assert!(KERNELS.contains(&moe_dec_sg4_kernel_pf(wtype, situ, DEC_PF_MOE_DEFAULT, false)));
        }
    }
}

#[test]
#[ignore = "requires a Metal 4 GPU with MetalPerformancePrimitives"]
fn decode_pf_kernels_match_one_step_kernels_bit_for_bit() {
    let gpu = Gpu::new(&src(), &[]);
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut cases = 0;
    // k-steps n = K / 128: 1, 3 (< 4 and 8), 9 (expert down), 18 (wk/wv, gate/up), 24 (wo)
    for wtype in DENSE_TYPES {
        for (rows, k) in [(16, 128), (40, 384), (32, 1152), (48, 2304), (24, 3072)] {
            // the k-quants take whole 256-weight superblocks
            if matches!(wtype, T_Q4_K | T_Q6_K) && k % 256 != 0 {
                continue;
            }
            for t in [1usize, 16, 20, 24, 37, 64] {
                for hout in [0u32, 1] {
                    let d = dense(&mut rng, &[(wtype, rows, k)], t, hout);
                    let base = gemm_dec_sg4_kernel(wtype, true);
                    let want = dense_run(&gpu, base, &d);
                    for pf in PFS {
                        let kn = gemm_dec_sg4_kernel_pf(wtype, true, pf);
                        assert_eq!(dense_run(&gpu, kn, &d), want, "{kn} != {base}: wtype {wtype} rows {rows} k {k} t {t} hout {hout}");
                        cases += 1;
                    }
                }
            }
        }
    }
    // multi-segment (the wk + wv call) through the generic kernel's per-segment format switch
    for segs in [[(T_Q4_K, 64, 2304), (T_Q8_0, 48, 2304)], [(T_Q8_0, 32, 2304), (T_Q6_K, 40, 2304)], [(T_Q5_0, 16, 1152), (T_NV4, 32, 1152)]] {
        for t in [1usize, 20, 24, 64] {
            let d = dense(&mut rng, &segs, t, 0);
            let want = dense_run(&gpu, "k_gemm_dec_sg4", &d);
            for pf in PFS {
                let kn = gemm_dec_sg4_kernel_pf(segs[0].0, false, pf);
                assert_eq!(dense_run(&gpu, kn, &d), want, "{kn} != k_gemm_dec_sg4: segments {segs:?} t {t}");
                cases += 1;
            }
        }
    }
    for wtype in MOE_TYPES {
        for situ in [false, true] {
            // down has K = FF = 1152, not a whole number of 256-weight superblocks
            if !situ && matches!(wtype, T_Q4_K | T_Q6_K) {
                continue;
            }
            let m = moe(&mut rng, wtype, situ, &[1, 20, 24, 64]);
            let base = moe_dec_sg4_kernel(wtype, situ);
            let want = moe_run(&gpu, base, &m);
            for pf in PFS {
                for ring8k in [false, true] {
                    let kn = moe_dec_sg4_kernel_pf(wtype, situ, pf, ring8k);
                    assert_eq!(moe_run(&gpu, kn, &m), want, "{kn} != {base}: wtype {wtype} situ {situ}");
                    cases += 1;
                }
            }
        }
    }
    eprintln!("{cases} deep-prefetch decode cases bit-identical to the one-step kernels");
}

/// The comparison above is not vacuous: a FIFO that drops its last refill, a FIFO that reads the wrong slot, and one
/// flipped weight byte in the last k-step each change the output.
#[test]
#[ignore = "requires a Metal 4 GPU with MetalPerformancePrimitives"]
fn decode_pf_checks_catch_planted_slips() {
    let good = Gpu::new(&src(), &[]);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let d = dense(&mut rng, &[(T_Q4_K, 32, 2304)], 20, 0);
    let m = moe(&mut rng, T_Q4_K, true, &[20, 24]);
    let want_d = dense_run(&good, "k_gemm_dec_sg4_q4k", &d);
    let want_m = moe_run(&good, "k_moe_dec_sg4_4k_gu_q4k", &m);
    assert_eq!(dense_run(&good, "k_gemm_dec_sg4_q4k_pf4", &d), want_d);
    assert_eq!(moe_run(&good, "k_moe_dec_sg4_4k_gu_q4k_pf4", &m), want_m);
    for (what, from, to) in [
        ("last refill dropped", "if (s + 1 + D < n) raw_load", "if (s + 2 + D < n) raw_load"),
        ("wrong FIFO slot", "const uint q = (j + 1) % D;", "const uint q = j % D;"),
    ] {
        let s = src();
        assert!(s.contains(from), "slip anchor `{from}` is gone: update this test with dec_pipe");
        let bad = Gpu::new(&s.replacen(from, to, 1), &[]);
        assert_ne!(dense_run(&bad, "k_gemm_dec_sg4_q4k_pf4", &d), want_d, "dense check missed the planted slip: {what}");
        assert_ne!(moe_run(&bad, "k_moe_dec_sg4_4k_gu_q4k_pf4", &m), want_m, "MoE check missed the planted slip: {what}");
    }
    // a flipped quant byte (both nibbles) in the last k-step of row 0: the last qs byte of its last superblock
    let mut d2 = Dense { w: d.w.clone(), arena: d.arena.clone(), args: d.args, out: d.out, n_out: d.n_out, tiles: d.tiles };
    let row_bytes = d.args.seg[0].row_bytes as usize;
    d2.w[row_bytes - 1] ^= 0x70;
    assert_ne!(dense_run(&good, "k_gemm_dec_sg4_q4k_pf4", &d2), want_d, "dense check missed a flipped last-step weight");
}
