//! The single-stream loop controller (`ctrl_dec`: `k_ctrl_apply` and its RMSNorm) against a CPU reference, on the
//! model's real shapes (E = 2304 channels, rank 64, three jobs in one dispatch as the attention controllers run).
//!
//! The RMSNorm needs the sum of squares of all E outputs, which 72 threadgroups produce. It used to run in the last
//! threadgroup to arrive (an atomic counter), reading the other threadgroups' outputs and partial sums from device
//! memory inside the same dispatch. On the M3 Ultra those reads could see stale values: the controller's output, and
//! with it every `check` (single-stream decode) logit, changed from run to run and was sometimes non-finite, which
//! is what made the `INK_KVQ` simulation diagnostic unusable. #276 (sprint-bench/fast) fixed it: the values the last
//! threadgroup reads go through `coherent(device)` pointers. This test, written independently, confirms that fix
//! through the engine's own encoding (`encode_ctrl_apply`), with a NaN planted in the output before every repeat.

use super::*;
use crate::metal::{Buf, Enc, Gpu};
use objc2_metal::{MTLBuffer, MTLCommandBuffer};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self, amp: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
    }
}

fn gpu() -> Gpu {
    let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
    Gpu::new(&src, &["k_ctrl_apply"])
}

#[allow(clippy::mut_from_ref)]
fn floats(b: &Buf) -> &mut [f32] {
    unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<f32>(), b.length() / 4) }
}

fn bf16(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

const RANK: usize = 64;
const NJ: usize = 3;

/// Offsets (floats in A, bytes in PB) of job j's inputs and outputs.
struct Layout {
    u: usize,
    m: usize,
    g: usize,
    res: usize,
    ss: usize,
    gain: usize,
    forget: usize,
    norm: usize,
}
fn layout(j: usize) -> Layout {
    let a0 = j * (3 * E + RANK + 128);
    let p0 = j * (2 * E * RANK * 2 + E * 4);
    Layout {
        u: a0,
        m: a0 + E,
        g: a0 + 2 * E,
        res: a0 + 2 * E + RANK,
        ss: a0 + 3 * E + RANK,
        gain: p0,
        forget: p0 + E * RANK * 2,
        norm: p0 + 2 * E * RANK * 2,
    }
}

/// What `ctrl_dec` computes for job j, in f64.
fn reference(a: &[f32], pb: &[u8], j: usize) -> Vec<f64> {
    let l = layout(j);
    let w = |off: usize, ch: usize, k: usize| bf16(u16::from_le_bytes([pb[off + (ch * RANK + k) * 2], pb[off + (ch * RANK + k) * 2 + 1]]));
    let mut o: Vec<f64> = (0..E)
        .map(|ch| {
            let (mut dg, mut df) = (0f64, 0f64);
            for k in 0..RANK {
                dg += w(l.gain, ch, k) as f64 * a[l.g + k] as f64;
                df += w(l.forget, ch, k) as f64 * a[l.g + k] as f64;
            }
            let (u, m) = (a[l.u + ch] as f64, a[l.m + ch] as f64);
            u - df.tanh() * u + dg.tanh() * m
        })
        .collect();
    let r = 1.0 / (o.iter().map(|x| x * x).sum::<f64>() / E as f64 + 1e-6).sqrt();
    for (ch, x) in o.iter_mut().enumerate() {
        let nw = f32::from_le_bytes(pb[l.norm + ch * 4..][..4].try_into().unwrap()) as f64;
        *x *= r * nw;
    }
    o
}

#[test]
fn ctrl_dec_norm_matches_reference_on_every_repeat() {
    let g = gpu();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let act = g.buffer(NJ * (3 * E + RANK + 128) * 4);
    let mut pbv = vec![0u8; NJ * (2 * E * RANK * 2 + E * 4)];
    let ctr = g.buffer(4096 * 4);
    let mut jobs = [CtrlJob::default(); 4];
    for (j, job) in jobs.iter_mut().enumerate().take(NJ) {
        let l = layout(j);
        let a = floats(&act);
        for i in 0..E {
            a[l.u + i] = rng.f(2.0);
            a[l.m + i] = rng.f(2.0);
        }
        for k in 0..RANK {
            a[l.g + k] = rng.f(1.0);
        }
        for i in 0..E * RANK {
            // bf16 weights of magnitude ~0.05: the top half of an f32 in [-0.05, 0.05)
            let gb = (rng.f(0.05).to_bits() >> 16) as u16;
            let fb = (rng.f(0.05).to_bits() >> 16) as u16;
            pbv[l.gain + i * 2..][..2].copy_from_slice(&gb.to_le_bytes());
            pbv[l.forget + i * 2..][..2].copy_from_slice(&fb.to_le_bytes());
        }
        for i in 0..E {
            pbv[l.norm + i * 4..][..4].copy_from_slice(&(1.0 + rng.f(0.5)).to_le_bytes());
        }
        *job = CtrlJob {
            u_off: l.u as u32,
            m_off: l.m as u32,
            d_off: 0,
            out_off: l.g as u32,
            gain_off: l.gain as u32,
            forget_off: l.forget as u32,
            res_out: l.res as u32,
            ss_off: l.ss as u32,
            norm_w: l.norm as i32,
            ctr: 8 + j as u32,
        };
    }
    let pb = g.buffer_with(&pbv);
    let want: Vec<Vec<f64>> = (0..NJ).map(|j| reference(floats(&act), &pbv, j)).collect();
    let args = CtrlArgs { n_c: NJ as u32, job: jobs, ..Default::default() };
    // many repeats, each its own command buffer, as the decode steps of a run are
    const REPEATS: usize = 200;
    let mut first: Option<Vec<u32>> = None;
    for rep in 0..REPEATS {
        for j in 0..NJ {
            floats(&act)[layout(j).res..][..E].fill(f32::NAN);
        }
        let cb = g.cmd();
        let e = Enc::new(&cb);
        e.buf(&pb, 0, 1);
        e.buf(&act, 0, 2);
        e.buf(&ctr, 0, 7);
        encode_ctrl_apply(&e, &|n| g.pso(n), &args, NJ);
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let a = floats(&act);
        let got: Vec<u32> = (0..NJ).flat_map(|j| a[layout(j).res..][..E].iter().map(|x| x.to_bits())).collect();
        for j in 0..NJ {
            let l = layout(j);
            for ch in 0..E {
                let (x, w) = (a[l.res + ch] as f64, want[j][ch]);
                assert!(
                    (x - w).abs() <= 1e-4 * (1.0 + w.abs()),
                    "repeat {rep} job {j} channel {ch}: got {x}, want {w} (the norm read another threadgroup's stale output)"
                );
            }
        }
        match &first {
            None => first = Some(got),
            Some(f) => assert!(f == &got, "repeat {rep}: the controller output differs from the first repeat's bits"),
        }
    }
}

/// The MoE router's fused top-k (`k_mv` with `post == 1`, the single-stream path; `k_mvb` does the same per lane in
/// the serving path) uses the same pattern the controller norm did: the last threadgroup to arrive reads the router
/// logits the other threadgroups wrote in the same dispatch. This checks that it sees them on every repeat.
#[test]
fn router_fused_topk_reads_every_threadgroups_logits() {
    let g = {
        let src = format!("{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"));
        Gpu::new(&src, &["k_mv"])
    };
    let mut rng = Rng(0x51_7cc1_b727_220a);
    // PB: router weights (NEXP x E bf16), then the expert bias (NEXP f32)
    let (w_off, bias_off) = (0usize, NEXP * E * 2);
    let mut pbv = vec![0u8; bias_off + NEXP * 4];
    for i in 0..NEXP * E {
        pbv[w_off + i * 2..][..2].copy_from_slice(&((rng.f(0.05).to_bits() >> 16) as u16).to_le_bytes());
    }
    for e in 0..NEXP {
        pbv[bias_off + e * 4..][..4].copy_from_slice(&rng.f(0.1).to_le_bytes());
    }
    let pb = g.buffer_with(&pbv);
    // A: x (E), router logits (NEXP), selection (2 * TOPK)
    let (x_off, lg_off, sel_off) = (0usize, E, E + NEXP);
    let act = g.buffer((E + NEXP + 2 * TOPK) * 4);
    for i in 0..E {
        floats(&act)[x_off + i] = rng.f(1.0);
    }
    let wscale = 2.5f32;
    // CPU reference: logits, sigmoid + bias scores, the top-k by score, weights p / sum(p) * wscale
    let x: Vec<f32> = floats(&act)[x_off..x_off + E].to_vec();
    let lg: Vec<f64> = (0..NEXP)
        .map(|e| {
            (0..E)
                .map(|k| {
                    let b = u16::from_le_bytes([pbv[w_off + (e * E + k) * 2], pbv[w_off + (e * E + k) * 2 + 1]]);
                    bf16(b) as f64 * x[k] as f64
                })
                .sum()
        })
        .collect();
    let bias = |e: usize| f32::from_le_bytes(pbv[bias_off + e * 4..][..4].try_into().unwrap()) as f64;
    let p: Vec<f64> = lg.iter().map(|&l| 1.0 / (1.0 + (-l).exp())).collect();
    let mut order: Vec<usize> = (0..NEXP).collect();
    order.sort_by(|&a, &b| (p[b] + bias(b)).partial_cmp(&(p[a] + bias(a))).unwrap());
    let want: Vec<usize> = order[..TOPK].to_vec();
    let mut seg = Engine::seg_pb(w_off as u32, NEXP as u32, E as u32, x_off as u32, lg_off as u32);
    seg.tg_start = 0;
    let mut args = MvArgs { nseg: 1, post: 1, ctr: 12, bias_off: bias_off as u32, sel_off: sel_off as u32, wscale, ..Default::default() };
    args.seg[0] = seg;
    let ctr = g.buffer(4096 * 4);
    let ntg = (NEXP as u32).div_ceil(8) as usize;
    for rep in 0..200 {
        floats(&act)[lg_off..lg_off + NEXP].fill(f32::NAN);
        floats(&act)[sel_off..sel_off + 2 * TOPK].fill(-1.0);
        let cb = g.cmd();
        let e = Enc::new(&cb);
        e.buf(&pb, 0, 1);
        e.buf(&act, 0, 2);
        e.buf(&ctr, 0, 7);
        e.pso(&g.pso("k_mv"));
        e.bytes(&args, 5);
        e.dispatch((ntg, 1, 1), 128);
        e.barrier();
        e.end();
        cb.commit();
        cb.waitUntilCompleted();
        let a = floats(&act);
        let got: Vec<usize> = a[sel_off..sel_off + TOPK].iter().map(|&v| v as usize).collect();
        assert_eq!(got, want, "repeat {rep}: the top-k read stale router logits");
    }
}
