//! Projections of a packed weight file (`gguf::packed`) on the tensor path.
//!
//! The layer code is the same for both file types: it hands `gemm_h` / `gemm_h_dec` its segments, and a segment whose
//! weight is packed is computed here. A packed matrix takes a rotated input, so each distinct input is rotated once into
//! arena scratch (`BArena::pk_x`), the packed GEMMs read that, and the low-rank corrections of the looped layers are added
//! to their output. The corrections were made for the unrotated input; their input side is rotated once at load instead.

use super::model::Pb;
use super::*;
use crate::gguf::packed::{LowRank, Packed, Rotation};
use crate::lora::{LoraSlot, KSPLIT, MAX_RANK};
use std::collections::HashMap;

mod experts;
pub(super) use experts::{defines as expert_defines, PackedExperts};

pub(super) const PACKED_KERNEL_NAMES: &[&str] = &["k_n2_rot", "k_n2_gemm4", "k_n2_gemm5", "k_n2_gemm_rg4", "k_n2_gemm_rg5"];
/// Up to this many rows the register-fed GEMM reads the weights once for the whole batch.
const RG_ROWS: usize = 32;

/// A rotation whose signs and mixing matrix are in the parameter buffer, at float offsets.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rot { sg: u32, q: u32, n: u32, block: u32 }

#[derive(Clone, Copy, Debug)]
struct Proj { rot: Rot, scale: u64, low_rank: Option<LoraSlot> }

/// The attention projections of a packed file, by the file offset of their payload.
#[derive(Default)]
pub(super) struct PackedProjections {
    by_payload: HashMap<u64, Proj>,
    /// `[k][32]` and `[rows][32]` f32 factors of every correction, in the layout of `lora.metal`
    low_rank: Vec<f32>,
    /// input rotations of every layer's experts: gate/up, down
    expert_inputs: Vec<[Rot; 2]>,
}

fn floats(g: &Gguf, off: u64, n: usize) -> Vec<f32> {
    g.at(off, n * 4).as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn halves(g: &Gguf, off: u64, n: usize) -> Vec<f32> {
    g.at(off, n * 2).as_chunks::<2>().0.iter().map(|&c| crate::blocks::f16_bits_to_f32(u16::from_le_bytes(c))).collect()
}

/// The rotation on the host, in f64: `y = (Q (x) H / sqrt(block)) (sg * x)`.
pub(super) fn rotate_row(row: &mut [f32], sg: &[f32], q: &[f32], block: usize) {
    let n = row.len() / block;
    assert!(sg.len() == row.len() && q.len() == n * n && block.is_power_of_two());
    let mut h: Vec<f64> = row.iter().zip(sg).map(|(&x, &s)| f64::from(x) * f64::from(s)).collect();
    for b in h.chunks_exact_mut(block) {
        let mut step = 1;
        while step < block {
            for i in (0..block).filter(|i| i & step == 0) {
                (b[i], b[i + step]) = (b[i] + b[i + step], b[i] - b[i + step]);
            }
            step *= 2;
        }
    }
    let norm = (block as f64).sqrt().recip();
    for (i, y) in row.iter_mut().enumerate() {
        let (c, at) = (i / block, i % block);
        *y = (norm * (0..n).map(|a| f64::from(q[c * n + a]) * h[a * block + at]).sum::<f64>()) as f32;
    }
}

impl PackedProjections {
    /// Reads the small side tables of every layer: rotations into `pb`, corrections into `low_rank`.
    pub(super) fn build(g: &Gguf, packed: &Packed, layers: &[Layer], pb: &mut Pb) -> PackedProjections {
        let mut p = PackedProjections::default();
        for (l, side) in layers.iter().zip(&packed.layers) {
            let attn = Self::rotation(g, side.attn_in, pb);
            let out = Self::rotation(g, side.o_in, pb);
            p.expert_inputs.push([side.gu_in, side.dn_in].map(|r| Self::rotation(g, r, pb)));
            for w in [&l.wq, &l.wgate, &l.wk, &l.wv, &l.wrel] {
                p.by_payload.insert(w.off, Proj { rot: attn, scale: w.gs, low_rank: None });
            }
            p.by_payload.insert(l.wo.off, Proj { rot: out, scale: l.wo.gs, low_rank: None });
            for (w, low, r) in [(&l.wq, side.q_low_rank, side.attn_in), (&l.wo, side.o_low_rank, side.o_in)] {
                if let Some(low) = low {
                    let slot = p.correction(g, low, r, w.k as usize, w.rows as usize);
                    p.by_payload.get_mut(&w.off).expect("inserted above").low_rank = Some(slot);
                }
            }
        }
        p
    }

    fn rotation(g: &Gguf, r: Rotation, pb: &mut Pb) -> Rot {
        let n = r.n as usize;
        Rot { sg: pb.raw(g.at(r.sg, n * r.block as usize * 4)) / 4, q: pb.raw(g.at(r.q, n * n * 4)) / 4, n: r.n, block: r.block }
    }

    fn correction(&mut self, g: &Gguf, low: LowRank, r: Rotation, k: usize, rows: usize) -> LoraSlot {
        let (n, block) = (r.n as usize, r.block as usize);
        let (sg, q) = (floats(g, r.sg, n * block), floats(g, r.q, n * n));
        let mut b = halves(g, low.b, MAX_RANK * k);
        b.chunks_exact_mut(k).for_each(|row| rotate_row(row, &sg, &q, block));
        let at_off = self.low_rank.len() as u32;
        self.low_rank.extend((0..k).flat_map(|c| (0..MAX_RANK).map(move |i| i * k + c)).map(|i| b[i]));
        let b_off = self.low_rank.len() as u32;
        self.low_rank.extend(halves(g, low.a, rows * MAX_RANK));
        LoraSlot { at_off, b_off, k: k as u32, nout: rows as u32 }
    }

    pub(super) fn low_rank_bytes(&self) -> &[u8] {
        // SAFETY: plain f32s viewed as bytes, for the copy into a GPU buffer.
        unsafe { std::slice::from_raw_parts(self.low_rank.as_ptr().cast(), self.low_rank.len() * 4) }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RotArgs {
    in_off: u32, out_off: u32,
    sg_off: u32, q_off: u32,
    n: u32, block: u32, t: u32, inverse: u32,
    stride_in: u32, stride_out: u32, in_half: u32, out_float: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PkSeg {
    pay_lo: u32, pay_hi: u32, sc_lo: u32, sc_hi: u32,
    bits: u32, nrows: u32, k: u32, tile_start: u32, xh_off: u32, out_off: u32, ldo: u32, hout: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PkGemmArgs { nseg: u32, t: u32, pad: [u32; 2], seg: [PkSeg; 10] }

/// The buffers and tables of an engine running a packed file.
pub(super) struct PackedRun {
    pub proj: PackedProjections,
    pub low_rank: Buf,
    /// `None` when a test borrowed the experts of a GGUF
    pub experts: Option<PackedExperts>,
}

pub(super) fn is_packed_projection(s: &HSeg) -> bool { matches!(s.wtype, T_PK_A4 | T_PK_A5) }

impl Engine {
    /// `gemm_h` / `gemm_h_dec` for a list holding packed projections. The plain segments keep their own kernels.
    pub(super) fn gemm_packed(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize, dec: bool) {
        let run = self.packed.as_ref().expect("a packed projection needs a packed model");
        let b = self.ba.get();
        if self.skip.get() & (1 << cls) != 0 { return; }
        let (packed, plain): (Vec<HSeg>, Vec<HSeg>) = segs.iter().copied().partition(is_packed_projection);

        // one rotation per distinct input
        let mut inputs: Vec<(u32, Rot, u32)> = Vec::new();
        let placed: Vec<(HSeg, Proj, u32)> = packed.into_iter().map(|s| {
            let p = run.proj.by_payload[&(u64::from(s.w_hi) << 32 | u64::from(s.w_lo))];
            let at = inputs.iter().position(|i| (i.0, i.1) == (s.xh_off, p.rot)).unwrap_or_else(|| {
                inputs.push((s.xh_off, p.rot, b.pk_x[inputs.len()]));
                inputs.len() - 1
            });
            (s, p, inputs[at].2)
        }).collect();
        for &(x, r, out) in &inputs {
            let k = r.n * r.block;
            let a = RotArgs {
                in_off: x, out_off: out, sg_off: r.sg, q_off: r.q, n: r.n, block: r.block, t: t as u32,
                stride_in: k, stride_out: k, in_half: 1, ..Default::default()
            };
            e.tag(cls);
            e.pso(&self.gpu.pso("k_n2_rot"));
            e.bytes(&a, 5);
            e.threadgroup_memory(k as usize * 4, 0);
            e.dispatch((t, 1, 1), k as usize / 16);
        }
        e.barrier();

        for (ty, rg, staged) in [(T_PK_A4, "k_n2_gemm_rg4", "k_n2_gemm4"), (T_PK_A5, "k_n2_gemm_rg5", "k_n2_gemm5")] {
            let mut a = PkGemmArgs { t: t as u32, ..Default::default() };
            let mut tiles = 0;
            for (s, p, x) in placed.iter().filter(|(s, _, _)| s.wtype == ty) {
                a.seg[a.nseg as usize] = PkSeg {
                    pay_lo: s.w_lo, pay_hi: s.w_hi, sc_lo: p.scale as u32, sc_hi: (p.scale >> 32) as u32,
                    bits: 4 + u32::from(ty == T_PK_A5), nrows: s.nrows, k: s.k, tile_start: tiles,
                    xh_off: *x, out_off: s.out_off, ldo: s.ldo, hout: s.hout,
                };
                a.nseg += 1;
                tiles += s.nrows.div_ceil(16);
            }
            if a.nseg == 0 { continue; }
            if t <= RG_ROWS {
                self.go_nb(e, cls, rg, &a, (tiles as usize, 1, 1), 32);
            } else {
                self.go_nb(e, cls, staged, &a, (t.div_ceil(64), tiles as usize, 1), 128);
            }
        }
        if plain.is_empty() { e.barrier(); } else { self.gemm_h_dec(e, cls, &plain, t, dec); }

        for (s, slot, x) in placed.iter().filter_map(|(s, p, x)| Some((s, p.low_rank?, x))) {
            let mut slots = [LoraSlot::default(); 4];
            slots[crate::lora::Proj::Q.index()] = slot;
            let job = LoraJob {
                proj: crate::lora::Proj::Q, x_off: *x, x_stride: s.k, x_half: true,
                y_off: s.out_off, y_stride: s.ldo, y_half: s.hout != 0, rows: t,
            };
            let plan = LoraPlan::new(&slots, 1.0, &[job]);
            assert!(plan.u_floats <= KSPLIT * b.cap * MAX_RANK, "low-rank scratch");
            e.buf(&run.low_rank, 0, 15);
            e.buf(&self.act.borrow(), b.pk_u as usize * 4, 16);
            self.go(e, cls, "k_lora_a", &plan.a, plan.grid_a(), 256);
            self.go(e, cls, "k_lora_b", &plan.b, plan.grid_b(), 256);
        }
    }

    /// Encodes `f`, which reads expert or vocabulary weights. In the test binary a packed model can borrow those from a
    /// GGUF (`PreparedModel::borrow_experts_and_vocabulary`), whose file is then bound for `f` alone.
    pub(super) fn on_big_weights(&self, e: &Enc, f: impl FnOnce()) {
        #[cfg(test)]
        if let Some((buf, _)) = &self.lender {
            e.buf(buf, 0, 0);
            f();
            e.buf(&self.w, 0, 0);
            return;
        }
        let _ = e;
        f();
    }
}

#[cfg(test)]
mod tests;
