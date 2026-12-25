//! Projections of a packed weight file (`gguf::packed`) on the tensor path.
//!
//! The layer code is the same for both file types: it hands `gemm_h` / `gemm_h_dec` its segments, and a segment whose
//! weight is packed is computed here. A packed matrix takes a rotated input, so each distinct input is rotated once into
//! arena scratch (`BArena::pk_x`) and the packed GEMMs read that. Some matrices of the looped layers also have a low-rank
//! correction `a @ b`: the rotation kernel computes `b`'s side, the GEMM adds `a`'s.

use super::model::Pb;
use super::*;
use crate::blocks::{f16_bits_to_f32, f32_to_f16_bits};
use crate::gguf::packed::{LowRank, Packed, Rotation};
use crate::n2_attn::{gemm_kernel, low_rank_down, N2GemmArgs, N2RotArgs, N2Seg};
use std::collections::HashMap;

mod experts;
mod vocab;
pub(super) use experts::PackedExperts;
pub(super) use vocab::Tokens;

/// The shaders a packed model adds after the engine's own, with what they take from the host.
pub(super) fn shaders() -> String {
    [
        experts::defines().as_str(), include_str!("../n2_attn.metal"), include_str!("../n2_trellis.metal"),
        include_str!("../n2_experts.metal"), include_str!("../n2_vocab.metal"),
    ].join("\n")
}

/// Kernels every packed model dispatches; the experts' are built with their words.
pub(super) fn kernel_names() -> impl Iterator<Item = &'static str> { ATTENTION_KERNELS.iter().chain(vocab::KERNEL_NAMES).copied() }

const ATTENTION_KERNELS: &[&str] = &[
    "k_n2_rot", "k_n2_gemm4", "k_n2_gemm5", "k_n2_gemm_rg4_16_3", "k_n2_gemm_rg4_32_3", "k_n2_gemm_rg4_16_6", "k_n2_gemm_rg4_32_6",
    "k_n2_gemm_rg5_16_3", "k_n2_gemm_rg5_32_3",
];
pub(super) const LOW_RANK: usize = 32;

/// A rotation whose signs and mixing matrix are in the parameter buffer, at float offsets.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rot { sg: u32, q: u32, n: u32, block: u32 }

/// `a`: file offset, f16 `[rows][32]`. `down`: float offset into the parameter buffer, f16 `[k][32]`, already rotated.
#[derive(Clone, Copy, Debug)]
struct Correction { a: u64, down: u32 }

#[derive(Clone, Copy, Debug)]
struct Proj { rot: Rot, scale: u64, low_rank: Option<Correction> }

/// The side tables of a packed file: its attention projections by the file offset of their payload, its vocabulary and
/// its experts.
pub(super) struct PackedProjections {
    by_payload: HashMap<u64, Proj>,
    vocab: vocab::Vocabulary,
    /// input rotations of every layer's experts: gate/up, down
    expert_inputs: Vec<[Rot; 2]>,
    /// set once the file is bound; `None` when a test borrowed the experts of a GGUF
    pub experts: Option<PackedExperts>,
}

impl PackedProjections {
    /// Reads the small side tables of every layer into `pb`.
    pub(super) fn build(g: &Gguf, packed: &Packed, layers: &[Layer], pb: &mut Pb) -> PackedProjections {
        let mut by_payload = HashMap::new();
        let mut expert_inputs = Vec::with_capacity(layers.len());
        for (l, side) in layers.iter().zip(&packed.layers) {
            let attn = rotation(g, side.attn_in, pb);
            let out = rotation(g, side.o_in, pb);
            expert_inputs.push([side.gu_in, side.dn_in].map(|r| rotation(g, r, pb)));
            let mut add = |w: &QW, rot, low_rank| {
                let was = by_payload.insert(w.off, Proj { rot, scale: w.gs, low_rank });
                assert!(was.is_none(), "two packed projections at {}", w.off);
            };
            for w in [&l.wgate, &l.wk, &l.wv, &l.wrel] { add(w, attn, None); }
            add(&l.wq, attn, side.q_low_rank.map(|low| correction(g, low, side.attn_in, pb)));
            add(&l.wo, out, side.o_low_rank.map(|low| correction(g, low, side.o_in, pb)));
        }
        PackedProjections { by_payload, vocab: vocab::Vocabulary::build(g, packed, pb), expert_inputs, experts: None }
    }
}

fn floats(g: &Gguf, off: u64, n: usize) -> Vec<f32> {
    g.at(off, n * 4).as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn rotation(g: &Gguf, r: Rotation, pb: &mut Pb) -> Rot {
    let n = r.n as usize;
    Rot { sg: pb.raw(g.at(r.sg, n * r.block as usize * 4)) / 4, q: pb.raw(g.at(r.q, n * n * 4)) / 4, n: r.n, block: r.block }
}

fn correction(g: &Gguf, low: LowRank, r: Rotation, pb: &mut Pb) -> Correction {
    let (n, block) = (r.n as usize, r.block as usize);
    let b: Vec<f32> = g.at(low.b, LOW_RANK * n * block * 2).as_chunks::<2>().0.iter()
        .map(|&c| f16_bits_to_f32(u16::from_le_bytes(c))).collect();
    let down = low_rank_down(&b, &floats(g, r.sg, n * block), &floats(g, r.q, n * n), block);
    let bytes: Vec<u8> = down.into_iter().flat_map(|x| f32_to_f16_bits(x).to_le_bytes()).collect();
    Correction { a: low.a, down: pb.raw(&bytes) / 4 }
}

pub(super) fn is_packed_projection(s: &HSeg) -> bool { crate::gguf::packed::is_packed(s.wtype) }

impl Engine {
    /// A packed model has kernels for the batched path only. A session on it uses a paged lane, which decodes there.
    pub fn batched_only(&self) -> bool { self.packed.is_some() }

    /// GPU memory of the experts' words, which a packed model holds beside its file.
    pub(super) fn packed_expert_bytes(&self) -> usize {
        self.packed.as_ref().and_then(|p| p.experts.as_ref()).map_or(0, PackedExperts::bytes)
    }

    /// `gemm_h` / `gemm_h_dec` for a list holding packed projections. The plain segments keep their own kernels.
    pub(super) fn gemm_packed(&self, e: &Enc, cls: u32, segs: &[HSeg], t: usize, dec: bool) {
        if segs[0].wtype == T_PK_VOCAB {
            assert_eq!(segs.len(), 1, "the head is dispatched alone");
            return self.head_packed(e, cls, &segs[0], t);
        }
        let proj = self.packed.as_ref().expect("a packed projection needs a packed model");
        if self.skip.get() & (1 << cls) != 0 { return; }
        let b = self.ba.get();
        let (packed, plain): (Vec<HSeg>, Vec<HSeg>) = segs.iter().copied().partition(is_packed_projection);

        // One rotation per distinct input. A correction's inner row depends on the matrix as well as the input; a list
        // holds at most one corrected matrix (q or o), so one scratch region does.
        let mut rots: Vec<N2RotArgs> = Vec::new();
        let mut lists: [Vec<N2Seg>; 2] = Default::default();
        for s in &packed {
            let p = proj.by_payload[&(u64::from(s.w_hi) << 32 | u64::from(s.w_lo))];
            let k = p.rot.n * p.rot.block;
            debug_assert_eq!(k, s.k);
            let i = rots.iter().position(|r| (r.in_off, r.sg_off) == (s.xh_off, p.rot.sg)).unwrap_or_else(|| {
                rots.push(N2RotArgs {
                    in_off: s.xh_off, out_off: b.pk_x[rots.len()], sg_off: p.rot.sg, q_off: p.rot.q,
                    n: p.rot.n, block: p.rot.block, t: t as u32, stride_in: k, stride_out: k, in_half: 1,
                    ..Default::default()
                });
                rots.len() - 1
            });
            let (mut rank, mut a) = (0, 0);
            if let Some(c) = p.low_rank {
                assert!(rots.iter().all(|r| r.rank == 0), "one corrected projection a dispatch");
                (rank, a) = (LOW_RANK as u32, c.a);
                (rots[i].rank, rots[i].b_off, rots[i].g_off) = (rank, c.down, b.pk_g);
            }
            let five = s.wtype == T_PK_A5;
            lists[usize::from(five)].push(N2Seg {
                pay_lo: s.w_lo, pay_hi: s.w_hi, sc_lo: p.scale as u32, sc_hi: (p.scale >> 32) as u32,
                bits: 4 + u32::from(five), nrows: s.nrows, k, tile_start: 0,
                xh_off: rots[i].out_off, out_off: s.out_off, ldo: s.ldo, hout: s.hout,
                a_lo: a as u32, a_hi: (a >> 32) as u32, g_off: b.pk_g, rank,
            });
        }
        for r in &rots {
            self.go_nb(e, cls, "k_n2_rot", r, (t, 1, 1), (r.n * r.block / 16) as usize);
        }
        e.barrier();
        for list in lists.iter().filter(|l| !l.is_empty()) {
            let (args, tiles) = N2GemmArgs::new(t as u32, list);
            let (kernel, grid, threads) = gemm_kernel(&args, tiles);
            self.go_nb(e, cls, kernel, &args, grid, threads);
        }
        if plain.is_empty() { e.barrier(); } else { self.gemm_h_dec(e, cls, &plain, t, dec); }
    }

    /// Encodes `f`, which reads `w`. In the test binary a packed model can borrow big matrices from a GGUF
    /// (`PreparedModel::borrow`), whose file is then bound for `f` alone.
    pub(super) fn on_weights_of(&self, e: &Enc, w: &QW, f: impl FnOnce()) {
        #[cfg(test)]
        if let Some((buf, _)) = self.lender.as_ref().filter(|_| !crate::gguf::packed::is_packed(w.ty)) {
            e.buf(buf, 0, 0);
            f();
            e.buf(&self.w, 0, 0);
            return;
        }
        let _ = (e, w);
        f();
    }
}

#[cfg(test)]
mod tests;
