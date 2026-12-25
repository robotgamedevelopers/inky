//! The packed vocabulary: the tiered output head and the embedding (`n2_vocab.metal`).
//!
//! `gemm_h` hands a head segment here, and the layer code asks [`Engine::embed_packed`] before its own embedding kernel.
//! The head takes a rotated input like every packed matrix; its raw rows are rotated once at load so one input serves
//! all tiers. Logits come out in token order.

use super::*;
use crate::gguf::packed::VOCAB;
use crate::n2_attn::rotate;

/// The head's tiers: first stored row and rows, for t1 (4 bit), t2 (3 bit) and t3 (trellis). The raw rows follow.
const TIERS: [(u32, u32); 3] = [(0, 32_768), (32_768, 65_536), (98_304, 101_696)];
const RAW: (u32, u32) = (200_000, 58);
/// Rows of one threadgroup's tile.
const TILE: u32 = 32;
/// Metal index of the codeword table; every lower index belongs to the layer kernels.
const TABLE_INDEX: usize = 17;

pub(super) const KERNEL_NAMES: &[&str] = &[
    "k_n2_head_t1_8_0", "k_n2_head_t2_8_0", "k_n2_head_t3_8_0", "k_n2_head_t1_16_0", "k_n2_head_t2_16_0", "k_n2_head_t3_16_0",
    "k_n2_head_t1_24_0", "k_n2_head_t2_24_0", "k_n2_head_t3_24_0", "k_n2_head_t1_32_0", "k_n2_head_t2_32_0", "k_n2_head_t3_32_0",
    "k_n2_head_raw", "k_n2_embed",
];

/// `N2HeadArgs`. `tok_off` counts u32 in the parameter buffer; for the raw rows `sc_lo` is their float offset there.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct HeadArgs {
    pay_lo: u32, pay_hi: u32, sc_lo: u32, sc_hi: u32,
    row0: u32, tok_off: u32, xh_off: u32, out_off: u32,
    t: u32, ldo: u32, pad: [u32; 2],
}

/// `N2EmbedArgs`. The first nine are byte offsets into the weight file.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EmbedPackedArgs {
    tier: u64, row: u64, q4: u64, q4_scale: u64, q3: u64, q3_scale: u64, tail: u64, tail_scale: u64, raw: u64,
    sg_off: u32, q_off: u32, norm_off: u32, out0: u32, out1: u32, stride: u32, tok_off: u32, from_a: u32,
    eps: f32, pad: u32,
}

/// Where an embedding dispatch finds its tokens.
#[derive(Clone, Copy)]
pub(in crate::engine) enum Tokens {
    /// consecutive entries of the bound token buffer, from this index
    Buffer(u32),
    /// `DecodeSpanDesc::tok_id` of the descriptors at this arena float offset
    Descriptors(u32),
}

/// Offsets into the parameter buffer: `table` in bytes, the others in 4-byte words.
pub(super) struct Vocabulary { row_tok: u32, raw: u32, table: u32, head: Rot, embed: Rot }

/// The codeword table with the rotation folded in: entry `r * 1024 + i` is table row `i` rotated by `r`.
fn folded_table(lut: &[u8]) -> Vec<u8> {
    assert_eq!(lut.len(), 4096, "the codeword table has 1024 rows of 4 bytes");
    assert!(!lut.contains(&0x80), "the kernels negate table bytes in place, and -128 has no negative");
    (0..4).flat_map(|r| (0..1024).flat_map(move |i| (0..4).map(move |j| lut[i * 4 + (j + r) % 4]))).collect()
}

/// Stored row to token, from the file's token to stored row. The kernels write a logit wherever this says.
fn tokens_by_row(inv_perm: &[u32]) -> Vec<u32> {
    let mut tok = vec![u32::MAX; inv_perm.len()];
    for (t, &r) in inv_perm.iter().enumerate() {
        assert!(std::mem::replace(&mut tok[r as usize], t as u32) == u32::MAX, "two tokens share head row {r}");
    }
    tok
}

/// Token rows of the tensor multiply for a step of `t`: a tile costs all of them whatever `t` is, and more tokens than
/// that repeat the unpack, so the cheapest is the smallest that needs the fewest passes.
fn token_rows(t: usize) -> usize {
    [8, 16, 24, 32].into_iter().min_by_key(|&n| (t.div_ceil(n), n)).expect("a shape")
}

impl Vocabulary {
    pub(super) fn build(g: &Gguf, packed: &Packed, pb: &mut Pb) -> Vocabulary {
        let words = |v: Vec<u32>| v.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<u8>>();
        let inv: Vec<u32> = g.at(packed.head.inv_perm, VOCAB * 4).as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let r = packed.head.rot;
        let (n, block) = (r.n as usize, r.block as usize);
        let (sg, q) = (floats(g, r.sg, n * block), floats(g, r.q, n * n));
        let raw: Vec<u8> = g.at(packed.head.t0, RAW.1 as usize * E * 2).as_chunks::<{ E * 2 }>().0.iter().flat_map(|row| {
            let row: Vec<f32> = row.as_chunks::<2>().0.iter().map(|&c| f16_bits_to_f32(u16::from_le_bytes(c))).collect();
            rotate(&row, &sg, &q, block)
        }).flat_map(f32::to_le_bytes).collect();
        Vocabulary {
            row_tok: pb.raw(&words(tokens_by_row(&inv))) / 4,
            raw: pb.raw(&raw) / 4,
            table: pb.raw(&folded_table(g.at(packed.vocab_codebook.lut, 4096))),
            head: rotation(g, packed.head.rot, pb),
            embed: rotation(g, packed.embed.rot, pb),
        }
    }
}

impl Engine {
    /// The packed output head over `t` half rows; a barrier after, as `gemm_h`.
    pub(super) fn head_packed(&self, e: &Enc, cls: u32, s: &HSeg, t: usize) {
        if self.skip.get() & (1 << cls) != 0 { return; }
        let v = &self.packed.as_ref().expect("a packed head needs a packed model").vocab;
        let h = &self.g.packed.as_ref().expect("a packed head needs a packed file").head;
        assert_eq!((s.k as usize, s.hout), (E, 0), "the packed head writes float logits from {E} channels");
        let xh_off = self.ba.get().pk_x[1];
        let rot = N2RotArgs {
            in_off: s.xh_off, out_off: xh_off, sg_off: v.head.sg, q_off: v.head.q, n: v.head.n, block: v.head.block,
            t: t as u32, stride_in: E as u32, stride_out: E as u32, in_half: 1, ..Default::default()
        };
        self.go(e, cls, "k_n2_rot", &rot, (t, 1, 1), E / 16);
        e.buf(&self.pb, v.table as usize, TABLE_INDEX);
        let base = HeadArgs { tok_off: v.row_tok, xh_off, out_off: s.out_off, t: t as u32, ldo: s.ldo, ..Default::default() };
        let n = token_rows(t);
        for (i, ((row0, rows), (pay, scale))) in TIERS.into_iter().zip([(h.t1, h.t1_scale), (h.t2, h.t2_scale), (h.t3, h.t3_scale)]).enumerate() {
            let a = HeadArgs {
                pay_lo: pay as u32, pay_hi: (pay >> 32) as u32, sc_lo: scale as u32, sc_hi: (scale >> 32) as u32, row0, ..base
            };
            self.go_nb(e, cls, &format!("k_n2_head_t{}_{n}_0", i + 1), &a, ((rows / TILE) as usize, 1, 1), TILE as usize);
        }
        self.go(e, cls, "k_n2_head_raw", &HeadArgs { sc_lo: v.raw, row0: RAW.0, ..base }, (RAW.1 as usize, t, 1), 32);
    }

    /// Embeds `n` tokens to `out` from the packed table, without a barrier. False, with nothing encoded, when this
    /// model's embedding is not packed.
    pub(in crate::engine) fn embed_packed(&self, e: &Enc, tokens: Tokens, out: u32, n: usize) -> bool {
        if self.tok_embd.ty != T_PK_VOCAB { return false; }
        if self.skip.get() & (1 << C_EMBED) != 0 { return true; }
        let v = &self.packed.as_ref().expect("a packed embedding needs a packed model").vocab;
        let m = &self.g.packed.as_ref().expect("a packed embedding needs a packed file").embed;
        let words = (std::mem::size_of::<DecodeSpanDesc>() / 4) as u32;
        let (tok_off, stride, from_a) = match tokens { Tokens::Buffer(i) => (i, 1, 0), Tokens::Descriptors(o) => (o, words, 1) };
        let a = EmbedPackedArgs {
            tier: m.tier_of_tok, row: m.row_of_tok, q4: m.q4, q4_scale: m.q4_scale, q3: m.q3, q3_scale: m.q3_scale,
            tail: m.tail, tail_scale: m.tail_scale, raw: m.raw,
            sg_off: v.embed.sg, q_off: v.embed.q, norm_off: self.tok_norm / 4, out0: out, out1: out, stride, tok_off, from_a,
            eps: self.eps, pad: 0,
        };
        e.buf(&self.pb, v.table as usize, TABLE_INDEX);
        self.go_nb(e, C_EMBED, "k_n2_embed", &a, (n, 1, 1), E / 16);
        true
    }
}

#[cfg(test)]
mod tests;
