//! Reader for packed `FV51MAC1` weight files: Inkling 2 Mini compressed to about 4.8 GB.
//!
//! [`super::Gguf::open`] picks this reader by the file's first eight bytes. The file is mapped once and never copied.
//! It presents itself to the engine as an ordinary model: tensors under their GGUF names, metadata under its GGUF
//! keys. Vectors and small matrices are plain floats. Expert, attention and vocabulary tensors carry one of the
//! `T_PK_*` types, whose bytes only the packed kernels can read, with their side tables in [`Packed`].
//!
//! Layout: magic, `u64` header length, a JSON header, then tensor data at the absolute offsets the header names.
//! The tokenizer is not in the file. `tokenizer.json` is read from the same directory.

use super::{invalid_model, Tensor, Value, T_F16, T_F32};
use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::Arc;

pub const MAGIC: &[u8; 8] = b"FV51MAC1";
const FORMAT: &str = "fermion_v51_mac_v1";
/// Tensor data starts on this boundary; the kernels bind side tables at 64-byte offsets.
const ALIGN: usize = 64;

/// Scalar codes, 4 bits a weight, in tiles of 32 rows by 128 columns, one f16 scale per tile row.
pub const T_PK_A4: u32 = 300;
/// Scalar codes, 5 bits a weight, same tiles, one f16 scale per 64 columns of a tile row.
pub const T_PK_A5: u32 = 301;
/// Trellis-coded experts at 1 to 2 bits a weight; the rate and offset of each expert are in [`PackedLayer::experts`].
pub const T_PK_TRELLIS: u32 = 302;
/// Vocabulary matrix split into tiers by token frequency; see [`PackedEmbed`] and [`PackedHead`].
pub const T_PK_VOCAB: u32 = 303;

pub fn is_packed(ty: u32) -> bool { (T_PK_A4..=T_PK_VOCAB).contains(&ty) }

const E: usize = 2304;
const FF: usize = 1152;
const NEXP: usize = 128;
const LAYERS: usize = 24;
const LOOP: std::ops::Range<usize> = 6..18;
const O_IN: usize = 3072;
const KV: usize = 1024;
const REL: usize = 384;
/// Rows of the embedding and the head. A GGUF pads both to 201,024; this file holds the real tokens only.
pub const VOCAB: usize = 200_058;
/// Factor on every trellis-coded weight beside its row scale. The file does not state it: with 1 the decoded weights are
/// about a ninth too large, and with 8/9 the model's choices agree with its makers' own outputs.
pub const TRELLIS_GAIN: f32 = 8.0 / 9.0;

/// Input rotation: signs, then an orthonormal Hadamard over each of `n` blocks of `block`, then `q` (`n` x `n`, row
/// major) across blocks. Both are f32 at absolute file offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rotation { pub sg: u64, pub q: u64, pub n: u32, pub block: u32 }

/// Low-rank correction `a @ b` (f16, rank 32), applied to the UNROTATED input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LowRank { pub a: u64, pub b: u64 }

/// One expert's two payloads: bits per group of four weights (4 to 8) and absolute file offsets.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PackedExpert { pub gu_rate: u32, pub dn_rate: u32, pub gu: u64, pub dn: u64 }

#[derive(Clone, Debug)]
pub struct PackedLayer {
    /// input of q, k, v, output gate and relative position
    pub attn_in: Rotation,
    pub o_in: Rotation,
    pub gu_in: Rotation,
    pub dn_in: Rotation,
    pub q_low_rank: Option<LowRank>,
    pub o_low_rank: Option<LowRank>,
    /// `[NEXP][4]` u32 table as stored: gu rate, dn rate, and offsets relative to `gu_pay` and `dn_pay`
    pub meta: u64,
    pub gu_pay: u64,
    pub dn_pay: u64,
    /// f16 `[NEXP][E]`: one scale per output row
    pub gu_scale: u64,
    pub dn_scale: u64,
    pub experts: Vec<PackedExpert>,
}

/// Token embedding tiers: 0 = 4 bit, 1 = 3 bit, 2 = trellis, 3 = raw f32 (stored unrotated).
#[derive(Clone, Debug)]
pub struct PackedEmbed {
    pub rot: Rotation,
    pub tier_of_tok: u64, pub row_of_tok: u64,
    pub q4: u64, pub q4_scale: u64, pub q3: u64, pub q3_scale: u64,
    pub tail: u64, pub tail_scale: u64, pub raw: u64,
}

/// Output head tiers t0 (raw f16) to t3 (trellis). `inv_perm` maps a token to its row in tier order.
#[derive(Clone, Debug)]
pub struct PackedHead {
    pub rot: Rotation,
    pub t0: u64, pub t1: u64, pub t1_scale: u64, pub t2: u64, pub t2_scale: u64, pub t3: u64, pub t3_scale: u64,
    pub inv_perm: u64,
}

/// `lut`: i8 `[1024][4]`. `codebook`: f16 `[16384][4]`.
#[derive(Clone, Copy, Debug)]
pub struct Codebook { pub lut: u64, pub codebook: u64 }

/// Absolute file offsets of everything the packed kernels bind beyond the tensors themselves.
#[derive(Clone, Debug)]
pub struct Packed {
    pub layers: Vec<PackedLayer>,
    pub embed: PackedEmbed,
    pub head: PackedHead,
    pub expert_codebook: Codebook,
    pub vocab_codebook: Codebook,
}

#[derive(Clone, Debug)]
struct Entry { off: usize, nbytes: usize, dtype: String, shape: Vec<usize> }

/// The header's tensor table. Every lookup marks the entry used, so an entry nobody asked for is refused at the end.
struct Table { entries: HashMap<String, Entry>, used: std::cell::RefCell<HashSet<String>> }

fn dtype_size(name: &str, dtype: &str) -> io::Result<usize> {
    Ok(match dtype {
        "|u1" | "|i1" => 1,
        "<f2" => 2,
        "<f4" | "<u4" => 4,
        _ => return Err(invalid_model(format_args!("packed tensor {name} has unsupported dtype {dtype}"))),
    })
}

fn json_size(v: &serde_json::Value, what: impl std::fmt::Display) -> io::Result<usize> {
    v.as_u64().and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid_model(format_args!("packed {what} must be a nonnegative integer")))
}

impl Table {
    fn parse(header: &serde_json::Value, data_from: usize, file_len: usize) -> io::Result<Table> {
        let list = header["entries"].as_array().ok_or_else(|| invalid_model("packed header has no entries list"))?;
        let mut entries = HashMap::with_capacity(list.len());
        let mut spans = Vec::with_capacity(list.len());
        for e in list {
            let name = e["name"].as_str().filter(|n| !n.is_empty())
                .ok_or_else(|| invalid_model("packed header has an entry without a name"))?;
            let dtype = e["dtype"].as_str()
                .ok_or_else(|| invalid_model(format_args!("packed tensor {name} has no dtype")))?;
            let shape = e["shape"].as_array()
                .ok_or_else(|| invalid_model(format_args!("packed tensor {name} has no shape")))?
                .iter().map(|d| json_size(d, format_args!("tensor {name} dimension"))).collect::<io::Result<Vec<_>>>()?;
            let off = json_size(&e["offset"], format_args!("tensor {name} offset"))?;
            let nbytes = json_size(&e["nbytes"], format_args!("tensor {name} size"))?;
            let want = shape.iter().try_fold(dtype_size(name, dtype)?, |n, &d| n.checked_mul(d));
            if shape.is_empty() || nbytes == 0 || want != Some(nbytes) {
                return Err(invalid_model(format_args!(
                    "packed tensor {name} declares {nbytes} bytes, which does not match {dtype} {shape:?}")));
            }
            if !off.is_multiple_of(ALIGN) {
                return Err(invalid_model(format_args!("packed tensor {name} has an unaligned offset")));
            }
            if off < data_from {
                return Err(invalid_model(format_args!("packed tensor {name} overlaps the header")));
            }
            let end = off.checked_add(nbytes).filter(|&end| end <= file_len)
                .ok_or_else(|| invalid_model(format_args!("packed tensor {name} extends beyond the file")))?;
            spans.push((off, end, name));
            if entries.insert(name.to_owned(), Entry { off, nbytes, dtype: dtype.to_owned(), shape }).is_some() {
                return Err(invalid_model(format_args!("duplicate packed tensor {name}")));
            }
        }
        spans.sort_unstable();
        if let Some(w) = spans.windows(2).find(|w| w[0].1 > w[1].0) {
            return Err(invalid_model(format_args!("packed tensors {} and {} overlap", w[0].2, w[1].2)));
        }
        Ok(Table { entries, used: Default::default() })
    }

    fn opt(&self, name: &str, dtype: &str, shape: &[usize]) -> io::Result<Option<&Entry>> {
        let Some(e) = self.entries.get(name) else { return Ok(None) };
        if e.dtype != dtype || e.shape != shape {
            return Err(invalid_model(format_args!(
                "packed tensor {name} is {} {:?}; expected {dtype} {shape:?}", e.dtype, e.shape)));
        }
        self.used.borrow_mut().insert(name.to_owned());
        Ok(Some(e))
    }

    fn get(&self, name: &str, dtype: &str, shape: &[usize]) -> io::Result<&Entry> {
        self.opt(name, dtype, shape)?.ok_or_else(|| invalid_model(format_args!("missing packed tensor {name}")))
    }

    /// Absolute offset of a tensor the kernels bind directly.
    fn at(&self, name: &str, dtype: &str, shape: &[usize]) -> io::Result<u64> {
        Ok(self.get(name, dtype, shape)?.off as u64)
    }

    fn rotation(&self, prefix: &str, which: &str, n: usize, block: usize) -> io::Result<Rotation> {
        Ok(Rotation {
            sg: self.at(&format!("{prefix}.sg{which}"), "<f4", &[n * block])?,
            q: self.at(&format!("{prefix}.Q{which}"), "<f4", &[n, n])?,
            n: n as u32,
            block: block as u32,
        })
    }

    fn all_used(&self) -> io::Result<()> {
        let used = self.used.borrow();
        match self.entries.keys().filter(|n| !used.contains(*n)).min() {
            Some(n) => Err(invalid_model(format_args!("unexpected packed tensor {n}"))),
            None => Ok(()),
        }
    }
}

type Tensors = HashMap<String, Tensor>;

fn mapped(ne: Vec<usize>, ty: u32, e: &Entry, row_bytes: usize) -> Tensor {
    Tensor { ne, ty, file_off: e.off, row_bytes, nbytes: e.nbytes, data: None }
}

fn owned_f32(ne: Vec<usize>, vals: impl Iterator<Item = [u8; 4]>) -> Tensor {
    let data: Vec<u8> = vals.flatten().collect();
    let row_bytes = ne[0] * 4;
    Tensor { ne, ty: T_F32, file_off: usize::MAX, row_bytes, nbytes: data.len(), data: Some(Arc::new(data)) }
}

/// Builds the engine's tensor table. `read` returns an entry's bytes; only small tables are read.
struct Builder<'a, R> { t: &'a Table, read: R, out: Tensors }

impl<'a, 'b, R: Fn(&Entry) -> &'b [u8]> Builder<'a, R> {
    fn put(&mut self, name: String, t: Tensor) { self.out.insert(name, t); }

    /// A plain float tensor, mapped as it is. `stored` is the file's shape and `ne` the engine's, fastest axis first.
    fn plain(&mut self, name: String, from: &str, dtype: &str, stored: &[usize], ne: &[usize]) -> io::Result<()> {
        let e = self.t.get(from, dtype, stored)?;
        debug_assert_eq!(stored.iter().product::<usize>(), ne.iter().product::<usize>());
        let (ty, size) = if dtype == "<f2" { (T_F16, 2) } else { (T_F32, 4) };
        self.put(name, mapped(ne.to_vec(), ty, e, ne[0] * size));
        Ok(())
    }

    /// A small f32 matrix stored `[rows][cols]` that the engine wants as `[cols][rows]`, `flip` with its rows reversed.
    fn transposed(&mut self, name: String, from: &str, rows: usize, cols: usize, flip: bool) -> io::Result<()> {
        let cells = (self.read)(self.t.get(from, "<f4", &[rows, cols])?).as_chunks::<4>().0;
        let t = owned_f32(vec![rows, cols], (0..cols).flat_map(|c| {
            (0..rows).map(move |r| cells[if flip { rows - 1 - r } else { r } * cols + c])
        }));
        self.put(name, t);
        Ok(())
    }

    fn attention(&mut self, l: usize, name: &str, from: &str, k: usize, rows: usize, bits: usize) -> io::Result<()> {
        let nbytes = k * rows * bits / 8;
        let e = self.t.get(&format!("L{l:02}.attn.{from}.pay"), "|u1", &[nbytes])?;
        let per_scale = if bits == 5 { 64 } else { 128 };
        let nscale = k * rows / per_scale;
        let sc = self.t.get(&format!("L{l:02}.attn.{from}.sc"), "<f2", &[nscale])?;
        let ty = if bits == 5 { T_PK_A5 } else { T_PK_A4 };
        self.put(format!("blk.{l}.{name}.pkscale"), mapped(vec![nscale], T_F16, sc, nscale * 2));
        self.put(format!("blk.{l}.{name}.weight"), mapped(vec![k, rows], ty, e, k * bits / 8));
        Ok(())
    }

    fn low_rank(&self, l: usize, from: &str, rows: usize, cols: usize) -> io::Result<Option<LowRank>> {
        if !LOOP.contains(&l) { return Ok(None); }
        Ok(Some(LowRank {
            a: self.t.at(&format!("L{l:02}.attn.{from}.eora_A"), "<f2", &[rows, 32])?,
            b: self.t.at(&format!("L{l:02}.attn.{from}.eora_B"), "<f2", &[32, cols])?,
        }))
    }

    fn experts(&mut self, l: usize) -> io::Result<PackedLayer> {
        let t = self.t;
        let p = format!("L{l:02}");
        let meta = t.get(&format!("{p}.moe.meta"), "<u4", &[NEXP, 4])?;
        let words: Vec<u32> = (self.read)(meta).as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b)).collect();
        // The two payload lengths follow from the rates, so the table is checked before the payloads are looked up.
        let mut size = [0usize; 2];
        let mut experts = Vec::with_capacity(NEXP);
        for (x, w) in words.as_chunks::<4>().0.iter().enumerate() {
            for (side, groups) in [E * 2 * FF / 4, FF * E / 4].into_iter().enumerate() {
                let rate = w[side];
                if !(4..=8).contains(&rate) {
                    return Err(invalid_model(format_args!("packed expert {l}.{x} has rate {rate}, expected 4 to 8")));
                }
                if w[2 + side] as usize != size[side] {
                    return Err(invalid_model(format_args!(
                        "packed expert {l}.{x} starts at {}, expected {}", w[2 + side], size[side])));
                }
                size[side] += groups * rate as usize / 8;
            }
            experts.push(PackedExpert { gu_rate: w[0], dn_rate: w[1], gu: u64::from(w[2]), dn: u64::from(w[3]) });
        }
        let gu = t.get(&format!("{p}.moe.gu_pay"), "|u1", &[size[0]])?;
        let dn = t.get(&format!("{p}.moe.dn_pay"), "|u1", &[size[1]])?;
        for x in &mut experts {
            x.gu += gu.off as u64;
            x.dn += dn.off as u64;
        }
        let gu_al = t.get(&format!("{p}.moe.gu_al"), "<f2", &[NEXP, 2 * FF])?;
        let dn_al = t.get(&format!("{p}.moe.dn_al"), "<f2", &[NEXP, E])?;
        for (name, pay, al, k, rows) in
            [("ffn_gate_up_exps", gu, gu_al, E, 2 * FF), ("ffn_down_exps", dn, dn_al, FF, E)]
        {
            self.out.insert(format!("blk.{l}.{name}.pkscale"), mapped(vec![rows * NEXP], T_F16, al, rows * 2));
            self.out.insert(format!("blk.{l}.{name}.weight"), mapped(vec![k, rows, NEXP], T_PK_TRELLIS, pay, 0));
        }
        Ok(PackedLayer {
            attn_in: rotation(t, &p, "attn_in", 9, 256)?,
            o_in: rotation(t, &p, "o_in", 3, 1024)?,
            gu_in: rotation(t, &p, "gu", 9, 256)?,
            dn_in: rotation(t, &p, "dn", 9, 128)?,
            q_low_rank: self.low_rank(l, "q", O_IN, E)?,
            o_low_rank: self.low_rank(l, "o", E, O_IN)?,
            meta: meta.off as u64,
            gu_pay: gu.off as u64,
            dn_pay: dn.off as u64,
            gu_scale: gu_al.off as u64,
            dn_scale: dn_al.off as u64,
            experts,
        })
    }

    fn layer(&mut self, l: usize) -> io::Result<PackedLayer> {
        let swa = !(l + 1).is_multiple_of(6);
        let kv_bits = if LOOP.contains(&l) { 5 } else { 4 };
        for (name, from, k, rows, bits) in [
            ("attn_q", "q", E, O_IN, 4), ("attn_gate", "og", E, O_IN, 4), ("attn_k", "k", E, KV, kv_bits),
            ("attn_v", "v", E, KV, kv_bits), ("attn_output", "o", O_IN, E, 4), ("attn_rel", "rel", E, REL, 4),
        ] {
            self.attention(l, name, from, k, rows, bits)?;
        }
        let s = |x: &str| format!("side.layers.{l}.{x}");
        let b = |x: &str| format!("blk.{l}.{x}");
        let vector = &[E][..];
        let conv = &[E, 1, 4][..];
        for (name, from, stored, ne) in [
            ("ffn_res_query.weight", "mlp_input.query", vector, vector),
            ("ffn_norm.weight", "post_attention_layernorm.weight", vector, vector),
            ("attn_post_conv.weight", "post_attention_convolution.conv1d.weight", conv, &[4, E][..]),
            ("ffn_post_conv.weight", "post_mlp_convolution.conv1d.weight", conv, &[4, E][..]),
            ("attn_q_clip.weight", "self_attn.q_proj.norm.scale", &[24, 128][..], &[128, 24][..]),
            ("attn_rel_clip.weight", "self_attn.relative_position_bias.norm.scale", &[24, 16][..], &[16, 24][..]),
            ("attn_sink_proj.weight", "self_attn.sink_proj.weight", &[24, E][..], &[E, 24][..]),
        ] {
            self.plain(b(name), &s(from), "<f4", stored, ne)?;
        }
        self.plain(b("ffn_gate_inp.weight"), &s("mlp.gate.weight"), "<f2", &[NEXP, E], &[E, NEXP])?;
        self.transposed(b("attn_rel_bias.weight"), &s("self_attn.relative_position_bias.proj"), 16, 1024, false)?;
        if swa {
            self.plain(b("attn_norm.weight"), &s("input_layernorm.weight"), "<f4", vector, vector)?;
            if l != 0 {
                self.plain(b("attn_res_query.weight"), &s("attention_input.query"), "<f4", vector, vector)?;
            }
            for c in ["k", "v"] {
                let from = s(&format!("self_attn.{c}_proj.sconv.conv1d.weight"));
                self.plain(b(&format!("attn_{c}_conv.weight")), &from, "<f4", &[KV, 1, 4], &[4, KV])?;
            }
        } else {
            self.plain(b("attn_res_query.weight"), &s("attention_input.query"), "<f4", &[3, E], &[E, 3])?;
            for c in ["q", "k", "v"] {
                let from = s(&format!("{c}_input_layernorm.weight"));
                self.plain(b(&format!("attn_{c}_inp_norm.weight")), &from, "<f4", vector, vector)?;
            }
            for c in ["k", "v"] {
                let from = s(&format!("self_attn.{c}_proj.sconv.static_weight"));
                // stored newest tap first; the engine's convolution runs oldest first
                self.transposed(b(&format!("attn_{c}_conv.weight")), &from, 4, KV, true)?;
                let from = s(&format!("self_attn.{c}_proj.sconv.weight_proj.weight"));
                self.plain(b(&format!("attn_{c}_conv_proj.weight")), &from, "<f4", &[32, E], &[E, 32])?;
            }
        }
        if LOOP.contains(&l) {
            for (c, from) in [("q", "q"), ("k", "k"), ("v", "v"), ("ffn", "mlp")] {
                let g = |x: &str| s(&format!("{from}_message_gate.{x}.weight"));
                self.plain(b(&format!("loop_{c}_ctrl_down.weight")), &g("down_proj"), "<f2", &[64, 2 * E], &[2 * E, 64])?;
                self.plain(b(&format!("loop_{c}_ctrl_gain.weight")), &g("message_gate_proj"), "<f2", &[E, 64], &[64, E])?;
                self.plain(b(&format!("loop_{c}_ctrl_forget.weight")), &g("forget_gate_proj"), "<f2", &[E, 64], &[64, E])?;
            }
        }
        self.experts(l)
    }

    /// Tensors the file keeps as one block for all layers: a slice of `n` f32 at row `i`.
    fn slice(&mut self, name: String, e: &Entry, i: usize, ne: Vec<usize>) {
        let nbytes = ne.iter().product::<usize>() * 4;
        let row_bytes = ne[0] * 4;
        self.put(name, Tensor { ne, ty: T_F32, file_off: e.off + i * nbytes, row_bytes, nbytes, data: None });
    }
}

/// The kernels index with these tables unchecked: every token's tier and row must exist, and the head's row order must
/// be a permutation.
fn check_vocabulary(tier: &[u8], row: &[u8], inv_perm: &[u8]) -> io::Result<()> {
    const ROWS: [u32; 4] = [16384, 32768, 150_848, 58];
    let word = |&b: &[u8; 4]| u32::from_le_bytes(b);
    for (tok, (&t, r)) in tier.iter().zip(row.as_chunks::<4>().0.iter().map(word)).enumerate() {
        match ROWS.get(usize::from(t)) {
            None => return Err(invalid_model(format_args!("packed embedding: token {tok} is in tier {t}, expected 0 to 3"))),
            Some(&n) if r >= n => {
                return Err(invalid_model(format_args!("packed embedding: token {tok} is row {r} of tier {t}, which has {n}")))
            }
            _ => {}
        }
    }
    let mut taken = vec![false; VOCAB];
    for (tok, r) in inv_perm.as_chunks::<4>().0.iter().map(word).enumerate() {
        match taken.get_mut(r as usize) {
            Some(seen) if !*seen => *seen = true,
            _ => return Err(invalid_model(format_args!("packed head: row {r} of token {tok} is out of range or used twice"))),
        }
    }
    Ok(())
}

fn rotation(t: &Table, prefix: &str, which: &str, n: usize, block: usize) -> io::Result<Rotation> {
    t.rotation(prefix, &format!(".{which}"), n, block)
}

fn bind<'b>(t: &Table, read: impl Fn(&Entry) -> &'b [u8]) -> io::Result<(Tensors, Packed)> {
    let mut b = Builder { t, read, out: HashMap::new() };
    let layers = (0..LAYERS).map(|l| b.layer(l)).collect::<io::Result<Vec<_>>>()?;
    let bias = t.get("router_bias", "<f4", &[LAYERS, NEXP])?;
    for l in 0..LAYERS {
        b.slice(format!("blk.{l}.exp_probs_b.bias"), bias, l, vec![NEXP]);
    }
    let query = t.get("side.message_input.query", "<f4", &[LOOP.len(), 4, E])?;
    for (i, l) in LOOP.enumerate() {
        b.slice(format!("blk.{l}.loop_msg_query.weight"), query, i, vec![E, 4]);
    }
    for (name, from) in [
        ("token_embd_norm.weight", "side.embed_tokens.embed_norm.weight"),
        ("output_norm.weight", "side.norm.weight"),
        ("output_res_query.weight", "side.final_input.query"),
    ] {
        b.plain(name.into(), from, "<f4", &[E], &[E])?;
    }
    let embed = PackedEmbed {
        rot: t.rotation("embed", "", 9, 256)?,
        tier_of_tok: t.at("embed.tier_of_tok", "|u1", &[VOCAB])?,
        row_of_tok: t.at("embed.row_of_tok", "<u4", &[VOCAB])?,
        q4: t.at("embed.q4_q", "|u1", &[16384, 1152])?,
        q4_scale: t.at("embed.q4_sc", "<f2", &[16384, 18])?,
        q3: t.at("embed.q3_q", "|u1", &[32768, 864])?,
        q3_scale: t.at("embed.q3_sc", "<f2", &[32768, 18])?,
        tail: t.at("embed.tail_p", "|u1", &[150_848, 4, 126])?,
        tail_scale: t.at("embed.tail_al", "<f2", &[150_848])?,
        raw: t.at("embed.t0_w", "<f4", &[58, E])?,
    };
    let head = PackedHead {
        rot: t.rotation("head", "", 9, 256)?,
        t0: t.at("head.t0_w", "<f2", &[58, E])?,
        t1: t.at("head.t1_pay", "|u1", &[32768 * E / 2])?,
        t1_scale: t.at("head.t1_sc", "<f2", &[32768 * 18])?,
        t2: t.at("head.t2_pay", "|u1", &[65536 * E * 3 / 8])?,
        t2_scale: t.at("head.t2_sc", "<f2", &[65536 * 18])?,
        t3: t.at("head.t3_pay", "|u1", &[101_696 * E / 4])?,
        t3_scale: t.at("head.t3_al", "<f2", &[101_696])?,
        inv_perm: t.at("head.inv_perm", "<u4", &[VOCAB])?,
    };
    let small = |name: &str| (b.read)(&t.entries[name]);
    check_vocabulary(small("embed.tier_of_tok"), small("embed.row_of_tok"), small("head.inv_perm"))?;
    let codebook = |p: &str| -> io::Result<Codebook> {
        Ok(Codebook {
            lut: t.at(&format!("{p}_lut_i8"), "|i1", &[1024, 4])?,
            codebook: t.at(&format!("{p}_cb128k"), "<f2", &[16384, 4])?,
        })
    };
    let packed = Packed { layers, embed, head, expert_codebook: codebook("exp")?, vocab_codebook: codebook("vocab")? };
    for (name, from) in [("token_embd.weight", "embed.q4_q"), ("output.weight", "head.t1_pay")] {
        b.out.insert(name.into(), mapped(vec![E, VOCAB], T_PK_VOCAB, &t.entries[from], 0));
    }
    t.all_used()?;
    Ok((b.out, packed))
}

/// The engine's metadata keys from the header's model configuration. The engine checks the values.
fn metadata(header: &serde_json::Value) -> io::Result<HashMap<String, Value>> {
    let model_type = header["config"]["model_type"].as_str()
        .ok_or_else(|| invalid_model("packed header has no model_type"))?;
    let c = &header["config"]["text_config"];
    let mut kv = HashMap::from([("general.architecture".to_owned(), Value::S(model_type.to_owned()))]);
    let a = |k: &str| format!("inkling2_loop.{k}");
    for (key, v) in [
        ("embedding_length", &c["hidden_size"]), ("block_count", &c["num_hidden_layers"]),
        ("expert_count", &c["n_routed_experts"]), ("expert_used_count", &c["num_experts_per_tok"]),
        ("loop.start", &c["loop_config"]["core_start"]), ("loop.end", &c["loop_config"]["core_end"]),
        ("loop.count", &c["loop_config"]["num_passes"]), ("attn_res.block_size", &c["n_layers_per_attn_res_block"]),
        ("attention.sliding_window", &c["sliding_window_size"]), ("attention.relative_extent", &c["rel_extent"]),
        ("vocab_size", &c["vocab_size"]), ("vocab_size_unpadded", &c["unpadded_vocab_size"]),
    ] {
        kv.insert(a(key), Value::U(json_size(v, format_args!("config value for {key}"))? as u64));
    }
    if c["unpadded_vocab_size"].as_u64() != Some(VOCAB as u64) {
        return Err(invalid_model(format_args!("packed vocabulary is {}, expected {VOCAB}", c["unpadded_vocab_size"])));
    }
    for (key, v) in [
        ("attention.layer_norm_rms_epsilon", &c["rms_norm_eps"]), ("attention.log_scale_alpha", &c["log_scaling_alpha"]),
        ("attention.log_scale_floor", &c["log_scaling_n_floor"]), ("activation.situ_beta", &c["mlp_gate_softcap"]),
        ("activation.situ_linear_beta", &c["mlp_up_softcap"]), ("expert_weights_scale", &c["route_scale"]),
        ("final_logit_softcapping", &c["final_logit_softcapping"]),
    ] {
        let v = v.as_f64().ok_or_else(|| invalid_model(format_args!("packed config value for {key} must be a number")))?;
        kv.insert(a(key), Value::F(v));
    }
    let local = c["local_layer_ids"].as_array()
        .ok_or_else(|| invalid_model("packed config has no local_layer_ids"))?;
    let pattern = (0..LAYERS as u64).map(|l| local.iter().any(|v| v.as_u64() == Some(l))).collect();
    kv.insert(a("attention.sliding_window_pattern"), Value::AB(pattern));
    let eos = json_size(&header["config"]["eos_token_id"], "eos_token_id")? as u64;
    kv.insert("tokenizer.ggml.eos_token_id".into(), Value::U(eos));
    Ok(kv)
}

fn place<'a>(slots: &mut [Option<(&'a str, i64)>], id: Option<u64>, text: &'a str, ty: i64) -> io::Result<()> {
    let slot = id.and_then(|i| usize::try_from(i).ok()).and_then(|i| slots.get_mut(i))
        .ok_or_else(|| invalid_model(format_args!("tokenizer.json: token {text:?} has an id out of range")))?;
    if slot.is_some_and(|(old, _)| old != text) {
        return Err(invalid_model(format_args!("tokenizer.json: token {text:?} shares its id with another")));
    }
    *slot = Some((text, ty));
    Ok(())
}

/// Token list, token types and merges from a Hugging Face `tokenizer.json` (byte-level BPE).
pub(super) fn tokenizer(json: &[u8]) -> io::Result<HashMap<String, Value>> {
    let bad = |why: &str| invalid_model(format_args!("tokenizer.json: {why}"));
    let j: serde_json::Value = serde_json::from_slice(json).map_err(|e| bad(&e.to_string()))?;
    let vocab = j["model"]["vocab"].as_object().ok_or_else(|| bad("no vocabulary"))?;
    let added = j["added_tokens"].as_array().ok_or_else(|| bad("no added_tokens list"))?;
    // Added tokens usually extend the vocabulary; some files list them in both places.
    let mut slots: Vec<Option<(&str, i64)>> = vec![None; vocab.len() + added.len()];
    for (text, id) in vocab { place(&mut slots, id.as_u64(), text, 1)?; }
    for t in added {
        let text = t["content"].as_str().ok_or_else(|| bad("added token without content"))?;
        place(&mut slots, t["id"].as_u64(), text, if t["special"].as_bool() == Some(true) { 3 } else { 4 })?;
    }
    let n = slots.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
    let (tokens, types): (Vec<_>, Vec<_>) = slots[..n].iter().copied().collect::<Option<Vec<_>>>()
        .ok_or_else(|| bad("token ids have a gap"))?.into_iter().map(|(t, ty)| (t.to_owned(), ty)).unzip();
    let merges = j["model"]["merges"].as_array().ok_or_else(|| bad("no merges list"))?.iter().map(|m| {
        match (m.as_str(), m.as_array().map(Vec::as_slice)) {
            (Some(s), _) => Some(s.to_owned()),
            (_, Some([a, b])) => Some(format!("{} {}", a.as_str()?, b.as_str()?)),
            _ => None,
        }
    }).collect::<Option<Vec<_>>>().ok_or_else(|| bad("malformed merge"))?;
    Ok(HashMap::from([
        ("tokenizer.ggml.tokens".to_owned(), Value::AS(tokens)),
        ("tokenizer.ggml.token_type".to_owned(), Value::AI(types)),
        ("tokenizer.ggml.merges".to_owned(), Value::AS(merges)),
    ]))
}

/// Parse a mapped packed file. `data` is the whole file.
pub(super) fn parse(data: &[u8]) -> io::Result<(HashMap<String, Value>, Tensors, Packed)> {
    let rest = data.strip_prefix(MAGIC).ok_or_else(|| invalid_model("expected packed weight magic"))?;
    let (len, rest) = rest.split_first_chunk::<8>().ok_or_else(|| invalid_model("truncated packed header"))?;
    let json = usize::try_from(u64::from_le_bytes(*len)).ok().and_then(|n| rest.get(..n))
        .ok_or_else(|| invalid_model("packed header extends beyond the file"))?;
    parse_header(json, data.len(), |e| &data[e.off..][..e.nbytes])
}

/// Everything after the framing. `read` gives the bytes of a table entry, which lies inside the file.
fn parse_header<'b>(
    json: &[u8],
    file_len: usize,
    read: impl Fn(&Entry) -> &'b [u8],
) -> io::Result<(HashMap<String, Value>, Tensors, Packed)> {
    let header: serde_json::Value = serde_json::from_slice(json)
        .map_err(|e| invalid_model(format_args!("packed header is not valid JSON: {e}")))?;
    match header["format"].as_str() {
        Some(FORMAT) => {}
        other => return Err(invalid_model(format_args!("packed format {other:?} is not {FORMAT}"))),
    }
    let table = Table::parse(&header, MAGIC.len() + 8 + json.len(), file_len)?;
    let kv = metadata(&header)?;
    let (tensors, packed) = bind(&table, read)?;
    Ok((kv, tensors, packed))
}

#[cfg(test)]
#[path = "packed/tests.rs"]
mod tests;
