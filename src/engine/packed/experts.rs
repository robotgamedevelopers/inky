//! Experts of a packed weight file: a 16-bit word a step made at load, and the expert slot that multiplies by them
//! (`n2_experts.metal`).

use super::*;
use crate::gguf::packed::TRELLIS_GAIN;

/// Bytes of one expert in the word buffer: gate/up, then down, 16 bits for every 4 weights.
const WORDS: usize = GU_WORDS + E * FF / 2;
const GU_WORDS: usize = E * 2 * FF / 2;
pub(super) const KERNEL_NAMES: &[&str] =
    &["k_n2_exp2_gu", "k_n2_exp2_dn", "k_n2_exp4_gu", "k_n2_exp4_dn", "k_n2_exp8_gu", "k_n2_exp8_dn",
      "k_n2_exp_sg4_gu", "k_n2_exp_sg4_dn", "k_n2_exp_sg8_gu", "k_n2_exp_sg8_dn"];

/// What `n2_experts.metal` takes from the host.
pub(in crate::engine) fn defines() -> String {
    format!("#define TRELLIS_GAIN {TRELLIS_GAIN:?}f\n#define EXP_WORD_BYTES {WORDS}u\n")
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RelayArgs { pay: [u32; 2], meta: [u32; 2], dst: [u32; 2], which: u32, k: u32 }

fn split(x: u64) -> [u32; 2] { [x as u32, (x >> 32) as u32] }

pub(in crate::engine) struct PackedExperts {
    words: Buf,
    /// the 1024 codewords in each of their four rotations
    table: Buf,
    /// layer index by the file offset of its gate/up scales
    layer: HashMap<u64, usize>,
}

/// The codewords with the rotation folded in: entry `row | r << 10` is the row's bytes `(j + r) % 4`.
pub(super) fn rotated_table(lut: &[u8]) -> Vec<u8> {
    let rows = lut.as_chunks::<4>().0;
    (0..4).flat_map(|r| rows.iter().flat_map(move |y| (0..4).map(move |j| y[(j + r) % 4]))).collect()
}

impl PackedExperts {
    /// Unpacks every expert of the file bound as `w` into words, on the GPU.
    pub(in crate::engine) fn build(gpu: &Gpu, g: &Gguf, packed: &Packed, w: &Buf) -> io::Result<PackedExperts> {
        let t0 = std::time::Instant::now();
        let bytes = WORDS * NEXP * packed.layers.len();
        if bytes > gpu.dev.maxBufferLength() {
            return Err(invalid_model("unpacked experts exceed the Metal buffer size limit"));
        }
        for name in KERNEL_NAMES { gpu.pso(name); }
        let words = gpu.buffer(bytes);
        let table = gpu.buffer_with(&rotated_table(g.at(packed.expert_codebook.lut, 4096)));
        for (i, l) in packed.layers.iter().enumerate() {
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.buf(w, 0, 0);
            e.buf(&words, 0, 8);
            e.buf(&table, 0, 9);
            e.pso(&gpu.pso("k_n2_exp_relay"));
            let base = (i * NEXP * WORDS) as u64;
            for (which, pay, dst, k) in [(0, l.gu_pay, base, E), (1, l.dn_pay, base + GU_WORDS as u64, FF)] {
                e.bytes(&RelayArgs { pay: split(pay), meta: split(l.meta), dst: split(dst), which, k: k as u32 }, 5);
                e.dispatch((E / 32, NEXP, 1), 32);
            }
            e.end();
            cb.commit();
            crate::metal::wait_completed(&cb, "expert unpacking", i).map_err(io::Error::other)?;
        }
        eprintln!("[inky] unpacked {} experts to {:.1} GiB in {:.2?}", NEXP * packed.layers.len(), bytes as f64 / (1u64 << 30) as f64, t0.elapsed());
        Ok(PackedExperts { words, table, layer: packed.layers.iter().enumerate().map(|(i, l)| (l.gu_scale, i)).collect() })
    }

    pub(super) fn bytes(&self) -> usize { self.words.length() + self.table.length() }
}

impl Engine {
    /// The expert slot of a packed layer over `n` routed rows: routed half rows at `fh` in, one output per assignment in
    /// `b.yd`. `dec` is the grouped decode's tile classes and grid order, otherwise the prefill router's.
    pub(in crate::engine) fn packed_experts(&self, e: &Enc, l: &Layer, fh: u32, n: usize, dec: Option<[u32; NTC_DEC]>) {
        let run = self.packed.as_ref().expect("packed experts need a packed model");
        let x = run.experts.as_ref().expect("the experts of this model were not borrowed");
        let b = self.ba.get();
        let layer = x.layer[&l.gu.gs];
        let [gu_in, dn_in] = run.expert_inputs[layer];
        let rotate = |cls: u32, from: u32, to: u32, r: Rot, rows: usize| {
            if self.skip.get() & (1 << cls) != 0 { return; }
            let k = r.n * r.block;
            e.tag(cls);
            e.pso(&self.gpu.pso("k_n2_rot"));
            e.bytes(&N2RotArgs {
                in_off: from, out_off: to, sg_off: r.sg, q_off: r.q, n: r.n, block: r.block, t: rows as u32,
                stride_in: k, stride_out: k, in_half: 1, ..Default::default()
            }, 5);
            e.dispatch((rows, 1, 1), k as usize / 16);
        };
        // The rotation is per token, so it comes before the rows are copied out to their experts.
        rotate(C_GATHER, fh, b.pk_x[0], gu_in, n);
        e.barrier();
        self.tohalf_x(e, C_GATHER, b.pk_x[0], E, b.xgh, E, E, n * TOPK, Some(b.perm), true);
        e.barrier();
        e.buf(&x.words, 0, 8);
        e.buf(&x.table, 0, 9);
        let first = if n <= 64 { 1 } else { 0 };
        for (situ, cls) in [(true, C_GU), (false, C_DOWN)] {
            if self.skip.get() & (1 << cls) == 0 {
                for c in first..NTC {
                    let w = if situ { &l.gu } else { &l.dn };
                    let [w_lo, w_hi] = split((layer * NEXP * WORDS + if situ { 0 } else { GU_WORDS }) as u64);
                    let [gs_lo, gs_hi] = split(w.gs);
                    let a = MoeGemmHArgs {
                        w_lo, w_hi, expert_bytes: WORDS as u32, row_bytes: 0, wtype: w.ty, nrows: E as u32, k: w.k,
                        xh_off: if situ { b.xgh } else { b.acth },
                        tiles_off: dec.map_or(b.tl[c], |t| t[c]),
                        ntiles_off: b.ind + (c * 4) as u32 + if dec.is_some() { 3 } else { 0 },
                        out_off: if situ { b.acth } else { b.yd },
                        ldo: if situ { FF as u32 } else { E as u32 },
                        situ: situ as u32, aw_off: if situ { b.aw } else { 0 },
                        beta: self.situ_beta, lbeta: self.situ_lbeta, gs_lo, gs_hi,
                        pad0: dec.is_none() as u32, pad1: 0,
                    };
                    // Class 0 holds 65 to 128 rows a tile, class 1 up to 64. A prefill tile shares one unpack between four or
                    // eight simdgroups, over the router's ordinary grid of 64-row tiles.
                    let (form, threads) = match (dec.is_some(), c) { (true, 0) => (2, 32), (true, _) => (0, 32), (_, 0) => (4, 256), _ => (3, 128) };
                    let kernel = KERNEL_NAMES[2 * form + usize::from(!situ)];
                    e.tag(cls);
                    e.pso(&self.gpu.pso(kernel));
                    e.bytes(&a, 5);
                    e.dispatch_indirect(&self.act.borrow(), (b.ind as usize + if situ { 0 } else { 4 * NTC } + c * 4) * 4, threads);
                }
                e.barrier();
            }
            if situ {
                rotate(C_DOWN, b.acth, b.acth, dn_in, n * TOPK);
                e.barrier();
            }
        }
    }
}

#[cfg(test)]
#[path = "experts_tests.rs"]
mod tests;
