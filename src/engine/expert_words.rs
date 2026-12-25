//! Neutrino-2 experts held as 16-bit codeword words (`n2_words.metal`): the same weights as the file's trellis bits, made once at load.
//!
//! Why: the file's bits read little (1.3 bits a weight) but take longer to decode than Q4 takes to read, and byte weights the reverse.
//! The words sit where both costs are about equal. Measured on an M5 Pro with recorded expert choices at 24 lanes, a layer's experts take
//! 1.14 ms as words, 1.67 ms as Q4_K / Q5_0 and 1.76 ms from the file's bits. Holding some experts in each form was slower than all words.
#![allow(dead_code)] // the packed file's dispatch calls it once that path is switched on

use super::*;
use crate::gguf::packed::Packed;

/// Bytes of one expert's gate/up and down words (4 bits a weight).
pub(crate) const GU_WORDS: usize = 2 * FF * E / 2;
pub(crate) const DN_WORDS: usize = E * FF / 2;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RelayArgs { meta_lo: u32, meta_hi: u32, pay_lo: u32, pay_hi: u32, which: u32, k: u32, expert_bytes: u32, pad: u32 }

pub(crate) struct ExpertWords {
    /// one buffer a layer: every expert's gate/up words, then every expert's down words (from `NEXP * GU_WORDS`)
    pub layers: Vec<Buf>,
    /// the multiply's table: 4096 rows of 4 bytes, the codebook with the rotation folded in
    pub table: Buf,
}

/// Whether to hold the experts as words. They need the M5's cooperative tensor layout, and they cost memory the file's bits do not, so they
/// may take at most a quarter of what the GPU can keep resident; below that the file's bits stay.
pub(crate) fn use_words(n_layers: usize, working_set: u64, m5_layout: bool) -> bool {
    m5_layout && (n_layers * NEXP * (GU_WORDS + DN_WORDS)) as u64 <= working_set / 4
}

/// `table[row | r << 10][j] = lut[row][(j + r) & 3]`
fn expert_table(lut: &[u8]) -> Vec<u8> {
    (0..4096 * 4).map(|i| lut[(i / 4 % 1024) * 4 + (i % 4 + i / 4096) % 4]).collect()
}

/// Re-lay every layer's experts. `file` is the packed file as bound at buffer 0, `bytes` the same memory.
pub(crate) fn relay(gpu: &Gpu, file: &Buf, bytes: &[u8], p: &Packed) -> Result<ExpertWords, String> {
    use objc2_metal::MTLCommandBuffer;
    let lut_off = p.expert_codebook.lut as usize;
    let table = gpu.buffer_with(&expert_table(&bytes[lut_off..lut_off + 4096]));
    let pso = gpu.pso("k_n2w_relay");
    let mut layers = Vec::with_capacity(p.layers.len());
    for (l, pl) in p.layers.iter().enumerate() {
        let out = gpu.buffer(NEXP * (GU_WORDS + DN_WORDS));
        let cb = gpu.cmd();
        let e = Enc::new(&cb);
        e.pso(&pso);
        e.buf(file, 0, 0);
        e.buf(file, lut_off, 3);
        for (which, pay, k, bytes, at) in [(0u32, pl.gu_pay, E, GU_WORDS, 0), (1, pl.dn_pay, FF, DN_WORDS, NEXP * GU_WORDS)] {
            let a = RelayArgs {
                meta_lo: pl.meta as u32, meta_hi: (pl.meta >> 32) as u32, pay_lo: pay as u32, pay_hi: (pay >> 32) as u32,
                which, k: k as u32, expert_bytes: bytes as u32, pad: 0,
            };
            e.buf(&out, at, 4);
            e.bytes(&a, 5);
            e.dispatch((E / 32, NEXP, 1), 32);
        }
        e.end();
        cb.commit();
        crate::metal::wait_completed(&cb, "expert words", l)?;
        layers.push(out);
    }
    Ok(ExpertWords { layers, table })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::packed::{PackedExpert, PackedLayer};
    use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLDevice};

    #[test]
    fn words_are_chosen_by_memory_and_machine() {
        let gb = |n: u64| n << 30;
        assert!(use_words(24, gb(118), true));
        assert!(use_words(24, gb(48), true));
        assert!(!use_words(24, gb(12), true), "a 16 GB machine keeps the file's bits");
        assert!(!use_words(24, gb(118), false), "another chip's tensor layout");
    }

    /// The file format decoded the slow way: one row of one expert, table bytes as written.
    fn decode_row(pay: &[u8], rate: usize, k: usize, row: usize, lut: &[u8]) -> Vec<i32> {
        let nc = k / 64;
        let pieces: &[usize] = match rate { 4 => &[8], 5 => &[8, 2], 6 => &[8, 4], 7 => &[8, 4, 2], _ => &[16] };
        let mut bits = Vec::new();
        for c in 0..nc {
            let mut at = ((row / 32) * nc + c) * 64 * rate;
            for &n in pieces {
                let z = &pay[at + (row % 32) * n..][..n];
                for w in z.chunks(n.min(4)) {
                    for b in w.iter().rev() { for i in (0..8).rev() { bits.push(b >> i & 1); } }
                }
                at += 32 * n;
            }
        }
        let mut out = Vec::with_capacity(k);
        for s in bits.chunks(144 * rate) {
            for t in 0..144 {
                let end = (t + 1) * rate;
                let st = (0..16).fold(0u32, |a, i| a << 1 | s[(s.len() + end + i - 16) % s.len()] as u32);
                let mut h = st;
                h ^= h >> 8; h = h * 0x88b5 & 0xffff; h ^= h >> 7; h = h * 0xdb2d & 0xffff; h ^= h >> 9;
                for j in 0..4 {
                    let y = lut[((h & 1023) * 4 + (j + (h >> 14)) % 4) as usize] as i8 as i32;
                    out.push(if h >> (10 + j) & 1 == 1 { -y } else { y });
                }
            }
        }
        out
    }

    /// GPU parity: random bits at every rate, re-laid, then multiplied: every output equals the slow decoder's plain sum, and a changed
    /// weight is seen.
    #[test]
    #[ignore = "requires a Metal 4 GPU"]
    fn expert_words_multiply_matches_the_file_format() {
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        // one layer; experts 0..5 at rates 4..8 (gate/up) and 8..4 (down), the rest share expert 0's bits
        let mut file = vec![0u8; 64];
        let lut_off = file.len();
        file.extend((0..4096).map(|i| if i % 97 == 0 { 0 } else { rnd() as u8 }));
        for b in &mut file[lut_off..] { if *b == 0x80 { *b = 1; } }
        let (gb, db) = (|r: usize| E * 72 * r, |r: usize| E * 36 * r);
        let gu_pay = file.len();
        for r in 4..=8 { file.extend((0..gb(r)).map(|_| rnd() as u8)); }
        let dn_pay = file.len();
        for r in 4..=8 { file.extend((0..db(r)).map(|_| rnd() as u8)); }
        let at = |size: &dyn Fn(usize) -> usize, r: usize| (4..r).map(size).sum::<usize>();
        let rates = |e: usize| if e < 5 { (4 + e, 8 - e) } else { (4, 4) };
        let meta = file.len();
        for e in 0..NEXP {
            let (g, d) = rates(e);
            for v in [g, d, at(&gb, g), at(&db, d)] { file.extend((v as u32).to_le_bytes()); }
        }
        let scales = file.len();
        for i in 0..2 * NEXP * E { file.extend((0x2000u16 + (i % 611) as u16).to_le_bytes()); }
        let p = Packed {
            layers: vec![PackedLayer {
                attn_in: Default::default(), o_in: Default::default(), gu_in: Default::default(), dn_in: Default::default(),
                q_low_rank: None, o_low_rank: None, meta: meta as u64, gu_pay: gu_pay as u64, dn_pay: dn_pay as u64,
                gu_scale: scales as u64, dn_scale: (scales + NEXP * E * 2) as u64,
                experts: vec![PackedExpert::default(); NEXP],
            }],
            embed: crate::gguf::packed::PackedEmbed {
                rot: Default::default(), tier_of_tok: 0, row_of_tok: 0, q4: 0, q4_scale: 0, q3: 0, q3_scale: 0, tail: 0, tail_scale: 0, raw: 0,
            },
            head: crate::gguf::packed::PackedHead {
                rot: Default::default(), t0: 0, t1: 0, t1_scale: 0, t2: 0, t2_scale: 0, t3: 0, t3_scale: 0, inv_perm: 0,
            },
            expert_codebook: crate::gguf::packed::Codebook { lut: lut_off as u64, codebook: 0 },
            vocab_codebook: crate::gguf::packed::Codebook { lut: 0, codebook: 0 },
        };
        let src = format!("{}\n{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"), include_str!("../n2_words.metal"));
        let gpu = Gpu::new_with_lang(&src, &["k_n2w_relay", "k_n2w_moe_gu", "k_n2w_moe_dn"], true);
        assert!(gpu.dev.name().to_string().contains("M5"), "the words are laid out for the M5's cooperative tensors");
        let w = gpu.buffer_with(&file);
        let words = relay(&gpu, &w, &file, &p).unwrap();
        // tiles of 1, 2, 16, 17 and 40 tokens over the five rates
        let counts = [1usize, 2, 16, 17, 40];
        let toks: usize = counts.iter().sum();
        let (xh, act, yd) = (0usize, toks * E / 2, toks * E / 2 + toks * FF / 2);
        let (aw, nt, tiles) = (yd + toks * E / 2, yd + toks * E / 2 + toks, yd + toks * E / 2 + toks + 4);
        let a_buf = gpu.buffer((tiles + 64) * 4);
        let mem = a_buf.contents().as_ptr() as *mut f32;
        let half = |off: usize| unsafe { std::slice::from_raw_parts_mut((mem as *mut u16).add(off * 2), toks * E) };
        let input: Vec<i32> = (0..toks * E).map(|_| (rnd() % 5) as i32 - 2).collect();
        let enc = |v: i32| -> u16 { [0xc000, 0xbc00, 0, 0x3c00, 0x4000][(v + 2) as usize] };
        for (d, &v) in half(xh).iter_mut().zip(&input) { *d = enc(v); }
        unsafe {
            for t in 0..toks { *mem.add(aw + t) = 1.0; }
            *(mem as *mut u32).add(nt) = 5;
            let mut as0 = 0;
            for (e, &c) in counts.iter().enumerate() {
                for (i, v) in [e, as0, c, 0].into_iter().enumerate() { *(mem as *mut u32).add(tiles + e * 4 + i) = v as u32; }
                as0 += c;
            }
        }
        // down alone, on integer inputs: half output of an exact float sum times the row scale. Gate/up shares every line of the kernel but
        // its epilogue, which is checked through a gate of large beta below.
        let run = |which: usize, xoff: usize, out: usize| {
            let g = MoeGemmHArgs {
                w_lo: if which == 1 { (NEXP * GU_WORDS) as u32 } else { 0 }, w_hi: 0,
                expert_bytes: if which == 1 { DN_WORDS } else { GU_WORDS } as u32,
                nrows: E as u32, k: if which == 1 { FF } else { E } as u32, xh_off: xoff as u32, tiles_off: tiles as u32,
                ntiles_off: nt as u32, out_off: out as u32, ldo: if which == 1 { E } else { FF } as u32, situ: (which == 0) as u32,
                aw_off: aw as u32, beta: 4.0, lbeta: 25.0,
                gs_lo: (scales + which * NEXP * E * 2) as u32, pad0: (8.0f32 / 9.0).to_bits(), ..Default::default()
            };
            let cb = gpu.cmd();
            let e = Enc::new(&cb);
            e.pso(&gpu.pso(if which == 1 { "k_n2w_moe_dn" } else { "k_n2w_moe_gu" }));
            e.buf(&w, 0, 0); e.buf(&a_buf, 0, 2); e.buf(&words.table, 0, 3); e.buf(&words.layers[0], 0, 4);
            e.bytes(&g, 5);
            e.dispatch((if which == 1 { E / 16 } else { FF / 8 }, 5, 1), 32);
            e.end();
            cb.commit();
            crate::metal::wait_completed(&cb, "test", 0).unwrap();
        };
        let f16 = |b: u16| -> f32 {
            let (s, e, m) = (if b >> 15 == 1 { -1.0f32 } else { 1.0 }, (b >> 10 & 31) as i32, (b & 1023) as f32);
            if e == 0 { s * m * 2f32.powi(-24) } else { s * (1.0 + m / 1024.0) * 2f32.powi(e - 15) }
        };
        let scale = |which: usize, e: usize, row: usize| f16(0x2000 + ((which * NEXP * E + e * E + row) % 611) as u16) as f64 * (8.0 / 9.0) / 32.0;
        let check = |which: usize, sabotage: bool| -> f64 {
            let k = if which == 1 { FF } else { E };
            let (mut worst, mut as0) = (0f64, 0);
            let out = half(if which == 1 { yd } else { act });
            for (e, &c) in counts.iter().enumerate() {
                let r = if which == 1 { rates(e).1 } else { rates(e).0 };
                let pay = &file[if which == 1 { dn_pay + at(&db, r) } else { gu_pay + at(&gb, r) }..];
                for row in (0..if which == 1 { E } else { FF }).step_by(13) {
                    let mut a = decode_row(pay, r, k, row, &file[lut_off..]);
                    if sabotage { a[k / 2] += 40; }
                    let b = if which == 0 { decode_row(pay, r, k, FF + row, &file[lut_off..]) } else { vec![] };
                    for t in as0..as0 + c {
                        let xs = &input[t * k..][..k];
                        let dot = |w: &[i32]| w.iter().zip(xs).map(|(&w, &x)| (w * x) as f64).sum::<f64>();
                        let want = if which == 1 { dot(&a) * scale(1, e, row) } else {
                            let (g, u) = (dot(&a) * scale(0, e, row), dot(&b) * scale(0, e, FF + row));
                            4.0 * (g / 4.0).tanh() / (1.0 + (-g).exp()) * 25.0 * (u / 25.0).tanh()
                        };
                        let got = f16(out[t * if which == 1 { E } else { FF } + row]) as f64;
                        worst = worst.max((got - want).abs() / want.abs().max(0.05));
                    }
                }
                as0 += c;
            }
            worst
        };
        run(0, xh, act);
        let g = check(0, false);
        run(1, xh, yd);                       // K = FF: reads the same integers as FF-wide rows
        let d = check(1, false);
        assert!(g < 2e-3 && d < 2e-3, "relative error: gate/up {g:.2e}, down {d:.2e}");
        assert!(check(1, true) > 0.05, "a changed weight must show");
    }

    /// One stored row read back out of the words.
    fn words_row(w: &[u16], which: usize, k: usize, row: usize, table: &[u8]) -> Vec<i32> {
        let (blk, rb) = if which == 1 { (row / 16, row % 16) } else { (row % FF / 8, row % 8 + if row >= FF { 8 } else { 0 }) };
        let r0 = rb % 8;
        (0..k).map(|c| {
            let kq = c % 16 / 4;
            let lane = (kq & 1) | (r0 & 3) << 1 | (kq >> 1) << 3 | (r0 >> 2) << 4;
            let h = w[(blk * (k / 128) + c / 128) * 512 + lane * 16 + rb / 8 * 8 + c % 128 / 16] as usize;
            let y = table[(h & 4095) * 4 + c % 4] as i8 as i32;
            assert!(y != 0 || h >> (12 + c % 4) & 1 == 0, "a zero weight keeps no sign");
            if h >> (12 + c % 4) & 1 == 1 { -y } else { y }
        }).collect()
    }

    /// The real file, by hand (`tests/packed-model.sh`): three rows of every expert matrix, words against the file format.
    #[test]
    #[ignore = "needs a packed weight file"]
    fn a_real_packed_file_relays_exactly() {
        let path = std::env::var("INKY_PACKED_MODEL").expect("INKY_PACKED_MODEL");
        let prepared = Engine::prepare_model(&path, 2048, LaneStore::Contiguous).unwrap();
        let p = prepared.g.packed.as_ref().unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(prepared.g.ptr() as *const u8, prepared.g.map_len()) };
        let src = format!("{}\n{}\n{}", include_str!("../kernels.metal"), include_str!("../prefill.metal"), include_str!("../n2_words.metal"));
        let gpu = Gpu::new_with_lang(&src, &["k_n2w_relay"], true);
        let w = gpu.buffer_nocopy(prepared.g.ptr(), prepared.g.map_len());
        for round in ["first", "file in memory"] {
            let t = std::time::Instant::now();
            let words = relay(&gpu, &w, bytes, p).unwrap();
            println!("relay, {round}: {} layers in {:.2} s", words.layers.len(), t.elapsed().as_secs_f64());
            if round == "first" { continue; }
            let lut = &bytes[p.expert_codebook.lut as usize..][..4096];
            let table = expert_table(lut);
            let mut rows = 0;
            for (l, pl) in p.layers.iter().enumerate() {
                let all = unsafe { std::slice::from_raw_parts(words.layers[l].contents().as_ptr() as *const u16, NEXP * (GU_WORDS + DN_WORDS) / 2) };
                for (e, x) in pl.experts.iter().enumerate() {
                    for (which, rate, pay, k, size, at) in [
                        (0, x.gu_rate, x.gu, E, GU_WORDS / 2, 0),
                        (1, x.dn_rate, x.dn, FF, DN_WORDS / 2, NEXP * GU_WORDS / 2),
                    ] {
                        for row in [(l * 131 + e * 17) % E, (l * 7 + e * 977 + 1200) % E, E - 1 - e] {
                            let want = decode_row(&bytes[pay as usize..], rate as usize, k, row, lut);
                            assert_eq!(words_row(&all[at + e * size..][..size], which, k, row, &table), want, "layer {l} expert {e} matrix {which} row {row}");
                            rows += 1;
                        }
                    }
                }
            }
            println!("{rows} rows equal");
            assert_eq!(rows, 24 * NEXP * 2 * 3);
        }
    }
}
