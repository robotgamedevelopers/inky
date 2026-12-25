use super::*;
use objc2_metal::{MTLBuffer, MTLCommandBuffer};

#[test]
fn argument_layouts_match_the_shader() {
    assert_eq!(std::mem::size_of::<HeadArgs>(), 48);
    assert_eq!(std::mem::size_of::<EmbedPackedArgs>(), 72 + 40);
}

#[test]
fn the_tiers_cover_the_vocabulary_in_whole_tiles() {
    let mut next = 0;
    for (row0, rows) in TIERS {
        assert_eq!((row0, rows % TILE), (next, 0));
        next += rows;
    }
    assert_eq!((next, next + RAW.1), (RAW.0, VOCAB as u32));
}

#[test]
fn every_step_size_gets_the_fewest_passes() {
    for (t, n) in [(1, 8), (8, 8), (9, 16), (16, 16), (17, 24), (24, 24), (25, 32), (32, 32), (33, 24), (48, 24), (49, 32), (64, 32)] {
        assert_eq!(token_rows(t), n, "{t} tokens");
    }
}

#[test]
fn a_token_has_one_head_row() {
    assert_eq!(tokens_by_row(&[2, 0, 1]), [1, 2, 0]);
    assert!(std::panic::catch_unwind(|| tokens_by_row(&[1, 1])).is_err());
}

/// A trellis weight in table units, times its row scale: 1/32 and the format's 8/9.
const UNIT: f32 = 8.0 / 9.0 / 32.0;

#[test]
fn a_table_the_kernels_cannot_negate_is_refused() {
    assert!(std::panic::catch_unwind(|| folded_table(&[0x80; 4096])).is_err());
    let t = folded_table(&(0..4096).map(|i| (i % 4) as u8).collect::<Vec<_>>());
    assert_eq!((&t[..4], &t[4096..4100], &t[3 * 4096..][..4]), (&[0, 1, 2, 3][..], &[1, 2, 3, 0][..], &[3, 0, 1, 2][..]));
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }
    fn unit(&mut self) -> f32 { (self.next() % 20_001) as f32 / 10_000.0 - 1.0 }
    fn bytes(&mut self, n: usize) -> Vec<u8> { (0..n).map(|_| self.next() as u8).collect() }
}

/// The level table of a scalar format, read from the shader so the test cannot drift from it.
fn levels(src: &str, name: &str) -> Vec<f32> {
    let at = src.find(&format!("{name}[")).unwrap();
    let body = &src[at + src[at..].find('{').unwrap() + 1..];
    body[..body.find('}').unwrap()].split(',').map(|v| v.trim().trim_end_matches('f').parse().unwrap()).collect()
}

/// Four weights of a trellis state, by the format's definition: hash, table row, rotation, signs; in table units.
fn codeword(lut: &[u8], state: u16) -> [f32; 4] {
    let mut h = state;
    h ^= h >> 8;
    h = h.wrapping_mul(0x88b5);
    h ^= h >> 7;
    h = h.wrapping_mul(0xdb2d);
    h ^= h >> 9;
    std::array::from_fn(|j| {
        let v = f32::from(lut[usize::from(h & 1023) * 4 + (j + usize::from(h >> 14)) % 4] as i8);
        if h >> (10 + j) & 1 == 1 { -v } else { v }
    })
}

/// The bits of `stream`, most significant first.
fn bit(stream: &[u8], i: usize) -> u16 { u16::from(stream[i / 8] >> (7 - i % 8) & 1) }

/// 576 weights of one tail-biting stream of 144 steps.
fn stream(lut: &[u8], bytes: &[u8], rate: usize) -> Vec<f32> {
    let n = 144 * rate;
    (0..144).flat_map(|t| codeword(lut, (0..16).fold(0, |s, i| s << 1 | bit(bytes, (rate * (t + 1) + n - 16 + i) % n)))).collect()
}

/// Row `r` of a head tier, as the format is written down.
fn head_row(lut: &[u8], tier: usize, pay: &[u8], sc: &[u16], r: usize) -> Vec<f32> {
    let (tile, rr) = (r / 32, r % 32);
    let half = |x: f32| f16_bits_to_f32(f32_to_f16_bits(x));
    if tier == 2 {
        // little-endian words: the bytes of each group of four are in reverse stream order
        let row: Vec<u8> = (0..576).map(|i| pay[tile * 36 * 512 + (i / 16) * 512 + rr * 16 + ((i % 16) ^ 3)]).collect();
        let s = f16_bits_to_f32(sc[r]) * UNIT;
        return row.chunks(144).flat_map(|b| stream(lut, b, 8)).map(|x| x * s).collect();
    }
    let lv = if tier == 0 { levels(include_str!("../../../n2_attn.metal"), "N2_L4") } else { levels(include_str!("../../../n2_vocab.metal"), "N2_L3") };
    (0..E).map(|c| {
        let (g, cc) = (tile * 18 + c / 128, c % 128);
        let code = if tier == 0 {
            pay[g * 2048 + cc / 32 * 512 + rr * 16 + cc % 32 / 2] >> (4 * (cc % 2)) & 15
        } else {
            let p = &pay[g * 1536..];
            (p[cc / 64 * 512 + rr * 16 + cc % 64 / 4] >> (2 * (cc % 4)) & 3) | (p[1024 + rr * 16 + cc / 8] >> (cc % 8) & 1) << 2
        };
        half(lv[usize::from(code)] * f16_bits_to_f32(sc[g * 32 + rr]))
    }).collect()
}

fn bytes<T>(v: &[T]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) } }

/// Each piece at a 64-byte boundary, and where each starts.
fn pack(parts: &[&[u8]]) -> (Vec<u8>, Vec<usize>) {
    let mut out = Vec::new();
    let at = parts.iter().map(|p| {
        out.resize(out.len().next_multiple_of(64), 0);
        out.extend_from_slice(p);
        out.len() - p.len()
    }).collect();
    (out, at)
}

/// A random codeword table. The format's own never holds -128, which the kernels could not negate.
fn table(rng: &mut Rng) -> Vec<u8> { rng.bytes(4096).into_iter().map(|b| if b == 0x80 { 0x81 } else { b }).collect() }

fn scales(rng: &mut Rng, n: usize) -> Vec<u16> { (0..n).map(|_| f32_to_f16_bits(0.02 + 0.01 * rng.unit())).collect() }

fn gpu() -> Option<Gpu> {
    let src = [
        include_str!("../../../kernels.metal"), include_str!("../../../prefill.metal"), include_str!("../../../n2_attn.metal"),
        include_str!("../../../n2_trellis.metal"), include_str!("../../../n2_vocab.metal"),
    ].join("\n");
    let (chip, mem) = crate::tuning::this_machine();
    crate::tuning::select(&chip, mem).use_mpp.then(|| Gpu::new_with_lang(&src, KERNEL_NAMES, true))
}

fn dispatch(g: &Gpu, buffers: [&Buf; 4], f: impl FnOnce(&Enc)) {
    let [w, pb, a, toks] = buffers;
    let cb = g.cmd();
    let e = Enc::new(&cb);
    for (i, b) in [(0, w), (1, pb), (2, a), (6, toks), (TABLE_INDEX, pb)] { e.buf(b, 0, i); }
    f(&e);
    e.end();
    cb.commit();
    cb.waitUntilCompleted();
    Engine::assert_cmd_ok(&cb, "packed vocabulary test");
}

unsafe fn read(b: &Buf, at: usize, n: usize) -> Vec<f32> { std::slice::from_raw_parts((b.contents().as_ptr() as *const f32).add(at), n).to_vec() }

/// Random weights in each tier's format, multiplied by every shape, against plain Rust. The table sits at byte 0 of the
/// parameter buffer.
#[test]
fn head_kernels_match_the_written_format() {
    let Some(g) = gpu() else { return eprintln!("no tensor unit here: nothing to run") };
    let mut rng = Rng(24);
    let lut = table(&mut rng);
    let (rows, ldo) = (64usize, 100usize);
    let tok: Vec<u32> = (0..rows as u32).map(|r| r * 37 % 97).collect();
    let (pb, at) = pack(&[&folded_table(&lut), bytes(&tok)]);
    let pb = g.buffer_with(&pb);
    let max_t = 40;
    let x: Vec<u16> = (0..max_t * E).map(|_| f32_to_f16_bits(rng.unit())).collect();
    let out = x.len().div_ceil(2);
    for (tier, (pay_row, sc_row)) in [(1152, 18), (864, 18), (576, 1)].into_iter().enumerate() {
        let (pay, sc) = (rng.bytes(rows * pay_row), scales(&mut rng, rows * sc_row));
        let (w, wat) = pack(&[&pay, bytes(&sc)]);
        let w = g.buffer_with(&w);
        let weights: Vec<Vec<f32>> = (0..rows).map(|r| head_row(&lut, tier, &pay, &sc, r)).collect();
        for t in [1, 7, 16, 24, 31, max_t] {
            let mut a = bytes(&x).to_vec();
            a.resize((out + max_t * ldo) * 4, 0x7f);
            let a = g.buffer_with(&a);
            let args = HeadArgs {
                pay_lo: wat[0] as u32, sc_lo: wat[1] as u32, tok_off: at[1] as u32 / 4, out_off: out as u32,
                t: t as u32, ldo: ldo as u32, ..Default::default()
            };
            dispatch(&g, [&w, &pb, &a, &pb], |e| {
                e.pso(&g.pso(&format!("k_n2_head_t{}_{}_0", tier + 1, token_rows(t))));
                e.bytes(&args, 5);
                e.dispatch((rows / 32, 1, 1), 32);
            });
            let got = unsafe { read(&a, out, max_t * ldo) };
            let untouched = f32::from_bits(0x7f7f_7f7f);
            for i in 0..max_t {
                for (r, row) in weights.iter().enumerate() {
                    let y = got[i * ldo + tok[r] as usize];
                    if i >= t { assert_eq!(y, untouched, "tier {tier}: wrote token {i} of {t}"); continue; }
                    let v = &x[i * E..][..E];
                    let (mut want, mut size) = (0.0f64, 0.0f64);
                    for (p, q) in row.iter().zip(v) {
                        let z = f64::from(*p) * f64::from(f16_bits_to_f32(*q));
                        want += z;
                        size += z * z;
                    }
                    assert!((f64::from(y) - want).abs() < 1e-5 * size.sqrt().max(1e-3), "tier {tier}, {t} tokens, token {i}, row {r}: {y} against {want}");
                }
                let owned = got[i * ldo..][..ldo].iter().filter(|v| **v != untouched).count();
                assert_eq!(owned, if i < t { rows } else { 0 }, "a logit landed on a token without a row");
            }
        }
    }
}

/// Two random tokens a tier through the lookup, the inverse rotation and the norm, from both token sources.
#[test]
fn embedding_kernel_matches_the_written_format() {
    let Some(g) = gpu() else { return eprintln!("no tensor unit here: nothing to run") };
    let mut rng = Rng(7);
    let lut = table(&mut rng);
    let (tier, row): (Vec<u8>, Vec<u32>) = (0..8u32).map(|t| ((t % 4) as u8, 1 - t / 4)).unzip();
    let (q4, q3, tail) = (rng.bytes(2 * 1152), rng.bytes(2 * 864), rng.bytes(2 * 504));
    let (s4, s3, st) = (scales(&mut rng, 36), scales(&mut rng, 36), scales(&mut rng, 2));
    let raw: Vec<f32> = (0..2 * E).map(|_| rng.unit()).collect();
    let (w, o) = pack(&[&tier, bytes(&row), &q4, bytes(&s4), &q3, bytes(&s3), &tail, bytes(&st), bytes(&raw)]);
    let sg: Vec<f32> = (0..E).map(|_| if rng.next() & 1 == 0 { 1.0 } else { -1.0 }).collect();
    // a reflection: orthogonal, and nothing like the identity
    let u: Vec<f32> = (0..9).map(|i| (i as f32 + 1.0) / 285f32.sqrt()).collect();
    let q: Vec<f32> = (0..81).map(|i| f32::from(u8::from(i / 9 == i % 9)) - 2.0 * u[i / 9] * u[i % 9]).collect();
    let norm: Vec<f32> = (0..E).map(|_| 1.0 + 0.5 * rng.unit()).collect();
    let (pb, at) = pack(&[&folded_table(&lut), bytes(&sg), bytes(&q), bytes(&norm)]);
    let (l3, l4) = (levels(include_str!("../../../n2_vocab.metal"), "N2_L3"), levels(include_str!("../../../n2_attn.metal"), "N2_L4"));
    let stored = |t: usize| -> Vec<f32> {
        let r = row[t] as usize;
        let bits = |b: &[u8], i: usize, n: usize| (0..n).map(|k| usize::from(b[(i * n + k) / 8] >> ((i * n + k) % 8) & 1) << k).sum::<usize>();
        match tier[t] {
            0 => (0..E).map(|c| l4[bits(&q4[r * 1152..], c, 4)] * f16_bits_to_f32(s4[r * 18 + c / 128])).collect(),
            1 => (0..E).map(|c| l3[bits(&q3[r * 864..], c, 3)] * f16_bits_to_f32(s3[r * 18 + c / 128])).collect(),
            2 => tail[r * 504..][..504].chunks(126).flat_map(|b| stream(&lut, b, 7)).map(|x| x * UNIT * f16_bits_to_f32(st[r])).collect(),
            _ => raw[r * E..][..E].to_vec(),
        }
    };
    let ids: Vec<i32> = (0..8).rev().collect();
    let words = std::mem::size_of::<DecodeSpanDesc>() / 4;
    let mut a = vec![0u8; (8 * words + 8 * E) * 4];
    for (i, t) in ids.iter().enumerate() { a[i * words * 4..][..4].copy_from_slice(&t.to_le_bytes()); }
    let (w, pb, toks) = (g.buffer_with(&w), g.buffer_with(&pb), g.buffer_with(bytes(&ids)));
    for from_a in [0, 1] {
        let a = g.buffer_with(&a);
        let out = (8 * words) as u32;
        let eps = 1e-6;
        let args = EmbedPackedArgs {
            tier: o[0] as u64, row: o[1] as u64, q4: o[2] as u64, q4_scale: o[3] as u64, q3: o[4] as u64, q3_scale: o[5] as u64,
            tail: o[6] as u64, tail_scale: o[7] as u64, raw: o[8] as u64,
            sg_off: at[1] as u32 / 4, q_off: at[2] as u32 / 4, norm_off: at[3] as u32 / 4, out0: out, out1: out,
            stride: if from_a == 1 { words as u32 } else { 1 }, tok_off: 0, from_a, eps, pad: 0,
        };
        dispatch(&g, [&w, &pb, &a, &toks], |e| {
            e.pso(&g.pso("k_n2_embed"));
            e.bytes(&args, 5);
            e.dispatch((8, 1, 1), E / 16);
        });
        for (i, &t) in ids.iter().enumerate() {
            let got = unsafe { read(&a, out as usize + i * E, E) };
            let mut y: Vec<f32> = got.iter().zip(&norm).map(|(g, n)| g / n).collect();
            // compare in the stored space: rotating the output must give the stored row back, normalised
            let mut s = stored(t as usize);
            if tier[t as usize] != 3 { y = rotate(&y, &sg, &q, 256); }
            let r = 1.0 / (s.iter().map(|x| x * x).sum::<f32>() / E as f32 + eps).sqrt();
            s.iter_mut().for_each(|x| *x *= r);
            let worst = y.iter().zip(&s).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst < 2e-5, "token {t} of tier {}, source {from_a}: off by {worst}", tier[t as usize]);
        }
    }
}
