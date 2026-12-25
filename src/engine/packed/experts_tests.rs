use super::*;

const NONE: u32 = u32::MAX;

/// A reproducible stream of 64-bit words.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> { (0..n.div_ceil(8)).flat_map(|_| self.next().to_le_bytes()).take(n).collect() }
    fn normal(&mut self) -> f32 {
        let u = |x: u64| (x >> 11) as f64 / (1u64 << 53) as f64;
        let (a, b) = (u(self.next()).max(1e-12), u(self.next()));
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }
}

/// One expert matrix read straight from the file format, in table units (32 = 1.0): `[2304][k]`. Written from the format's
/// description, bit by bit, and shares nothing with the shaders.
fn decode(pay: &[u8], lut: &[u8], rate: usize, k: usize) -> Vec<i8> {
    let pieces: &[usize] = match rate { 4 => &[8], 5 => &[8, 2], 6 => &[8, 4], 7 => &[8, 4, 2], _ => &[16] };
    let (chunks, chunk) = (k / 64, 64 * rate);
    let mut out = vec![0i8; E * k];
    for row in 0..E {
        let mut bits = Vec::with_capacity(k * rate / 4);
        for c in 0..chunks {
            let mut at = (row / 32 * chunks + c) * chunk;
            for &n in pieces {
                for word in pay[at + row % 32 * n..][..n].chunks(4) {
                    bits.extend(word.iter().rev().flat_map(|b| (0..8).rev().map(move |i| b >> i & 1)));
                }
                at += 32 * n;
            }
        }
        for (s, stream) in bits.chunks(144 * rate).enumerate() {
            for t in 0..144 {
                let end = (t + 1) * rate + stream.len();
                let state = (end - 16..end).fold(0u16, |st, i| st << 1 | u16::from(stream[i % stream.len()]));
                let mut h = state;
                h ^= h >> 8;
                h = h.wrapping_mul(0x88b5);
                h ^= h >> 7;
                h = h.wrapping_mul(0xdb2d);
                h ^= h >> 9;
                for j in 0..4 {
                    let y = lut[(h as usize & 1023) * 4 + (j + (h >> 14) as usize) % 4] as i8;
                    out[row * k + s * 576 + t * 4 + j] = if h >> (10 + j) & 1 == 1 { -y } else { y };
                }
            }
        }
    }
    out
}

/// The bytes the word layout stands for, `[2304][k]`.
fn read_words(words: &[u8], table: &[u8], k: usize, situ: bool) -> Vec<i8> {
    let mut out = vec![0i8; E * k];
    for (i, w) in words.as_chunks::<2>().0.iter().enumerate() {
        let w = u16::from_le_bytes(*w) as usize;
        let (block, step, lane, at) = (i / (k / 128 * 512), i / 512 % (k / 128), i / 16 % 32, i % 16);
        let r0 = (lane >> 1 & 3) | (lane >> 4) << 2;
        let row = match (situ, at / 8) {
            (true, half) => half * FF + block * 8 + r0,
            (false, half) => block * 16 + half * 8 + r0,
        };
        let from = step * 128 + (lane & 1) * 4 + (lane >> 3 & 1) * 8 + at % 8 * 16;
        for j in 0..4 {
            let y = table[(w & 4095) * 4 + j] as i8;
            let negative = w >> (12 + j) & 1 == 1;
            assert!(!(negative && y == 0), "the sign of a zero weight must be cleared");
            out[row * k + from + j] = if negative { -y } else { y };
        }
    }
    out
}

fn gpu() -> Gpu {
    let src = [&defines(), "", include_str!("../../kernels.metal"), include_str!("../../prefill.metal"), include_str!("../../n2_trellis.metal"), include_str!("../../n2_experts.metal")].join("\n");
    Gpu::new_with_lang(&src, &[], true)
}

/// Unpacks one matrix with the load kernel. `lut` must hold no -128, which has no negative in a byte.
fn relay(gpu: &Gpu, pay: &[u8], lut: &[u8], rate: u32, situ: bool) -> Vec<u8> {
    let meta: Vec<u8> = [rate, rate, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let file = gpu.buffer_with(&[&meta[..], pay].concat());
    let (words, table) = (gpu.buffer(WORDS), gpu.buffer_with(&rotated_table(lut)));
    let cb = gpu.cmd();
    let e = Enc::new(&cb);
    e.buf(&file, 0, 0);
    e.buf(&words, 0, 8);
    e.buf(&table, 0, 9);
    e.pso(&gpu.pso("k_n2_exp_relay"));
    e.bytes(&RelayArgs { pay: [16, 0], k: if situ { E } else { FF } as u32, which: u32::from(!situ), ..Default::default() }, 5);
    e.dispatch((E / 32, 1, 1), 32);
    e.end();
    cb.commit();
    crate::metal::wait_completed(&cb, "relay", 0).unwrap();
    let n = if situ { GU_WORDS } else { WORDS - GU_WORDS };
    unsafe { std::slice::from_raw_parts(words.contents().as_ptr().cast::<u8>(), n) }.to_vec()
}

fn table_without_min(rng: &mut Rng) -> Vec<u8> {
    (0..4096).map(|_| (rng.normal() * 32.0).clamp(-127.0, 127.0) as i8 as u8).collect()
}

#[test]
#[ignore = "requires a Metal 4 GPU with MetalPerformancePrimitives"]
fn expert_words_hold_the_weights_of_every_rate() {
    let (gpu, mut rng) = (gpu(), Rng(0x9E37_79B9));
    let lut = table_without_min(&mut rng);
    assert!(lut.contains(&0), "zero weights are the case the word format treats specially");
    for rate in 4..=8usize {
        for (situ, k) in [(true, E), (false, FF)] {
            let pay = rng.bytes(E * k / 4 * rate / 8);
            let got = read_words(&relay(&gpu, &pay, &lut, rate as u32, situ), &rotated_table(&lut), k, situ);
            assert!(got == decode(&pay, &lut, rate, k), "rate {rate}, gate/up {situ}");
        }
    }
}

/// `INKY_PACKED_GOLDEN`: the table, then matrices as `{which, rate, k, payload bytes}`, payload, `[2304][k]` bytes from the
/// Python reference decoder. Real weights, under their own licence, so no CI runner has the file.
#[test]
#[ignore = "needs golden experts of a packed weight file"]
fn expert_words_equal_the_golden_experts() {
    let file = std::fs::read(std::env::var("INKY_PACKED_GOLDEN").expect("INKY_PACKED_GOLDEN")).unwrap();
    let (lut, mut rest) = file.split_at(4096);
    let (gpu, mut seen) = (gpu(), std::collections::BTreeSet::new());
    while !rest.is_empty() {
        let head: Vec<usize> = rest[..16].as_chunks::<4>().0.iter().map(|&b| u32::from_le_bytes(b) as usize).collect();
        let (situ, rate, k, n) = (head[0] == 0, head[1], head[2], head[3]);
        let (pay, want) = (&rest[16..][..n], &rest[16 + n..][..E * k]);
        let got = read_words(&relay(&gpu, pay, lut, rate as u32, situ), &rotated_table(lut), k, situ);
        assert!(got.iter().zip(want).all(|(&a, &b)| a as u8 == b), "rate {rate}, gate/up {situ}");
        seen.insert((situ, rate));
        rest = &rest[16 + n + E * k..];
    }
    assert_eq!(seen.len(), 10, "both matrices at every rate");
}

/// Every kernel against products worked out here, at the row counts where its passes change, and all of them bit for bit
/// alike, in both grid orders.
#[test]
#[ignore = "requires a Metal 4 GPU with MetalPerformancePrimitives"]
fn expert_kernels_multiply_by_the_words() {
    let (gpu, mut rng) = (gpu(), Rng(0x1234_5678_9ABC));
    let lut = table_without_min(&mut rng);
    const COUNTS: [usize; 10] = [1, 15, 16, 17, 31, 32, 33, 64, 65, 128];
    let rows: usize = COUNTS.iter().sum();
    let (beta, lbeta, routed) = (4.0f32, 25.0f32, 0.125f32);
    let table = gpu.buffer_with(&rotated_table(&lut));
    for (situ, k) in [(true, E), (false, FF)] {
        let pay = rng.bytes(E * k / 4 * 5 / 8);
        let weights = decode(&pay, &lut, 5, k);
        let words = gpu.buffer_with(&relay(&gpu, &pay, &lut, 5, situ));
        let scales: Vec<f32> = (0..E).map(|i| 0.01 + (i % 97) as f32 * 1e-4).collect();
        let half = |v: &[f32]| v.iter().flat_map(|&x| crate::blocks::f32_to_f16_bits(x).to_le_bytes()).collect::<Vec<u8>>();
        let scale = gpu.buffer_with(&half(&scales));
        let x: Vec<f32> = (0..rows * k).map(|_| rng.normal()).collect();
        // arena in floats: input, output, routed weights, tiles, tile count
        let out_row = if situ { FF } else { E };
        let (out, aw) = (rows * k / 2, rows * k / 2 + rows * out_row / 2);
        let (tiles, count) = (aw + rows, aw + rows + COUNTS.len() * 4);
        let mut arena = half(&x);
        arena.resize((count + 1) * 4, 0);
        let mut put = |at: usize, v: u32| arena[at * 4..][..4].copy_from_slice(&v.to_le_bytes());
        for r in 0..rows { put(aw + r, routed.to_bits()); }
        let mut first = 0;
        for (i, &n) in COUNTS.iter().enumerate() {
            for (j, v) in [0, first as u32, n as u32, NONE].into_iter().enumerate() { put(tiles + i * 4 + j, v); }
            first += n;
        }
        put(count, COUNTS.len() as u32);
        let mut runs: Vec<(String, Vec<u16>)> = Vec::new();
        for name in KERNEL_NAMES.iter().filter(|n| n.ends_with(if situ { "_gu" } else { "_dn" })) {
            // the kernels that share an unpack between simdgroups take one grid order, and the smaller one tiles of up to 64
            let shared = [("sg4", 4), ("sg8", 8)].iter().find(|(s, _)| name.contains(s)).map_or(0, |x| x.1);
            for tiles_first in [0, 1] {
                if shared > 0 && tiles_first == 0 { continue; }
                let a = gpu.buffer_with(&arena);
                let cb = gpu.cmd();
                let e = Enc::new(&cb);
                e.buf(&scale, 0, 0);
                e.buf(&a, 0, 2);
                e.buf(&words, 0, 8);
                e.buf(&table, 0, 9);
                e.pso(&gpu.pso(name));
                e.bytes(&MoeGemmHArgs {
                    w_lo: 0, w_hi: 0, expert_bytes: WORDS as u32, row_bytes: 0, wtype: T_PK_TRELLIS, nrows: E as u32, k: k as u32,
                    xh_off: 0, tiles_off: tiles as u32, ntiles_off: count as u32, out_off: out as u32, ldo: out_row as u32,
                    situ: u32::from(situ), aw_off: aw as u32, beta, lbeta, gs_lo: 0, gs_hi: 0, pad0: tiles_first, pad1: 0,
                }, 5);
                let blocks = if shared > 0 { 36 } else { 144 };
                e.dispatch(if tiles_first == 1 { (COUNTS.len(), blocks, 1) } else { (blocks, COUNTS.len(), 1) }, 32 * shared.max(1));
                e.end();
                cb.commit();
                crate::metal::wait_completed(&cb, name, 0).unwrap();
                let got = unsafe { std::slice::from_raw_parts(a.contents().as_ptr().cast::<u16>().add(out * 2), rows * out_row) }.to_vec();
                runs.push((format!("{name}, tiles first {tiles_first}"), got));
            }
        }
        for (name, r) in &runs[1..] {
            // sg4 leaves rows past the 64th of a tile alone
            let mut at = 0;
            for n in COUNTS {
                let rows = at..at + if name.contains("sg4") { n.min(64) } else { n };
                assert!(r[rows.start * out_row..rows.end * out_row] == runs[0].1[rows.start * out_row..rows.end * out_row], "{name} differs from {} at {n} rows", runs[0].0);
                at += n;
            }
        }

        let (mut err, mut size) = (0.0f64, 0.0f64);
        for t in 0..rows {
            let y = |row: usize| {
                let w = &weights[row * k..][..k];
                let scale = f64::from(crate::blocks::f16_bits_to_f32(crate::blocks::f32_to_f16_bits(scales[row])));
                let dot: f64 = x[t * k..][..k].iter().zip(w).map(|(&x, &w)| f64::from(crate::blocks::f16_bits_to_f32(crate::blocks::f32_to_f16_bits(x))) * f64::from(w)).sum();
                dot / 32.0 * f64::from(TRELLIS_GAIN) * scale
            };
            for row in (t % 7..out_row).step_by(97) {
                let want = if situ {
                    let (g, u, b, l) = (y(row), y(FF + row), f64::from(beta), f64::from(lbeta));
                    f64::from(routed) * b * (g / b).tanh() / (1.0 + (-g).exp()) * l * (u / l).tanh()
                } else {
                    y(row)
                };
                let got = f64::from(crate::blocks::f16_bits_to_f32(runs[0].1[t * out_row + row]));
                err += (got - want).powi(2);
                size += want.powi(2);
            }
        }
        let err = (err / size).sqrt();
        println!("gate/up {situ}: relative error {err:.2e}");
        assert!(size > 0.0 && err < 1e-3, "gate/up {situ}: relative error {err:.2e}");
    }
}
