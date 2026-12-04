//! `kvq_round_row`, the `INK_KVQ` cache-format simulation: each format against its definition.

use super::*;

struct Rng(u64);
impl Rng {
    fn f(&mut self, amp: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
    }
}

fn rows() -> Vec<[f32; HD]> {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut out: Vec<[f32; HD]> = (0..64).map(|i| std::array::from_fn(|_| rng.f(0.1 * (i + 1) as f32))).collect();
    // an outlier row (one large value), as real keys have
    let mut r: [f32; HD] = std::array::from_fn(|_| rng.f(0.5));
    r[17] = 40.0;
    out.push(r);
    out.push([0.0; HD]);
    out
}

fn signs(seed: u32) -> [f32; HD] {
    std::array::from_fn(|d| crate::blocks::kv4_rademacher(seed, 3, d as u32))
}

#[test]
fn kvq_800_is_the_kv8_row_format() {
    for x in rows() {
        let got = kvq_round_row(&x, 800, &signs(0));
        let bytes = super::kv8_tc_tests::kv8_quant_row(&x);
        // the scale code is the parity of bytes 0..7
        let c = (0..8).fold(0u32, |c, i| c << 1 | (bytes[i] as u8 & 1) as u32);
        let s = kv8_emul_scale(c);
        for d in 0..HD {
            assert_eq!(got[d], bytes[d] as f32 * s, "dim {d}");
        }
    }
}

#[test]
fn kvq_801_stores_the_scale_beside_the_row() {
    for x in rows() {
        let got = kvq_round_row(&x, 801, &signs(0));
        let mx = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let sc = crate::blocks::f16_bits_to_f32(crate::blocks::f32_to_f16_bits(mx / 127.0));
        for d in 0..HD {
            let q = got[d] / sc.max(f32::MIN_POSITIVE);
            assert!(sc == 0.0 || (q - q.round()).abs() < 1e-3, "dim {d}: not on the grid");
            assert!((got[d] - x[d]).abs() <= sc * 0.5 * 1.0001 + 1e-12, "dim {d}: {} vs {}", got[d], x[d]);
        }
    }
}

#[test]
fn kvq_rotated_formats_rotate_back() {
    // a 16-bit grid after the rotation returns the row (the rotation is orthonormal and undone on read)
    for x in rows() {
        let got = kvq_round_row(&x, 316, &signs(5));
        let mx = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        for d in 0..HD {
            assert!((got[d] - x[d]).abs() <= 1e-3 * mx.max(1e-6), "dim {d}: {} vs {}", got[d], x[d]);
        }
    }
    // 803 is 800 in the rotated basis: its error is the rotated row's int8 rounding, spread over every dimension
    for x in rows() {
        let s = signs(9);
        let got = kvq_round_row(&x, 803, &s);
        let mut r = x;
        r.iter_mut().zip(&s).for_each(|(a, b)| *a *= b);
        let r = crate::blocks::wht128_cpu(&r);
        let back = kvq_round_row(&r, 800, &s);
        let err2: f32 = got.iter().zip(&x).map(|(a, b)| (a - b) * (a - b)).sum();
        let want2: f32 = back.iter().zip(&r).map(|(a, b)| (a - b) * (a - b)).sum();
        assert!((err2 - want2).abs() <= 1e-4 * want2.max(1e-12) + 1e-12, "{err2} vs {want2}");
    }
}
