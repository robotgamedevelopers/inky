use crate::*;
/// For every pair (i, j): the set of m whose tiny term is absorbed (m lies under lca(i, j)).
pub fn qk_tree(gpu: &Gpu) {
    let big = f32_to_f16(8192.0); let nbig = f32_to_f16(-8192.0); let small = f32_to_f16(1.0 / 4096.0); let one = f32_to_f16(1.0);
    let pairs: Vec<(usize, usize)> = (0..HD).flat_map(|i| (i + 1..HD).map(move |j| (i, j))).collect();
    let mut sets: Vec<Vec<u128>> = vec![vec![0u128; HD]; HD];
    for chunk in pairs.chunks(1024) {
        let ntg = chunk.len() * 8;
        let mut q = vec![0u16; ntg * ROWS * HD]; let mut k = vec![small; ntg * AK * HD];
        for (pi, &(i, j)) in chunk.iter().enumerate() {
            for sub in 0..8 { let t = pi * 8 + sub;
                for r in 0..ROWS { let m = sub * 16 + r; let row = &mut q[(t * ROWS + r) * HD..][..HD]; row[i] = one; row[j] = one; if m != i && m != j { row[m] = one; } }
                for c in 0..AK { let col = &mut k[(t * AK + c) * HD..][..HD]; col[i] = big; col[j] = nbig; }
            }
        }
        let s = run_qk(gpu, &q, &k, ntg, 16, 32);
        for (pi, &(i, j)) in chunk.iter().enumerate() {
            let mut set = (1u128 << i) | (1u128 << j);
            for sub in 0..8 { let t = pi * 8 + sub; for r in 0..ROWS { let m = sub * 16 + r; if m == i || m == j { continue; }
                let v = s[(t * ROWS + r) * AK];
                for c in 1..AK { assert_eq!(v.to_bits(), s[(t * ROWS + r) * AK + c].to_bits()); }
                if v == 0.0 { set |= 1u128 << m; } else { assert!(v == 1.0 / 4096.0, "unexpected {v} for ({i},{j},{m})"); }
            } }
            sets[i][j] = set;
        }
    }
    let mut distinct: Vec<u128> = sets.iter().flatten().copied().filter(|&s| s != 0).collect();
    distinct.sort_by_key(|s| (s.count_ones(), *s)); distinct.dedup();
    println!("{} distinct lca sets", distinct.len());
    // laminar check
    let mut lam = true;
    for a in &distinct { for b in &distinct { let x = a & b; if x != 0 && x != *a && x != *b { lam = false; } } }
    println!("laminar: {lam}");
    for s in &distinct {
        let mut out = String::new(); let mut d = 0;
        while d < HD { if s >> d & 1 == 1 { let st = d; while d < HD && s >> d & 1 == 1 { d += 1; } out += &format!("{}-{} ", st, d - 1); } else { d += 1; } }
        println!("{:3}: {}", s.count_ones(), out);
    }
}

/// PV tree over 33 leaves: keys 0..32 and the prior accumulator value (leaf 32).
pub fn pv_tree(gpu: &Gpu) {
    let (bigf, smallf) = (8192.0f32, 1.0f32 / 4096.0);
    let big = f32_to_f16(bigf); let nbig = f32_to_f16(-bigf); let small = f32_to_f16(smallf);
    const L: usize = 33;
    let pairs: Vec<(usize, usize)> = (0..L).flat_map(|i| (i + 1..L).map(move |j| (i, j))).collect();
    let ntg = pairs.len() * 3;
    let mut p = vec![0f32; ntg * ROWS * AK]; let mut v = vec![small; ntg * AK * HD]; let mut o0 = vec![0f32; ntg * ROWS * HD];
    for (pi, &(i, j)) in pairs.iter().enumerate() {
        for sub in 0..3 { let t = pi * 3 + sub;
            for k in 0..AK { for d in 0..HD { v[(t * AK + k) * HD + d] = if k == i { big } else if k == j { nbig } else { small }; } }
            for r in 0..ROWS { let m = sub * 16 + r;
                if i < 32 { p[(t * ROWS + r) * AK + i] = 1.0; }
                if j < 32 { p[(t * ROWS + r) * AK + j] = 1.0; } else { for d in 0..HD { o0[(t * ROWS + r) * HD + d] = -bigf; } }
                if m == i || m == j || m >= L { continue; }
                if m < 32 { p[(t * ROWS + r) * AK + m] = 1.0; } else { for d in 0..HD { o0[(t * ROWS + r) * HD + d] = smallf; } }
            }
        }
    }
    let o = run_pv(gpu, &p, &v, &o0, ntg, 16, 32);
    let mut distinct: Vec<u64> = Vec::new();
    for (pi, &(i, j)) in pairs.iter().enumerate() {
        let mut set = (1u64 << i) | (1u64 << j);
        for sub in 0..3 { let t = pi * 3 + sub; for r in 0..ROWS { let m = sub * 16 + r; if m == i || m == j || m >= L { continue; }
            let x = o[(t * ROWS + r) * HD];
            for d in 1..HD { assert_eq!(x.to_bits(), o[(t * ROWS + r) * HD + d].to_bits(), "dim-dependent"); }
            if x == 0.0 { set |= 1u64 << m; } else { assert!(x == smallf, "unexpected {x} for ({i},{j},{m})"); }
        } }
        distinct.push(set);
    }
    distinct.sort_by_key(|s| (s.count_ones(), *s)); distinct.dedup();
    let mut lam = true;
    for a in &distinct { for b in &distinct { let x = a & b; if x != 0 && x != *a && x != *b { lam = false; } } }
    println!("{} distinct lca sets, laminar: {lam}", distinct.len());
    for s in &distinct {
        let mut out = String::new(); let mut d = 0;
        while d < L { if s >> d & 1 == 1 { let st = d; while d < L && s >> d & 1 == 1 { d += 1; } out += &format!("{}-{} ", st, d - 1); } else { d += 1; } }
        println!("{:3}: {}", s.count_ones(), out);
    }
}

pub fn qk_model(t: &[f32]) -> f32 {
    let mut acc = 0f32;
    for b in 0..t.len() / 16 { let x = &t[b * 16..]; for i in 0..4 { acc += (x[2 * i] + x[2 * i + 1]) + (x[2 * i + 8] + x[2 * i + 9]); } }
    acc
}

pub fn verify_models(gpu: &Gpu) {
    let ntg = 256; let mut rng = Rng(99);
    let q: Vec<u16> = (0..ntg * ROWS * HD).map(|_| f32_to_f16(rng.f() * 1.1)).collect();
    let k: Vec<u16> = (0..ntg * AK * HD).map(|_| f32_to_f16(rng.f() * 0.9)).collect();
    for (nr, nk) in [(16usize, 32usize), (1, 32), (5, 17), (1, 1)] {
        let s = run_qk(gpu, &q, &k, ntg, nr, nk);
        let (mut ok, mut n) = (0, 0);
        for t in 0..ntg { for r in 0..nr { for c in 0..nk {
            let terms: Vec<f32> = (0..HD).map(|d| f16_to_f32(q[(t * ROWS + r) * HD + d]) * f16_to_f32(k[(t * AK + c) * HD + d])).collect();
            if qk_model(&terms).to_bits() == s[(t * ROWS + r) * AK + c].to_bits() { ok += 1; } n += 1;
        } } }
        println!("QK model nr={nr} nk={nk}: {ok}/{n}");
    }
    let p: Vec<f32> = (0..ntg * ROWS * AK).map(|_| (rng.f().abs() * 3000.0).max(1e-3) * if rng.u() % 5 == 0 { 0.0 } else { 1.0 }).collect();
    let v: Vec<u16> = (0..ntg * AK * HD).map(|_| f32_to_f16(rng.f() * 2.0)).collect();
    let o0: Vec<f32> = (0..ntg * ROWS * HD).map(|_| rng.f() * 500.0).collect();
    for (nr, nk) in [(16usize, 32usize), (1, 32), (5, 17), (1, 1)] {
        let o = run_pv(gpu, &p, &v, &o0, ntg, nr, nk);
        let (mut ok_mul, mut ok_fma, mut n) = (0, 0, 0);
        for t in 0..ntg { for r in 0..nr { for d in 0..HD {
            let (mut a, mut b) = (o0[(t * ROWS + r) * HD + d], o0[(t * ROWS + r) * HD + d]);
            for kk in 0..nk { let pp = p[(t * ROWS + r) * AK + kk]; let vv = f16_to_f32(v[(t * AK + kk) * HD + d]); a += pp * vv; b = pp.mul_add(vv, b); }
            let g = o[(t * ROWS + r) * HD + d].to_bits();
            if a.to_bits() == g { ok_mul += 1; } if b.to_bits() == g { ok_fma += 1; } n += 1;
        } } }
        println!("PV model nr={nr} nk={nk}: mul+add {ok_mul}/{n}, fma {ok_fma}/{n}");
    }
}
