#![allow(dead_code, unused_imports, clippy::all)]
#[path = "../../../src/metal.rs"]
mod metal;
use metal::*;
use objc2_metal::*;

mod f16;
mod tree;
use f16::*;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PArgs { nr: u32, nk: u32, mode: u32, pad: u32 }

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 { ((self.u() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
}

fn slice<T>(b: &Buf, n: usize) -> &mut [T] { unsafe { std::slice::from_raw_parts_mut(b.contents().as_ptr().cast::<T>(), n) } }

const HD: usize = 128; const ROWS: usize = 16; const AK: usize = 32;

fn run_qk(gpu: &Gpu, q: &[u16], k: &[u16], ntg: usize, nr: usize, nk: usize) -> Vec<f32> {
    let qb = gpu.buffer(ntg * ROWS * HD * 2); let kb = gpu.buffer(ntg * AK * HD * 2); let sb = gpu.buffer(ntg * ROWS * AK * 4);
    slice::<u16>(&qb, q.len()).copy_from_slice(q); slice::<u16>(&kb, k.len()).copy_from_slice(k);
    let a = PArgs { nr: nr as u32, nk: nk as u32, ..Default::default() };
    let cb = gpu.cmd(); let e = Enc::new(&cb);
    e.buf(&qb, 0, 0); e.buf(&kb, 0, 1); e.buf(&sb, 0, 2); e.bytes(&a, 5);
    e.pso(&gpu.pso("p_qk")); e.dispatch((ntg, 1, 1), 32); e.end(); cb.commit(); cb.waitUntilCompleted();
    slice::<f32>(&sb, ntg * ROWS * AK).to_vec()
}

fn run_pv(gpu: &Gpu, p: &[f32], v: &[u16], o0: &[f32], ntg: usize, nr: usize, nk: usize) -> Vec<f32> {
    let pb = gpu.buffer(ntg * ROWS * AK * 4); let vb = gpu.buffer(ntg * AK * HD * 2); let ob = gpu.buffer(ntg * ROWS * HD * 4); let o0b = gpu.buffer(ntg * ROWS * HD * 4);
    slice::<f32>(&pb, p.len()).copy_from_slice(p); slice::<u16>(&vb, v.len()).copy_from_slice(v); slice::<f32>(&o0b, o0.len()).copy_from_slice(o0);
    let a = PArgs { nr: nr as u32, nk: nk as u32, ..Default::default() };
    let cb = gpu.cmd(); let e = Enc::new(&cb);
    e.buf(&pb, 0, 0); e.buf(&vb, 0, 1); e.buf(&ob, 0, 2); e.buf(&o0b, 0, 3); e.bytes(&a, 5);
    e.pso(&gpu.pso("p_pv")); e.dispatch((ntg, 1, 1), 32); e.end(); cb.commit(); cb.waitUntilCompleted();
    slice::<f32>(&ob, ntg * ROWS * HD).to_vec()
}

// candidate reductions of exact terms t[0..n]
fn seq(t: &[f32]) -> f32 { let mut a = 0f32; for &x in t { a += x; } a }
fn seq_rev(t: &[f32]) -> f32 { let mut a = 0f32; for &x in t.iter().rev() { a += x; } a }
fn pairwise(t: &[f32]) -> f32 { if t.len() == 1 { t[0] } else { let h = t.len() / 2; pairwise(&t[..h]) + pairwise(&t[h..]) } }
fn strided(t: &[f32], w: usize, tree: bool) -> f32 {
    let mut acc = vec![0f32; w];
    for (i, &x) in t.iter().enumerate() { acc[i % w] += x; }
    if tree { pairwise(&acc) } else { seq(&acc) }
}
fn blocked(t: &[f32], w: usize, inner_tree: bool, outer_tree: bool) -> f32 {
    let parts: Vec<f32> = t.chunks(w).map(|c| if inner_tree { pairwise(c) } else { seq(c) }).collect();
    if outer_tree { pairwise(&parts) } else { seq(&parts) }
}
fn exact64(t: &[f32]) -> f32 { let mut a = 0f64; for &x in t { a += x as f64; } a as f32 }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let src = std::fs::read_to_string("probe.metal").unwrap();
    let gpu = Gpu::new(&src, &["p_qk", "p_pv"]);
    match args.get(1).map(|s| s.as_str()) {
        Some("qk-rand") => {
            let ntg = 64; let mut rng = Rng(42);
            let q: Vec<u16> = (0..ntg * ROWS * HD).map(|_| f32_to_f16(rng.f() * 1.1)).collect();
            let k: Vec<u16> = (0..ntg * AK * HD).map(|_| f32_to_f16(rng.f() * 0.9)).collect();
            let s = run_qk(&gpu, &q, &k, ntg, 16, 32);
            let s1 = run_qk(&gpu, &q, &k, ntg, 1, 32);
            let mut same1 = 0; for t in 0..ntg { for c in 0..AK { if s[(t * ROWS) * AK + c].to_bits() == s1[(t * ROWS) * AK + c].to_bits() { same1 += 1; } } }
            println!("row0 nr=1 vs nr=16 identical: {same1}/{}", ntg * AK);
            println!("row1 with nr=1: {:?}", &s1[AK..AK + 4]);
            type Cand = (&'static str, Box<dyn Fn(&[f32]) -> f32>);
            let mut cands: Vec<Cand> = vec![
                ("seq", Box::new(seq)), ("seq_rev", Box::new(seq_rev)), ("pairwise", Box::new(pairwise)), ("exact64", Box::new(exact64)),
            ];
            for w in [2usize, 4, 8, 16, 32, 64] {
                cands.push((Box::leak(format!("strided{w}-seq").into_boxed_str()), Box::new(move |t| strided(t, w, false))));
                cands.push((Box::leak(format!("strided{w}-tree").into_boxed_str()), Box::new(move |t| strided(t, w, true))));
                for (it, ot) in [(false, false), (false, true), (true, false), (true, true)] {
                    cands.push((Box::leak(format!("blocked{w}-in{}-out{}", if it {"tree"} else {"seq"}, if ot {"tree"} else {"seq"}).into_boxed_str()), Box::new(move |t| blocked(t, w, it, ot))));
                }
            }
            let mut hits = vec![0usize; cands.len()]; let mut n = 0;
            let mut maxd = 0u32;
            for t in 0..ntg { for r in 0..ROWS { for c in 0..AK {
                let terms: Vec<f32> = (0..HD).map(|d| f16_to_f32(q[(t * ROWS + r) * HD + d]) * f16_to_f32(k[(t * AK + c) * HD + d])).collect();
                let got = s[(t * ROWS + r) * AK + c];
                for (ci, (_, f)) in cands.iter().enumerate() { if f(&terms).to_bits() == got.to_bits() { hits[ci] += 1; } }
                let e = exact64(&terms); maxd = maxd.max((e.to_bits() as i64 - got.to_bits() as i64).unsigned_abs() as u32);
                n += 1;
            } } }
            for (ci, (name, _)) in cands.iter().enumerate() { println!("{name:28} {}/{n}", hits[ci]); }
            println!("max ulp distance from exact64: {maxd}");
        }
        Some("qk-struct") => {
            // P2: single product a*b at dim i
            let ntg = 64; let mut rng = Rng(7);
            let mut q = vec![0u16; ntg * ROWS * HD]; let mut k = vec![0u16; ntg * AK * HD];
            let mut want = vec![0f64; ntg * ROWS * AK];
            let mut qa = vec![0f32; ntg * ROWS]; let mut kb = vec![0f32; ntg * AK];
            for t in 0..ntg { let i = (rng.u() % 128) as usize;
                for r in 0..ROWS { let a = f32_to_f16(rng.f() * 3.0); q[(t * ROWS + r) * HD + i] = a; qa[t * ROWS + r] = f16_to_f32(a); }
                for c in 0..AK { let b = f32_to_f16(rng.f() * 3.0); k[(t * AK + c) * HD + i] = b; kb[t * AK + c] = f16_to_f32(b); }
                for r in 0..ROWS { for c in 0..AK { want[(t * ROWS + r) * AK + c] = qa[t * ROWS + r] as f64 * kb[t * AK + c] as f64; } } }
            let s = run_qk(&gpu, &q, &k, ntg, 16, 32);
            let mut exact = 0; let mut halfr = 0; let mut n = 0; let mut shown = 0;
            for i in 0..s.len() { n += 1; let w = want[i] as f32; if s[i].to_bits() == w.to_bits() { exact += 1; } if s[i].to_bits() == f16_to_f32(f32_to_f16(w)).to_bits() { halfr += 1; }
                if s[i].to_bits() != w.to_bits() && shown < 8 { shown += 1; println!("got {:e} ({:08x}) want {:e} ({:08x})", s[i], s[i].to_bits(), w, w.to_bits()); } }
            println!("single product: exact-f32 {exact}/{n}, equals half-rounded {halfr}/{n}");
            // P3: two terms B at i, s at j, with q=1 at i and j; scan ratio
            let mut q = vec![0u16; ntg * ROWS * HD]; let mut k = vec![0u16; ntg * AK * HD];
            for t in 0..ntg { for r in 0..ROWS { q[(t * ROWS + r) * HD + (t % 128)] = f32_to_f16(1.0); q[(t * ROWS + r) * HD + ((t + 1 + r) % 128)] = f32_to_f16(1.0); }
                for c in 0..AK { for d in 0..HD { k[(t * AK + c) * HD + d] = f32_to_f16((2.0f32).powi(-(c as i32) + 8)); } k[(t * AK + c) * HD + (t % 128)] = f32_to_f16(256.0 * 1.5); } }
            let s = run_qk(&gpu, &q, &k, ntg, 16, 32);
            for c in 0..AK { let w = 384.0f64 + (2.0f64).powi(-(c as i32) + 8); let g = s[c]; print!("c={c} got-384={:e} want {:e}; ", g as f64 - 384.0, w - 384.0); if c % 2 == 1 { println!(); } }
            let mut bad = 0; for t in 0..ntg { for r in 0..ROWS { for c in 0..AK { if s[(t * ROWS + r) * AK + c].to_bits() != s[c].to_bits() { bad += 1; } } } } println!("position-dependence mismatches: {bad}");
        }
        Some("qk-tree") => tree::qk_tree(&gpu),
        Some("pv-tree") => tree::pv_tree(&gpu),
        Some("verify") => tree::verify_models(&gpu),
        _ => println!("usage"),
    }
}
