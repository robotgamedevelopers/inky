pub fn f16_to_f32(h: u16) -> f32 {
    let s = (h >> 15) as u32; let e = ((h >> 10) & 0x1F) as u32; let m = (h & 0x3FF) as u32;
    let bits = if e == 0 {
        if m == 0 { s << 31 } else {
            let mut e2 = 127 - 15 + 1; let mut m2 = m;
            while m2 & 0x400 == 0 { m2 <<= 1; e2 -= 1; }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3FF) << 13)
        }
    } else if e == 31 { (s << 31) | 0x7F80_0000 | (m << 13) } else { (s << 31) | ((e + 112) << 23) | (m << 13) };
    f32::from_bits(bits)
}
pub fn f32_to_f16(x: f32) -> u16 {
    // round to nearest even
    let b = x.to_bits(); let s = ((b >> 16) & 0x8000) as u16; let e = ((b >> 23) & 0xFF) as i32; let m = b & 0x7F_FFFF;
    if e == 255 { return s | 0x7C00 | if m != 0 { 0x200 } else { 0 }; }
    let e2 = e - 127 + 15;
    if e2 >= 31 { return s | 0x7C00; }
    if e2 <= 0 {
        if e2 < -10 { return s; }
        let m2 = m | 0x80_0000; let shift = (14 - e2) as u32;
        let mut h = (m2 >> shift) as u16; let rem = m2 & ((1 << shift) - 1); let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) { h += 1; }
        return s | h;
    }
    let mut h = ((e2 as u16) << 10) | ((m >> 13) as u16); let rem = m & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) { h += 1; }
    s | h
}
