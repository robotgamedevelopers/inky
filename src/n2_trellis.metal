// ======================= decoder of the packed format's trellis code =======================
// Rows come in tiles of 32, one row a lane. A row is cut into chunks of 16 steps, a step being 4 consecutive weights and `R` bits (4..8).
// A chunk is 2 R bytes a row: 8 (16 at R = 8), then 4, then 2, each piece stored for rows 0..31 before the next. Its 32-bit words, read
// high bit first, are the bit stream. 9 chunks are one stream. The state of a step is the 16 bits ending with its own; the first steps of a
// stream take the missing ones from the stream's end. A 16-bit hash of the state picks a row of a 1024 x 4 signed byte table, a rotation
// and four signs. Weight = byte / 32 * TRELLIS_GAIN * the output row's scale. The host defines TRELLIS_GAIN.
// The 2 R bytes of one row of a chunk as 32-bit words, first bit on top; a last halfword sits in the high half.
template <uint R>
inline void n2_words(device const uchar * p, ushort lane, thread uint * w) {
    if (R == 8) { const uint4 q = *(device const uint4 *) (p + lane * 16); w[0] = q.x; w[1] = q.y; w[2] = q.z; w[3] = q.w; return; }
    const uint2 q = *(device const uint2 *) (p + lane * 8); w[0] = q.x; w[1] = q.y;
    if (R == 6 || R == 7) w[2] = *(device const uint *) (p + 256 + lane * 4);
    if (R == 5) w[2] = uint(*(device const ushort *) (p + 256 + lane * 2)) << 16;
    if (R == 7) w[3] = uint(*(device const ushort *) (p + 384 + lane * 2)) << 16;
}
// last 16 bits of a row of a chunk
template <uint R> inline uint n2_tail(thread const uint * w) { return (R == 5 ? w[2] >> 16 : R == 7 ? w[3] >> 16 : w[R / 2 - 1]) & 0xFFFFu; }
// state of step I (0..15): bits [(I + 1) R - 16, (I + 1) R) of the chunk; `prev` holds the 16 bits before it
template <uint R, uint I>
inline ushort n2_state(uint prev, thread const uint * w) {
    constexpr uint e = (I + 1) * R;                      // end bit
    if (e < 16) return ushort((prev << e) | (w[0] >> (32 - e)));
    constexpr uint b = e >= 16 ? e - 16 : 0, j = b / 32, o = b % 32;
    if (o <= 16) return ushort(w[j] >> (16 - o));
    return ushort((w[j] << ((o - 16) & 31)) | (w[(j + 1) & 3] >> ((48 - o) & 31)));
}
inline ushort4 n2_hash(ushort4 x) { x ^= x >> 8; x *= ushort(0x88b5); x ^= x >> 7; x *= ushort(0xdb2d); x ^= x >> 9; return x; }
// four codewords (16 weights) as bytes. TB 0: 1k table and a rotate; 1: 4k table (16 KiB) with the rotation folded in
template <int TB, typename TAB>
inline uint4 n2_code(ushort4 st, TAB tab) {
    const ushort4 h = n2_hash(st);
    uint4 y;
    if (TB == 0) {
        y = uint4(tab[h.x & 1023], tab[h.y & 1023], tab[h.z & 1023], tab[h.w & 1023]);
        y = rotate(y, (32u - (uint4(h >> 14) << 3)) & 31u);
    } else {
        const ushort4 ix = (h & 1023) | ((h >> 14) << 10);
        y = uint4(tab[ix.x], tab[ix.y], tab[ix.z], tab[ix.w]);
    }
    const uint4 one = ((uint4(h >> 10) & 15u) * 0x00204081u) & 0x01010101u;     // 1 in each byte to negate
    const uint4 z = y ^ (one * 0xFFu);
    return ((z & 0x7F7F7F7Fu) + one) ^ (z & 0x80808080u);                       // bytewise z + one
}
template <uint R, uint Q>
inline ushort4 n2_states4(uint prev, thread const uint * w) {
    return ushort4(n2_state<R, 4 * Q>(prev, w), n2_state<R, 4 * Q + 1>(prev, w), n2_state<R, 4 * Q + 2>(prev, w), n2_state<R, 4 * Q + 3>(prev, w));
}
template <uint R, int TB, typename TAB>
inline void n2_chunk(uint prev, thread const uint * w, TAB tab, thread uint4 * o) {
    o[0] = n2_code<TB>(n2_states4<R, 0>(prev, w), tab); o[1] = n2_code<TB>(n2_states4<R, 1>(prev, w), tab);
    o[2] = n2_code<TB>(n2_states4<R, 2>(prev, w), tab); o[3] = n2_code<TB>(n2_states4<R, 3>(prev, w), tab);
}
