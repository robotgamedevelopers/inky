// ======================= Neutrino-2 packed experts: multiply by trellis-coded weights without expanding them =======================
// Appended after kernels.metal and prefill.metal (uses MoeGemmHArgs, E, FF from there).
//
// Format. Rows come in tiles of 32, one row a lane. A row is cut into chunks of 16 steps, a step being 4 consecutive weights and `rate`
// bits (4..8, one rate an expert and matrix). A chunk is 2 rate bytes a row: 8 (16 at rate 8), then 4, then 2, each piece stored for rows
// 0..31 before the next. Its 32-bit words, read high bit first, are the bit stream. 9 chunks are one stream. The state of a step is the 16
// bits ending with its own; the first steps of a stream take the missing ones from the stream's end. A 16-bit hash of the state picks a row
// of a 1024 x 4 signed byte table (4 KiB), a rotation and four signs. Weight = byte / 32 * the output row's scale.
//
// Gate/up: 1152 gate rows, then the 1152 up rows. At 24 lanes an expert has about two tokens, so the weights' decode, not the
// multiplies, is what costs: these kernels take 8 tokens a pass (the tensor unit's smallest tile) or fewer in plain arithmetic.
struct N2MoeArgs { MoeGemmHArgs g; uint meta_lo, meta_hi, al_lo, al_hi; uint pay_lo, pay_hi, which, pad; };   // which: 0 gate/up, 1 down

template <uint R> struct N2Pieces { static constant constexpr uint n0 = R == 8 ? 16 : 8, n1 = (R & 7) >= 6 ? 4 : R == 5 ? 2 : 0, n2 = R == 7 ? 2 : 0; };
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
    if (TB == 2) return uint4(tab[st.x], tab[st.y], tab[st.z], tab[st.w]);   // whole 65536 x 4 state table, 256 KB
    const ushort4 h = n2_hash(st);
    uint4 y;
    if (TB == 0) {
        y = uint4(tab[h.x & 1023], tab[h.y & 1023], tab[h.z & 1023], tab[h.w & 1023]);
        y = rotate(y, (32u - (uint4(h >> 14) << 3)) & 31u);
    } else {
        const ushort4 ix = (h & 1023) | ((h >> 14) << 10);
        y = uint4(tab[ix.x], tab[ix.y], tab[ix.z], tab[ix.w]);
    }
    if (TB == 3) {                                                              // table bytes are value + 128
        uint4 b = uint4(h >> 10) & 15u; b |= b << 14; b |= b << 7; b &= 0x01010101u;
        return ((y ^ ((b << 8) - b)) + b) ^ 0x80808080u;
    }
    if (TB == 4) return y;                                                      // probe: no signs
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
inline half n2_situ(float gt, float up, float aw, constant MoeGemmHArgs & a) {
    const float su = a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up;
    return half((aw * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su);
}

// ---- plain arithmetic: lane = row, TT tokens a pass. P: matrices a lane walks together (gate and up: 2, down: 1)
template <uint R, int TT, int TB, int SITU, typename TAB>
inline void n2_pass_alu(device float * A, constant MoeGemmHArgs & a, device const uchar * we, device const half * al, uint tile, uint tok, ushort lane, TAB tab) {
    constexpr int P = SITU ? 2 : 1;
    const uint K = a.K, nc = K / 64, cb = 64 * R, tb = nc * cb;
    device const half * x = (device const half *) (A + a.xh_off) + (ulong) tok * K;
    float sum[P][TT];
    uint prev[P];
    #pragma unroll
    for (int p = 0; p < P; p++) for (int t = 0; t < TT; t++) sum[p][t] = 0;
    for (uint c = 0; c < nc; c++) {
        half4 xv[16][TT];
        #pragma unroll
        for (int t = 0; t < TT; t++) for (uint u = 0; u < 16; u++) xv[u][t] = ((device const half4 *) (x + t * K + c * 64))[u];
        #pragma unroll
        for (int p = 0; p < P; p++) {
            device const uchar * base = we + (ulong) (tile + p * (FF / 32)) * tb;
            uint w[4]; uint4 o[4];
            if (c % 9 == 0) { n2_words<R>(base + (c + 8) * cb, lane, w); prev[p] = n2_tail<R>(w); }
            n2_words<R>(base + c * cb, lane, w);
            n2_chunk<R, TB>(prev[p], w, tab, o);
            prev[p] = n2_tail<R>(w);
            #pragma unroll
            for (uint u = 0; u < 16; u++) {
                const float4 v = float4(as_type<char4>(o[u / 4][u % 4]));
                #pragma unroll
                for (int t = 0; t < TT; t++) {
                    const float4 z = float4(xv[u][t]);
                    sum[p][t] = fma(v.w, z.w, fma(v.z, z.z, fma(v.y, z.y, fma(v.x, z.x, sum[p][t]))));
                }
            }
        }
    }
    const uint row = tile * 32 + lane;
    const float s0 = float(al[row]) * (1.0f / 32.0f);
    #pragma unroll
    for (int t = 0; t < TT; t++) {
        if (SITU) ((device half *) (A + a.out_off))[(ulong) (tok + t) * FF + row] = n2_situ(sum[0][t] * s0, sum[P - 1][t] * (float(al[FF + row]) * (1.0f / 32.0f)), A[a.aw_off + tok + t], a);
        else ((device half *) (A + a.out_off))[(ulong) (tok + t) * a.ldo + row] = half(sum[0][t] * s0);
    }
}
// floor: decode only, no multiply
template <uint R, int TB, int SITU, typename TAB>
inline void n2_tile_floor(device float * A, constant MoeGemmHArgs & a, device const uchar * we, uint tile, uint as0, ushort lane, TAB tab) {
    constexpr int P = SITU ? 2 : 1;
    const uint nc = a.K / 64, cb = 64 * R, tb = nc * cb; uint prev[P]; uint4 acc = 0;
    for (uint c = 0; c < nc; c++)
        #pragma unroll
        for (int p = 0; p < P; p++) {
            device const uchar * base = we + (ulong) (tile + p * (FF / 32)) * tb; uint w[4]; uint4 o[4];
            if (c % 9 == 0) { n2_words<R>(base + (c + 8) * cb, lane, w); prev[p] = n2_tail<R>(w); }
            n2_words<R>(base + c * cb, lane, w); n2_chunk<R, TB>(prev[p], w, tab, o); prev[p] = n2_tail<R>(w);
            acc = acc * 3 + (o[0] ^ o[1] ^ o[2] ^ o[3]);
        }
    ((device half *) (A + a.out_off))[(ulong) as0 * a.ldo + tile * 32 + lane] = half(((acc.x ^ acc.y ^ acc.z ^ acc.w) & 255) * 0.001f);
}
// floor of the floor: read the bytes only
template <uint R, int SITU>
inline void n2_tile_read(device float * A, constant MoeGemmHArgs & a, device const uchar * we, uint tile, uint as0, ushort lane) {
    constexpr int P = SITU ? 2 : 1;
    const uint nc = a.K / 64, cb = 64 * R, tb = nc * cb; uint acc = 0;
    for (uint c = 0; c < nc; c++) for (int p = 0; p < P; p++) { uint w[4] = {0, 0, 0, 0}; n2_words<R>(we + (ulong) (tile + p * (FF / 32)) * tb + c * cb, lane, w); acc = acc * 3 + (w[0] ^ w[1] ^ w[2] ^ w[3]); }
    ((device half *) (A + a.out_off))[(ulong) as0 * a.ldo + tile * 32 + lane] = half((acc & 255) * 0.001f);
}
template <uint R, int TB, int SITU, typename TAB>
inline void n2_tile_alu(device float * A, constant MoeGemmHArgs & a, device const uchar * we, device const half * al, uint tile, uint as0, uint cnt, ushort lane, TAB tab) {
    uint t = 0;
    for (; t + 4 <= cnt; t += 4) n2_pass_alu<R, 4, TB, SITU>(A, a, we, al, tile, as0 + t, lane, tab);
    switch (cnt - t) {
        case 3: n2_pass_alu<R, 3, TB, SITU>(A, a, we, al, tile, as0 + t, lane, tab); break;
        case 2: n2_pass_alu<R, 2, TB, SITU>(A, a, we, al, tile, as0 + t, lane, tab); break;
        case 1: n2_pass_alu<R, 1, TB, SITU>(A, a, we, al, tile, as0 + t, lane, tab); break;
        default: break;
    }
}
#ifndef NO_MPP
// ---- tensor unit: each lane decodes 64 weights of its row into a 32 x 64 byte tile in threadgroup memory, the simdgroup multiplies it
// with up to TM tokens
template <uint R, int TM, int TB, int SITU, int DG, typename TAB>
inline void n2_tile_mpp(device float * A, constant MoeGemmHArgs & a, device const uchar * we, device const half * al, uint tile, uint as0, uint cnt, ushort lane,
                        TAB tab, threadgroup int8_t * sa) {
    constexpr int P = SITU ? 2 : 1;
    const uint K = a.K, nc = K / 64, cb = 64 * R, tb = nc * cb;
    typedef mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TM, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> MM;
    for (uint g0 = 0; g0 < cnt; g0 += TM) {
        const int nt = min(TM, (int) (cnt - g0));
        MM mm;
        auto tX = tensor((device half *) (A + a.xh_off) + (ulong) (as0 + g0) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
        auto t0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(64, 32));
        auto t1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(sa + (P - 1) * 2048, dextents<int32_t, 2>(64, 32));
        auto c0 = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(t0), float>();
        auto c1 = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(t1), float>();
        uint prev[P];
        for (uint c = 0; c < nc; c++) {
            #pragma unroll
            for (int p = 0; p < P; p++) {
                if (DG == 2 && c) continue;
                device const uchar * base = we + (ulong) (tile + p * (FF / 32)) * tb;
                uint w[4]; uint4 o[4];
                if (c % 9 == 0) { n2_words<R>(base + (c + 8) * cb, lane, w); prev[p] = n2_tail<R>(w); }
                n2_words<R>(base + c * cb, lane, w);
                n2_chunk<R, TB>(prev[p], w, tab, o);
                prev[p] = n2_tail<R>(w);
                threadgroup uint4 * d = (threadgroup uint4 *) (sa + p * 2048 + lane * 64);
                d[0] = o[0]; d[1] = o[1]; d[2] = o[2]; d[3] = o[3];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = tX.slice(c * 64, 0);
            if (DG != 1 || c == 0) { mm.run(sx, t0, c0); if (SITU) mm.run(sx, t1, c1); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float * f0 = (threadgroup float *) sa, * f1 = f0 + 32 * TM;
        auto o0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(f0, dextents<int32_t, 2>(32, TM));
        auto o1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(f1, dextents<int32_t, 2>(32, TM));
        c0.store(o0); if (SITU) c1.store(o1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = tile * 32 + lane;
        const float s0 = float(al[row]) * (1.0f / 32.0f), s1 = SITU ? float(al[FF + row]) * (1.0f / 32.0f) : 0.0f;
        for (int t = 0; t < nt; t++) {
            if (SITU) ((device half *) (A + a.out_off))[(ulong) (as0 + g0 + t) * FF + row] = n2_situ(f0[t * 32 + lane] * s0, f1[t * 32 + lane] * s1, A[a.aw_off + as0 + g0 + t], a);
            else ((device half *) (A + a.out_off))[(ulong) (as0 + g0 + t) * a.ldo + row] = half(f0[t * 32 + lane] * s0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif
template <uint R, int TM, int TB, int SITU, typename TAB>
inline void n2_tile_lr(device float * A, constant MoeGemmHArgs & a, device const uchar * we, device const half * al, uint tile, uint as0, uint cnt, ushort lane,
                       TAB tab, threadgroup int8_t * sa) {
    constexpr int P = SITU ? 2 : 1;
    const uint K = a.K, nc = K / 64, cb = 64 * R, tb = nc * cb;
    typedef mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(TM, 32 * P, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> MM;
    for (uint g0 = 0; g0 < cnt; g0 += TM) {
        const int nt = min(TM, (int) (cnt - g0));
        MM mm;
        auto tX = tensor((device half *) (A + a.xh_off) + (ulong) (as0 + g0) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
        auto t0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(64, 32 * P));
        auto c0 = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(t0), float>();
        uint prev[P];
        for (uint c = 0; c < nc; c++) {
            #pragma unroll
            for (int p = 0; p < P; p++) {
                device const uchar * base = we + (ulong) (tile + p * (FF / 32)) * tb;
                uint w[4];
                if (c % 9 == 0) { n2_words<R>(base + (c + 8) * cb, lane, w); prev[p] = n2_tail<R>(w); }
                n2_words<R>(base + c * cb, lane, w);
                threadgroup uint4 * d = (threadgroup uint4 *) (sa + p * 2048 + lane * 64);
                d[0] = n2_code<TB>(n2_states4<R, 0>(prev[p], w), tab); d[1] = n2_code<TB>(n2_states4<R, 1>(prev[p], w), tab);
                d[2] = n2_code<TB>(n2_states4<R, 2>(prev[p], w), tab); d[3] = n2_code<TB>(n2_states4<R, 3>(prev[p], w), tab);
                prev[p] = n2_tail<R>(w);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto sx = tX.slice(c * 64, 0);
            mm.run(sx, t0, c0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup float * f0 = (threadgroup float *) sa;
        auto o0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(f0, dextents<int32_t, 2>(32 * P, TM));
        c0.store(o0);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = tile * 32 + lane;
        const float s0 = float(al[row]) * (1.0f / 32.0f), s1 = SITU ? float(al[FF + row]) * (1.0f / 32.0f) : 0.0f;
        for (int t = 0; t < nt; t++) {
            if (SITU) ((device half *) (A + a.out_off))[(ulong) (as0 + g0 + t) * FF + row] = n2_situ(f0[t * 32 * P + lane] * s0, f0[t * 32 * P + 32 + lane] * s1, A[a.aw_off + as0 + g0 + t], a);
            else ((device half *) (A + a.out_off))[(ulong) (as0 + g0 + t) * a.ldo + row] = half(f0[t * 32 + lane] * s0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
// one rate a kernel. LR 0: as before; 1: codewords stored as they are made, gate and up in one tensor tile
template <uint R, int LR, int SITU>
kernel void k_n2_one(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant uint * tab [[buffer(3)]],
                     constant N2MoeArgs & na [[buffer(5)]], uint2 tgq [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constant MoeGemmHArgs & a = na.g;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.y * 4;
    const uint e = tl[0];
    device const uint * mt = (device const uint *) (W + (ulong(na.meta_hi) << 32 | na.meta_lo)) + e * 4;
    device const uchar * we = W + (ulong(na.pay_hi) << 32 | na.pay_lo) + mt[2 + na.which];
    device const half * al = (device const half *) (W + (ulong(na.al_hi) << 32 | na.al_lo)) + e * E;
    threadgroup int8_t sa[2048 * (SITU ? 2 : 1)] __attribute__((aligned(16)));
    if (LR == 2) n2_tile_mpp<R, 8, 3, SITU, 1>(A, a, we, al, tgq.x, tl[1], tl[2], lane, tab, sa); else if (LR) n2_tile_lr<R, 8, 3, SITU>(A, a, we, al, tgq.x, tl[1], tl[2], lane, tab, sa); else n2_tile_mpp<R, 8, 3, SITU, 0>(A, a, we, al, tgq.x, tl[1], tl[2], lane, tab, sa);
}
#define N2_ONE(R, LR) template [[host_name("k_n2_one" #LR "_" #R "_gu")]] kernel void k_n2_one<R, LR, 1>(device const uchar *, device float *, constant uint *, constant N2MoeArgs &, uint2, ushort); \
 template [[host_name("k_n2_one" #LR "_" #R "_dn")]] kernel void k_n2_one<R, LR, 0>(device const uchar *, device float *, constant uint *, constant N2MoeArgs &, uint2, ushort);
N2_ONE(4, 0) N2_ONE(5, 0) N2_ONE(6, 0) N2_ONE(7, 0) N2_ONE(8, 0) N2_ONE(4, 1) N2_ONE(5, 1) N2_ONE(6, 1) N2_ONE(7, 1) N2_ONE(8, 1) N2_ONE(4, 2) N2_ONE(5, 2) N2_ONE(6, 2) N2_ONE(7, 2) N2_ONE(8, 2)
// producer and consumer: simdgroup 0 decodes chunk c while simdgroup 1 multiplies chunk c - 1; two buffers. 64 threads. CK: weights a step (64 or 128)
template <uint R, uint CK, int SITU>
kernel void k_n2_pc(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant uint * tab [[buffer(3)]],
                    constant N2MoeArgs & na [[buffer(5)]], uint2 tgq [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constant MoeGemmHArgs & a = na.g;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    device const uint * mt = (device const uint *) (W + (ulong(na.meta_hi) << 32 | na.meta_lo)) + e * 4;
    device const uchar * we = W + (ulong(na.pay_hi) << 32 | na.pay_lo) + mt[2 + na.which];
    device const half * al = (device const half *) (W + (ulong(na.al_hi) << 32 | na.al_lo)) + e * E;
    constexpr int P = SITU ? 2 : 1, TM = 8, Q = CK / 64;
    threadgroup int8_t sa[2][32 * CK * P] __attribute__((aligned(16)));
    const uint K = a.K, nc = K / CK, cb = 64 * R, tb = K / 64 * cb, tile = tgq.x;
    using namespace mpp::tensor_ops;
    typedef matmul2d<matmul2d_descriptor(TM, 32 * P, CK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> MM;
    for (uint g0 = 0; g0 < cnt; g0 += TM) {
        const int nt = min(TM, (int) (cnt - g0));
        if (sg == 0) {
            uint prev[P];
            for (uint c = 0; c < nc; c++) {
                #pragma unroll
                for (int p = 0; p < P; p++) {
                    device const uchar * base = we + (ulong) (tile + p * (FF / 32)) * tb;
                    #pragma unroll
                    for (uint q = 0; q < Q; q++) {
                        const uint cc = c * Q + q; uint w[4];
                        if (cc % 9 == 0) { n2_words<R>(base + (cc + 8) * cb, lane, w); prev[p] = n2_tail<R>(w); }
                        n2_words<R>(base + cc * cb, lane, w);
                        threadgroup uint4 * d = (threadgroup uint4 *) (sa[c & 1] + p * 32 * CK + lane * CK + q * 64);
                        d[0] = n2_code<3>(n2_states4<R, 0>(prev[p], w), tab); d[1] = n2_code<3>(n2_states4<R, 1>(prev[p], w), tab);
                        d[2] = n2_code<3>(n2_states4<R, 2>(prev[p], w), tab); d[3] = n2_code<3>(n2_states4<R, 3>(prev[p], w), tab);
                        prev[p] = n2_tail<R>(w);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            MM mm;
            auto tX = tensor((device half *) (A + a.xh_off) + (ulong) (as0 + g0) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
            auto t0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(sa[0], dextents<int32_t, 2>(CK, 32 * P));
            auto t1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(sa[1], dextents<int32_t, 2>(CK, 32 * P));
            auto c0 = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(t0), float>();
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint c = 0; c < nc; c++) {
                auto sx = tX.slice(c * CK, 0);
                if (c & 1) mm.run(sx, t1, c0); else mm.run(sx, t0, c0);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            threadgroup float * f0 = (threadgroup float *) sa[0];
            auto o0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(f0, dextents<int32_t, 2>(32 * P, TM));
            c0.store(o0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint row = tile * 32 + lane;
            const float s0 = float(al[row]) * (1.0f / 32.0f), s1 = SITU ? float(al[FF + row]) * (1.0f / 32.0f) : 0.0f;
            for (int t = 0; t < nt; t++) {
                if (SITU) ((device half *) (A + a.out_off))[(ulong) (as0 + g0 + t) * FF + row] = n2_situ(f0[t * 32 * P + lane] * s0, f0[t * 32 * P + 32 + lane] * s1, A[a.aw_off + as0 + g0 + t], a);
                else ((device half *) (A + a.out_off))[(ulong) (as0 + g0 + t) * a.ldo + row] = half(f0[t * 32 + lane] * s0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#define N2_PC(R, CK) template [[host_name("k_n2_pc" #CK "_" #R "_gu")]] kernel void k_n2_pc<R, CK, 1>(device const uchar *, device float *, constant uint *, constant N2MoeArgs &, uint2, ushort, ushort); \
 template [[host_name("k_n2_pc" #CK "_" #R "_dn")]] kernel void k_n2_pc<R, CK, 0>(device const uchar *, device float *, constant uint *, constant N2MoeArgs &, uint2, ushort, ushort);
N2_PC(4, 64) N2_PC(5, 64) N2_PC(6, 64) N2_PC(7, 64) N2_PC(8, 64) N2_PC(4, 128) N2_PC(5, 128) N2_PC(6, 128) N2_PC(7, 128) N2_PC(8, 128)
// AP 0: plain arithmetic; 8, 16: tensor unit with that many tokens a tile. Grid (row tiles, experts), 32 threads.
template <int AP, int TB, int SITU>
kernel void k_n2_moe(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant uint * tab [[buffer(3)]],
                     constant N2MoeArgs & na [[buffer(5)]], uint2 tgq0 [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constant MoeGemmHArgs & a = na.g;
    const uint2 tgq = tgq0;
    if (tgq.y >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.y * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2];
    device const uint * mt = (device const uint *) (W + (ulong(na.meta_hi) << 32 | na.meta_lo)) + e * 4;
    device const uchar * we = W + (ulong(na.pay_hi) << 32 | na.pay_lo) + mt[2 + na.which];
    device const half * al = (device const half *) (W + (ulong(na.al_hi) << 32 | na.al_lo)) + e * E;
    threadgroup int8_t sa[AP && AP != 100 && AP != 101 ? 2048 * (SITU ? 2 : 1) : 16] __attribute__((aligned(16)));
#ifndef NO_MPP
#define N2_GO(R) if (AP == 100) n2_tile_floor<R, TB, SITU>(A, a, we, al ? tgq.x : tgq.x, as0, lane, tab); else if (AP == 101) n2_tile_read<R, SITU>(A, a, we, tgq.x, as0, lane); else if (AP) n2_tile_mpp<R, (AP == 16) ? 16 : 8, TB, SITU, AP == 108 ? 1 : AP == 208 ? 2 : 0>(A, a, we, al, tgq.x, as0, cnt, lane, tab, sa); else n2_tile_alu<R, TB, SITU>(A, a, we, al, tgq.x, as0, cnt, lane, tab);
#else
#define N2_GO(R) n2_tile_alu<R, TB, SITU>(A, a, we, al, tgq.x, as0, cnt, lane, tab);
#endif
    switch (mt[na.which]) {
        case 4: N2_GO(4) break;
        case 5: N2_GO(5) break;
        case 6: N2_GO(6) break;
        case 7: N2_GO(7) break;
        default: N2_GO(8) break;
    }
}
#define N2_MOE(AP, TB) \
    template [[host_name("k_n2_moe_" #AP "_" #TB "_gu")]] kernel void k_n2_moe<AP, TB, 1>(device const uchar *, device float *, constant uint *, constant N2MoeArgs &, uint2, ushort); \
    template [[host_name("k_n2_moe_" #AP "_" #TB "_dn")]] kernel void k_n2_moe<AP, TB, 0>(device const uchar *, device float *, constant uint *, constant N2MoeArgs &, uint2, ushort);
N2_MOE(0, 0) N2_MOE(0, 1) N2_MOE(0, 2) N2_MOE(0, 3) N2_MOE(100, 0) N2_MOE(100, 1) N2_MOE(100, 2) N2_MOE(100, 3) N2_MOE(100, 4) N2_MOE(101, 0) N2_MOE(108, 1) N2_MOE(208, 1)
#ifndef NO_MPP
N2_MOE(8, 0) N2_MOE(8, 1) N2_MOE(8, 2) N2_MOE(8, 3) N2_MOE(16, 0) N2_MOE(16, 1)
#endif

// Unpack one expert matrix to bytes, for checks against the reference decoder: X[row][K]. Grid (row tiles, 1).
kernel void k_n2_unpack(device const uchar * W [[buffer(0)]], constant uint * tab [[buffer(3)]], device uint4 * X [[buffer(4)]],
                        constant N2MoeArgs & na [[buffer(5)]], uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const uint * mt = (device const uint *) (W + (ulong(na.meta_hi) << 32 | na.meta_lo)) + na.pad * 4;
    const uint R = mt[na.which], nc = na.g.K / 64;
    device const uchar * base = W + (ulong(na.pay_hi) << 32 | na.pay_lo) + mt[2 + na.which] + (ulong) tile * nc * 64 * R;
    uint prev = 0;
    for (uint c = 0; c < nc; c++) {
        uint w[4]; uint4 o[4];
#define N2_UN(R) if (c % 9 == 0) { n2_words<R>(base + (c + 8) * 64 * R, lane, w); prev = n2_tail<R>(w); } n2_words<R>(base + c * 64 * R, lane, w); n2_chunk<R, 0>(prev, w, tab, o); prev = n2_tail<R>(w);
        switch (R) { case 4: { N2_UN(4) } break; case 5: { N2_UN(5) } break; case 6: { N2_UN(6) } break; case 7: { N2_UN(7) } break; default: { N2_UN(8) } break; }
        device uint4 * d = X + ((ulong) (tile * 32 + lane) * nc + c) * 4;
        d[0] = o[0]; d[1] = o[1]; d[2] = o[2]; d[3] = o[3];
    }
}
