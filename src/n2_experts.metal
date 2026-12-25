// ======================= experts of a packed weight file =======================
// Appended after kernels.metal and prefill.metal (uses E, FF, MoeGemmHArgs, DEC_* from there). TRELLIS_GAIN comes from the host.
//
// In the file an expert row is a bit stream, `rate` bits (4..8, one rate an expert and matrix) for every 4 consecutive weights. A 16-bit
// hash of the 16 bits ending with a step's own picks a row of a 1024 x 4 signed byte table, a rotation and four signs.
// Weight = byte / 32 * TRELLIS_GAIN * the output row's scale. Working that out per multiply costs more than it saves in reading, so
// `k_n2_exp_relay` does the window and the hash once, at load, and stores the rest as one 16-bit word a step (4 bits a weight):
//     table row | rotation << 10 | signs << 12
// with the sign of a zero weight cleared, so that negating a byte never carries into its neighbour.
//
// Word layout: blocks of 16 output rows (gate/up: 8 gate rows and the 8 matching up rows), a block K / 128 steps of 1 KiB, a step 32
// bytes a lane: 8 words of row r0, then 8 of row r0 + 8, at the k the lane owns in the right input of matmul2d(16, 16, 128, false, true)
// (see `k_moe_dec_rg`, whose layout `Engine::load` verifies). So a lane reads one run of memory and fills its registers from it.
#ifndef NO_MPP
struct N2RelayArgs { uint pay_lo, pay_hi, meta_lo, meta_hi, dst_lo, dst_hi, which, K; };   // which: 0 gate/up, 1 down

inline ushort4 n2_hash(ushort4 x) { x ^= x >> 8; x *= ushort(0x88b5); x ^= x >> 7; x *= ushort(0xdb2d); x ^= x >> 9; return x; }

// Grid (72 tiles of 32 rows, 128 experts), 32 threads: a lane walks one row. The file stores a tile as chunks of 16 steps, 2 rate bytes a
// row, split into pieces of 8 (16 at rate 8), 4 and 2 bytes, each piece for rows 0..31 before the next; its little-endian words hold the
// stream first bit on top. 9 chunks are one stream, and the first steps of a stream take their missing old bits from its end.
kernel void k_n2_exp_relay(device const uchar * W [[buffer(0)]], constant N2RelayArgs & a [[buffer(5)]], device ushort * X [[buffer(8)]],
                           constant packed_char4 * tab [[buffer(9)]], uint2 tgq [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint e = tgq.y, row = tgq.x * 32 + lane, nc = a.K / 64;
    device const uint * mt = (device const uint *) (W + (ulong(a.meta_hi) << 32 | a.meta_lo)) + e * 4;
    const uint R = mt[a.which], cb = 64 * R;
    device const uchar * base = W + (ulong(a.pay_hi) << 32 | a.pay_lo) + mt[2 + a.which] + (ulong) tgq.x * nc * cb;
    // block, row pair and half of the row in the word layout
    const bool up = a.which == 0 && row >= FF;
    const uint rr = up ? row - FF : row, blk = a.which == 0 ? rr / 8 : rr / 16, r0 = rr % 8, half2 = a.which == 0 ? uint(up) : (rr / 8) % 2;
    device ushort * out = X + (ulong(a.dst_hi) << 32 | a.dst_lo) / 2 + (ulong) e * (EXP_WORD_BYTES / 2) + (ulong) blk * (a.K / 128) * 512;
    const uint n0 = R == 8 ? 16 : 8, n1 = R == 5 ? 2 : (R == 6 || R == 7) ? 4 : 0, n2 = R == 7 ? 2 : 0;
    uint prev = 0;
    for (uint c = 0; c < nc; c++) {
        ushort u[17];                     // the 16 bits before the chunk, then its R halfwords, first bit on top
        for (uint pass = c % 9 == 0 ? 0 : 1; pass < 2; pass++) {
            device const uchar * p = base + (pass == 0 ? c + 8 : c) * cb;
            uint k = 1;
            for (uint i = 0; i < n0 / 4; i++) { const uint w = ((device const uint *) (p + lane * n0))[i]; u[k++] = ushort(w >> 16); u[k++] = ushort(w); }
            if (n1 == 4) { const uint w = ((device const uint *) (p + 32 * n0))[lane]; u[k++] = ushort(w >> 16); u[k++] = ushort(w); }
            if (n1 == 2) u[k++] = ((device const ushort *) (p + 32 * n0))[lane];
            if (n2 == 2) u[k++] = ((device const ushort *) (p + 32 * (n0 + n1)))[lane];
            if (pass == 0) prev = u[R];
        }
        u[0] = ushort(prev);
        prev = u[R];
        for (uint i = 0; i < 16; i++) {
            const uint b = (i + 1) * R, j = b / 16, o = b % 16;     // the state is 16 bits from bit b of u
            const ushort st = o ? ushort((uint(u[j]) << o) | (uint(u[j + 1]) >> (16 - o))) : u[j];
            const uint h = n2_hash(ushort4(st)).x, ix = (h & 1023) | ((h >> 14) << 10);
            uint s = (h >> 10) & 15;
            const char4 y = char4(tab[ix]);
            for (uint q = 0; q < 4; q++) if (y[q] == 0) s &= ~(1u << q);
            const uint step = c * 16 + i, in = step % 32, kq = in % 4;
            const uint ln = (kq & 1) | ((r0 & 3) << 1) | ((kq >> 1) << 3) | ((r0 >> 2) << 4);
            out[(step / 32) * 512 + ln * 16 + half2 * 8 + in / 4] = ushort(ix | (s << 12));
        }
    }
}

// Multiply. Grid (blocks of 16 rows, expert tiles), or the other way round with a.pad0 (the prefill router's grid), 32 threads. The words of
// a block are read and unpacked once for up to 16 NA tokens; larger tiles take more passes. a.w_* is the layer's place in the word buffer.
template <int NA, int SITU>
kernel void k_n2_exp(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant MoeGemmHArgs & a [[buffer(5)]],
                     device const uchar * X [[buffer(8)]], constant uint * tab [[buffer(9)]],
                     uint2 pos [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float my_out[DEC_M * 16];
    const uint cb = a.pad0 ? pos.y : pos.x, tile_idx = a.pad0 ? pos.x : pos.y;
    if (tile_idx >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tile_idx * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2], K = a.K;
    device const half * al = (device const half *) (W + (ulong(a.gs_hi) << 32 | a.gs_lo)) + e * E;
    device const ushort4 * wp = (device const ushort4 *) (X + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes + (ulong) cb * (K / 128) * 1024 + lane * 32);
    device half * xh = (device half *) (A + a.xh_off);
    const float unit = TRELLIS_GAIN / 32.0f;
    typedef tensor<device half, dextents<int32_t, 2>, tensor_inline> TX;
    DEC_SGOP(mm);
    auto rT = mm.template get_right_input_cooperative_tensor<half, int8_t, float>();
    typedef decltype(mm.template get_destination_cooperative_tensor<TX, decltype(rT), float>()) CT;
    for (uint g0 = 0; g0 < cnt; g0 += 16 * NA) {
        const int left = (int) (cnt - g0);
        // one 16-token accumulator each; cooperative tensors cannot form an array
        CT c0, c1, c2, c3, c4, c5, c6, c7;
#define N2_EACH(M) M(0, c0) M(1, c1) M(2, c2) M(3, c3) M(4, c4) M(5, c5) M(6, c6) M(7, c7)
#define N2_ZERO(q, c) if (q < NA) for (short i = 0; i < c.get_capacity(); i++) c[i] = 0.0f;
        N2_EACH(N2_ZERO)
        ushort4 raw[4];
        #pragma unroll
        for (uint i = 0; i < 4; i++) raw[i] = wp[i];
        for (uint k0 = 0; k0 < K; k0 += DEC_K) {
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                const ushort4 h = raw[i], ix = h & 4095;
                const uint4 y = uint4(tab[ix.x], tab[ix.y], tab[ix.z], tab[ix.w]);
                const uint4 one = (uint4(h >> 12) * 0x00204081u) & 0x01010101u;     // 1 in each byte to negate
                const uint4 z = (y ^ (one * 0xFFu)) + one;
                #pragma unroll
                for (uint j = 0; j < 4; j++) {
                    const char4 v = as_type<char4>(z[j]);
                    const uint el = ((i & 1) * 4 + j) * 8 + (i / 2) * 4;
                    rT[el] = v.x; rT[el + 1] = v.y; rT[el + 2] = v.z; rT[el + 3] = v.w;
                }
            }
            if (k0 + DEC_K < K) {
                device const ushort4 * p = wp + ((k0 + DEC_K) / DEC_K) * 128;
                #pragma unroll
                for (uint i = 0; i < 4; i++) raw[i] = p[i];
            }
#define N2_RUN(q, c) if (q < NA && q * 16 < left) { \
                TX tX(xh + (ulong) (as0 + g0 + q * 16) * K, dextents<int32_t, 2>((int) K, min(16, left - q * 16)), array<int, 2>({1, (int) K})); \
                auto sx = tX.slice(k0, 0); mm.run(sx, rT, c); }
            N2_EACH(N2_RUN)
        }
        #pragma unroll
        for (int q = 0; q < NA; q++) {
            if (q * 16 >= left) break;
            const uint nt = min(16, left - q * 16), t0 = as0 + g0 + q * 16;
            auto tOut = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(my_out, dextents<int32_t, 2>(DEC_M, 16));
#define N2_STORE(i, c) if (i < NA && q == i) c.store(tOut);
            N2_EACH(N2_STORE)
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (!SITU) {
                device half * yd = (device half *) (A + a.out_off);
                const uint r4 = (lane % 4) * 4;
                const float4 sc = float4(*(device const half4 *) (al + cb * DEC_M + r4)) * unit;
                for (uint pass = 0; pass < 2; ++pass) {
                    const uint t = (lane / 4) + pass * 8;
                    if (t < nt) *(device half4 *) (yd + (ulong) (t0 + t) * a.ldo + cb * DEC_M + r4) = half4(*(threadgroup const float4 *) (my_out + t * DEC_M + r4) * sc);
                }
            } else {
                device half * act = (device half *) (A + a.out_off);
                const uint t = lane / 2, r4 = (lane & 1) * 4;
                if (t < nt) {
                    const float4 gt = *(threadgroup const float4 *) (my_out + t * DEC_M + r4) * (float4(*(device const half4 *) (al + cb * 8 + r4)) * unit);
                    const float4 up = *(threadgroup const float4 *) (my_out + t * DEC_M + 8 + r4) * (float4(*(device const half4 *) (al + FF + cb * 8 + r4)) * unit);
                    const float4 su = a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up;
                    const float4 o = (A[a.aw_off + t0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
                    *(device half4 *) (act + (ulong) (t0 + t) * FF + cb * 8 + r4) = half4(o);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#undef N2_EACH
#undef N2_ZERO
#undef N2_RUN
#undef N2_STORE
#define N2_EXP(NA) \
    template [[host_name("k_n2_exp" #NA "_gu")]] kernel void k_n2_exp<NA, 1>(device const uchar *, device float *, constant MoeGemmHArgs &, device const uchar *, constant uint *, uint2, ushort); \
    template [[host_name("k_n2_exp" #NA "_dn")]] kernel void k_n2_exp<NA, 0>(device const uchar *, device float *, constant MoeGemmHArgs &, device const uchar *, constant uint *, uint2, ushort);
N2_EXP(2) N2_EXP(4) N2_EXP(8)

// The same for tiles of many rows, in prefill: NSG simdgroups unpack a 64-row x 64-k tile of bytes together, double buffered, and each
// multiplies it with its own 16 tokens, so one unpack serves 16 NSG tokens. Grid (expert tiles, 64-row tiles), 32 NSG threads.
// Tile rows: gate/up 32 gate rows then the 32 up rows, down in order. The epilogue relies on the accumulator layout `k_moe_sg` uses.
template <int NSG, int SITU>
kernel void k_n2_exp_sg(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant MoeGemmHArgs & a [[buffer(5)]],
                        device const uchar * X [[buffer(8)]], constant uint * tab [[buffer(9)]], uint2 pos [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint sa[2][64 * 16];
    const uint cb = pos.y;
    if (pos.x >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + pos.x * 4;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2], K = a.K, ts0 = sg * 16;
    const bool on = ts0 < cnt;
    const int nt = on ? min(16, (int) (cnt - ts0)) : 0;
    device const half * al = (device const half *) (W + (ulong(a.gs_hi) << 32 | a.gs_lo)) + e * E;
    // Each of the first 128 threads owns a lane of one of the tile's 4 word blocks: two rows, 4 of the 16 steps of each.
    const bool act = tid < 128;
    const uint b = (tid / 32) % 4, ln = tid % 32, r0 = ((ln >> 1) & 3) | ((ln >> 4) << 2), kq = (ln & 1) + ((ln >> 3) & 1) * 2;
    const uint ra = SITU ? b * 8 + r0 : b * 16 + r0, rb = SITU ? 32 + b * 8 + r0 : b * 16 + 8 + r0;
    device const ushort4 * wp = (device const ushort4 *) (X + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes + (ulong) (cb * 4 + b) * (K / 128) * 1024 + ln * 32);
#define N2_STAGE(buf, st) { \
        device const ushort4 * p = wp + ((st) / 2) * 128 + ((st) & 1); \
        for (uint i = 0; i < 2; i++) { \
            const ushort4 h = p[i * 2], ix = h & 4095; \
            const uint4 y = uint4(tab[ix.x], tab[ix.y], tab[ix.z], tab[ix.w]), one = (uint4(h >> 12) * 0x00204081u) & 0x01010101u; \
            const uint4 z = (y ^ (one * 0xFFu)) + one; \
            threadgroup uint * d = sa[buf] + (i ? rb : ra) * 16 + kq; \
            d[0] = z.x; d[4] = z.y; d[8] = z.z; d[12] = z.w; \
        } }
    auto t0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>((threadgroup int8_t *) sa[0], dextents<int32_t, 2>(64, 64));
    auto t1 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>((threadgroup int8_t *) sa[1], dextents<int32_t, 2>(64, 64));
    auto tX = tensor((device half *) (A + a.xh_off) + (ulong) (as0 + (on ? ts0 : 0)) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 64, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(t0), float>();
    if (act) N2_STAGE(0, 0)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 0; st < K / 64; st++) {
        if (act && st + 1 < K / 64) N2_STAGE((st + 1) & 1, st + 1)
        if (on) { auto sx = tX.slice(st * 64, 0); if (st & 1) mm.run(sx, t1, cT); else mm.run(sx, t0, cT); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef N2_STAGE
    if (!on) return;
    const float unit = TRELLIS_GAIN / 32.0f;
    if (!SITU) {
        device half * yd = (device half *) (A + a.out_off);
        for (short q = 0; q < 8; ++q) {
            const auto ix = cT.get_multidimensional_index(4 * q);
            const uint r = cb * 64 + ix[0], t = ts0 + ix[1];
            if (t < cnt) *(device half4 *) (yd + (ulong) (as0 + t) * a.ldo + r) = half4(float4(cT[4 * q], cT[4 * q + 1], cT[4 * q + 2], cT[4 * q + 3]) * (float4(*(device const half4 *) (al + r)) * unit));
        }
        return;
    }
    device half * out = (device half *) (A + a.out_off);
    for (short q = 0; q < 4; ++q) {
        const auto ix = cT.get_multidimensional_index(4 * q);          // gate rows r..r+3; quad q+4 holds the matching up rows
        const uint r = cb * 32 + ix[0], t = ts0 + ix[1];
        if (t < cnt) {
            const float4 gt = float4(cT[4 * q], cT[4 * q + 1], cT[4 * q + 2], cT[4 * q + 3]) * (float4(*(device const half4 *) (al + r)) * unit);
            const float4 up = float4(cT[4 * q + 16], cT[4 * q + 17], cT[4 * q + 18], cT[4 * q + 19]) * (float4(*(device const half4 *) (al + FF + r)) * unit);
            const float4 su = a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up;
            const float4 o = (A[a.aw_off + as0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su;
            *(device half4 *) (out + (ulong) (as0 + t) * FF + r) = half4(o);
        }
    }
}
#define N2_EXP_SG(NSG) \
    template [[host_name("k_n2_exp_sg" #NSG "_gu")]] kernel void k_n2_exp_sg<NSG, 1>(device const uchar *, device float *, constant MoeGemmHArgs &, device const uchar *, constant uint *, uint2, ushort, ushort); \
    template [[host_name("k_n2_exp_sg" #NSG "_dn")]] kernel void k_n2_exp_sg<NSG, 0>(device const uchar *, device float *, constant MoeGemmHArgs &, device const uchar *, constant uint *, uint2, ushort, ushort);
N2_EXP_SG(4) N2_EXP_SG(8)
#endif // NO_MPP
