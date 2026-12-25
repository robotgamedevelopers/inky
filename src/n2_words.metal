// ======================= Neutrino-2 experts held as codeword words =======================
// Appended after kernels.metal and prefill.metal (MoeGemmHArgs, DEC_SGOP, DEC_M, E, FF).
//
// The file's trellis bits are 1 to 2 bits a weight and slow to decode. Every group of 4 weights is one of 65,536 codewords, so 16 bits hold it
// without loss. At load `k_n2w_relay` turns each group into
//     table row (10) | rotation << 10 (2) | signs of elements 0..3 << 12 (4)
// and lays the words out for the multiply. 4 bits a weight; the sign of a zero weight is stored as 0, so negating bytes with
// (y ^ m) + one never carries from one to the next.
//
// Layout: a block is 16 rows (gate/up: 8 gate rows, then the 8 matching up rows) by K / 128 steps of 1 KiB, 32 bytes a lane: the 8 words of
// row r0, then the 8 of row r0 + 8, at the k that lane owns in the right input of matmul2d(16, 16, 128, false, true) (see k_moe_dec_rg).
struct N2RelayArgs { uint meta_lo, meta_hi, pay_lo, pay_hi, which, K; uint expert_bytes, pad; };   // which: 0 gate/up, 1 down

// Grid (E / 32 row tiles, experts), 32 threads: a lane decodes one stored row. Reads the file's layout (see gguf/packed.rs).
kernel void k_n2w_relay(device const uchar * W [[buffer(0)]], constant uchar4 * lut [[buffer(3)]], device ushort * X [[buffer(4)]], constant N2RelayArgs & a [[buffer(5)]],
                        uint2 tgq [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const uint * mt = (device const uint *) (W + (ulong(a.meta_hi) << 32 | a.meta_lo)) + tgq.y * 4;
    const uint R = mt[a.which], nc = a.K / 64, row = tgq.x * 32 + lane;
    device const uchar * base = W + (ulong(a.pay_hi) << 32 | a.pay_lo) + mt[2 + a.which] + (ulong) tgq.x * nc * 64 * R;
    const uint n0 = R == 8 ? 16 : 8, n1 = R >= 6 && R < 8 ? 4 : 0, n2 = (R & 1) ? 2 : 0;
    const uint blk = a.which ? row / 16 : (row % FF) / 8, rb = a.which ? row % 16 : row % 8 + (row >= FF ? 8 : 0), r0 = rb & 7;
    device ushort * xe = X + (ulong) tgq.y * (a.expert_bytes / 2) + (ulong) blk * (a.K / 128) * 512;
    uint s[6] = {0, 0, 0, 0, 0, 0};                                  // s[0]: the 16 bits before the chunk; then the chunk, first bit on top
    for (uint c = 0; c < nc; c++) {
        for (uint pass = c % 9 == 0 ? 0 : 1; pass < 2; pass++) {     // a stream (9 chunks) starts with the last bits of its own end
            device const uchar * p = base + (pass ? c : c + 8) * 64 * R;
            uint n = 1;
            for (uint i = 0; i < n0 / 4; i++) s[n++] = *(device const uint *) (p + lane * n0 + i * 4);
            if (n1) s[n++] = *(device const uint *) (p + 32 * n0 + lane * 4);
            if (n2) s[n++] = uint(*(device const ushort *) (p + 32 * (n0 + n1) + lane * 2)) << 16;
            if (!pass) s[0] = (n2 ? s[n - 1] >> 16 : s[n - 1]) & 0xFFFFu;
        }
        for (uint i = 0; i < 16; i++) {
            const uint o = (i + 1) * R + 16, j = o >> 5;
            const ushort st = ushort((((ulong) s[j] << 32) | s[min(j + 1, 5u)]) >> (48 - (o & 31)));
            ushort h = st; h ^= h >> 8; h *= ushort(0x88b5); h ^= h >> 7; h *= ushort(0xdb2d); h ^= h >> 9;
            const uchar4 y = lut[h & 1023]; const uint rot = h >> 14; uint sg = 0;
            for (uint q = 0; q < 4; q++) sg |= uint(((h >> (10 + q)) & 1) && y[(q + rot) & 3] != 0) << q;
            const uint k = c * 64 + i * 4, kq = (k % 16) / 4, ln = (kq & 1) | (r0 & 3) << 1 | (kq >> 1) << 3 | (r0 >> 2) << 4;
            xe[(k / 128) * 512 + ln * 16 + (rb >> 3) * 8 + (k % 128) / 16] = ushort((h & 1023) | rot << 10 | sg << 12);
        }
        s[0] = (n2 ? s[R / 2 + 1] >> 16 : s[R / 2]) & 0xFFFFu;
    }
}

#ifndef NO_MPP
// Register-fed multiply, k_moe_dec_rg's shape. X: the words; W: the file, for the row scales (at gs_lo/gs_hi, f16 [NEXP][E]); tab: table rows
// with the rotation folded in (`expert_table`). pad0: the factor on every trellis weight, as float bits. Grid (blocks, experts), 32 threads.
template <int SITU>
kernel void k_n2w_moe(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant uint * tab [[buffer(3)]],
                      device const uchar * X [[buffer(4)]], constant MoeGemmHArgs & a [[buffer(5)]],
                      uint2 tgq [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float my_out[DEC_M * 16];
    const uint cb = tgq.x;
    device const uint * tl = (device const uint *) (A + a.tiles_off) + tgq.y * 4;
    if (tgq.y >= ((device const uint *) (A + a.ntiles_off))[0]) return;
    const uint e = tl[0], as0 = tl[1], cnt = tl[2], K = a.K;
    device const half * al = (device const half *) (W + (ulong(a.gs_hi) << 32 | a.gs_lo)) + e * E;
    const float gain = as_type<float>(a.pad0) * (1.0f / 32.0f);       // table bytes are 1/32 units
    device const uchar * we = X + (ulong(a.w_hi) << 32 | a.w_lo) + (ulong) e * a.expert_bytes + (ulong) cb * (K / 128) * 1024;
    device const ushort4 * wp = (device const ushort4 *) (we + lane * 32);
    device half * xh = (device half *) (A + a.xh_off);
    for (uint g0 = 0; g0 < cnt; g0 += 32) {
        const int nt0 = min(16, (int) (cnt - g0)), nt1 = max(0, min(16, (int) (cnt - g0 - 16)));
        auto tX0 = tensor(xh + (ulong) (as0 + g0) * K, dextents<int32_t, 2>((int) K, nt0), array<int, 2>({1, (int) K}));
        auto tX1 = tensor(xh + (ulong) (as0 + g0 + (nt1 ? 16 : 0)) * K, dextents<int32_t, 2>((int) K, nt1 ? nt1 : 1), array<int, 2>({1, (int) K}));
        DEC_SGOP(mm);
        auto rT = mm.template get_right_input_cooperative_tensor<half, int8_t, float>();
        auto cT0 = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(rT), float>();
        auto cT1 = mm.template get_destination_cooperative_tensor<decltype(tX1), decltype(rT), float>();
        ushort4 raw[4]; for (uint i = 0; i < 4; i++) raw[i] = wp[i];
        for (uint k0 = 0; k0 < K; k0 += 128) {
            #pragma unroll
            for (uint i = 0; i < 4; i++) {
                const ushort4 h = raw[i]; const ushort4 ix = h & 4095;
                const uint s = i / 2, m0 = (i & 1) * 4;
                const uint4 y = uint4(tab[ix.x], tab[ix.y], tab[ix.z], tab[ix.w]);
                const uint4 one = (uint4(h >> 12) * 0x00204081u) & 0x01010101u;
                const uint4 z = (y ^ (one * 0xFFu)) + one;
                #pragma unroll
                for (uint j = 0; j < 4; j++) { const char4 v = as_type<char4>(z[j]); const uint el = (m0 + j) * 8 + s * 4;
                    rT[el] = int8_t(v.x); rT[el + 1] = int8_t(v.y); rT[el + 2] = int8_t(v.z); rT[el + 3] = int8_t(v.w); }
            }
            if (k0 + 128 < K) { device const ushort4 * p = wp + ((k0 + 128) / 128) * 128; for (uint i = 0; i < 4; i++) raw[i] = p[i]; }
            auto sx0 = tX0.slice(k0, 0); mm.run(sx0, rT, cT0);
            if (nt1) { auto sx1 = tX1.slice(k0, 0); mm.run(sx1, rT, cT1); }
        }
        for (uint q = 0; q < 2; q++) {
            const int nt = q ? nt1 : nt0; if (nt == 0) break;
            const uint ts0 = g0 + q * 16;
            auto tOut = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(my_out, dextents<int32_t, 2>(DEC_M, 16));
            if (q) cT1.store(tOut); else cT0.store(tOut);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (!SITU) {
                device half * yd = (device half *) (A + a.out_off); const uint r4 = (lane % 4) * 4;
                const float4 sc = float4(*(device const half4 *) (al + cb * DEC_M + r4)) * gain;
                for (uint pass = 0; pass < 2; ++pass) { const uint t = (lane / 4) + pass * 8; if (t < uint(nt)) *(device half4 *) (yd + (ulong) (as0 + ts0 + t) * a.ldo + cb * DEC_M + r4) = half4(*(threadgroup const float4 *) (my_out + t * DEC_M + r4) * sc); }
            } else {
                device half * act = (device half *) (A + a.out_off); const uint t = lane / 2, r4 = (lane & 1) * 4;
                if (t < uint(nt)) {
                    const float4 s0 = float4(*(device const half4 *) (al + cb * 8 + r4)) * gain, s1 = float4(*(device const half4 *) (al + FF + cb * 8 + r4)) * gain;
                    const float4 gt = *(threadgroup const float4 *) (my_out + t * DEC_M + r4) * s0, up = *(threadgroup const float4 *) (my_out + t * DEC_M + 8 + r4) * s1;
                    const float4 su = a.lbeta > 0 ? a.lbeta * tanh(up / a.lbeta) : up;
                    *(device half4 *) (act + (ulong) (as0 + ts0 + t) * FF + cb * 8 + r4) = half4((A[a.aw_off + as0 + ts0 + t] * a.beta) * tanh(gt / a.beta) / (1.0f + exp(-gt)) * su);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#define N2W_MOE(nm, S) template [[host_name(nm)]] kernel void k_n2w_moe<S>(device const uchar *, device float *, constant uint *, device const uchar *, constant MoeGemmHArgs &, uint2, ushort);
N2W_MOE("k_n2w_moe_gu", 1) N2W_MOE("k_n2w_moe_dn", 0)
#endif
