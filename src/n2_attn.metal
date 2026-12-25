// ================================ packed FV51 projections: rotation, 4/5-bit scalar GEMMs ================================
// Included after kernels.metal and prefill.metal (uses DEC_M, DEC_K, DEC_SGOP).
//
// The packed weights act on ROTATED inputs. With n blocks of B channels (2304 = 9 x 256, 3072 = 3 x 1024, 1152 = 9 x 128):
//     y = (Q (x) H_B / sqrt(B)) (sg * x),   H_B natural-order Hadamard, Q an orthogonal n x n matrix, sg = +-1.
// Q (x) H is orthogonal, so the inverse is x = sg * ((Q^T (x) H_B / sqrt(B)) y): the same kernel with Q transposed and the
// signs applied last. The two factors commute, so the kernel is free to run H first and Q last.
//
// A low-rank correction A (B x) in the unrotated space equals A (B' y) with B' = B rotated once at load; no kernel here ever
// needs the unrotated input.

struct N2RotArgs {
    uint in_off, out_off;       // float offsets into A (out: half rows, stride_out halves)
    uint sg_off, q_off;         // float offsets into PB: signs[n * B], Q[n * n]
    uint n, B, T, inverse;
    uint stride_in, stride_out, in_half, out_float;
};

// Hadamard over 16 values held as 4 float4 (index = 4 * vector + lane), unnormalised
inline void n2_h16(thread float4 * v) {
    for (int i = 0; i < 4; i++) {
        const float4 a = float4(v[i].x + v[i].y, v[i].x - v[i].y, v[i].z + v[i].w, v[i].z - v[i].w);
        v[i] = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    }
    const float4 a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
}

// One threadgroup per token, n * B / 16 threads (144, 192, 72). Two or three Hadamard passes, then the Q mix as the epilogue.
kernel void k_n2_rot(device const float * PB [[buffer(1)]], device float * A [[buffer(2)]], constant N2RotArgs & a [[buffer(5)]],
                     uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     threadgroup float * tg [[threadgroup(0)]]) {
    if (t >= a.T) return;
    const uint B = a.B, n = a.n, base = uint(tid) * 16, blk = base / B, b0 = base % B;
    device const float4 * sg = (device const float4 *) (PB + a.sg_off + base);
    float4 v[4];
    if (a.in_half) {
        device const half4 * x = (device const half4 *) ((device const half *) (A + a.in_off) + (ulong) t * a.stride_in + base);
        for (int i = 0; i < 4; i++) v[i] = float4(x[i]);
    } else {
        device const float4 * x = (device const float4 *) (A + a.in_off + (ulong) t * a.stride_in + base);
        for (int i = 0; i < 4; i++) v[i] = x[i];
    }
    if (!a.inverse) for (int i = 0; i < 4; i++) v[i] *= sg[i];
    n2_h16(v);
    threadgroup float4 * tv = (threadgroup float4 *) (tg + base);
    for (int i = 0; i < 4; i++) tv[i] = v[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // bits 4..7 (4..6 when B = 128): column c = b0 / 16, stride 16
    {
        const uint c = b0 / 16;
        threadgroup float * p = tg + blk * B;
        float w[16];
        if (B == 128) {         // two columns of radix 8
            for (uint k = 0; k < 2; k++) {
                float u[8];
                const uint col = c * 2 + k;
                for (uint i = 0; i < 8; i++) u[i] = p[i * 16 + col];
                for (uint h = 1; h < 8; h <<= 1) for (uint i = 0; i < 8; i++) if (!(i & h)) { const float s = u[i] + u[i + h], d = u[i] - u[i + h]; u[i] = s; u[i + h] = d; }
                for (uint i = 0; i < 8; i++) w[k * 8 + i] = u[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < 2; k++) for (uint i = 0; i < 8; i++) p[i * 16 + c * 2 + k] = w[k * 8 + i];
        } else {
            const uint seg = c / 16, col = c % 16;      // 256-channel segment of the block, column inside it
            p += seg * 256 + col;
            for (int i = 0; i < 4; i++) v[i] = float4(p[(4 * i) * 16], p[(4 * i + 1) * 16], p[(4 * i + 2) * 16], p[(4 * i + 3) * 16]);
            n2_h16(v);
            for (int i = 0; i < 16; i++) p[i * 16] = v[i / 4][i % 4];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (B == 1024) {            // bits 8..9: four columns of radix 4, stride 256
        threadgroup float4 * p = (threadgroup float4 *) (tg + blk * B + (b0 / 16) * 4);
        const float4 x0 = p[0], x1 = p[64], x2 = p[128], x3 = p[192];
        const float4 s0 = x0 + x1, d0 = x0 - x1, s1 = x2 + x3, d1 = x2 - x3;
        p[0] = s0 + s1; p[64] = d0 + d1; p[128] = s0 - s1; p[192] = d0 - d1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Q mix: y[blk] = sum_a Q[blk][a] h[a] (inverse: Q[a][blk]), 16 channels per thread
    for (int i = 0; i < 4; i++) v[i] = 0.0f;
    for (uint k = 0; k < n; k++) {
        const float q = PB[a.q_off + (a.inverse ? k * n + blk : blk * n + k)];
        threadgroup const float4 * h = (threadgroup const float4 *) (tg + k * B + b0);
        for (int i = 0; i < 4; i++) v[i] += q * h[i];
    }
    const float nrm = rsqrt(float(B));
    for (int i = 0; i < 4; i++) { v[i] *= nrm; if (a.inverse) v[i] *= sg[i]; }
    if (a.out_float) {
        device float4 * y = (device float4 *) (A + a.out_off + (ulong) t * a.stride_out + base);
        for (int i = 0; i < 4; i++) y[i] = v[i];
    } else {
        device half4 * y = (device half4 *) ((device half *) (A + a.out_off) + (ulong) t * a.stride_out + base);
        for (int i = 0; i < 4; i++) y[i] = half4(v[i]);
    }
}

// ---- scalar payloads. Tiles of 32 rows x 128 columns, row block then column group.
// 4 bit (2048 B): 4 chunks of 32 columns, each [32 rows][32 columns] nibbles, low first; one scale per row and 128 columns.
// 5 bit (2560 B): two halves of 64 columns, 1280 B each: 2 nibble chunks as above, then the top bit [row][chunk][column],
//                 least significant bit first; one scale per row and 64 columns.
// A weight is level[code] * scale in f32, rounded once to half.
constant float N2_L4[16] = {
    -2.7325894832611084f, -2.069017171859741f, -1.6180464029312134f, -1.2562311887741089f, -0.9423404335975647f, -0.6567591428756714f,
    -0.38804829120635986f, -0.12839503586292267f, 0.12839503586292267f, 0.38804829120635986f, 0.6567591428756714f, 0.9423404335975647f,
    1.2562311887741089f, 1.6180464029312134f, 2.069017171859741f, 2.7325894832611084f };
constant float N2_L5[32] = {
    -3.260732412338257f, -2.69111967086792f, -2.317739486694336f, -2.028728485107422f, -1.7872332334518433f, -1.5762280225753784f,
    -1.3863403797149658f, -1.2118043899536133f, -1.048783302307129f, -0.8945651054382324f, -0.7471356987953186f, -0.6049336194992065f,
    -0.4666995108127594f, -0.331378310918808f, -0.1980518251657486f, -0.06588965654373169f, 0.06588965654373169f, 0.1980518251657486f,
    0.331378310918808f, 0.4666995108127594f, 0.6049336194992065f, 0.7471356987953186f, 0.8945651054382324f, 1.048783302307129f,
    1.2118043899536133f, 1.3863403797149658f, 1.5762280225753784f, 1.7872332334518433f, 2.028728485107422f, 2.317739486694336f,
    2.69111967086792f, 3.260732412338257f };

struct N2Seg { uint pay_lo, pay_hi, sc_lo, sc_hi, bits, nrows, K, tile_start, xh_off, out_off, ldo, hout; };
struct N2GemmArgs { uint nseg, T, pad0, pad1; N2Seg seg[10]; };

// 16 weights (sub = 0..7) of the 128-column group g of row r
template <uint BITS>
inline void n2_stage(device const uchar * pay, device const half * sc, uint ng, uint r, uint g, uint sub, thread half4 * w) {
    const uint tile = (r / 32) * ng + g, rr = r % 32;
    if constexpr (BITS == 4) {
        const uint2 u = *(device const uint2 *) (pay + (ulong) tile * 2048 + (sub / 2) * 512 + rr * 16 + (sub & 1) * 8);
        const float s = float(sc[tile * 32 + rr]);
        for (uint i = 0; i < 4; i++) {
            const uint v = (i < 2 ? u.x : u.y) >> ((i & 1) * 16);
            w[i] = half4(float4(N2_L4[v & 15], N2_L4[(v >> 4) & 15], N2_L4[(v >> 8) & 15], N2_L4[(v >> 12) & 15]) * s);
        }
    } else {
        const uint h = sub / 4, ch = (sub / 2) & 1;
        device const uchar * p = pay + (ulong) tile * 2560 + h * 1280;
        const uint2 u = *(device const uint2 *) (p + ch * 512 + rr * 16 + (sub & 1) * 8);
        const uint hb = *(device const ushort *) (p + 1024 + rr * 8 + ch * 4 + (sub & 1) * 2);
        const float s = float(sc[tile * 64 + h * 32 + rr]);
        for (uint i = 0; i < 4; i++) {
            const uint v = (i < 2 ? u.x : u.y) >> ((i & 1) * 16), b = hb >> (4 * i);
            w[i] = half4(float4(N2_L5[(v & 15) | ((b & 1) << 4)], N2_L5[((v >> 4) & 15) | ((b & 2) << 3)],
                                N2_L5[((v >> 8) & 15) | ((b & 4) << 2)], N2_L5[((v >> 12) & 15) | ((b & 8) << 1)]) * s);
        }
    }
}

// Y[t][r] = sum_k Xh[t][k] W[r][k], Xh half [T][K]. grid (token tiles of 16 * NSG, row tiles of 16), NSG * 32 threads: the ring of
// k_gemm_dec_sg, staging from the packed tiles.
template <int NSG, uint BITS>
kernel void k_n2_gemm(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant N2GemmArgs & args [[buffer(5)]],
                      uint2 tgq [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sa[2][DEC_M * DEC_K];
    uint si = 0;
    while (si + 1 < args.nseg && tgq.y >= args.seg[si + 1].tile_start) si++;
    constant N2Seg & S = args.seg[si];
    const uint r0 = (tgq.y - S.tile_start) * DEC_M, t0 = (tgq.x * NSG + sg) * 16, K = S.K, T = args.T, ng = K / DEC_K;
    const bool on = t0 < T;
    const int nt = on ? min(16, (int) (T - t0)) : 0;
    device const uchar * pay = W + (ulong(S.pay_hi) << 32 | S.pay_lo);
    device const half * sc = (device const half *) (W + (ulong(S.sc_hi) << 32 | S.sc_lo));
    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[0], dextents<int32_t, 2>(DEC_K, DEC_M));
    auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[1], dextents<int32_t, 2>(DEC_K, DEC_M));
    auto tX = tensor((device half *) (A + S.xh_off) + (ulong) (on ? t0 : 0) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    DEC_SGOP(mm);
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA0), float>();
    const uint th = tid % 128, sub = th % 8, r = r0 + th / 8, widx = (th / 8) * DEC_K + sub * 16;
    const bool mine = tid < 128;
    half4 wv[4];
    if (mine) { n2_stage<BITS>(pay, sc, ng, r, 0, sub, wv); for (int i = 0; i < 4; i++) ((threadgroup half4 *) (sa[0] + widx))[i] = wv[i]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint buf = 0;
    for (uint g = 0; g < ng; g++) {
        const bool more = mine && g + 1 < ng;
        if (more) n2_stage<BITS>(pay, sc, ng, r, g + 1, sub, wv);
        if (on) { auto sx = tX.slice(g * DEC_K, 0); if (buf == 0) mm.run(sx, tA0, cT); else mm.run(sx, tA1, cT); }
        if (more) for (int i = 0; i < 4; i++) ((threadgroup half4 *) (sa[buf ^ 1u] + widx))[i] = wv[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf ^= 1u;
    }
    if (!on) return;
    if (!S.hout) {
        auto tC = tensor(A + S.out_off + (ulong) t0 * S.ldo + r0, dextents<int32_t, 2>(min(DEC_M, (int) (S.nrows - r0)), nt), array<int, 2>({1, (int) S.ldo}));
        cT.store(tC);
        return;
    }
    threadgroup float * my = ((threadgroup float *) sa) + uint(sg) * 256;
    auto tOut = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(my, dextents<int32_t, 2>(DEC_M, 16));
    cT.store(tOut);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device half * yo = (device half *) (A + S.out_off);
    const uint r4 = (lane % 4) * 4;
    for (uint pass = 0; pass < 2; ++pass) {
        const uint t = lane / 4 + pass * 8;
        if (t < uint(nt)) *(device half4 *) (yo + (ulong) (t0 + t) * S.ldo + r0 + r4) = half4(*(threadgroup const float4 *) (my + t * DEC_M + r4));
    }
}
template [[host_name("k_n2_gemm4")]] kernel void k_n2_gemm<4, 4>(device const uchar *, device float *, constant N2GemmArgs &, uint2, ushort, ushort, ushort);
template [[host_name("k_n2_gemm5")]] kernel void k_n2_gemm<4, 5>(device const uchar *, device float *, constant N2GemmArgs &, uint2, ushort, ushort, ushort);

// The register-fed form (see k_moe_dec_rg for the cooperative-tensor layout): one simdgroup computes 16 rows, each lane unpacking its
// 64 weights of a 128-column step (rows r0 and r0 + 8, columns kb + 16 m + i) straight into the right-input tensor. No staging, no
// barriers. Up to 32 tokens share one read of the weights. Same halves, same order, same result as k_n2_gemm.
struct N2Raw { uint q[2][4]; uint h[2][2]; float s[2][2]; };

template <uint BITS>
inline void n2_rg_load(device const uchar * pay, device const half * sc, uint ng, uint r0, uint g, uint kb, thread N2Raw & w) {
    for (uint s = 0; s < 2; s++) {
        const uint r = r0 + 8 * s, tile = (r / 32) * ng + g, rr = r % 32;
        for (uint c = 0; c < 4; c++) {
            device const uchar * p = BITS == 4 ? pay + (ulong) tile * 2048 + c * 512 + rr * 16 : pay + (ulong) tile * 2560 + (c / 2) * 1280 + (c & 1) * 512 + rr * 16;
            device const ushort * u = (device const ushort *) (p + kb / 2);
            w.q[s][c] = uint(u[0]) | (uint(u[4]) << 16);        // columns kb.. and 16 + kb.. of chunk c
        }
        if constexpr (BITS == 5) {
            for (uint h = 0; h < 2; h++) {
                device const uint * p = (device const uint *) (pay + (ulong) tile * 2560 + h * 1280 + 1024 + rr * 8);
                w.h[s][h] = ((p[0] >> kb) & 0x000F000Fu) | (((p[1] >> kb) & 0x000F000Fu) << 8);     // chunk 0 in bits 0, 16; chunk 1 in 8, 24
                w.s[s][h] = float(sc[tile * 64 + h * 32 + rr]);
            }
        } else w.s[s][0] = float(sc[tile * 32 + rr]);
    }
}

template <uint BITS, typename RT>
inline void n2_rg_unpack(thread const N2Raw & w, thread RT & rT) {
    for (uint s = 0; s < 2; s++) for (uint c = 0; c < 4; c++) for (uint u = 0; u < 2; u++) {
        const uint v = w.q[s][c] >> (16 * u);
        half4 x;
        if constexpr (BITS == 4) x = half4(float4(N2_L4[v & 15], N2_L4[(v >> 4) & 15], N2_L4[(v >> 8) & 15], N2_L4[(v >> 12) & 15]) * w.s[s][0]);
        else {
            const uint b = w.h[s][c / 2] >> ((c & 1) * 8 + u * 16);
            x = half4(float4(N2_L5[(v & 15) | ((b & 1) << 4)], N2_L5[((v >> 4) & 15) | ((b & 2) << 3)],
                             N2_L5[((v >> 8) & 15) | ((b & 4) << 2)], N2_L5[((v >> 12) & 15) | ((b & 8) << 1)]) * w.s[s][c / 2]);
        }
        const uint e = (2 * c + u) * 8 + s * 4;
        rT[e] = x.x; rT[e + 1] = x.y; rT[e + 2] = x.z; rT[e + 3] = x.w;
    }
}

// grid (row tiles of 16 over all segments), 32 threads
template <uint BITS>
kernel void k_n2_gemm_rg(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant N2GemmArgs & args [[buffer(5)]],
                         uint tgq [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float my[DEC_M * 16];
    uint si = 0;
    while (si + 1 < args.nseg && tgq >= args.seg[si + 1].tile_start) si++;
    constant N2Seg & S = args.seg[si];
    const uint rb = (tgq - S.tile_start) * DEC_M, K = S.K, T = args.T, ng = K / DEC_K;
    const uint r0 = rb + (((lane >> 1) & 3) | ((lane >> 4) << 2)), kb = (lane & 1) * 4 + ((lane >> 3) & 1) * 8;
    device const uchar * pay = W + (ulong(S.pay_hi) << 32 | S.pay_lo);
    device const half * sc = (device const half *) (W + (ulong(S.sc_hi) << 32 | S.sc_lo));
    device half * xh = (device half *) (A + S.xh_off);
    for (uint t0 = 0; t0 < T; t0 += 32) {
        const int nt0 = min(16, (int) (T - t0)), nt1 = max(0, min(16, (int) (T - t0) - 16));
        auto tX0 = tensor(xh + (ulong) t0 * K, dextents<int32_t, 2>((int) K, nt0), array<int, 2>({1, (int) K}));
        auto tX1 = tensor(xh + (ulong) (t0 + (nt1 ? 16 : 0)) * K, dextents<int32_t, 2>((int) K, nt1 ? nt1 : 1), array<int, 2>({1, (int) K}));
        DEC_SGOP(mm);
        auto rT = mm.template get_right_input_cooperative_tensor<half, half, float>();
        auto cT0 = mm.template get_destination_cooperative_tensor<decltype(tX0), decltype(rT), float>();
        auto cT1 = mm.template get_destination_cooperative_tensor<decltype(tX1), decltype(rT), float>();
        N2Raw raw;
        n2_rg_load<BITS>(pay, sc, ng, r0, 0, kb, raw);
        for (uint g = 0; g < ng; g++) {
            n2_rg_unpack<BITS>(raw, rT);
            if (g + 1 < ng) n2_rg_load<BITS>(pay, sc, ng, r0, g + 1, kb, raw);
            auto sx0 = tX0.slice(g * DEC_K, 0);
            mm.run(sx0, rT, cT0);
            if (nt1) { auto sx1 = tX1.slice(g * DEC_K, 0); mm.run(sx1, rT, cT1); }
        }
        for (uint q = 0; q < 2; q++) {
            const int nt = q ? nt1 : nt0;
            if (nt == 0) break;
            const uint ts = t0 + q * 16;
            if (!S.hout) {
                auto tC = tensor(A + S.out_off + (ulong) ts * S.ldo + rb, dextents<int32_t, 2>(DEC_M, nt), array<int, 2>({1, (int) S.ldo}));
                if (q) cT1.store(tC); else cT0.store(tC);
                continue;
            }
            auto tOut = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(my, dextents<int32_t, 2>(DEC_M, 16));
            if (q) cT1.store(tOut); else cT0.store(tOut);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            device half * yo = (device half *) (A + S.out_off);
            const uint r4 = (lane % 4) * 4;
            for (uint pass = 0; pass < 2; ++pass) {
                const uint t = lane / 4 + pass * 8;
                if (t < uint(nt)) *(device half4 *) (yo + (ulong) (ts + t) * S.ldo + rb + r4) = half4(*(threadgroup const float4 *) (my + t * DEC_M + r4));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
template [[host_name("k_n2_gemm_rg4")]] kernel void k_n2_gemm_rg<4>(device const uchar *, device float *, constant N2GemmArgs &, uint, ushort);
template [[host_name("k_n2_gemm_rg5")]] kernel void k_n2_gemm_rg<5>(device const uchar *, device float *, constant N2GemmArgs &, uint, ushort);

// dev and tests: unpack a whole matrix to half [nrows][K]; the numbers k_n2_gemm multiplies by
template <uint BITS>
kernel void k_n2_unpack(device const uchar * W [[buffer(0)]], device half * out [[buffer(2)]], constant N2Seg & S [[buffer(5)]],
                        uint2 p [[thread_position_in_grid]]) {
    half4 w[4];
    n2_stage<BITS>(W + (ulong(S.pay_hi) << 32 | S.pay_lo), (device const half *) (W + (ulong(S.sc_hi) << 32 | S.sc_lo)), S.K / 128, p.y, p.x / 8, p.x % 8, w);
    for (int i = 0; i < 4; i++) ((device half4 *) (out + (ulong) p.y * S.K + p.x * 16))[i] = w[i];
}
template [[host_name("k_n2_unpack4")]] kernel void k_n2_unpack<4>(device const uchar *, device half *, constant N2Seg &, uint2);
template [[host_name("k_n2_unpack5")]] kernel void k_n2_unpack<5>(device const uchar *, device half *, constant N2Seg &, uint2);
