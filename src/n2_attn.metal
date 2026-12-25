// ================================ packed FV51 projections: rotation, 4/5-bit scalar GEMMs ================================
// Included after kernels.metal and prefill.metal (uses DEC_M, DEC_K, DEC_SGOP).
//
// The packed weights act on ROTATED inputs. With n blocks of B channels (2304 = 9 x 256, 3072 = 3 x 1024, 1152 = 9 x 128):
//     y = (Q (x) H_B / sqrt(B)) (sg * x),   H_B natural-order Hadamard, Q an orthogonal n x n matrix, sg = +-1.
// Q (x) H is orthogonal, so the inverse is x = sg * ((Q^T (x) H_B / sqrt(B)) y): the same kernel with Q transposed and the
// signs applied last. The two factors commute, so the kernel is free to run H first and Q last.
//
// The low-rank corrections of the looped layers, A (B x), are stored for the unrotated x.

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
                     uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg[3072];
    if (t >= a.T) return;
    const uint B = a.B, n = a.n, base = uint(tid) * 16, blk = base / B, b0 = base % B;
    device const float4 * sgn = (device const float4 *) (PB + a.sg_off + base);
    float4 v[4];
    if (a.in_half) {
        device const half4 * x = (device const half4 *) ((device const half *) (A + a.in_off) + (ulong) t * a.stride_in + base);
        for (int i = 0; i < 4; i++) v[i] = float4(x[i]);
    } else {
        device const float4 * x = (device const float4 *) (A + a.in_off + (ulong) t * a.stride_in + base);
        for (int i = 0; i < 4; i++) v[i] = x[i];
    }
    if (!a.inverse) for (int i = 0; i < 4; i++) v[i] *= sgn[i];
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
    for (int i = 0; i < 4; i++) { v[i] *= nrm; if (a.inverse) v[i] *= sgn[i]; }
    if (a.out_float) {
        device float4 * y = (device float4 *) (A + a.out_off + (ulong) t * a.stride_out + base);
        for (int i = 0; i < 4; i++) y[i] = v[i];
    } else {
        device half4 * y = (device half4 *) ((device half *) (A + a.out_off) + (ulong) t * a.stride_out + base);
        for (int i = 0; i < 4; i++) y[i] = half4(v[i]);
    }
}

// g = B x, the down half of a low-rank correction A (B x), on the UNROTATED input: it runs beside the rotation of the same input and adds
// no stage. Grid (K / 768, T), 48 threads: one token and 768 channels a threadgroup, partial sums g[t][segment][32], added where they are
// used (n2_out). One token at a time on purpose: sharing the reads of b over 2 or 4 tokens spills registers and is 3 to 9 times slower.
struct N2DownArgs { uint in_off, g_off, b_off, K, T, stride_in, in_half, pad0; };    // b = half [K][32] (B transposed) at PB + b_off floats
kernel void k_n2_down(device const float * PB [[buffer(1)]], device float * A [[buffer(2)]], constant N2DownArgs & a [[buffer(5)]],
                      uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort nsg [[simdgroups_per_threadgroup]]) {
    threadgroup float4 part[4][8];
    const uint seg = tgp.x, t = tgp.y, col = seg * 768 + tid * 16;
    device const half4 * b = (device const half4 *) (PB + a.b_off) + col * 8;
    float4 x[4];
    if (a.in_half) { device const half4 * p = (device const half4 *) ((device const half *) (A + a.in_off) + (ulong) t * a.stride_in + col); for (int i = 0; i < 4; i++) x[i] = float4(p[i]); }
    else { device const float4 * p = (device const float4 *) (A + a.in_off + (ulong) t * a.stride_in + col); for (int i = 0; i < 4; i++) x[i] = p[i]; }
    float4 g[8];
    for (int j = 0; j < 8; j++) g[j] = 0.0f;
    for (uint i = 0; i < 4; i++) {
        const float4 v = x[i];
        for (int j = 0; j < 8; j++)
            g[j] += v.x * float4(b[i * 32 + j]) + v.y * float4(b[i * 32 + 8 + j]) + v.z * float4(b[i * 32 + 16 + j]) + v.w * float4(b[i * 32 + 24 + j]);
    }
    for (int j = 0; j < 8; j++) { const float4 v = simd_sum(g[j]); if (simd_is_first()) part[sg][j] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float4 v = part[0][tid];
        for (uint i = 1; i < nsg; i++) v += part[i][tid];
        ((device float4 *) (A + a.g_off + (t * (a.K / 768) + seg) * 32))[tid] = v;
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

struct N2Seg {
    uint pay_lo, pay_hi, sc_lo, sc_hi, bits, nrows, K, tile_start, xh_off, out_off, ldo, hout;
    uint a_lo, a_hi, g_off, rank;    // rank != 0: Y[t][r] += sum_j a[r][j] sum_s g[t][s][j], a = half [nrows][32] in W, g from k_n2_down
};
struct N2GemmArgs { uint nseg, T, split, pad1; N2Seg seg[10]; };   // split: the column split of every segment (see k_n2_gemm)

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

#ifndef NO_MPP     // everything below multiplies with the tensor units (and uses DEC_M, DEC_K, DEC_SGOP)
#define N2_OP(N) mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(N, DEC_M, DEC_K, false, true, false, \
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup>

// The columns of a row are cut into `split` runs of whole 128-column groups, [i * ng / split, (i + 1) * ng / split); each run is one
// tensor accumulation from zero and the partial sums are added in run order. Every kernel here uses the same cut for the same matrix,
// so prefill and decode give the same bits. The cut is what lets the register-fed kernel put several simdgroups on one row block.

// one finished 4-row value out, with the low-rank correction when the segment has one. la: rows r .. r + 3 of a
inline void n2_out(float4 v, constant N2Seg & S, device const half4 * la, device float * A, uint t, uint r) {
    if (S.rank) {
        const uint ns = S.K / 768;
        device const float4 * gp = (device const float4 *) (A + S.g_off + t * 32 * ns);
        float4 g[8];
        for (uint j = 0; j < 8; j++) { g[j] = gp[j]; for (uint i = 1; i < ns; i++) g[j] += gp[i * 8 + j]; }
        for (uint j = 0; j < 8; j++) v += float4(dot(float4(la[j]), g[j]), dot(float4(la[8 + j]), g[j]), dot(float4(la[16 + j]), g[j]), dot(float4(la[24 + j]), g[j]));
    }
    if (S.hout) *(device half4 *) ((device half *) (A + S.out_off) + (ulong) t * S.ldo + r) = half4(v);
    else *(device float4 *) (A + S.out_off + (ulong) t * S.ldo + r) = v;
}
inline device const half4 * n2_up(device const uchar * W, constant N2Seg & S, uint r) { return (device const half4 *) (W + (ulong(S.a_hi) << 32 | S.a_lo)) + r * 8; }

// Y[t][r] = sum_k Xh[t][k] W[r][k], Xh half [T][K], for many tokens. grid (token tiles of 64, row tiles of 16), 128 threads: the ring
// of k_gemm_dec_sg, staging from the packed tiles; four simdgroups of 16 tokens share one unpacked tile.
template <uint BITS>
kernel void k_n2_gemm(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant N2GemmArgs & args [[buffer(5)]],
                      uint2 tgq [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half sa[2][DEC_M * DEC_K];
    threadgroup float part[4][DEC_M * 16];
    uint si = 0;
    while (si + 1 < args.nseg && tgq.y >= args.seg[si + 1].tile_start) si++;
    constant N2Seg & S = args.seg[si];
    const uint r0 = (tgq.y - S.tile_start) * DEC_M, t0 = (tgq.x * 4 + sg) * 16, K = S.K, T = args.T, ng = K / DEC_K;
    const bool on = t0 < T;
    const int nt = on ? min(16, (int) (T - t0)) : 0;
    device const uchar * pay = W + (ulong(S.pay_hi) << 32 | S.pay_lo);
    device const half * sc = (device const half *) (W + (ulong(S.sc_hi) << 32 | S.sc_lo));
    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[0], dextents<int32_t, 2>(DEC_K, DEC_M));
    auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sa[1], dextents<int32_t, 2>(DEC_K, DEC_M));
    auto tX = tensor((device half *) (A + S.xh_off) + (ulong) (on ? t0 : 0) * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    auto tP = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(part[sg], dextents<int32_t, 2>(DEC_M, 16));
    DEC_SGOP(mm);
    const uint sub = tid % 8, r = r0 + tid / 8, widx = (tid / 8) * DEC_K + sub * 16, r4 = (lane % 4) * 4;
    half4 wv[4];
    n2_stage<BITS>(pay, sc, ng, r, 0, sub, wv);
    for (int i = 0; i < 4; i++) ((threadgroup half4 *) (sa[0] + widx))[i] = wv[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 v[2] = {0.0f, 0.0f};         // tokens lane / 4 and lane / 4 + 8, rows r4 .. r4 + 3
    uint buf = 0;
    for (uint c = 0; c < args.split; c++) {
        auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tA0), float>();
        for (uint g = c * ng / args.split; g < (c + 1) * ng / args.split; g++) {
            const bool more = g + 1 < ng;
            if (more) n2_stage<BITS>(pay, sc, ng, r, g + 1, sub, wv);
            if (on) { auto sx = tX.slice(g * DEC_K, 0); if (buf == 0) mm.run(sx, tA0, cT); else mm.run(sx, tA1, cT); }
            if (more) for (int i = 0; i < 4; i++) ((threadgroup half4 *) (sa[buf ^ 1u] + widx))[i] = wv[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1u;
        }
        if (!on) continue;
        cT.store(tP);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = 0; q < 2; q++) v[q] += *(threadgroup const float4 *) (part[sg] + (lane / 4 + q * 8) * DEC_M + r4);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device const half4 * la = n2_up(W, S, r0 + r4);
    for (uint q = 0; q < 2; q++) if (lane / 4 + q * 8 < uint(nt)) n2_out(v[q], S, la, A, t0 + lane / 4 + q * 8, r0 + r4);
}
template [[host_name("k_n2_gemm4")]] kernel void k_n2_gemm<4>(device const uchar *, device float *, constant N2GemmArgs &, uint2, ushort, ushort, ushort);
template [[host_name("k_n2_gemm5")]] kernel void k_n2_gemm<5>(device const uchar *, device float *, constant N2GemmArgs &, uint2, ushort, ushort, ushort);

// The register-fed form (see k_moe_dec_rg for the cooperative-tensor layout): one simdgroup computes 16 rows, each lane unpacking its
// 64 weights of a 128-column step (rows r0 and r0 + 8, columns kb + 16 m + i) straight into the right-input tensor, with no
// staging. Same halves, same order, same bits as k_n2_gemm.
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



// grid (T / N, row tiles of 16 over all segments), 32 * SPLIT threads: simdgroup i takes run i of the columns. A tensor multiply costs its
// full N token rows whatever T is, so the smallest N that holds the tokens is used, and N = 64 repeats for longer prompts.
// M5 Max, one looped layer with rotations and correction, us (Q8_0 rows): 24 tokens 72 (103), 48: 96 (119), 64: 113 (135).
// One simdgroup per row block leaves a 40-core GPU half empty and waiting on long chains: M5 Max, 24 tokens, q k v og rel 48 us and
// o 39 us unsplit, 37 us split by 3 and 15 us split by 6.
template <uint BITS, int N, int SPLIT>
kernel void k_n2_gemm_rg(device const uchar * W [[buffer(0)]], device float * A [[buffer(2)]], constant N2GemmArgs & args [[buffer(5)]],
                         uint2 tgp [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[SPLIT][DEC_M * N];
    if (args.split != uint(SPLIT)) return;      // refused in Rust (gemm_kernel); never half a result
    const uint tgq = tgp.y, t0 = tgp.x * N;
    if (t0 >= args.T) return;
    uint si = 0;
    while (si + 1 < args.nseg && tgq >= args.seg[si + 1].tile_start) si++;
    constant N2Seg & S = args.seg[si];
    const uint rb = (tgq - S.tile_start) * DEC_M, K = S.K, ng = K / DEC_K, g0 = sg * ng / SPLIT, g1 = (sg + 1) * ng / SPLIT;
    const uint r0 = rb + (((lane >> 1) & 3) | ((lane >> 4) << 2)), kb = (lane & 1) * 4 + ((lane >> 3) & 1) * 8;
    device const uchar * pay = W + (ulong(S.pay_hi) << 32 | S.pay_lo);
    device const half * sc = (device const half *) (W + (ulong(S.sc_hi) << 32 | S.sc_lo));
    const int nt = min(N, (int) (args.T - t0));
    auto tX = tensor((device half *) (A + S.xh_off) + (ulong) t0 * K, dextents<int32_t, 2>((int) K, nt), array<int, 2>({1, (int) K}));
    N2_OP(N) mm;
    auto rT = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(rT), float>();
    N2Raw raw;
    n2_rg_load<BITS>(pay, sc, ng, r0, g0, kb, raw);
    for (uint g = g0; g < g1; g++) {
        n2_rg_unpack<BITS>(raw, rT);
        if (g + 1 < g1) n2_rg_load<BITS>(pay, sc, ng, r0, g + 1, kb, raw);
        auto sx = tX.slice(g * DEC_K, 0);
        mm.run(sx, rT, cT);
    }
    auto tP = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(part[sg], dextents<int32_t, 2>(DEC_M, N));
    cT.store(tP);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r4 = (tid % 4) * 4;
    device const half4 * la = n2_up(W, S, rb + r4);
    for (uint t = tid / 4; t < uint(nt); t += 8 * SPLIT) {
        float4 v = 0.0f;
        for (int i = 0; i < SPLIT; i++) v += *(threadgroup const float4 *) (part[i] + t * DEC_M + r4);
        n2_out(v, S, la, A, t0 + t, rb + r4);
    }
}
#define N2_RG(BITS, N, S) template [[host_name("k_n2_gemm_rg" #BITS "_" #N "_" #S)]] kernel void k_n2_gemm_rg<BITS, N, S>(device const uchar *, device float *, constant N2GemmArgs &, uint2, ushort, ushort, ushort);
#define N2_RG_ROWS(BITS, S) N2_RG(BITS, 16, S) N2_RG(BITS, 32, S) N2_RG(BITS, 48, S) N2_RG(BITS, 64, S)
N2_RG_ROWS(4, 3) N2_RG_ROWS(4, 6) N2_RG_ROWS(5, 3)
#endif // NO_MPP
