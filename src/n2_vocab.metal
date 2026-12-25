// ================================ packed FV51 output head and embedding ================================
// Included after kernels.metal, prefill.metal, n2_attn.metal and n2_trellis.metal (uses E, DEC_*, N2_L4, n2_h16, n2_words, n2_chunk).
//
// Head. Rows are stored in tier order: t1 32768 rows of 4 bits, t2 65536 of 3 bits, t3 101696 trellis rows of 2 bits, t0 58 raw rows.
// `row_tok[stored row]` is its token. t1 to t3 multiply the ROTATED input (`k_n2_rot` with the head's signs and Q); the loader stores
// the raw rows rotated too, so one input serves all four. Every lane needs every row: a tile of 32 rows by 64 columns is unpacked once
// and multiplied by all tokens of the step. Logits land in token order, one row of `ldo` floats a token.
//   t1: tiles of 32 rows x 128 columns, 2048 B: 4 chunks of 32 columns, [row][column] nibbles, low first.
//   t2: 1536 B: two halves of 64 columns, [row][column] low 2 bits; then the top bits, [row][128 columns]. Least significant first.
//       t1 and t2 weight = level[code] * scale[tile][group of 128][row], rounded once to half.
//   t3: the experts' layout at rate 8. Weight = byte * N2_TRELLIS_UNIT * scale[row].
#ifndef NO_MPP     // n2_trellis.metal's decode exists only with the tensor unit
// One table unit: 1/32, times the 8/9 every trellis weight of the format needs (found by matching the reference runtime's tokens).
constant float N2_TRELLIS_UNIT = 8.0f / 9.0f / 32.0f;
struct N2HeadArgs { uint pay_lo, pay_hi, sc_lo, sc_hi; uint row0, tok_off, xh_off, out_off; uint T, ldo, pad0, pad1; };   // tok_off: uints into PB

constant float N2_L3[8] = { -2.1519455909729004f, -1.3439092636108398f, -0.756005272269249f, -0.2450941801071167f,
                            0.2450941801071167f, 0.756005272269249f, 1.3439092636108398f, 2.1519455909729004f };

// columns 64 c .. 64 c + 63 of row `lane` of a tile
template <int TIER, typename TAB, typename WT>
inline void n2_head_stage(device const uchar * pay, device const half * sc, uint tile, uint c, ushort lane, TAB tab, thread uint & prev, threadgroup WT * sa) {
    if constexpr (TIER == 3) {
        device const uchar * base = pay + (ulong) tile * (36 * 512);
        uint w[4]; uint4 o[4];
        if (c % 9 == 0) { n2_words<8>(base + (c + 8) * 512, lane, w); prev = n2_tail<8>(w); }
        n2_words<8>(base + c * 512, lane, w);
        n2_chunk<8, 1>(prev, w, tab, o);
        prev = n2_tail<8>(w);
        threadgroup uint4 * d = (threadgroup uint4 *) (sa + lane * 64);
        d[0] = o[0]; d[1] = o[1]; d[2] = o[2]; d[3] = o[3];
    } else {
        const uint g = tile * 18 + c / 2, h = c & 1;
        const float s = float(sc[g * 32 + lane]);
        threadgroup half4 * d = (threadgroup half4 *) (sa + lane * 64);
        if constexpr (TIER == 1) {
            for (uint j = 0; j < 2; j++) {
                const uint4 q = *(device const uint4 *) (pay + (ulong) g * 2048 + (h * 2 + j) * 512 + lane * 16);
                #pragma unroll
                for (uint i = 0; i < 8; i++) {
                    const uint v = q[i / 2] >> ((i & 1) * 16);
                    d[j * 8 + i] = half4(float4(N2_L4[v & 15], N2_L4[(v >> 4) & 15], N2_L4[(v >> 8) & 15], N2_L4[(v >> 12) & 15]) * s);
                }
            }
        } else {
            const uint4 q = *(device const uint4 *) (pay + (ulong) g * 1536 + h * 512 + lane * 16);
            const uint2 t = *(device const uint2 *) (pay + (ulong) g * 1536 + 1024 + lane * 16 + h * 8);
            #pragma unroll
            for (uint i = 0; i < 16; i++) {
                const uint v = q[i / 4] >> ((i & 3) * 8), b = t[i / 8] >> ((i & 7) * 4);
                d[i] = half4(float4(N2_L3[(v & 3) | ((b & 1) << 2)], N2_L3[((v >> 2) & 3) | ((b & 2) << 1)],
                                    N2_L3[((v >> 4) & 3) | (b & 4)], N2_L3[((v >> 6) & 3) | ((b & 8) >> 1)]) * s);
            }
        }
    }
}

template <int N, typename TX, typename CT>
inline void n2_head_store(thread CT & cT, device float * out, constant N2HeadArgs & a, threadgroup float * f, uint ts, int nt, uint tok, float s, ushort lane) {
    auto o = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(f, dextents<int32_t, 2>(32, N));
    cT.store(o);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < nt; t++) out[(ulong) (ts + t) * a.ldo + tok] = f[t * 32 + lane] * s;
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
// Grid: 32-row tiles, 32 threads. N0 + N1 tokens share one unpack; a step of more tokens repeats it.
template <int TIER, int N0, int N1>
kernel void k_n2_head(device const uchar * W [[buffer(0)]], device const uint * PB [[buffer(1)]], device float * A [[buffer(2)]],
                      constant uint * tab [[buffer(17)]], constant N2HeadArgs & a [[buffer(5)]],
                      uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    typedef typename conditional<TIER == 3, int8_t, half>::type WT;
    threadgroup WT sa[2048] __attribute__((aligned(16)));
    threadgroup float f[32 * N0];
    device const uchar * pay = W + (ulong(a.pay_hi) << 32 | a.pay_lo);
    device const half * sc = (device const half *) (W + (ulong(a.sc_hi) << 32 | a.sc_lo));
    device half * xh = (device half *) (A + a.xh_off);
    const uint row = tile * 32 + lane, tok = PB[a.tok_off + a.row0 + row];
    const float s = TIER == 3 ? float(sc[row]) * N2_TRELLIS_UNIT : 1.0f;
    typedef mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(N0, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> M0;
    typedef mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(N1 ? N1 : 8, 32, 64, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> M1;
    auto tW = tensor<threadgroup WT, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(64, 32));
    for (uint t0 = 0; t0 < a.T; t0 += N0 + N1) {
        const int n0 = min(N0, (int) (a.T - t0)), n1 = max(0, min(N1, (int) (a.T - t0) - N0));
        M0 m0; M1 m1;
        auto x0 = tensor(xh + (ulong) t0 * E, dextents<int32_t, 2>((int) E, n0), array<int, 2>({1, (int) E}));
        auto x1 = tensor(xh + (ulong) (t0 + (n1 ? N0 : 0)) * E, dextents<int32_t, 2>((int) E, max(n1, 1)), array<int, 2>({1, (int) E}));
        auto c0 = m0.template get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
        auto c1 = m1.template get_destination_cooperative_tensor<decltype(x1), decltype(tW), float>();
        uint prev = 0;
        for (uint c = 0; c < 36; c++) {
            n2_head_stage<TIER>(pay, sc, tile, c, lane, tab, prev, sa);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            { auto sx = x0.slice(c * 64, 0); m0.run(sx, tW, c0); }
            if (N1 && n1) { auto sx = x1.slice(c * 64, 0); m1.run(sx, tW, c1); }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        n2_head_store<N0, decltype(x0)>(c0, A + a.out_off, a, f, t0, n0, tok, s, lane);
        if (N1 && n1) n2_head_store<N1 ? N1 : 8, decltype(x1)>(c1, A + a.out_off, a, f, t0 + N0, n1, tok, s, lane);
    }
}
#define N2_HEAD(TIER, N0, N1) template [[host_name("k_n2_head_t" #TIER "_" #N0 "_" #N1)]] kernel void k_n2_head<TIER, N0, N1>(device const uchar *, device const uint *, device float *, constant uint *, constant N2HeadArgs &, uint, ushort);
#define N2_HEADS(N0, N1) N2_HEAD(1, N0, N1) N2_HEAD(2, N0, N1) N2_HEAD(3, N0, N1)
#ifdef N2_HEAD_SHAPES     // the bench also times split shapes
N2_HEADS(16, 8) N2_HEADS(16, 16)
#endif
N2_HEADS(8, 0) N2_HEADS(16, 0) N2_HEADS(24, 0) N2_HEADS(32, 0)

// t0: raw rows, rotated at load, f32 in PB at `sc_lo` (float offset). Grid (rows, tokens), 32 threads.
kernel void k_n2_head_raw(device const uint * PB [[buffer(1)]], device float * A [[buffer(2)]], constant N2HeadArgs & a [[buffer(5)]],
                          uint2 g [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const float4 * w = (device const float4 *) (PB + a.sc_lo + g.x * E) + lane;
    device const half4 * x = (device const half4 *) ((device const half *) (A + a.xh_off) + (ulong) g.y * E) + lane;
    float s = 0.0f;
    for (uint i = 0; i < E / 128; i++) s += dot(w[i * 32], float4(x[i * 32]));
    s = simd_sum(s);
    if (lane == 0) A[a.out_off + (ulong) g.y * a.ldo + PB[a.tok_off + a.row0 + g.x]] = s;
}

// Tests: a checksum of the exact weights of each stored row, sum over k of (2 k + 1) * bits(w[k]) mod 2^32; bits is the half's 16 bits
// (t1, t2) or the byte as a signed integer (t3). Grid as k_n2_head.
template <int TIER>
kernel void k_n2_head_sum(device const uchar * W [[buffer(0)]], device uint * out [[buffer(2)]], constant uint * tab [[buffer(17)]],
                          constant N2HeadArgs & a [[buffer(5)]], uint tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    typedef typename conditional<TIER == 3, int8_t, half>::type WT;
    threadgroup WT sa[2048] __attribute__((aligned(16)));
    uint prev = 0, sum = 0;
    for (uint c = 0; c < 36; c++) {
        n2_head_stage<TIER>(W + (ulong(a.pay_hi) << 32 | a.pay_lo), (device const half *) (W + (ulong(a.sc_hi) << 32 | a.sc_lo)), tile, c, lane, tab, prev, sa);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < 64; i++) sum += (2 * (c * 64 + i) + 1) * (TIER == 3 ? uint(int(sa[lane * 64 + i])) : uint(as_type<ushort>(half(sa[lane * 64 + i]))));
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[a.row0 + tile * 32 + lane] = sum;
}
#define N2_HSUM(T) template [[host_name("k_n2_head_sum" #T)]] kernel void k_n2_head_sum<T>(device const uchar *, device uint *, constant uint *, constant N2HeadArgs &, uint, ushort);
N2_HSUM(1) N2_HSUM(2) N2_HSUM(3)

// Embedding lookup and RMSNorm(token_embd_norm), as k_embed. `tier_of_tok`: 0 = 4 bit, 1 = 3 bit, 2 = trellis of 7 bits a step, 3 = raw
// f32, never rotated. Tiers 0 and 1 are plain little-endian bit streams along the row, one scale per 128. Tier 2: 4 streams of 144
// steps, 126 bytes each, high bit first, tail-biting. The norm does not care about the rotation, so it is taken from the stored row.
struct N2EmbedArgs {
    ulong tier, row, q4, q4_sc, q3, q3_sc, tail, tail_al, raw;      // byte offsets into W
    uint sg_off, q_off, norm_off, out0, out1, stride, tok_off, from_a;      // PB floats; A floats; tokens at `tok_off` words of toks or, with from_a, of A
    float eps; uint pad;                                             // stride: words between tokens
};
inline float4 n2_byte4(uint y) { return float4(as_type<char4>(y)) * N2_TRELLIS_UNIT; }

// Grid: tokens, 144 threads: 16 channels each.
kernel void k_n2_embed(device const uchar * W [[buffer(0)]], device const float * PB [[buffer(1)]], device float * A [[buffer(2)]],
                       constant uint * tab [[buffer(17)]], constant N2EmbedArgs & a [[buffer(5)]], device const int * toks [[buffer(6)]],
                       uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       ushort sgi [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float tg[E];
    threadgroup float sh[32];
    const uint tok = uint(a.from_a ? as_type<int>(A[a.tok_off + t * a.stride]) : toks[a.tok_off + t * a.stride]);
    const uint tier = W[a.tier + tok], row = ((device const uint *) (W + a.row))[tok], base = uint(tid) * 16, blk = base / 256, b0 = base % 256;
    float4 v[4];
    if (tier == 0) {
        const uint2 q = *(device const packed_uint2 *) (W + a.q4 + (ulong) row * (E / 2) + base / 2);
        const float s = float(((device const half *) (W + a.q4_sc))[row * (E / 128) + base / 128]);
        for (uint i = 0; i < 4; i++) { const uint n = q[i / 2] >> ((i & 1) * 16); v[i] = float4(N2_L4[n & 15], N2_L4[(n >> 4) & 15], N2_L4[(n >> 8) & 15], N2_L4[(n >> 12) & 15]) * s; }
    } else if (tier == 1) {
        device const uchar * p = W + a.q3 + (ulong) row * (E / 8 * 3) + base / 8 * 3;
        const float s = float(((device const half *) (W + a.q3_sc))[row * (E / 128) + base / 128]);
        const uint q[2] = { uint(p[0]) | uint(p[1]) << 8 | uint(p[2]) << 16, uint(p[3]) | uint(p[4]) << 8 | uint(p[5]) << 16 };
        for (uint i = 0; i < 4; i++) { const uint n = q[i / 2] >> ((i & 1) * 12); v[i] = float4(N2_L3[n & 7], N2_L3[(n >> 3) & 7], N2_L3[(n >> 6) & 7], N2_L3[(n >> 9) & 7]) * s; }
    } else if (tier == 2) {
        device const uchar * p = W + a.tail + ((ulong) row * 4 + base / 576) * 126;
        const float s = float(((device const half *) (W + a.tail_al))[row]);
        const uint s0 = base % 576 / 4;
        ushort4 st;
        for (uint i = 0; i < 4; i++) {          // state: the 16 bits before bit 7 (step + 1), taken around the end of the stream
            const uint b = (7 * (s0 + i + 1) + 1008 - 16) % 1008, y = b / 8;
            const uint z = uint(p[y]) << 16 | uint(p[(y + 1) % 126]) << 8 | uint(p[(y + 2) % 126]);
            st[i] = ushort(z >> (8 - b % 8));
        }
        const uint4 o = n2_code<1>(st, tab);
        for (uint i = 0; i < 4; i++) v[i] = n2_byte4(o[i]) * s;
    } else {
        device const packed_float4 * r = (device const packed_float4 *) (W + a.raw + (ulong) row * (E * 4) + base * 4);
        for (uint i = 0; i < 4; i++) v[i] = float4(r[i]);
    }
    float ss = dot(v[0], v[0]) + dot(v[1], v[1]) + dot(v[2], v[2]) + dot(v[3], v[3]);
    // tg_sum over 144 threads: the last simdgroup is half full
    ss = simd_sum(ss);
    if (simd_is_first()) sh[sgi] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ss = 0.0f;
    for (uint i = 0; i < 5; i++) ss += sh[i];
    device const float4 * sg = (device const float4 *) (PB + a.sg_off + base);
    float nrm = rsqrt(ss / E + a.eps);
    if (tier != 3) {                            // inverse of k_n2_rot: the Hadamard factor, then Q transposed, then the signs
        n2_h16(v);
        threadgroup float4 * tv = (threadgroup float4 *) (tg + base);
        for (int i = 0; i < 4; i++) tv[i] = v[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * p = tg + blk * 256 + b0 / 16;
        for (int i = 0; i < 4; i++) v[i] = float4(p[(4 * i) * 16], p[(4 * i + 1) * 16], p[(4 * i + 2) * 16], p[(4 * i + 3) * 16]);
        n2_h16(v);
        for (int i = 0; i < 16; i++) p[i * 16] = v[i / 4][i % 4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < 4; i++) v[i] = 0.0f;
        for (uint k = 0; k < 9; k++) {
            const float q = PB[a.q_off + k * 9 + blk];
            threadgroup const float4 * h = (threadgroup const float4 *) (tg + k * 256 + b0);
            for (int i = 0; i < 4; i++) v[i] += q * h[i];
        }
        nrm *= 1.0f / 16.0f;
        for (int i = 0; i < 4; i++) v[i] *= sg[i];
    }
    device const float4 * w = (device const float4 *) (PB + a.norm_off + base);
    for (int i = 0; i < 4; i++) {
        const float4 o = v[i] * nrm * w[i];
        ((device float4 *) (A + a.out0 + t * E + base))[i] = o;
        ((device float4 *) (A + a.out1 + t * E + base))[i] = o;
    }
}
#endif // NO_MPP
