#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define HD 128
#define ROWS 16u
#define AK 32u
#pragma clang fp contract(off) reassociate(off)

struct PArgs { uint nr, nk, mode, pad; };

// QK probe: TG t reads Q[t][nr][HD] half, K[t][AK][HD] half; writes S[t][ROWS][AK] float.
kernel void p_qk(device half * Q [[buffer(0)]], device half * K [[buffer(1)]], device float * S [[buffer(2)]],
                 constant PArgs & a [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float ss[ROWS * AK];
    for (uint r = 0; r < ROWS; ++r) ss[r * AK + lane] = -777.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto tQ = tensor(Q + ulong(tg.x) * ROWS * HD, dextents<int32_t, 2>(HD, (int) a.nr), array<int, 2>({1, HD}));
    auto tK = tensor(K + ulong(tg.x) * AK * HD, dextents<int32_t, 2>(HD, (int) a.nk), array<int, 2>({1, HD}));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(ss, dextents<int32_t, 2>(AK, ROWS));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(
        ROWS, AK, HD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm_qk;
    auto cS = mm_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    mm_qk.run(tQ, tK, cS);
    cS.store(tS);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0; r < ROWS; ++r) S[(ulong(tg.x) * ROWS + r) * AK + lane] = ss[r * AK + lane];
}

// PV probe: TG t reads P[t][ROWS][AK] float, V[t][AK][HD] half, O0[t][ROWS][HD] float initial; writes O[t][ROWS][HD].
kernel void p_pv(device float * P [[buffer(0)]], device half * V [[buffer(1)]], device float * O [[buffer(2)]],
                 device float * O0 [[buffer(3)]], constant PArgs & a [[buffer(5)]],
                 uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float sp[ROWS * AK];
    for (uint r = 0; r < ROWS; ++r) sp[r * AK + lane] = P[(ulong(tg.x) * ROWS + r) * AK + lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto tP = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sp, dextents<int32_t, 2>(AK, (int) a.nr), array<int, 2>({1, AK}));
    auto tV = tensor(V + ulong(tg.x) * AK * HD, dextents<int32_t, 2>(HD, (int) a.nk), array<int, 2>({1, HD}));
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(
        ROWS, HD, AK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm_pv;
    auto cO = mm_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (short i = 0; i < cO.get_capacity(); ++i) {
        const auto ix = cO.get_multidimensional_index(i);
        cO[i] = O0[(ulong(tg.x) * ROWS + uint(ix[1])) * HD + uint(ix[0])];
    }
    mm_pv.run(tP, tV, cO);
    for (short i = 0; i < cO.get_capacity(); ++i) {
        const auto ix = cO.get_multidimensional_index(i);
        if (uint(ix[1]) < ROWS && uint(ix[0]) < HD) O[(ulong(tg.x) * ROWS + uint(ix[1])) * HD + uint(ix[0])] = cO[i];
    }
}
