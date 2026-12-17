#pragma once

// Implements: include/ninfer/ops/scaled_residual_add.h
// Match: contiguous BF16 [D,T]; 16-byte packs when D % 8 == 0 and every operand is 16-byte
// aligned, scalar elements otherwise. Threads span the features of a column and loop over the
// columns, so gamma is read once per thread. The BF16 x BF16 product is exact in FP32, so its
// rounding to BF16 is the contract's first rounding; the FP32 sum of two BF16 values rounds to the
// same BF16 as the exact sum.

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops {

__device__ __forceinline__ float scaled_residual_add_value(float gamma, float update, float x) {
    return __fadd_rn(x, __bfloat162float(__float2bfloat16_rn(__fmul_rn(gamma, update))));
}

__global__ void __launch_bounds__(128)
    scaled_residual_add_bf16x8_kernel(const Bf16x8Pack* __restrict__ gamma,
                                      const Bf16x8Pack* __restrict__ update,
                                      Bf16x8Pack* __restrict__ x, std::int32_t feature_packs,
                                      std::int32_t tokens) {
    const int pack = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (pack >= feature_packs) return;
    const Bf16x8Pack g = load_vec<Bf16x8Pack>(gamma + pack);
    for (int t = static_cast<int>(blockIdx.y); t < tokens; t += static_cast<int>(gridDim.y)) {
        const std::int64_t i = static_cast<std::int64_t>(t) * feature_packs + pack;
        const Bf16x8Pack u   = load_vec<Bf16x8Pack>(update + i);
        Bf16x8Pack v         = load_vec<Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            v.pair[pair] = __floats2bfloat162_rn(
                scaled_residual_add_value(__low2float(g.pair[pair]), __low2float(u.pair[pair]),
                                          __low2float(v.pair[pair])),
                scaled_residual_add_value(__high2float(g.pair[pair]), __high2float(u.pair[pair]),
                                          __high2float(v.pair[pair])));
        }
        store_vec(x + i, v);
    }
}

__global__ void __launch_bounds__(128)
    scaled_residual_add_scalar_kernel(const __nv_bfloat16* __restrict__ gamma,
                                      const __nv_bfloat16* __restrict__ update,
                                      __nv_bfloat16* __restrict__ x, std::int32_t features,
                                      std::int32_t tokens) {
    const int d = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= features) return;
    const float g = __bfloat162float(gamma[d]);
    for (int t = static_cast<int>(blockIdx.y); t < tokens; t += static_cast<int>(gridDim.y)) {
        const std::int64_t i = static_cast<std::int64_t>(t) * features + d;
        x[i]                 = __float2bfloat16_rn(
            scaled_residual_add_value(g, __bfloat162float(update[i]), __bfloat162float(x[i])));
    }
}

} // namespace ninfer::ops
