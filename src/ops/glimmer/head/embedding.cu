#include "ops/glimmer/head/launch.h"

#include "core/device.h"
#include "ops/common/memory.cuh"
#include "ops/common/pdl_launch.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

// One CTA per column, one thread per group of 16 values: the thread reads the group's 8 code bytes
// and its scale byte from the row record and keeps the 16 values in registers through the norm.
constexpr int kGroups = kGlimmerHidden / 16;
constexpr int kWarps  = kGroups / 32;
static_assert(kGroups % 32 == 0);

template <bool Normalize, bool Vector>
__global__ __launch_bounds__(kGroups) void glimmer_embedding_nvfp4_kernel(
    const std::int32_t* __restrict__ ids, const std::uint8_t* __restrict__ table,
    float global_scale, float eps, __nv_bfloat16* __restrict__ out) {
    pdl_enter();
    const int column   = static_cast<int>(blockIdx.x);
    const int group    = static_cast<int>(threadIdx.x);
    const auto* record = table + static_cast<std::int64_t>(ids[column]) * kGlimmerEmbeddingRow;
    const uint2 codes  = load_vec<uint2>(record + group * 8);
    const float scale  = decode_nvfp4_e4m3(record[kGlimmerHidden / 2 + group]);
    const unsigned words[2]{codes.x, codes.y};
    float values[16];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const float2 code =
            decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(words[pair / 4] >> (8 * (pair % 4))));
        values[2 * pair]     = __fmul_rn(__fmul_rn(code.x, scale), global_scale);
        values[2 * pair + 1] = __fmul_rn(__fmul_rn(code.y, scale), global_scale);
    }
    if constexpr (Normalize) {
        __shared__ float partial[kWarps];
        __shared__ float inverse;
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < 16; ++i) sum = fmaf(values[i], values[i], sum);
        sum = warp_reduce_sum(sum);
        if ((group & 31) == 0) partial[group >> 5] = sum;
        __syncthreads();
        if (group == 0) {
            float total = 0.0F;
#pragma unroll
            for (int warp = 0; warp < kWarps; ++warp) total += partial[warp];
            inverse = __frsqrt_rn(__fdiv_rn(total, static_cast<float>(kGlimmerHidden)) + eps);
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 16; ++i) values[i] = __fmul_rn(values[i], inverse);
    }
    auto* destination = out + static_cast<std::int64_t>(column) * kGlimmerHidden + group * 16;
    if constexpr (Vector) {
        unsigned packed[8];
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            const __nv_bfloat162 value =
                __floats2bfloat162_rn(values[2 * pair], values[2 * pair + 1]);
            packed[pair] = *reinterpret_cast<const unsigned*>(&value);
        }
        store_vec(destination, make_uint4(packed[0], packed[1], packed[2], packed[3]));
        store_vec(destination + 8, make_uint4(packed[4], packed[5], packed[6], packed[7]));
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) destination[i] = __float2bfloat16_rn(values[i]);
    }
}

template <bool Normalize, bool Vector>
void launch(const std::int32_t* ids, const std::uint8_t* table, float global_scale, float eps,
            __nv_bfloat16* out, std::int32_t columns, cudaStream_t stream) {
    launch_maybe_dependent(columns <= kDependentLaunchMaxTokens, dim3(columns), dim3(kGroups), 0,
                           stream, glimmer_embedding_nvfp4_kernel<Normalize, Vector>, ids, table,
                           global_scale, eps, out);
}

} // namespace

void launch_glimmer_embedding_nvfp4(const std::int32_t* ids, const std::uint8_t* table,
                                    float global_scale, bool normalize, float eps,
                                    __nv_bfloat16* out, std::int32_t columns, cudaStream_t stream) {
    const bool vector = (reinterpret_cast<std::uintptr_t>(out) & 15U) == 0;
    if (normalize) {
        if (vector)
            launch<true, true>(ids, table, global_scale, eps, out, columns, stream);
        else
            launch<true, false>(ids, table, global_scale, eps, out, columns, stream);
    } else {
        if (vector)
            launch<false, true>(ids, table, global_scale, eps, out, columns, stream);
        else
            launch<false, false>(ids, table, global_scale, eps, out, columns, stream);
    }
}

} // namespace ninfer::ops::detail
