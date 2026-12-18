// ninfer::ops - dsa_append: K/V rows in the layer's profile and the normalized indexer key, both
// encoded with the FP8 group codec (codec.cuh) into page-major planes.
#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/dsa/codec.cuh"
#include "ops/dsa/launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::detail {
namespace {

using dsa::encode4;
using dsa::group_scale;
using dsa::plane_offset;
using dsa::warp_max;
using dsa::warp_sum;

// Warps 0-3 write K group 0, K group 1, V group 0, V group 1; warp 4 writes the indexer key.
constexpr int kAppendThreads  = 160;
constexpr float kLayerNormEps = 1.0e-6F;

struct AppendParams {
    const std::uint16_t* k;
    const std::uint16_t* v;
    const std::uint16_t* index_key;
    const std::uint16_t* norm_weight;
    const std::uint16_t* norm_bias;
    const std::int32_t* cache_positions;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    const std::int32_t* block_tables;
    std::int32_t table_stride;
    std::int32_t width;
    void* k_codes;
    void* v_codes;
    float* k_scales;
    float* v_scales;
    std::uint8_t* index_codes;
    float* index_scales;
};

__device__ __forceinline__ float bf16_low(std::uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_high(std::uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000U);
}

__device__ __forceinline__ float bf16_rn(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

template <bool Fp8, bool Masked>
__global__ void __launch_bounds__(kAppendThreads) dsa_append_kernel(AppendParams p) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    const int column = static_cast<int>(blockIdx.x);
    const int lane_b = column / p.width;
    if constexpr (Masked) {
        if (column - lane_b * p.width >= p.valid_columns[lane_b]) { return; }
    }
    const std::int32_t position = p.cache_positions[column];
    const std::int32_t* table =
        p.block_tables + static_cast<std::int64_t>(p.table_rows[lane_b]) * p.table_stride;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d    = lane * 4;

    if (warp < 4) {
        const bool value  = warp >= 2;
        const int group   = warp & 1;
        const int leading = group * dsa::kGroup + d;
        const std::uint16_t* src =
            (value ? p.v : p.k) + static_cast<std::int64_t>(column) * kDsaHeadDim + leading;
        const uint2 raw = *reinterpret_cast<const uint2*>(src);
        void* plane     = value ? p.v_codes : p.k_codes;
        if constexpr (!Fp8) {
            *reinterpret_cast<uint2*>(static_cast<std::uint16_t*>(plane) +
                                      plane_offset<kDsaHeadDim>(table, position, leading)) = raw;
        } else {
            const float x0 = bf16_low(raw.x), x1 = bf16_high(raw.x);
            const float x2 = bf16_low(raw.y), x3 = bf16_high(raw.y);
            const float amax =
                warp_max(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
            const dsa::GroupScale s = group_scale(amax);
            *reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(plane) +
                                              plane_offset<kDsaHeadDim>(table, position, leading)) =
                encode4(x0, x1, x2, x3, s.inverse);
            if (lane == 0) {
                (value ? p.v_scales
                       : p.k_scales)[plane_offset<dsa::kGroupsPerRow>(table, position, group)] =
                    s.scale;
            }
        }
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(
        p.index_key + static_cast<std::int64_t>(column) * kDsaIndexDim + d);
    const uint2 wr   = *reinterpret_cast<const uint2*>(p.norm_weight + d);
    const uint2 br   = *reinterpret_cast<const uint2*>(p.norm_bias + d);
    const float x[4] = {bf16_low(raw.x), bf16_high(raw.x), bf16_low(raw.y), bf16_high(raw.y)};
    const float w[4] = {bf16_low(wr.x), bf16_high(wr.x), bf16_low(wr.y), bf16_high(wr.y)};
    const float b[4] = {bf16_low(br.x), bf16_high(br.x), bf16_low(br.y), bf16_high(br.y)};
    constexpr float kInvDim = 1.0F / static_cast<float>(kDsaIndexDim);
    const float mean        = warp_sum((x[0] + x[1]) + (x[2] + x[3])) * kInvDim;
    float centered[4];
    float squares = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        centered[i] = x[i] - mean;
        squares     = fmaf(centered[i], centered[i], squares);
    }
    const float var  = warp_sum(squares) * kInvDim;
    const float rstd = __frcp_rn(__fsqrt_rn(var + kLayerNormEps));
    float y[4];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] = bf16_rn(fmaf(centered[i] * rstd, w[i], b[i]));
        amax = fmaxf(amax, fabsf(y[i]));
    }
    const dsa::GroupScale s = group_scale(warp_max(amax));
    *reinterpret_cast<std::uint32_t*>(p.index_codes +
                                      plane_offset<kDsaIndexDim>(table, position, d)) =
        encode4(y[0], y[1], y[2], y[3], s.inverse);
    if (lane == 0) { p.index_scales[plane_offset<1>(table, position, 0)] = s.scale; }
}

} // namespace

void dsa_append_launch(const Tensor& k, const Tensor& v, const Tensor& index_key,
                       const Tensor& key_norm_weight, const Tensor& key_norm_bias,
                       const Tensor& cache_positions, const Tensor& valid_columns,
                       const Tensor& table_rows, const DsaKvLayerView& kv, cudaStream_t stream) {
    AppendParams p{};
    p.k               = static_cast<const std::uint16_t*>(k.data);
    p.v               = static_cast<const std::uint16_t*>(v.data);
    p.index_key       = static_cast<const std::uint16_t*>(index_key.data);
    p.norm_weight     = static_cast<const std::uint16_t*>(key_norm_weight.data);
    p.norm_bias       = static_cast<const std::uint16_t*>(key_norm_bias.data);
    p.cache_positions = static_cast<const std::int32_t*>(cache_positions.data);
    p.valid_columns   = static_cast<const std::int32_t*>(valid_columns.data);
    p.table_rows      = static_cast<const std::int32_t*>(table_rows.data);
    p.block_tables    = static_cast<const std::int32_t*>(kv.block_tables.data);
    p.table_stride    = kv.block_tables.ne[0];
    p.width           = cache_positions.ne[0];
    p.k_codes         = kv.k_codes.data;
    p.v_codes         = kv.v_codes.data;
    p.k_scales        = static_cast<float*>(kv.k_scales.data);
    p.v_scales        = static_cast<float*>(kv.v_scales.data);
    p.index_codes     = static_cast<std::uint8_t*>(kv.index_codes.data);
    p.index_scales    = static_cast<float*>(kv.index_scales.data);

    const auto columns = static_cast<unsigned>(cache_positions.numel());
    const bool fp8     = kv.profile == DsaKvProfile::Fp8E4M3G128;
    const bool masked  = valid_columns.data != nullptr;
    const dim3 grid(columns), block(kAppendThreads);
    if (fp8 && masked) {
        CUDA_CHECK(
            pdl::launch_dependent({grid, block, 0, stream}, dsa_append_kernel<true, true>, p));
    } else if (fp8) {
        CUDA_CHECK(
            pdl::launch_dependent({grid, block, 0, stream}, dsa_append_kernel<true, false>, p));
    } else if (masked) {
        CUDA_CHECK(
            pdl::launch_dependent({grid, block, 0, stream}, dsa_append_kernel<false, true>, p));
    } else {
        CUDA_CHECK(
            pdl::launch_dependent({grid, block, 0, stream}, dsa_append_kernel<false, false>, p));
    }
}

} // namespace ninfer::ops::detail
