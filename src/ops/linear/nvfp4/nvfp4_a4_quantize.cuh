#pragma once
#include "ops/common/math.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_layout.h"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {
// The TMA route reads a whole [128 or 256 tokens, kNvfp4ScaleTileGroups groups] tile of
// activation scales per request. Row-major by token that tile is 16 bytes per row at the plane's
// row stride, so one stage would require a small request for each token. Writing the same bytes
// tile-contiguous makes the request wide. The byte order inside a tile is unchanged, so the shared
// image the MMA reads is identical.
//
// It addresses whole tiles, so a ragged token count is padded up to one and that padding is
// written with zeroes below. launch_nvfp4_a4_quantize checks that the plane was allocated
// for the padded count before this layout is selected.
template <class Geometry, Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_tiled_scale_offset(int token, int group) {
    constexpr int kGroupsPerTile = kNvfp4ScaleTileGroups;
    constexpr int kTilesPerPlane = Geometry::kGroupsPerRow / kGroupsPerTile;
    constexpr int kBlockTokens   = kNvfp4ScaleTileTokens<Layout>;
    const int token_tile         = token / kBlockTokens;
    const int group_tile         = group / kGroupsPerTile;
    const int tile               = token_tile * kTilesPerPlane + group_tile;
    return static_cast<std::int64_t>(tile) * kBlockTokens * kGroupsPerTile +
           static_cast<std::int64_t>(token - token_tile * kBlockTokens) * kGroupsPerTile +
           (group - group_tile * kGroupsPerTile);
}

template <class Geometry, int Threads, Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(Threads, 512 / Threads) void nvfp4_a4_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t tokens, std::int32_t written_tokens,
    float input_scale_divisor) {
    static_assert(Threads == 128 || Threads == 256 || Threads == 512);
    static_assert(Layout == Nvfp4ScaleLayout::RowMajor ||
                  (Geometry::kInputRows / 16) % kNvfp4ScaleTileGroups == 0);
    constexpr int kGroupsPerRow = Geometry::kInputRows / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int tasks = tokens * kGroupsPerRow;
    if (task >= tasks) {
        // The tiled plane is addressed in whole tiles, so the launch covers the padding of the last
        // one. A padded token owns no input and no code byte, only the scale the consumer's tile
        // will read; zero it so it is defined rather than whatever the arena last held.
        // written_tokens is the extent the plane was allocated for and bounds this store; it equals
        // tokens for the row-major layout, which stops at the real count.
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = task / kGroupsPerRow;
            if (pad_token < written_tokens) {
                const int pad_group = task - pad_token * kGroupsPerRow;
                scales[nvfp4_tiled_scale_offset<Geometry, Layout>(pad_token, pad_group)] = 0;
            }
        }
        return;
    }

    const int token                   = task / kGroupsPerRow;
    const int group                   = task - token * kGroupsPerRow;
    const Nvfp4QuantizedK16 quantized = quantize_nvfp4_k16(
        input + static_cast<std::int64_t>(token) * Geometry::kInputRows + group * 16,
        input_scale_divisor);
    auto* code_destination =
        codes + static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
    store_vec(code_destination, make_uint2(quantized.codes_lo, quantized.codes_hi));
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scales[nvfp4_tiled_scale_offset<Geometry, Layout>(token, group)] = quantized.scale;
    } else {
        scales[static_cast<std::int64_t>(token) * kGroupsPerRow + group] = quantized.scale;
    }
}

// The quantizer of a down projection's input u = silu(gate) * up, read from its gate|up projection
// [2K, T] (gate rows [0, K), up rows [K, 2K)): each value of u is formed with silu_mul's arithmetic
// (silu_and_mul.cuh: silu in FP32 times up, one round to BF16), and each group of 16 is quantized
// as nvfp4_a4_quantize_kernel quantizes the stored u. The codes and scales are therefore those of
// silu_mul followed by that kernel, without u in global memory.
// quantize_nvfp4_k16 (nvfp4_codec.cuh) on sixteen BF16 values held as eight pairs (value 2i in the
// low half of word i) instead of read from memory: the same operations in the same order.
__device__ __forceinline__ Nvfp4QuantizedK16
quantize_nvfp4_k16_pairs(const std::uint32_t (&represented)[8], float input_scale_divisor) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = bf16x2_bits_to_float2(represented[pair]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    Nvfp4QuantizedK16 result{};
    const float scale_unencoded = __fdiv_rn(input_scale_divisor * max_abs, 6.0F);
    result.scale                = __nv_cvt_float_to_fp8(scale_unencoded, __NV_SATFINITE, __NV_E4M3);
    if (result.scale == 0) { return result; }

    const float decoded_scale = decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x * input_scale_divisor, decoded_scale);
        values[pair].y = __fdiv_rn(values[pair].y * input_scale_divisor, decoded_scale);
    }
    pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

__device__ __forceinline__ std::uint32_t nvfp4_silu_mul_pair(std::uint32_t gate, std::uint32_t up) {
    const float2 g              = bf16x2_bits_to_float2(gate);
    const float2 u              = bf16x2_bits_to_float2(up);
    const __nv_bfloat162 result = __floats2bfloat162_rn(silu(g.x) * u.x, silu(g.y) * u.y);
    return *reinterpret_cast<const std::uint32_t*>(&result);
}

template <class Geometry, int Threads, Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(Threads, 512 / Threads) void nvfp4_a4_swiglu_quantize_kernel(
    const __nv_bfloat16* __restrict__ gate_up, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, std::int32_t tokens, std::int32_t written_tokens,
    float input_scale_divisor) {
    static_assert(Threads == 128 || Threads == 256 || Threads == 512);
    static_assert(Layout == Nvfp4ScaleLayout::RowMajor ||
                  (Geometry::kInputRows / 16) % kNvfp4ScaleTileGroups == 0);
    constexpr int kGroupsPerRow = Geometry::kInputRows / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int tasks = tokens * kGroupsPerRow;
    if (task >= tasks) {
        // The padding of the last tile, as in nvfp4_a4_quantize_kernel.
        if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
            const int pad_token = task / kGroupsPerRow;
            if (pad_token < written_tokens) {
                const int pad_group = task - pad_token * kGroupsPerRow;
                scales[nvfp4_tiled_scale_offset<Geometry, Layout>(pad_token, pad_group)] = 0;
            }
        }
        return;
    }

    const int token = task / kGroupsPerRow;
    const int group = task - token * kGroupsPerRow;
    const __nv_bfloat16* gate =
        gate_up + static_cast<std::int64_t>(token) * (2 * Geometry::kInputRows) + group * 16;
    const __nv_bfloat16* up = gate + Geometry::kInputRows;
    const uint4 gate0 = load_vec<uint4>(gate), gate1 = load_vec<uint4>(gate + 8);
    const uint4 up0 = load_vec<uint4>(up), up1 = load_vec<uint4>(up + 8);
    const std::uint32_t represented[8] = {
        nvfp4_silu_mul_pair(gate0.x, up0.x), nvfp4_silu_mul_pair(gate0.y, up0.y),
        nvfp4_silu_mul_pair(gate0.z, up0.z), nvfp4_silu_mul_pair(gate0.w, up0.w),
        nvfp4_silu_mul_pair(gate1.x, up1.x), nvfp4_silu_mul_pair(gate1.y, up1.y),
        nvfp4_silu_mul_pair(gate1.z, up1.z), nvfp4_silu_mul_pair(gate1.w, up1.w),
    };
    const Nvfp4QuantizedK16 quantized = quantize_nvfp4_k16_pairs(represented, input_scale_divisor);
    auto* code_destination =
        codes + static_cast<std::int64_t>(token) * Geometry::kCodeBytesPerRow + group * 8;
    store_vec(code_destination, make_uint2(quantized.codes_lo, quantized.codes_hi));
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        scales[nvfp4_tiled_scale_offset<Geometry, Layout>(token, group)] = quantized.scale;
    } else {
        scales[static_cast<std::int64_t>(token) * kGroupsPerRow + group] = quantized.scale;
    }
}

} // namespace ninfer::ops::detail
