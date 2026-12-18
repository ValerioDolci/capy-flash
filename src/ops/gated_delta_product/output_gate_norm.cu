// Implements: gdp_output_gate_norm of include/ninfer/ops/gated_delta_product.h
// One warp per (head, column) group of 64: two elements per lane, a fixed butterfly sum of the
// squares, one BF16 rounding per element.
#include "ops/gated_delta_product/launch.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/common/pdl_launch.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product {
namespace {

constexpr int kGroup  = 64;
constexpr int kBlock  = 256;
constexpr int kGroups = kBlock / 32;

__device__ __forceinline__ float silu(float x) { return x / (1.0F + expf(-x)); }

__global__ void __launch_bounds__(kBlock)
    output_gate_norm_kernel(const __nv_bfloat162* __restrict__ o,
                            const __nv_bfloat162* __restrict__ z,
                            const __nv_bfloat162* __restrict__ weight, float eps,
                            __nv_bfloat162* __restrict__ y, int heads, std::int64_t groups) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const std::int64_t group =
        static_cast<std::int64_t>(blockIdx.x) * kGroups + (static_cast<int>(threadIdx.x) >> 5);
    const bool live = group < groups;
    float2 w        = make_float2(0.0F, 0.0F);
    if (live) {
        const auto head = static_cast<int>(group % heads);
        w               = __bfloat1622float2(weight[head * (kGroup / 2) + lane]);
    }
    pdl_enter();
    if (!live) { return; }
    const std::int64_t index = group * (kGroup / 2) + lane;
    const float2 ov          = __bfloat1622float2(o[index]);
    const float2 zv          = __bfloat1622float2(z[index]);
    const float m0           = ov.x * silu(zv.x);
    const float m1           = ov.y * silu(zv.y);
    const float squares      = warp_sum(fmaf(m1, m1, m0 * m0));
    const float inv          = rsqrtf(squares / static_cast<float>(kGroup) + eps);
    y[index]                 = __floats2bfloat162_rn(m0 * inv * w.x, m1 * inv * w.y);
}

} // namespace

void output_gate_norm_launch(const Tensor& o, const Tensor& z, const Tensor& weight, float eps,
                             Tensor& y, cudaStream_t stream) {
    const int heads           = o.ne[1];
    const std::int64_t tokens = o.ne[2];
    const std::int64_t groups = tokens * heads;
    const auto blocks         = static_cast<unsigned>((groups + kGroups - 1) / kGroups);
    launch_maybe_dependent(
        tokens <= kDependentLaunchMaxTokens, dim3(blocks), dim3(kBlock), 0, stream,
        output_gate_norm_kernel, static_cast<const __nv_bfloat162*>(o.data),
        static_cast<const __nv_bfloat162*>(z.data), static_cast<const __nv_bfloat162*>(weight.data),
        eps, static_cast<__nv_bfloat162*>(y.data), heads, groups);
}

} // namespace ninfer::ops::detail::gated_delta_product
