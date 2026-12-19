// ninfer::ops - glimmer_norm_residual_norm (ninfer/ops/glimmer_norm.h): one CTA per column runs
// the post norm, the residual add and the next norm of the chain it replaces, with that chain's
// arithmetic; the two-operand form first adds the all-reduce's two partials as its combine does.
#include "ninfer/ops/glimmer_norm.h"

#include "core/device.h"
#include "ops/common/pdl_launch.cuh"
#include "ops/common/validate.h"
#include "ops/kernel/rmsnorm.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kBlock     = 256;
constexpr int kWidth     = 6656;
constexpr int kPerThread = kWidth / kBlock;
static_assert(kWidth % kBlock == 0);

// 1 / sqrt(sum / d + eps) of the 256 per-thread partial sums, added over rmsnorm_generic_kernel's
// tree (shared memory down to 32 values, then shuffles adding the same pairs); every thread gets
// it. `d` is passed at run time so the mean takes the generic kernel's division.
__device__ __forceinline__ float block_inverse_rms(float partial, std::int32_t d, float eps,
                                                   float* scratch, float* inverse) {
    const int t = static_cast<int>(threadIdx.x);
    scratch[t]  = partial;
    __syncthreads();
#pragma unroll
    for (int stride = kBlock / 2; stride >= kWarpSize; stride >>= 1) {
        if (t < stride) { scratch[t] += scratch[t + stride]; }
        __syncthreads();
    }
    if (t < kWarpSize) {
        float sum = scratch[t];
#pragma unroll
        for (int stride = kWarpSize / 2; stride > 0; stride >>= 1) {
            sum += __shfl_down_sync(kFullWarpMask, sum, stride);
        }
        if (t == 0) { *inverse = rsqrtf(sum / static_cast<float>(d) + eps); }
    }
    __syncthreads();
    return *inverse;
}

// Thread t owns elements t, t + 256, ... of its column, as rmsnorm_generic_kernel does for both
// norms; the residual add is residual_add's (FP32 sum of the two BF16 values, rounded once).
template <RmsEpilogue Next>
__launch_bounds__(kBlock) __global__
    void norm_residual_norm_kernel(const __nv_bfloat16* y, const __nv_bfloat16* post_gain,
                                   __nv_bfloat16* x, const __nv_bfloat16* next_gain,
                                   __nv_bfloat16* h, std::int32_t d, float post_eps,
                                   float next_eps) {
    __shared__ float scratch[kBlock];
    __shared__ float inverse[2];
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * kWidth;
    const int t             = static_cast<int>(threadIdx.x);
    float yv[kPerThread], xv[kPerThread], post[kPerThread], next[kPerThread];
    // The gains are weights: read before the wait for the kernel this one may overlap.
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        post[k] = __bfloat162float(post_gain[t + k * kBlock]);
        next[k] = __bfloat162float(next_gain[t + k * kBlock]);
    }
    detail::pdl_enter();
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        yv[k] = __bfloat162float(y[base + t + k * kBlock]);
        xv[k] = __bfloat162float(x[base + t + k * kBlock]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) { sum += yv[k] * yv[k]; }
    const float inv_y = block_inverse_rms(sum, d, post_eps, scratch, &inverse[0]);

    float sum_x = 0.0f;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        const __nv_bfloat16 normed =
            __float2bfloat16_rn(rmsnorm_epilogue<RmsEpilogue::Offset>(yv[k], inv_y, post[k], 0.0f));
        const __nv_bfloat16 updated = __float2bfloat16_rn(xv[k] + __bfloat162float(normed));
        x[base + t + k * kBlock]    = updated;
        xv[k]                       = __bfloat162float(updated);
        sum_x += xv[k] * xv[k];
    }
    const float inv_x = block_inverse_rms(sum_x, d, next_eps, scratch, &inverse[1]);
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        h[base + t + k * kBlock] =
            __float2bfloat16_rn(rmsnorm_epilogue<Next>(xv[k], inv_x, next[k], 0.0f));
    }
}

// norm_residual_norm_kernel with the branch output y = bf16(y0 + y1), residual_add's sum.
template <RmsEpilogue Next>
__launch_bounds__(kBlock) __global__
    void sum_norm_residual_norm_kernel(const __nv_bfloat16* y0, const __nv_bfloat16* y1,
                                       const __nv_bfloat16* post_gain, __nv_bfloat16* x,
                                       const __nv_bfloat16* next_gain, __nv_bfloat16* h,
                                       std::int32_t d, float post_eps, float next_eps) {
    __shared__ float scratch[kBlock];
    __shared__ float inverse[2];
    const std::int64_t base = static_cast<std::int64_t>(blockIdx.x) * kWidth;
    const int t             = static_cast<int>(threadIdx.x);
    float yv[kPerThread], xv[kPerThread], post[kPerThread], next[kPerThread];
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        post[k] = __bfloat162float(post_gain[t + k * kBlock]);
        next[k] = __bfloat162float(next_gain[t + k * kBlock]);
    }
    detail::pdl_enter();
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        const std::int64_t i = base + t + k * kBlock;
        yv[k]                = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(y0[i]) + __bfloat162float(y1[i])));
        xv[k] = __bfloat162float(x[i]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) { sum += yv[k] * yv[k]; }
    const float inv_y = block_inverse_rms(sum, d, post_eps, scratch, &inverse[0]);

    float sum_x = 0.0f;
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        const __nv_bfloat16 normed =
            __float2bfloat16_rn(rmsnorm_epilogue<RmsEpilogue::Offset>(yv[k], inv_y, post[k], 0.0f));
        const __nv_bfloat16 updated = __float2bfloat16_rn(xv[k] + __bfloat162float(normed));
        x[base + t + k * kBlock]    = updated;
        xv[k]                       = __bfloat162float(updated);
        sum_x += xv[k] * xv[k];
    }
    const float inv_x = block_inverse_rms(sum_x, d, next_eps, scratch, &inverse[1]);
#pragma unroll
    for (int k = 0; k < kPerThread; ++k) {
        h[base + t + k * kBlock] =
            __float2bfloat16_rn(rmsnorm_epilogue<Next>(xv[k], inv_x, next[k], 0.0f));
    }
}

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("glimmer_norm_residual_norm: " + what);
}

bool columns_of(const Tensor& t, std::int64_t columns) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == kWidth &&
           t.numel() == columns * kWidth && t.is_contiguous();
}

bool gain(const Tensor& t) {
    return t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == kWidth &&
           t.numel() == kWidth && t.is_contiguous();
}

} // namespace

void glimmer_norm_residual_norm(const Tensor& y, const Tensor& post_gain, float post_eps, Tensor& x,
                                const Tensor& next_gain, float next_eps, bool next_offset,
                                Tensor& h, cudaStream_t stream) {
    const std::int64_t columns = y.ne[0] == kWidth ? y.numel() / kWidth : 0;
    if (columns < 1 || columns > 0x7fffffff || !columns_of(y, columns) || !columns_of(x, columns) ||
        !columns_of(h, columns)) {
        reject("y, x and h must be contiguous BF16 [6656, C] with C >= 1");
    }
    if (!gain(post_gain) || !gain(next_gain)) {
        reject("the gains must be contiguous BF16 [6656]");
    }
    if (!(post_eps > 0.0F) || !std::isfinite(post_eps) || !(next_eps > 0.0F) ||
        !std::isfinite(next_eps)) {
        reject("eps must be positive and finite");
    }
    if (detail::overlaps(y, x) || detail::overlaps(y, h) || detail::overlaps(x, h) ||
        detail::overlaps(x, post_gain) || detail::overlaps(x, next_gain) ||
        detail::overlaps(h, post_gain) || detail::overlaps(h, next_gain)) {
        reject("y, x and h must not overlap each other, nor x or h a gain");
    }
    const auto* yp = static_cast<const __nv_bfloat16*>(y.data);
    const auto* pg = static_cast<const __nv_bfloat16*>(post_gain.data);
    const auto* ng = static_cast<const __nv_bfloat16*>(next_gain.data);
    auto* xp       = static_cast<__nv_bfloat16*>(x.data);
    auto* hp       = static_cast<__nv_bfloat16*>(h.data);
    // At decode and verification widths a programmatic dependent of the kernel before it.
    const dim3 grid(static_cast<unsigned>(columns));
    const bool dependent = columns <= detail::kDependentLaunchMaxTokens;
    if (next_offset) {
        detail::launch_maybe_dependent(dependent, grid, dim3(kBlock), 0, stream,
                                       norm_residual_norm_kernel<RmsEpilogue::Offset>, yp, pg, xp,
                                       ng, hp, kWidth, post_eps, next_eps);
    } else {
        detail::launch_maybe_dependent(dependent, grid, dim3(kBlock), 0, stream,
                                       norm_residual_norm_kernel<RmsEpilogue::Plain>, yp, pg, xp,
                                       ng, hp, kWidth, post_eps, next_eps);
    }
}

void glimmer_norm_residual_norm(const Tensor& y0, const Tensor& y1, const Tensor& post_gain,
                                float post_eps, Tensor& x, const Tensor& next_gain, float next_eps,
                                bool next_offset, Tensor& h, cudaStream_t stream) {
    const std::int64_t columns = y0.ne[0] == kWidth ? y0.numel() / kWidth : 0;
    if (columns < 1 || columns > 0x7fffffff || !columns_of(y0, columns) ||
        !columns_of(y1, columns) || !columns_of(x, columns) || !columns_of(h, columns)) {
        reject("y0, y1, x and h must be contiguous BF16 [6656, C] with C >= 1");
    }
    if (!gain(post_gain) || !gain(next_gain)) {
        reject("the gains must be contiguous BF16 [6656]");
    }
    if (!(post_eps > 0.0F) || !std::isfinite(post_eps) || !(next_eps > 0.0F) ||
        !std::isfinite(next_eps)) {
        reject("eps must be positive and finite");
    }
    if (detail::overlaps(y0, x) || detail::overlaps(y0, h) || detail::overlaps(y1, x) ||
        detail::overlaps(y1, h) || detail::overlaps(x, h) || detail::overlaps(x, post_gain) ||
        detail::overlaps(x, next_gain) || detail::overlaps(h, post_gain) ||
        detail::overlaps(h, next_gain)) {
        reject("y0 and y1 must not overlap x or h, nor x and h each other or a gain");
    }
    const auto* y0p = static_cast<const __nv_bfloat16*>(y0.data);
    const auto* y1p = static_cast<const __nv_bfloat16*>(y1.data);
    const auto* pg  = static_cast<const __nv_bfloat16*>(post_gain.data);
    const auto* ng  = static_cast<const __nv_bfloat16*>(next_gain.data);
    auto* xp        = static_cast<__nv_bfloat16*>(x.data);
    auto* hp        = static_cast<__nv_bfloat16*>(h.data);
    const dim3 grid(static_cast<unsigned>(columns));
    const bool dependent = columns <= detail::kDependentLaunchMaxTokens;
    if (next_offset) {
        detail::launch_maybe_dependent(dependent, grid, dim3(kBlock), 0, stream,
                                       sum_norm_residual_norm_kernel<RmsEpilogue::Offset>, y0p, y1p,
                                       pg, xp, ng, hp, kWidth, post_eps, next_eps);
    } else {
        detail::launch_maybe_dependent(dependent, grid, dim3(kBlock), 0, stream,
                                       sum_norm_residual_norm_kernel<RmsEpilogue::Plain>, y0p, y1p,
                                       pg, xp, ng, hp, kWidth, post_eps, next_eps);
    }
}

} // namespace ninfer::ops
