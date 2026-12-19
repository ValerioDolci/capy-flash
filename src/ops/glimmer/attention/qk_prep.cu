#include "ops/glimmer/attention/launch.h"

#include "core/device.h"
#include "ops/common/pdl_launch.cuh"

#include <cuda_bf16.h>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarp          = 32;
constexpr int kHeadsPerBlock = 8;
constexpr int kPairs         = kGlimmerHeadDim / 2;

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// Block (column c, head slice y): warp w prepares head j = 8y + w of the column, the query heads
// first, then the KV heads. Lane l holds elements 2l, 2l + 1 of each split half, so it owns the
// rotation pairs (2l, 2l + 64) and (2l + 1, 2l + 65). cos and sin of the column's 64 angles are
// computed once per block.
__global__ void __launch_bounds__(kHeadsPerBlock* kWarp) qk_prep_kernel(GlimmerQkPrepOperands op) {
    __shared__ float cos_table[kPairs];
    __shared__ float sin_table[kPairs];
    const int c      = blockIdx.x;
    const int warp   = threadIdx.x / kWarp;
    const int lane   = threadIdx.x % kWarp;
    const int j      = blockIdx.y * kHeadsPerBlock + warp;
    const bool turns = op.inv_freq != nullptr;
    // The frequency table is constant data: read before waiting on the previous kernel.
    const float frequency = turns && threadIdx.x < kPairs ? op.inv_freq[threadIdx.x] : 0.0f;
    pdl_enter();
    if (turns) {
        if (threadIdx.x < kPairs) {
            const float phi = __fmul_rn(static_cast<float>(op.positions[c]), frequency);
            sincosf(phi, &sin_table[threadIdx.x], &cos_table[threadIdx.x]);
        }
        __syncthreads();
    }
    if (j >= op.query_heads + op.kv_heads) return;
    const bool query = j < op.query_heads;
    const int head   = query ? j : j - op.query_heads;
    const auto* in   = reinterpret_cast<const __nv_bfloat162*>(
        query ? op.q_in + c * op.q_column + head * kGlimmerHeadDim
              : op.k_in + c * op.k_column + head * kGlimmerHeadDim);
    auto* out = reinterpret_cast<__nv_bfloat162*>(
        query ? op.q_out + (static_cast<std::int64_t>(c) * op.query_heads + head) * kGlimmerHeadDim
              : op.k_out + (static_cast<std::int64_t>(c) * op.kv_heads + head) * kGlimmerHeadDim);
    const float2 a = __bfloat1622float2(in[lane]);
    const float2 b = __bfloat1622float2(in[lane + kWarp]);
    float squares  = __fmul_rn(a.x, a.x);
    squares        = __fmaf_rn(a.y, a.y, squares);
    squares        = __fmaf_rn(b.x, b.x, squares);
    squares        = __fmaf_rn(b.y, b.y, squares);
    for (int offset = kWarp / 2; offset > 0; offset >>= 1)
        squares = __fadd_rn(squares, __shfl_xor_sync(0xffffffffU, squares, offset));
    const float mean   = __fmul_rn(squares, 1.0f / kGlimmerHeadDim);
    const float factor = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, op.eps)));
    const float scale  = query ? op.q_scale : 1.0f;
    const auto first = [&](float x) { return round_bf16(__fmul_rn(__fmul_rn(x, factor), scale)); };
    const float x0 = first(a.x), x1 = first(a.y), y0 = first(b.x), y1 = first(b.y);
    if (!turns) {
        out[lane]         = __floats2bfloat162_rn(x0, x1);
        out[lane + kWarp] = __floats2bfloat162_rn(y0, y1);
        return;
    }
    const int i0 = 2 * lane, i1 = 2 * lane + 1;
    const float c0 = cos_table[i0], s0 = sin_table[i0];
    const float c1 = cos_table[i1], s1 = sin_table[i1];
    out[lane]         = __floats2bfloat162_rn(__fsub_rn(__fmul_rn(x0, c0), __fmul_rn(y0, s0)),
                                              __fsub_rn(__fmul_rn(x1, c1), __fmul_rn(y1, s1)));
    out[lane + kWarp] = __floats2bfloat162_rn(__fadd_rn(__fmul_rn(y0, c0), __fmul_rn(x0, s0)),
                                              __fadd_rn(__fmul_rn(y1, c1), __fmul_rn(x1, s1)));
}

} // namespace

void glimmer_qk_prep_launch(const GlimmerQkPrepOperands& op, cudaStream_t stream) {
    const int heads = op.query_heads + op.kv_heads;
    const dim3 grid(static_cast<unsigned>(op.columns),
                    static_cast<unsigned>((heads + kHeadsPerBlock - 1) / kHeadsPerBlock));
    launch_maybe_dependent(op.columns <= kDependentLaunchMaxTokens, grid,
                           dim3(kHeadsPerBlock * kWarp), 0, stream, qk_prep_kernel, op);
}

} // namespace ninfer::ops::detail
