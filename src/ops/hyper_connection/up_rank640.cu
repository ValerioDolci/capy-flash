// Implements: ops/hyper_connection/launch.h (hc_up_mix_rank640_launch)
//
// The Up + mix launch of the small-T route (T <= 8) of a Q8 hyper-connection mixer at H = 5120 and
// low rank R = 640 (mix_small_t.cu runs the two Down launches before it). The arithmetic of the
// H = 5120, rank-320 Up + mix (hc_up_mix_wide_kernel) with K = 640: 320 CTAs of 16 hidden columns,
// warp w contracting stream w's 16 Up rows of those columns on FP16 m16n8k16 MMA with the tokens as
// N (Q8 codes widened exactly to FP16, each 32-K group's FP16 scale multiplying its FP32 MMA sum),
// then the gate mix of the four streams and, with a pending combine, the committed residual. A row
// is row-split Q8 with K_pad = 640 (20 scale words); it is contracted in two halves of 320 K into
// one accumulator, in K order: the first half's operand words reach registers before the
// dependency wait (they do not depend on the Down launches), the second half's into the same
// registers after the first half's MMAs, so the CTAs keep 5 per SM and all 320 are resident.
// low arrives as [2][T][320] FP16 (one half per Down launch) and is staged as [T][640].
#include "ops/hyper_connection/launch.h"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstdint>
#include <utility>

namespace ninfer::ops::detail {
namespace {

constexpr int kS       = kHcStreams;
constexpr int kHidden  = 2 * kHcHidden;
constexpr int kHalf    = kHcRank;    // K of one half
constexpr int kRank    = 2 * kHalf;  // 640
constexpr int kKPad    = kRank;      // row-split K_pad of K = 640
constexpr int kGroups  = kKPad / 32; // 20 scale words per row
constexpr int kChunks  = kHalf / 32; // 10 Q8 groups per half
constexpr int kCols    = 16;         // hidden columns per CTA
constexpr int kThreads = 128;        // one warp per stream
constexpr int kRows    = kS * kCols; // 64 Up rows per CTA
constexpr int kLowRow  = kRank + 8;  // FP16 elements per low row in shared memory
static_assert(kKPad % 128 == 0 && kChunks % 2 == 0 && kRows == 16 * (kThreads / 32));
static_assert(kHcFusedMaxT * kCols <= kThreads && (kLowRow * 2) % 16 == 0);

// Eight signed Q8 codes widened exactly to FP16 without the conversion pipe: with u = code + 128 in
// [1, 255], the FP16 word 0x6400 | u is 1024 + u, and subtracting 1152 leaves the code.
__device__ __forceinline__ std::uint32_t half2_minus_1152(std::uint32_t word) {
    const __half2 value =
        __hsub2(*reinterpret_cast<const __half2*>(&word),
                __halves2half2(__ushort_as_half(0x6480U), __ushort_as_half(0x6480U)));
    return *reinterpret_cast<const std::uint32_t*>(&value);
}

__device__ __forceinline__ uint4 widen_codes(const uint2 codes) {
    const std::uint32_t x = codes.x ^ 0x80808080U, y = codes.y ^ 0x80808080U;
    return make_uint4(half2_minus_1152(__byte_perm(x, 0x64646464U, 0x5140)),
                      half2_minus_1152(__byte_perm(x, 0x64646464U, 0x7362)),
                      half2_minus_1152(__byte_perm(y, 0x64646464U, 0x5140)),
                      half2_minus_1152(__byte_perm(y, 0x64646464U, 0x7362)));
}

// One 32-wide K chunk: lane (g, q) holds 8 consecutive weights of rows g and g + 8 and the same 8
// activations of token g; weights 0-3 feed the first MMA and 4-7 the second.
__device__ __forceinline__ void mma_chunk(float (&c)[4], const uint4& top, const uint4& bottom,
                                          const uint4& activation) {
    mma_f16(c[0], c[1], c[2], c[3], top.x, bottom.x, top.y, bottom.y, activation.x, activation.y);
    mma_f16(c[0], c[1], c[2], c[3], top.z, bottom.z, top.w, bottom.w, activation.z, activation.w);
}

__device__ __forceinline__ float scale_half(std::uint32_t word, int i) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> (16 * (i % 2)))));
}

struct alignas(16) UpShared {
    __half low[8][kLowRow];
    float logits[kRows][8];
    float inverse_rms[8 * kS];
};

template <int Tokens>
__global__ void __launch_bounds__(kThreads, 5) // 5 CTAs per SM: all 320 resident
    hc_up_mix_rank640_kernel(HcFusedMix p) {
    __shared__ UpShared sh;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int group        = lane >> 2;
    const int quad         = lane & 3;
    const int column_begin = static_cast<int>(blockIdx.x) * kCols;

    cudaTriggerProgrammaticLaunchCompletion(); // dependents still wait for our completion
    // Rows g and g + 8 of stream `warp` (row + 8 is kKPad uint2 further: 8 rows of kKPad bytes),
    // the lane's 8 bytes of every 32-K chunk, and the rows' scale words (two FP16 per word; row + 8
    // is 8 kGroups / 2 words further).
    const std::int64_t row = static_cast<std::int64_t>(warp) * kHidden + column_begin + group;
    const auto* codes      = reinterpret_cast<const uint2*>(p.up_codes + row * kKPad + 8 * quad);
    const auto* scales     = reinterpret_cast<const std::uint32_t*>(p.up_scales + row * kGroups);
    uint2 top[kChunks], bottom[kChunks];
    std::uint32_t scale_top[kChunks / 2], scale_bottom[kChunks / 2];
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
        top[i]    = __ldg(codes + 4 * i);
        bottom[i] = __ldg(codes + kKPad + 4 * i);
    }
#pragma unroll
    for (int i = 0; i < kChunks / 2; ++i) {
        scale_top[i]    = __ldg(scales + i);
        scale_bottom[i] = __ldg(scales + 8 * kGroups / 2 + i);
    }
    // Mix inputs (outputs of earlier launches, not of the Down launches): item tid < T * 16 is
    // (token tid / 16, column tid % 16).
    const bool active = tid < Tokens * kCols;
    const int token = tid / kCols, d = column_begin + tid % kCols;
    float committed[kS] = {}, mix_norm[kS] = {};
    if (active) {
        const float y =
            p.previous_y != nullptr
                ? __bfloat162float(p.previous_y[d + static_cast<std::int64_t>(kHidden) * token])
                : 0.0F;
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            const float h = __bfloat162float(
                p.residual[static_cast<std::int64_t>(kS * kHidden) * token + kHidden * s + d]);
            committed[s] = p.previous_y != nullptr ? __bfloat162float(__float2bfloat16_rn(__fmaf_rn(
                                                         p.previous_inject[s + kS * token], y, h)))
                                                   : h;
            mix_norm[s]  = 1.0F + __bfloat162float(p.norm[kHidden * s + d]);
        }
    }

    cudaGridDependencySynchronize(); // the Down launches have completed: low, square sums, inject
    for (int i = tid; i < 2 * Tokens * (kHalf / 8); i += kThreads) {
        const int h = i / (Tokens * (kHalf / 8)), t = i / (kHalf / 8) % Tokens,
                  part = i % (kHalf / 8);
        *reinterpret_cast<uint4*>(&sh.low[t][kHalf * h + part * 8]) =
            *reinterpret_cast<const uint4*>(p.low + (h * Tokens + t) * kHalf + part * 8);
    }
    if (tid < Tokens * kS)
        sh.inverse_rms[tid] = rsqrtf(p.square_sums[tid] / static_cast<float>(kHidden) + p.eps);
    __syncthreads();

    float acc[4] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half == 1) {
#pragma unroll
            for (int i = 0; i < kChunks; ++i) {
                top[i]    = __ldg(codes + 4 * (kChunks + i));
                bottom[i] = __ldg(codes + kKPad + 4 * (kChunks + i));
            }
#pragma unroll
            for (int i = 0; i < kChunks / 2; ++i) {
                scale_top[i]    = __ldg(scales + kChunks / 2 + i);
                scale_bottom[i] = __ldg(scales + 8 * kGroups / 2 + kChunks / 2 + i);
            }
        }
#pragma unroll
        for (int i = 0; i < kChunks; ++i) {
            const int k            = kHalf * half + 8 * quad + 32 * i;
            float chunk[4]         = {};
            const uint4 activation = group < Tokens
                                         ? *reinterpret_cast<const uint4*>(&sh.low[group][k])
                                         : make_uint4(0, 0, 0, 0);
            mma_chunk(chunk, widen_codes(top[i]), widen_codes(bottom[i]), activation);
            const float st = scale_half(scale_top[i / 2], i);
            const float sb = scale_half(scale_bottom[i / 2], i);
            acc[0]         = fmaf(chunk[0], st, acc[0]);
            acc[1]         = fmaf(chunk[1], st, acc[1]);
            acc[2]         = fmaf(chunk[2], sb, acc[2]);
            acc[3]         = fmaf(chunk[3], sb, acc[3]);
        }
    }
    const int top_row                    = warp * 16 + group;
    sh.logits[top_row][2 * quad]         = acc[0];
    sh.logits[top_row][2 * quad + 1]     = acc[1];
    sh.logits[top_row + 8][2 * quad]     = acc[2];
    sh.logits[top_row + 8][2 * quad + 1] = acc[3];
    __syncthreads();

    // The gate mix of the item over the CTA's logits [64][8] (row s * 16 + column, token), and the
    // committed residual with a pending combine.
    if (!active) return;
    const int column = tid % kCols;
    float mixed      = 0.0F;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        if (p.previous_y != nullptr)
            p.residual[static_cast<std::int64_t>(kS * kHidden) * token + kHidden * s + d] =
                __float2bfloat16_rn(committed[s]);
        const float normalized = committed[s] * sh.inverse_rms[token * kS + s] * mix_norm[s];
        mixed = fmaf(normalized, sigmoid(sh.logits[s * kCols + column][token]), mixed);
    }
    p.mixed[d + static_cast<std::int64_t>(kHidden) * token] =
        __float2bfloat16_rn(mixed * (1.0F / kS));
}

template <int... Tokens>
constexpr auto kernels(std::integer_sequence<int, Tokens...>) {
    return std::array<void (*)(HcFusedMix), sizeof...(Tokens)>{
        hc_up_mix_rank640_kernel<Tokens + 1>...};
}

constexpr auto kKernels = kernels(std::make_integer_sequence<int, kHcFusedMaxT>{});

} // namespace

void hc_up_mix_rank640_launch(const HcFusedMix& params, cudaStream_t stream) {
    CUDA_CHECK(
        pdl::launch_dependent(pdl::LaunchConfig{dim3(kHidden / kCols), dim3(kThreads), 0, stream},
                              kKernels[params.tokens - 1], params));
}

} // namespace ninfer::ops::detail
