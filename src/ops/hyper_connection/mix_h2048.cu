// Implements: ops/hyper_connection/launch.h (hc_fused_mix_h2048_launch)
//
// The small-T route (T <= 16) of a Q8 hyper-connection mixer at H = 2048 and low rank R = 256: the
// two launches of mix_small_t.cu's H = 2560 / R = 320 Q8 route with the lane, the rank and the
// row-split K_pad of Up at this geometry. The tokens are the N of one m16n8 MMA tile; past 8 a
// second tile holds token g + 8 of each lane with the same weight fragments (and an Up + mix thread
// a second item), so a token column has the same bits at every T.
//   Down: one cluster of S = 4 CTAs per 16-row tile of Down [R + I, 4 H], one CTA per lane. The
//     CTA's 16-row lane segment (2048 K) arrives by one tensor-map copy into shared memory
//     (128-byte swizzle) with its group scales, requested with the lane's norm weights before the
//     dependency wait; the lane is committed (pending combine) and normalized in registers in the
//     MMA operand layout (8 warps of 256 K), contracted on FP16 m16n8k16 MMA with the tokens as
//     N, and the cluster's rank 0 sums the four lane partials of the tile in fixed order through
//     distributed shared memory, writing low = silu(p / S) (FP16) and the inject gates.
//   Up + mix: programmatic dependent of Down, 16 hidden columns (64 Up rows of K 256) per CTA,
//     128 CTAs: Up rows and mix inputs requested before the dependency wait, then low, the Up
//     contraction, the gate mix and the committed residual.
// Q8 codes are widened exactly to FP16; each 32-K group's FP16 scale multiplies its FP32 MMA sum.
#include "ops/hyper_connection/launch.h"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"

#include <cooperative_groups.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::detail {
namespace {

constexpr int kS          = kHcStreams;
constexpr int kH          = 2048;
constexpr int kSH         = kS * kH;
constexpr int kR          = 256;
constexpr int kThreads    = 256;
constexpr int kWarps      = kThreads / 32;
constexpr int kDownWarpK  = kH / kWarps;     // 256 K per warp inside one lane
constexpr int kDownChunks = kDownWarpK / 32; // 8 Q8 groups per warp
constexpr int kUpKPad     = kR;              // row-split K_pad of K = 256
constexpr int kUpGroups   = kUpKPad / 32;    // 8 scale words per Up row
constexpr int kTile       = 16;
constexpr int kScaleRow   = kH / 32; // 64 Q8 scale words per lane row segment
constexpr int kCols       = 16;      // hidden columns per Up CTA
constexpr int kUpThreads  = 128;
constexpr int kUpRows     = kS * kCols; // 64
constexpr int kLowStride  = kR + 8;     // FP16 elements per low row in shared memory
constexpr int kLineBytes  = 128;
constexpr int kDownLines  = kH / kLineBytes; // 128-byte lines of a lane row segment
constexpr int kMaxTokens  = kHcFusedH2048MaxT;

static_assert(kH % (kWarps * 32) == 0 && kR % 64 == 0 && kUpKPad % 128 == 0);
static_assert(kUpRows == 16 * (kUpThreads / 32) && 8 * kCols == kUpThreads && kMaxTokens == 16);

// Eight signed Q8 codes widened exactly to FP16 without the conversion pipe: with u = code + 128
// in [1, 255], the FP16 word 0x6400 | u is 1024 + u, and subtracting 1152 leaves the code.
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

__device__ __forceinline__ float bf16_low(std::uint32_t pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float bf16_high(std::uint32_t pair) {
    return __uint_as_float(pair & 0xFFFF0000U);
}

// Eight BF16 values (four words) of one 32-K chunk.
__device__ __forceinline__ void load_words(std::uint32_t (&out)[4], const __nv_bfloat16* source) {
    const uint4 v = *reinterpret_cast<const uint4*>(source);
    out[0]        = v.x;
    out[1]        = v.y;
    out[2]        = v.z;
    out[3]        = v.w;
}

__device__ __forceinline__ unsigned shared_address(const void* pointer) {
    return static_cast<unsigned>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void barrier_init(unsigned barrier) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(barrier) : "memory");
}

__device__ __forceinline__ void barrier_init_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void barrier_expect(unsigned barrier, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(barrier),
                 "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void barrier_wait(unsigned barrier) {
    asm volatile("{\n .reg .pred done;\n WAIT_%=:\n"
                 " mbarrier.try_wait.parity.shared::cta.b64 done, [%0], 0;\n"
                 " @!done bra WAIT_%=;\n}\n" ::"r"(barrier)
                 : "memory");
}

__device__ __forceinline__ void bulk_copy(void* destination, const void* source, unsigned bytes,
                                          unsigned barrier) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::
            "r"(shared_address(destination)),
        "l"(source), "r"(bytes), "r"(barrier)
        : "memory");
}

__device__ __forceinline__ void tensor_load_2d(void* destination, const CUtensorMap* map, int x,
                                               int y, unsigned barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(shared_address(destination)),
                 "l"(map), "r"(x), "r"(y), "r"(barrier)
                 : "memory");
}

__device__ __forceinline__ void tensor_load_3d(void* destination, const CUtensorMap* map, int x,
                                               int y, int z, unsigned barrier) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(shared_address(destination)),
                 "l"(map), "r"(x), "r"(y), "r"(z), "r"(barrier)
                 : "memory");
}

// Down codes arrive as [16 rows][lines of 128 B] with the 128-byte swizzle (16-byte unit u of line
// L stored at unit u ^ (L mod 8)).
__device__ __forceinline__ int down_code_offset(int row, int byte) {
    const int line = row * kDownLines + byte / kLineBytes;
    return line * kLineBytes + ((((byte >> 4) & 7) ^ (line & 7)) << 4) + (byte & 15);
}

// Columns = 8 tokens per MMA tile in use.
template <int Columns>
struct alignas(1024) DownShared {
    std::int8_t codes[kTile * kH]; // after the contraction: tile sums [16][Columns] FP32
    __half scales[kTile][kScaleRow];

    union {
        __nv_bfloat16 norm[kH];                  // the lane's norm weights (activation phase)
        float warp_sums[kWarps][kTile][Columns]; // after the contraction
    } stage;

    float squares[kWarps][Columns];
    unsigned long long weight_barrier;
};

template <int Columns>
struct alignas(128) UpShared {
    std::int8_t codes[kUpRows][kUpKPad]; // four [16][256 B] boxes, one per stream
    __half scales[kUpRows][kUpGroups];
    __half low[Columns][kLowStride];
    float logits[kUpRows][Columns];
    float inverse_rms[Columns * kS];
    unsigned long long barrier;
};

static_assert(sizeof(DownShared<16>) <= 48 * 1024 && sizeof(UpShared<16>) <= 48 * 1024);
static_assert(kTile * 16 * 4 <= kTile * kH && sizeof(float) * kWarps * kTile * 8 <= kH * 2);
static_assert((kLowStride * 2) % 16 == 0 && kTile * 16 <= kThreads);

// Past 8 tokens (kTwo) a lane also commits, normalizes and contracts token g + 8 (the *8 values),
// and the kernel bounds one CTA per SM for the registers (the grid, S CTAs per 16-row tile, is 68
// CTAs at R + I = 260).
template <int Tokens>
__global__ void __cluster_dims__(kS, 1, 1) __launch_bounds__(kThreads, Tokens > 8 ? 1 : 2)
    hc_down_h2048_kernel(const __grid_constant__ HcFusedMaps maps, HcFusedMix p) {
    constexpr bool kTwo   = Tokens > 8;
    constexpr int kTokens = kTwo ? 16 : 8; // token columns of the sums
    __shared__ DownShared<kTokens> sh;
    const int tid                             = static_cast<int>(threadIdx.x);
    const int lane                            = tid & 31;
    const int warp                            = tid >> 5;
    const int group                           = lane >> 2;
    const int quad                            = lane & 3;
    const int stream                          = static_cast<int>(blockIdx.x) % kS; // = cluster rank
    const int tile                            = static_cast<int>(blockIdx.x) / kS;
    const int row0                            = tile * kTile;
    const unsigned weight_barrier             = shared_address(&sh.weight_barrier);
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();

    // Constant inputs first (they do not depend on the previous launch): the lane's norm weights
    // and one tensor-map copy of the lane segment and its scales.
    for (int i = tid; i < kH * 2 / 16; i += kThreads)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(
                         shared_address(sh.stage.norm + 8 * i)),
                     "l"(p.norm + kH * stream + 8 * i)
                     : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    const bool has_token = group < Tokens;
    const bool combine   = p.previous_y != nullptr;
    const int k_warp     = warp * kDownWarpK;
    if (tid == 0) {
        if ((shared_address(sh.codes) & 1023U) != 0) __trap(); // the swizzle needs 1 KiB alignment
        barrier_init(weight_barrier);
        barrier_init_fence();
        // Whole boxes count, rows past the matrix included (zero filled).
        barrier_expect(weight_barrier, kTile * kH + kTile * kScaleRow * 2);
        tensor_load_3d(sh.codes, &maps.down_codes, 0, kDownLines * stream, row0, weight_barrier);
        tensor_load_2d(sh.scales, &maps.down_scales, kScaleRow * stream, row0, weight_barrier);
    }
    // The residual, the pending block output and its gates come from earlier launches. The Up
    // launch is released only after this wait: it reads the same inputs before its own wait.
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    std::uint32_t raw[kDownChunks][4], yv[kDownChunks][4];
    float inject = 0.0F;
    if (has_token) {
        const __nv_bfloat16* residual =
            p.residual + static_cast<std::int64_t>(kSH) * group + kH * stream + k_warp + 8 * quad;
#pragma unroll
        for (int i = 0; i < kDownChunks; ++i) load_words(raw[i], residual + 32 * i);
        if (combine) {
            inject = p.previous_inject[stream + kS * group];
            const __nv_bfloat16* y =
                p.previous_y + static_cast<std::int64_t>(kH) * group + k_warp + 8 * quad;
#pragma unroll
            for (int i = 0; i < kDownChunks; ++i) load_words(yv[i], y + 32 * i);
        }
    }

    std::uint32_t lane_x[kDownChunks][4];
    float square = 0.0F;
    if (has_token) {
#pragma unroll
        for (int i = 0; i < kDownChunks; ++i) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (combine) {
                    const __nv_bfloat162 v = __floats2bfloat162_rn(
                        __fmaf_rn(inject, bf16_low(yv[i][w]), bf16_low(raw[i][w])),
                        __fmaf_rn(inject, bf16_high(yv[i][w]), bf16_high(raw[i][w])));
                    lane_x[i][w] = *reinterpret_cast<const std::uint32_t*>(&v);
                } else {
                    lane_x[i][w] = raw[i][w];
                }
                const float a = bf16_low(lane_x[i][w]), b = bf16_high(lane_x[i][w]);
                square = fmaf(a, a, square);
                square = fmaf(b, b, square);
            }
        }
    }
    square += __shfl_xor_sync(0xffffffffU, square, 1);
    square += __shfl_xor_sync(0xffffffffU, square, 2);
    if (quad == 0 && has_token) sh.squares[warp][group] = square;
    const bool has_token8 = group + 8 < Tokens;
    std::uint32_t lane_x8[kDownChunks][4];
    if constexpr (kTwo) {
        float square8 = 0.0F;
        if (has_token8) {
            const __nv_bfloat16* residual = p.residual +
                                            static_cast<std::int64_t>(kSH) * (group + 8) +
                                            kH * stream + k_warp + 8 * quad;
#pragma unroll
            for (int i = 0; i < kDownChunks; ++i) load_words(raw[i], residual + 32 * i);
            float inject8 = 0.0F;
            if (combine) {
                inject8 = p.previous_inject[stream + kS * (group + 8)];
                const __nv_bfloat16* y =
                    p.previous_y + static_cast<std::int64_t>(kH) * (group + 8) + k_warp + 8 * quad;
#pragma unroll
                for (int i = 0; i < kDownChunks; ++i) load_words(yv[i], y + 32 * i);
            }
#pragma unroll
            for (int i = 0; i < kDownChunks; ++i) {
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (combine) {
                        const __nv_bfloat162 v = __floats2bfloat162_rn(
                            __fmaf_rn(inject8, bf16_low(yv[i][w]), bf16_low(raw[i][w])),
                            __fmaf_rn(inject8, bf16_high(yv[i][w]), bf16_high(raw[i][w])));
                        lane_x8[i][w] = *reinterpret_cast<const std::uint32_t*>(&v);
                    } else {
                        lane_x8[i][w] = raw[i][w];
                    }
                    const float a = bf16_low(lane_x8[i][w]), b = bf16_high(lane_x8[i][w]);
                    square8 = fmaf(a, a, square8);
                    square8 = fmaf(b, b, square8);
                }
            }
        }
        square8 += __shfl_xor_sync(0xffffffffU, square8, 1);
        square8 += __shfl_xor_sync(0xffffffffU, square8, 2);
        if (quad == 0 && has_token8) sh.squares[warp][group + 8] = square8;
    }
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads(); // square partials, norm weights, barrier initialized

    std::uint32_t activation[kDownChunks][4];
    if (has_token) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += sh.squares[w][group];
        const float inv = rsqrtf(sum / static_cast<float>(kH) + p.eps);
        if (tile == 0 && warp == 0 && quad == 0) p.square_sums[stream + kS * group] = sum;
#pragma unroll
        for (int i = 0; i < kDownChunks; ++i) {
            const uint4 v =
                *reinterpret_cast<const uint4*>(&sh.stage.norm[k_warp + 8 * quad + 32 * i]);
            const std::uint32_t n[4]{v.x, v.y, v.z, v.w};
#pragma unroll
            for (int w = 0; w < 4; ++w)
                activation[i][w] =
                    pack_f16x2(bf16_low(lane_x[i][w]) * inv * (1.0F + bf16_low(n[w])),
                               bf16_high(lane_x[i][w]) * inv * (1.0F + bf16_high(n[w])));
        }
    } else {
#pragma unroll
        for (int i = 0; i < kDownChunks; ++i)
#pragma unroll
            for (int w = 0; w < 4; ++w) activation[i][w] = 0;
    }
    std::uint32_t activation8[kDownChunks][4];
    if constexpr (kTwo) {
        if (has_token8) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) sum += sh.squares[w][group + 8];
            const float inv = rsqrtf(sum / static_cast<float>(kH) + p.eps);
            if (tile == 0 && warp == 0 && quad == 0) p.square_sums[stream + kS * (group + 8)] = sum;
#pragma unroll
            for (int i = 0; i < kDownChunks; ++i) {
                const uint4 v =
                    *reinterpret_cast<const uint4*>(&sh.stage.norm[k_warp + 8 * quad + 32 * i]);
                const std::uint32_t n[4]{v.x, v.y, v.z, v.w};
#pragma unroll
                for (int w = 0; w < 4; ++w)
                    activation8[i][w] =
                        pack_f16x2(bf16_low(lane_x8[i][w]) * inv * (1.0F + bf16_low(n[w])),
                                   bf16_high(lane_x8[i][w]) * inv * (1.0F + bf16_high(n[w])));
            }
        } else {
#pragma unroll
            for (int i = 0; i < kDownChunks; ++i)
#pragma unroll
                for (int w = 0; w < 4; ++w) activation8[i][w] = 0;
        }
    }

    barrier_wait(weight_barrier);
    float acc[4] = {}, acc8[4] = {};
#pragma unroll
    for (int i = 0; i < kDownChunks; ++i) {
        float chunk[4]  = {};
        const int k     = k_warp + 8 * quad + 32 * i;
        const uint2 top = *reinterpret_cast<const uint2*>(sh.codes + down_code_offset(group, k));
        const uint2 bot =
            *reinterpret_cast<const uint2*>(sh.codes + down_code_offset(group + 8, k));
        mma_chunk(
            chunk, widen_codes(top), widen_codes(bot),
            make_uint4(activation[i][0], activation[i][1], activation[i][2], activation[i][3]));
        const float st = __half2float(sh.scales[group][warp * kDownChunks + i]);
        const float sb = __half2float(sh.scales[group + 8][warp * kDownChunks + i]);
        acc[0]         = fmaf(chunk[0], st, acc[0]);
        acc[1]         = fmaf(chunk[1], st, acc[1]);
        acc[2]         = fmaf(chunk[2], sb, acc[2]);
        acc[3]         = fmaf(chunk[3], sb, acc[3]);
        if constexpr (kTwo) {
            float chunk8[4] = {};
            mma_chunk(chunk8, widen_codes(top), widen_codes(bot),
                      make_uint4(activation8[i][0], activation8[i][1], activation8[i][2],
                                 activation8[i][3]));
            acc8[0] = fmaf(chunk8[0], st, acc8[0]);
            acc8[1] = fmaf(chunk8[1], st, acc8[1]);
            acc8[2] = fmaf(chunk8[2], sb, acc8[2]);
            acc8[3] = fmaf(chunk8[3], sb, acc8[3]);
        }
    }
    __syncthreads(); // norm and codes are dead: their space holds the sums
    float (*warp_sums)[kTile][kTokens]       = sh.stage.warp_sums;
    float (*tile_sums)[kTokens]              = reinterpret_cast<float (*)[kTokens]>(sh.codes);
    warp_sums[warp][group][2 * quad]         = acc[0];
    warp_sums[warp][group][2 * quad + 1]     = acc[1];
    warp_sums[warp][group + 8][2 * quad]     = acc[2];
    warp_sums[warp][group + 8][2 * quad + 1] = acc[3];
    if constexpr (kTwo) {
        warp_sums[warp][group][8 + 2 * quad]         = acc8[0];
        warp_sums[warp][group][8 + 2 * quad + 1]     = acc8[1];
        warp_sums[warp][group + 8][8 + 2 * quad]     = acc8[2];
        warp_sums[warp][group + 8][8 + 2 * quad + 1] = acc8[3];
    }
    __syncthreads();
    if (tid < kTile * kTokens) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) sum += warp_sums[w][tid / kTokens][tid % kTokens];
        tile_sums[tid / kTokens][tid % kTokens] = sum;
    }
    cluster.sync();
    if (stream == 0 && tid < kTile * kTokens) {
        const int row   = row0 + tid / kTokens;
        const int token = tid % kTokens;
        if (token < Tokens && row < p.rows) {
            float lane_sum[kS];
#pragma unroll
            for (int s = 0; s < kS; ++s)
                lane_sum[s] = *cluster.map_shared_rank(&tile_sums[tid / kTokens][token], s);
            float v = 0.0F;
#pragma unroll
            for (int s = 0; s < kS; ++s) v += lane_sum[s];
            v *= 1.0F / kS;
            if (row < kR)
                p.low[token * kR + row] = __float2half_rn(v * sigmoid(v));
            else
                p.inject[(row - kR) + kS * token] = 2.0F * sigmoid(v);
        }
    }
    // Peers keep their shared memory until rank 0 has read it (the reads have returned: relaxed).
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\nbarrier.cluster.wait.aligned;\n" ::
                     : "memory");
}

template <int Tokens>
__global__ void __launch_bounds__(kUpThreads)
    hc_up_mix_h2048_kernel(const __grid_constant__ HcFusedMaps maps, HcFusedMix p) {
    constexpr bool kTwo = Tokens > 8; // a thread also mixes item tid + 128 (token + 8)
    __shared__ UpShared<kTwo ? 16 : 8> sh;
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid & 31;
    const int warp         = tid >> 5;
    const int group        = lane >> 2;
    const int quad         = lane & 3;
    const int column_begin = static_cast<int>(blockIdx.x) * kCols;
    const unsigned barrier = shared_address(&sh.barrier);

    cudaTriggerProgrammaticLaunchCompletion(); // dependents still wait for our completion
    // Up rows first: box s = stream s, columns [column_begin, +16) -> rows 16s..16s+15 of the CTA;
    // warp w contracts box w.
    if (tid == 0) {
        barrier_init(barrier);
        barrier_init_fence();
        barrier_expect(barrier, kUpRows * kUpKPad + kS * kCols * kUpGroups * 2);
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            tensor_load_3d(sh.codes[s * kCols], &maps.up_codes, 0, 0, s * kH + column_begin,
                           barrier);
            bulk_copy(sh.scales[s * kCols],
                      p.up_scales + (static_cast<std::int64_t>(s) * kH + column_begin) * kUpGroups,
                      kCols * kUpGroups * 2, barrier);
        }
    }
    const int top_row = warp * 16 + group; // local row; global row warp * H + column_begin + group
    // Mix inputs (outputs of earlier launches, not of the Down launch): item tid < T * 16 is
    // (token tid / 16, column tid % 16).
    const bool active = tid < Tokens * kCols;
    const int token = tid / kCols, column = tid % kCols, d = column_begin + column;
    float committed[kS] = {}, mix_norm[kS] = {};
    if (active) {
        const float y =
            p.previous_y != nullptr
                ? __bfloat162float(p.previous_y[d + static_cast<std::int64_t>(kH) * token])
                : 0.0F;
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            const float h =
                __bfloat162float(p.residual[static_cast<std::int64_t>(kSH) * token + kH * s + d]);
            committed[s] = p.previous_y != nullptr ? __bfloat162float(__float2bfloat16_rn(__fmaf_rn(
                                                         p.previous_inject[s + kS * token], y, h)))
                                                   : h;
            mix_norm[s]  = 1.0F + __bfloat162float(p.norm[kH * s + d]);
        }
    }
    const bool active8   = tid + kUpThreads < Tokens * kCols;
    float committed8[kS] = {};
    if constexpr (kTwo) {
        if (active8) {
            const std::int64_t token8 = token + 8;
            const float y =
                p.previous_y != nullptr
                    ? __bfloat162float(p.previous_y[d + static_cast<std::int64_t>(kH) * token8])
                    : 0.0F;
#pragma unroll
            for (int s = 0; s < kS; ++s) {
                const float h = __bfloat162float(p.residual[kSH * token8 + kH * s + d]);
                committed8[s] = p.previous_y != nullptr
                                    ? __bfloat162float(__float2bfloat16_rn(
                                          __fmaf_rn(p.previous_inject[s + kS * token8], y, h)))
                                    : h;
            }
        }
    }

    cudaGridDependencySynchronize(); // the Down launch has completed: low, square sums, inject
    for (int i = tid; i < Tokens * (kR / 8); i += kUpThreads) {
        const int t = i / (kR / 8), part = i % (kR / 8);
        *reinterpret_cast<uint4*>(&sh.low[t][part * 8]) =
            *reinterpret_cast<const uint4*>(p.low + t * kR + part * 8);
    }
    if (tid < Tokens * kS)
        sh.inverse_rms[tid] = rsqrtf(p.square_sums[tid] / static_cast<float>(kH) + p.eps);
    __syncthreads(); // also orders the barrier initialization before other threads wait on it
    barrier_wait(barrier);

    float acc[4] = {}, acc8[4] = {};
#pragma unroll
    for (int i = 0; i < kUpGroups; ++i) {
        const int k            = 8 * quad + 32 * i;
        float chunk[4]         = {};
        const uint4 activation = group < Tokens ? *reinterpret_cast<const uint4*>(&sh.low[group][k])
                                                : make_uint4(0, 0, 0, 0);
        mma_chunk(chunk, widen_codes(*reinterpret_cast<const uint2*>(&sh.codes[top_row][k])),
                  widen_codes(*reinterpret_cast<const uint2*>(&sh.codes[top_row + 8][k])),
                  activation);
        const float st = __half2float(sh.scales[top_row][i]);
        const float sb = __half2float(sh.scales[top_row + 8][i]);
        acc[0]         = fmaf(chunk[0], st, acc[0]);
        acc[1]         = fmaf(chunk[1], st, acc[1]);
        acc[2]         = fmaf(chunk[2], sb, acc[2]);
        acc[3]         = fmaf(chunk[3], sb, acc[3]);
        if constexpr (kTwo) {
            float chunk8[4]         = {};
            const uint4 activation8 = group + 8 < Tokens
                                          ? *reinterpret_cast<const uint4*>(&sh.low[group + 8][k])
                                          : make_uint4(0, 0, 0, 0);
            mma_chunk(chunk8, widen_codes(*reinterpret_cast<const uint2*>(&sh.codes[top_row][k])),
                      widen_codes(*reinterpret_cast<const uint2*>(&sh.codes[top_row + 8][k])),
                      activation8);
            acc8[0] = fmaf(chunk8[0], st, acc8[0]);
            acc8[1] = fmaf(chunk8[1], st, acc8[1]);
            acc8[2] = fmaf(chunk8[2], sb, acc8[2]);
            acc8[3] = fmaf(chunk8[3], sb, acc8[3]);
        }
    }
    sh.logits[top_row][2 * quad]         = acc[0];
    sh.logits[top_row][2 * quad + 1]     = acc[1];
    sh.logits[top_row + 8][2 * quad]     = acc[2];
    sh.logits[top_row + 8][2 * quad + 1] = acc[3];
    if constexpr (kTwo) {
        sh.logits[top_row][8 + 2 * quad]         = acc8[0];
        sh.logits[top_row][8 + 2 * quad + 1]     = acc8[1];
        sh.logits[top_row + 8][8 + 2 * quad]     = acc8[2];
        sh.logits[top_row + 8][8 + 2 * quad + 1] = acc8[3];
    }
    __syncthreads();

    // The gate mix of the item over the CTA's logits [64][8] (row s * 16 + column, token), and the
    // committed residual with a pending combine.
    if (!active) return;
    float mixed = 0.0F;
#pragma unroll
    for (int s = 0; s < kS; ++s) {
        if (p.previous_y != nullptr)
            p.residual[static_cast<std::int64_t>(kSH) * token + kH * s + d] =
                __float2bfloat16_rn(committed[s]);
        const float normalized = committed[s] * sh.inverse_rms[token * kS + s] * mix_norm[s];
        mixed = fmaf(normalized, sigmoid(sh.logits[s * kCols + column][token]), mixed);
    }
    p.mixed[d + static_cast<std::int64_t>(kH) * token] = __float2bfloat16_rn(mixed * (1.0F / kS));
    if constexpr (kTwo) {
        if (!active8) return;
        const int token8 = token + 8;
        float mixed8     = 0.0F;
#pragma unroll
        for (int s = 0; s < kS; ++s) {
            if (p.previous_y != nullptr)
                p.residual[static_cast<std::int64_t>(kSH) * token8 + kH * s + d] =
                    __float2bfloat16_rn(committed8[s]);
            const float normalized = committed8[s] * sh.inverse_rms[token8 * kS + s] * mix_norm[s];
            mixed8 = fmaf(normalized, sigmoid(sh.logits[s * kCols + column][token8]), mixed8);
        }
        p.mixed[d + static_cast<std::int64_t>(kH) * token8] =
            __float2bfloat16_rn(mixed8 * (1.0F / kS));
    }
}

using MixKernel = void (*)(HcFusedMaps, HcFusedMix);

template <int... Tokens>
constexpr auto kernels(std::integer_sequence<int, Tokens...>) {
    return std::pair{
        std::array<MixKernel, sizeof...(Tokens)>{hc_down_h2048_kernel<Tokens + 1>...},
        std::array<MixKernel, sizeof...(Tokens)>{hc_up_mix_h2048_kernel<Tokens + 1>...}};
}

constexpr auto kKernels = kernels(std::make_integer_sequence<int, kMaxTokens>{});

CUtensorMap encode_map(CUtensorMapDataType type, const void* base, int rank,
                       const std::uint64_t* dims, const std::uint64_t* strides,
                       const std::uint32_t* box, CUtensorMapSwizzle swizzle) {
    CUtensorMap map{};
    const std::uint32_t steps[3]{1, 1, 1};
    const CUresult status =
        cuTensorMapEncodeTiled(&map, type, static_cast<cuuint32_t>(rank), const_cast<void*>(base),
                               dims, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("hyper_connection TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return map;
}

HcFusedMaps make_maps(const HcFusedMix& p) {
    HcFusedMaps maps{};
    { // Down codes [rows][S*H/128 lines][128 B]; box = one lane segment (16 lines) of a 16-row
      // tile.
        const std::uint64_t dims[3]{kLineBytes, kSH / kLineBytes,
                                    static_cast<std::uint64_t>(p.rows)};
        const std::uint64_t strides[2]{kLineBytes, kSH};
        const std::uint32_t box[3]{kLineBytes, kDownLines, kTile};
        maps.down_codes = encode_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, p.down_codes, 3, dims, strides,
                                     box, CU_TENSOR_MAP_SWIZZLE_128B);
    }
    { // Down scales [rows][S*H/32] FP16; box = 64 words of 16 rows.
        const std::uint64_t dims[2]{kSH / 32, static_cast<std::uint64_t>(p.rows)};
        const std::uint64_t strides[1]{kSH / 32 * 2};
        const std::uint32_t box[2]{kScaleRow, kTile};
        maps.down_scales = encode_map(CU_TENSOR_MAP_DATA_TYPE_UINT16, p.down_scales, 2, dims,
                                      strides, box, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    { // Up codes [S*H][4 x 64 B]; box = the 256 bytes of 16 rows.
        const std::uint64_t dims[3]{64, kUpKPad / 64, kSH};
        const std::uint64_t strides[2]{64, kUpKPad};
        const std::uint32_t box[3]{64, kUpKPad / 64, kCols};
        maps.up_codes = encode_map(CU_TENSOR_MAP_DATA_TYPE_UINT8, p.up_codes, 3, dims, strides, box,
                                   CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    return maps;
}

} // namespace

void hc_fused_mix_h2048_launch(const HcFusedMix& params, cudaStream_t stream) {
    if (params.hidden != kH || params.fp4 || params.bf16 || params.rows < kR ||
        params.rows > kR + kS || params.tokens < 1 || params.tokens > kMaxTokens)
        throw std::invalid_argument(
            "hyper_connection small-T route at H = 2048: unsupported mixer");
    const HcFusedMaps maps = make_maps(params);
    const int tiles        = (params.rows + kTile - 1) / kTile;
    CUDA_CHECK(pdl::launch_dependent(pdl::LaunchConfig{dim3(tiles * kS), dim3(kThreads), 0, stream},
                                     kKernels.first[params.tokens - 1], maps, params));
    CUDA_CHECK(
        pdl::launch_dependent(pdl::LaunchConfig{dim3(kH / kCols), dim3(kUpThreads), 0, stream},
                              kKernels.second[params.tokens - 1], maps, params));
}

} // namespace ninfer::ops::detail
