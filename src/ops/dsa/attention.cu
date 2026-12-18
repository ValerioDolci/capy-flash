// ninfer::ops - dsa_attention: softmax attention of up to 16 query heads over the selected keys
// of their column, against the single KV head of 256 (MQA), with split selections and their
// combination.
//
// Copied from src/ops/sparse_attention/kernels.cu (qsa_attention_mma_kernel,
// qsa_attention_combine_kernel, qsa_attention_split, qsa_attention_partial_bytes and
// qsa_attention_launch) with one KV head; the FP8 G128 profile takes the quantized route with its
// K and V codes widened to FP16 by their group scales (no Hadamard rotation, no row scales); the
// BF16 profile takes the 16-bit route with V converted from BF16 to FP16 in shared memory.
#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/dsa/launch.h"
#include "ops/launcher/kernel_attr_once.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kHeadDim = kDsaHeadDim;
constexpr int kKeyTile = 16;

// Split policy: a call whose column CTAs cannot fill the GPU splits each selection into
// contiguous ranges of at least kMinSplitKeys keys until about kSplitTargetCtas CTAs run.
constexpr std::int32_t kSplitTargetCtas = 256;
constexpr std::int32_t kMinSplitKeys    = 2 * kKeyTile;

// Partial state of one (column, split, head): the unnormalized FP32 value sum, then the running
// max and the softmax denominator.
constexpr std::int32_t kPartialWords = kHeadDim + 2;

// Tensor Core attention. One CTA of four warps per (column, split) runs the query heads as a
// 16-row MMA tile (rows past the heads are zero) against gathered 32-key tiles: S = Q K^T, an FP32
// online softmax, then O += P V with FP16 MMA where P is rounded to FP16.
//   BF16 profile: S uses BF16 MMA on the stored K rows; K/V tiles are double-buffered through
//   cp.async and each V tile is converted to FP16 in place before PV.
//   FP8 G128 profile: one codes buffer, widened to FP16 tiles (each code times its group scale,
//   one FP16 rounding) and refilled through cp.async with the next tile right after the widening,
//   so the copies overlap S, the softmax and PV. S stays in registers; the four warps exchange only
//   their row maxima and sums. Q is rounded to FP16 and S uses FP16 MMA.
// With `partial` null the CTA owns the whole selection and writes normalized output; otherwise it
// covers keys [split * split_keys, +split_keys) and writes its partial state.
namespace mma_attention {

constexpr int kRows      = 16;
constexpr int kKeys      = 32;
constexpr int kThreads   = 128;
constexpr int kChunks    = kHeadDim / 8; // 16-byte chunks per 256-element row
constexpr int kPStride   = kKeys + 8;    // FP16 P row stride, off the 128-byte bank period
constexpr int kRowBytes  = kHeadDim * 2;
constexpr int kTileBytes = kKeys * kRowBytes;
constexpr int kPageRows  = kPagedKVPageSize;

// A staged key: its physical page and its row inside the page; row is -1 when the key is absent.
struct KeyRow {
    std::int32_t page;
    std::int32_t row;
};

template <typename T>
__device__ __forceinline__ const T* key_row_data(const void* pages, KeyRow key,
                                                 std::int32_t row_elements) {
    const std::int64_t page_elements = static_cast<std::int64_t>(kPageRows) * row_elements;
    return static_cast<const T*>(pages) + page_elements * key.page +
           static_cast<std::int64_t>(key.row) * row_elements;
}

// 16-bit K/V tiles: two BF16 buffers (V converted to FP16 in place), or one FP16 buffer the FP8
// codes widen into.
template <bool Fp8>
struct Shared;

template <>
struct Shared<false> {
    static constexpr int kTiles = 2;
    alignas(16) std::uint8_t q[kRows * kRowBytes];
    alignas(16) std::uint8_t k[kTiles][kTileBytes];
    alignas(16) std::uint8_t v[kTiles][kTileBytes];
    alignas(16) __half p[kRows * kPStride];
    float s[kRows * kKeys];
    float m[kRows], l[kRows], alpha[kRows];

    __device__ std::uint8_t* q_ptr() { return q; }

    __device__ __half* p_ptr() { return p; }

    __device__ float* s_ptr() { return s; }
};

// FP8 G128: regions in use at the same time stay apart: Q (prologue only, then in registers), P
// and the row sums (written after S has read K) live in the K tile; the codes and scales buffers
// take the next tile once the widening has read them.
template <>
struct Shared<true> {
    static constexpr int kTiles = 1;
    alignas(16) std::uint8_t k[kTiles][kTileBytes];
    alignas(16) std::uint8_t v[kTiles][kTileBytes];
    alignas(16) std::uint8_t codes[1][2][kKeys * kHeadDim];
    alignas(16) float scales[1][2][kKeys * 2]; // K, V group scales; zero for a missing key
    float m[kRows], l[kRows];
    float red_max[kThreads / 32][kRows];

    __device__ std::uint8_t* q_ptr() { return k[0]; }

    __device__ __half* p_ptr() { return reinterpret_cast<__half*>(k[0]); }
};

static_assert(kRows * kRowBytes <= kTileBytes && kRows * kPStride * 2 <= kTileBytes);
// Two CTAs per SM on sm_120 (102,400 bytes of shared memory, 1,024 reserved per CTA).
static_assert(2 * (sizeof(Shared<true>) + 1024) <= 102400,
              "the FP8 layout must leave room for two CTAs");

// Byte offset of 16-byte chunk `chunk` of row `row` in a swizzled 512-byte-row tile.
__device__ __forceinline__ int swizzle(int row, int chunk) {
    return row * kRowBytes + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}

// Widens the staged FP8 codes of one plane (`codes` [kKeys][256 bytes]) into the swizzled FP16
// tile `target`: each code times its staged group scale (`scales` [kKeys][2]), rounded once to
// FP16. A missing key has zero codes and scales.
__device__ __forceinline__ void widen_fp8_g128(const std::uint8_t* codes, const float* scales,
                                               std::uint8_t* target, int tid) {
    static_assert((kKeys * 16) % kThreads == 0);
#pragma unroll
    for (int item = tid; item < kKeys * 16; item += kThreads) {
        const int j       = item / 16;
        const int chunk   = item % 16; // codes [16 chunk, +16), group chunk / 8
        const uint4 bytes = *reinterpret_cast<const uint4*>(&codes[j * kHeadDim + chunk * 16]);
        const float s     = scales[j * 2 + chunk / 8];
        uint4 wide[2];
        auto* halves      = reinterpret_cast<__half2*>(wide);
        const auto* pairs = reinterpret_cast<const std::uint16_t*>(&bytes);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            __nv_fp8x2_e4m3 code;
            code.__x       = pairs[i];
            const float2 x = __half22float2(static_cast<__half2>(code));
            halves[i]      = __floats2half2_rn(x.x * s, x.y * s);
        }
        *reinterpret_cast<uint4*>(&target[swizzle(j, 2 * chunk)])     = wide[0];
        *reinterpret_cast<uint4*>(&target[swizzle(j, 2 * chunk + 1)]) = wide[1];
    }
}

// Converts a swizzled BF16 tile to FP16 in place.
__device__ __forceinline__ void bf16_tile_to_f16(std::uint8_t* tile, int tid) {
#pragma unroll
    for (int item = tid; item < kTileBytes / 16; item += kThreads) {
        uint4 value = reinterpret_cast<uint4*>(tile)[item];
        auto* words = reinterpret_cast<std::uint32_t*>(&value);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(words[i] << 16);
            const float hi = __uint_as_float(words[i] & 0xFFFF0000U);
            words[i]       = pack_half2(lo, hi);
        }
        reinterpret_cast<uint4*>(tile)[item] = value;
    }
}

} // namespace mma_attention

struct AttentionArgs {
    const __nv_bfloat16* q;
    const std::int32_t* selected;
    const std::int32_t* counts;
    std::int32_t max_selected;
    const std::int32_t* table_rows;
    const std::int32_t* tables;
    std::int32_t table_stride;
    const void* k_pages;
    const void* v_pages;
    const float* k_scales;
    const float* v_scales;
    std::int32_t query_heads;
    std::int32_t width;
    float scale;
    std::int32_t split_keys;
    float* partial;
    __nv_bfloat16* out;
};

template <bool Fp8>
__global__ void __launch_bounds__(mma_attention::kThreads)
    dsa_attention_mma_kernel(AttentionArgs a) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    using namespace mma_attention;
    extern __shared__ __align__(16) std::uint8_t raw_shared[];
    Shared<Fp8>& sh = *reinterpret_cast<Shared<Fp8>*>(raw_shared);

    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane_id        = tid & 31;
    const int gid            = lane_id >> 2;
    const int lid            = lane_id & 3;
    const int column         = static_cast<int>(blockIdx.x);
    const int group          = a.query_heads;
    const std::int32_t* list = a.selected + static_cast<std::int64_t>(column) * a.max_selected;
    float* partial           = a.partial;
    const std::int32_t first = partial == nullptr ? 0 : static_cast<int>(blockIdx.y) * a.split_keys;
    const std::int32_t count =
        partial == nullptr ? a.counts[column] : min(a.counts[column], first + a.split_keys);
    const std::int32_t* table =
        a.tables + static_cast<std::int64_t>(a.table_rows[column / a.width]) * a.table_stride;

    const auto key_row = [&](int base, int j) -> KeyRow {
        if (base + j >= count) { return {0, -1}; }
        const std::int32_t token = list[base + j];
        return {table[token >> 6], token & 63};
    };
    // Gather keys [base, base + kKeys) of the selection into buffer `buf`; missing keys are zero.
    auto stage = [&](int buf, int base) {
        if constexpr (!Fp8) {
#pragma unroll 4
            for (int item = tid; item < kKeys * kChunks; item += kThreads) {
                const int j       = item / kChunks;
                const int chunk   = item - j * kChunks;
                const KeyRow key  = key_row(base, j);
                const int offset  = swizzle(j, chunk);
                const int bytes   = key.row >= 0 ? 16 : 0;
                const auto* k_src = key.row >= 0
                                        ? key_row_data<__nv_bfloat16>(a.k_pages, key, kHeadDim)
                                        : static_cast<const __nv_bfloat16*>(a.k_pages);
                const auto* v_src = key.row >= 0
                                        ? key_row_data<__nv_bfloat16>(a.v_pages, key, kHeadDim)
                                        : static_cast<const __nv_bfloat16*>(a.v_pages);
                cp_async_zfill<16, Cache::cg>(&sh.k[buf][offset], k_src + chunk * 8, bytes);
                cp_async_zfill<16, Cache::cg>(&sh.v[buf][offset], v_src + chunk * 8, bytes);
            }
        } else {
            // Each row's codes in 16-byte chunks, unswizzled (the widening pass swizzles), and
            // its two group scales per plane.
            if (tid < 2 * kKeys) {
                const int j         = tid % kKeys;
                const int plane     = tid / kKeys;
                const KeyRow key    = key_row(base, j);
                const float* scales = plane == 0 ? a.k_scales : a.v_scales;
                const float* src    = key.row >= 0 ? key_row_data<float>(scales, key, 2) : scales;
                cp_async_zfill<8>(&sh.scales[buf][plane][j * 2], src, key.row >= 0 ? 8 : 0);
            }
            const auto plane = [&](std::uint8_t* dst, const void* pages) {
                constexpr int chunks = kHeadDim / 16;
#pragma unroll 4
                for (int item = tid; item < kKeys * chunks; item += kThreads) {
                    const int j             = item / chunks;
                    const int chunk         = item - j * chunks;
                    const KeyRow key        = key_row(base, j);
                    const std::uint8_t* src = key.row >= 0
                                                  ? key_row_data<std::uint8_t>(pages, key, kHeadDim)
                                                  : static_cast<const std::uint8_t*>(pages);
                    cp_async_zfill<16, Cache::cg>(&dst[j * kHeadDim + chunk * 16], src + chunk * 16,
                                                  key.row >= 0 ? 16 : 0);
                }
            };
            plane(sh.codes[buf][0], a.k_pages);
            plane(sh.codes[buf][1], a.v_pages);
        }
    };

    if (first < count) { stage(0, first); }
    cp_commit();

    // The query heads, rows past them zero: BF16 as stored, or rounded to FP16.
    for (int item = tid; item < kRows * kChunks; item += kThreads) {
        const int h     = item / kChunks;
        const int chunk = item - h * kChunks;
        uint4 value     = make_uint4(0, 0, 0, 0);
        if (h < group) {
            value = *reinterpret_cast<const uint4*>(
                a.q + (static_cast<std::int64_t>(column) * a.query_heads + h) * kHeadDim +
                chunk * 8);
            if constexpr (Fp8) {
                auto* words = reinterpret_cast<std::uint32_t*>(&value);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    words[i] = pack_half2(__uint_as_float(words[i] << 16),
                                          __uint_as_float(words[i] & 0xFFFF0000U));
                }
            }
        }
        *reinterpret_cast<uint4*>(&sh.q_ptr()[swizzle(h, chunk)]) = value;
    }
    if (tid < kRows) {
        sh.m[tid] = -CUDART_INF_F;
        sh.l[tid] = 0.0F;
    }
    __syncthreads();

    // Q fragments for all sixteen K-steps stay in registers.
    unsigned qf[kHeadDim / 16][4];
#pragma unroll
    for (int step = 0; step < kHeadDim / 16; ++step) {
        ldmatrix_x4(qf[step][0], qf[step][1], qf[step][2], qf[step][3],
                    smem_addr(&sh.q_ptr()[swizzle(lane_id & 15, 2 * step + (lane_id >> 4))]));
    }
    // Every warp holds its Q fragments before Q's region is reused.
    __syncthreads();

    // This warp's output features [64 * warp, +64): eight n8 tiles.
    float acc[8][4];
#pragma unroll
    for (int t = 0; t < 8; ++t) { acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.0F; }

    if constexpr (Fp8) {
        // Per 32-key tile: widen the codes, then stage the next tile into the freed codes buffer
        // while S (in registers), the softmax and PV run. The four warps exchange only their
        // row maxima (red_max) and row sums (after P in the K tile).
        float* red_sum = reinterpret_cast<float*>(sh.k[0] + kRows * kPStride * 2);
        static_assert(kRows * kPStride * 2 + (kThreads / 32) * kRows * 4 <= kTileBytes);
        for (int base = first; base < count; base += kKeys) {
            cp_wait<0>();
            __syncthreads(); // tile codes landed; every warp is done with the previous P and V
            widen_fp8_g128(sh.codes[0][0], sh.scales[0][0], sh.k[0], tid);
            widen_fp8_g128(sh.codes[0][1], sh.scales[0][1], sh.v[0], tid);
            __syncthreads(); // K and V visible; the codes and scales buffers are free
            if (base + kKeys < count) { stage(0, base + kKeys); }
            cp_commit();

            // S for keys [8 * warp, +8), rows gid and gid + 8.
            float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            {
                const int key = warp * 8 + (lane_id & 7);
#pragma unroll
                for (int pair = 0; pair < kHeadDim / 32; ++pair) {
                    unsigned b[4];
                    ldmatrix_x4(b[0], b[1], b[2], b[3],
                                smem_addr(&sh.k[0][swizzle(key, 4 * pair + (lane_id >> 3))]));
                    mma_f16(c[0], c[1], c[2], c[3], qf[2 * pair][0], qf[2 * pair][1],
                            qf[2 * pair][2], qf[2 * pair][3], b[0], b[1]);
                    mma_f16(c[0], c[1], c[2], c[3], qf[2 * pair + 1][0], qf[2 * pair + 1][1],
                            qf[2 * pair + 1][2], qf[2 * pair + 1][3], b[2], b[3]);
                }
            }
            const int col    = warp * 8 + 2 * lid;
            const bool live0 = base + col < count, live1 = base + col + 1 < count;
            float x[4] = {
                live0 ? c[0] * a.scale : -CUDART_INF_F, live1 ? c[1] * a.scale : -CUDART_INF_F,
                live0 ? c[2] * a.scale : -CUDART_INF_F, live1 ? c[3] * a.scale : -CUDART_INF_F};
            float max_lo = fmaxf(x[0], x[1]), max_hi = fmaxf(x[2], x[3]);
#pragma unroll
            for (int offset = 1; offset < 4; offset <<= 1) {
                max_lo = fmaxf(max_lo, __shfl_xor_sync(0xffffffffu, max_lo, offset));
                max_hi = fmaxf(max_hi, __shfl_xor_sync(0xffffffffu, max_hi, offset));
            }
            if (lid == 0) {
                sh.red_max[warp][gid]     = max_lo;
                sh.red_max[warp][gid + 8] = max_hi;
            }
            __syncthreads(); // tile maxima visible; every warp is done reading K (P overwrites it)
            const float old_lo = sh.m[gid], old_hi = sh.m[gid + 8];
            float new_lo = old_lo, new_hi = old_hi;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) {
                new_lo = fmaxf(new_lo, sh.red_max[w][gid]);
                new_hi = fmaxf(new_hi, sh.red_max[w][gid + 8]);
            }
            const float p0 = __expf(x[0] - new_lo), p1 = __expf(x[1] - new_lo);
            const float p2 = __expf(x[2] - new_hi), p3 = __expf(x[3] - new_hi);
            float sum_lo = p0 + p1, sum_hi = p2 + p3;
#pragma unroll
            for (int offset = 1; offset < 4; offset <<= 1) {
                sum_lo += __shfl_xor_sync(0xffffffffu, sum_lo, offset);
                sum_hi += __shfl_xor_sync(0xffffffffu, sum_hi, offset);
            }
            *reinterpret_cast<unsigned*>(&sh.p_ptr()[gid * kPStride + col]) = pack_half2(p0, p1);
            *reinterpret_cast<unsigned*>(&sh.p_ptr()[(gid + 8) * kPStride + col]) =
                pack_half2(p2, p3);
            if (lid == 0) {
                red_sum[warp * kRows + gid]     = sum_lo;
                red_sum[warp * kRows + gid + 8] = sum_hi;
            }
            const float a_lo = __expf(old_lo - new_lo);
            const float a_hi = __expf(old_hi - new_hi);
            __syncthreads(); // P and the row sums visible (every warp read m before this)
            if (tid < kRows) {
                float sum = 0.0F, row_max = sh.m[tid];
#pragma unroll
                for (int w = 0; w < kThreads / 32; ++w) {
                    sum += red_sum[w * kRows + tid];
                    row_max = fmaxf(row_max, sh.red_max[w][tid]);
                }
                sh.l[tid] = sh.l[tid] * __expf(sh.m[tid] - row_max) + sum;
                sh.m[tid] = row_max;
            }

            // O = alpha O + P V over this warp's 64 features.
#pragma unroll
            for (int tt = 0; tt < 8; ++tt) {
                acc[tt][0] *= a_lo;
                acc[tt][1] *= a_lo;
                acc[tt][2] *= a_hi;
                acc[tt][3] *= a_hi;
            }
#pragma unroll
            for (int step = 0; step < kKeys / 16; ++step) {
                unsigned af[4];
                ldmatrix_x4(
                    af[0], af[1], af[2], af[3],
                    smem_addr(
                        &sh.p_ptr()[(lane_id & 15) * kPStride + step * 16 + (lane_id >> 4) * 8]));
                const int key = step * 16 + (lane_id & 7) + ((lane_id >> 3) & 1) * 8;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int chunk = warp * 8 + pair * 2 + (lane_id >> 4);
                    unsigned b[4];
                    ldmatrix_x4_t(b[0], b[1], b[2], b[3], smem_addr(&sh.v[0][swizzle(key, chunk)]));
                    mma_f16(acc[2 * pair][0], acc[2 * pair][1], acc[2 * pair][2], acc[2 * pair][3],
                            af[0], af[1], af[2], af[3], b[0], b[1]);
                    mma_f16(acc[2 * pair + 1][0], acc[2 * pair + 1][1], acc[2 * pair + 1][2],
                            acc[2 * pair + 1][3], af[0], af[1], af[2], af[3], b[2], b[3]);
                }
            }
        }
        cp_wait<0>();
        __syncthreads(); // the last m and l updates are visible to the epilogue
    } else {
        int buf = 0;
        for (int base = first; base < count; base += kKeys, buf ^= 1) {
            if (base + kKeys < count) {
                stage(buf ^ 1, base + kKeys);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            const int tile = buf;
            bf16_tile_to_f16(sh.v[tile], tid); // read by PV only, after the softmax barrier

            // S for keys [8 * warp, +8).
            {
                float c[4]    = {0.0F, 0.0F, 0.0F, 0.0F};
                const int key = warp * 8 + (lane_id & 7);
#pragma unroll
                for (int pair = 0; pair < kHeadDim / 32; ++pair) {
                    unsigned b[4];
                    ldmatrix_x4(b[0], b[1], b[2], b[3],
                                smem_addr(&sh.k[tile][swizzle(key, 4 * pair + (lane_id >> 3))]));
                    mma_bf16(c[0], c[1], c[2], c[3], qf[2 * pair][0], qf[2 * pair][1],
                             qf[2 * pair][2], qf[2 * pair][3], b[0], b[1]);
                    mma_bf16(c[0], c[1], c[2], c[3], qf[2 * pair + 1][0], qf[2 * pair + 1][1],
                             qf[2 * pair + 1][2], qf[2 * pair + 1][3], b[2], b[3]);
                }
                const int col                           = warp * 8 + 2 * lid;
                sh.s_ptr()[gid * kKeys + col]           = c[0] * a.scale;
                sh.s_ptr()[gid * kKeys + col + 1]       = c[1] * a.scale;
                sh.s_ptr()[(gid + 8) * kKeys + col]     = c[2] * a.scale;
                sh.s_ptr()[(gid + 8) * kKeys + col + 1] = c[3] * a.scale;
            }
            __syncthreads();

            // Online softmax: eight threads per row, four keys apiece.
            {
                const int row  = tid >> 3;
                const int col0 = (tid & 7) * 4;
                float s[4];
                float tile_max = -CUDART_INF_F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[i]     = base + col0 + i < count ? sh.s_ptr()[row * kKeys + col0 + i]
                                                       : -CUDART_INF_F;
                    tile_max = fmaxf(tile_max, s[i]);
                }
#pragma unroll
                for (int offset = 1; offset < 8; offset <<= 1) {
                    tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, offset));
                }
                const float m_old = sh.m[row];
                const float m_new = fmaxf(m_old, tile_max);
                float sum         = 0.0F;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[i] = base + col0 + i < count ? __expf(s[i] - m_new) : 0.0F;
                    sum += s[i];
                }
#pragma unroll
                for (int offset = 1; offset < 8; offset <<= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, offset);
                }
                *reinterpret_cast<uint2*>(&sh.p_ptr()[row * kPStride + col0]) =
                    make_uint2(pack_half2(s[0], s[1]), pack_half2(s[2], s[3]));
                __syncwarp();
                if ((tid & 7) == 0) {
                    const float alpha = __expf(m_old - m_new);
                    sh.alpha[row]     = alpha;
                    sh.l[row]         = sh.l[row] * alpha + sum;
                    sh.m[row]         = m_new;
                }
            }
            __syncthreads();

            // O = alpha O + P V over this warp's 64 features.
            {
                const float a_lo = sh.alpha[gid];
                const float a_hi = sh.alpha[gid + 8];
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    acc[t][0] *= a_lo;
                    acc[t][1] *= a_lo;
                    acc[t][2] *= a_hi;
                    acc[t][3] *= a_hi;
                }
#pragma unroll
                for (int step = 0; step < kKeys / 16; ++step) {
                    unsigned af[4];
                    ldmatrix_x4(af[0], af[1], af[2], af[3],
                                smem_addr(&sh.p_ptr()[(lane_id & 15) * kPStride + step * 16 +
                                                      (lane_id >> 4) * 8]));
                    const int key = step * 16 + (lane_id & 7) + ((lane_id >> 3) & 1) * 8;
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const int chunk = warp * 8 + pair * 2 + (lane_id >> 4);
                        unsigned b[4];
                        ldmatrix_x4_t(b[0], b[1], b[2], b[3],
                                      smem_addr(&sh.v[tile][swizzle(key, chunk)]));
                        mma_f16(acc[2 * pair][0], acc[2 * pair][1], acc[2 * pair][2],
                                acc[2 * pair][3], af[0], af[1], af[2], af[3], b[0], b[1]);
                        mma_f16(acc[2 * pair + 1][0], acc[2 * pair + 1][1], acc[2 * pair + 1][2],
                                acc[2 * pair + 1][3], af[0], af[1], af[2], af[3], b[2], b[3]);
                    }
                }
            }
            // The next loop-top stage writes the buffer this tile's MMAs read.
            __syncthreads();
        }
    }
    cp_wait<0>();

    const float m_lo = sh.m[gid], m_hi = sh.m[gid + 8];
    const float l_lo = sh.l[gid], l_hi = sh.l[gid + 8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int d = warp * 64 + t * 8 + 2 * lid;
#pragma unroll
        for (int upper = 0; upper < 2; ++upper) {
            const int h = gid + upper * 8;
            if (h >= group) { continue; }
            const float x0 = acc[t][2 * upper], x1 = acc[t][2 * upper + 1];
            if (partial != nullptr) {
                const std::int64_t state =
                    (static_cast<std::int64_t>(blockIdx.x) * gridDim.y + blockIdx.y) * group + h;
                float* p = partial + state * kPartialWords;
                p[d]     = x0;
                p[d + 1] = x1;
                if (t == 0 && lid == 0) {
                    p[kHeadDim]     = upper == 0 ? m_lo : m_hi;
                    p[kHeadDim + 1] = upper == 0 ? l_lo : l_hi;
                }
            } else {
                const float l   = upper == 0 ? l_lo : l_hi;
                const float inv = count > 0 && l > 0.0F ? 1.0F / l : 0.0F;
                const std::int64_t index =
                    (static_cast<std::int64_t>(column) * a.query_heads + h) * kHeadDim + d;
                *reinterpret_cast<__nv_bfloat162*>(&a.out[index]) =
                    __floats2bfloat162_rn(x0 * inv, x1 * inv);
            }
        }
    }
}

// One CTA per column and head; thread d merges feature d over the splits. The split weights
// exp(m_s - m) and the denominator are formed once per CTA (thread s owns split s), so the merge
// of a feature is a sum of independent loads.
constexpr int kCombineThreads = 256;
static_assert(kCombineThreads == kHeadDim);
static_assert(kDsaMaxTopK / kMinSplitKeys <= kCombineThreads, "one combine thread per split");

__global__ void __launch_bounds__(kCombineThreads)
    dsa_attention_combine_kernel(const float* __restrict__ partial, std::int32_t splits,
                                 std::int32_t query_heads, __nv_bfloat16* __restrict__ out) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    __shared__ float weight[kCombineThreads];
    __shared__ float warp_value[kCombineThreads / 32];
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int column = static_cast<int>(blockIdx.x);
    const int h      = static_cast<int>(blockIdx.y);
    const float* p =
        partial + (static_cast<std::int64_t>(column) * splits * query_heads + h) * kPartialWords;
    const std::int64_t stride = static_cast<std::int64_t>(query_heads) * kPartialWords;
    const bool owner          = tid < splits;
    const float m_s           = owner ? p[tid * stride + kHeadDim] : -CUDART_INF_F;
    const float l_s           = owner ? p[tid * stride + kHeadDim + 1] : 0.0F;
    // m = max over the splits.
    float m = m_s;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset));
    }
    if (lane == 0) { warp_value[warp] = m; }
    __syncthreads();
    m = warp_value[0];
#pragma unroll
    for (int w = 1; w < kCombineThreads / 32; ++w) { m = fmaxf(m, warp_value[w]); }
    const float w_s = owner && l_s > 0.0F && m > -CUDART_INF_F ? __expf(m_s - m) : 0.0F;
    weight[tid]     = w_s;
    // Denominator: sum of w_s l_s in a fixed order.
    float d = w_s * l_s;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        d += __shfl_xor_sync(0xffffffffu, d, offset);
    }
    __syncthreads(); // every thread read warp_value as maxima
    if (lane == 0) { warp_value[warp] = d; }
    __syncthreads();
    float denominator = 0.0F;
#pragma unroll
    for (int w = 0; w < kCombineThreads / 32; ++w) { denominator += warp_value[w]; }
    // Sixteen independent loads in flight per batch, summed in split order.
    float numerator = 0.0F;
    for (int s0 = 0; s0 < splits; s0 += 16) {
        float x[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) { x[i] = s0 + i < splits ? p[(s0 + i) * stride + tid] : 0.0F; }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (s0 + i < splits) { numerator += weight[s0 + i] * x[i]; }
        }
    }
    const std::int64_t index =
        (static_cast<std::int64_t>(column) * query_heads + h) * kHeadDim + tid;
    out[index] = __float2bfloat16_rn(denominator > 0.0F ? numerator / denominator : 0.0F);
}

} // namespace

DsaAttentionSplit dsa_attention_split(std::int32_t columns, std::int32_t max_selected) {
    const std::int64_t ctas    = columns;
    const std::int32_t by_keys = (max_selected + kMinSplitKeys - 1) / kMinSplitKeys;
    const auto wanted          = static_cast<std::int32_t>(
        std::min<std::int64_t>((kSplitTargetCtas + ctas - 1) / ctas, by_keys));
    if (wanted <= 1) { return {.splits = 1, .split_keys = max_selected}; }
    // Whole key tiles per split; the last split may be short or empty.
    const std::int32_t tiles = (max_selected + kKeyTile - 1) / kKeyTile;
    const std::int32_t keys  = (tiles + wanted - 1) / wanted * kKeyTile;
    return {.splits = (max_selected + keys - 1) / keys, .split_keys = keys};
}

std::size_t dsa_attention_partial_bytes(std::int32_t columns, std::int32_t query_heads,
                                        std::int32_t max_selected, std::int32_t split_columns) {
    const DsaAttentionSplit split = dsa_attention_split(split_columns, max_selected);
    if (split.splits == 1) { return 0; }
    return static_cast<std::size_t>(columns) * split.splits * query_heads * kPartialWords *
           sizeof(float);
}

void dsa_attention_launch(const Tensor& q, const Tensor& selected, const Tensor& counts,
                          const Tensor& table_rows, const DsaKvLayerView& kv, float scale,
                          float* partial, Tensor& out, cudaStream_t stream,
                          std::int32_t split_columns) {
    AttentionArgs args{};
    args.q                        = static_cast<const __nv_bfloat16*>(q.data);
    args.selected                 = static_cast<const std::int32_t*>(selected.data);
    args.counts                   = static_cast<const std::int32_t*>(counts.data);
    args.max_selected             = selected.ne[0];
    args.table_rows               = static_cast<const std::int32_t*>(table_rows.data);
    args.tables                   = static_cast<const std::int32_t*>(kv.block_tables.data);
    args.table_stride             = kv.block_tables.ne[0];
    args.k_pages                  = kv.k_codes.data;
    args.v_pages                  = kv.v_codes.data;
    args.k_scales                 = static_cast<const float*>(kv.k_scales.data);
    args.v_scales                 = static_cast<const float*>(kv.v_scales.data);
    args.query_heads              = q.ne[1];
    args.width                    = q.ne[2];
    args.scale                    = scale;
    args.out                      = static_cast<__nv_bfloat16*>(out.data);
    const std::int32_t lanes      = q.ne[3];
    const int blocks              = args.width * lanes;
    const DsaAttentionSplit split = dsa_attention_split(split_columns, args.max_selected);
    args.split_keys               = split.split_keys;
    args.partial                  = split.splits == 1 ? nullptr : partial;
    const auto launch             = [&]<bool Fp8>() {
        constexpr int kShared = sizeof(mma_attention::Shared<Fp8>);
        static FuncAttrPerDevice attribute, carveout;
        attribute.ensure(dsa_attention_mma_kernel<Fp8>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kShared);
        carveout.ensure(dsa_attention_mma_kernel<Fp8>,
                                    cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared);
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(split.splits)),
             dim3(mma_attention::kThreads), kShared, stream},
            dsa_attention_mma_kernel<Fp8>, args));
    };
    if (kv.profile == DsaKvProfile::Fp8E4M3G128) {
        launch.template operator()<true>();
    } else {
        launch.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
    if (args.partial != nullptr) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(args.query_heads)),
             dim3(kCombineThreads), 0, stream},
            dsa_attention_combine_kernel, static_cast<const float*>(args.partial), split.splits,
            args.query_heads, args.out));
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::detail
