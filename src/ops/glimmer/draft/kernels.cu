// Kernels of the wide-block drafter Ops (ninfer/ops/glimmer_draft.h).
#include "core/device.h"
#include "ops/glimmer/draft/launch.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::glimmer_draft {
namespace {

constexpr int kD = 128;
// The queries of one CTA: the query heads of one KV head over one column group.
constexpr int kQ = kGroup * kGroupColumns;

__device__ __forceinline__ float load(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xFFFFFFFFU, x, offset);
    return x;
}

// Keys of one chunk: max(kMinKeys, ceil(keys / chunks)).
__device__ __forceinline__ int chunk_keys(int total, int chunks) {
    return max(kMinKeys, (total + chunks - 1) / chunks);
}

// The first cached position any query of the block reads (column 0's window).
__device__ __forceinline__ int window_start(int P, int window) { return max(0, P - window + 1); }

// Grid (Hkv, kChunks, column groups), 4 warps; block (g, c, z) takes the c-th chunk of the keys
// (the cache's [lo, P), then the block's B columns) for the kQ queries of KV head g over block
// columns [8 z, 8 z + 8); the blocks past the last chunk exit. A warp walks its keys 32 at a time
// with a lane per key: the lane computes its key's scores for every query against the queries in
// shared memory, the warp updates each query's running maximum, and the lane owning four of the
// 128 dimensions adds every key's weighted value from the weights the warp stored in shared memory.
// Online softmax per warp; the four warps merge at the end. Partials: [group][Hkv][chunk][kQ].
__global__ void __launch_bounds__(128)
    sliding_block_attention_partial_kernel(const __nv_bfloat16* __restrict__ qkv, int rows,
                                           int query_heads, int kv_heads, int block,
                                           const __nv_bfloat16* __restrict__ k_cache,
                                           const __nv_bfloat16* __restrict__ v_cache, int capacity,
                                           const int* __restrict__ frontier, int window,
                                           float scale, float* __restrict__ partial) {
    __shared__ float q_s[kQ][kD];
    // The warps' weights of a tile ([4][kQ][32]) during the walk, the merged accumulators
    // ([kQ][kD]) after it: the same size.
    __shared__ float scratch[kQ * kD];
    __shared__ float m_s[4][kQ], l_s[4][kQ];
    const int g = blockIdx.x, chunk = blockIdx.y, column0 = blockIdx.z * kGroupColumns;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int queries = kGroup * min(kGroupColumns, block - column0);
    const auto p_s = [&](int w, int q, int k) -> float& { return scratch[(w * kQ + q) * 32 + k]; };
    const auto acc_s = [&](int q, int d) -> float& { return scratch[q * kD + d]; };
    const int P      = *frontier;
    const int lo     = window_start(P, window);
    const int n_ctx  = P - lo;
    const int total  = n_ctx + block;
    const int len    = chunk_keys(total, gridDim.y);
    const int first = chunk * len, end = min(total, first + len);
    if (first >= total) { return; } // block-uniform: past the last chunk
    // Rows past the group's queries are zero: every loop below runs over all kQ (fully unrolled,
    // in registers) and their results are never stored.
    for (int e = threadIdx.x; e < kQ * kD; e += blockDim.x) {
        const int q = e / kD, d = e % kD;
        const int b = column0 + q / kGroup, h = g * kGroup + q % kGroup;
        q_s[q][d] = q < queries
                        ? load(qkv + std::size_t(b) * rows + std::size_t(h) * kD + d) * scale
                        : 0.0F;
    }
    __syncthreads();
    const auto key_row = [&](int j, bool value) -> const __nv_bfloat16* {
        if (j < n_ctx) {
            const std::size_t slot = std::size_t((lo + j) % capacity);
            return (value ? v_cache : k_cache) + (slot * kv_heads + g) * kD;
        }
        const std::size_t column = std::size_t(j - n_ctx) * rows;
        return qkv + column + std::size_t(query_heads + (value ? kv_heads : 0) + g) * kD;
    };
    float m[kQ], l[kQ], acc[kQ][4];
#pragma unroll
    for (int q = 0; q < kQ; ++q) {
        m[q] = -INFINITY;
        l[q] = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[q][i] = 0.0F;
    }
    for (int j0 = first + warp * 32; j0 < end; j0 += 4 * 32) {
        const int j      = j0 + lane;
        const bool alive = j < end;
        // Scores of this lane's key for every query.
        float score[kQ];
#pragma unroll
        for (int q = 0; q < kQ; ++q) score[q] = 0.0F;
        if (alive) {
            const uint4* kp = reinterpret_cast<const uint4*>(key_row(j, false));
#pragma unroll 4
            for (int d8 = 0; d8 < kD / 8; ++d8) {
                const uint4 packed = kp[d8];
                const auto* h      = reinterpret_cast<const __nv_bfloat162*>(&packed);
                float k8[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __bfloat1622float2(h[i]);
                    k8[2 * i]      = f.x;
                    k8[2 * i + 1]  = f.y;
                }
#pragma unroll
                for (int q = 0; q < kQ; ++q) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        score[q] = fmaf(q_s[q][d8 * 8 + i], k8[i], score[q]);
                }
            }
            // A cached key past a query's window (the query of column column0 + q / kGroup)
            // weighs nothing once that query meets a key it sees (every query sees the block): a
            // finite floor keeps the running maxima finite.
            if (j < n_ctx) {
#pragma unroll
                for (int q = 0; q < kQ; ++q) {
                    if (lo + j <= P + column0 + q / kGroup - window) score[q] = -1.0e30F;
                }
            }
        }
        // Running maxima (warp-uniform), weights into shared memory, lane sums of the weights.
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            float tile = alive ? score[q] : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                tile = fmaxf(tile, __shfl_xor_sync(0xffffffffu, tile, o));
            const float m_new  = fmaxf(m[q], tile);
            const float corr   = expf(m[q] - m_new);
            const float weight = alive ? expf(score[q] - m_new) : 0.0F;
            l[q]               = l[q] * corr + weight;
            p_s(warp, q, lane) = weight;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[q][i] *= corr;
            m[q] = m_new;
        }
        __syncwarp();
        // Values: this lane's four dimensions of every key of the tile.
        const int keys = min(32, end - j0);
        for (int k = 0; k < keys; ++k) {
            const __nv_bfloat162* vp =
                reinterpret_cast<const __nv_bfloat162*>(key_row(j0 + k, true) + lane * 4);
            const float2 v01 = __bfloat1622float2(vp[0]);
            const float2 v23 = __bfloat1622float2(vp[1]);
#pragma unroll
            for (int q = 0; q < kQ; ++q) {
                const float w = p_s(warp, q, k);
                acc[q][0]     = fmaf(w, v01.x, acc[q][0]);
                acc[q][1]     = fmaf(w, v01.y, acc[q][1]);
                acc[q][2]     = fmaf(w, v23.x, acc[q][2]);
                acc[q][3]     = fmaf(w, v23.y, acc[q][3]);
            }
        }
        __syncwarp();
    }
    // Each lane holds part of every query's weight sum: the warp's total.
#pragma unroll
    for (int q = 0; q < kQ; ++q) l[q] = warp_sum(l[q]);
    if (lane == 0) {
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            m_s[warp][q] = m[q];
            l_s[warp][q] = l[q];
        }
    }
    __syncthreads(); // also: every warp is done with its weights in `scratch`
    // Warp 0's lanes rescale their accumulators first, then the others add theirs.
    for (int w = 0; w < 4; ++w) {
        if (warp == w) {
#pragma unroll
            for (int q = 0; q < kQ; ++q) {
                float M = -INFINITY;
                for (int x = 0; x < 4; ++x) M = fmaxf(M, m_s[x][q]);
                const float f = M == -INFINITY || m[q] == -INFINITY ? 0.0F : expf(m[q] - M);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float value      = acc[q][i] * f;
                    acc_s(q, lane * 4 + i) = w == 0 ? value : acc_s(q, lane * 4 + i) + value;
                }
            }
        }
        __syncthreads();
    }
    const std::size_t base =
        ((std::size_t(blockIdx.z) * gridDim.x + g) * gridDim.y + chunk) * std::size_t(kQ);
    for (int q = warp; q < queries; q += 4) {
        float M = -INFINITY;
        for (int x = 0; x < 4; ++x) M = fmaxf(M, m_s[x][q]);
        float L = 0.0F;
        for (int x = 0; x < 4; ++x) {
            L += M == -INFINITY || m_s[x][q] == -INFINITY ? 0.0F : l_s[x][q] * expf(m_s[x][q] - M);
        }
        float* dst = partial + (base + q) * (kD + 2);
        if (lane == 0) {
            dst[0] = M;
            dst[1] = L;
        }
        for (int d = lane; d < kD; d += 32) dst[2 + d] = acc_s(q, d);
    }
}

// Grid (Hkv, kQ, column groups), a thread per dimension: the chunks' partials of one query.
__global__ void sliding_block_attention_combine_kernel(const float* __restrict__ partial,
                                                       int chunks, int query_heads, int block,
                                                       const int* __restrict__ frontier, int window,
                                                       __nv_bfloat16* __restrict__ out) {
    const int g = blockIdx.x, q = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
    const int column0 = z * kGroupColumns;
    if (q >= kGroup * min(kGroupColumns, block - column0)) return;
    // The chunks the partial kernel wrote (the same cut).
    const int P     = *frontier;
    const int total = P - window_start(P, window) + block;
    const int len   = chunk_keys(total, chunks);
    const int used  = min(chunks, (total + len - 1) / len);
    const std::size_t row =
        (std::size_t(z) * gridDim.x + g) * std::size_t(chunks) * std::size_t(kQ) + q;
    float M = -INFINITY;
    for (int c = 0; c < used; ++c) {
        const float* p = partial + (row + std::size_t(c) * kQ) * (kD + 2);
        if (p[1] > 0.0F) M = fmaxf(M, p[0]);
    }
    float L = 0.0F, A = 0.0F;
    for (int c = 0; c < used; ++c) {
        const float* p = partial + (row + std::size_t(c) * kQ) * (kD + 2);
        if (p[1] > 0.0F) {
            const float f = expf(p[0] - M);
            L += p[1] * f;
            A += p[2 + d] * f;
        }
    }
    const int b = column0 + q / kGroup, h = g * kGroup + q % kGroup;
    out[(std::size_t(b) * query_heads + h) * kD + d] = __float2bfloat16_rn(A / L);
}

} // namespace

void sliding_block_attention_launch(const void* qkv, int rows, int query_heads, int kv_heads,
                                    int block, const void* k_cache, const void* v_cache,
                                    int capacity, const int* frontier, int window, float scale,
                                    float* partial, void* out, cudaStream_t stream) {
    const auto groups = unsigned((block + kGroupColumns - 1) / kGroupColumns);
    sliding_block_attention_partial_kernel<<<dim3{unsigned(kv_heads), unsigned(kChunks), groups},
                                             128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv), rows, query_heads, kv_heads, block,
        static_cast<const __nv_bfloat16*>(k_cache), static_cast<const __nv_bfloat16*>(v_cache),
        capacity, frontier, window, scale, partial);
    sliding_block_attention_combine_kernel<<<dim3{unsigned(kv_heads), unsigned(kQ), groups}, kD, 0,
                                             stream>>>(
        partial, kChunks, query_heads, block, frontier, window, static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::glimmer_draft
