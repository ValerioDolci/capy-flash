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

// The column groups of a row, and the CTA's row and first column in it (z = row * groups + group).
struct GroupOfRow {
    int row, column0;
};

__device__ __forceinline__ GroupOfRow group_of_row(int z, int block) {
    const int groups = (block + kGroupColumns - 1) / kGroupColumns;
    const int row    = z / groups;
    return {row, (z - row * groups) * kGroupColumns};
}

// Grid (Hkv, kChunks, rows * column groups), 4 warps; block (g, c, z) takes the c-th chunk of the
// keys of z's row (its sequence's cached [lo, P), then the row's block columns) for the kQ queries
// of KV head g over the 8 columns of z's group; the blocks past the last chunk exit. A warp walks
// its keys 32 at a time with a lane per key: the lane computes its key's scores for every query
// against the queries in shared memory, the warp updates each query's running maximum, and the lane
// owning four of the 128 dimensions adds every key's weighted value from the weights the warp
// stored in shared memory.
// Online softmax per warp; the four warps merge at the end. Partials: [z][Hkv][chunk][kQ].
__global__ void __launch_bounds__(128)
    sliding_block_attention_partial_kernel(const __nv_bfloat16* __restrict__ call_qkv, int rows,
                                           int query_heads, int kv_heads, int block,
                                           ContextRings rings, const int* __restrict__ lanes,
                                           const int* __restrict__ frontiers, int window,
                                           float scale, float* __restrict__ partial) {
    __shared__ float q_s[kQ][kD];
    // The warps' weights of a tile ([4][kQ][32]) during the walk, the merged accumulators
    // ([kQ][kD]) after it: the same size.
    __shared__ float scratch[kQ * kD];
    __shared__ float m_s[4][kQ], l_s[4][kQ];
    const int g = blockIdx.x, chunk = blockIdx.y;
    const auto [row, column0] = group_of_row(blockIdx.z, block);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int queries        = kGroup * min(kGroupColumns, block - column0);
    const int capacity       = rings.capacity;
    const std::size_t ring   = std::size_t(lanes != nullptr ? lanes[row] : 0) * rings.slots;
    const __nv_bfloat16* qkv = call_qkv + std::size_t(row) * block * rows;
    const auto* k_cache      = static_cast<const __nv_bfloat16*>(rings.k) + ring * kv_heads * kD;
    const auto* v_cache      = static_cast<const __nv_bfloat16*>(rings.v) + ring * kv_heads * kD;
    const auto p_s = [&](int w, int q, int k) -> float& { return scratch[(w * kQ + q) * 32 + k]; };
    const auto acc_s = [&](int q, int d) -> float& { return scratch[q * kD + d]; };
    const int P      = frontiers[row];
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

// Grid (Hkv, kQ, rows * column groups), a thread per dimension: the chunks' partials of one query.
__global__ void sliding_block_attention_combine_kernel(const float* __restrict__ partial,
                                                       int chunks, int query_heads, int block,
                                                       const int* __restrict__ frontiers,
                                                       int window,
                                                       __nv_bfloat16* __restrict__ out) {
    const int g = blockIdx.x, q = blockIdx.y, z = blockIdx.z, d = threadIdx.x;
    const auto [batch_row, column0] = group_of_row(z, block);
    if (q >= kGroup * min(kGroupColumns, block - column0)) return;
    // The chunks the partial kernel wrote (the same cut).
    const int P     = frontiers[batch_row];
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
    const int b = batch_row * block + column0 + q / kGroup, h = g * kGroup + q % kGroup;
    out[(std::size_t(b) * query_heads + h) * kD + d] = __float2bfloat16_rn(A / L);
}

// Grid (W, B): one column each.
__global__ void gather_columns_kernel(const uint4* __restrict__ source,
                                      const int* __restrict__ lanes, const int* __restrict__ counts,
                                      uint4* __restrict__ out, int vectors,
                                      std::size_t lane_stride) {
    const int j = blockIdx.x, b = blockIdx.y;
    const bool live  = j < counts[b];
    const uint4* src = source + std::size_t(lanes[b]) * lane_stride + std::size_t(j) * vectors;
    uint4* dst       = out + (std::size_t(b) * gridDim.x + j) * vectors;
    for (int v = threadIdx.x; v < vectors; v += blockDim.x) {
        dst[v] = live ? src[v] : make_uint4(0, 0, 0, 0);
    }
}

// Grid (W, B, layers): the K then the V heads of one column of one layer into its slot.
__global__ void context_store_kernel(ContextStoreLayers layers, int kv_heads, int capacity,
                                     int slots, const int* __restrict__ positions,
                                     const int* __restrict__ lanes,
                                     const int* __restrict__ counts) {
    const int j = blockIdx.x, b = blockIdx.y;
    if (j >= counts[b]) return;
    const ContextStoreLayer& layer = layers.l[blockIdx.z];
    const int vectors              = kv_heads * kD / 8; // of the K heads, and of the V heads
    const std::size_t column       = std::size_t(b) * gridDim.x + j;
    const std::size_t slot =
        std::size_t(lanes[b]) * slots + std::size_t(positions[column] % capacity);
    const auto* src = static_cast<const uint4*>(layer.projected) + column * 2 * vectors;
    auto* k         = static_cast<uint4*>(layer.k) + slot * vectors;
    auto* v         = static_cast<uint4*>(layer.v) + slot * vectors;
    for (int i = threadIdx.x; i < vectors; i += blockDim.x) {
        k[i] = src[i];
        v[i] = src[vectors + i];
    }
}

} // namespace

void sliding_block_attention_launch(const void* qkv, int rows, int query_heads, int kv_heads,
                                    int block, int batch, const ContextRings& rings,
                                    const int* lanes, const int* frontiers, int window, float scale,
                                    float* partial, void* out, cudaStream_t stream) {
    const auto groups = unsigned(batch * ((block + kGroupColumns - 1) / kGroupColumns));
    sliding_block_attention_partial_kernel<<<dim3{unsigned(kv_heads), unsigned(kChunks), groups},
                                             128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(qkv), rows, query_heads, kv_heads, block, rings, lanes,
        frontiers, window, scale, partial);
    sliding_block_attention_combine_kernel<<<dim3{unsigned(kv_heads), unsigned(kQ), groups}, kD, 0,
                                             stream>>>(
        partial, kChunks, query_heads, block, frontiers, window, static_cast<__nv_bfloat16*>(out));
    CUDA_CHECK(cudaGetLastError());
}

void gather_columns_launch(const void* source, const int* lanes, const int* counts, void* out,
                           int vectors, int width, int batch, std::size_t lane_stride,
                           cudaStream_t stream) {
    gather_columns_kernel<<<dim3{unsigned(width), unsigned(batch)}, 256, 0, stream>>>(
        static_cast<const uint4*>(source), lanes, counts, static_cast<uint4*>(out), vectors,
        lane_stride);
    CUDA_CHECK(cudaGetLastError());
}

void context_store_launch(const ContextStoreLayers& layers, int count_layers, int kv_heads,
                          int capacity, int slots, int width, int batch, const int* positions,
                          const int* lanes, const int* counts, cudaStream_t stream) {
    context_store_kernel<<<dim3{unsigned(width), unsigned(batch), unsigned(count_layers)}, 64, 0,
                           stream>>>(layers, kv_heads, capacity, slots, positions, lanes, counts);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::glimmer_draft
