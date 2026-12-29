// Kernels of the wide-block drafter Ops (ninfer/ops/glimmer_draft.h).
#include "core/device.h"
#include "ops/common/pdl_launch.cuh"
#include "ops/glimmer/attention/tile.cuh"
#include "ops/glimmer/draft/launch.h"
#include "ops/launcher/kernel_attr_once.h"

#include <cuda_bf16.h>
#include <cuda_pipeline.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::glimmer_draft {
namespace {

namespace tile = glimmer_tile;

constexpr int kD = 128;
// The query rows of one warp: the heads of one KV head over four columns.
constexpr int kWarpRows    = 16;
constexpr int kWarpColumns = kWarpRows / kGroup;
// Two warps, half a key tile each, for every kWarpRows query rows of the widest block.
constexpr int kMaxWarps = 2 * kMaxBlock / kWarpColumns;

// A chunk of kMinKeys is two whole tiles: up to kChunks kMinKeys = 8192 keys (window + block - 1)
// only the last chunk ends inside a tile. With more keys any chunk may: the rest of that tile is
// zeros that no query sees.
static_assert(kMinKeys == 2 * tile::kTile);

// The keys of one row's block: its sequence's cached positions [lo, P), P the block's first
// position, then its own columns; cut into chunks of max(kMinKeys, ceil(keys / chunks)).
struct RowKeys {
    int position, lo, cached, total, length;
};

__device__ __forceinline__ RowKeys row_keys(int position, int window, int block, int chunks) {
    const int lo    = max(0, position - window + 1); // column 0's window
    const int total = position - lo + block;
    return {position, lo, position - lo, total, max(kMinKeys, (total + chunks - 1) / chunks)};
}

struct BlockTiles {
    __nv_bfloat16 k[2][tile::kTile][tile::kRow];
    __nv_bfloat16 v[2][tile::kTile][tile::kRow];
};

// The warps' accumulators, in the tiles' memory once the last tile is done.
struct BlockReduction {
    float o[kMaxWarps][kWarpRows][kD];
    float m[kMaxWarps][kWarpRows];
    float l[kMaxWarps][kWarpRows];
};

static_assert(sizeof(BlockReduction) <= sizeof(BlockTiles));

// Grid (Hkv, kChunks, rows), two warps per kWarpColumns columns; block (g, c, b) takes the c-th
// chunk of row b's keys for every query of KV head g (q = column * kGroup + head); the blocks past
// the last chunk exit. The block loads its keys and values by tiles of 64, two of them in flight;
// the warps 2 w and 2 w + 1 take the queries of columns 4 w .. 4 w + 3 over the two halves of every
// tile (tile.cuh: online softmax, maxima in log2 units) and are merged at the end.
// Partials (maximum, sum, 128 values): [row][Hkv][chunk][q].
__global__ void __launch_bounds__(kMaxWarps* tile::kWarp)
    sliding_block_attention_chunk_kernel(const __nv_bfloat16* __restrict__ call_qkv, int rows,
                                         int query_heads, int kv_heads, int block,
                                         ContextRings rings, const int* __restrict__ lanes,
                                         const int* __restrict__ frontiers, int window, float scale,
                                         float* __restrict__ partial) {
    extern __shared__ __align__(16) unsigned char block_smem[];
    auto& tiles = *reinterpret_cast<BlockTiles*>(block_smem);
    const int g = blockIdx.x, chunk = blockIdx.y, row = blockIdx.z;
    const int warp = threadIdx.x / tile::kWarp, lane = threadIdx.x % tile::kWarp;
    const int g4 = lane / 4, q4 = lane % 4;
    pdl_enter();
    const RowKeys keys = row_keys(frontiers[row], window, block, gridDim.y);
    const int first = chunk * keys.length, end = min(keys.total, first + keys.length);
    if (first >= keys.total) { return; } // block-uniform: past the last chunk
    const std::size_t ring   = std::size_t(lanes != nullptr ? lanes[row] : 0) * rings.slots;
    const __nv_bfloat16* qkv = call_qkv + std::size_t(row) * block * rows;
    const auto* k_cache      = static_cast<const __nv_bfloat16*>(rings.k) + ring * kv_heads * kD;
    const auto* v_cache      = static_cast<const __nv_bfloat16*>(rings.v) + ring * kv_heads * kD;
    // Rows g4 and g4 + 8 of this warp's queries; those past the block are zero and never stored.
    const int column[2] = {warp / 2 * kWarpColumns + g4 / kGroup,
                           warp / 2 * kWarpColumns + (g4 + 8) / kGroup};
    unsigned qa[kD / 16][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const __nv_bfloat16* q = qkv + std::size_t(min(column[i], block - 1)) * rows +
                                 std::size_t(g * kGroup + g4 % kGroup) * kD + q4 * 2;
#pragma unroll
        for (int kk = 0; kk < kD / 16; ++kk) {
            qa[kk][i]     = column[i] < block ? tile::load_pair(q + kk * 16) : 0U;
            qa[kk][i + 2] = column[i] < block ? tile::load_pair(q + kk * 16 + 8) : 0U;
        }
    }
    const auto load_tile = [&](int index) {
        for (int i = threadIdx.x; i < tile::kTile * kD / 8; i += blockDim.x) {
            const int key = i / (kD / 8), d = i % (kD / 8) * 8;
            const int j          = first + index * tile::kTile + key;
            __nv_bfloat16* to[2] = {&tiles.k[index % 2][key][d], &tiles.v[index % 2][key][d]};
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                if (j >= end) {
                    *reinterpret_cast<uint4*>(to[plane]) = make_uint4(0, 0, 0, 0);
                    continue;
                }
                const __nv_bfloat16* from =
                    j < keys.cached
                        ? (plane == 0 ? k_cache : v_cache) +
                              (std::size_t((keys.lo + j) % rings.capacity) * kv_heads + g) * kD
                        : qkv + std::size_t(j - keys.cached) * rows +
                              std::size_t(query_heads + plane * kv_heads + g) * kD;
                __pipeline_memcpy_async(to[plane], from + d, 16);
            }
        }
        __pipeline_commit();
    };
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0F, 0.0F}, o[kD / 8][4] = {};
    const int count = (end - first + tile::kTile - 1) / tile::kTile;
    load_tile(0);
    for (int index = 0; index < count; ++index) {
        if (index + 1 < count) {
            load_tile(index + 1);
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();
        const int j0 = first + index * tile::kTile;
        tile::tile_step<tile::kTile / 2>(
            qa, smem_addr(&tiles.k[index % 2][0][0]), smem_addr(&tiles.v[index % 2][0][0]),
            warp % 2 * (tile::kTile / 2), __fmul_rn(scale, tile::kLog2e),
            [&](int key, int i) {
                // Every query sees the block; a cached position only within its window.
                const int j = j0 + key;
                return j < end &&
                       (j >= keys.cached || keys.lo + j > keys.position + column[i] - window);
            },
            m, l, o);
        __syncthreads();
    }
    auto& red = *reinterpret_cast<BlockReduction*>(block_smem);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] += __shfl_xor_sync(0xffffffffU, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffU, l[i], 2);
        if (q4 == 0) {
            red.m[warp][g4 + 8 * i] = m[i];
            red.l[warp][g4 + 8 * i] = l[i];
        }
#pragma unroll
        for (int nd = 0; nd < kD / 8; ++nd) {
            red.o[warp][g4 + 8 * i][nd * 8 + q4 * 2]     = o[nd][2 * i];
            red.o[warp][g4 + 8 * i][nd * 8 + q4 * 2 + 1] = o[nd][2 * i + 1];
        }
    }
    __syncthreads();
    const int queries = block * kGroup;
    float* chunk_partial =
        partial + ((std::size_t(row) * gridDim.x + g) * gridDim.y + chunk) * queries * (kD + 2);
    for (int e = threadIdx.x; e < queries * kD; e += blockDim.x) {
        const int q = e / kD, d = e % kD;
        const int w = q / kWarpRows * 2, r = q % kWarpRows;
        const float top = fmaxf(red.m[w][r], red.m[w + 1][r]);
        float value = 0.0F, sum = 0.0F;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            if (red.m[w + half][r] == -INFINITY) { continue; }
            const float weight = exp2_approx(red.m[w + half][r] - top);
            value              = fmaf(weight, red.o[w + half][r][d], value);
            sum                = fmaf(weight, red.l[w + half][r], sum);
        }
        float* dst = chunk_partial + std::size_t(q) * (kD + 2);
        if (d == 0) {
            dst[0] = top;
            dst[1] = sum;
        }
        dst[2 + d] = value;
    }
}

// Grid (Hkv, q, rows), a thread per dimension: the chunks' partials of one query. A chunk whose
// keys the query does not see has the sum 0.
__global__ void __launch_bounds__(kD)
    sliding_block_attention_merge_kernel(const float* __restrict__ partial, int chunks,
                                         int query_heads, int block,
                                         const int* __restrict__ frontiers, int window,
                                         __nv_bfloat16* __restrict__ out) {
    __shared__ float m_s[kChunks], l_s[kChunks];
    const int g = blockIdx.x, q = blockIdx.y, row = blockIdx.z, d = threadIdx.x;
    pdl_enter();
    const RowKeys keys = row_keys(frontiers[row], window, block, chunks);
    const int used     = min(chunks, (keys.total + keys.length - 1) / keys.length);
    const int queries  = block * kGroup;
    const float* first =
        partial + ((std::size_t(row) * gridDim.x + g) * chunks * queries + q) * (kD + 2);
    const std::size_t step = std::size_t(queries) * (kD + 2);
    if (d < used) {
        m_s[d] = first[d * step];
        l_s[d] = first[d * step + 1];
    }
    __syncthreads();
    float M = -INFINITY;
    for (int c = 0; c < used; ++c) {
        if (l_s[c] > 0.0F) M = fmaxf(M, m_s[c]);
    }
    float L = 0.0F, A = 0.0F;
#pragma unroll 8
    for (int c = 0; c < used; ++c) {
        const float value = first[c * step + 2 + d];
        const float f     = l_s[c] > 0.0F ? exp2_approx(m_s[c] - M) : 0.0F;
        L                 = fmaf(l_s[c], f, L);
        A                 = fmaf(value, f, A);
    }
    const int b = row * block + q / kGroup, h = g * kGroup + q % kGroup;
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
    constexpr int kBytes = sizeof(BlockTiles);
    static FuncAttrPerDevice attribute;
    attribute.ensure(sliding_block_attention_chunk_kernel,
                     cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
    const int warps = 2 * ((block + kWarpColumns - 1) / kWarpColumns);
    launch_maybe_dependent(true, dim3{unsigned(kv_heads), unsigned(kChunks), unsigned(batch)},
                           dim3(unsigned(warps * tile::kWarp)), kBytes, stream,
                           sliding_block_attention_chunk_kernel,
                           static_cast<const __nv_bfloat16*>(qkv), rows, query_heads, kv_heads,
                           block, rings, lanes, frontiers, window, scale, partial);
    launch_maybe_dependent(
        true, dim3{unsigned(kv_heads), unsigned(block * kGroup), unsigned(batch)}, dim3(kD), 0,
        stream, sliding_block_attention_merge_kernel, partial, kChunks, query_heads, block,
        frontiers, window, static_cast<__nv_bfloat16*>(out));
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
