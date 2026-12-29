// Implements: include/ninfer/ops/moe_sigmoid_route.h
// One cluster of blocks per column: each warp of the cluster evaluates the logits of a
// strided set of experts (lane-strided FP32 dot, then a butterfly sum) and writes score and key
// into the shared memory of the cluster's first block, which then selects the k largest keys
// (lower id on an exact tie: one pass by place in that order, or k block-wide arg-max rounds when
// the experts outnumber the threads) and the weights. A logit's reduction order
// depends only on H, so every device of one architecture gives the same bits for the same column.
#include "ops/moe_sigmoid_route/launch.h"
#include "ops/moe_sigmoid_route/router_value.cuh"
#include "ops/moe_sigmoid_route/wide.h"

#include "core/device.h"
#include "ops/common/pdl_launch.cuh" // CUDA_CHECK
#include "ninfer/ops/moe_sigmoid_route.h"
#include "ops/common/warp.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

namespace cg = cooperative_groups;

// Columns of a narrow call get a cluster of 8 blocks of 16 warps each (the decode route below
// where one warp per expert covers the experts); from kClusterMaxColumns
// columns on, one block of 8 warps per column, and from kTileMinColumns on a block per
// kTileColumns columns (moe_sigmoid_route_tile_kernel) where the tile fits, elsewhere the wide
// route of wide.cu from kMoeSigmoidRouteWideMinColumns where it admits the operands (same bits
// everywhere).
constexpr int kClusterMaxColumns = 64;

// (key, id) order of the selection: larger key first, lower id on an exact tie. id < 0 = empty.
__device__ __forceinline__ bool better(float key, int id, float best_key, int best_id) {
    if (id < 0) { return false; }
    if (best_id < 0) { return true; }
    return key > best_key || (key == best_key && id < best_id);
}

// k block-wide arg-max rounds (larger key first, lower id on an exact tie) into chosen, for
// geometries with more experts than threads.
template <int kWarps>
__device__ void select_rounds(const float* key, int experts, int top_k, int* chosen,
                              float* best_key_of, int* best_id_of) {
    constexpr int kThreads = kWarps * 32;
    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    for (int j = 0; j < top_k; ++j) {
        float best_key = 0.0F;
        int best_id    = -1;
        for (int e = static_cast<int>(threadIdx.x); e < experts; e += kThreads) {
            bool taken = false;
            for (int i = 0; i < j; ++i) { taken = taken || chosen[i] == e; }
            if (!taken && better(key[e], e, best_key, best_id)) {
                best_key = key[e];
                best_id  = e;
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_key = __shfl_xor_sync(kFullWarpMask, best_key, offset);
            const int other_id    = __shfl_xor_sync(kFullWarpMask, best_id, offset);
            if (better(other_key, other_id, best_key, best_id)) {
                best_key = other_key;
                best_id  = other_id;
            }
        }
        if (lane == 0) {
            best_key_of[warp] = best_key;
            best_id_of[warp]  = best_id;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float k_best = 0.0F;
            int id_best  = -1;
            for (int w = 0; w < kWarps; ++w) {
                if (better(best_key_of[w], best_id_of[w], k_best, id_best)) {
                    k_best  = best_key_of[w];
                    id_best = best_id_of[w];
                }
            }
            chosen[j] = id_best;
        }
        __syncthreads();
    }
}

template <int kCluster, int kWarps, class Router>
__global__ void __cluster_dims__(kCluster, 1, 1) __launch_bounds__(kWarps * 32)
    moe_sigmoid_route_kernel(const __nv_bfloat16* __restrict__ x, const Router* __restrict__ router,
                             const float* __restrict__ bias, std::int32_t hidden,
                             std::int32_t experts, std::int32_t top_k, float route_scale,
                             std::int32_t* __restrict__ ids, float* __restrict__ weights,
                             const std::int32_t* __restrict__ valid_columns,
                             std::int32_t lane_width) {
    pdl_enter();
    extern __shared__ float shared[];
    float* score = shared;           // [E]
    float* key   = shared + experts; // [E]
    __shared__ float best_key_of[kWarps];
    __shared__ int best_id_of[kWarps];
    __shared__ int chosen[kMoeSigmoidRouteMaxTopK];

    constexpr int kThreads    = kWarps * 32;
    cg::cluster_group cluster = cg::this_cluster();
    const int rank            = static_cast<int>(cluster.block_rank());
    const int column          = static_cast<int>(blockIdx.x) / kCluster;
    const int warp            = static_cast<int>(threadIdx.x) >> 5;
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    std::int32_t* out_ids     = ids + static_cast<std::int64_t>(column) * top_k;
    float* out_weights        = weights + static_cast<std::int64_t>(column) * top_k;

    if (valid_columns != nullptr && column % lane_width >= valid_columns[column / lane_width]) {
        if (rank != 0) { return; }
        for (int j = static_cast<int>(threadIdx.x); j < top_k; j += kThreads) {
            out_ids[j]     = -1;
            out_weights[j] = 0.0F;
        }
        return;
    }

    cluster.sync(); // every block of the cluster runs before its shared memory is written
    float* leader_score    = cluster.map_shared_rank(score, 0);
    float* leader_key      = cluster.map_shared_rank(key, 0);
    const __nv_bfloat16* u = x + static_cast<std::int64_t>(column) * hidden;
    for (int e = rank * kWarps + warp; e < experts; e += kCluster * kWarps) {
        const Router* row = router + static_cast<std::int64_t>(e) * hidden;
        float sum         = 0.0F;
        for (int h = lane; h < hidden; h += 32) {
            sum = fmaf(router_value(row[h]), __bfloat162float(u[h]), sum);
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            const float s   = 1.0F / (1.0F + expf(-sum));
            leader_score[e] = s;
            leader_key[e]   = s + bias[e];
        }
    }
    cluster.sync();
    if (rank != 0) { return; }

    if (experts <= kThreads) {
        // One pass: an expert's place in the order (key, id) is the count of experts before it;
        // the order is total, so the places are distinct and the first k are the k rounds' picks.
        const int e = static_cast<int>(threadIdx.x);
        if (e < experts) {
            const float mine = key[e];
            int place        = 0;
#pragma unroll 4
            for (int f = 0; f < experts; ++f) { place += better(key[f], f, mine, e) ? 1 : 0; }
            if (place < top_k) { chosen[place] = e; }
        }
        __syncthreads();
    } else {
        select_rounds<kWarps>(key, experts, top_k, chosen, best_key_of, best_id_of);
    }

    if (threadIdx.x == 0) {
        float total = 0.0F;
        for (int j = 0; j < top_k; ++j) { total += score[chosen[j]]; }
        const float denominator = total + 1e-20F;
        for (int j = 0; j < top_k; ++j) {
            out_ids[j]     = chosen[j];
            out_weights[j] = score[chosen[j]] / denominator * route_scale;
        }
    }
}

// Decode route of the cluster kernel (one expert per warp: E <= kCluster * kWarps, and
// H <= 32 * kDecodeLane): warp w of block b evaluates expert b * kWarps + w with its router row in
// registers, loaded before the wait for the previous kernel (lane l holds h = l + 32 i, the
// order of its chain), and the column staged in shared memory after the wait. The selection
// counts each expert's place with kPlaceSplit threads. Same chains, butterfly, keys, selection
// and weights as moe_sigmoid_route_kernel: the same bits.
constexpr int kDecodeLane = 72;
// Up to this many columns: past it the clusters (one SM each, the whole register file) no longer
// fit beside the kernel before them, and the cluster kernel is faster (measured at 8).
constexpr int kDecodeMaxColumns = 4;
static_assert(kDecodeMaxColumns == kMoeSigmoidRouteWorkspaceMaxColumns,
              "the public workspace width must name the spread routes' columns");
constexpr int kPlaceSplit = 4;

__device__ __forceinline__ void cluster_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
}

// A full cluster barrier: the stores to peers' shared memory before it are visible after it.
__device__ __forceinline__ void cluster_barrier() {
    asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;" ::: "memory");
}

std::size_t decode_column_offset(std::int32_t experts) {
    return (2 * static_cast<std::size_t>(experts) * sizeof(float) + 15) / 16 * 16;
}

template <int kCluster, int kWarps, class Router>
__global__ void __cluster_dims__(kCluster, 1, 1) __launch_bounds__(kWarps * 32)
    moe_sigmoid_route_decode_kernel(const __nv_bfloat16* __restrict__ x,
                                    const Router* __restrict__ router,
                                    const float* __restrict__ bias, std::int32_t hidden,
                                    std::int32_t experts, std::int32_t top_k, float route_scale,
                                    std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                    const std::int32_t* __restrict__ valid_columns,
                                    std::int32_t lane_width, std::uint32_t column_offset) {
    extern __shared__ __align__(16) unsigned char decode_shared[];
    float* score = reinterpret_cast<float*>(decode_shared);                         // [E]
    float* key   = score + experts;                                                 // [E]
    auto* s_u    = reinterpret_cast<__nv_bfloat16*>(decode_shared + column_offset); // [H]
    __shared__ int chosen[kMoeSigmoidRouteMaxTopK];

    cluster_arrive_relaxed(); // waited for before the first store to the leader
    constexpr int kThreads    = kWarps * 32;
    cg::cluster_group cluster = cg::this_cluster();
    const int rank            = static_cast<int>(cluster.block_rank());
    const int column          = static_cast<int>(blockIdx.x) / kCluster;
    const int warp            = static_cast<int>(threadIdx.x) >> 5;
    const int lane            = static_cast<int>(threadIdx.x) & 31;
    const int e               = rank * kWarps + warp;
    float w[kDecodeLane];
    const Router* row = router + static_cast<std::int64_t>(e) * hidden;
#pragma unroll
    for (int i = 0; i < kDecodeLane; ++i) {
        const int h = lane + 32 * i;
        w[i]        = e < experts && h < hidden ? router_value(__ldg(row + h)) : 0.0F;
    }

    pdl_enter();
    std::int32_t* out_ids = ids + static_cast<std::int64_t>(column) * top_k;
    float* out_weights    = weights + static_cast<std::int64_t>(column) * top_k;
    if (valid_columns != nullptr && column % lane_width >= valid_columns[column / lane_width]) {
        cluster_wait();
        if (rank != 0) { return; }
        for (int j = static_cast<int>(threadIdx.x); j < top_k; j += kThreads) {
            out_ids[j]     = -1;
            out_weights[j] = 0.0F;
        }
        return;
    }
    const __nv_bfloat16* u = x + static_cast<std::int64_t>(column) * hidden;
    if (hidden % 8 == 0) {
        // 16-byte copies (x is 16-byte aligned and every column starts on a multiple of 8).
        const auto* src = reinterpret_cast<const uint4*>(u);
        auto* dst       = reinterpret_cast<uint4*>(s_u);
        for (int i = static_cast<int>(threadIdx.x); i < hidden / 8; i += kThreads) {
            dst[i] = src[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kThreads) { s_u[i] = u[i]; }
    }
    __syncthreads();
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < kDecodeLane; ++i) {
        const int h = lane + 32 * i;
        if (h < hidden) { sum = fmaf(w[i], __bfloat162float(s_u[h]), sum); }
    }
    sum = warp_sum(sum);
    cluster_wait(); // every block of the cluster runs: the leader's shared memory may be written
    if (lane == 0 && e < experts) {
        const float sc                       = 1.0F / (1.0F + expf(-sum));
        cluster.map_shared_rank(score, 0)[e] = sc;
        cluster.map_shared_rank(key, 0)[e]   = sc + bias[e];
    }
    cluster_barrier();
    if (rank != 0) { return; }

    // An expert's place in the (key, id) order: the experts before it, counted by kPlaceSplit
    // threads; the first k places are the k largest keys.
    {
        const int t    = static_cast<int>(threadIdx.x);
        const int mine = t / kPlaceSplit;
        const int part = t % kPlaceSplit;
        int place      = 0;
        if (mine < experts) {
            const float k_mine = key[mine];
            for (int f = part; f < experts; f += kPlaceSplit) {
                place += better(key[f], f, k_mine, mine) ? 1 : 0;
            }
        }
#pragma unroll
        for (int offset = kPlaceSplit / 2; offset > 0; offset >>= 1) {
            place += __shfl_xor_sync(kFullWarpMask, place, offset);
        }
        if (mine < experts && part == 0 && place < top_k) { chosen[place] = mine; }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float total = 0.0F;
        for (int j = 0; j < top_k; ++j) { total += score[chosen[j]]; }
        const float denominator = total + 1e-20F;
        for (int j = 0; j < top_k; ++j) {
            out_ids[j]     = chosen[j];
            out_weights[j] = score[chosen[j]] / denominator * route_scale;
        }
    }
}

// Decode route for many experts with a workspace (columns <= kDecodeMaxColumns,
// kDecodeCluster * kDecodeWarps < E <= 32 * kSpreadSelect, H <= 32 * kSpreadLane, e.g. Mistral 5
// Nano's 512 x 3072, a router that a cluster's SMs cannot read fast enough): two kernels.
// moe_sigmoid_route_spread_kernel: block e, one warp, evaluates expert e over every column, its
// router row in registers loaded before the wait for the previous kernel (lane l holds
// h = l + 32 i, the order of its chain), and stores score and key in the workspace.
// moe_sigmoid_route_select_kernel: one warp per column selects the k by k warp-wide arg-max rounds
// over the (key, id) order. Same chains, butterfly, keys, selection and weights as
// moe_sigmoid_route_kernel: the same bits.
//
// The kernels of another stream may be running. A spread block fits beside theirs in an SM: 1/16 of
// its registers and no shared memory.
constexpr int kSpreadLane   = 96;
constexpr int kSpreadBlocks = 16; // blocks an SM holds: at most 128 registers a thread
constexpr int kSpreadSelect = 16; // experts per lane of the selecting warp: E <= 512

template <class Router>
__global__ void __launch_bounds__(32, kSpreadBlocks)
    moe_sigmoid_route_spread_kernel(const __nv_bfloat16* __restrict__ x,
                                    const Router* __restrict__ router,
                                    const float* __restrict__ bias, std::int32_t hidden,
                                    std::int32_t experts, std::int32_t columns,
                                    float* __restrict__ workspace) {
    const int lane = static_cast<int>(threadIdx.x);
    const int e    = static_cast<int>(blockIdx.x);
    float w[kSpreadLane];
    const Router* row = router + static_cast<std::int64_t>(e) * hidden;
#pragma unroll
    for (int i = 0; i < kSpreadLane; ++i) {
        const int h = lane + 32 * i;
        w[i]        = h < hidden ? router_value(__ldg(row + h)) : 0.0F;
    }

    pdl_enter();
    for (int c = 0; c < columns; ++c) {
        const __nv_bfloat16* u = x + static_cast<std::int64_t>(c) * hidden;
        float sum              = 0.0F;
#pragma unroll
        for (int i = 0; i < kSpreadLane; ++i) {
            const int h = lane + 32 * i;
            if (h < hidden) { sum = fmaf(w[i], __bfloat162float(u[h]), sum); }
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            const float sc   = 1.0F / (1.0F + expf(-sum));
            float* out       = workspace + static_cast<std::int64_t>(c) * 2 * experts;
            out[e]           = sc;
            out[experts + e] = sc + bias[e];
        }
    }
}

__global__ void __launch_bounds__(32)
    moe_sigmoid_route_select_kernel(const float* __restrict__ workspace, std::int32_t experts,
                                    std::int32_t top_k, float route_scale,
                                    std::int32_t* __restrict__ ids, float* __restrict__ weights,
                                    const std::int32_t* __restrict__ valid_columns,
                                    std::int32_t lane_width) {
    __shared__ int chosen[kMoeSigmoidRouteMaxTopK];
    pdl_enter();
    const int lane        = static_cast<int>(threadIdx.x);
    const int column      = static_cast<int>(blockIdx.x);
    std::int32_t* out_ids = ids + static_cast<std::int64_t>(column) * top_k;
    float* out_weights    = weights + static_cast<std::int64_t>(column) * top_k;
    if (valid_columns != nullptr && column % lane_width >= valid_columns[column / lane_width]) {
        for (int j = lane; j < top_k; j += 32) {
            out_ids[j]     = -1;
            out_weights[j] = 0.0F;
        }
        return;
    }
    const float* score = workspace + static_cast<std::int64_t>(column) * 2 * experts;
    const float* key   = score + experts;
    // k rounds: each lane keeps the best of its untaken experts (lane + 32 i); the butterfly gives
    // every lane the round's best (the order is total over distinct ids), whose lane drops it.
    float mine[kSpreadSelect];
#pragma unroll
    for (int i = 0; i < kSpreadSelect; ++i) {
        const int f = lane + 32 * i;
        mine[i]     = f < experts ? key[f] : 0.0F;
    }
    unsigned taken   = 0U;
    const auto local = [&](float& best_key, int& best_id) {
        best_key = 0.0F;
        best_id  = -1;
#pragma unroll
        for (int i = 0; i < kSpreadSelect; ++i) {
            const int f = lane + 32 * i;
            if (f < experts && ((taken >> i) & 1U) == 0U && better(mine[i], f, best_key, best_id)) {
                best_key = mine[i];
                best_id  = f;
            }
        }
    };
    float lane_key = 0.0F;
    int lane_id    = -1;
    local(lane_key, lane_id);
    for (int j = 0; j < top_k; ++j) {
        float best_key = lane_key;
        int best_id    = lane_id;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_key = __shfl_xor_sync(kFullWarpMask, best_key, offset);
            const int other_id    = __shfl_xor_sync(kFullWarpMask, best_id, offset);
            if (better(other_key, other_id, best_key, best_id)) {
                best_key = other_key;
                best_id  = other_id;
            }
        }
        if (lane == 0) { chosen[j] = best_id; }
        if (best_id == lane_id) {
            taken |= 1U << ((best_id - lane) / 32);
            local(lane_key, lane_id);
        }
    }
    __syncwarp();
    if (lane == 0) {
        float total = 0.0F;
        for (int j = 0; j < top_k; ++j) { total += score[chosen[j]]; }
        const float denominator = total + 1e-20F;
        for (int j = 0; j < top_k; ++j) {
            out_ids[j]     = chosen[j];
            out_weights[j] = score[chosen[j]] / denominator * route_scale;
        }
    }
}

// Wide calls: one block per kTileColumns columns. Warp w evaluates experts kTileExperts at a time
// for all the block's columns, the columns' inputs staged in shared memory: a router row is read
// once per block instead of once per column, and every logit keeps the narrow kernel's lane
// chains (lane l sums h = l, l + 32, ... in order) and butterfly sum, so the same bits. Each
// column then selects by place in the (key, id) order.
constexpr int kTileColumns = 8;
// Below this a block per column is faster: the tile's time is a block's latency, not its reads.
constexpr int kTileMinColumns = 128;
constexpr int kTileExperts    = 4;
constexpr int kTileWarps      = 16;
constexpr int kTileSteps      = 8; // h steps of 32 whose router loads are issued together
constexpr int kTileThreads    = kTileWarps * 32;
// Dynamic shared memory of the tile kernel without opting in (its static part is ~2 KiB).
constexpr std::size_t kTileMaxSharedBytes = 46 * 1024;

std::size_t tile_input_bytes(std::int32_t hidden) {
    return (static_cast<std::size_t>(kTileColumns) * hidden * 2 + 15) / 16 * 16;
}

std::size_t tile_shared_bytes(std::int32_t hidden, std::int32_t experts) {
    return tile_input_bytes(hidden) + 2 * static_cast<std::size_t>(kTileColumns) * experts * 4;
}

template <class Router>
__global__ void __launch_bounds__(kTileThreads)
    moe_sigmoid_route_tile_kernel(const __nv_bfloat16* __restrict__ x,
                                  const Router* __restrict__ router, const float* __restrict__ bias,
                                  std::int32_t hidden, std::int32_t experts, std::int32_t top_k,
                                  float route_scale, std::int32_t* __restrict__ ids,
                                  float* __restrict__ weights,
                                  const std::int32_t* __restrict__ valid_columns,
                                  std::int32_t lane_width, std::int32_t columns,
                                  std::uint32_t input_bytes) {
    extern __shared__ __align__(16) unsigned char tile_shared[];
    auto* s_u      = reinterpret_cast<__nv_bfloat16*>(tile_shared);       // [kTileColumns][H]
    float* s_score = reinterpret_cast<float*>(tile_shared + input_bytes); // [kTileColumns][E]
    float* s_key   = s_score + kTileColumns * experts;                    // [kTileColumns][E]
    __shared__ int chosen[kTileColumns][kMoeSigmoidRouteMaxTopK];
    __shared__ bool live[kTileColumns];

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0   = static_cast<int>(blockIdx.x) * kTileColumns;
    const int n    = min(kTileColumns, columns - c0);
    if (threadIdx.x < kTileColumns) {
        const int t = c0 + static_cast<int>(threadIdx.x);
        live[threadIdx.x] =
            static_cast<int>(threadIdx.x) < n &&
            (valid_columns == nullptr || t % lane_width < valid_columns[t / lane_width]);
    }
    const __nv_bfloat16 zero = __float2bfloat16_rn(0.0F);
    const __nv_bfloat16* xs  = x + static_cast<std::int64_t>(c0) * hidden;
    if (hidden % 8 == 0) {
        // 16-byte copies (x is 16-byte aligned and every column starts on a multiple of 8).
        const int vectors = kTileColumns * hidden / 8, live_vectors = n * hidden / 8;
        auto* dst       = reinterpret_cast<uint4*>(s_u);
        const auto* src = reinterpret_cast<const uint4*>(xs);
        for (int i = static_cast<int>(threadIdx.x); i < vectors; i += kTileThreads) {
            dst[i] = i < live_vectors ? src[i] : make_uint4(0U, 0U, 0U, 0U);
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < kTileColumns * hidden; i += kTileThreads) {
            s_u[i] = i < n * hidden ? xs[i] : zero;
        }
    }
    __syncthreads();

    for (int e0 = warp * kTileExperts; e0 < experts; e0 += kTileWarps * kTileExperts) {
        float acc[kTileExperts][kTileColumns];
#pragma unroll
        for (int j = 0; j < kTileExperts; ++j) {
#pragma unroll
            for (int c = 0; c < kTileColumns; ++c) { acc[j][c] = 0.0F; }
        }
        const auto step = [&](int h, const float (&w)[kTileExperts]) {
#pragma unroll
            for (int c = 0; c < kTileColumns; ++c) {
                const float a = __bfloat162float(s_u[c * hidden + h]);
#pragma unroll
                for (int j = 0; j < kTileExperts; ++j) { acc[j][c] = fmaf(w[j], a, acc[j][c]); }
            }
        };
        const auto load = [&](int h, float (&w)[kTileExperts]) {
#pragma unroll
            for (int j = 0; j < kTileExperts; ++j) {
                w[j] = e0 + j < experts
                           ? router_value(router[static_cast<std::int64_t>(e0 + j) * hidden + h])
                           : 0.0F;
            }
        };
        int h = lane;
        for (; h + 32 * (kTileSteps - 1) < hidden; h += 32 * kTileSteps) {
            float w[kTileSteps][kTileExperts];
#pragma unroll
            for (int i = 0; i < kTileSteps; ++i) { load(h + 32 * i, w[i]); }
#pragma unroll
            for (int i = 0; i < kTileSteps; ++i) { step(h + 32 * i, w[i]); }
        }
        for (; h < hidden; h += 32) {
            float w[kTileExperts];
            load(h, w);
            step(h, w);
        }
#pragma unroll
        for (int j = 0; j < kTileExperts; ++j) {
#pragma unroll
            for (int c = 0; c < kTileColumns; ++c) {
                const float sum = warp_sum(acc[j][c]);
                if (lane == 0 && e0 + j < experts) {
                    const float s                 = 1.0F / (1.0F + expf(-sum));
                    s_score[c * experts + e0 + j] = s;
                    s_key[c * experts + e0 + j]   = s + bias[e0 + j];
                }
            }
        }
    }
    __syncthreads();

    for (int i = static_cast<int>(threadIdx.x); i < n * experts; i += kTileThreads) {
        const int c = i / experts, e = i - c * experts;
        if (!live[c]) { continue; }
        const float* key = s_key + c * experts;
        const float mine = key[e];
        int place        = 0;
#pragma unroll 4
        for (int f = 0; f < experts; ++f) { place += better(key[f], f, mine, e) ? 1 : 0; }
        if (place < top_k) { chosen[c][place] = e; }
    }
    __syncthreads();

    if (static_cast<int>(threadIdx.x) < n) {
        const int c           = static_cast<int>(threadIdx.x);
        std::int32_t* out_ids = ids + static_cast<std::int64_t>(c0 + c) * top_k;
        float* out_weights    = weights + static_cast<std::int64_t>(c0 + c) * top_k;
        const float* score    = s_score + c * experts;
        if (!live[c]) {
            for (int j = 0; j < top_k; ++j) {
                out_ids[j]     = -1;
                out_weights[j] = 0.0F;
            }
            return;
        }
        float total = 0.0F;
        for (int j = 0; j < top_k; ++j) { total += score[chosen[c][j]]; }
        const float denominator = total + 1e-20F;
        for (int j = 0; j < top_k; ++j) {
            out_ids[j]     = chosen[c][j];
            out_weights[j] = score[chosen[c][j]] / denominator * route_scale;
        }
    }
}

template <class Router>
void launch_route(const Tensor& x, const Tensor& router, const Tensor& bias, std::int32_t top_k,
                  float route_scale, Tensor& ids, Tensor& weights, const Tensor* valid_columns,
                  const Tensor* workspace, cudaStream_t stream) {
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::int32_t experts = router.ne[1];
    const std::int32_t lane_width =
        valid_columns != nullptr ? columns / valid_columns->ne[0] : columns;
    const std::size_t shared_bytes = 2 * static_cast<std::size_t>(experts) * sizeof(float);
    const auto* valid =
        valid_columns != nullptr ? static_cast<const std::int32_t*>(valid_columns->data) : nullptr;
    const auto launch = [&](auto kernel, int cluster, int warps) {
        launch_maybe_dependent(
            columns <= kDependentLaunchMaxTokens, dim3(static_cast<unsigned>(columns * cluster)),
            dim3(static_cast<unsigned>(warps * 32)), shared_bytes, stream, kernel,
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const Router*>(router.data),
            static_cast<const float*>(bias.data), hidden, experts, top_k, route_scale,
            static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data), valid,
            lane_width);
    };
    const std::size_t tile_bytes = tile_shared_bytes(hidden, experts);
    constexpr int kDecodeCluster = 8, kDecodeWarps = 16;
    if (columns <= kDecodeMaxColumns && experts <= kDecodeCluster * kDecodeWarps &&
        experts * kPlaceSplit <= kDecodeWarps * 32 && hidden <= 32 * kDecodeLane) {
        const std::size_t offset = decode_column_offset(experts);
        launch_maybe_dependent(
            columns <= kDependentLaunchMaxTokens,
            dim3(static_cast<unsigned>(columns * kDecodeCluster)), dim3(kDecodeWarps * 32),
            offset + static_cast<std::size_t>(hidden) * 2, stream,
            moe_sigmoid_route_decode_kernel<kDecodeCluster, kDecodeWarps, Router>,
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const Router*>(router.data),
            static_cast<const float*>(bias.data), hidden, experts, top_k, route_scale,
            static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data), valid,
            lane_width, static_cast<std::uint32_t>(offset));
    } else if (workspace != nullptr && columns <= kDecodeMaxColumns &&
               experts <= 32 * kSpreadSelect && hidden <= 32 * kSpreadLane) {
        auto* ws = static_cast<float*>(workspace->data);
        launch_maybe_dependent(true, dim3(static_cast<unsigned>(experts)), dim3(32), 0, stream,
                               moe_sigmoid_route_spread_kernel<Router>,
                               static_cast<const __nv_bfloat16*>(x.data),
                               static_cast<const Router*>(router.data),
                               static_cast<const float*>(bias.data), hidden, experts, columns, ws);
        launch_maybe_dependent(true, dim3(static_cast<unsigned>(columns)), dim3(32), 0, stream,
                               moe_sigmoid_route_select_kernel, static_cast<const float*>(ws),
                               experts, top_k, route_scale, static_cast<std::int32_t*>(ids.data),
                               static_cast<float*>(weights.data), valid, lane_width);
    } else if (columns < kClusterMaxColumns) {
        launch(moe_sigmoid_route_kernel<8, 16, Router>, 8, 16);
    } else if (columns >= kTileMinColumns && experts <= kTileThreads &&
               tile_bytes <= kTileMaxSharedBytes) {
        const auto blocks = static_cast<unsigned>((columns + kTileColumns - 1) / kTileColumns);
        moe_sigmoid_route_tile_kernel<Router><<<blocks, kTileThreads, tile_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const Router*>(router.data),
            static_cast<const float*>(bias.data), hidden, experts, top_k, route_scale,
            static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data), valid,
            lane_width, columns, static_cast<std::uint32_t>(tile_input_bytes(hidden)));
    } else if (columns >= kMoeSigmoidRouteWideMinColumns &&
               moe_sigmoid_route_wide_admits(x, router, top_k)) {
        moe_sigmoid_route_wide_launch(x, router, bias, top_k, route_scale, ids, weights, valid,
                                      lane_width, stream);
    } else {
        launch(moe_sigmoid_route_kernel<1, 8, Router>, 1, 8);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void moe_sigmoid_route_launch(const Tensor& x, const Tensor& router, const Tensor& bias,
                              std::int32_t top_k, float route_scale, Tensor& ids, Tensor& weights,
                              const Tensor* valid_columns, const Tensor* workspace,
                              cudaStream_t stream) {
    const auto launch =
        router.dtype == DType::BF16 ? launch_route<__nv_bfloat16> : launch_route<float>;
    launch(x, router, bias, top_k, route_scale, ids, weights, valid_columns, workspace, stream);
}

} // namespace ninfer::ops::detail
