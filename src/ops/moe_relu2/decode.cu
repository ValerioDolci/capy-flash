// Implements: include/ninfer/ops/moe_relu2.h (calls of at most kMoeSlotsMaxTokens tokens, and
// the passes of wider calls with few columns per expert)
// The structure of moe_slots (src/ops/moe_slots/kernels.cu: the compacted persistent kernels,
// derived from qf_moe.cu of SSHdotCodes, Apache-2.0) on the A16 relu² arithmetic of
// mxfp4_device.cuh. Persistent grids loop over (expert, row tile) items, each expert's weights
// read once for all the columns of the item, which are the n8 columns of the mma.m16n8k16
// products (rank r in column r); the weights of a CTA's next item are loaded while the current
// one is computed.
//   decode (relu2_decode_launch): every CTA builds the call's list of distinct experts in the
//     source (first position order) from the routed ids; an item's columns are the tokens routed
//     to its expert, each at its first position of the expert.
//     up   : items (expert, 64 rows of W1), a warp per 16 rows over the whole of H (one chain);
//            h = BF16(relu(16 tanh(a / 16))^2). Waits for the previous kernel first, clears the
//            arrival counters, then lets the down kernel launch.
//     down : items (expert, 16 rows of W2), four warps of four two-chunk chains each; the sixteen
//            chains are summed in order into o (FP32, workspace). The ids are read and the first
//            item's weights loaded before the wait for h. The last item of a row tile to arrive
//            sums each token's positions in top-k order and writes the output.
//   groups (relu2_group_launch): the items of the plan's column groups (at most 8 columns of one
//     expert), the same up and down, h and o of every column; the merge (wide.cu) follows.
// Per (row, column) the chains are those of the tile kernels (wide.cu): the same h and o, the same
// bits in every call.
#include "ops/moe_relu2/launch.h"
#include "ops/moe_relu2/mxfp4_device.cuh"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using relu2::chunk_product;
using relu2::relu2_bf16;

constexpr int kThreads    = 128;
constexpr int kMaxColumns = kRelu2DecodeTokens * kRelu2MaxTopK;
constexpr int kUpRows     = kThreads / 32 * 16;
constexpr int kUpTiles    = kRelu2Intermediate / kUpRows;
constexpr int kUpChunks   = kRelu2Hidden / 128;
constexpr int kDownTiles  = kRelu2Hidden / kRelu2DownRows;
constexpr int kSegments   = kRelu2Intermediate / 256;        // two-chunk chains of a down row
constexpr int kWarpChunks = 2 * kSegments / (kThreads / 32); // chunks of a warp's chains
// Columns of one item of the group kernels (one n8 tile of the products).
constexpr int kGroup = 8;

__device__ __forceinline__ uint4 load_stream(const std::uint8_t* p) {
    return __ldcs(reinterpret_cast<const uint4*>(p));
}

// The call's columns c = t * top_k + j in the source: index[c] (or -1), first[c] = the token's
// first column of the same expert, list[u] = the first column of the u-th distinct expert.
struct Columns {
    int index[kMaxColumns];
    int first[kMaxColumns];
    int list[kMaxColumns];
    unsigned char head[kMaxColumns];
    int count;
    // The current item's tokens: rank r < tokens is token token[r], its column first_of[r].
    int token[kRelu2DecodeTokens];
    int first_of[kRelu2DecodeTokens];
    int tokens;
};

// Fills `s` (index read by the caller) and returns U. Ends with a barrier.
__device__ int distinct_experts(Columns& s, int n, int top_k) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int c = tid; c < n; c += kThreads) {
        const int index = s.index[c], row = c - c % top_k;
        int first = c;
        for (int k = row; k < c; ++k) {
            if (s.index[k] == index) {
                first = k;
                break;
            }
        }
        s.first[c] = first;
        bool head  = index >= 0 && first == c;
        for (int k = 0; k < row && head; ++k) { head = s.index[k] != index; }
        s.head[c] = head ? 1 : 0;
    }
    __syncthreads();
    if (tid < 32) {
        int running = 0;
        for (int base = 0; base < n; base += 32) {
            const int c           = base + tid;
            const bool head       = c < n && s.head[c] != 0;
            const unsigned ballot = __ballot_sync(0xffffffffU, head);
            if (head) { s.list[running + __popc(ballot & ((1U << tid) - 1U))] = c; }
            running += __popc(ballot);
        }
        if (tid == 0) { s.count = running; }
    }
    __syncthreads();
    return s.count;
}

// The tokens of distinct expert u (warp 0), then a barrier.
__device__ void item_tokens(Columns& s, int u, int tokens, int top_k) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        const int index = s.index[s.list[u]];
        int first       = -1;
        if (tid < tokens) {
            for (int j = 0; j < top_k; ++j) {
                if (s.index[tid * top_k + j] == index) {
                    first = tid * top_k + j;
                    break;
                }
            }
        }
        const unsigned ballot = __ballot_sync(0xffffffffU, first >= 0);
        if (first >= 0) {
            const int rank   = __popc(ballot & ((1U << tid) - 1U));
            s.token[rank]    = tid;
            s.first_of[rank] = first;
        }
        if (tid == 0) { s.tokens = __popc(ballot); }
    }
    __syncthreads();
}

__device__ __forceinline__ void load_columns(Columns& s, const Relu2Source& source,
                                             const std::int32_t* ids, int n) {
    for (int c = static_cast<int>(threadIdx.x); c < n; c += kThreads) {
        s.index[c] = source.index_of(ids[c]);
    }
    __syncthreads();
}

// Lane (g, q)'s weights of one item's rows g and g + 8 of a warp: kChunks code vectors per row
// (chunks first + i) and their scale words.
template <int kChunks>
struct RowPair {
    uint4 lo[kChunks], hi[kChunks];
    std::uint32_t slo[kChunks], shi[kChunks];

    __device__ __forceinline__ void load(const std::uint8_t* codes, const std::uint8_t* scales,
                                         int code_row, int scale_row, int first, int i) {
        const int chunk = first + i;
        lo[i]           = load_stream(codes + 64 * chunk);
        hi[i]           = load_stream(codes + 8 * code_row + 64 * chunk);
        slo[i]          = __ldg(scales + 4 * chunk);
        shi[i]          = __ldg(scales + 8 * scale_row + 4 * chunk);
    }
};

__global__ void __launch_bounds__(kThreads)
    relu2_decode_up_kernel(Relu2Source source, const std::uint16_t* __restrict__ x,
                           const std::int32_t* __restrict__ ids, int tokens, int top_k,
                           std::uint16_t* __restrict__ hidden, std::uint32_t* __restrict__ done) {
    constexpr int H = kRelu2Hidden, I = kRelu2Intermediate;
    __shared__ Columns s;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int n = tokens * top_k;
    pdl::wait_for_dependencies(); // ids and x; the previous users of the workspace
    // The down kernel counts after its own wait.
    if (blockIdx.x == 0 && tid < kDownTiles) { done[tid] = 0; }
    load_columns(s, source, ids, n);
    pdl::trigger_dependents();
    const int items = distinct_experts(s, n, top_k) * kUpTiles;
    int item        = static_cast<int>(blockIdx.x);
    if (item >= items) { return; }
    // The weights of item `it` for this lane: rows tile * kUpRows + 16 warp + g (+ 8).
    const auto rows = [&](int it, const std::uint8_t*& codes, const std::uint8_t*& scales) {
        const std::int64_t index = s.index[s.list[it / kUpTiles]];
        const std::int64_t row   = (it % kUpTiles) * kUpRows + warp * 16 + g;
        codes  = source.up_codes + index * source.up_codes_stride + row * (H / 2) + 16 * q;
        scales = source.up_scales + index * source.up_scales_stride + row * (H / 32) + q;
    };
    RowPair<kUpChunks> w;
    {
        const std::uint8_t *codes, *scales;
        rows(item, codes, scales);
#pragma unroll
        for (int i = 0; i < kUpChunks; ++i) { w.load(codes, scales, H / 2, H / 32, 0, i); }
    }
    for (; item < items; item += static_cast<int>(gridDim.x)) {
        const int next                 = item + static_cast<int>(gridDim.x);
        const bool more                = next < items;
        const std::uint8_t *next_codes = nullptr, *next_scales = nullptr;
        if (more) { rows(next, next_codes, next_scales); }
        __syncthreads(); // the previous item's tokens are read
        item_tokens(s, item / kUpTiles, tokens, top_k);
        const int te = s.tokens;
        // Column r of the products is the token of rank r (rank 0 in the unused columns).
        const uint4* xs = reinterpret_cast<const uint4*>(
                              x + static_cast<std::int64_t>(s.token[g < te ? g : 0]) * H) +
                          4 * q;
        float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int i = 0; i < kUpChunks; ++i) {
            uint4 b[4];
#pragma unroll
            for (int v = 0; v < 4; ++v) { b[v] = __ldg(xs + 16 * i + v); }
            chunk_product(d, w.lo[i], w.hi[i], w.slo[i], w.shi[i], b);
            if (more) { w.load(next_codes, next_scales, H / 2, H / 32, 0, i); }
        }
        const int row = (item % kUpTiles) * kUpRows + warp * 16 + g;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rank = 2 * q + e;
            if (rank < te) {
                std::uint16_t* h = hidden + static_cast<std::int64_t>(s.first_of[rank]) * I + row;
                h[0]             = relu2_bf16(d[e]);
                h[8]             = relu2_bf16(d[2 + e]);
            }
        }
    }
}

__global__ void __launch_bounds__(kThreads)
    relu2_decode_down_kernel(Relu2Source source, const std::uint16_t* __restrict__ hidden,
                             const std::int32_t* __restrict__ ids,
                             const float* __restrict__ weights, int tokens, int top_k,
                             bool accumulate, float* __restrict__ o,
                             std::uint32_t* __restrict__ done, float* __restrict__ out) {
    constexpr int H = kRelu2Hidden, I = kRelu2Intermediate, R = kRelu2DownRows;
    __shared__ Columns s;
    __shared__ float s_part[kSegments][R][kRelu2DecodeTokens];
    __shared__ bool s_last;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int n = tokens * top_k;
    // The ids were complete before the up kernel passed its own wait, which precedes its trigger.
    load_columns(s, source, ids, n);
    const int U = distinct_experts(s, n, top_k);
    if (U == 0) {
        // No expert of the call in the source: every token gets +0 (Store) or out + 0.
        pdl::wait_for_dependencies();
        pdl::trigger_dependents();
        for (int i = static_cast<int>(blockIdx.x * kThreads) + tid; i < tokens * H;
             i += static_cast<int>(gridDim.x) * kThreads) {
            out[i] = accumulate ? out[i] + 0.0F : 0.0F;
        }
        return;
    }
    const int items = U * kDownTiles;
    int item        = static_cast<int>(blockIdx.x);
    if (item >= items) { return; }
    const int first_chunk = warp * kWarpChunks;
    const auto rows       = [&](int it, const std::uint8_t*& codes, const std::uint8_t*& scales) {
        const std::int64_t index = s.index[s.list[it / kDownTiles]];
        const std::int64_t row   = (it % kDownTiles) * R + g;
        codes  = source.down_codes + index * source.down_codes_stride + row * (I / 2) + 16 * q;
        scales = source.down_scales + index * source.down_scales_stride + row * (I / 32) + q;
    };
    RowPair<kWarpChunks> w;
    {
        const std::uint8_t *codes, *scales;
        rows(item, codes, scales);
#pragma unroll
        for (int i = 0; i < kWarpChunks; ++i) {
            w.load(codes, scales, I / 2, I / 32, first_chunk, i);
        }
    }
    pdl::wait_for_dependencies(); // h and the cleared counters
    pdl::trigger_dependents();
    for (; item < items; item += static_cast<int>(gridDim.x)) {
        const int tile                 = item % kDownTiles;
        const int next                 = item + static_cast<int>(gridDim.x);
        const bool more                = next < items;
        const std::uint8_t *next_codes = nullptr, *next_scales = nullptr;
        if (more) { rows(next, next_codes, next_scales); }
        item_tokens(s, item / kDownTiles, tokens, top_k);
        const int te    = s.tokens;
        const uint4* hs = reinterpret_cast<const uint4*>(
                              hidden + static_cast<std::int64_t>(s.first_of[g < te ? g : 0]) * I) +
                          4 * q;
#pragma unroll
        for (int c = 0; c < kWarpChunks / 2; ++c) {
            float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = 2 * c + k, chunk = first_chunk + i;
                uint4 b[4];
#pragma unroll
                for (int v = 0; v < 4; ++v) { b[v] = __ldcg(hs + 16 * chunk + v); }
                chunk_product(d, w.lo[i], w.hi[i], w.slo[i], w.shi[i], b);
                if (more) { w.load(next_codes, next_scales, I / 2, I / 32, first_chunk, i); }
            }
            const int segment = first_chunk / 2 + c;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int rank = 2 * q + e;
                if (rank < te) {
                    s_part[segment][g][rank]     = d[e];
                    s_part[segment][g + 8][rank] = d[2 + e];
                }
            }
        }
        __syncthreads();
        // o of (row, rank): the sixteen chains in order.
        if (tid < R * te) {
            const int row = tid % R, rank = tid / R;
            float sum = s_part[0][row][rank];
#pragma unroll
            for (int k = 1; k < kSegments; ++k) { sum += s_part[k][row][rank]; }
            o[static_cast<std::int64_t>(s.first_of[rank]) * H + tile * R + row] = sum;
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) { s_last = atomicAdd(done + tile, 1U) == static_cast<unsigned>(U) - 1U; }
        __syncthreads();
        if (s_last) {
            // The last item of the row tile: each token's positions in top-k order, from +0.
            __threadfence();
            for (int i = tid; i < tokens * R; i += kThreads) {
                const int t = i / R, row = tile * R + i % R;
                float sum = 0.0F;
                for (int j = 0; j < top_k; ++j) {
                    const int c = t * top_k + j;
                    if (s.index[c] < 0) { continue; }
                    sum += __fmul_rn(weights[c],
                                     __ldcg(o + static_cast<std::int64_t>(s.first[c]) * H + row));
                }
                float* p = out + static_cast<std::int64_t>(t) * H + row;
                *p       = accumulate ? *p + sum : sum;
            }
        }
        __syncthreads(); // s_part, the item's tokens and s_last are rewritten by the next item
    }
}

// The column groups of a plan (relu2_plan_kernel, wide.cu): each key's columns in groups of at
// most kGroup, groups[g] = (key, position of the group's first column in the sorted columns), in
// key order; count[0] = the number of groups. One block: each thread a contiguous range of keys,
// their group counts scanned across the block.
constexpr int kGroupsThreads = 1024;

__global__ void __launch_bounds__(kGroupsThreads)
    relu2_groups_kernel(const std::int32_t* __restrict__ plan, int keys, int2* __restrict__ groups,
                        std::int32_t* __restrict__ count) {
    __shared__ int s_warp[kGroupsThreads / 32];
    const int t = static_cast<int>(threadIdx.x), warp = t >> 5, lane = t & 31;
    const int per = (keys + kGroupsThreads - 1) / kGroupsThreads;
    const int lo = min(keys, t * per), hi = min(keys, lo + per);
    int local = 0;
    for (int k = lo; k < hi; ++k) { local += (plan[k + 1] - plan[k] + kGroup - 1) / kGroup; }
    int scan = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffU, scan, o);
        if (lane >= o) { scan += v; }
    }
    if (lane == 31) { s_warp[warp] = scan; }
    __syncthreads();
    int before = 0, total = 0;
    for (int w = 0; w < kGroupsThreads / 32; ++w) {
        before += w < warp ? s_warp[w] : 0;
        total += s_warp[w];
    }
    int at = before + scan - local;
    for (int k = lo; k < hi; ++k) {
        for (int first = plan[k]; first < plan[k + 1]; first += kGroup) {
            groups[at++] = make_int2(k, first);
        }
    }
    if (t == 0) { count[0] = total; }
}

// An item of the group kernels: group `group` of the plan, its key's weights at `index` (a bank's
// key is its index, a pool's is the expert id, resident in slot_table[id]), `size` columns, this
// lane's column (the group's column of rank g, rank 0 in the unused columns).
struct GroupItem {
    std::int64_t index;
    int size, column;
};

__device__ __forceinline__ GroupItem group_item(const Relu2Source& source, const std::int32_t* plan,
                                                int keys, const int2* groups, int group, int g) {
    const int2 at            = groups[group];
    const int size           = min(kGroup, plan[at.x + 1] - at.y);
    const std::int64_t index = source.slot_table == nullptr ? at.x : source.slot_table[at.x];
    return {index, size, plan[keys + 1 + at.y + (g < size ? g : 0)]};
}

// Up over column groups: as relu2_decode_up_kernel with the group's columns as the product
// columns; h of every column.
__global__ void __launch_bounds__(kThreads)
    relu2_group_up_kernel(Relu2Source source, const std::uint16_t* __restrict__ x, int top_k,
                          int keys, const std::int32_t* __restrict__ plan,
                          const int2* __restrict__ groups, const std::int32_t* __restrict__ count,
                          std::uint16_t* __restrict__ hidden) {
    constexpr int H = kRelu2Hidden, I = kRelu2Intermediate;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int items = count[0] * kUpTiles;
    int item        = static_cast<int>(blockIdx.x);
    if (item >= items) { return; }
    const auto rows = [&](const GroupItem& it, int tile, const std::uint8_t*& codes,
                          const std::uint8_t*& scales) {
        const std::int64_t row = tile * kUpRows + warp * 16 + g;
        codes  = source.up_codes + it.index * source.up_codes_stride + row * (H / 2) + 16 * q;
        scales = source.up_scales + it.index * source.up_scales_stride + row * (H / 32) + q;
    };
    GroupItem current = group_item(source, plan, keys, groups, item / kUpTiles, g);
    RowPair<kUpChunks> w;
    {
        const std::uint8_t *codes, *scales;
        rows(current, item % kUpTiles, codes, scales);
#pragma unroll
        for (int i = 0; i < kUpChunks; ++i) { w.load(codes, scales, H / 2, H / 32, 0, i); }
    }
    for (; item < items; item += static_cast<int>(gridDim.x)) {
        const int next  = item + static_cast<int>(gridDim.x);
        const bool more = next < items;
        GroupItem following{};
        const std::uint8_t *next_codes = nullptr, *next_scales = nullptr;
        if (more) {
            following = group_item(source, plan, keys, groups, next / kUpTiles, g);
            rows(following, next % kUpTiles, next_codes, next_scales);
        }
        const uint4* xs = reinterpret_cast<const uint4*>(
                              x + static_cast<std::int64_t>(current.column / top_k) * H) +
                          4 * q;
        float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
        for (int i = 0; i < kUpChunks; ++i) {
            uint4 b[4];
#pragma unroll
            for (int v = 0; v < 4; ++v) { b[v] = __ldg(xs + 16 * i + v); }
            chunk_product(d, w.lo[i], w.hi[i], w.slo[i], w.shi[i], b);
            if (more) { w.load(next_codes, next_scales, H / 2, H / 32, 0, i); }
        }
        // Lane (g, q) holds rows g and g + 8 of the columns of ranks 2q and 2q + 1.
        const int row = (item % kUpTiles) * kUpRows + warp * 16 + g;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rank = 2 * q + e;
            const int column =
                __shfl_sync(0xffffffffU, current.column, 4 * rank); // lane of g = rank
            if (rank < current.size) {
                std::uint16_t* h = hidden + static_cast<std::int64_t>(column) * I + row;
                h[0]             = relu2_bf16(d[e]);
                h[8]             = relu2_bf16(d[2 + e]);
            }
        }
        current = following;
    }
}

// Down over column groups: as relu2_decode_down_kernel, o of every column into `o` (the merge sums
// the tokens).
__global__ void __launch_bounds__(kThreads)
    relu2_group_down_kernel(Relu2Source source, const std::uint16_t* __restrict__ hidden, int keys,
                            const std::int32_t* __restrict__ plan, const int2* __restrict__ groups,
                            const std::int32_t* __restrict__ count, float* __restrict__ o) {
    constexpr int H = kRelu2Hidden, I = kRelu2Intermediate, R = kRelu2DownRows;
    __shared__ float s_part[kSegments][R][kGroup];
    __shared__ int s_column[kGroup];
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, q = lane & 3;
    const int items = count[0] * kDownTiles;
    int item        = static_cast<int>(blockIdx.x);
    if (item >= items) { return; }
    const int first_chunk = warp * kWarpChunks;
    const auto rows       = [&](const GroupItem& it, int tile, const std::uint8_t*& codes,
                          const std::uint8_t*& scales) {
        const std::int64_t row = tile * R + g;
        codes  = source.down_codes + it.index * source.down_codes_stride + row * (I / 2) + 16 * q;
        scales = source.down_scales + it.index * source.down_scales_stride + row * (I / 32) + q;
    };
    GroupItem current = group_item(source, plan, keys, groups, item / kDownTiles, g);
    RowPair<kWarpChunks> w;
    {
        const std::uint8_t *codes, *scales;
        rows(current, item % kDownTiles, codes, scales);
#pragma unroll
        for (int i = 0; i < kWarpChunks; ++i) {
            w.load(codes, scales, I / 2, I / 32, first_chunk, i);
        }
    }
    for (; item < items; item += static_cast<int>(gridDim.x)) {
        const int tile  = item % kDownTiles;
        const int next  = item + static_cast<int>(gridDim.x);
        const bool more = next < items;
        GroupItem following{};
        const std::uint8_t *next_codes = nullptr, *next_scales = nullptr;
        if (more) {
            following = group_item(source, plan, keys, groups, next / kDownTiles, g);
            rows(following, next % kDownTiles, next_codes, next_scales);
        }
        if (warp == 0 && q == 0) { s_column[g] = current.column; }
        const uint4* hs =
            reinterpret_cast<const uint4*>(hidden + static_cast<std::int64_t>(current.column) * I) +
            4 * q;
#pragma unroll
        for (int c = 0; c < kWarpChunks / 2; ++c) {
            float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int i = 2 * c + k, chunk = first_chunk + i;
                uint4 b[4];
#pragma unroll
                for (int v = 0; v < 4; ++v) { b[v] = __ldg(hs + 16 * chunk + v); }
                chunk_product(d, w.lo[i], w.hi[i], w.slo[i], w.shi[i], b);
                if (more) { w.load(next_codes, next_scales, I / 2, I / 32, first_chunk, i); }
            }
            const int segment = first_chunk / 2 + c;
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int rank = 2 * q + e;
                if (rank < current.size) {
                    s_part[segment][g][rank]     = d[e];
                    s_part[segment][g + 8][rank] = d[2 + e];
                }
            }
        }
        __syncthreads();
        // o of (row, rank): the sixteen chains in order.
        if (tid < R * current.size) {
            const int row = tid % R, rank = tid / R;
            float sum = s_part[0][row][rank];
#pragma unroll
            for (int k = 1; k < kSegments; ++k) { sum += s_part[k][row][rank]; }
            o[static_cast<std::int64_t>(s_column[rank]) * H + tile * R + row] = sum;
        }
        __syncthreads(); // s_part and s_column are rewritten by the next item
        current = following;
    }
}

// Blocks per SM of the two kernels of a decode call, fewer than fit: the registers left let the
// GDP, FFN and residual kernels of the other stream run beside the experts.
constexpr int kUpBlocksPerSm = 2, kDownBlocksPerSm = 1;

// Resident CTAs of each kernel on the current device.
struct Capacity {
    int up = 0, down = 0, group_up = 0, group_down = 0;
};

const Capacity& capacity() {
    constexpr int kMaxDevices = 16;
    static Capacity table[kMaxDevices];
    static bool known[kMaxDevices];
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kMaxDevices) {
        throw std::runtime_error("moe_relu2: device index");
    }
    if (!known[device]) {
        int sms = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        const auto resident = [&](const void* kernel) {
            int blocks = 0;
            CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, kThreads, 0));
            return sms * std::max(blocks, 1);
        };
        const int up   = resident(reinterpret_cast<const void*>(relu2_decode_up_kernel));
        const int down = resident(reinterpret_cast<const void*>(relu2_decode_down_kernel));
        table[device] =
            Capacity{std::min(up, sms * kUpBlocksPerSm), std::min(down, sms * kDownBlocksPerSm),
                     resident(reinterpret_cast<const void*>(relu2_group_up_kernel)),
                     resident(reinterpret_cast<const void*>(relu2_group_down_kernel))};
        known[device] = true;
    }
    return table[device];
}

} // namespace

std::size_t relu2_decode_bytes(int tokens, int top_k) {
    const auto columns = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    const auto align   = [](std::size_t v) { return (v + 255) / 256 * 256; };
    return align(columns * kRelu2Intermediate * sizeof(std::uint16_t)) +
           align(columns * kRelu2Hidden * sizeof(float)) +
           align(static_cast<std::size_t>(kDownTiles) * sizeof(std::uint32_t));
}

void relu2_decode_launch(const Relu2Source& source, const std::uint16_t* x, const std::int32_t* ids,
                         const float* weights, int tokens, int top_k, bool accumulate, void* work,
                         float* out, cudaStream_t stream) {
    const auto columns  = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    const auto align    = [](std::size_t v) { return (v + 255) / 256 * 256; };
    auto* base          = static_cast<std::uint8_t*>(work);
    auto* hidden        = reinterpret_cast<std::uint16_t*>(base);
    auto* o             = reinterpret_cast<float*>(base +
                                                   align(columns * kRelu2Intermediate * sizeof(std::uint16_t)));
    auto* done          = reinterpret_cast<std::uint32_t*>(reinterpret_cast<std::uint8_t*>(o) +
                                                           align(columns * kRelu2Hidden * sizeof(float)));
    const Capacity& cap = capacity();
    const int n         = tokens * top_k;
    const int up_grid   = std::min(n * kUpTiles, cap.up);
    const int down_grid = std::min(n * kDownTiles, cap.down);
    CUDA_CHECK(pdl::launch_dependent(
        pdl::LaunchConfig{dim3(static_cast<unsigned>(up_grid)), dim3(kThreads), 0, stream},
        relu2_decode_up_kernel, source, x, ids, tokens, top_k, hidden, done));
    CUDA_CHECK(pdl::launch_dependent(
        pdl::LaunchConfig{dim3(static_cast<unsigned>(down_grid)), dim3(kThreads), 0, stream},
        relu2_decode_down_kernel, source, static_cast<const std::uint16_t*>(hidden), ids, weights,
        tokens, top_k, accumulate, o, done, out));
}

std::size_t relu2_groups_bytes(int columns) {
    return static_cast<std::size_t>(columns) * sizeof(int2) + 16;
}

void relu2_group_launch(const Relu2Source& source, int keys, const std::uint16_t* x, int top_k,
                        int columns, const std::int32_t* plan, void* groups_work,
                        std::uint16_t* hidden, float* o, cudaStream_t stream) {
    auto* groups = static_cast<int2*>(groups_work);
    auto* count  = reinterpret_cast<std::int32_t*>(groups + columns);
    relu2_groups_kernel<<<1, kGroupsThreads, 0, stream>>>(plan, keys, groups, count);
    CUDA_CHECK(cudaGetLastError());
    // At most one group per column.
    const Capacity& cap = capacity();
    const auto grid     = [](int items, int resident) {
        return dim3(static_cast<unsigned>(std::min(items, resident)));
    };
    relu2_group_up_kernel<<<grid(columns * kUpTiles, cap.group_up), kThreads, 0, stream>>>(
        source, x, top_k, keys, plan, groups, count, hidden);
    CUDA_CHECK(cudaGetLastError());
    relu2_group_down_kernel<<<grid(columns * kDownTiles, cap.group_down), kThreads, 0, stream>>>(
        source, hidden, keys, plan, groups, count, o);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
