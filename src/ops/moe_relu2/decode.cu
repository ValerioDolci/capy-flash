// Implements: include/ninfer/ops/moe_relu2.h (calls of at most kMoeSlotsMaxTokens tokens, and
// the passes of wider calls with few columns per expert)
// The structure of moe_slots (src/ops/moe_slots/kernels.cu: the compacted persistent kernels,
// derived from qf_moe.cu of SSHdotCodes, Apache-2.0) on the A16 relu² arithmetic of
// mxfp4_device.cuh. Persistent grids loop over items: a row tile of one expert, whose weights an
// up item reads once for all its columns and a down item once for every two (decode) or four
// (groups) of them.
//   decode (relu2_decode_launch): every CTA builds the call's list of distinct experts in the
//     source (first position order) from the routed ids; an item's columns are the tokens routed
//     to its expert, each at its first position of the expert.
//     up   : items (expert, 64 rows of W1), a warp per 16 rows over the whole of H (one chain): the
//            columns are the n8 columns of the mma.m16n8k16 products (rank r in column r), and the
//            weights of a CTA's next item are loaded while the current one is computed.
//            h = BF16(relu(16 tanh(a / 16))^2). Waits for the previous kernel first, clears the
//            arrival counters, then lets the down kernel launch. The chains are those of the tile
//            kernels (wide.cu): the same h in every call.
//     down : items (expert, 256 outputs of W2, a quarter of the neurons), over the neurons with a
//            nonzero h alone (part_pass): a part of o in FP32, workspace. An item's scale words are
//            loaded before the wait for h. The last item of a row tile to arrive sums the parts of
//            each position, then each token's positions in top-k order, and writes the output.
//   groups (relu2_group_launch): the items of the plan's column groups (at most 8 columns of one
//     expert), the same up and down (the four parts in one item), h and o of every column; the
//     merge (wide.cu) follows.
// The o of a column depends neither on the other columns of its item nor on the call: the same bits
// in every decode call and in every column group.
#include "ops/moe_relu2/launch.h"
#include "ops/moe_relu2/mxfp4_device.cuh"
#include "ops/moe_relu2/neuron_major.h"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

using relu2::chunk_product;
using relu2::e2m1_f32x8;
using relu2::relu2_bf16;
using relu2::scale_f32;

constexpr int kThreads    = 128;
constexpr int kMaxColumns = kRelu2DecodeTokens * kRelu2MaxTopK;
constexpr int kUpRows     = kThreads / 32 * 16;
constexpr int kUpTiles    = kRelu2Intermediate / kUpRows;
constexpr int kUpChunks   = kRelu2Hidden / 128;
constexpr int kDownTiles  = kRelu2Hidden / kRelu2DownRows;
// Columns of one item of the group kernels (one n8 tile of the products).
constexpr int kGroup = 8;

// The down kernels (part_pass).
constexpr int kParts         = 4; // blocks that share a row tile's neurons
constexpr int kPartNeurons   = kRelu2Intermediate / kParts; // contiguous
constexpr int kDownItems     = kDownTiles * kParts;         // items of one expert
constexpr int kChains        = kThreads / 32;               // of a part, one per warp
constexpr int kChainNeurons  = kPartNeurons / kChains;      // contiguous
constexpr int kChainGroups   = kChainNeurons / neuron_major::kGroup;
constexpr int kLaneNeurons   = kChainNeurons / 32;   // whose h a lane reads
constexpr int kLaneOutputs   = kRelu2DownRows / 32;  // whose sums it holds
constexpr int kBatch         = 8;                    // neurons of one batch of loads
constexpr int kDecodeColumns = 2, kGroupColumns = 4; // columns of one pass over the neurons
static_assert(kChainGroups == 8 && kLaneNeurons == 8 && kLaneOutputs == 8);

__device__ __forceinline__ uint4 load_stream(const std::uint8_t* p) {
    return __ldcs(reinterpret_cast<const uint4*>(p));
}

__device__ __forceinline__ std::uint32_t load_word(const std::uint8_t* p) {
    return __ldcs(reinterpret_cast<const std::uint32_t*>(p));
}

__device__ __forceinline__ void prefetch_l2(const void* address) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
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

// Lane (g, q)'s weights of one up item's rows g and g + 8 of a warp: kChunks code vectors per row
// and their scale words.
template <int kChunks>
struct RowPair {
    uint4 lo[kChunks], hi[kChunks];
    std::uint32_t slo[kChunks], shi[kChunks];

    __device__ __forceinline__ void load(const std::uint8_t* codes, const std::uint8_t* scales,
                                         int i) {
        lo[i]  = load_stream(codes + 64 * i);
        hi[i]  = load_stream(codes + 8 * (kRelu2Hidden / 2) + 64 * i);
        slo[i] = __ldg(scales + 4 * i);
        shi[i] = __ldg(scales + 8 * (kRelu2Hidden / 32) + 4 * i);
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
        for (int i = 0; i < kUpChunks; ++i) { w.load(codes, scales, i); }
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
            if (more) { w.load(next_codes, next_scales, i); }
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

// W2 of one down item: the planes of its expert at the item's row tile.
struct DownWeights {
    const std::uint8_t *codes, *scales;

    __device__ __forceinline__ DownWeights(const Relu2Source& source, std::int64_t index, int tile)
        : codes(source.down_codes + index * source.down_codes_stride + tile * (kRelu2DownRows / 2)),
          scales(source.down_scales + index * source.down_scales_stride + tile * kRelu2DownRows) {}

    // The codes of a neuron and the scale words of a neuron group for the tile's outputs: 128 and
    // 256 contiguous bytes.
    __device__ __forceinline__ const std::uint8_t* neuron(int n) const {
        return codes + n * neuron_major::kNeuronBytes;
    }

    __device__ __forceinline__ const std::uint8_t* group(int g) const {
        return scales + g * neuron_major::kGroupWords;
    }
};

// The first neuron of this warp's chain in part `part`.
__device__ __forceinline__ int chain_start(int part) {
    return part * kPartNeurons + static_cast<int>(threadIdx.x >> 5) * kChainNeurons;
}

// The scale words of a lane's outputs for the neuron groups of its chain.
struct ChainScales {
    // Outputs 8l .. 8l + 3 and 8l + 4 .. 8l + 7 (neuron_major::scale_word).
    std::uint32_t low[kChainGroups], high[kChainGroups];

    __device__ __forceinline__ void load(const DownWeights& w, int part) {
        const int lane                  = static_cast<int>(threadIdx.x & 31);
        const std::uint8_t* const words = w.group(chain_start(part) / neuron_major::kGroup) +
                                          neuron_major::scale_word(kLaneOutputs * lane);
#pragma unroll
        for (int g = 0; g < kChainGroups; ++g) {
            low[g]  = load_word(words + g * neuron_major::kGroupWords);
            high[g] = load_word(words + g * neuron_major::kGroupWords + 16);
        }
    }

    // words[g], by selects: an index would put the array in local memory.
    __device__ __forceinline__ static std::uint32_t at(const std::uint32_t (&words)[kChainGroups],
                                                       int g) {
        const bool odd        = (g & 1) != 0;
        const std::uint32_t a = odd ? words[1] : words[0], b = odd ? words[3] : words[2];
        const std::uint32_t c = odd ? words[5] : words[4], d = odd ? words[7] : words[6];
        const std::uint32_t ab = (g & 2) != 0 ? b : a, cd = (g & 2) != 0 ? d : c;
        return (g & 4) != 0 ? cd : ab;
    }
};

// Shared memory of a pass over at most `Columns` columns: h of the chains' neurons, the active
// neurons of each chain in order, the chains being summed.
template <int Columns>
struct DownWork {
    alignas(16) std::uint16_t h[kChains][Columns][kChainNeurons];
    alignas(8) std::uint8_t list[kChains][kChainNeurons];
    float part[kChains / 2][Columns][kRelu2DownRows];
};

// Bits 0 and 1: the low and the high BF16 word of `pair` are nonzero (no sign bits).
__device__ __forceinline__ std::uint32_t nonzero_halves(std::uint32_t pair) {
    const std::uint32_t carry = pair + 0x7FFF7FFFU;
    return ((carry >> 15) & 1U) | ((carry >> 30) & 2U);
}

// kBatch entries of a chain's list with their weights and the h of C columns.
template <int C>
struct NeuronBatch {
    int neuron[kBatch]; // within the chain
    std::uint32_t code[kBatch];
    float h[C][kBatch];
};

// One part of o = W2 h: the sums of C columns of one expert at the outputs of one row tile, over
// the kPartNeurons neurons of part `part`. A column's h is hidden[column * I + n], +0 for the
// inactive neurons: the pass reads the weights of the neurons that are active in at least one of
// its columns. Lane l of warp w computes the outputs 8l .. 8l + 7 over the neurons of its chain:
//   chain[w] = sum over the neuron groups g of the chain, ascending, of 2^(s[g] - 127) * (sum over
//              the active neurons n of g, ascending, of e2m1(code[n]) * h[n])
//   part     = (chain[0] + chain[1]) + (chain[2] + chain[3])
// every sum by fused multiply-adds from +0; o is the sum of its parts in order. A neuron that is
// active in another column only adds +-0 to this one: the bits of a column do not depend on the
// others. Leaves the part in the `chain` of warp 0. The loads of a list run ahead of its sums by a
// batch and have no branch between them: a chain waits for memory a few times, whatever the number
// of its neurons.
template <int C, int Columns>
__device__ __forceinline__ void
part_pass(DownWork<Columns>& s, const DownWeights& w, const ChainScales& scales,
          const std::uint16_t* __restrict__ hidden, const int* column, int part,
          float (&chain)[C][kLaneOutputs]) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int start = chain_start(part);
    auto& h_of      = s.h[warp];
    auto& list      = s.list[warp];

    // The lane's neurons that are active: their codes on the way to L2, their places in the list.
    int total;
    {
        uint4 h[C], any = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int c = 0; c < C; ++c) {
            h[c] = __ldcg(
                reinterpret_cast<const uint4*>(
                    hidden + static_cast<std::int64_t>(column[c]) * kRelu2Intermediate + start) +
                lane);
        }
#pragma unroll
        for (int c = 0; c < C; ++c) {
            any.x |= h[c].x;
            any.y |= h[c].y;
            any.z |= h[c].z;
            any.w |= h[c].w;
            *reinterpret_cast<uint4*>(&h_of[c][kLaneNeurons * lane]) = h[c];
        }
        const std::uint32_t active = nonzero_halves(any.x) | nonzero_halves(any.y) << 2 |
                                     nonzero_halves(any.z) << 4 | nonzero_halves(any.w) << 6;
        const int first = kLaneNeurons * lane;
#pragma unroll
        for (int i = 0; i < kLaneNeurons; ++i) {
            if ((active >> i & 1U) != 0) { prefetch_l2(w.neuron(start + first + i)); }
        }
        int end = __popc(active);
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            const int before = __shfl_up_sync(0xffffffffU, end, step);
            if (lane >= step) { end += before; }
        }
        total  = __shfl_sync(0xffffffffU, end, 31);
        int at = end - __popc(active);
#pragma unroll
        for (int i = 0; i < kLaneNeurons; ++i) {
            if ((active >> i & 1U) != 0) {
                list[at] = static_cast<std::uint8_t>(first + i);
                ++at;
            }
        }
        // The list ends on a whole batch: an inactive neuron, whose h are +0, fills it.
        const int fill = -total & (kBatch - 1);
        if (fill != 0) {
            const std::uint32_t holes = __ballot_sync(0xffffffffU, active != 0xFFU);
            const int hole = __shfl_sync(0xffffffffU, first + __ffs(~active) - 1, __ffs(holes) - 1);
            if (lane < fill) { list[total + lane] = static_cast<std::uint8_t>(hole); }
        }
        __syncwarp(); // the list and h are read by the whole warp
    }

    const std::uint8_t* const codes = w.neuron(start) + 4 * lane;
    const auto load                 = [&](NeuronBatch<C>& b, int at) {
        const uint2 neurons = *reinterpret_cast<const uint2*>(&list[at]);
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
            const int n =
                static_cast<int>((i < 4 ? neurons.x : neurons.y) >> (8 * (i % 4)) & 0xFFU);
            b.neuron[i] = n;
            b.code[i]   = load_word(codes + n * neuron_major::kNeuronBytes);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                b.h[c][i] = __uint_as_float(std::uint32_t{h_of[c][n]} << 16);
            }
        }
    };
    float sum[C][kLaneOutputs];
#pragma unroll
    for (int i = 0; i < C * kLaneOutputs; ++i) {
        chain[i / kLaneOutputs][i % kLaneOutputs] = sum[i / kLaneOutputs][i % kLaneOutputs] = 0.0F;
    }
    int group            = 0; // of the neurons in `sum`
    const auto end_group = [&] {
        const std::uint32_t low  = ChainScales::at(scales.low, group);
        const std::uint32_t high = ChainScales::at(scales.high, group);
#pragma unroll
        for (int r = 0; r < kLaneOutputs; ++r) {
            const float scale = scale_f32(r < 4 ? low : high, r % 4);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                chain[c][r] = __fmaf_rn(scale, sum[c][r], chain[c][r]);
                sum[c][r]   = 0.0F;
            }
        }
    };
    const auto compute = [&](const NeuronBatch<C>& b) {
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
            const int g = b.neuron[i] / neuron_major::kGroup;
            if (g != group) {
                end_group();
                group = g;
            }
            float code[kLaneOutputs];
            e2m1_f32x8(b.code[i], code);
#pragma unroll
            for (int c = 0; c < C; ++c) {
#pragma unroll
                for (int r = 0; r < kLaneOutputs; ++r) {
                    sum[c][r] = __fmaf_rn(code[r], b.h[c][i], sum[c][r]);
                }
            }
        }
    };
    // One batch is loaded while the other is computed.
    if (total != 0) {
        NeuronBatch<C> even, odd;
        load(even, 0);
        for (int at = kBatch;; at += 2 * kBatch) {
            if (at < total) { load(odd, at); }
            compute(even);
            if (at >= total) { break; }
            if (at + kBatch < total) { load(even, at + kBatch); }
            compute(odd);
            if (at + kBatch >= total) { break; }
        }
        end_group();
    }

    const int first = kLaneOutputs * lane;
#pragma unroll
    for (int step = 1; step < kChains; step *= 2) {
        const int place = warp / (2 * step), side = warp % (2 * step);
        if (side == step) {
#pragma unroll
            for (int i = 0; i < C * kLaneOutputs; ++i) {
                s.part[place][i / kLaneOutputs][first + i % kLaneOutputs] =
                    chain[i / kLaneOutputs][i % kLaneOutputs];
            }
        }
        __syncthreads();
        if (side == 0) {
#pragma unroll
            for (int i = 0; i < C * kLaneOutputs; ++i) {
                chain[i / kLaneOutputs][i % kLaneOutputs] +=
                    s.part[place][i / kLaneOutputs][first + i % kLaneOutputs];
            }
        }
        __syncthreads(); // part is written again
    }
}

// A lane's kLaneOutputs outputs of a row tile.
__device__ __forceinline__ void store_outputs(float* o, const float (&v)[kLaneOutputs]) {
    auto* const to = reinterpret_cast<float4*>(o + kLaneOutputs * (threadIdx.x & 31));
    to[0]          = make_float4(v[0], v[1], v[2], v[3]);
    to[1]          = make_float4(v[4], v[5], v[6], v[7]);
}

// Part `part` of the decode call's column c at output r, in the workspace `o`.
__device__ __forceinline__ std::int64_t part_output(int c, int part, int r) {
    return (static_cast<std::int64_t>(c) * kParts + part) * kRelu2Hidden + r;
}

// The part of the item's tokens, warp 0's stores last.
template <int C>
__device__ __forceinline__ void
decode_part(DownWork<kDecodeColumns>& s, const DownWeights& w, const ChainScales& scales,
            const std::uint16_t* __restrict__ hidden, const int* column, int tile, int part,
            float* __restrict__ o) {
    float sum[C][kLaneOutputs];
    part_pass<C>(s, w, scales, hidden, column, part, sum);
    if (threadIdx.x < 32) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            store_outputs(o + part_output(column[c], part, tile * kRelu2DownRows), sum[c]);
        }
    }
}

__global__ void __launch_bounds__(kThreads)
    relu2_decode_down_kernel(Relu2Source source, const std::uint16_t* __restrict__ hidden,
                             const std::int32_t* __restrict__ ids,
                             const float* __restrict__ weights, int tokens, int top_k,
                             bool accumulate, float* __restrict__ o,
                             std::uint32_t* __restrict__ done, float* __restrict__ out) {
    constexpr int H = kRelu2Hidden, R = kRelu2DownRows;
    __shared__ Columns s;
    __shared__ DownWork<kDecodeColumns> work;
    __shared__ bool s_last;
    const int tid = static_cast<int>(threadIdx.x);
    const int n   = tokens * top_k;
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
    const int items = U * kDownItems;
    int item        = static_cast<int>(blockIdx.x);
    if (item >= items) { return; }
    // Item: part (fastest), row tile, expert.
    const auto weights_of = [&](int it) {
        return DownWeights(source, s.index[s.list[it / kDownItems]], it / kParts % kDownTiles);
    };
    ChainScales scales;
    scales.load(weights_of(item), item % kParts);
    pdl::wait_for_dependencies(); // h and the cleared counters
    pdl::trigger_dependents();
    while (true) {
        const int tile = item / kParts % kDownTiles, part = item % kParts;
        const DownWeights w = weights_of(item);
        item_tokens(s, item / kDownItems, tokens, top_k);
        int first = 0;
        for (; first + 1 < s.tokens; first += 2) {
            decode_part<2>(work, w, scales, hidden, s.first_of + first, tile, part, o);
        }
        if (first < s.tokens) {
            decode_part<1>(work, w, scales, hidden, s.first_of + first, tile, part, o);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_last = atomicAdd(done + tile, 1U) == static_cast<unsigned>(U * kParts) - 1U;
        }
        __syncthreads();
        if (s_last) {
            // The last item of the row tile: each token's positions in top-k order, from +0, four
            // rows per thread. The parts of two positions are loaded at a time.
            __threadfence();
            for (int i = tid; i < tokens * (R / 4); i += kThreads) {
                const int t = i / (R / 4), row = tile * R + i % (R / 4) * 4;
                int j           = 0;
                const auto next = [&] { // the token's next column in the source, or -1
                    while (j < top_k && s.index[t * top_k + j] < 0) { ++j; }
                    return j < top_k ? t * top_k + j++ : -1;
                };
                float sum[4] = {0.0F, 0.0F, 0.0F, 0.0F};
                for (int c = next(); c >= 0; c = next()) {
                    const int pair[2] = {c, next()};
                    float4 v[2][kParts];
                    float weight[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int at = pair[e] >= 0 ? pair[e] : c;
                        weight[e]    = weights[at];
#pragma unroll
                        for (int p = 0; p < kParts; ++p) {
                            v[e][p] = __ldcg(reinterpret_cast<const float4*>(
                                o + part_output(s.first[at], p, row)));
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        if (pair[e] < 0) { break; }
                        float4 x = v[e][0];
#pragma unroll
                        for (int p = 1; p < kParts; ++p) {
                            x.x += v[e][p].x;
                            x.y += v[e][p].y;
                            x.z += v[e][p].z;
                            x.w += v[e][p].w;
                        }
                        sum[0] += __fmul_rn(weight[e], x.x);
                        sum[1] += __fmul_rn(weight[e], x.y);
                        sum[2] += __fmul_rn(weight[e], x.z);
                        sum[3] += __fmul_rn(weight[e], x.w);
                    }
                }
                float* const p = out + static_cast<std::int64_t>(t) * H + row;
#pragma unroll
                for (int e = 0; e < 4; ++e) { p[e] = accumulate ? p[e] + sum[e] : sum[e]; }
            }
        }
        item += static_cast<int>(gridDim.x);
        if (item >= items) { break; }
        __syncthreads(); // the item's tokens and s_last are rewritten
        scales.load(weights_of(item), item % kParts);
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
        for (int i = 0; i < kUpChunks; ++i) { w.load(codes, scales, i); }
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
            if (more) { w.load(next_codes, next_scales, i); }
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

// o of C columns of an item of the group down kernel: the parts summed in order.
template <int C>
__device__ __forceinline__ void group_columns(DownWork<kGroupColumns>& s, const DownWeights& w,
                                              const std::uint16_t* __restrict__ hidden,
                                              const int* column, int tile, float* __restrict__ o) {
    float sum[C][kLaneOutputs];
    for (int part = 0; part < kParts; ++part) {
        ChainScales scales;
        scales.load(w, part);
        float v[C][kLaneOutputs];
        part_pass<C>(s, w, scales, hidden, column, part, v);
#pragma unroll
        for (int i = 0; i < C * kLaneOutputs; ++i) {
            float& to = sum[i / kLaneOutputs][i % kLaneOutputs];
            to        = part == 0 ? v[i / kLaneOutputs][i % kLaneOutputs]
                                  : to + v[i / kLaneOutputs][i % kLaneOutputs];
        }
    }
    if (threadIdx.x < 32) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            store_outputs(o + static_cast<std::int64_t>(column[c]) * kRelu2Hidden +
                              tile * kRelu2DownRows,
                          sum[c]);
        }
    }
}

// Down over column groups: as relu2_decode_down_kernel with every part of an item in one block, o
// of every column into `o` (the merge sums the tokens).
__global__ void __launch_bounds__(kThreads)
    relu2_group_down_kernel(Relu2Source source, const std::uint16_t* __restrict__ hidden, int keys,
                            const std::int32_t* __restrict__ plan, const int2* __restrict__ groups,
                            const std::int32_t* __restrict__ count, float* __restrict__ o) {
    __shared__ DownWork<kGroupColumns> work;
    __shared__ int s_column[kGroup];
    const int tid   = static_cast<int>(threadIdx.x);
    const int items = count[0] * kDownTiles;
    for (int item = static_cast<int>(blockIdx.x); item < items;
         item += static_cast<int>(gridDim.x)) {
        const int tile = item % kDownTiles;
        const GroupItem current =
            group_item(source, plan, keys, groups, item / kDownTiles, min(tid, kGroup - 1));
        const DownWeights w(source, current.index, tile);
        if (tid < current.size) { s_column[tid] = current.column; }
        __syncthreads();
        for (int first = 0; first < current.size; first += kGroupColumns) {
            const int* const column = s_column + first;
            switch (min(current.size - first, kGroupColumns)) {
            case 1:
                group_columns<1>(work, w, hidden, column, tile, o);
                break;
            case 2:
                group_columns<2>(work, w, hidden, column, tile, o);
                break;
            case 3:
                group_columns<3>(work, w, hidden, column, tile, o);
                break;
            default:
                group_columns<4>(work, w, hidden, column, tile, o);
                break;
            }
        }
        __syncthreads(); // s_column is rewritten by the next item
    }
}

// Blocks per SM of the two kernels of a decode call, fewer than fit: the registers left let the
// GDP, FFN and residual kernels of the other stream run beside the experts.
constexpr int kUpBlocksPerSm = 2, kDownBlocksPerSm = 2;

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
           align(columns * kParts * kRelu2Hidden * sizeof(float)) +
           align(static_cast<std::size_t>(kDownTiles) * sizeof(std::uint32_t));
}

void relu2_decode_launch(const Relu2Source& source, const std::uint16_t* x, const std::int32_t* ids,
                         const float* weights, int tokens, int top_k, bool accumulate, void* work,
                         float* out, cudaStream_t stream) {
    const auto columns = static_cast<std::size_t>(tokens) * static_cast<std::size_t>(top_k);
    const auto align   = [](std::size_t v) { return (v + 255) / 256 * 256; };
    auto* base         = static_cast<std::uint8_t*>(work);
    auto* hidden       = reinterpret_cast<std::uint16_t*>(base);
    auto* o            = reinterpret_cast<float*>(base +
                                                  align(columns * kRelu2Intermediate * sizeof(std::uint16_t)));
    auto* done =
        reinterpret_cast<std::uint32_t*>(reinterpret_cast<std::uint8_t*>(o) +
                                         align(columns * kParts * kRelu2Hidden * sizeof(float)));
    const Capacity& cap = capacity();
    const int n         = tokens * top_k;
    const int up_grid   = std::min(n * kUpTiles, cap.up);
    const int down_grid = std::min(n * kDownItems, cap.down);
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
