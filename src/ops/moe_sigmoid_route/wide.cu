// Implements the wide-call route of include/ninfer/ops/moe_sigmoid_route.h.
//
// One block per 32 columns evaluates every logit of its columns as a register-tiled FP32 product,
// 32 experts per pass, and keeps each column's k best experts as the passes go. A logit keeps the
// arithmetic of the other routes (kernels.cu): lane l of a warp chains its FMAs over h = l,
// l + 32, ... in increasing h from 0, then the 32 lane partials are summed by the same butterfly
// (lane l with lane l ^ 16, then ^ 8, ^ 4, ^ 2, ^ 1), so the same bits. What changes is the work
// around it: a lane carries its chain for 8 experts x 16 columns, the router tile and the columns
// are staged in shared memory (a router value is read once per 32 columns instead of once per
// column), and each butterfly step halves the values a lane carries (each lane ends with 4 logits
// of the 128) instead of summing every logit in every lane. Selection: after each pass, the
// pass's 32 experts are merged into the column's k best so far by their places in the (key, id)
// order of the other routes (larger key first, lower id on an exact tie); the weights as there.
#include "ops/moe_sigmoid_route/wide.h"

#include "ops/moe_sigmoid_route/router_value.cuh"

#include "core/device.h"
#include "ninfer/ops/moe_sigmoid_route.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/launcher/kernel_attr_once.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kColumns     = 32; // columns per block
constexpr int kPassExperts = 32; // experts per pass
constexpr int kChunk       = 64; // h per stage: two per lane
constexpr int kStages      = 4;
constexpr int kWarps       = 8; // 4 expert groups x 2 column groups
constexpr int kThreads     = kWarps * 32;
constexpr int kLaneExperts = 8;
constexpr int kLaneColumns = 16;
constexpr int kLaneValues  = kLaneExperts * kLaneColumns;
constexpr int kMaxExperts  = 512;
constexpr int kMaxTopK     = 32;                    // one kept expert per lane
constexpr int kStageW      = kPassExperts * kChunk; // router values: [expert][h]
constexpr int kRawRow      = kChunk * 2 + 32;       // bytes of a column's h in a raw input stage
constexpr int kStageRaw    = kColumns * kRawRow;    // bytes: [column][h] as in x
constexpr int kPairRow     = kChunk + 4;            // words of a column pair's h
constexpr int kStagePair   = (kColumns / 2) * kPairRow; // words: [column pair][h], two BF16 each
constexpr int kPassRow     = kPassExperts + 1;          // floats of a column's logits in a pass

static_assert(kPassExperts == 4 * kLaneExperts && kColumns == 2 * kLaneColumns);
static_assert(kPassExperts * (kChunk / 8) == kThreads);   // 8 router values per thread
static_assert(kColumns * (kChunk / 8) == kThreads);       // one input copy per thread
static_assert((kColumns / 2) * (kChunk / 4) == kThreads); // four interleaved h per thread
static_assert(kRawRow % 16 == 0 && kPairRow % 4 == 0);

// Dynamic shared memory: router stages, raw input stages, two interleaved input buffers, a pass's
// logits [kColumns][kPassRow], and the kept experts' keys, ids and scores [kColumns][kMaxTopK].
template <class Router>
constexpr std::size_t kStagesBytes =
    static_cast<std::size_t>(kStages) * (kStageW * sizeof(Router) + kStageRaw);
constexpr std::size_t kPairsBytes = 2 * static_cast<std::size_t>(kStagePair) * 4;
constexpr std::size_t kPassBytes  = static_cast<std::size_t>(kColumns) * kPassRow * 4;
constexpr std::size_t kKeptBytes  = 3 * static_cast<std::size_t>(kColumns) * kMaxTopK * 4;
template <class Router>
constexpr std::size_t kSharedBytes = kStagesBytes<Router> + kPairsBytes + kPassBytes + kKeptBytes;

// (key, id) order of the selection: larger key first, lower id on an exact tie. id < 0 = empty.
__device__ __forceinline__ bool better(float key, int id, float best_key, int best_id) {
    if (id < 0) { return false; }
    if (best_id < 0) { return true; }
    return key > best_key || (key == best_key && id < best_id);
}

// One butterfly step over the Count values a lane carries: lanes l and l ^ Offset swap halves and
// each keeps the sum of its half (own value + partner's value, the butterfly's addition).
template <int Offset, int Count>
__device__ __forceinline__ void halve(float (&a)[kLaneValues], bool upper) {
#pragma unroll
    for (int i = 0; i < Count / 2; ++i) {
        const float send = upper ? a[i] : a[i + Count / 2];
        const float keep = upper ? a[i + Count / 2] : a[i];
        a[i]             = keep + __shfl_xor_sync(kFullWarpMask, send, Offset);
    }
}

struct Kept {
    float* key;   // [kColumns][kMaxTopK]
    int* id;      // [kColumns][kMaxTopK]
    float* score; // [kColumns][kMaxTopK]
};

// Merges pass `pass`'s 32 experts of column `col` (lane l: expert 32 pass + l) into the column's
// `kept` best ones (lane j < kept holds the j-th), warp-wide. The places: a kept expert moves down
// by the newcomers before it; a newcomer's place is the count of kept experts and newcomers before
// it. A newcomer enters only before the k-th kept expert, so every newcomer that does not is
// after every one that does.
__device__ __forceinline__ void merge_pass(const Kept& kept_list, const float* pass_logits,
                                           const float* __restrict__ bias, int col, int pass,
                                           int kept, int top_k, int lane) {
    const int e   = pass * kPassExperts + lane;
    const float s = 1.0F / (1.0F + expf(-pass_logits[col * kPassRow + lane]));
    const float k = s + bias[e];
    float* keys   = kept_list.key + col * kMaxTopK;
    int* idents   = kept_list.id + col * kMaxTopK;
    float* scores = kept_list.score + col * kMaxTopK;
    float own_key = 0.0F, own_score = 0.0F;
    int own_id = -1;
    if (lane < kept) {
        own_key   = keys[lane];
        own_id    = idents[lane];
        own_score = scores[lane];
    }
    bool enters = true;
    if (kept == top_k) {
        enters = better(k, e, __shfl_sync(kFullWarpMask, own_key, top_k - 1),
                        __shfl_sync(kFullWarpMask, own_id, top_k - 1));
    }
    const unsigned entering = __ballot_sync(kFullWarpMask, enters);
    if (entering == 0) { return; }
    int place = 0, own_place = lane;
    for (int j = 0; j < kept; ++j) {
        const float kj = __shfl_sync(kFullWarpMask, own_key, j);
        const int ij   = __shfl_sync(kFullWarpMask, own_id, j);
        place += better(kj, ij, k, e) ? 1 : 0;
        const unsigned before = __ballot_sync(kFullWarpMask, enters && better(k, e, kj, ij));
        if (lane == j) { own_place = j + __popc(before); }
    }
    for (unsigned m = entering; m != 0; m &= m - 1) {
        const int other = __ffs(static_cast<int>(m)) - 1;
        const float ko  = __shfl_sync(kFullWarpMask, k, other);
        place += better(ko, pass * kPassExperts + other, k, e) ? 1 : 0;
    }
    __syncwarp();
    if (lane < kept && own_place < top_k) {
        keys[own_place]   = own_key;
        idents[own_place] = own_id;
        scores[own_place] = own_score;
    }
    if (enters && place < top_k) {
        keys[place]   = k;
        idents[place] = e;
        scores[place] = s;
    }
    __syncwarp();
}

template <class Router>
__global__ void __launch_bounds__(kThreads, 1)
    moe_sigmoid_route_wide_kernel(const __nv_bfloat16* __restrict__ x,
                                  const Router* __restrict__ router, const float* __restrict__ bias,
                                  std::int32_t hidden, std::int32_t experts, std::int32_t top_k,
                                  float route_scale, std::int32_t* __restrict__ ids,
                                  float* __restrict__ weights,
                                  const std::int32_t* __restrict__ valid_columns,
                                  std::int32_t lane_width, std::int32_t columns) {
    extern __shared__ __align__(16) unsigned char wide_shared[];
    auto* stage_w     = reinterpret_cast<Router*>(wide_shared);           // [kStages][E'][h]
    auto* stage_raw   = wide_shared + kStages * kStageW * sizeof(Router); // [kStages][t][h]
    auto* after       = wide_shared + kStagesBytes<Router>;
    auto* pairs       = reinterpret_cast<std::uint32_t*>(after); // [2][t/2][h]
    auto* pass_logits = reinterpret_cast<float*>(after + kPairsBytes);
    auto* kept_base   = after + kPairsBytes + kPassBytes;
    const Kept kept_list{reinterpret_cast<float*>(kept_base),
                         reinterpret_cast<int*>(kept_base + kColumns * kMaxTopK * 4),
                         reinterpret_cast<float*>(kept_base + 2 * kColumns * kMaxTopK * 4)};

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int we = warp >> 1, wt = warp & 1; // expert group, column group
    const int c0     = static_cast<int>(blockIdx.x) * kColumns;
    const int n      = min(kColumns, columns - c0);
    const int chunks = (experts / kPassExperts) * (hidden / kChunk);

    // The columns this warp selects for (col = warp + kWarps i): routed or not.
    unsigned routes = 0;
    for (int i = 0; i < kColumns / kWarps; ++i) {
        const int col = warp + kWarps * i, t = c0 + col;
        if (col < n && (valid_columns == nullptr || t % lane_width < valid_columns[t / lane_width]))
            routes |= 1U << i;
    }

    // Router: every thread copies 8 values of one expert row per chunk, in 16-byte segments.
    constexpr int kSegment = 16 / sizeof(Router);
    const int w_e = static_cast<int>(threadIdx.x) >> 3, w_seg = static_cast<int>(threadIdx.x) & 7;
    const Router* w_src = router + static_cast<std::int64_t>(w_e) * hidden + kSegment * w_seg;
    // Input: every thread copies 8 h of one column per chunk as in x (columns past the call read
    // as zero); one chunk ahead of the products, every thread interleaves 4 h of two columns, so
    // that word i of a column pair holds h i of the even column (low half) and of the odd one.
    const int x_t = static_cast<int>(threadIdx.x) >> 3, x_seg = static_cast<int>(threadIdx.x) & 7;
    const bool x_live = x_t < n;
    const __nv_bfloat16* x_src =
        x + static_cast<std::int64_t>(c0 + (x_live ? x_t : 0)) * hidden + 8 * x_seg;
    const int p_pair = static_cast<int>(threadIdx.x) >> 4;
    const int p_h    = 4 * (static_cast<int>(threadIdx.x) & 15);

    // The next chunk to copy, as (pass, h offset); advanced by every issue.
    int issue_pass = 0, issue_h = 0;
    const auto issue = [&](unsigned stage) {
        const Router* w =
            w_src + static_cast<std::int64_t>(issue_pass) * kPassExperts * hidden + issue_h;
        Router* dst_w = stage_w + stage * kStageW + w_e * kChunk + kSegment * w_seg;
#pragma unroll
        for (int i = 0; i < kChunk; i += 8 * kSegment) {
            cp_async<16, Cache::cg>(dst_w + i, w + i);
        }
        cp_async_zfill<16, Cache::cg>(stage_raw + stage * kStageRaw + x_t * kRawRow + 16 * x_seg,
                                      x_src + issue_h, x_live ? 16 : 0);
        issue_h += kChunk;
        if (issue_h == hidden) {
            issue_h = 0;
            ++issue_pass;
        }
    };
    const auto interleave = [&](unsigned stage, unsigned parity) {
        const unsigned char* raw = stage_raw + stage * kStageRaw + 2 * p_pair * kRawRow + 2 * p_h;
        const uint2 a            = *reinterpret_cast<const uint2*>(raw);
        const uint2 b            = *reinterpret_cast<const uint2*>(raw + kRawRow);
        *reinterpret_cast<uint4*>(pairs + parity * kStagePair + p_pair * kPairRow + p_h) =
            make_uint4(__byte_perm(a.x, b.x, 0x5410), __byte_perm(a.x, b.x, 0x7632),
                       __byte_perm(a.y, b.y, 0x5410), __byte_perm(a.y, b.y, 0x7632));
    };
    // Merges the pass whose logits are in pass_logits into every routed column of this warp.
    const auto merge = [&](int pass) {
        const int kept = min(top_k, pass * kPassExperts);
        for (int i = 0; i < kColumns / kWarps; ++i) {
            if ((routes >> i) & 1U) {
                merge_pass(kept_list, pass_logits, bias, warp + kWarps * i, pass, kept, top_k,
                           lane);
            }
        }
    };

    float acc[kLaneValues];
#pragma unroll
    for (int i = 0; i < kLaneValues; ++i) { acc[i] = 0.0F; }

    // The copies run kStages - 1 chunks ahead of the products; chunk q + 1 is interleaved in
    // iteration q, after the barrier by which its copies have landed (chunk 0 before the loop).
    // A pass's logits are merged after the next barrier.
#pragma unroll
    for (int q = 0; q < kStages - 1; ++q) {
        if (q < chunks) { issue(static_cast<unsigned>(q)); }
        cp_commit();
    }
    cp_wait<kStages - 2>();
    __syncthreads();
    interleave(0, 0);

    int chunk_h = 0, pass = 0, pending = -1; // the chunk of the products; the pass to merge
    for (unsigned q = 0; q < static_cast<unsigned>(chunks); ++q) {
        cp_wait<kStages - 3>();
        __syncthreads();
        if (pending >= 0) {
            merge(pending);
            pending = -1;
        }
        if (q + kStages - 1 < static_cast<unsigned>(chunks)) { issue((q + kStages - 1) % kStages); }
        cp_commit();
        if (q + 1 < static_cast<unsigned>(chunks)) { interleave((q + 1) % kStages, (q + 1) & 1); }

#pragma unroll
        for (int step = 0; step < kChunk / 32; ++step) {
            const Router* ws =
                stage_w + (q % kStages) * kStageW + kLaneExperts * we * kChunk + 32 * step + lane;
            const std::uint32_t* xs = pairs + (q & 1) * kStagePair +
                                      (kLaneColumns / 2) * wt * kPairRow + 32 * step + lane;
            float w[kLaneExperts];
#pragma unroll
            for (int j = 0; j < kLaneExperts; ++j) { w[j] = router_value(ws[j * kChunk]); }
#pragma unroll
            for (int c = 0; c < kLaneColumns / 2; ++c) {
                const std::uint32_t u = xs[c * kPairRow];
                const float even      = __uint_as_float(u << 16);
                const float odd       = __uint_as_float(u & 0xffff0000U);
#pragma unroll
                for (int j = 0; j < kLaneExperts; ++j) {
                    acc[j * kLaneColumns + 2 * c] = fmaf(w[j], even, acc[j * kLaneColumns + 2 * c]);
                    acc[j * kLaneColumns + 2 * c + 1] =
                        fmaf(w[j], odd, acc[j * kLaneColumns + 2 * c + 1]);
                }
            }
        }

        chunk_h += kChunk;
        if (chunk_h == hidden) {
            // Lane l keeps value 4 * rev5(l) + i (i < 4) of its 8 x 16 tile: expert 4 b4 + 2 b3 +
            // b2, column 8 b1 + 4 b0 + i, with b4..b0 the bits of l.
            halve<16, 128>(acc, (lane & 16) != 0);
            halve<8, 64>(acc, (lane & 8) != 0);
            halve<4, 32>(acc, (lane & 4) != 0);
            halve<2, 16>(acc, (lane & 2) != 0);
            halve<1, 8>(acc, (lane & 1) != 0);
            const int expert = kLaneExperts * we + 4 * ((lane >> 4) & 1) + 2 * ((lane >> 3) & 1) +
                               ((lane >> 2) & 1);
            const int column = kLaneColumns * wt + 8 * ((lane >> 1) & 1) + 4 * (lane & 1);
#pragma unroll
            for (int i = 0; i < 4; ++i) { pass_logits[(column + i) * kPassRow + expert] = acc[i]; }
#pragma unroll
            for (int i = 0; i < kLaneValues; ++i) { acc[i] = 0.0F; }
            pending = pass;
            chunk_h = 0;
            ++pass;
        }
    }
    cp_wait<0>();
    __syncthreads();
    if (pending >= 0) { merge(pending); }

    // Weights: one warp per column, the kept experts in their (key, id) order.
    for (int i = 0; i < kColumns / kWarps; ++i) {
        const int col = warp + kWarps * i;
        if (col >= n) { break; }
        const int t           = c0 + col;
        std::int32_t* out_ids = ids + static_cast<std::int64_t>(t) * top_k;
        float* out_weights    = weights + static_cast<std::int64_t>(t) * top_k;
        if (((routes >> i) & 1U) == 0) {
            for (int j = lane; j < top_k; j += 32) {
                out_ids[j]     = -1;
                out_weights[j] = 0.0F;
            }
            continue;
        }
        if (lane == 0) {
            const float* scores = kept_list.score + col * kMaxTopK;
            const int* idents   = kept_list.id + col * kMaxTopK;
            float total         = 0.0F;
            for (int j = 0; j < top_k; ++j) { total += scores[j]; }
            const float denominator = total + 1e-20F;
            for (int j = 0; j < top_k; ++j) {
                out_ids[j]     = idents[j];
                out_weights[j] = scores[j] / denominator * route_scale;
            }
        }
    }
}

template <class Router>
void launch_wide(const Tensor& x, const Tensor& router, const Tensor& bias, std::int32_t top_k,
                 float route_scale, Tensor& ids, Tensor& weights, const std::int32_t* valid_columns,
                 std::int32_t lane_width, cudaStream_t stream) {
    const std::int32_t hidden = x.ne[0], columns = x.ne[1], experts = router.ne[1];
    static FuncAttrPerDevice attribute;
    attribute.ensure(moe_sigmoid_route_wide_kernel<Router>,
                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                     static_cast<int>(kSharedBytes<Router>));
    const auto blocks = static_cast<unsigned>((columns + kColumns - 1) / kColumns);
    moe_sigmoid_route_wide_kernel<Router><<<blocks, kThreads, kSharedBytes<Router>, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const Router*>(router.data),
        static_cast<const float*>(bias.data), hidden, experts, top_k, route_scale,
        static_cast<std::int32_t*>(ids.data), static_cast<float*>(weights.data), valid_columns,
        lane_width, columns);
    CUDA_CHECK(cudaGetLastError());
}

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

} // namespace

bool moe_sigmoid_route_wide_admits(const Tensor& x, const Tensor& router, std::int32_t top_k) {
    const std::int32_t hidden = x.ne[0], experts = router.ne[1];
    // Two chunks per pass at least: a pass's logits are merged before the next pass writes its.
    return hidden % kChunk == 0 && hidden >= 2 * kChunk && experts % kPassExperts == 0 &&
           experts <= kMaxExperts && top_k <= kMaxTopK && aligned16(x.data) &&
           aligned16(router.data);
}

void moe_sigmoid_route_wide_launch(const Tensor& x, const Tensor& router, const Tensor& bias,
                                   std::int32_t top_k, float route_scale, Tensor& ids,
                                   Tensor& weights, const std::int32_t* valid_columns,
                                   std::int32_t lane_width, cudaStream_t stream) {
    const auto launch =
        router.dtype == DType::BF16 ? launch_wide<__nv_bfloat16> : launch_wide<float>;
    launch(x, router, bias, top_k, route_scale, ids, weights, valid_columns, lane_width, stream);
}

} // namespace ninfer::ops::detail
