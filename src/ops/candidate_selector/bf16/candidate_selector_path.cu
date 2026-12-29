#include "ops/candidate_selector/bf16/candidate_selector_path_kernels.h"
#include "core/device.h"
#include "core/gumbel_noise.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/sampling_device.cuh"
#include <cuda_bf16.h>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
constexpr int kCandidates = 16, kRank = 256;

struct DeviceArgs {
    const std::int32_t* ids;
    const float* unary;
    const __nv_bfloat16* hidden;
    const std::int32_t* anchors;
    const __nv_bfloat16* predecessor;
    const __nv_bfloat16* successor;
    const std::int32_t* positions;
    const SamplingConfig* configs;
    std::int32_t* drafts;
    float* q;
    int steps;
    float* confidence; // read by the shared draw only; null: not asked for
};

struct alignas(16) SelectorShared {
    __nv_bfloat16 successors[kCandidates * kRank];
    float product[kRank];
    float edge[kCandidates];
    int predecessor, base_position;
    float temperature;
    unsigned long long seed;
};

// The rank whose share of the cumulative distribution holds the position's uniform.
__device__ int draw_categorical(float probability, unsigned long long seed, int position) {
    const int lane = threadIdx.x & 31;
    float uniform =
        lane == 0 ? sampling_uniform(seed, position, kSamplePurposeDFlash2Proposal, 0U) : 0.0F;
    uniform          = __shfl_sync(kFullWarpMask, uniform, 0);
    float cumulative = probability;
#pragma unroll
    for (int offset = 1; offset < kCandidates; offset *= 2) {
        const float previous = __shfl_up_sync(kFullWarpMask, cumulative, offset);
        if (lane >= offset) cumulative += previous;
    }
    const unsigned hits = __ballot_sync(kFullWarpMask, lane < kCandidates && uniform < cumulative);
    return hits ? __ffs(hits) - 1 : kCandidates - 1;
}

// ln p of lane `selected` and the entropy of p, the softmax of the scores that lie `below` their
// maximum (0 at it, negative elsewhere). A score of -inf has p = 0 and no part in the entropy.
__device__ __forceinline__ void write_confidence(float below, int selected, float* confidence) {
    const int lane       = threadIdx.x & 31;
    const float weight   = lane < kCandidates ? __expf(below) : 0.0F;
    const float total    = warp_sum(weight);
    const float spread   = warp_sum(weight > 0.0F ? weight * below : 0.0F) / total;
    const float ln_total = __logf(total);
    if (lane == selected) {
        confidence[0] = below - ln_total;
        confidence[1] = ln_total - spread;
    }
}

// The lowest rank attaining the maximum of `score` (edge / temperature up to a constant of the
// column) plus the target's noise of its token at this position.
__device__ int draw_shared(float score, unsigned long long seed, int position,
                           const std::int32_t* ids) {
    const int lane = threadIdx.x & 31;
    score = lane < kCandidates ? score + gumbel_noise(seed, static_cast<std::uint32_t>(position),
                                                      static_cast<std::uint32_t>(ids[lane]))
                               : -CUDART_INF_F;
    const float best       = warp_max(score);
    const unsigned winners = __ballot_sync(kFullWarpMask, lane < kCandidates && score == best);
    return winners == 0 ? 0 : __ffs(winners) - 1;
}

// The probabilities written here are the same FP32 values consumed by the categorical draw. `ids`
// are the column's candidate ids, read by the draw with the target's noise, which also writes the
// draw's `confidence` when it is asked for.
template <CandidateDraw Draw>
__device__ int draw_rank(float edge, float temperature, unsigned long long seed, int position,
                         const std::int32_t* ids, float* q, float* confidence) {
    const int lane      = threadIdx.x & 31;
    const float maximum = warp_max(edge);
    if (temperature <= 0.0F) {
        const unsigned winners =
            __ballot_sync(kFullWarpMask, lane < kCandidates && edge == maximum);
        const int selected = winners == 0 ? 0 : __ffs(winners) - 1;
        if (lane < kCandidates) q[lane] = lane == selected ? 1.0F : 0.0F;
        if constexpr (Draw == CandidateDraw::SharedGumbel) {
            if (confidence != nullptr) write_confidence(edge - maximum, selected, confidence);
        }
        return selected;
    }
    const float weight      = lane < kCandidates ? __expf((edge - maximum) / temperature) : 0.0F;
    const float probability = weight / warp_sum(weight);
    if (lane < kCandidates) q[lane] = probability;
    if constexpr (Draw == CandidateDraw::SharedGumbel) {
        const float below  = (edge - maximum) / temperature;
        const int selected = draw_shared(below, seed, position, ids);
        if (confidence != nullptr) write_confidence(below, selected, confidence);
        return selected;
    } else {
        return draw_categorical(probability, seed, position);
    }
}

__device__ void score_row(const DeviceArgs& a, int column, SelectorShared& shared) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int token = lane == 0 ? a.ids[column * kCandidates + warp] : 0;
    token     = __shfl_sync(kFullWarpMask, token, 0);
    cp_async<16, Cache::cg>(&shared.successors[warp * kRank + lane * 8],
                            a.successor + static_cast<std::int64_t>(token) * kRank + lane * 8);
    cp_commit();
    // Publish the preceding draw before reading its token. Successor prefetch is independent.
    __syncthreads();
    if (tid < kRank)
        shared.product[tid] =
            __bfloat162float(
                a.predecessor[static_cast<std::int64_t>(shared.predecessor) * kRank + tid]) *
            __bfloat162float(a.hidden[static_cast<std::int64_t>(column) * kRank + tid]);
    cp_wait<0>();
    __syncthreads();
    {
        const int c = warp;
        float sum   = 0;
#pragma unroll
        for (int r = lane; r < kRank; r += 32)
            sum = fmaf(shared.product[r], __bfloat162float(shared.successors[c * kRank + r]), sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) shared.edge[c] = a.unary[column * kCandidates + c] + sum;
    }
    __syncthreads();
}

template <CandidateDraw Draw>
__global__ __launch_bounds__(512, 1) void selector_walk_kernel(DeviceArgs a) {
    __shared__ SelectorShared shared;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, batch = blockIdx.x;
    if (tid == 0) {
        shared.predecessor   = a.anchors[batch];
        shared.base_position = a.positions[batch];
        shared.temperature   = a.configs[batch].temperature;
        shared.seed          = a.configs[batch].seed;
    }
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const int column = batch * a.steps + step;
        score_row(a, column, shared);
        if (warp == 0) {
            const float edge = lane < kCandidates ? shared.edge[lane] : -CUDART_INF_F;
            const int selected =
                draw_rank<Draw>(edge, shared.temperature, shared.seed, shared.base_position + step,
                                a.ids + column * kCandidates, a.q + column * kCandidates,
                                a.confidence != nullptr ? a.confidence + 2 * column : nullptr);
            if (lane == 0) {
                shared.predecessor = a.ids[column * kCandidates + selected];
                a.drafts[column]   = shared.predecessor;
            }
        }
    }
}

// The codebook rows of a column: its candidates' and those of the tokens that may precede them.
struct alignas(16) LatticeShared {
    __nv_bfloat16 predecessors[kCandidates * kRank];
    __nv_bfloat16 successors[kCandidates * kRank];
};

// One block per column: it reads every codebook row the column needs once (the codebooks may be
// Host memory), and warp c scores candidate c behind each predecessor with score_row's arithmetic.
// The first column of a row has one predecessor, its anchor.
__global__ __launch_bounds__(512, 2) void selector_lattice_kernel(DeviceArgs a, float* edges) {
    __shared__ LatticeShared shared;
    const int column = blockIdx.x, step = column % a.steps, batch = column / a.steps;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int predecessors = step == 0 ? 1 : kCandidates;
    const auto load_row    = [&](const __nv_bfloat16* codebook, const std::int32_t* token,
                              __nv_bfloat16* rows) {
        const int id = __shfl_sync(kFullWarpMask, lane == 0 ? *token : 0, 0);
        cp_async<16, Cache::cg>(rows + warp * kRank + lane * 8,
                                   codebook + static_cast<std::int64_t>(id) * kRank + lane * 8);
    };
    if (warp < predecessors)
        load_row(a.predecessor,
                 step == 0 ? a.anchors + batch : a.ids + (column - 1) * kCandidates + warp,
                 shared.predecessors);
    load_row(a.successor, a.ids + column * kCandidates + warp, shared.successors);
    cp_commit();
    float hidden[kRank / 32], successor[kRank / 32];
#pragma unroll
    for (int i = 0; i < kRank / 32; ++i)
        hidden[i] =
            __bfloat162float(a.hidden[static_cast<std::int64_t>(column) * kRank + i * 32 + lane]);
    const float unary = lane == 0 ? a.unary[column * kCandidates + warp] : 0.0F;
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kRank / 32; ++i)
        successor[i] = __bfloat162float(shared.successors[warp * kRank + i * 32 + lane]);
    float* out = edges + static_cast<std::int64_t>(column) * kCandidates * kCandidates + warp;
    for (int p = 0; p < predecessors; ++p) {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < kRank / 32; ++i)
            sum = fmaf(__bfloat162float(shared.predecessors[p * kRank + i * 32 + lane]) * hidden[i],
                       successor[i], sum);
        sum = warp_reduce_sum(sum);
        if (lane == 0) out[p * kCandidates] = unary + sum;
    }
}

template <CandidateDraw Draw>
__global__ __launch_bounds__(32) void selector_lattice_walk_kernel(DeviceArgs a,
                                                                   const float* edges) {
    const int lane = threadIdx.x, batch = blockIdx.x;
    const auto seed         = a.configs[batch].seed;
    const float temperature = a.configs[batch].temperature;
    const int position      = a.positions[batch];
    int predecessor_rank    = 0;
#pragma unroll 1
    for (int step = 0; step < a.steps; ++step) {
        const int column = batch * a.steps + step;
        const float edge =
            lane < kCandidates
                ? edges[(static_cast<std::int64_t>(column) * kCandidates + predecessor_rank) *
                            kCandidates +
                        lane]
                : -CUDART_INF_F;
        int selected =
            draw_rank<Draw>(edge, temperature, seed, position + step, a.ids + column * kCandidates,
                            a.q + column * kCandidates,
                            a.confidence != nullptr ? a.confidence + 2 * column : nullptr);
        predecessor_rank = selected;
        if (lane == 0) a.drafts[column] = a.ids[column * kCandidates + selected];
    }
}

} // namespace

void candidate_selector_path_launch(SelectorRoute route, const Tensor& candidate_ids,
                                    const Tensor& unary_scores, const Tensor& projected_hidden,
                                    const Tensor& anchors, const Tensor& predecessor_codebook,
                                    const Tensor& successor_codebook, const Tensor& base_positions,
                                    const SamplingConfig* configs, CandidateDraw draw,
                                    Tensor& drafts, Tensor& proposal_q, float* confidence,
                                    const SelectorWorkspace& workspace, cudaStream_t stream) {
    const DeviceArgs args{static_cast<const std::int32_t*>(candidate_ids.data),
                          static_cast<const float*>(unary_scores.data),
                          static_cast<const __nv_bfloat16*>(projected_hidden.data),
                          static_cast<const std::int32_t*>(anchors.data),
                          static_cast<const __nv_bfloat16*>(predecessor_codebook.data),
                          static_cast<const __nv_bfloat16*>(successor_codebook.data),
                          static_cast<const std::int32_t*>(base_positions.data),
                          configs,
                          static_cast<std::int32_t*>(drafts.data),
                          static_cast<float*>(proposal_q.data),
                          candidate_ids.ne[1],
                          confidence};
    const bool shared = draw == CandidateDraw::SharedGumbel;
    if (route == SelectorRoute::Direct) {
        const auto walk = shared ? selector_walk_kernel<CandidateDraw::SharedGumbel>
                                 : selector_walk_kernel<CandidateDraw::Categorical>;
        walk<<<candidate_ids.ne[2], 512, 0, stream>>>(args);
    } else {
        auto* edges = static_cast<float*>(workspace.edges.data);
        selector_lattice_kernel<<<args.steps * candidate_ids.ne[2], 512, 0, stream>>>(args, edges);
        CUDA_CHECK(cudaGetLastError());
        const auto walk = shared ? selector_lattice_walk_kernel<CandidateDraw::SharedGumbel>
                                 : selector_lattice_walk_kernel<CandidateDraw::Categorical>;
        walk<<<candidate_ids.ne[2], 32, 0, stream>>>(args, edges);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops::detail
