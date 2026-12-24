#pragma once

#include "core/tensor.h"
#include "core/arena.h"
#include "ninfer/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

// Capacity for every K/B pair in the inclusive intervals, K=1..15 and B=1..8.
[[nodiscard]] std::size_t candidate_selector_path_workspace_capacity_bytes(std::int32_t min_steps,
                                                                           std::int32_t max_steps,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

// How a positive-temperature row draws its candidate from softmax(edge/temperature).
enum class CandidateDraw : std::uint8_t {
    // One uniform draw per position against the cumulative distribution: independent of the
    // target's draws, for acceptance by rejection.
    Categorical,
    // argmax_c (edge[c]/temperature + gumbel_noise(seed, position, id[c])) (core/gumbel_noise.h):
    // the target's own noise, for a target that draws its token with it (core/host_sampler.h) and
    // keeps a draft when it is that token.
    SharedGumbel,
};

/**
 * Op: candidate_selector_path
 *
 * For K in [1,15] and B in [1,8], the inputs are contiguous candidate_ids I32 [16,K,B],
 * unary_scores FP32 [16,K,B], projected_hidden BF16 [256,K,B], anchors I32 [B],
 * predecessor_codebook and successor_codebook BF16 [256,Vc] (one Vc, the vocabulary's codebook
 * rows: 248320 for the Qwen DFlash2 drafters), base_positions I32 [B], and a device-resident
 * SamplingConfig[B]. Candidate rank is the fastest axis. The 16 candidate ids in each row are
 * distinct, and all candidate and anchor token ids lie in [0,Vc); the registered vocabulary,
 * artifact binding, and candidate producer establish that trusted value contract.
 *
 * Starting with predecessor=anchors[b], each position i in [0,K) computes:
 *
 *   edge[c] = unary_scores[c,i,b]
 *           + sum_r predecessor_codebook[r,predecessor]
 *                   * projected_hidden[r,i,b]
 *                   * successor_codebook[r,candidate_ids[c,i,b]].
 *
 * A row with configs[b].temperature<=0 selects the lowest candidate rank attaining max(edge) and
 * writes its exact one-hot distribution. A positive-temperature row writes the FP32 softmax of
 * edge/temperature, then draws a candidate from it: with CandidateDraw::Categorical by counter key
 * (configs[b].seed,base_positions[b]+i,kSamplePurposeDFlash2Proposal), with
 * CandidateDraw::SharedGumbel as the lowest candidate rank attaining the maximum of
 * edge[c]/temperature + gumbel_noise(configs[b].seed,base_positions[b]+i,candidate_ids[c,i,b]),
 * in FP32. The selected global id is written to drafts[i,b] and becomes the next predecessor. The
 * Op ignores all other SamplingConfig fields and never updates token_counts.
 *
 * drafts is contiguous I32 [K,B] and proposal_q is contiguous FP32 [16,K,B]. `leads`, with
 * CandidateDraw::SharedGumbel only, is contiguous FP32 [K,B]: by how much the selected candidate's
 * score exceeds the best of the other 15, the score being edge[c] at temperature<=0 and
 * edge[c]/temperature + gumbel_noise(..) otherwise (0 on a tie), up to FP32 rounding. All outputs
 * are completely overwritten. Inputs, outputs, codebooks, and the config array must be pairwise
 * non-overlapping. The Op has no persistent state or internal allocation. Caller workspace is
 * transient and must not overlap any input or output.
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, WorkspaceArena& workspace,
                             cudaStream_t stream, CandidateDraw draw = CandidateDraw::Categorical,
                             Tensor* leads = nullptr);

} // namespace ninfer::ops
