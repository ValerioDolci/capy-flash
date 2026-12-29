#pragma once

// The 16 best vocabulary rows of the Glimmer output head for a drafter's proposals, through a
// screen of the head.
//
// Beside the NVFP4 head W [V, K] stands one bit per weight, its sign:
//   screen[v,k] = step[v,k/512] * scale[k] * sign(W[v,k]),
// scale[k] the mean |W[:,k]| (over a sample of the rows, relative to its mean over k) and step the
// value that makes the row's error orthogonal to its weights over the 512 (sum W^2 / sum scale
// |W|): the rows that lead are aligned with x, and another step would shift their estimates. The
// screen (23 % of W's bytes) gives an approximate logit of every row; W gives the logits of the
// rows that can lead.
//
// The logits the Op returns are those of W. Which rows it looks at is a statistical choice: it
// misses a row among the 16 best when the screen's error on it, a sum over K rounding errors with
// the deviation 0.6 ||W[v]|| ||x|| / sqrt(K), exceeds the row's distance from the cut. The target
// verifies a drafter's proposals, so a miss costs a proposal, never a token of the text.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kGlimmerHeadScreenColumns = 16; // most columns of one call

struct GlimmerHeadScreen {
    Weight weight;                     // NVFP4 [V, 6656], the caller's
    std::int32_t valid_rows = 0;       // the real rows; the others are never returned
    const void* signs       = nullptr; // [V / 16, 13, 2, 32] uint4 of sign bits
    const void* steps       = nullptr; // BF16 [V / 16, 13, 8, 2]
    const float* scales     = nullptr; // FP32 [6656]
};

// Device bytes of the screen of a head of `rows` rows (101120 or 202240).
[[nodiscard]] std::size_t glimmer_head_screen_bytes(std::int32_t rows);

// Builds the screen of `head` (glimmer_head's operand, on the current device) in `storage` (16-byte
// aligned, glimmer_head_screen_bytes). Load time only: synchronous. The head must outlive it.
[[nodiscard]] GlimmerHeadScreen glimmer_head_screen_build(const Weight& head,
                                                          std::int32_t valid_rows, void* storage);

[[nodiscard]] std::size_t glimmer_head_screen_workspace_bytes(std::int32_t rows,
                                                              std::int32_t columns);

/**
 * Op: the 16 largest raw logits of a rank's vocabulary rows, among the rows its screen keeps
 *
 * Math: a[v,c] = bf16(sum_k W[v,k] x[k,c]) over the rows v < valid_rows whose approximate logit
 * reaches the cut of column c, the largest value found by bisection that the maxima of 128 tiles of
 * 16 rows reach. The 16 largest, ties to the lower id, best first, as (value, first + v) into slot
 * `slot` of pairs; zeros into the other slots (vocab_top16_slots' output, which the sum over the
 * ranks completes). A column without 16 finite approximate logits fills up with (-inf, rows from
 * `first` on).
 *
 * Shapes: x BF16 [6656, C], 1 <= C <= 16; pairs FP32 [2, 16, C, slots].
 *
 * Numeric: the logits accumulate in FP32 and round once to BF16, like glimmer_head's RawBf16. The
 * pairs of a column have the same bits in every call.
 * Workspace: glimmer_head_screen_workspace_bytes(V, C). Capturable, stream-ordered.
 */
void glimmer_head_screen_top16(const GlimmerHeadScreen& screen, const Tensor& x, std::int32_t first,
                               std::int32_t slot, Tensor& pairs, WorkspaceArena& workspace,
                               cudaStream_t stream);

} // namespace ninfer::ops
