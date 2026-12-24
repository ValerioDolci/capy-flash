#pragma once

// The few largest logits of every column, for a sampler that runs on the Host: it ranks and draws
// among them instead of reading whole columns.

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops {

/** One candidate of a column. */
struct TopCandidate {
    std::int32_t row = 0;
    float value      = 0.0F;
};

/** The largest vocabulary prefix top_candidates_f32 takes. */
inline constexpr std::int32_t kTopCandidatesMaxDomain = 1 << 20;

/**
 * Op: candidates that hold the largest values of every FP32 column
 *
 * Math / indexing (c < C = logits.ne[1]):
 *   F_c = { v < domain : logits[v,c] finite },  t_c a threshold that at least min(count, |F_c|)
 *   values of F_c reach (>=), S_c = { v in F_c : logits[v,c] >= t_c }.
 *   When |S_c| <= capacity: counts[c] = |S_c| and candidates[0 .. |S_c|, c] are the pairs
 *   (v, logits[v,c]) of S_c in no particular order; so they hold the `count` largest values of the
 *   column, with every row that ties with the last of them. Otherwise counts[c] = -1 and the
 *   column's candidates are unspecified. t_c is a function of the column's values alone.
 *
 * Logical shapes:
 *   logits [physical_rows, C] with physical_rows >= domain >= 1; counts [C]; candidates
 *   TopCandidate [capacity, C] in a byte buffer.
 *
 * Supported domain:
 *   logits contiguous FP32; counts contiguous I32; candidates contiguous, 4-byte aligned; C >= 1;
 *   1 <= count <= 256; capacity >= 1; domain <= kTopCandidatesMaxDomain. counts and candidates may
 *   be device memory or page-locked Host memory.
 *
 * Numeric:
 *   Exact: values are copied.
 *
 * Effects:
 *   Writes counts and candidates; nothing overlaps. No workspace.
 *
 * Execution:
 *   One kernel, stream ordered on `stream`, CUDA Graph capturable, no Host synchronization.
 */
void top_candidates_f32(const Tensor& logits, std::int32_t domain, std::int32_t count,
                        std::int32_t capacity, Tensor& counts, Tensor& candidates,
                        cudaStream_t stream);

} // namespace ninfer::ops
