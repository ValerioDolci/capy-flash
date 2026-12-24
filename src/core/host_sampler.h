#pragma once

// The Host sampler over one column of FP32 logits.
//
// The sampling contract of ops::sample (ninfer/ops/sampling.h): penalties from the counts of
// `generated`, then the top_k best tokens (the lower id first on ties; at most the rule's
// `max_candidates`, which top_k <= 0 also means), weights exp((v - max) / temperature), min_p,
// top_p. One draw among the tokens the filters keep, with the kept weights, renormalized, as their
// probabilities (HostDraw). temperature <= 0 takes the best token. With an `allowed` mask (bit
// v % 32 of word v / 32) only its tokens take part, from the ranking on.
//
// A pure function of its operands: the token of a position is the same whether its logits come from
// a decode step or from a column of a verification round, whatever was drafted.
//
// Without penalties and mask the token depends on the top_k best tokens alone, so candidates that
// hold them give the same token as the whole column (sample_host_candidates).

#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <utility>

namespace ninfer {

// How a request's seed and a position give the draw. Another way is another text of the same seed.
enum class HostDraw : std::uint8_t {
    // argmax_v (v / temperature + gumbel_noise(seed, position, v)) (core/gumbel_noise.h): a drafter
    // that adds the same noise to its own scores draws the same token more often.
    Gumbel,
    // One uniform number of (seed, position) on the cumulative weights, best token first.
    InverseCdf,
};

// A model family's sampler: the most tokens top_k keeps, and the draw.
struct HostSamplerRule {
    std::int32_t max_candidates = 64;
    HostDraw draw               = HostDraw::Gumbel;
};

[[nodiscard]] TokenId sample_host(std::span<const float> logits,
                                  const ResolvedSamplingParameters& sampling,
                                  std::span<const TokenId> generated, std::uint32_t position,
                                  const HostSamplerRule& rule,
                                  std::span<const std::uint32_t> allowed = {});

// Whether the choice of `sampling` over a column without a mask is a function of its best tokens
// alone: no penalty moves a token's logit.
[[nodiscard]] bool samples_from_candidates(const ResolvedSamplingParameters& sampling) noexcept;

// sample_host over a column of which `candidates` (token, logit) hold the rule's max_candidates
// best tokens, or every token with a finite logit, in any order. Requires
// samples_from_candidates(sampling).
[[nodiscard]] TokenId sample_host_candidates(std::span<const std::pair<TokenId, float>> candidates,
                                             const ResolvedSamplingParameters& sampling,
                                             std::uint32_t position, const HostSamplerRule& rule);

} // namespace ninfer
