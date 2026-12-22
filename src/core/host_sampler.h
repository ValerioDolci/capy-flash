#pragma once

// The Host sampler over one column of FP32 logits.
//
// The sampling contract of ops::sample (ninfer/ops/sampling.h): penalties from the counts of
// `generated`, then the top_k best tokens (the lower id first on ties; at most `max_candidates`,
// which top_k <= 0 also means), weights exp((v - max) / temperature), min_p, top_p. The draw among
// the tokens the filters keep is argmax_v (v / temperature + gumbel_noise(seed, position, v))
// (core/gumbel_noise.h): the probabilities are the kept weights, renormalized. temperature <= 0
// takes the best token.
//
// A pure function of its operands: the token of a position is the same whether its logits come from
// a decode step or from a column of a verification round, whatever was drafted.

#include "ninfer/types.h"

#include <cstdint>
#include <span>

namespace ninfer {

[[nodiscard]] TokenId sample_host(std::span<const float> logits,
                                  const ResolvedSamplingParameters& sampling,
                                  std::span<const TokenId> generated, std::uint32_t position,
                                  std::int32_t max_candidates);

} // namespace ninfer
