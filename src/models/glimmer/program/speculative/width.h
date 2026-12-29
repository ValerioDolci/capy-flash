#pragma once

// How many drafts a round of one row verifies.
//
// With --adaptive-draft N the drafter proposes a block of drafts (of --draft-tokens, or of N while
// the lane's rounds accept many: DrafterChoice::deep) and says how sure it was of each
// (DraftRound); the host then verifies the first k of them, k one of kVerifyDrafts (a graph each).
// At tp 2 every width gives a verified column the same bits, so k moves the time of a round and
// never the text; at tp 1 a near tie can resolve otherwise (round.h).
//
//   chance(i)   that draft i is the text's token when the ones before it are: a logistic function
//               of the product of the drafter's probabilities of the drafts up to i, of the entropy
//               of its choice at i and of the drafts the lane's rounds accept (drafter_tuning.h)
//   value(k)    = token_ms * sum over i <= k of the product of the chances up to i
//                 - column_ms * k
//
// token_ms is the time the lane needs for a token at present and column_ms what one more verified
// draft costs at its context: a draft is verified while the tokens it brings are worth more time
// than its column takes.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::models::glimmer::speculative {

// The drafts per round that have a graph, ascending. The last is the most of a block.
inline constexpr std::array<std::uint32_t, 5> kVerifyDrafts{3, 5, 7, 11, 15};

// How sure the drafter was of a draft, from the softmax over its candidates at the request's
// temperature (at 1 for a greedy one): ln of the draft's probability, and the entropy
// (candidate_selector_path).
struct DraftConfidence {
    float log_probability = 0.0F;
    float entropy         = 0.0F;
};

// What the lane's drafts are worth at present: the time of a token and of one more verified draft,
// in milliseconds (free columns, 0, verify every draft of the extent), and the mean of the drafts
// its rounds accept.
struct WidthPrice {
    double token_ms  = 0.0;
    double column_ms = 0.0;
    double accepted  = 0.0;
};

// The chance that a draft is kept when the drafts before it are: `log_product` is the sum of the
// log probabilities up to it, `entropy` its own, `accepted` the lane's mean.
[[nodiscard]] double keep_chance(double log_product, double entropy, double accepted) noexcept;

// The drafts of the round to verify: the most valuable count (above) among kVerifyDrafts and
// `extent` that is at most `extent` (0 when that is 0).
[[nodiscard]] std::uint32_t choose_drafts(std::span<const DraftConfidence> block,
                                          std::uint32_t extent, const WidthPrice& price) noexcept;

// The index in kVerifyDrafts of the narrowest round that verifies `drafts` (0 .. 15).
[[nodiscard]] std::size_t round_index(std::uint32_t drafts) noexcept;

} // namespace ninfer::models::glimmer::speculative
