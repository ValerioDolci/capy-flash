#pragma once

// How many drafts a round of one row verifies.
//
// With --adaptive-draft N the drafter proposes a block of drafts (of --draft-tokens, or of N while
// the lane's rounds accept many: DrafterChoice::deep) and says how far each draw lay above its best
// rival (its lead, DraftRound); the host then verifies the first k of them, k one of kVerifyDrafts
// (a graph each). Every width gives a verified column the same bits, so k
// moves the time of a round and never the text.
//
//   chance(i)   that draft i is the text's token when the ones before it are: a logistic function
//               of its lead, of the least lead so far and of its place in the block
//               (drafter_tuning.h)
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

// The time of a token and of one more verified draft, in milliseconds. Free columns (0) verify
// every draft of the extent.
struct WidthPrice {
    double token_ms  = 0.0;
    double column_ms = 0.0;
};

// The chance that draft `i` of a block is kept when the drafts before it are, from the leads of the
// drafts up to it; `sampled`: the leads are of draws at the request's temperature with the text's
// noise, else of greedy choices.
[[nodiscard]] double keep_chance(std::span<const float> leads, std::size_t i,
                                 bool sampled) noexcept;

// The drafts of the round to verify: the most valuable count (above) among kVerifyDrafts and
// `extent` that is at most `extent` (0 when that is 0).
[[nodiscard]] std::uint32_t choose_drafts(std::span<const float> leads, bool sampled,
                                          std::uint32_t extent, const WidthPrice& price) noexcept;

// The index in kVerifyDrafts of the narrowest round that verifies `drafts` (0 .. 15).
[[nodiscard]] std::size_t round_index(std::uint32_t drafts) noexcept;

} // namespace ninfer::models::glimmer::speculative
