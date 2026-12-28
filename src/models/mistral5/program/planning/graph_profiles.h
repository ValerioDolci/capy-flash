#pragma once
#include "models/context/decode_graphs.h"
#include "models/mistral5/program/program.h"

namespace ninfer::models::mistral5::detail {

// The decode graph profiles: resource tiers of the visible key count, one node topology.
[[nodiscard]] std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity);
[[nodiscard]] std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                                    std::uint32_t draft_window);
// An MTP round that verifies `width` columns and drafts `drafts` (prompt lookup).
[[nodiscard]] std::vector<GraphExecutionProfile>
mtp_graph_profiles(std::uint32_t capacity, std::uint32_t width, std::uint32_t drafts);
// The draft policy's one-row windows beside the base one, a bit per width: with the adaptive window
// `base`..`more` columns, with prompt lookup base + 1, base + 2, 8, 16, 32 and `widest`, none
// wider than `widest`.
[[nodiscard]] std::uint64_t draft_policy_widths(bool adaptive, bool lookup, std::uint32_t base,
                                                std::uint32_t more, std::uint32_t widest);
// The drafts a round of such a window makes for the next one: a window wider than the MTP can fill
// is a copy that likely goes on, and the next round needs the MTP's first draft alone to check it.
[[nodiscard]] std::uint32_t wide_window_drafts(std::uint32_t width, std::uint32_t more_drafts,
                                               std::uint32_t base_drafts);
// MTP with --round-columns (0 = off): the columns a round of `rows` rows verifies when the base
// window `base_width` passes the budget: the widest that fits, never below two. A one-row round
// keeps the base window.
[[nodiscard]] std::uint32_t mtp_budget_width(std::uint32_t base_width, std::uint32_t round_columns,
                                             std::uint32_t rows);

} // namespace ninfer::models::mistral5::detail
