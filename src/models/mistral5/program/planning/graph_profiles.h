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
// MTP with --round-columns (0 = off): the columns a round of `rows` rows verifies when the base
// window `base_width` passes the budget: the widest that fits, never below two. A one-row round
// keeps the base window.
[[nodiscard]] std::uint32_t mtp_budget_width(std::uint32_t base_width, std::uint32_t round_columns,
                                             std::uint32_t rows);

} // namespace ninfer::models::mistral5::detail
