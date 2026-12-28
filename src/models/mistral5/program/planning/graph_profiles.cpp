#include "models/mistral5/program/planning/graph_profiles.h"
#include "models/mistral5/program/internal.h"

#include <algorithm>
#include <array>

namespace ninfer::models::mistral5::detail {
namespace {
// Resource tiers bound inactive attention work; they are not kernel or topology boundaries.
constexpr std::array<std::uint32_t, 7> kCausalVisibleTiers{128,  512,   2048, 4096,
                                                           8192, 16384, 32768};

std::vector<GraphExecutionProfile>
graph_profiles_through(std::uint32_t max_frontier,
                       const std::vector<std::uint32_t>& preferred_ends) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t preferred_end : preferred_ends) {
        if (begin > max_frontier) { break; }
        const std::uint32_t end = std::min(preferred_end, max_frontier);
        out.push_back({begin, end});
        if (end == max_frontier) { return out; }
        begin = end + 1;
    }
    if (begin <= max_frontier) { out.push_back({begin, max_frontier}); }
    return out;
}

std::vector<GraphExecutionProfile> causal_resource_profiles(std::uint32_t capacity,
                                                            std::uint32_t visible_offset) {
    std::vector<std::uint32_t> ends;
    for (const auto visible : kCausalVisibleTiers)
        if (visible >= visible_offset) ends.push_back(visible - visible_offset);
    return graph_profiles_through(capacity - 1, ends);
}

} // namespace

std::vector<GraphExecutionProfile> ordinary_graph_profiles(std::uint32_t capacity) {
    // E+1 is the one-token visible window; the tiers share one topology per exact B.
    return causal_resource_profiles(capacity, 1);
}

std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity,
                                                      std::uint32_t draft_window) {
    if (draft_window == 0) { return {}; }
    return mtp_graph_profiles(capacity, draft_window + 1U, draft_window);
}

std::vector<GraphExecutionProfile> mtp_graph_profiles(std::uint32_t capacity, std::uint32_t width,
                                                      std::uint32_t drafts) {
    if (width < 2 || drafts == 0 || capacity == 0) { return {}; }
    // The final AR call can see E + (width - 1) + drafts (2K for an MTP round of K drafts). Target
    // verify and MTP attention are update-compatible across the resource tiers.
    return causal_resource_profiles(capacity, (width - 1U) + drafts);
}

std::uint64_t draft_policy_widths(bool adaptive, bool lookup, std::uint32_t base,
                                  std::uint32_t more, std::uint32_t widest) {
    std::uint64_t widths = 0;
    const auto add       = [&](std::uint32_t w) {
        if (w <= widest) { widths |= std::uint64_t{1} << w; }
    };
    if (adaptive) {
        // The more drafts at the base window and every wider one. The window never narrows below
        // the base one: a column less saves little of a round, and the families for narrow
        // windows cost expert slots.
        for (std::uint32_t w = base; w <= more; ++w) { add(w); }
    }
    if (lookup) {
        for (const std::uint32_t w : {base + 1U, base + 2U, 8U, 16U, 32U, widest}) {
            if (w > base) { add(w); }
        }
    }
    return widths;
}

std::uint32_t wide_window_drafts(std::uint32_t width, std::uint32_t more_drafts,
                                 std::uint32_t base_drafts) {
    return width > kMaximumMtpDraftTokens + 1U ? base_drafts : more_drafts;
}

std::uint32_t mtp_budget_width(std::uint32_t base_width, std::uint32_t round_columns,
                               std::uint32_t rows) {
    if (round_columns == 0 || rows <= 1 || rows * base_width <= round_columns) {
        return base_width;
    }
    return std::max(2U, round_columns / rows);
}

} // namespace ninfer::models::mistral5::detail
