// The Glimmer forward's two instantiations: execution (WorkspaceArena) and workspace sizing
// (WorkspaceLayoutBuilder). Its callers include only the declarations (forward.h), so the member
// definitions compile here once.
#include "models/glimmer/execution/forward.h"

#include "models/glimmer/execution/forward/core.h"
#include "models/glimmer/execution/forward/attention.h"
#include "models/glimmer/execution/forward/ffn.h"
#include "models/glimmer/execution/forward/head.h"
#include "models/glimmer/execution/forward/layer.h"
#include "models/glimmer/execution/forward/overlap.h"

#include <algorithm>

namespace ninfer::models::glimmer::execution {

template class Forward<WorkspaceArena>;
template class Forward<WorkspaceLayoutBuilder>;

std::array<std::int32_t, kMaxPrefillSlices> prefill_slice_widths(std::int32_t max_tokens) noexcept {
    std::array<std::int32_t, kMaxPrefillSlices> widest{};
    for (std::int32_t len = 1; len <= max_tokens; ++len) {
        const PrefillSlices slices = prefill_slices(len);
        for (std::int32_t i = 0; i < slices.count; ++i) {
            auto& width = widest[static_cast<std::size_t>(i)];
            width       = std::max(width, slices.columns(i, len));
        }
    }
    return widest;
}

std::size_t forward_workspace_bytes(const TextConfig& config,
                                    std::array<ForwardRank<WorkspaceArena>, 2> ranks, int width,
                                    ForwardBounds bounds) {
    std::array<WorkspaceLayoutBuilder, 2> builders;
    std::array<ForwardRank<WorkspaceLayoutBuilder>, 2> plan{};
    for (std::size_t r = 0; r < 2; ++r) {
        plan[r].config     = ranks[r].config;
        plan[r].parameters = ranks[r].parameters;
        plan[r].work       = &builders[r];
        plan[r].device     = ranks[r].device;
    }
    // One row of max_tokens columns covers the buffers of every narrower call and of every call of
    // several rows (whose columns are no more than max(max_tokens, max_rows)).
    ForwardBounds planned = bounds;
    planned.max_tokens    = std::max(bounds.max_tokens, bounds.max_rows);
    Forward<WorkspaceLayoutBuilder> forward(config, plan, width, {}, planned);
    forward.run({}, ForwardColumns{planned.max_tokens, 0, bounds.max_logit_columns}, {});
    std::size_t bytes = 0;
    for (int r = 0; r < width; ++r) {
        bytes = std::max(bytes, builders[static_cast<std::size_t>(r)].peak_bytes());
    }
    return bytes;
}

ops::HostExchange::Capacity host_exchange_capacity(std::int32_t hidden, std::int32_t peer_head_rows,
                                                   std::int32_t max_tokens,
                                                   std::int32_t max_logit_columns) {
    ops::HostExchange::Capacity capacity;
    capacity.call_bytes = std::max(
        std::size_t(hidden) * std::size_t(unsliced_columns(max_tokens)) * sizeof(std::uint16_t),
        std::size_t(peer_head_rows) * std::size_t(max_logit_columns) * sizeof(float));
    const auto slices = prefill_slice_widths(max_tokens);
    for (std::size_t lane = 0; lane < slices.size(); ++lane) {
        capacity.lane_bytes[lane] =
            std::size_t(hidden) * std::size_t(slices[lane]) * sizeof(std::uint16_t);
    }
    return capacity;
}

} // namespace ninfer::models::glimmer::execution
