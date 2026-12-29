#include "models/mistral5/execution/prompt_pass.h"

#include "models/context/planning/prompt_steps.h"

#include <algorithm>
#include <utility>

namespace ninfer::models::mistral5::execution {

namespace {

constexpr std::int64_t kTile = 128; // chunks end on whole tiles where nothing else ends them

std::int64_t parts(std::int64_t columns, std::int64_t part) noexcept {
    return (columns + part - 1) / part;
}

std::int64_t equal_part(std::int64_t columns, std::int64_t count) noexcept {
    return parts(parts(columns, count), kTile) * kTile;
}

} // namespace

std::int32_t widest_pass(const PassWidths& widths) noexcept {
    std::int32_t most = 0;
    for (std::int32_t chunks = 1; chunks <= kMaxPassChunks; ++chunks) {
        most = std::max(most, chunks * widths[static_cast<std::size_t>(chunks - 1)]);
    }
    return std::min(most, kMaxPassColumns);
}

std::int64_t pass_columns(const PassLimits& limits, std::int64_t left) noexcept {
    const std::int64_t most = widest_pass(limits.widths);
    if (left <= most) { return left; }
    const std::int64_t share = equal_part(left, parts(left, most));
    // Not shares too narrow for the chunks they should have.
    return share < std::int64_t{limits.ranks} * kPassChunkColumns ? most : share;
}

PromptChunk cut_prompt_chunk(const PromptRest& prompt, std::int64_t begin, std::int64_t columns) {
    const auto& frontiers  = prompt.rewrite_frontiers;
    std::int64_t end       = begin + columns;
    const auto first       = std::upper_bound(frontiers.begin(), frontiers.end(), begin);
    auto inside_end        = std::lower_bound(first, frontiers.end(), end);
    const bool on_frontier = inside_end != frontiers.end() && *inside_end == end;
    if (end != prompt.end && !on_frontier && first != inside_end) {
        --inside_end; // the new end is a frontier, not a restart
        end = *inside_end;
    }
    PromptChunk chunk{.begin        = static_cast<std::int32_t>(begin),
                      .columns      = static_cast<std::int32_t>(end - begin),
                      .gdp_restarts = {}};
    for (auto it = first; it != inside_end; ++it) {
        chunk.gdp_restarts.push_back(static_cast<std::int32_t>(*it - begin));
    }
    return chunk;
}

std::vector<PromptChunk> next_pass(const PassLimits& limits, const PromptRest& prompt,
                                   std::int64_t most) {
    const std::int64_t end =
        prompt.begin + std::min(most, pass_columns(limits, prompt.end - prompt.begin));
    // The pass in up to `count` chunks: each takes an equal part of what those before it left, no
    // wider than a pass of so many allows.
    const auto divide = [&](std::int32_t count) {
        std::vector<PromptChunk> chunks;
        const std::int64_t widest = limits.widths[static_cast<std::size_t>(count - 1)];
        std::int64_t next         = prompt.begin;
        for (std::int64_t later = count - 1; later >= 0 && next < end; --later) {
            const std::int64_t left  = end - next;
            const std::int64_t least = count == 1 ? 1
                                       : next == prompt.begin
                                           ? std::max(kPassChunkColumns, limits.arena + 1)
                                           : kPassChunkColumns;
            const std::int64_t room  = std::min(widest, left - later * kPassChunkColumns);
            if (room < least) { break; }
            PromptChunk chunk = cut_prompt_chunk(
                prompt, next, std::clamp(equal_part(left, later + 1), least, room));
            if (chunk.columns < least) { break; } // a frontier cuts it too short
            next += chunk.columns;
            chunks.push_back(std::move(chunk));
        }
        return chunks;
    };
    const auto reach = [&](const std::vector<PromptChunk>& chunks) {
        return chunks.empty() ? prompt.begin
                              : std::int64_t{chunks.back().begin} + chunks.back().columns;
    };
    // The fewest chunks that reach the end of the pass or, where rewrite frontiers keep every
    // division short of it, get the farthest.
    std::array<std::int32_t, kMaxPassChunks> counts{1, 2, 3, 4};
    if (limits.ranks == 2) { std::swap(counts[0], counts[1]); }
    std::vector<PromptChunk> best;
    for (const std::int32_t count : counts) {
        if (reach(best) >= end) { break; }
        if (limits.widths[static_cast<std::size_t>(count - 1)] == 0) { continue; }
        std::vector<PromptChunk> chunks = divide(count);
        if (reach(chunks) > reach(best)) { best = std::move(chunks); }
    }
    return best;
}

PrefillStep prefill_step(std::uint32_t begin, std::uint32_t segment, std::uint32_t chunk,
                         std::span<const std::uint32_t> rewrite_frontiers, bool passes) noexcept {
    PrefillStep step{.begin = begin};
    const auto ahead = std::upper_bound(rewrite_frontiers.begin(), rewrite_frontiers.end(), begin);
    if (ahead != rewrite_frontiers.end()) { step.frontier = *ahead; }
    const bool even = passes && (ahead == rewrite_frontiers.end() || *ahead - begin >= segment);
    step.least      = context::prompt_step_tokens(segment, chunk, even);
    step.tokens     = passes ? segment : step.least;
    return step;
}

} // namespace ninfer::models::mistral5::execution
