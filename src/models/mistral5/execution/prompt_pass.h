#pragma once

// Which columns of a prompt a prefill call runs, and in which chunks, where the offload backend
// lends a workspace for chunks wider than the Program's arenas. Such a call is one pass
// (Forward::run_pass): its chunks go through the layers together and share one copy of each layer's
// experts. A pass and a chunk have a price that does not depend on their columns (one 16 GB GPU:
// about 1 s and 0.5 s, besides 0.1 ms a column), so a prompt takes as few passes as hold it, of
// equal length, and a pass as few chunks as the workspace allows. At tp 2 a pass takes two chunks
// where it can: their exchanges overlap.

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace ninfer::models::mistral5::execution {

// One pass at most: its chunks, and their columns together (the routing log of a layer holds them,
// 40 bytes a column).
inline constexpr std::int32_t kMaxPassChunks  = 4;
inline constexpr std::int32_t kMaxPassColumns = 32768;

// The narrowest chunk of a pass of several: a narrower one would not use the copies planned ahead
// of its routing (kM5StreamAheadColumns).
inline constexpr std::int32_t kPassChunkColumns = 4096;

// The widest chunks of a pass of one, two, ... that the backend can run now (0: no such pass).
using PassWidths = std::array<std::int32_t, kMaxPassChunks>;

// The most columns of one pass of those widths.
[[nodiscard]] std::int32_t widest_pass(const PassWidths& widths) noexcept;

struct PassLimits {
    PassWidths widths{};
    std::int32_t arena = 0; // the widest chunk on the Program's arenas; those of a pass are wider
    int ranks          = 1;
};

// The columns of the next pass of a prompt with `left` to go: all of them or, where they take more
// passes, an equal share.
[[nodiscard]] std::int64_t pass_columns(const PassLimits& limits, std::int64_t left) noexcept;

// What is left of a prompt: its columns up to the end or to the next split frontier, neither of
// which moves, and the prompt's rewrite frontiers (ascending).
struct PromptRest {
    std::int64_t begin = 0;
    std::int64_t end   = 0;
    std::span<const std::uint32_t> rewrite_frontiers;
};

struct PromptChunk {
    std::int32_t begin   = 0;
    std::int32_t columns = 0;
    // The rewrite frontiers inside it (chunk-relative), where the GDP recurrence restarts.
    std::vector<std::int32_t> gdp_restarts;
};

// The chunk of up to `columns` columns from `begin`. Where only its width would end it, it ends on
// the last rewrite frontier inside it: a stretch between two frontiers that fits a chunk is then
// one GDP piece, whatever the chunks before it.
[[nodiscard]] PromptChunk cut_prompt_chunk(const PromptRest& prompt, std::int64_t begin,
                                           std::int64_t columns);

// The chunks of the next pass, at most `most` columns together.
[[nodiscard]] std::vector<PromptChunk> next_pass(const PassLimits& limits, const PromptRest& prompt,
                                                 std::int64_t most);

// One prefill step from `begin`, `segment` tokens before the next split frontier or the end of the
// prompt: the tokens its calls may take together, and when it ends. The scheduler counts a step for
// every `chunk` tokens, begun or whole, of each stretch between rewrite frontiers
// (context::projected_service_work), and a prompt must not take more: a step ends after that many
// tokens, past a rewrite frontier or, with none ahead, after its equal share of the segment.
// Without passes it is one chunk of that grid.
struct PrefillStep {
    std::uint32_t begin    = 0;
    std::uint32_t tokens   = 0;
    std::uint32_t least    = 0;
    std::uint32_t frontier = std::numeric_limits<std::uint32_t>::max(); // the first one after begin

    [[nodiscard]] bool ends_at(std::uint32_t cursor) const noexcept {
        return cursor - begin >= least || cursor >= frontier;
    }
};

[[nodiscard]] PrefillStep prefill_step(std::uint32_t begin, std::uint32_t segment,
                                       std::uint32_t chunk,
                                       std::span<const std::uint32_t> rewrite_frontiers,
                                       bool passes) noexcept;

} // namespace ninfer::models::mistral5::execution
