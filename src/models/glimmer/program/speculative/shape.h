#pragma once

// The shape of a speculative round of several rows. A call of up to kMaxWidth columns gives every
// column the bits of a decode step of its own; a wider one takes other Op routes (the NVFP4 linears
// quantize the activations there), so a round never exceeds it: more rows, fewer drafts each, and
// past kMaxRows no round.

#include <cstddef>
#include <cstdint>

namespace ninfer::models::glimmer::speculative {

inline constexpr std::uint32_t kMaxWidth = 16; // columns of a round, over every row
inline constexpr std::uint32_t kMaxRows  = 4;

// The drafts per row of a round of `rows` rows when a round of one row verifies `drafts`; 0 when no
// round of that many rows exists.
[[nodiscard]] constexpr std::uint32_t round_drafts(std::uint32_t drafts,
                                                   std::size_t rows) noexcept {
    if (rows == 0 || rows > kMaxRows) { return 0; }
    const std::uint32_t most = kMaxWidth / std::uint32_t(rows) - 1U;
    return drafts < most ? drafts : most;
}

// The columns of the widest round of up to `lanes` rows.
[[nodiscard]] constexpr std::uint32_t round_columns(std::uint32_t drafts,
                                                    std::uint32_t lanes) noexcept {
    std::uint32_t widest = 0;
    for (std::uint32_t rows = 1; drafts > 0 && rows <= lanes && rows <= kMaxRows; ++rows) {
        const std::uint32_t columns = rows * (round_drafts(drafts, rows) + 1U);
        widest                      = columns > widest ? columns : widest;
    }
    return widest;
}

} // namespace ninfer::models::glimmer::speculative
