#pragma once

// The bilinear taps of one axis of a learned position table resampled to an image's grid.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace ninfer::models::vision {

// Taps past the table: clamped to its border with their weight, or without weight (the zero
// padding of a grid_sample).
enum class TapPadding : std::uint8_t { Border, Zeros };

struct AxisTaps {
    std::array<std::int32_t, 2> taps{};
    std::array<float, 2> weights{};
};

// The two taps of index `index` on an axis of `size` patches over a table of `side` rows, and their
// weights: half-pixel centres, align_corners=False. Transformers' _interpolation_axis_taps_weights:
// its FP32 operations in its order.
[[nodiscard]] inline AxisTaps axis_taps(std::int32_t index, std::int32_t size, std::int32_t side,
                                        TapPadding padding) {
    const float source =
        (static_cast<float>(index) + 0.5F) * static_cast<float>(side) / static_cast<float>(size) -
        0.5F;
    const float lower = std::floor(source);
    AxisTaps out;
    for (std::size_t offset = 0; offset < 2; ++offset) {
        const auto tap       = static_cast<std::int32_t>(lower) + static_cast<std::int32_t>(offset);
        out.taps[offset]     = std::clamp(tap, 0, side - 1);
        const float distance = std::fabs(source - lower - static_cast<float>(offset));
        const bool dropped   = padding == TapPadding::Zeros && tap != out.taps[offset];
        out.weights[offset]  = dropped ? 0.0F : std::max(1.0F - distance, 0.0F);
    }
    return out;
}

} // namespace ninfer::models::vision
