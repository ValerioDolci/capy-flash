#include "models/inkling2/program/vision_control.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

// The two taps of index `index` on an axis of `size` patches over a table of `side` rows, and their
// weights: the reference's bilinear axis taps (align_corners=False, border), its FP32 operations
// in its order.
struct AxisTaps {
    std::array<std::int32_t, 2> taps{};
    std::array<float, 2> weights{};
};

AxisTaps axis_taps(std::int32_t index, std::int32_t size, std::int32_t side) {
    const float source =
        (static_cast<float>(index) + 0.5F) * static_cast<float>(side) / static_cast<float>(size) -
        0.5F;
    const float lower = std::floor(source);
    AxisTaps out;
    for (std::size_t offset = 0; offset < 2; ++offset) {
        out.taps[offset] = std::clamp(
            static_cast<std::int32_t>(lower) + static_cast<std::int32_t>(offset), 0, side - 1);
        const float distance = std::fabs(source - lower - static_cast<float>(offset));
        out.weights[offset]  = std::max(1.0F - distance, 0.0F);
    }
    return out;
}

} // namespace

VisionItemControl build_vision_control(const vision::Grid& grid, std::uint32_t merge,
                                       std::uint32_t position_grid) {
    const auto merged = static_cast<std::int32_t>(merge);
    if (merge == 0 || merge > 64 || position_grid == 0 || position_grid > 4096 ||
        grid.temporal != 1 || grid.height <= 0 || grid.width <= 0 || grid.height % merged != 0 ||
        grid.width % merged != 0 ||
        static_cast<std::int64_t>(grid.height) * grid.width >=
            std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(
            "Inkling 2 vision control: an image grid is 1 x height x width patches, both positive "
            "multiples of the merge " +
            std::to_string(merge) + " (got " + std::to_string(grid.temporal) + " x " +
            std::to_string(grid.height) + " x " + std::to_string(grid.width) + ")");
    }
    const std::int32_t height = grid.height;
    const std::int32_t width  = grid.width;
    const auto side           = static_cast<std::int32_t>(position_grid);
    std::vector<AxisTaps> row_taps(static_cast<std::size_t>(height));
    std::vector<AxisTaps> column_taps(static_cast<std::size_t>(width));
    for (std::int32_t y = 0; y < height; ++y) {
        row_taps[static_cast<std::size_t>(y)] = axis_taps(y, height, side);
    }
    for (std::int32_t x = 0; x < width; ++x) {
        column_taps[static_cast<std::size_t>(x)] = axis_taps(x, width, side);
    }

    VisionItemControl out;
    out.patches            = height * width;
    const auto patches     = static_cast<std::size_t>(out.patches);
    const std::size_t rows = patches + 1;
    out.positions.assign(2 * rows, 0);
    out.taps.reserve(4 * patches);
    out.weights.reserve(4 * patches);
    std::size_t row = 1;
    for (std::int32_t tile_y = 0; tile_y < height / merged; ++tile_y) {
        for (std::int32_t tile_x = 0; tile_x < width / merged; ++tile_x) {
            for (std::int32_t inner_y = 0; inner_y < merged; ++inner_y) {
                for (std::int32_t inner_x = 0; inner_x < merged; ++inner_x) {
                    const std::int32_t y      = tile_y * merged + inner_y;
                    const std::int32_t x      = tile_x * merged + inner_x;
                    out.positions[row]        = y + 1;
                    out.positions[rows + row] = x + 1;
                    ++row;
                    const AxisTaps& along_y = row_taps[static_cast<std::size_t>(y)];
                    const AxisTaps& along_x = column_taps[static_cast<std::size_t>(x)];
                    for (std::size_t i = 0; i < 2; ++i) {
                        for (std::size_t j = 0; j < 2; ++j) {
                            out.taps.push_back(along_y.taps[i] * side + along_x.taps[j]);
                            out.weights.push_back(along_y.weights[i] * along_x.weights[j]);
                        }
                    }
                }
            }
        }
    }
    return out;
}

} // namespace ninfer::models::inkling2
