#include "models/glimmer/vision_layout.h"

#include "models/vision/axis_taps.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer {
namespace {

struct Order {
    std::vector<std::int32_t> patches; // raster indices
    std::vector<WindowRun> windows;
};

Order tower_order(const vision::Grid& grid, const VisionConfig& config) {
    const auto merge  = static_cast<std::int32_t>(config.merge_size);
    const auto window = static_cast<std::int32_t>(config.position_grid);
    if (grid.temporal != 1 || grid.height <= 0 || grid.width <= 0 || grid.height % merge != 0 ||
        grid.width % merge != 0 ||
        static_cast<std::int64_t>(grid.height) * grid.width >
            std::numeric_limits<std::int32_t>::max() / 4) {
        throw std::invalid_argument(
            "Glimmer vision: an image grid is 1 x height x width patches, both positive multiples "
            "of " +
            std::to_string(merge) + " (got " + std::to_string(grid.temporal) + " x " +
            std::to_string(grid.height) + " x " + std::to_string(grid.width) + ")");
    }
    Order out;
    out.patches.reserve(static_cast<std::size_t>(grid.height) * grid.width);
    const std::int32_t whole_rows = grid.height / window * window;
    const std::int32_t whole_cols = grid.width / window * window;
    // The windows whose rows start in [row0, row1) and columns in [col0, col1), all of one size.
    const auto run = [&](std::int32_t row0, std::int32_t row1, std::int32_t col0,
                         std::int32_t col1) {
        if (row0 == row1 || col0 == col1) { return; }
        const std::int32_t rows  = std::min(window, row1 - row0);
        const std::int32_t cols  = std::min(window, col1 - col0);
        const std::int32_t first = static_cast<std::int32_t>(out.patches.size());
        for (std::int32_t top = row0; top < row1; top += rows) {
            for (std::int32_t left = col0; left < col1; left += cols) {
                for (std::int32_t y = top; y < top + rows; y += merge) {
                    for (std::int32_t x = left; x < left + cols; x += merge) {
                        for (std::int32_t inner = 0; inner < merge * merge; ++inner) {
                            out.patches.push_back((y + inner / merge) * grid.width + x +
                                                  inner % merge);
                        }
                    }
                }
            }
        }
        out.windows.push_back(
            {first, static_cast<std::int32_t>(out.patches.size()) - first, rows * cols});
    };
    run(0, whole_rows, 0, whole_cols);
    run(0, whole_rows, whole_cols, grid.width);
    run(whole_rows, grid.height, 0, whole_cols);
    run(whole_rows, grid.height, whole_cols, grid.width);
    return out;
}

} // namespace

std::vector<std::int32_t> vision_patch_order(const vision::Grid& grid, const VisionConfig& config) {
    return tower_order(grid, config).patches;
}

VisionLayout build_vision_layout(const vision::Grid& grid, const VisionConfig& config) {
    Order order      = tower_order(grid, config);
    const auto merge = static_cast<std::int32_t>(config.merge_size);
    const auto side  = static_cast<std::int32_t>(config.position_grid);
    const auto P     = order.patches.size();
    const auto along = [&](std::int32_t size) {
        std::vector<vision::AxisTaps> out;
        out.reserve(static_cast<std::size_t>(size));
        for (std::int32_t i = 0; i < size; ++i) {
            out.push_back(vision::axis_taps(i, size, side, vision::TapPadding::Zeros));
        }
        return out;
    };
    const auto row_taps    = along(grid.height);
    const auto column_taps = along(grid.width);

    VisionLayout out;
    out.patches = static_cast<std::int32_t>(P);
    out.windows = std::move(order.windows);
    out.positions.resize(2 * P);
    out.taps.reserve(4 * P);
    out.weights.reserve(4 * P);
    out.merged_raster.reserve(P / config.merge_area());
    for (std::size_t t = 0; t < P; ++t) {
        const std::int32_t row    = order.patches[t] / grid.width;
        const std::int32_t column = order.patches[t] % grid.width;
        out.positions[t]          = column + 1;
        out.positions[P + t]      = row + 1;
        const auto& r             = row_taps[static_cast<std::size_t>(row)];
        const auto& c             = column_taps[static_cast<std::size_t>(column)];
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 2; ++j) {
                out.taps.push_back(r.taps[i] * side + c.taps[j]);
                out.weights.push_back(r.weights[i] * c.weights[j]);
            }
        }
        if (t % config.merge_area() == 0) {
            out.merged_raster.push_back(row / merge * (grid.width / merge) + column / merge);
        }
    }
    return out;
}

} // namespace ninfer::models::glimmer
