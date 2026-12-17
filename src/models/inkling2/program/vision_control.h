#pragma once

// The control tables of one image for the Inkling 2 vision tower: the axial RoPE positions of the
// tower's rows and, for every patch, the taps of the position table that the tower resamples to
// the image's grid. They depend on the grid alone.

#include "models/vision/prompt_media.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::inkling2 {

// The tables of an image of `patches` patches, in the patch order of the image processor (tiles of
// merge x merge patches in raster order, each tile's patches in raster order). The tower's rows
// are the class token, then the patches.
struct VisionItemControl {
    std::int32_t patches = 0;
    // I32 [1 + patches, 2], axis-major (ops::rope_axial_2d): positions[t] is row t's patch row and
    // positions[1 + patches + t] its patch column, 1-based; the class token (row 0) is at (0, 0).
    std::vector<std::int32_t> positions;
    // I32 [4, patches] and FP32 [4, patches], the four of a patch side by side: its position
    // embedding is the sum over c of weights[4p + c] times table row taps[4p + c], the bilinear
    // resampling of the position_grid x position_grid table to the image's grid (half-pixel
    // centres, align_corners=False, coordinates clamped to the border), corners (y0, x0),
    // (y0, x1), (y1, x0), (y1, x1). Bit for bit the reference's
    // get_vision_interpolation_indices_and_weights: the same FP32 operations in the same order.
    std::vector<std::int32_t> taps;
    std::vector<float> weights;
};

// The tables of an image of `grid` (temporal 1, height x width patches, both positive multiples of
// `merge`) over a position table of `position_grid` rows per side. Throws std::invalid_argument
// for another grid.
[[nodiscard]] VisionItemControl build_vision_control(const vision::Grid& grid, std::uint32_t merge,
                                                     std::uint32_t position_grid);

} // namespace ninfer::models::inkling2
