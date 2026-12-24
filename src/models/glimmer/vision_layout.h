#pragma once

// The order in which Muse Glimmer's image tower holds an image's patches, and the control tables
// of that order. They depend on the image's grid alone.
//
// The tower's windowed layers attend inside position_grid x position_grid windows laid from the
// grid's corner; those at the right and bottom edges are narrower. The patches are stored window
// by window, the windows of one size side by side (at most four sizes), so that the windows of
// each size are equal consecutive segments. Inside a window the merge x merge blocks follow in
// raster order, and inside a block its patches: a merged token is then four consecutive columns.

#include "models/glimmer/vision_config.h"
#include "models/vision/attention_run.h"
#include "models/vision/prompt_media.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::glimmer {

// Consecutive windows of `length` patches each: patches [first, first + count).
using WindowRun = vision::AttentionRun;

struct VisionLayout {
    std::int32_t patches = 0; // P
    std::vector<WindowRun> windows;
    // I32 [P, 2], axis-major (ops::rope at D96): patch t's column, then (at P + t) its row,
    // 1-based.
    std::vector<std::int32_t> positions;
    // I32 [4, P] and FP32 [4, P]: patch t's position embedding is the sum over c of
    // weights[4t + c] times table row taps[4t + c], the bilinear resampling of the table (rows
    // first) to the image's grid without weight past the table, corners (r0, c0), (r0, c1),
    // (r1, c0), (r1, c1).
    std::vector<std::int32_t> taps;
    std::vector<float> weights;
    // I32 [P / merge²]: the raster index, among the image's merged tokens, of the b-th block.
    std::vector<std::int32_t> merged_raster;
};

// The raster index (row * width + column) of every patch in the tower's order. The grid is
// 1 x height x width patches, both positive multiples of the merge; std::invalid_argument
// otherwise.
[[nodiscard]] std::vector<std::int32_t> vision_patch_order(const vision::Grid& grid,
                                                           const VisionConfig& config);

[[nodiscard]] VisionLayout build_vision_layout(const vision::Grid& grid,
                                               const VisionConfig& config);

} // namespace ninfer::models::glimmer
