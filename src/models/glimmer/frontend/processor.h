#pragma once

// Muse Glimmer's image processor (the released MuseGlimmerImageProcessor), the family's part of the
// common media preparation (models/vision/media_preparation.h).
//
// Pixels. The image is RGB over white where it is transparent. fitted_tokens picks its grid of
// 28 x 28-pixel merged tokens, and the image is resized to exactly that grid, its aspect ratio
// following it, with Pillow's Lanczos filter on 8-bit values. Each level v becomes the BF16
// rounding (to nearest, ties to even) of the FP32 (v - 127.5) / 127.5.
//
// What the Program and the tower receive (vision::Item and vision::Payload, prompt_media.h):
// - Item: modality Image (a video is refused); grid {temporal 1, height 2 * rows, width
//   2 * columns} in 14 x 14-pixel patches; patch_count P = 4 * rows * columns; one token span of
//   P / 4 prompt rows, the merged tokens in raster order.
// - Payload: P rows of kMediaGeometry.patch_features = 1176 BF16 values in the tower's order
//   (vision_patch_order). A row holds its patch's pixels by channel, then pixel row, then pixel
//   column, and once more: the tower embeds two frames, and an image repeats its one.

#include "models/glimmer/vision_config.h"
#include "models/vision/media_preparation.h"

#include <cstdint>

namespace ninfer::models::glimmer::frontend {

inline constexpr vision::MediaGeometry kMediaGeometry{
    .merge          = 2,
    .patch_features = 2 * 3 * 14 * 14,
};

// Merged tokens along each side of an image.
struct ImageTokens {
    std::uint32_t height = 0;
    std::uint32_t width  = 0;

    bool operator==(const ImageTokens&) const = default;
};

// The reference's smart_resize in units of merged tokens, for an image of `height` x `width` pixels
// and at most `max_tokens`: the grid nearest in aspect ratio to the image among those obtained by
// rounding each ideal side down or up, the sides scaled first by one factor when their product
// exceeds the ceiling. Equally near grids are common (every square image): the reference takes the
// first in the iteration order of a CPython set of tuples, reproduced here. The reference exceeds
// its ceiling for a strip less than one token wide; its long side is cut to the ceiling here.
[[nodiscard]] ImageTokens fitted_tokens(int height, int width, std::uint32_t max_tokens);

// The processor's part of vision::prepare_media and vision::inspect_media for images of at most
// `max_tokens` merged tokens each (--max-vision-tokens, up to the released processor's ceiling).
[[nodiscard]] vision::MediaFamily media_family(std::uint32_t max_tokens);

} // namespace ninfer::models::glimmer::frontend
