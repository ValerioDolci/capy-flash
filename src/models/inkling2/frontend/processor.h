#pragma once

// The Inkling 2 image processor: one encoded image becomes one Vision item and its patch rows, as
// the reference processor (Inkling2ImageProcessor) and the tower's patch embedding
// (Inkling2VisionEmbeddings) cut it. It is the family's part of the common media preparation
// (models/vision/media_preparation.h).
//
// Pixels. The image is decoded with its alpha channel and every pixel is composited onto a
// checkerboard of 8-pixel cells, 204 where (row / 8 + column / 8) is even and 153 elsewhere:
// channel = (channel * alpha + background * (255 - alpha) + 127) / 255 in integers, so an opaque
// image keeps its values. The image is cut into kTile x kTile tiles, rows = ceil(height / kTile)
// by columns = ceil(width / kTile), its bottom and right edges padded with the level -1 of the
// 0-255 scale. Each level v becomes the BF16 rounding (to nearest, ties to even) of the FP32
// (v - 127.5) / 127.5. Nothing else is resampled, except an image whose grid exceeds the merged
// tokens of one item (--max-vision-tokens): with ImageResizePolicy::RejectOversized it is refused,
// otherwise it is first resized (bicubic, after the compositing) by the largest scale whose grid
// fits.
//
// What the Program and the tower receive (vision::Item and vision::Payload, prompt_media.h):
// - Item: modality Image (a video is refused); grid {temporal 1, height 2 * rows, width
//   2 * columns} in native kPatch x kPatch patches; patch_count P = 4 * rows * columns, without the
//   class token the tower puts in front of each image; one token span of P / 4 prompt rows.
// - Payload: P rows of kMediaGeometry.patch_features = 1200 BF16 values. The rows run over the
//   tiles in raster order and, within a tile, over its four sub-patches (0,0), (0,1), (1,0), (1,1)
//   (sub-row, sub-column): row 4t + 2i + j of tile t = r * columns + c is the native patch at
//   (2r + i, 2c + j) of the grid. A row holds its patch's pixels by pixel row, then pixel column,
//   then channel R, G, B. This is the reference's
//   pixel_values.reshape(-1, 2, 20, 2, 20, 3).transpose(2, 3) in front of the patch embedding, the
//   order of its rope positions and position-embedding taps (block-major over 2 x 2 blocks), and
//   the merger's input: rows 4t..4t+3 make merged token t, which fills prompt row t of the span.

#include "models/vision/media_preparation.h"

#include <cstdint>

namespace ninfer::models::inkling2::frontend {

// The tower's native patch is kPatch x kPatch pixels of three channels; 2 x 2 of them, one tile of
// kTile x kTile pixels, make one merged token.
inline constexpr std::uint32_t kPatch = 20;
inline constexpr std::uint32_t kTile  = 2 * kPatch;
inline constexpr vision::MediaGeometry kMediaGeometry{
    .merge          = 2,
    .patch_features = 3 * kPatch * kPatch,
};

// The processor's part of vision::prepare_media and vision::inspect_media for images of at most
// `max_tokens` merged tokens each (--max-vision-tokens; kDefaultMaxVisionTokens without it).
[[nodiscard]] vision::MediaFamily media_family(std::uint64_t max_tokens);

} // namespace ninfer::models::inkling2::frontend
