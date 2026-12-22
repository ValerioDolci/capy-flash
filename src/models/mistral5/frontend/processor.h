#pragma once

// Mistral 5's image processor (mistral_common's ImageEncoder with the tekken.json image config:
// patch 14, merge 2, max image 1540):
//
//   - The image is RGB; transparent areas become white (alpha composited over white).
//   - Its size for the token count: when max(w, h) > 1540 both sides scale by 1540 / max(w, h),
//     rounded half to even, at least 1. w_tok = ceil(w / 28), h_tok = ceil(h / 28) merged tokens;
//     an image above --max-vision-tokens scales down further until w_tok * h_tok fits.
//   - The pixels are resized from the original size to (28 w_tok) x (28 h_tok) with OpenCV's
//     INTER_AREA on float values (area averaging when both sides shrink, otherwise OpenCV's
//     linear form of INTER_AREA), then x / 255 normalized with the CLIP mean and std.
//   - The prompt rows: per token row w_tok [IMG] then [IMG_BREAK], the last [IMG_BREAK] replaced
//     by [IMG_END]; each row's [IMG] run is one token span of the item.
//
// The payload rows are the tower's patches (14 x 14 x 3, channel-major: c, y, x) in merge-block
// order: the 2x2 blocks in raster order, inside a block (0,0), (0,1), (1,0), (1,1), so rows
// 4t..4t+3 make merged token t, the t-th [IMG] of the image in row-major order.

#include "models/vision/media_preparation.h"

#include <cstdint>

namespace ninfer::models::mistral5::frontend {

inline constexpr std::uint32_t kPatch    = 14;
inline constexpr std::uint32_t kCell     = 2 * kPatch;
inline constexpr std::uint32_t kMaxImage = 1540;
inline constexpr vision::MediaGeometry kMediaGeometry{
    .merge          = 2,
    .patch_features = 3 * kPatch * kPatch,
};

// The token grid of an image of `width` x `height` pixels: w_tok and h_tok.
struct ImageTokens {
    std::uint32_t width  = 0;
    std::uint32_t height = 0;
};

[[nodiscard]] ImageTokens image_tokens(int width, int height, std::uint64_t max_tokens);

// Resizes interleaved float RGB `in` (w x h) to `out` (ow x oh) as OpenCV's INTER_AREA does.
void resize_area(const float* in, int w, int h, float* out, int ow, int oh);

// The processor's part of vision::prepare_media and vision::inspect_media for images of at most
// `max_tokens` merged tokens each (--max-vision-tokens).
[[nodiscard]] vision::MediaFamily media_family(std::uint64_t max_tokens);

} // namespace ninfer::models::mistral5::frontend
