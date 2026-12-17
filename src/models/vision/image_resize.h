#pragma once

#include "media/decode/decode.h"
#include "ninfer/types.h"

namespace ninfer::models::vision {

// Resizes `input` to `height` x `width` pixels as torchvision resizes a uint8 image with
// antialiased bicubic interpolation (the Keys/Pillow kernel, a = -0.5): the rows first, then the
// columns, each pass rounded half to even and clamped to 0-255. Checks `control` every 16 rows.
void resize_bicubic(media::decode::Image& input, int height, int width,
                    const PreparationControl& control);

} // namespace ninfer::models::vision
