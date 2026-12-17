#include "models/inkling2/frontend/processor.h"

#include "media/decode/decode.h"
#include "models/vision/image_resize.h"
#include "models/vision/media_cache.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::inkling2::frontend {
namespace {

struct Size {
    int height = 0;
    int width  = 0;
};

std::uint64_t tiles(int pixels) { return (static_cast<std::uint64_t>(pixels) + kTile - 1) / kTile; }

std::uint64_t merged_tokens(Size size) { return tiles(size.height) * tiles(size.width); }

// The size an image is tiled at: its own when its grid fits `max_tokens`, otherwise the largest
// scale whose grid fits. The scale starts at the one of `max_tokens` tiles of area and steps down
// to the next scale that drops a row or a column of tiles until the grid fits.
Size fitted_size(Size image, std::uint64_t max_tokens) {
    if (merged_tokens(image) <= max_tokens) { return image; }
    const double area = static_cast<double>(image.height) * image.width;
    double scale = std::min(1.0, std::sqrt(static_cast<double>(max_tokens) * kTile * kTile / area));
    while (true) {
        const Size size{.height = std::max(1, static_cast<int>(std::lround(image.height * scale))),
                        .width  = std::max(1, static_cast<int>(std::lround(image.width * scale)))};
        const std::uint64_t rows    = tiles(size.height);
        const std::uint64_t columns = tiles(size.width);
        if (rows * columns <= max_tokens) { return size; }
        scale = std::max(static_cast<double>(rows - 1) * kTile / image.height,
                         static_cast<double>(columns - 1) * kTile / image.width);
    }
}

vision::Item image_item(Size size) {
    vision::Item item;
    item.modality = vision::Modality::Image;
    item.grid     = {.temporal = 1,
                     .height   = static_cast<std::int32_t>(tiles(size.height) * 2),
                     .width    = static_cast<std::int32_t>(tiles(size.width) * 2)};
    return item;
}

void admit(const vision::MediaInput& input, std::uint64_t max_tokens,
           const media::decode::Policy& policy) {
    if (input.modality != vision::Modality::Image) {
        throw vision::MediaError(vision::MediaErrorKind::InvalidMedia,
                                 "Inkling 2 accepts images only, not video");
    }
    if (input.resize_policy != ImageResizePolicy::RejectOversized) { return; }
    const media::decode::ImageInfo image = media::decode::inspect_image(*input.bytes, policy);
    const std::uint64_t tokens = merged_tokens({.height = image.height, .width = image.width});
    if (tokens > max_tokens) {
        throw vision::MediaError(
            vision::MediaErrorKind::InvalidMedia,
            "an image of " + std::to_string(image.width) + "x" + std::to_string(image.height) +
                " pixels takes " + std::to_string(tokens) + " merged tokens, above the " +
                std::to_string(max_tokens) +
                " of one image (--max-vision-tokens), and oversized_image is set to 'error'");
    }
}

// The decoded pixels on the checkerboard, in place: four bytes per pixel in, three out.
media::decode::Image composite_on_checkerboard(media::decode::RgbaImage decoded) {
    std::vector<std::uint8_t>& pixels = decoded.rgba;
    std::size_t in                    = 0;
    std::size_t out                   = 0;
    for (int y = 0; y < decoded.height; ++y) {
        for (int x = 0; x < decoded.width; ++x, in += 4) {
            const int alpha      = pixels[in + 3];
            const int background = (y / 8 + x / 8) % 2 == 0 ? 204 : 153;
            for (std::size_t c = 0; c < 3; ++c) {
                pixels[out++] = static_cast<std::uint8_t>(
                    (pixels[in + c] * alpha + background * (255 - alpha) + 127) / 255);
            }
        }
    }
    pixels.resize(out);
    return {.width = decoded.width, .height = decoded.height, .rgb = std::move(pixels)};
}

// The payload value of every level, the pad level -1 first.
constexpr std::array<std::uint16_t, 257> kLevelValues = [] {
    std::array<std::uint16_t, 257> out{};
    for (int level = -1; level <= 255; ++level) {
        out[static_cast<std::size_t>(level + 1)] =
            vision::bf16_bits((static_cast<float>(level) - 127.5F) / 127.5F);
    }
    return out;
}();

// The patch rows of `image` in the order of processor.h.
void write_patches(const media::decode::Image& image, std::span<std::uint16_t> out,
                   const PreparationControl& control) {
    const Size size{.height = image.height, .width = image.width};
    const std::uint64_t rows    = tiles(size.height);
    const std::uint64_t columns = tiles(size.width);
    if (out.size() != rows * columns * 4 * kMediaGeometry.patch_features) {
        throw std::logic_error("Inkling 2 patch payload does not match the image's tiles");
    }
    std::uint16_t* destination = out.data();
    for (std::uint64_t row = 0; row < rows; ++row) {
        vision::check_preparation_control(control);
        for (std::uint64_t column = 0; column < columns; ++column) {
            for (std::uint32_t sub = 0; sub < 4; ++sub) {
                const std::uint64_t top  = row * kTile + sub / 2 * kPatch;
                const std::uint64_t left = column * kTile + sub % 2 * kPatch;
                for (std::uint64_t y = top; y < top + kPatch; ++y) {
                    for (std::uint64_t x = left; x < left + kPatch; ++x) {
                        if (y >= static_cast<std::uint64_t>(size.height) ||
                            x >= static_cast<std::uint64_t>(size.width)) {
                            destination = std::fill_n(destination, 3, kLevelValues[0]);
                            continue;
                        }
                        const std::uint8_t* pixel =
                            image.rgb.data() + (y * static_cast<std::uint64_t>(size.width) + x) * 3;
                        for (int c = 0; c < 3; ++c) {
                            *destination++ = kLevelValues[pixel[c] + 1U];
                        }
                    }
                }
            }
        }
    }
}

vision::PreparedMedia prepare(const vision::MediaInput& input, std::uint64_t max_tokens,
                              vision::MediaPreparation& preparation) {
    media::decode::Image image = composite_on_checkerboard(
        media::decode::decode_image_rgba(*input.bytes, preparation.policy()));
    const Size size = fitted_size({.height = image.height, .width = image.width}, max_tokens);
    vision::PreparedMedia out;
    out.item = image_item(size);
    preparation.claim(out.item);
    const std::size_t patches =
        static_cast<std::size_t>(out.item.grid.height) * out.item.grid.width;
    std::shared_ptr<vision::Payload> payload =
        preparation.allocate_payload(patches * kMediaGeometry.patch_features);
    vision::resize_bicubic(image, size.height, size.width, preparation.control());
    write_patches(image, payload->mutable_span(), preparation.control());
    out.payload = std::move(payload);
    return out;
}

} // namespace

vision::MediaFamily media_family(std::uint64_t max_tokens) {
    return vision::MediaFamily{
        .admit =
            [max_tokens](const vision::MediaInput& input, const media::decode::Policy& policy) {
                admit(input, max_tokens, policy);
            },
        .inspect =
            [max_tokens](const vision::MediaInput& input, const media::decode::Policy& policy) {
                const media::decode::ImageInfo image =
                    media::decode::inspect_image(*input.bytes, policy);
                return image_item(
                    fitted_size({.height = image.height, .width = image.width}, max_tokens));
            },
        .prepare =
            [max_tokens](const vision::MediaInput& input, vision::MediaPreparation& preparation) {
                return prepare(input, max_tokens, preparation);
            },
    };
}

} // namespace ninfer::models::inkling2::frontend
