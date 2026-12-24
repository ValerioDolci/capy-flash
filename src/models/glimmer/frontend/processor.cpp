#include "models/glimmer/frontend/processor.h"

#include "media/decode/decode.h"
#include "models/glimmer/vision_layout.h"
#include "models/vision/image_resize.h"
#include "models/vision/media_cache.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::frontend {
namespace {

constexpr VisionConfig kTower;
static_assert(kMediaGeometry.merge == kTower.merge_size &&
              kMediaGeometry.patch_features == std::size_t{kTower.patch_temporal} *
                                                   kTower.num_channels * kTower.patch_size *
                                                   kTower.patch_size);
constexpr int kCell = static_cast<int>(kTower.patch_size * kTower.merge_size);

// CPython's hash of a tuple of two non-negative ints (tuplehash, the 64-bit xxHash variant).
std::uint64_t tuple_hash(std::uint64_t first, std::uint64_t second) {
    constexpr std::uint64_t kPrime1 = 11400714785074694791ULL;
    constexpr std::uint64_t kPrime2 = 14029467366897019727ULL;
    constexpr std::uint64_t kPrime5 = 2870177450012600261ULL;
    std::uint64_t hash              = kPrime5;
    for (const std::uint64_t lane : {first, second}) {
        hash += lane * kPrime2;
        hash = std::rotl(hash, 31) * kPrime1;
    }
    hash += 2 ^ (kPrime5 ^ 3527539ULL);
    return hash == ~0ULL ? 1546275796ULL : hash;
}

// The grids in the iteration order of a CPython set they are added to one by one: at most four
// entries, so the table keeps its initial eight slots and a collision follows the perturbed probe.
std::vector<ImageTokens> set_order(std::span<const ImageTokens> grids) {
    std::array<std::optional<ImageTokens>, 8> table;
    for (const ImageTokens& grid : grids) {
        const std::uint64_t hash = tuple_hash(grid.height, grid.width);
        std::uint64_t perturb    = hash;
        std::uint64_t slot       = hash % table.size();
        while (table[slot] && *table[slot] != grid) {
            perturb >>= 5;
            slot = (slot * 5 + 1 + perturb) % table.size();
        }
        table[slot] = grid;
    }
    std::vector<ImageTokens> out;
    for (const auto& entry : table) {
        if (entry) { out.push_back(*entry); }
    }
    return out;
}

vision::Item image_item(ImageTokens tokens) {
    vision::Item item;
    item.modality = vision::Modality::Image;
    item.grid     = {.temporal = 1,
                     .height   = static_cast<std::int32_t>(tokens.height * kTower.merge_size),
                     .width    = static_cast<std::int32_t>(tokens.width * kTower.merge_size)};
    return item;
}

void admit(const vision::MediaInput& input, std::uint32_t max_tokens,
           const media::decode::Policy& policy) {
    if (input.modality != vision::Modality::Image) {
        throw vision::MediaError(vision::MediaErrorKind::InvalidMedia,
                                 "Muse Glimmer accepts images only, not video");
    }
    if (input.resize_policy != ImageResizePolicy::RejectOversized) { return; }
    const media::decode::ImageInfo image = media::decode::inspect_image(*input.bytes, policy);
    const double tokens =
        static_cast<double>(image.height) / kCell * (static_cast<double>(image.width) / kCell);
    if (tokens > max_tokens) {
        throw vision::MediaError(
            vision::MediaErrorKind::InvalidMedia,
            "an image of " + std::to_string(image.width) + "x" + std::to_string(image.height) +
                " pixels takes " + std::to_string(static_cast<std::uint64_t>(std::ceil(tokens))) +
                " merged tokens, above the " + std::to_string(max_tokens) +
                " of one image (--max-vision-tokens), and oversized_image is set to 'error'");
    }
}

// The decoded pixels over white, in place: four bytes per pixel in, three out.
media::decode::Image composite_on_white(media::decode::RgbaImage decoded) {
    std::vector<std::uint8_t>& pixels = decoded.rgba;
    std::size_t out                   = 0;
    for (std::size_t in = 0; in < pixels.size(); in += 4) {
        const int alpha = pixels[in + 3];
        for (std::size_t c = 0; c < 3; ++c) {
            pixels[out++] = static_cast<std::uint8_t>(
                (pixels[in + c] * alpha + 255 * (255 - alpha) + 127) / 255);
        }
    }
    pixels.resize(out);
    return {.width = decoded.width, .height = decoded.height, .rgb = std::move(pixels)};
}

// The payload value of every level.
constexpr std::array<std::uint16_t, 256> kLevelValues = [] {
    std::array<std::uint16_t, 256> out{};
    for (std::size_t level = 0; level < out.size(); ++level) {
        out[level] = vision::bf16_bits((static_cast<float>(level) - 127.5F) / 127.5F);
    }
    return out;
}();

// The patch rows of `image`, whose sides are whole merged tokens, in the order of processor.h.
void write_patches(const media::decode::Image& image, const vision::Grid& grid,
                   std::span<std::uint16_t> out, const PreparationControl& control) {
    const std::vector<std::int32_t> order = vision_patch_order(grid, kTower);
    constexpr std::size_t kFrame          = kMediaGeometry.patch_features / kTower.patch_temporal;
    if (out.size() != order.size() * kMediaGeometry.patch_features) {
        throw std::logic_error("Muse Glimmer patch payload does not match the image's grid");
    }
    const std::size_t stride   = static_cast<std::size_t>(image.width) * 3;
    std::uint16_t* destination = out.data();
    for (std::size_t t = 0; t < order.size(); ++t) {
        if (t % 1024 == 0) { vision::check_preparation_control(control); }
        const auto top  = static_cast<std::size_t>(order[t] / grid.width) * kTower.patch_size;
        const auto left = static_cast<std::size_t>(order[t] % grid.width) * kTower.patch_size;
        const std::uint8_t* corner = image.rgb.data() + top * stride + left * 3;
        std::uint16_t* frame       = destination;
        for (std::size_t c = 0; c < 3; ++c) {
            for (std::size_t y = 0; y < kTower.patch_size; ++y) {
                const std::uint8_t* pixel = corner + y * stride + c;
                for (std::size_t x = 0; x < kTower.patch_size; ++x, pixel += 3) {
                    *destination++ = kLevelValues[*pixel];
                }
            }
        }
        destination = std::copy_n(frame, kFrame, destination);
    }
}

vision::PreparedMedia prepare(const vision::MediaInput& input, std::uint32_t max_tokens,
                              vision::MediaPreparation& preparation) {
    media::decode::Image image =
        composite_on_white(media::decode::decode_image_rgba(*input.bytes, preparation.policy()));
    const ImageTokens tokens = fitted_tokens(image.height, image.width, max_tokens);
    vision::PreparedMedia out;
    out.item = image_item(tokens);
    preparation.claim(out.item);
    const std::size_t patches =
        static_cast<std::size_t>(out.item.grid.height) * out.item.grid.width;
    std::shared_ptr<vision::Payload> payload =
        preparation.allocate_payload(patches * kMediaGeometry.patch_features);
    vision::resize_lanczos(image, static_cast<int>(tokens.height) * kCell,
                           static_cast<int>(tokens.width) * kCell, preparation.control());
    write_patches(image, out.item.grid, payload->mutable_span(), preparation.control());
    out.payload = std::move(payload);
    return out;
}

} // namespace

ImageTokens fitted_tokens(int height, int width, std::uint32_t max_tokens) {
    if (height <= 0 || width <= 0 || max_tokens == 0) {
        throw std::invalid_argument("an image and its token ceiling must be positive");
    }
    double ideal_height = static_cast<double>(height) / kCell;
    double ideal_width  = static_cast<double>(width) / kCell;
    const double ratio  = ideal_width / ideal_height;
    if (ideal_height * ideal_width > max_tokens) {
        ideal_height = std::pow(max_tokens / ratio, 0.5);
        ideal_width  = ideal_height * ratio;
    }
    const auto side = [](double v) { return static_cast<std::uint32_t>(v); };
    const std::array<std::uint32_t, 2> heights{side(std::floor(ideal_height)),
                                               side(std::ceil(ideal_height))};
    const std::array<std::uint32_t, 2> widths{side(std::floor(ideal_width)),
                                              side(std::ceil(ideal_width))};
    std::vector<ImageTokens> grids;
    for (const std::uint32_t h : heights) {
        for (const std::uint32_t w : widths) { grids.push_back({.height = h, .width = w}); }
    }
    const double aspect = static_cast<double>(height) / width;
    std::optional<ImageTokens> best;
    double distance = 0.0;
    for (const ImageTokens& grid : set_order(grids)) {
        if (grid.height == 0 || grid.width == 0 ||
            std::uint64_t{grid.height} * grid.width > max_tokens) {
            continue;
        }
        const double own = std::abs(static_cast<double>(grid.height) / grid.width - aspect);
        if (!best || own < distance) {
            best     = grid;
            distance = own;
        }
    }
    if (best) { return *best; }
    // No side rounds down to a grid within the ceiling only when one is less than one token.
    // Python's round(): half to even.
    const auto rounded = [&](double v) {
        return std::clamp(side(std::nearbyint(v)), 1U, max_tokens);
    };
    return {.height = rounded(ideal_height), .width = rounded(ideal_width)};
}

vision::MediaFamily media_family(std::uint32_t max_tokens) {
    return vision::MediaFamily{
        .admit =
            [max_tokens](const vision::MediaInput& input, const media::decode::Policy& policy) {
                admit(input, max_tokens, policy);
            },
        .inspect =
            [max_tokens](const vision::MediaInput& input, const media::decode::Policy& policy) {
                const media::decode::ImageInfo image =
                    media::decode::inspect_image(*input.bytes, policy);
                return image_item(fitted_tokens(image.height, image.width, max_tokens));
            },
        .prepare =
            [max_tokens](const vision::MediaInput& input, vision::MediaPreparation& preparation) {
                return prepare(input, max_tokens, preparation);
            },
    };
}

} // namespace ninfer::models::glimmer::frontend
