#include "models/mistral5/frontend/processor.h"

#include "media/decode/decode.h"
#include "models/vision/media_cache.h"
#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5::frontend {
namespace {

constexpr float kMean[3] = {0.48145466F, 0.4578275F, 0.40821073F};
constexpr float kStd[3]  = {0.26862954F, 0.26130258F, 0.27577711F};

// Python's round(): half to even.
int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

std::uint32_t cells(int pixels) { return static_cast<std::uint32_t>((pixels - 1) / kCell + 1); }

vision::Item image_item(ImageTokens tokens) {
    vision::Item item;
    item.modality = vision::Modality::Image;
    item.grid     = {.temporal = 1,
                     .height   = static_cast<std::int32_t>(tokens.height * 2),
                     .width    = static_cast<std::int32_t>(tokens.width * 2)};
    return item;
}

void require_image(const vision::MediaInput& input) {
    if (input.modality != vision::Modality::Image) {
        throw vision::MediaError(vision::MediaErrorKind::InvalidMedia,
                                 "Mistral 5 accepts images only, not video");
    }
}

// One axis of OpenCV's area resize: the source pixels and weights of each output pixel.
struct Tap {
    int source;
    float weight;
};

// cv::resize INTER_AREA when the image shrinks along both axes: computeResizeAreaTab.
// The scales are OpenCV's: scale = 1 / (out / in), which rounds unlike in / out where d * scale
// is an integer.
std::vector<std::vector<Tap>> area_taps(int in, int out) {
    const double scale = 1.0 / (static_cast<double>(out) / in);
    std::vector<std::vector<Tap>> taps(static_cast<std::size_t>(out));
    for (int d = 0; d < out; ++d) {
        const double f1         = d * scale;
        const double f2         = f1 + scale;
        const double cell_width = std::min(scale, in - f1);
        int s1                  = static_cast<int>(std::ceil(f1));
        int s2                  = static_cast<int>(std::floor(f2));
        s2                      = std::min(s2, in - 1);
        s1                      = std::min(s1, s2);
        auto& t                 = taps[static_cast<std::size_t>(d)];
        if (s1 - f1 > 1e-3) {
            t.push_back({s1 - 1, static_cast<float>((s1 - f1) / cell_width)});
        }
        for (int s = s1; s < s2; ++s) { t.push_back({s, static_cast<float>(1.0 / cell_width)}); }
        if (f2 - s2 > 1e-3) {
            t.push_back({s2, static_cast<float>(std::min(std::min(f2 - s2, 1.0), cell_width) /
                                                cell_width)});
        }
    }
    return taps;
}

// cv::resize INTER_AREA otherwise: the linear kernel with OpenCV's area coefficients.
std::vector<std::vector<Tap>> area_linear_taps(int in, int out) {
    const double inv_scale = static_cast<double>(out) / in;
    const double scale     = 1.0 / inv_scale;
    std::vector<std::vector<Tap>> taps(static_cast<std::size_t>(out));
    for (int d = 0; d < out; ++d) {
        int s   = static_cast<int>(std::floor(d * scale));
        float f = static_cast<float>((d + 1) - (s + 1) * inv_scale);
        f       = f <= 0 ? 0.0F : f - std::floor(f);
        if (s < 0) {
            f = 0;
            s = 0;
        }
        if (s >= in - 1) {
            f = 0;
            s = in - 1;
        }
        auto& t = taps[static_cast<std::size_t>(d)];
        t.push_back({s, 1.0F - f});
        if (f != 0.0F) { t.push_back({s + 1, f}); }
    }
    return taps;
}

ImageTokens fitted_tokens(int width, int height, std::uint64_t max_tokens) {
    double w = width, h = height;
    const double ratio = std::max(h / kMaxImage, w / kMaxImage);
    if (ratio > 1) {
        w = std::max(round_even(w / ratio), 1);
        h = std::max(round_even(h / ratio), 1);
    }
    ImageTokens tokens{cells(static_cast<int>(w)), cells(static_cast<int>(h))};
    // Above the ceiling of one image: scale down until the grid fits.
    double scale = 1.0;
    while (static_cast<std::uint64_t>(tokens.width) * tokens.height > max_tokens) {
        scale *= 0.98;
        tokens = {cells(std::max(1, static_cast<int>(w * scale))),
                  cells(std::max(1, static_cast<int>(h * scale)))};
    }
    return tokens;
}

void admit(const vision::MediaInput& input, std::uint64_t max_tokens,
           const media::decode::Policy& policy) {
    require_image(input);
    if (input.resize_policy != ImageResizePolicy::RejectOversized) { return; }
    const media::decode::ImageInfo image = media::decode::inspect_image(*input.bytes, policy);
    const ImageTokens own                = fitted_tokens(image.width, image.height, ~0ULL);
    const std::uint64_t tokens           = std::uint64_t(own.width) * own.height;
    if (tokens > max_tokens) {
        throw vision::MediaError(
            vision::MediaErrorKind::InvalidMedia,
            "an image of " + std::to_string(image.width) + "x" + std::to_string(image.height) +
                " pixels takes " + std::to_string(tokens) + " merged tokens, above the " +
                std::to_string(max_tokens) +
                " of one image (--max-vision-tokens), and oversized_image is set to 'error'");
    }
}

vision::PreparedMedia prepare(const vision::MediaInput& input, std::uint64_t max_tokens,
                              vision::MediaPreparation& preparation) {
    require_image(input);
    media::decode::RgbaImage decoded = media::decode::decode_image_rgba(*input.bytes,
                                                                        preparation.policy());
    const int w = decoded.width, h = decoded.height;
    const ImageTokens tokens = fitted_tokens(w, h, max_tokens);
    vision::PreparedMedia out;
    out.item = image_item(tokens);
    preparation.claim(out.item);
    const int ow = static_cast<int>(tokens.width * kCell), oh = static_cast<int>(tokens.height * kCell);
    const std::size_t patches = static_cast<std::size_t>(out.item.grid.height) * out.item.grid.width;
    std::shared_ptr<vision::Payload> payload =
        preparation.allocate_payload(patches * kMediaGeometry.patch_features);

    // RGB over white, as float values 0..255.
    std::vector<float> rgb(static_cast<std::size_t>(w) * h * 3);
    for (std::size_t i = 0, n = static_cast<std::size_t>(w) * h; i < n; ++i) {
        const int alpha = decoded.rgba[i * 4 + 3];
        for (std::size_t c = 0; c < 3; ++c) {
            rgb[i * 3 + c] = static_cast<float>(
                (decoded.rgba[i * 4 + c] * alpha + 255 * (255 - alpha) + 127) / 255);
        }
    }
    vision::check_preparation_control(preparation.control());
    std::vector<float> resized(static_cast<std::size_t>(ow) * oh * 3);
    resize_area(rgb.data(), w, h, resized.data(), ow, oh);
    vision::check_preparation_control(preparation.control());

    // Patches in merge-block order, each c, y, x.
    std::uint16_t* destination = payload->mutable_span().data();
    const std::uint32_t block_rows = tokens.height, block_columns = tokens.width;
    for (std::uint32_t br = 0; br < block_rows; ++br) {
        for (std::uint32_t bc = 0; bc < block_columns; ++bc) {
            for (std::uint32_t inner = 0; inner < 4; ++inner) {
                const std::size_t top  = (br * 2 + inner / 2) * kPatch;
                const std::size_t left = (bc * 2 + inner % 2) * kPatch;
                for (std::size_t c = 0; c < 3; ++c) {
                    for (std::size_t y = top; y < top + kPatch; ++y) {
                        const float* row = resized.data() + (y * static_cast<std::size_t>(ow)) * 3;
                        for (std::size_t x = left; x < left + kPatch; ++x) {
                            const float value = (row[x * 3 + c] / 255.0F - kMean[c]) / kStd[c];
                            *destination++    = vision::bf16_bits(value);
                        }
                    }
                }
            }
        }
    }
    out.payload = std::move(payload);
    return out;
}

} // namespace

ImageTokens image_tokens(int width, int height, std::uint64_t max_tokens) {
    return fitted_tokens(width, height, max_tokens);
}

void resize_area(const float* in, int w, int h, float* out, int ow, int oh) {
    const bool shrink = ow <= w && oh <= h;
    const auto xs     = shrink ? area_taps(w, ow) : area_linear_taps(w, ow);
    const auto ys     = shrink ? area_taps(h, oh) : area_linear_taps(h, oh);
    std::vector<float> row(static_cast<std::size_t>(ow) * 3);
    for (int dy = 0; dy < oh; ++dy) {
        float* o = out + static_cast<std::size_t>(dy) * ow * 3;
        std::fill(o, o + static_cast<std::size_t>(ow) * 3, 0.0F);
        for (const Tap& ty : ys[static_cast<std::size_t>(dy)]) {
            const float* src = in + static_cast<std::size_t>(ty.source) * w * 3;
            for (int dx = 0; dx < ow; ++dx) {
                float acc[3] = {0, 0, 0};
                for (const Tap& tx : xs[static_cast<std::size_t>(dx)]) {
                    const float* p = src + static_cast<std::size_t>(tx.source) * 3;
                    acc[0] += p[0] * tx.weight;
                    acc[1] += p[1] * tx.weight;
                    acc[2] += p[2] * tx.weight;
                }
                o[dx * 3 + 0] += acc[0] * ty.weight;
                o[dx * 3 + 1] += acc[1] * ty.weight;
                o[dx * 3 + 2] += acc[2] * ty.weight;
            }
        }
    }
}

vision::MediaFamily media_family(std::uint64_t max_tokens) {
    return vision::MediaFamily{
        .admit =
            [max_tokens](const vision::MediaInput& input, const media::decode::Policy& policy) {
                admit(input, max_tokens, policy);
            },
        .inspect =
            [max_tokens](const vision::MediaInput& input, const media::decode::Policy& policy) {
                require_image(input);
                const media::decode::ImageInfo image =
                    media::decode::inspect_image(*input.bytes, policy);
                return image_item(fitted_tokens(image.width, image.height, max_tokens));
            },
        .prepare =
            [max_tokens](const vision::MediaInput& input, vision::MediaPreparation& preparation) {
                return prepare(input, max_tokens, preparation);
            },
    };
}

} // namespace ninfer::models::mistral5::frontend
