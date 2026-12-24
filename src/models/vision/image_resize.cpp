#include "models/vision/image_resize.h"

#include "models/vision/media_cache.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::vision {
namespace {

int round_even(double value) { return static_cast<int>(std::nearbyint(value)); }

double cubic(double x) {
    // Torchvision's antialiased bicubic path uses the Keys/Pillow coefficient.
    constexpr double a = -0.5;
    x                  = std::abs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return (((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a); }
    return 0.0;
}

struct Coefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<float> weights;
};

Coefficients coefficients(int input, int output) {
    Coefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output + 1));
    const double scale    = static_cast<double>(input) / output;
    const double invscale = scale >= 1.0 ? 1.0 / scale : 1.0;
    const double support  = 2.0 * (scale >= 1.0 ? scale : 1.0);
    for (int dst = 0; dst < output; ++dst) {
        const double center = scale * (dst + 0.5);
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        double sum                                 = 0.0;
        for (int j = 0; j < size; ++j) {
            const double weight = cubic((j + begin - center + 0.5) * invscale);
            out.weights.push_back(static_cast<float>(weight));
            sum += weight;
        }
        if (sum == 0.0) { throw std::runtime_error("bicubic resize produced zero weights"); }
        const int first = out.offsets[static_cast<std::size_t>(dst)];
        for (std::size_t i = static_cast<std::size_t>(first); i < out.weights.size(); ++i) {
            out.weights[i] = static_cast<float>(out.weights[i] / sum);
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

// Pillow's lanczos_filter, support 3.
double lanczos(double x) {
    const auto sinc = [](double v) {
        if (v == 0.0) { return 1.0; }
        v *= std::numbers::pi;
        return std::sin(v) / v;
    };
    return x >= -3.0 && x < 3.0 ? sinc(x) * sinc(x / 3.0) : 0.0;
}

constexpr int kFixedBits = 22;

struct FixedCoefficients {
    std::vector<int> starts;
    std::vector<int> offsets;
    std::vector<std::int32_t> weights;
};

// Pillow's precompute_coeffs and normalize_coeffs_8bpc for one axis.
FixedCoefficients lanczos_coefficients(int input, int output) {
    FixedCoefficients out;
    out.starts.resize(static_cast<std::size_t>(output));
    out.offsets.resize(static_cast<std::size_t>(output) + 1);
    const double scale    = static_cast<double>(input) / output;
    const double filter   = std::max(scale, 1.0);
    const double support  = 3.0 * filter;
    const double invscale = 1.0 / filter;
    std::vector<double> weights;
    for (int dst = 0; dst < output; ++dst) {
        const double center = (dst + 0.5) * scale;
        const int begin     = std::max(static_cast<int>(center - support + 0.5), 0);
        const int size      = std::min(static_cast<int>(center + support + 0.5), input) - begin;
        weights.clear();
        double sum = 0.0;
        for (int j = 0; j < size; ++j) {
            weights.push_back(lanczos((j + begin - center + 0.5) * invscale));
            sum += weights.back();
        }
        out.starts[static_cast<std::size_t>(dst)]  = begin;
        out.offsets[static_cast<std::size_t>(dst)] = static_cast<int>(out.weights.size());
        for (double weight : weights) {
            if (sum != 0.0) { weight /= sum; }
            out.weights.push_back(static_cast<std::int32_t>((weight < 0.0 ? -0.5 : 0.5) +
                                                            weight * (1 << kFixedBits)));
        }
    }
    out.offsets[static_cast<std::size_t>(output)] = static_cast<int>(out.weights.size());
    return out;
}

std::uint8_t fixed_level(std::int32_t sum) {
    return static_cast<std::uint8_t>(std::clamp(sum >> kFixedBits, 0, 255));
}

} // namespace

void resize_bicubic(media::decode::Image& input, int height, int width,
                    const PreparationControl& control) {
    if (input.width == width && input.height == height) { return; }
    const Coefficients horizontal = coefficients(input.width, width);
    const Coefficients vertical   = coefficients(input.height, height);
    std::vector<std::uint8_t> temp(static_cast<std::size_t>(input.height) * width * 3);
    for (int y = 0; y < input.height; ++y) {
        if (y % 16 == 0) { check_preparation_control(control); }
        for (int x = 0; x < width; ++x) {
            const int first        = horizontal.offsets[static_cast<std::size_t>(x)];
            const int last         = horizontal.offsets[static_cast<std::size_t>(x + 1)];
            const int source_begin = horizontal.starts[static_cast<std::size_t>(x)];
            std::array<float, 3> value{};
            const std::uint8_t* source =
                input.rgb.data() + (static_cast<std::size_t>(y) * input.width + source_begin) * 3;
            for (int i = first; i < last; ++i, source += 3) {
                const float weight = horizontal.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            std::uint8_t* destination = temp.data() + (static_cast<std::size_t>(y) * width + x) * 3;
            for (int c = 0; c < 3; ++c) {
                destination[c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
            }
        }
    }

    media::decode::Image out;
    out.width  = width;
    out.height = height;
    out.rgb.resize(static_cast<std::size_t>(height) * width * 3);
    for (int y = 0; y < height; ++y) {
        if (y % 16 == 0) { check_preparation_control(control); }
        const int first        = vertical.offsets[static_cast<std::size_t>(y)];
        const int last         = vertical.offsets[static_cast<std::size_t>(y + 1)];
        const int source_begin = vertical.starts[static_cast<std::size_t>(y)];
        for (int x = 0; x < width; ++x) {
            std::array<float, 3> value{};
            const std::uint8_t* source =
                temp.data() + (static_cast<std::size_t>(source_begin) * width + x) * 3;
            for (int i = first; i < last; ++i, source += static_cast<std::size_t>(width) * 3) {
                const float weight = vertical.weights[static_cast<std::size_t>(i)];
                value[0] += weight * source[0];
                value[1] += weight * source[1];
                value[2] += weight * source[2];
            }
            std::uint8_t* destination =
                out.rgb.data() + (static_cast<std::size_t>(y) * width + x) * 3;
            for (int c = 0; c < 3; ++c) {
                destination[c] =
                    static_cast<std::uint8_t>(std::clamp(round_even(value[c]), 0, 255));
            }
        }
    }
    input = std::move(out);
}

void resize_lanczos(media::decode::Image& input, int height, int width,
                    const PreparationControl& control) {
    constexpr std::int32_t kHalf = 1 << (kFixedBits - 1);
    if (input.width != width) {
        const FixedCoefficients c = lanczos_coefficients(input.width, width);
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(input.height) * width * 3);
        std::uint8_t* destination = rgb.data();
        for (int y = 0; y < input.height; ++y) {
            if (y % 16 == 0) { check_preparation_control(control); }
            const std::uint8_t* row =
                input.rgb.data() + static_cast<std::size_t>(y) * input.width * 3;
            for (std::size_t x = 0; x < static_cast<std::size_t>(width); ++x) {
                std::array<std::int32_t, 3> sum{kHalf, kHalf, kHalf};
                const std::uint8_t* source = row + static_cast<std::size_t>(c.starts[x]) * 3;
                for (int i = c.offsets[x]; i < c.offsets[x + 1]; ++i, source += 3) {
                    const std::int32_t weight = c.weights[static_cast<std::size_t>(i)];
                    sum[0] += weight * source[0];
                    sum[1] += weight * source[1];
                    sum[2] += weight * source[2];
                }
                for (const std::int32_t value : sum) { *destination++ = fixed_level(value); }
            }
        }
        input.width = width;
        input.rgb   = std::move(rgb);
    }
    if (input.height != height) {
        const FixedCoefficients c = lanczos_coefficients(input.height, height);
        const std::size_t stride  = static_cast<std::size_t>(width) * 3;
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(height) * stride);
        std::vector<std::int32_t> sums(stride);
        for (std::size_t y = 0; y < static_cast<std::size_t>(height); ++y) {
            if (y % 16 == 0) { check_preparation_control(control); }
            std::fill(sums.begin(), sums.end(), kHalf);
            const std::uint8_t* source =
                input.rgb.data() + static_cast<std::size_t>(c.starts[y]) * stride;
            for (int i = c.offsets[y]; i < c.offsets[y + 1]; ++i, source += stride) {
                const std::int32_t weight = c.weights[static_cast<std::size_t>(i)];
                for (std::size_t e = 0; e < stride; ++e) { sums[e] += weight * source[e]; }
            }
            for (std::size_t e = 0; e < stride; ++e) { rgb[y * stride + e] = fixed_level(sums[e]); }
        }
        input.height = height;
        input.rgb    = std::move(rgb);
    }
}

} // namespace ninfer::models::vision
