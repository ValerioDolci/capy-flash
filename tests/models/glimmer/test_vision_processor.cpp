// The Muse Glimmer image processor (models/glimmer/frontend/processor.h) through the common media
// preparation, host only, against the reference processor's values in vision_fixture.json
// (tools/ref_gl/vision_fixture.py):
//
// 1. Payloads: the patch rows of every image, put back in raster order, have the reference's
//    SHA-256 and grid: shrunk, enlarged and unchanged sides, alpha over white, a gray image, a
//    strip, an image over its ceiling. The grid inspect reads without the pixels is the prepared
//    one.
// 2. Grids: fitted_tokens over 20 000 image sizes and ceilings is the reference's.
// 3. The item ceiling: RejectOversized refuses an image over it, naming --max-vision-tokens, and
//    leaves one within it. A video is refused.
//
// `--hash CEILING FILE...` prints the grid in patches and the raster payload's SHA-256 of each
// image file instead, for the comparison with the reference processor on arbitrary images.

#include "models/glimmer/frontend/processor.h"
#include "models/glimmer/vision_fixture.h"
#include "models/glimmer/vision_layout.h"
#include "models/vision/media_cache.h"
#include "models/vision/media_preparation.h"
#include "models/vision/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace gl     = ninfer::models::glimmer;
namespace vision = ninfer::models::vision;
using Json       = nlohmann::json;
using ninfer::ImageResizePolicy;
using vision_test_images::pattern;

constexpr std::size_t kFeatures = gl::frontend::kMediaGeometry.patch_features;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

template <class T>
std::string digest(std::span<const T> values) {
    return vision::sha256_hex(vision::sha256(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(values.data()), values.size_bytes())));
}

struct Prepared {
    vision::Item item;
    vision::Item inspected;
    std::string raster_sha256;
};

// One image through inspect_media and prepare_media with at most `max_tokens` merged tokens.
Prepared prepare(std::vector<std::uint8_t> bytes, std::uint32_t max_tokens,
                 ImageResizePolicy policy  = ImageResizePolicy::Downsize,
                 vision::Modality modality = vision::Modality::Image) {
    vision::MediaPreprocessCache cache(64ULL << 20, 512ULL << 20, 1);
    const vision::MediaLimits limits{
        .decode = {}, .item_tokens = max_tokens, .prompt_tokens = max_tokens};
    const vision::MediaFamily family = gl::frontend::media_family(max_tokens);
    std::vector<vision::MediaInput> inputs{
        {.modality = modality, .bytes = &bytes, .resize_policy = policy}};
    const auto& geometry = gl::frontend::kMediaGeometry;
    Prepared out;
    out.inspected = vision::inspect_media(inputs, geometry, limits, family, cache, {}).at(0);
    const vision::PreparedMediaSet set =
        vision::prepare_media(inputs, geometry, limits, family, cache, {});
    out.item                                     = set.items.at(0);
    const std::span<const std::uint16_t> payload = set.payloads.at(0)->span();
    const auto order = gl::vision_patch_order(out.item.grid, gl::VisionConfig{});
    std::vector<std::uint16_t> raster(payload.size());
    if (payload.size() == order.size() * kFeatures) {
        for (std::size_t t = 0; t < order.size(); ++t) {
            std::copy_n(payload.begin() + static_cast<std::ptrdiff_t>(t * kFeatures), kFeatures,
                        raster.begin() + static_cast<std::ptrdiff_t>(
                                             static_cast<std::size_t>(order[t]) * kFeatures));
        }
    }
    out.raster_sha256 = digest(std::span<const std::uint16_t>(raster));
    return out;
}

std::string grid_text(const vision::Item& item) {
    return std::to_string(item.grid.height) + "x" + std::to_string(item.grid.width);
}

void reference_payloads(const Json& fixture) {
    for (const Json& image : fixture.at("images")) {
        const std::string name = image.at("name").get<std::string>();
        const Prepared got     = prepare(glimmer_vision_fixture::image_bytes(fixture, name),
                                         image.at("ceiling").get<std::uint32_t>());
        const auto grid        = image.at("grid").get<std::vector<int>>();
        check(got.item.grid.temporal == 1 && got.item.grid.height == grid[0] &&
                  got.item.grid.width == grid[1] &&
                  got.item.patch_count == static_cast<std::size_t>(grid[0]) * grid[1],
              name + ": grid " + grid_text(got.item));
        check(got.raster_sha256 == image.at("payload_sha256").get<std::string>(),
              name + ": payload SHA-256 " + got.raster_sha256);
        check(grid_text(got.inspected) == grid_text(got.item), name + ": inspected grid differs");
    }
}

void reference_grids(const Json& grids) {
    // The sizes of tools/ref_gl/vision_fixture.py.
    std::uint64_t state = 1;
    const auto draw     = [&](int bound) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return 1 + static_cast<int>((state >> 33) % static_cast<std::uint64_t>(bound));
    };
    constexpr std::array<int, 4> kHeights{200, 4000, 6000, 12000};
    constexpr std::array<int, 4> kWidths{200, 4000, 6000, 100};
    constexpr std::array<std::uint32_t, 5> kCeilings{4096, 4096, 1024, 100, 1};
    const Json& first = grids.at("first");
    const auto count  = grids.at("count").get<std::size_t>();
    std::vector<std::uint32_t> table;
    for (std::size_t i = 0; i < count; ++i) {
        const int height   = draw(kHeights[i % 4]);
        const int drawn    = draw(kWidths[i % 4]);
        const int width    = i % 4 == 2 ? height : drawn;
        const auto ceiling = kCeilings[static_cast<std::size_t>(draw(5) - 1)];
        const auto got     = gl::frontend::fitted_tokens(height, width, ceiling);
        table.insert(table.end(), {got.height, got.width});
        if (i < first.size()) {
            const auto want = first[i].get<std::vector<std::uint32_t>>();
            check(want == std::vector<std::uint32_t>{static_cast<std::uint32_t>(height),
                                                     static_cast<std::uint32_t>(width), ceiling,
                                                     got.height, got.width},
                  std::to_string(height) + "x" + std::to_string(width) + " within " +
                      std::to_string(ceiling) + ": " + std::to_string(got.height) + "x" +
                      std::to_string(got.width) + " tokens, expected " + first[i].dump());
        }
    }
    check(digest(std::span<const std::uint32_t>(table)) == grids.at("sha256").get<std::string>(),
          "grids of " + std::to_string(count) + " image sizes");
}

template <typename Call>
std::string media_error(Call&& call) {
    try {
        call();
    } catch (const vision::MediaError& error) {
        return error.kind() == vision::MediaErrorKind::InvalidMedia ? error.what() : "wrong kind";
    }
    return "accepted";
}

void item_ceiling() {
    // 280 x 140 pixels are 5 x 10 merged tokens.
    const auto wide = pattern(280, 140, "rgb");
    check(grid_text(prepare(wide, 50, ImageResizePolicy::RejectOversized).item) == "10x20",
          "RejectOversized changes an image within the ceiling");
    const std::string refused =
        media_error([&] { (void)prepare(wide, 49, ImageResizePolicy::RejectOversized); });
    check(refused.find("--max-vision-tokens") != std::string::npos &&
              refused.find("oversized_image") != std::string::npos,
          "RejectOversized over the ceiling: " + refused);
    const std::string video = media_error(
        [&] { (void)prepare(wide, 64, ImageResizePolicy::Downsize, vision::Modality::Video); });
    check(video.find("video") != std::string::npos, "video: " + video);
}

int hash_files(std::uint32_t ceiling, std::span<char* const> files) {
    for (const char* file : files) {
        const Prepared got = prepare(vision_test_images::read_bytes(file), ceiling);
        std::cout << file << ' ' << grid_text(got.item) << ' ' << got.raster_sha256 << '\n';
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2 && std::string(argv[1]) == "--hash") {
            return hash_files(static_cast<std::uint32_t>(std::stoul(argv[2])),
                              std::span<char* const>(argv + 3, argv + argc));
        }
        const Json fixture = glimmer_vision_fixture::fixture();
        reference_payloads(fixture);
        reference_grids(fixture.at("grids"));
        item_ceiling();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "glimmer vision processor: reference payloads and grids, item ceiling, video "
                 "passed\n";
    return 0;
}
