// The Inkling 2 image processor (models/inkling2/frontend/processor.h) through the common media
// preparation, host only:
//
// 1. Payloads: the patch rows of every image of vision_fixture.json (written by
//    tools/ref_ink/vision_fixture.py from the reference processor) have the reference's SHA-256
//    and grid: a single tile, tiles padded with -1 on both edges, alpha on the checkerboard, a gray
//    image, a lossless WebP with alpha. The grid inspect reads without the pixels is the prepared
//    one.
// 2. The item ceiling: an image over it is resized to the largest scale whose grid fits
//    (Downsize), or refused naming --max-vision-tokens (RejectOversized); an image within it is
//    untouched by either policy. A video is refused.
//
// `--hash FILE...` prints the grid and the payload SHA-256 of each image file instead, for the
// comparison against the reference processor on arbitrary images.

#include "models/inkling2/frontend/processor.h"
#include "models/vision/media_cache.h"
#include "models/vision/media_preparation.h"
#include "models/vision/sha256.h"
#include "models/inkling2/vision_fixture.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace ink    = ninfer::models::inkling2::frontend;
namespace vision = ninfer::models::vision;
using Json       = nlohmann::json;
using inkling2_vision_fixture::pattern;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

struct Prepared {
    vision::Item item;
    vision::Item inspected;
    std::string sha256;
};

std::vector<vision::MediaInput> inputs_of(std::vector<std::vector<std::uint8_t>>& images,
                                          ninfer::ImageResizePolicy policy,
                                          vision::Modality modality) {
    std::vector<vision::MediaInput> out;
    for (auto& bytes : images) {
        out.push_back({.modality = modality, .bytes = &bytes, .resize_policy = policy});
    }
    return out;
}

// One image through inspect_media and prepare_media with at most `max_tokens` merged tokens.
Prepared prepare(std::vector<std::uint8_t> bytes, std::uint64_t max_tokens,
                 ninfer::ImageResizePolicy policy = ninfer::ImageResizePolicy::Downsize,
                 vision::Modality modality        = vision::Modality::Image) {
    vision::MediaPreprocessCache cache(64ULL << 20, 512ULL << 20, 1);
    const vision::MediaLimits limits{
        .decode = {}, .item_tokens = max_tokens, .prompt_tokens = max_tokens};
    const vision::MediaFamily family = ink::media_family(max_tokens);
    std::vector<std::vector<std::uint8_t>> images{std::move(bytes)};
    std::vector<vision::MediaInput> inputs = inputs_of(images, policy, modality);
    Prepared out;
    out.inspected =
        vision::inspect_media(inputs, ink::kMediaGeometry, limits, family, cache, {}).at(0);
    vision::PreparedMediaSet set =
        vision::prepare_media(inputs, ink::kMediaGeometry, limits, family, cache, {});
    out.item                                     = set.items.at(0);
    const std::span<const std::uint16_t> payload = set.payloads.at(0)->span();
    out.sha256 = vision::sha256_hex(vision::sha256(std::span<const std::uint8_t>(
        reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size_bytes())));
    return out;
}

std::string grid_text(const vision::Item& item) {
    return std::to_string(item.grid.temporal) + "x" + std::to_string(item.grid.height) + "x" +
           std::to_string(item.grid.width);
}

bool same_grid(const vision::Item& a, const vision::Item& b) {
    return a.grid.temporal == b.grid.temporal && a.grid.height == b.grid.height &&
           a.grid.width == b.grid.width;
}

void reference_payloads() {
    const Json fixture = inkling2_vision_fixture::fixture();
    std::size_t passed = 0;
    for (const Json& image : fixture.at("images")) {
        const std::string name          = image.at("name").get<std::string>();
        std::vector<std::uint8_t> bytes = inkling2_vision_fixture::image_bytes(fixture, name);
        const Prepared got = prepare(std::move(bytes), ninfer::kMaximumMaxVisionTokens);
        const auto grid    = image.at("grid").get<std::vector<int>>(); // tokens: [1, rows, columns]
        const bool payload = got.sha256 == image.at("payload_sha256").get<std::string>();
        const bool shape   = got.item.grid.temporal == 1 && got.item.grid.height == 2 * grid[1] &&
                           got.item.grid.width == 2 * grid[2] &&
                           got.item.patch_count == static_cast<std::size_t>(4 * grid[1] * grid[2]);
        check(shape, name + ": grid " + grid_text(got.item));
        check(payload, name + ": payload SHA-256 " + got.sha256);
        check(same_grid(got.inspected, got.item), name + ": inspected grid differs");
        if (payload && shape) { ++passed; }
    }
    std::cout << "reference payloads: " << passed << "/" << fixture.at("images").size()
              << " identical\n";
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
    using ninfer::ImageResizePolicy;
    // 400 x 200 pixels are 10 x 5 tiles. Within 16 tokens the area's scale (0.566, 6 x 3 tiles)
    // does not fit; the next scale that drops a tile, 0.5, gives 200 x 100 pixels: 5 x 3 tiles.
    const auto wide       = pattern(400, 200, "rgb");
    const Prepared fitted = prepare(wide, 16);
    check(fitted.item.grid.height == 6 && fitted.item.grid.width == 10 &&
              same_grid(fitted.inspected, fitted.item),
          "Downsize to 16 tokens: grid " + grid_text(fitted.item));
    check(prepare(wide, 50).sha256 == prepare(wide, 4096).sha256 &&
              prepare(wide, 50).item.grid.width == 20,
          "an image within the ceiling is resized");
    check(prepare(wide, 50, ImageResizePolicy::RejectOversized).item.grid.width == 20,
          "RejectOversized refuses an image within the ceiling");
    const std::string refused =
        media_error([&] { (void)prepare(wide, 49, ImageResizePolicy::RejectOversized); });
    check(refused.find("--max-vision-tokens") != std::string::npos &&
              refused.find("oversized_image") != std::string::npos,
          "RejectOversized over the ceiling: " + refused);
    // A strip: the scale keeps the aspect ratio and the short side under one tile.
    const Prepared strip = prepare(pattern(30, 4000, "gray"), 64);
    check(strip.item.grid.width == 2 && strip.item.grid.height == 128,
          "Downsize of a strip: grid " + grid_text(strip.item));
    const std::string video = media_error([&] {
        (void)prepare(pattern(40, 40, "rgb"), 64, ImageResizePolicy::Downsize,
                      vision::Modality::Video);
    });
    check(video.find("video") != std::string::npos, "video: " + video);
}

int hash_files(std::span<char* const> files) {
    for (const char* file : files) {
        const Prepared got =
            prepare(inkling2_vision_fixture::read_bytes(file), ninfer::kMaximumMaxVisionTokens);
        std::cout << file << ' ' << got.item.grid.height / 2 << ' ' << got.item.grid.width / 2
                  << ' ' << got.sha256 << '\n';
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--hash") {
            return hash_files(std::span<char* const>(argv + 2, argv + argc));
        }
        reference_payloads();
        item_ceiling();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "inkling2 vision processor: reference payloads, item ceiling, video passed\n";
    return 0;
}
