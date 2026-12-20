// Mistral 5 image processor against mistral_common + OpenCV (tools/ref_m5/pixtral_ref.py, exported
// with tools/ref_m5/compare_tower.py export):
// prepares each IMAGE through vision::prepare_media and compares its patch payload (merge-block
// order) with the reference's float32 CHW pixels DIR/NAME.f32 (+ NAME.json height/width).
//
//   ninfer_mistral5_processor_check DIR IMAGE...
#include "models/mistral5/frontend/processor.h"
#include "models/vision/media_cache.h"
#include "models/vision/media_preparation.h"
#include "ninfer/types.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace ninfer;
namespace fs     = std::filesystem;
namespace fi     = ninfer::models::mistral5::frontend;
namespace vision = ninfer::models::vision;

namespace {
std::vector<char> read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(in), {});
}

float from_bf16(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t(bits) << 16;
    float value;
    std::memcpy(&value, &word, 4);
    return value;
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: DIR IMAGE...\n";
        return 2;
    }
    const fs::path dir = argv[1];
    vision::MediaPreprocessCache cache(
        1ULL << 30, 2ULL << 30, 0,
        vision::require_live_capacity(fi::kMediaGeometry, 32768, 2ULL << 30));
    const vision::MediaLimits limits{
        .decode = {.max_bytes = 256ULL << 20}, .item_tokens = 3025, .prompt_tokens = 32768};
    const vision::MediaFamily family = fi::media_family(3025);
    int failures                     = 0;
    for (int a = 2; a < argc; ++a) {
        const fs::path image = argv[a];
        const auto raw       = read(image);
        std::vector<std::uint8_t> bytes(raw.begin(), raw.end());
        std::vector<vision::MediaInput> inputs{
            {.modality = vision::Modality::Image, .bytes = &bytes}};
        const PreparationControl control{};
        const auto set =
            vision::prepare_media(inputs, fi::kMediaGeometry, limits, family, cache, control);
        const auto& item       = set.items.front();
        const auto values      = set.payloads.front()->span();
        const std::string name = image.stem().string();
        const auto meta        = nlohmann::json::parse(std::ifstream(dir / (name + ".json")));
        const int H = meta["height"], W = meta["width"];
        const auto ref_raw = read(dir / (name + ".f32"));
        const auto* ref    = reinterpret_cast<const float*>(ref_raw.data());
        const int rows = item.grid.height, cols = item.grid.width;
        if (rows * 14 != H || cols * 14 != W) {
            std::cout << name << ": grid " << cols << "x" << rows << " patches, reference "
                      << W / 14 << "x" << H / 14 << " FAIL\n";
            ++failures;
            continue;
        }
        double worst = 0, sum = 0;
        std::size_t n = 0, e = 0, over = 0;
        for (int br = 0; br < rows / 2; ++br)
            for (int bc = 0; bc < cols / 2; ++bc)
                for (int inner = 0; inner < 4; ++inner) {
                    const int r = br * 2 + inner / 2, c = bc * 2 + inner % 2;
                    for (int ch = 0; ch < 3; ++ch)
                        for (int y = 0; y < 14; ++y)
                            for (int x = 0; x < 14; ++x) {
                                const double got = from_bf16(values[e++]);
                                const double want =
                                    ref[(static_cast<std::size_t>(ch) * H + r * 14 + y) * W +
                                        c * 14 + x];
                                const double d = std::abs(got - want);
                                worst          = std::max(worst, d);
                                sum += d;
                                over += d > 0.05;
                                ++n;
                            }
                }
        std::cout << name << ": grid " << cols / 2 << "x" << rows / 2 << " tokens, mean |d| "
                  << sum / n << ", max |d| " << worst << ", values over 0.05: " << over << " of "
                  << n << "\n";
        // BF16 spacing is at most 0.0156 below 2.2 (the normalized range); measured max 0.0078.
        failures += worst > 0.02;
    }
    return failures == 0 ? 0 : 1;
}
