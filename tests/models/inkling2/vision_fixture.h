#pragma once

// The images of tests/models/inkling2/vision_fixture.json (tools/ref_ink/vision_fixture.py) as the
// encoded bytes a request carries: the pattern images built here, the lossless WebP read from its
// file.

#include <nlohmann/json.hpp>

#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling2_vision_fixture {

inline const std::string kDirectory = std::string(NINFER_SOURCE_DIR) + "/tests/models/inkling2";

inline std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

inline nlohmann::json fixture() {
    const std::vector<std::uint8_t> text = read_bytes(kDirectory + "/vision_fixture.json");
    return nlohmann::json::parse(text.begin(), text.end());
}

// Channel c of pixel (x, y) is (x * 37 + y * 11 + c * 71 + (x * y) % 13) & 255 and the alpha
// ((x * 7 + y * 3) % 5) * 255 / 4, as in vision_fixture.py; `kind` "rgb" is a PPM, "gray" a PGM
// (channel 0), "rgba" a PAM.
inline std::vector<std::uint8_t> pattern(int width, int height, const std::string& kind) {
    const int channels     = kind == "gray" ? 1 : kind == "rgba" ? 4 : 3;
    const std::string size = std::to_string(width) + " " + std::to_string(height);
    // FFmpeg's probe recognizes a PAM by a comment line after P7.
    const std::string header = kind == "rgba"
                                   ? "P7\n#\nWIDTH " + std::to_string(width) + "\nHEIGHT " +
                                         std::to_string(height) +
                                         "\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
                               : kind == "gray" ? "P5\n" + size + "\n255\n"
                                                : "P6\n" + size + "\n255\n";
    std::vector<std::uint8_t> out(header.begin(), header.end());
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                const int value = c == 3 ? (x * 7 + y * 3) % 5 * 255 / 4
                                         : (x * 37 + y * 11 + c * 71 + x * y % 13) & 255;
                out.push_back(static_cast<std::uint8_t>(value));
            }
        }
    }
    return out;
}

// The encoded bytes of the entry `name` of the fixture's images.
inline std::vector<std::uint8_t> image_bytes(const nlohmann::json& fixture,
                                             const std::string& name) {
    for (const nlohmann::json& image : fixture.at("images")) {
        if (image.at("name") != name) { continue; }
        if (image.contains("file")) {
            return read_bytes(kDirectory + "/" + image.at("file").get<std::string>());
        }
        const nlohmann::json& source = image.at("pattern");
        return pattern(source.at("width").get<int>(), source.at("height").get<int>(),
                       source.at("kind").get<std::string>());
    }
    throw std::runtime_error("vision_fixture.json has no image " + name);
}

} // namespace inkling2_vision_fixture
