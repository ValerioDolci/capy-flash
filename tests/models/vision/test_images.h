#pragma once

// Images of the processors' tests as the encoded bytes a request carries.

#include <cstdint>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace vision_test_images {

inline std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// Channel c of pixel (x, y) is (x * 37 + y * 11 + c * 71 + (x * y) % 13) & 255 and the alpha
// ((x * 7 + y * 3) % 5) * 255 / 4, the formula of the reference fixtures
// (tools/ref_ink/vision_fixture.py, tools/ref_gl/vision_fixture.py); `kind` "rgb" is a PPM, "gray"
// a PGM (channel 0), "rgba" a PAM.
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

} // namespace vision_test_images
