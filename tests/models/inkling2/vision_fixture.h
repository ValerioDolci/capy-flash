#pragma once

// The images of tests/models/inkling2/vision_fixture.json (tools/ref_ink/vision_fixture.py) as the
// encoded bytes a request carries: the pattern images built here, the lossless WebP read from its
// file.

#include "models/vision/test_images.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling2_vision_fixture {

inline const std::string kDirectory = std::string(NINFER_SOURCE_DIR) + "/tests/models/inkling2";

using vision_test_images::pattern;
using vision_test_images::read_bytes;

inline nlohmann::json fixture() {
    const std::vector<std::uint8_t> text = read_bytes(kDirectory + "/vision_fixture.json");
    return nlohmann::json::parse(text.begin(), text.end());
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
