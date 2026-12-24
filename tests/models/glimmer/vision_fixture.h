#pragma once

// tests/models/glimmer/vision_fixture.json (tools/ref_gl/vision_fixture.py) and its images as the
// encoded bytes a request carries.

#include "models/vision/test_images.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace glimmer_vision_fixture {

inline nlohmann::json fixture() {
    const std::vector<std::uint8_t> text = vision_test_images::read_bytes(
        std::string(NINFER_SOURCE_DIR) + "/tests/models/glimmer/vision_fixture.json");
    return nlohmann::json::parse(text.begin(), text.end());
}

// The entry `name` of the fixture's images and its bytes.
inline const nlohmann::json& image_entry(const nlohmann::json& fixture, const std::string& name) {
    for (const nlohmann::json& image : fixture.at("images")) {
        if (image.at("name") == name) { return image; }
    }
    throw std::runtime_error("vision_fixture.json has no image " + name);
}

inline std::vector<std::uint8_t> image_bytes(const nlohmann::json& fixture,
                                             const std::string& name) {
    const nlohmann::json& source = image_entry(fixture, name).at("pattern");
    return vision_test_images::pattern(source.at("width").get<int>(),
                                       source.at("height").get<int>(),
                                       source.at("kind").get<std::string>());
}

} // namespace glimmer_vision_fixture
