// The rotary table of the Glimmer forward (execution/parameters.h rotary_inverse_frequencies),
// host only: the 64 FP32 words of the released config's table, bit for bit, against the
// reference's (vLLM rotary_embedding/base.py on CPU: theta ** (arange(0, D, 2) / D) in FP32, then
// 1 / x in FP32; tools/ref_gl/op_vectors.py, ops/rope_inv_freq/theta5e5.safetensors). The table
// rounds twice; the single rounding of theta^(-2i/D) differs from it in 18 words, which the check
// must see (a control of its discrimination). A config without rotated layers has no table.

#include "artifact/fixture.h"
#include "models/glimmer/config.h"
#include "models/glimmer/execution/parameters.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using artifact::Json;
using ninfer::test::artifact_fixture::require;

// The reference's table for theta 5e5, D 128.
constexpr std::array<std::uint32_t, 64> kReference{
    0x3f800000U, 0x3f508ac1U, 0x3f29e1c6U, 0x3f0a6384U, 0x3ee177bcU, 0x3eb7ab7dU, 0x3e959ee3U,
    0x3e73c461U, 0x3e4693b0U, 0x3e21c3a0U, 0x3e03c6a0U, 0x3dd6b19cU, 0x3daee4adU, 0x3d8e7898U,
    0x3d681e67U, 0x3d3d1684U, 0x3d1a08c8U, 0x3cfaf53fU, 0x3ccc6f49U, 0x3ca68939U, 0x3c87a9c3U,
    0x3c5d06ecU, 0x3c340d6dU, 0x3c12ac7fU, 0x3beef74fU, 0x3bc2aa76U, 0x3b9e9402U, 0x3b812e35U,
    0x3b527720U, 0x3b2b72dcU, 0x3b0baa41U, 0x3ae38c10U, 0x3ab95d21U, 0x3a970023U, 0x3a7603eaU,
    0x3a486886U, 0x3a23418dU, 0x3a04fdbfU, 0x39d8ac81U, 0x39b08199U, 0x398fc8f8U, 0x396a426fU,
    0x393ed4f4U, 0x391b7475U, 0x38fd45c3U, 0x38ce51f5U, 0x38a8126bU, 0x3888ea0fU, 0x385f10c4U,
    0x3835b687U, 0x381406cbU, 0x37f12b80U, 0x37c47610U, 0x37a00a69U, 0x37825f34U, 0x37546808U,
    0x372d07a7U, 0x370cf400U, 0x36e5a54dU, 0x36bb12c7U, 0x369864a7U, 0x367848c2U, 0x364a41b0U,
    0x3624c2ffU};

Json component() {
    std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/config_real.json");
    auto text             = Json::parse(stream).at("text_config");
    text["architectures"] = Json::array({"MuseGlimmerForCausalLM"});
    return text;
}

std::size_t differing(const std::array<std::uint32_t, 64>& words) {
    std::size_t out = 0;
    for (std::size_t i = 0; i < words.size(); ++i) { out += words[i] != kReference[i]; }
    return out;
}

} // namespace

int main() {
    try {
        const auto config = glimmer::parse_text_config(component());
        const auto table  = glimmer::execution::rotary_inverse_frequencies(config);
        require(table.size() == 64, "64 rotary pairs");
        std::array<std::uint32_t, 64> words{}, single{};
        for (std::size_t i = 0; i < 64; ++i) {
            words[i]  = std::bit_cast<std::uint32_t>(table[i]);
            single[i] = std::bit_cast<std::uint32_t>(
                static_cast<float>(std::pow(500000.0L, -static_cast<long double>(2 * i) / 128)));
        }
        const std::size_t engine = differing(words), rounded = differing(single);
        std::printf("rotary table: %zu of 64 words differ from the reference; the single "
                    "rounding differs in %zu\n",
                    engine, rounded);
        require(engine == 0, "the rotary table differs from the reference's");
        require(rounded > 0, "the check does not tell the single rounding from the reference");

        auto flat = component();
        for (auto& theta : flat["layer_rope_theta"]) { theta = 0.0; }
        flat.erase("rope_parameters");
        require(glimmer::execution::rotary_inverse_frequencies(glimmer::parse_text_config(flat))
                    .empty(),
                "a table without rotated layers");
        std::cout << "OK glimmer rotary table\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
