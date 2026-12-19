// Glimmer DFlash2 drafter config (models/glimmer/draft/config.h), host only.
//
// 1. The drafter checkpoint's config.json (a copy in this directory, as the converter stores it,
//    with its quantization record): every value the drafter runs with.
// 2. Rejections: unknown members (a logit multiplier, a soft cap, an embedding scale among them),
//    unsupported fixed values and geometry, target layers that do not ascend within the Text
//    component, members that disagree with the Text component.
//
// `--case N` runs case N alone (0: the checkpoint, 1: the rejections); without arguments both run.

#include "artifact/fixture.h"
#include "models/glimmer/draft/config.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using namespace ninfer;
using namespace ninfer::models::glimmer;
using artifact::Json;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

// The Text component of Muse Glimmer 1.5: 52 layers of 6656, 202048 tokens.
constexpr draft::DFlash2Target kTarget{6656, 202048, 52, 1048576};

Json checkpoint_config() {
    std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/dflash2_config.json");
    if (!stream) { throw std::runtime_error("cannot read dflash2_config.json"); }
    return Json::parse(stream);
}

void checkpoint() {
    const Json stored = checkpoint_config();
    // The stored config keeps the checkpoint's quantization record, which the parser tolerates.
    require(stored.contains("quantization_config"), "the fixture is the config as stored");
    const auto c = draft::parse_dflash2_config(stored, kTarget);
    require(c.hidden_size == 6656 && c.num_layers == 5 && c.num_attention_heads == 32 &&
                c.num_key_value_heads == 8 && c.head_dim == 128 && c.intermediate_size == 19968,
            "layer geometry");
    require(c.query_width() == 4096 && c.key_width() == 1024, "projection widths");
    require(c.sliding_window == 2048 && c.rope_theta == 500000.0F && c.rms_norm_eps == 1e-5F,
            "window, RoPE base and norm epsilon");
    require(c.block_size == 16 && c.proposals() == 15 && c.mask_token_id == 201818, "block");
    require(c.conv_taps == 2 && c.conv_group_size == 16 && c.conv_coefficients() == 1664,
            "convolutions");
    require(c.selector_rank == 256 && c.selector_top_k == 16, "candidate selector");
    require(c.feature_layers == std::array<std::uint32_t, draft::kFeatures>{1, 13, 25, 37, 49} &&
                c.feature_width() == 33280,
            "target layers");
    // The synthetic artifact's drafter: the same config over an 8-layer target.
    Json synthetic                                 = stored;
    synthetic["dflash_config"]["target_layer_ids"] = {1, 2, 4, 5, 7};
    synthetic["num_target_layers"]                 = 8;
    const auto s = draft::parse_dflash2_config(synthetic, {6656, 202048, 8, 1048576});
    require(s.feature_layers == std::array<std::uint32_t, draft::kFeatures>{1, 2, 4, 5, 7},
            "synthetic target layers");
    std::cout << "OK case 0: checkpoint config\n";
}

void rejections() {
    const Json base   = checkpoint_config();
    const auto broken = [&](auto edit, const char* label) {
        Json v = base;
        edit(v);
        rejects([&] { (void)draft::parse_dflash2_config(v, kTarget); }, label);
    };
    const auto foreign = [&](draft::DFlash2Target target, const char* label) {
        rejects([&] { (void)draft::parse_dflash2_config(base, target); }, label);
    };
    // Unknown members, among them the keys that would scale the logits or the embedding.
    broken([](Json& v) { v["rope_theta"] = 500000.0; }, "unknown member accepted");
    broken([](Json& v) { v["dflash_config"]["output_multiplier"] = 0.196; },
           "a logit multiplier accepted");
    broken([](Json& v) { v["dflash_config"]["final_logit_softcapping"] = 20.0; },
           "a logit soft cap accepted");
    broken([](Json& v) { v["dflash_config"]["selector_softcap_mode"] = "after_correction"; },
           "a selector soft cap accepted");
    broken([](Json& v) { v["dflash_config"]["input_embedding_scale"] = 2.0; },
           "an embedding scale accepted");
    broken([](Json& v) { v.erase("sliding_window"); }, "missing member accepted");
    broken([](Json& v) { v.erase("is_causal"); }, "unstated causality accepted");
    // Fixed values and geometry.
    broken([](Json& v) { v["model_type"] = "inkling2_dflash2"; }, "foreign model type accepted");
    broken([](Json& v) { v["is_causal"] = true; }, "causal attention accepted");
    broken([](Json& v) { v["layer_types"][2] = "full_attention"; }, "a full layer accepted");
    broken([](Json& v) { v["layer_types"].erase(4); }, "short layer_types accepted");
    broken([](Json& v) { v["rope_parameters"]["rope_type"] = "yarn"; }, "scaled RoPE accepted");
    broken([](Json& v) { v["hidden_act"] = "gelu"; }, "foreign activation accepted");
    broken([](Json& v) { v["dflash_config"]["block_size"] = 8; }, "block 8 accepted");
    broken([](Json& v) { v["dflash_config"]["conv_kernel_size"] = 3; }, "three taps accepted");
    broken([](Json& v) { v["dflash_config"]["selector_top_k"] = 8; }, "8 candidates accepted");
    broken([](Json& v) { v["num_key_value_heads"] = 16; }, "two query heads per KV head accepted");
    broken([](Json& v) { v["head_dim"] = 64; }, "head width 64 accepted");
    // Target layers.
    broken([](Json& v) { v["dflash_config"]["target_layer_ids"] = {1, 13, 25, 37}; },
           "four target layers accepted");
    broken([](Json& v) { v["dflash_config"]["target_layer_ids"] = {1, 25, 13, 37, 49}; },
           "descending target layers accepted");
    broken([](Json& v) { v["dflash_config"]["target_layer_ids"] = {1, 13, 13, 37, 49}; },
           "a repeated target layer accepted");
    broken([](Json& v) { v["dflash_config"]["target_layer_ids"] = {1, 13, 25, 37, 52}; },
           "a target layer past the Text component accepted");
    // The Text component.
    broken([](Json& v) { v["dflash_config"]["mask_token_id"] = 202048; },
           "a mask outside the vocabulary accepted");
    foreign({4096, 202048, 52, 1048576}, "foreign hidden size accepted");
    foreign({6656, 201088, 52, 1048576}, "foreign vocabulary accepted");
    foreign({6656, 202048, 48, 1048576}, "foreign layer count accepted");
    foreign({6656, 202048, 52, 2097152}, "shorter positions than the Text component accepted");
    std::cout << "OK case 1: rejections\n";
}

} // namespace

int main(int argc, char** argv) {
    int only = -1;
    if (argc == 3 && std::string_view(argv[1]) == "--case") {
        only = std::atoi(argv[2]);
        if (only < 0 || only > 1) {
            std::cerr << "glimmer dflash2 config: --case takes 0 or 1\n";
            return 2;
        }
    } else if (argc != 1) {
        std::cerr << "usage: " << argv[0] << " [--case N]\n";
        return 2;
    }
    try {
        if (only != 1) { checkpoint(); }
        if (only != 0) { rejections(); }
        std::cout << "OK glimmer dflash2 config\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
