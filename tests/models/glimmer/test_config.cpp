// Glimmer Text config (models/glimmer/config.h), host only.
//
// 1. The released checkpoint's config.json as the converter stores it (text_config plus the Text
//    architecture): every member, the layer kinds and the rotated layers against the rule of the
//    checkpoint (global and unrotated exactly at l % 4 == 3), and the padded output head.
// 2. A synthetic config of 8 layers (globals 3 and 7) at the released widths, the reference's
//    small checkpoint.
// 3. Rejections: unknown and missing members, foreign names, unsupported fixed values, layer
//    lists that do not name every layer, two rotary bases, a geometry the Ops do not implement.
// 4. The component is recognized by is_glimmer and parse_config, and refused by the Qwen path.

#include "artifact/fixture.h"
#include "models/glimmer/config.h"
#include "models/qwen3_5/config.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using artifact::Json;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

Json checkpoint_config() {
    std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/config_real.json");
    if (!stream) { throw std::runtime_error("cannot read config_real.json"); }
    return Json::parse(stream);
}

Json component() {
    auto text             = checkpoint_config().at("text_config");
    text["architectures"] = Json::array({"MuseGlimmerForCausalLM"});
    return text;
}

// The released schedule rewritten for `layers` layers: every fourth layer global and unrotated.
Json with_layers(Json value, std::uint32_t layers) {
    Json types = Json::array(), thetas = Json::array();
    for (std::uint32_t l = 0; l < layers; ++l) {
        const bool global = l % 4 == 3;
        types.push_back(global ? "full_attention" : "sliding_attention");
        thetas.push_back(global ? 0.0 : 500000.0);
    }
    value["num_hidden_layers"] = layers;
    value["layer_types"]       = types;
    value["layer_rope_theta"]  = thetas;
    return value;
}

void check_geometry(const glimmer::TextConfig& c, std::uint32_t layers) {
    require(c.hidden_size == 6656 && c.intermediate_size == 19968, "hidden and FFN width");
    require(c.num_attention_heads == 32 && c.num_key_value_heads == 2 && c.head_dim == 128,
            "attention heads");
    require(c.query_width() == 4096 && c.key_width() == 256 && c.attention_input_width() == 8704,
            "projection widths");
    require(c.vocab_size == 202048 && c.padded_vocab_size == 202240, "vocabulary and padded head");
    require(c.max_position_embeddings == 1048576, "positions");
    require(c.sliding_window == 2048, "window");
    require(c.rms_norm_eps == 1e-5F && c.post_norm_eps == 1e-8F, "norm epsilons");
    require(c.qk_scale == 3.87F, "qk scale factor");
    require(c.output_multiplier == static_cast<float>(0.19611613513818404), "output multiplier");
    require(c.final_logit_softcap == 20.0F, "logit soft cap");
    require(c.rope_theta == 500000.0F, "rotary base");
    require(c.num_hidden_layers == layers && c.layer_types.size() == layers &&
                c.rotary.size() == layers,
            "layer count");
    for (std::uint32_t l = 0; l < layers; ++l) {
        const bool global = l % 4 == 3;
        require(c.global(l) == global, "layer kind");
        require(c.rotary[l] == !global, "rotated layers");
    }
    require(c.layers_of(glimmer::LayerKind::Global) == layers / 4 &&
                c.layers_of(glimmer::LayerKind::Local) == layers - layers / 4,
            "layer counts per kind");
}

void released() {
    const auto c = glimmer::parse_text_config(component());
    check_geometry(c, 52);
    require(c.layers_of(glimmer::LayerKind::Global) == 13, "13 global layers");
}

void synthetic() {
    const auto c = glimmer::parse_text_config(with_layers(component(), 8));
    check_geometry(c, 8);
    require(c.global(3) && c.global(7) && !c.global(4), "synthetic globals 3 and 7");
}

void rejections() {
    const auto base   = component();
    const auto broken = [&](auto edit, const char* message) {
        auto value = base;
        edit(value);
        rejects([&] { (void)glimmer::parse_text_config(value); }, message);
    };
    broken([](Json& v) { v["mtp_config"] = Json::object(); }, "unknown member accepted");
    broken([](Json& v) { v.erase("post_norm_eps"); }, "missing member accepted");
    broken([](Json& v) { v["architectures"] = {"Qwen3_5ForCausalLM"}; }, "foreign architecture");
    broken([](Json& v) { v["architectures"] = {"MuseGlimmerForConditionalGeneration"}; },
           "the checkpoint's multimodal architecture accepted");
    broken([](Json& v) { v["model_type"] = "muse_glimmer"; }, "foreign model_type");
    broken([](Json& v) { v["attention_bias"] = true; }, "attention bias accepted");
    broken([](Json& v) { v["hidden_activation"] = "gelu_pytorch_tanh"; }, "GELU accepted");
    broken([](Json& v) { v["tie_word_embeddings"] = true; }, "tied embeddings accepted");
    broken([](Json& v) { v["attention_dropout"] = 0.1; }, "attention dropout accepted");
    broken([](Json& v) { v["use_cache"] = 1; }, "non-boolean use_cache accepted");
    broken([](Json& v) { v["head_dim"] = 256; }, "head dimension outside the Ops accepted");
    broken([](Json& v) { v["sliding_window"] = 4096; }, "window outside the Ops accepted");
    broken([](Json& v) { v["num_key_value_heads"] = 3; }, "indivisible KV heads accepted");
    broken([](Json& v) { v["hidden_size"] = 6650; }, "hidden size outside the NVFP4 groups");
    broken([](Json& v) { v["post_norm_eps"] = 0.0; }, "zero post-norm epsilon accepted");
    broken([](Json& v) { v["qk_scale_factor"] = -3.87; }, "negative qk scale accepted");
    broken([](Json& v) { v["final_logit_softcapping"] = nullptr; }, "no soft cap accepted");
    broken([](Json& v) { v["pad_token_id"] = 300000; }, "pad token outside the vocabulary");
    broken([](Json& v) { v["eos_token_id"] = Json::array(); }, "empty eos list accepted");
    broken([](Json& v) { v["layer_types"].erase(0); }, "layer types missing a layer");
    broken([](Json& v) { v["layer_types"][0] = "chunked_attention"; }, "unknown layer kind");
    broken([](Json& v) { v["layer_rope_theta"].erase(0); }, "rotary bases missing a layer");
    broken([](Json& v) { v["layer_rope_theta"][0] = 10000.0; }, "two rotary bases accepted");
    broken([](Json& v) { v["layer_rope_theta"][1] = -1.0; }, "negative rotary base accepted");
    broken([](Json& v) { v["rope_parameters"]["rope_type"] = "yarn"; }, "YaRN accepted");
    broken([](Json& v) { v["rope_parameters"]["rope_theta"] = 1000000.0; },
           "rope_parameters differing from layer_rope_theta accepted");
    broken([](Json& v) { v["num_hidden_layers"] = 51; }, "layer lists longer than the layers");

    // The members without effect are optional.
    auto lean = base;
    for (const char* name : {"initializer_range", "use_cache", "bos_token_id", "eos_token_id",
                             "pad_token_id", "rope_parameters", "attention_dropout"}) {
        lean.erase(name);
    }
    check_geometry(glimmer::parse_text_config(lean), 52);
    auto listed            = base;
    listed["eos_token_id"] = {200001, 200008};
    check_geometry(glimmer::parse_text_config(listed), 52);

    artifact::Directory directory;
    directory.components["text"].config = base;
    require(glimmer::is_glimmer(directory), "the Glimmer component is recognized");
    require(glimmer::parse_config(directory, {}).text.num_hidden_layers == 52, "Text backbone");
    require(glimmer::parse_config(directory, {.purpose = EnginePurpose::CausalScoring})
                    .text.vocab_size == 202048,
            "scoring purpose");
    // The Qwen path refuses the component: it is never read as a Qwen model.
    try {
        (void)qwen3_5::parse_config(directory, {});
        throw std::runtime_error("the Qwen parser accepted a Glimmer text component");
    } catch (const artifact::ArtifactError& error) {
        std::cout << "Qwen path rejects the Glimmer component: " << error.what() << '\n';
    }
    artifact::Directory qwen;
    qwen.components["text"].config = {{"architectures", {"Qwen3_5ForCausalLM"}},
                                      {"model_type", "qwen3_5_text"}};
    require(!glimmer::is_glimmer(qwen), "a Qwen component is not Glimmer");
    artifact::Directory multimodal;
    multimodal.components["text"].config = checkpoint_config();
    require(!glimmer::is_glimmer(multimodal), "the checkpoint's top-level config is not the Text "
                                              "component");
}

} // namespace

int main() {
    try {
        released();
        synthetic();
        rejections();
        std::cout << "OK glimmer config\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
