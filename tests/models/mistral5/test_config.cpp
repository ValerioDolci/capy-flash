// Mistral 5 Text config (models/mistral5/config.h), host only.
//
// 1. The released checkpoint's params.json as the converter stores it (without vision_encoder,
//    plus the Text architecture and model type): every dimension, and the 40 blocks against an
//    independent table written from the block list (mixer, FFN, checkpoint sublayers, ordinals).
// 2. Rejections: unknown members (vision_encoder among them), unsupported fixed values, a pattern
//    or an indexer sharing this family does not run, a different architecture.
// 3. parse_config and is_mistral5 on a directory: options other than the Text backbone and its
//    MTP layer are refused; the mtp component is checked and optional.

#include "artifact/fixture.h"
#include "models/mistral5/config.h"

#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using artifact::Json;
using mistral5::Ffn;
using mistral5::Mixer;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

Json component() {
    std::ifstream stream(std::string(NINFER_SOURCE_DIR "/tests/models/mistral5/params_real.json"));
    if (!stream) { throw std::runtime_error("cannot read params_real.json"); }
    auto value             = Json::parse(stream);
    value["architectures"] = Json::array({"Mistral5ForCausalLM"});
    value["model_type"]    = "mistral5";
    return value;
}

// The 40 blocks of NemoChonk Nano by kind, and the attention sublayers.
const std::set<std::uint32_t> kAttentionBlocks{3, 7, 12, 17, 22, 27, 32, 36};
const std::set<std::uint32_t> kBareGdpBlocks{2, 6, 11, 16, 21, 26, 31, 35};
const std::set<std::uint32_t> kDenseBlocks{0, 1, 38, 39};
const std::set<std::uint32_t> kAttentionSublayers{5, 12, 21, 30, 39, 48, 57, 64};
const std::set<std::uint32_t> kDenseSublayers{1, 3, 69, 71};

void released() {
    const auto c = mistral5::parse_text_config(component());
    require(c.hidden_size == 3072 && c.vocab_size == 262144 && c.num_sublayers == 72 &&
                c.max_position_embeddings == 1048576 && c.rms_norm_eps == 1e-5F,
            "model dimensions");
    require(c.num_attention_heads == 16 && c.num_key_value_heads == 1 && c.head_dim == 256 &&
                c.query_width() == 4096 && c.key_width() == 256,
            "attention geometry");
    require(c.dsa.top_k == 2048 && c.dsa.heads == 4 && c.dsa.head_dim == 128 &&
                c.dsa.norm_eps == 1e-6F && c.dsa.fp8_kv_cache,
            "text indexer");
    require(c.gdp_heads == 24 && c.gdp_key_dim == 128 && c.gdp_value_dim == 64 &&
                c.gdp_conv_kernel == 4 && c.gdp_householder == 3,
            "GDP geometry");
    require(c.gdp_query_rows() == 3072 && c.gdp_key_rows() == 9216 && c.gdp_value_rows() == 4608 &&
                c.gdp_gate_rows() == 1536 && c.gdp_beta_rows() == 72 &&
                c.gdp_conv_channels() == 16896 && c.gdp_input_rows() == 18528,
            "GDP projection rows");
    require(c.dense_intermediate == 12288 && c.relu2_cap == 16.0F, "dense FFN");
    require(c.num_experts == 512 && c.experts_per_token == 10 && c.expert_intermediate == 4096 &&
                c.expert_latent == 768 && c.shared_intermediate == 4096 && c.route_scale == 3.16F,
            "MoE geometry");
    require(c.residual_streams == 3, "wide residual");
    require(c.mtp_layers == 1 && c.mtp_depth == 3 && c.mtp_dsa.top_k == 2048 &&
                !c.mtp_dsa.fp8_kv_cache,
            "MTP layer");

    require(c.num_blocks() == 40, "40 blocks");
    require(c.count(Mixer::Attention) == 8 && c.count(Mixer::Gdp) == 32, "mixers");
    require(c.count(Ffn::Moe) == 28 && c.count(Ffn::Dense) == 4 && c.count(Ffn::None) == 8, "FFNs");
    std::uint32_t gdp = 0, attention = 0, moe = 0, dense = 0, next = 0;
    std::set<std::uint32_t> attention_sublayers, dense_sublayers;
    for (std::uint32_t b = 0; b < 40; ++b) {
        const auto& block  = c.blocks[b];
        const bool attends = kAttentionBlocks.contains(b);
        const Ffn ffn      = kBareGdpBlocks.contains(b) ? Ffn::None
                             : kDenseBlocks.contains(b) ? Ffn::Dense
                                                        : Ffn::Moe;
        require(block.mixer == (attends ? Mixer::Attention : Mixer::Gdp), "block mixer");
        require(block.ffn == ffn, "block FFN");
        require(block.mixer_layer == next, "mixer sublayer follows the previous block");
        next = block.mixer_layer + (ffn == Ffn::None ? 1 : 2);
        require(block.ffn_layer == block.mixer_layer + (ffn == Ffn::Dense ? 1 : 0),
                "FFN tensors under the mixer (MoE) or the next sublayer (dense)");
        require(block.gdp == (attends ? mistral5::kNoIndex : gdp++), "GDP ordinal");
        require(block.attention == (attends ? attention++ : mistral5::kNoIndex),
                "attention ordinal");
        require(block.moe == (ffn == Ffn::Moe ? moe++ : mistral5::kNoIndex), "MoE ordinal");
        require(block.dense == (ffn == Ffn::Dense ? dense++ : mistral5::kNoIndex), "dense ordinal");
        if (attends) { attention_sublayers.insert(block.mixer_layer); }
        if (ffn == Ffn::Dense) { dense_sublayers.insert(block.ffn_layer); }
    }
    require(next == 72, "the blocks cover the 72 sublayers");
    require(attention_sublayers == kAttentionSublayers, "attention sublayers");
    require(dense_sublayers == kDenseSublayers, "dense FFN sublayers");
}

void rejections() {
    const Json base   = component();
    const auto refuse = [&](auto edit, const char* message) {
        Json value = base;
        edit(value);
        rejects([&] { (void)mistral5::parse_text_config(value); }, message);
    };
    refuse([](Json& v) { v["vision_encoder"] = Json::object(); }, "vision_encoder");
    refuse([](Json& v) { v["unknown"] = 1; }, "unknown member");
    refuse([](Json& v) { v.erase("dim"); }, "missing dim");
    refuse([](Json& v) { v["architectures"] = Json::array({"Mistral3ForCausalLM"}); },
           "architecture");
    refuse([](Json& v) { v["model_type"] = "mistral"; }, "model type");
    refuse([](Json& v) { v["nope"] = "rope"; }, "RoPE");
    refuse([](Json& v) { v["tied_embeddings"] = true; }, "tied embeddings");
    refuse([](Json& v) { v["yarn"] = Json::object(); }, "yarn");
    refuse([](Json& v) { v["ffn_type"] = "swiglu"; }, "FFN type");
    refuse([](Json& v) { v["moe"]["experts_fake_quant"] = "nvfp4"; }, "expert format");
    refuse([](Json& v) { v["moe"]["renorm_strategy"] = "SOFTMAX"; }, "router");
    refuse([](Json& v) { v["moe"]["num_shared_experts"] = 2; }, "two shared experts");
    refuse([](Json& v) { v["moe"]["num_experts_per_tok"] = 513; }, "top-k above experts");
    refuse([](Json& v) { v["gdp"]["n_v_heads"] = 12; }, "GVA in the GDP");
    refuse([](Json& v) { v["gdp"]["output_gate"] = "sigmoid"; }, "GDP output gate");
    refuse([](Json& v) { v["gdp"]["decay"]["lower_bound"] = 0.5; }, "decay lower bound");
    refuse([](Json& v) { v["residual"]["wide_residual"]["retention"]["max_forget"] = 0.2; },
           "retention range");
    refuse([](Json& v) { v["residual"]["wide_residual"]["wide_embedding"] = true; },
           "wide embedding");
    refuse([](Json& v) { v["dsa"]["rope_head_dim"] = 64; }, "indexer RoPE");
    refuse([](Json& v) { v["mtp"]["n_layers"] = 2; }, "two MTP layers");
    refuse([](Json& v) { v["mtp"]["dsa"]["sharing"] = "full"; }, "MTP sharing");
    refuse(
        [](Json& v) {
            auto p                    = v["hybrid_layer_pattern"].get<std::string>();
            v["hybrid_layer_pattern"] = p.substr(1);
        },
        "pattern length");
    refuse(
        [](Json& v) {
            auto p                    = v["hybrid_layer_pattern"].get<std::string>();
            p[1]                      = 'E';
            p[2]                      = '-';
            v["hybrid_layer_pattern"] = p;
        },
        "FFN without a mixer");
    refuse(
        [](Json& v) {
            auto p                    = v["hybrid_layer_pattern"].get<std::string>();
            p[0]                      = 'X';
            v["hybrid_layer_pattern"] = p;
        },
        "unknown sublayer");
    refuse(
        [](Json& v) {
            auto s = v["dsa"]["sharing"].get<std::string>();
            s.replace(s.find("full"), 4, "shared");
            v["dsa"]["sharing"] = s;
        },
        "indexer sharing");
    refuse(
        [](Json& v) {
            auto s = v["dsa"]["sharing"].get<std::string>();
            s.replace(0, 3, "full");
            v["dsa"]["sharing"] = s;
        },
        "indexer on a GDP sublayer");
}

void directory() {
    artifact::Directory directory;
    directory.components["text"].config = component();
    require(mistral5::is_mistral5(directory), "is_mistral5");
    LoadOptions options;
    auto config = mistral5::parse_config(directory, options);
    require(config.text.num_blocks() == 40 && !config.mtp, "text only");
    options.speculative = SpeculativeBackend::Mtp;
    require(!mistral5::parse_config(directory, options).mtp, "--spec mtp without the component");

    artifact::Directory drafted      = directory;
    drafted.components["mtp"].config = Json{{"architectures", Json::array({"Mistral5MTP"})}};
    drafted.components["mtp"].target = "text";
    require(mistral5::parse_config(drafted, options).mtp, "the mtp component");
    options.speculative = SpeculativeBackend::None;
    require(!mistral5::parse_config(drafted, options).mtp, "the mtp component without --spec mtp");

    for (auto backend : {SpeculativeBackend::DFlash2, SpeculativeBackend::Auto}) {
        LoadOptions o;
        o.speculative = backend;
        rejects([&] { (void)mistral5::parse_config(drafted, o); }, "other drafters");
    }
    LoadOptions vision;
    vision.vision = true;
    rejects([&] { (void)mistral5::parse_config(directory, vision); }, "--vision");

    options.speculative            = SpeculativeBackend::Mtp;
    artifact::Directory wrong      = drafted;
    wrong.components["mtp"].target = std::nullopt;
    rejects([&] { (void)mistral5::parse_config(wrong, options); }, "mtp without its target");
    wrong                          = drafted;
    wrong.components["mtp"].config = Json{{"architectures", Json::array({"Qwen4ExpMTP"})}};
    rejects([&] { (void)mistral5::parse_config(wrong, options); }, "another MTP architecture");

    artifact::Directory other                     = directory;
    other.components["text"].config["model_type"] = "mistral";
    require(!mistral5::is_mistral5(other), "is_mistral5 on another model type");
}

} // namespace

int main() {
    try {
        released();
        rejections();
        directory();
        std::cout << "OK mistral5 config\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
