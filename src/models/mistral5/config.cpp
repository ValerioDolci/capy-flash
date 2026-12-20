#include "models/mistral5/config.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::mistral5 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

std::uint32_t dimension(const Json& config, const char* name) {
    const auto n = artifact::require_u64(config.at(name), name, true);
    if (n > std::numeric_limits<std::int32_t>::max()) {
        throw ArtifactError(std::string(name) + ": config dimension exceeds i32");
    }
    return static_cast<std::uint32_t>(n);
}

float positive_float(const Json& config, const char* name) {
    const auto& value = config.at(name);
    if (!value.is_number()) { throw ArtifactError(std::string(name) + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(std::string(name) + " must be positive finite FP32");
    }
    return result;
}

// A member the reference reads but this family supports at one value only.
void fixed(const Json& config, const char* name, const Json& expected) {
    if (config.contains(name) && config.at(name) != expected) {
        throw ArtifactError(std::string(name) + ": supported value is " + expected.dump());
    }
}

DsaConfig parse_dsa(const Json& value, bool text) {
    artifact::require_members(
        value, {"topk", "n_heads", "head_dim", "norm_eps", "fp8_kv_cache"},
        {"rope_head_dim", "match_nope", "ssmax_scaling", "sharing", "fp8_indexer"},
        text ? "dsa" : "mtp.dsa");
    fixed(value, "rope_head_dim", 0);
    fixed(value, "match_nope", true);
    fixed(value, "ssmax_scaling", false);
    fixed(value, "fp8_indexer", true);
    if (!text) { fixed(value, "sharing", nullptr); }
    DsaConfig out;
    out.top_k    = dimension(value, "topk");
    out.heads    = dimension(value, "n_heads");
    out.head_dim = dimension(value, "head_dim");
    out.norm_eps = positive_float(value, "norm_eps");
    if (!value.at("fp8_kv_cache").is_boolean()) {
        throw ArtifactError("dsa.fp8_kv_cache must be a boolean");
    }
    out.fp8_kv_cache = value.at("fp8_kv_cache").get<bool>();
    return out;
}

void parse_moe(const Json& moe, TextConfig& out) {
    artifact::require_members(moe,
                              {"num_experts", "num_experts_per_tok", "routed_scale",
                               "expert_hidden_dim", "expert_latent_dim", "num_shared_experts"},
                              {"expert_parallel", "expert_model_parallel", "route_every_n",
                               "first_k_dense_replace", "num_expert_groups",
                               "num_expert_groups_per_tok", "expert_latent_rms_norm",
                               "shortcut_moe_pos1", "experts_fake_quant", "renorm_strategy",
                               "use_load_balancing_bias", "router_bias_space"},
                              "moe");
    fixed(moe, "expert_parallel", 1);
    fixed(moe, "expert_model_parallel", 1);
    fixed(moe, "route_every_n", 1);
    fixed(moe, "first_k_dense_replace", 0);
    fixed(moe, "num_expert_groups", 1);
    fixed(moe, "num_expert_groups_per_tok", 1);
    fixed(moe, "expert_latent_rms_norm", true);
    fixed(moe, "shortcut_moe_pos1", true);
    fixed(moe, "experts_fake_quant", "mxfp4");
    fixed(moe, "renorm_strategy", "NORMALIZED_SIGMOID");
    fixed(moe, "use_load_balancing_bias", true);
    fixed(moe, "router_bias_space", "score");
    out.num_experts         = dimension(moe, "num_experts");
    out.experts_per_token   = dimension(moe, "num_experts_per_tok");
    out.route_scale         = positive_float(moe, "routed_scale");
    out.expert_intermediate = dimension(moe, "expert_hidden_dim");
    out.expert_latent       = dimension(moe, "expert_latent_dim");
    if (dimension(moe, "num_shared_experts") != 1) {
        throw ArtifactError("moe.num_shared_experts: supported value is 1");
    }
    out.shared_intermediate = out.expert_intermediate;
    if (out.experts_per_token > out.num_experts) {
        throw ArtifactError("selected experts exceed expert count");
    }
}

void parse_gdp(const Json& gdp, TextConfig& out) {
    artifact::require_members(gdp,
                              {"n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim",
                               "conv_kernel_size", "num_householder"},
                              {"output_gate", "decay"}, "gdp");
    fixed(gdp, "output_gate", "mamba2");
    if (gdp.contains("decay")) {
        const auto& decay = gdp.at("decay");
        artifact::require_members(decay, {}, {"activation", "lower_bound"}, "gdp.decay");
        fixed(decay, "activation", "softplus");
        fixed(decay, "lower_bound", nullptr);
    }
    out.gdp_heads       = dimension(gdp, "n_qk_heads");
    out.gdp_key_dim     = dimension(gdp, "qk_head_dim");
    out.gdp_value_dim   = dimension(gdp, "v_head_dim");
    out.gdp_conv_kernel = dimension(gdp, "conv_kernel_size");
    out.gdp_householder = dimension(gdp, "num_householder");
    if (dimension(gdp, "n_v_heads") != out.gdp_heads) {
        throw ArtifactError("gdp.n_v_heads must equal gdp.n_qk_heads");
    }
}

void parse_residual(const Json& residual, TextConfig& out) {
    artifact::require_members(residual, {"wide_residual"}, {"residual_discount"}, "residual");
    fixed(residual, "residual_discount", nullptr);
    const auto& wide = residual.at("wide_residual");
    artifact::require_members(wide, {"num_residuals", "retention"},
                              {"wide_embedding", "write_init_scale"}, "residual.wide_residual");
    fixed(wide, "wide_embedding", false);
    const auto& retention = wide.at("retention");
    artifact::require_members(retention, {"max_forget"}, {"init"},
                              "residual.wide_residual.retention");
    // ops::wide_residual_step: retention 1 - 0.1 * sigmoid(-logit).
    fixed(retention, "max_forget", 0.1);
    out.residual_streams = dimension(wide, "num_residuals");
}

void parse_mtp(const Json& mtp, TextConfig& out) {
    artifact::require_members(mtp, {"n_layers", "depth", "dsa"},
                              {"ragged_attention", "target_activation_layers", "norm_strategy",
                               "dspark", "is_moe", "nope", "shortcut_moe"},
                              "mtp");
    fixed(mtp, "ragged_attention", nullptr);
    fixed(mtp, "target_activation_layers", "-1");
    fixed(mtp, "norm_strategy", "megatron");
    fixed(mtp, "dspark", nullptr);
    fixed(mtp, "is_moe", true);
    fixed(mtp, "nope", "nope");
    fixed(mtp, "shortcut_moe", true);
    out.mtp_layers = dimension(mtp, "n_layers");
    out.mtp_depth  = dimension(mtp, "depth");
    if (out.mtp_layers != 1) { throw ArtifactError("mtp.n_layers: supported value is 1"); }
    out.mtp_dsa = parse_dsa(mtp.at("dsa"), false);
}

// hybrid_layer_pattern → blocks; dsa.sharing must mark exactly the attention sublayers `full`.
std::vector<Block> parse_blocks(const Json& value, std::uint32_t sublayers) {
    const auto& pattern_value = value.at("hybrid_layer_pattern");
    const auto& sharing_value = value.at("dsa").at("sharing");
    if (!pattern_value.is_string() || !sharing_value.is_string()) {
        throw ArtifactError("hybrid_layer_pattern and dsa.sharing must be strings");
    }
    const auto pattern = pattern_value.get<std::string>();
    if (pattern.size() != sublayers) {
        throw ArtifactError("hybrid_layer_pattern must have n_layers entries");
    }
    std::vector<std::string> sharing;
    const auto text = sharing_value.get<std::string>();
    for (std::size_t begin = 0;;) {
        const auto end = text.find(',', begin);
        sharing.push_back(text.substr(begin, end - begin));
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    if (sharing.size() != sublayers) {
        throw ArtifactError("dsa.sharing must have n_layers entries");
    }

    std::vector<Block> blocks;
    std::uint32_t gdp = 0, attention = 0, moe = 0, dense = 0;
    for (std::uint32_t n = 0; n < sublayers; ++n) {
        const char kind    = pattern[n];
        const bool attends = kind == '*';
        if (sharing[n] != (attends ? "full" : "off")) {
            throw ArtifactError("dsa.sharing: sublayer " + std::to_string(n) + " must be " +
                                (attends ? "full" : "off") + " (no indexer sharing)");
        }
        if (kind == 'M' || kind == '*') {
            Block block;
            block.mixer                             = attends ? Mixer::Attention : Mixer::Gdp;
            block.mixer_layer                       = n;
            block.ffn_layer                         = n;
            (attends ? block.attention : block.gdp) = attends ? attention++ : gdp++;
            blocks.push_back(block);
        } else if (kind == '-' || kind == 'E') {
            if (blocks.empty() || blocks.back().ffn != Ffn::None ||
                blocks.back().mixer_layer + 1 != n) {
                throw ArtifactError("hybrid_layer_pattern: an FFN sublayer must follow a mixer");
            }
            auto& block = blocks.back();
            if (kind == 'E') {
                block.ffn = Ffn::Moe;
                block.moe = moe++;
            } else {
                block.ffn       = Ffn::Dense;
                block.ffn_layer = n;
                block.dense     = dense++;
            }
        } else {
            throw ArtifactError("hybrid_layer_pattern: unknown sublayer '" + std::string(1, kind) +
                                "'");
        }
    }
    return blocks;
}

} // namespace

std::uint32_t TextConfig::count(Mixer mixer) const noexcept {
    return static_cast<std::uint32_t>(std::count_if(
        blocks.begin(), blocks.end(), [&](const Block& b) { return b.mixer == mixer; }));
}

std::uint32_t TextConfig::count(Ffn ffn) const noexcept {
    return static_cast<std::uint32_t>(
        std::count_if(blocks.begin(), blocks.end(), [&](const Block& b) { return b.ffn == ffn; }));
}

TextConfig parse_text_config(const Json& value) {
    artifact::require_members(value,
                              {"architectures", "model_type", "dim", "n_layers", "head_dim",
                               "hidden_dim", "n_heads", "n_kv_heads", "norm_eps", "vocab_size",
                               "max_position_embeddings", "dsa", "moe", "gdp", "residual",
                               "hybrid_layer_pattern", "squared_relu_tanh_clamp_scale"},
                              {"rope_theta",
                               "tied_embeddings",
                               "ragged_attention",
                               "nope",
                               "softmax_tanh_gating",
                               "llama_4_scaling",
                               "q_lora_rank",
                               "qk_rope_head_dim",
                               "qk_nope_head_dim",
                               "kv_lora_rank",
                               "v_head_dim",
                               "ssmax_scaling",
                               "lerope",
                               "yarn",
                               "kv_sharing",
                               "mtp",
                               "layer_naming_convention",
                               "ffn_type",
                               "unemb_logits_in_fp32",
                               "quantization",
                               "converted"},
                              "Mistral 5 text config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1 || names[0] != std::string(kTextArchitecture) ||
        value.at("model_type") != std::string(kTextModelType)) {
        throw ArtifactError("text component is not " + std::string(kTextArchitecture) + "/" +
                            std::string(kTextModelType));
    }
    // NoPE everywhere (rope_theta is present and unused), separate embedding and head, FP32
    // logits, no attention variants.
    fixed(value, "tied_embeddings", false);
    fixed(value, "ragged_attention", nullptr);
    fixed(value, "nope", "nope");
    fixed(value, "softmax_tanh_gating", nullptr);
    fixed(value, "llama_4_scaling", nullptr);
    for (const char* name : {"q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "kv_lora_rank",
                             "v_head_dim", "yarn", "kv_sharing"}) {
        fixed(value, name, nullptr);
    }
    fixed(value, "ssmax_scaling", false);
    fixed(value, "lerope", false);
    fixed(value, "layer_naming_convention", "megatron");
    fixed(value, "ffn_type", "squared_relu");
    fixed(value, "unemb_logits_in_fp32", true);
    if (value.contains("converted")) {
        const auto& converted = value.at("converted");
        artifact::require_members(converted, {}, {"PackMxfp4RoutedExperts"}, "converted");
        fixed(converted, "PackMxfp4RoutedExperts", true);
    }

    TextConfig out;
    out.hidden_size             = dimension(value, "dim");
    out.num_sublayers           = dimension(value, "n_layers");
    out.head_dim                = dimension(value, "head_dim");
    out.dense_intermediate      = dimension(value, "hidden_dim");
    out.num_attention_heads     = dimension(value, "n_heads");
    out.num_key_value_heads     = dimension(value, "n_kv_heads");
    out.rms_norm_eps            = positive_float(value, "norm_eps");
    out.vocab_size              = dimension(value, "vocab_size");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.relu2_cap               = positive_float(value, "squared_relu_tanh_clamp_scale");
    if (value.contains("rope_theta")) { (void)positive_float(value, "rope_theta"); }
    out.dsa = parse_dsa(value.at("dsa"), true);
    parse_moe(value.at("moe"), out);
    parse_gdp(value.at("gdp"), out);
    parse_residual(value.at("residual"), out);
    if (value.contains("mtp")) { parse_mtp(value.at("mtp"), out); }
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    out.blocks = parse_blocks(value, out.num_sublayers);
    return out;
}

VisionConfig parse_vision_config(const artifact::Json& value) {
    if (!value.is_object()) { throw ArtifactError("vision config must be an object"); }
    const VisionConfig expected;
    const auto integer = [&](const char* key, std::uint32_t want) {
        const auto it = value.find(key);
        if (it == value.end() || !it->is_number_integer() || it->get<std::int64_t>() != want) {
            throw ArtifactError(std::string("vision.") + key + ": expected " +
                                std::to_string(want));
        }
    };
    const auto boolean = [&](const char* key, bool want) {
        const auto it = value.find(key);
        if (it == value.end() || !it->is_boolean() || it->get<bool>() != want) {
            throw ArtifactError(std::string("vision.") + key + ": expected " +
                                (want ? "true" : "false"));
        }
    };
    integer("hidden_size", expected.hidden_size);
    integer("num_hidden_layers", expected.num_layers);
    integer("num_attention_heads", expected.num_heads);
    integer("intermediate_size", expected.intermediate_size);
    integer("num_channels", expected.num_channels);
    integer("patch_size", expected.patch_size);
    integer("image_size", expected.max_image_size);
    integer("max_image_size", expected.max_image_size);
    integer("spatial_merge_size", expected.merge_size);
    integer("image_token_id", static_cast<std::uint32_t>(expected.image_token_id));
    integer("image_break_token_id", static_cast<std::uint32_t>(expected.image_break_id));
    integer("image_end_token_id", static_cast<std::uint32_t>(expected.image_end_id));
    boolean("add_pre_mm_projector_layer_norm", true);
    boolean("adapter_bias", false);
    boolean("projector_gelu_tanh_approximate", true);
    const auto theta = value.find("rope_theta");
    if (theta == value.end() || !theta->is_number() ||
        theta->get<double>() != expected.rope_theta) {
        throw ArtifactError("vision.rope_theta: expected 10000");
    }
    const auto projector = value.find("mm_projector_id");
    if (projector == value.end() || !projector->is_string() || *projector != "patch_merge") {
        throw ArtifactError("vision.mm_projector_id: expected patch_merge");
    }
    const auto text = value.find("text_hidden_size");
    if (text == value.end() || !text->is_number_integer() || text->get<std::int64_t>() <= 0) {
        throw ArtifactError("vision.text_hidden_size: expected a positive integer");
    }
    static constexpr const char* kKnown[] = {"hidden_size",
                                             "num_hidden_layers",
                                             "num_attention_heads",
                                             "intermediate_size",
                                             "num_channels",
                                             "patch_size",
                                             "image_size",
                                             "max_image_size",
                                             "spatial_merge_size",
                                             "image_token_id",
                                             "image_break_token_id",
                                             "image_end_token_id",
                                             "add_pre_mm_projector_layer_norm",
                                             "adapter_bias",
                                             "projector_gelu_tanh_approximate",
                                             "rope_theta",
                                             "mm_projector_id",
                                             "text_hidden_size"};
    for (auto it = value.begin(); it != value.end(); ++it) {
        if (std::none_of(std::begin(kKnown), std::end(kKnown),
                         [&](const char* key) { return it.key() == key; })) {
            throw ArtifactError("vision." + it.key() + ": unsupported member");
        }
    }
    VisionConfig out;
    out.text_hidden_size = static_cast<std::uint32_t>(text->get<std::int64_t>());
    return out;
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        if (options.speculative != SpeculativeBackend::None && !options.mtp()) {
            throw ArtifactError("Mistral 5 speculates with its MTP layer only");
        }
        Config out{parse_text_config(directory.component("text").config), false};
        if (options.mtp() && directory.components.contains("mtp")) {
            const auto& mtp   = directory.component("mtp");
            const auto& names = mtp.config.find("architectures");
            if (names == mtp.config.end() || !names->is_array() || names->size() != 1 ||
                (*names)[0] != std::string(kMtpArchitecture) || mtp.target != "text") {
                throw ArtifactError("mtp component is not " + std::string(kMtpArchitecture) +
                                    " of the text component");
            }
            if (out.text.mtp_layers == 0) {
                throw ArtifactError("the mtp component needs the text config's mtp member");
            }
            out.mtp = true;
        }
        if (options.vision) {
            if (!directory.components.contains("vision")) {
                throw ArtifactError("--vision needs an artifact with the vision component "
                                    "(tools/capy_flash/add_vision.py)");
            }
            const auto& vision = directory.component("vision");
            if (vision.target != "text") {
                throw ArtifactError("the vision component must target the text component");
            }
            out.vision = parse_vision_config(vision.config);
            if (out.vision->text_hidden_size != out.text.hidden_size) {
                throw ArtifactError("vision text_hidden_size differs from the text hidden size");
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Mistral 5 config: ") + error.what());
    }
}

bool is_mistral5(const artifact::Directory& directory) {
    const auto found = directory.components.find("text");
    if (found == directory.components.end()) { return false; }
    const auto& config = found->second.config;
    const auto names   = config.find("architectures");
    const auto type    = config.find("model_type");
    return names != config.end() && names->is_array() && names->size() == 1 &&
           (*names)[0] == std::string(kTextArchitecture) && type != config.end() &&
           *type == std::string(kTextModelType);
}

} // namespace ninfer::models::mistral5
