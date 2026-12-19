#include "models/glimmer/config.h"

#include <cmath>
#include <limits>
#include <string>

namespace ninfer::models::glimmer {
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

float positive_float(const Json& value, const std::string& name) {
    if (!value.is_number()) { throw ArtifactError(name + " must be a real value"); }
    const float result = value.get<float>();
    if (!std::isfinite(result) || result <= 0) {
        throw ArtifactError(name + " must be positive finite FP32");
    }
    return result;
}

float positive_float(const Json& config, const char* name) {
    return positive_float(config.at(name), std::string(name));
}

// A member the reference reads but this implementation supports at one value only.
void fixed(const Json& config, const char* name, const Json& expected) {
    if (config.contains(name) && config.at(name) != expected) {
        throw ArtifactError(std::string(name) + ": supported value is " + expected.dump());
    }
}

// A token id the reference keeps in the config (a scalar, or a list for eos_token_id): each one
// names a vocabulary row. The frontend takes its stop tokens from generation_config.json.
void token_ids(const Json& config, const char* name, std::uint32_t vocabulary) {
    if (!config.contains(name)) { return; }
    const auto& value = config.at(name);
    const auto check  = [&](const Json& id) {
        if (artifact::require_u64(id, name) >= vocabulary) {
            throw ArtifactError(std::string(name) + " is outside the vocabulary");
        }
    };
    if (value.is_array()) {
        if (value.empty()) { throw ArtifactError(std::string(name) + " is an empty list"); }
        for (const auto& id : value) { check(id); }
    } else {
        check(value);
    }
}

} // namespace

TextConfig parse_text_config(const Json& value) {
    artifact::require_members(
        value,
        {"architectures", "model_type", "hidden_size", "intermediate_size", "num_hidden_layers",
         "vocab_size", "max_position_embeddings", "rms_norm_eps", "post_norm_eps",
         "num_attention_heads", "num_key_value_heads", "head_dim", "sliding_window", "layer_types",
         "layer_rope_theta", "qk_scale_factor", "output_multiplier", "final_logit_softcapping"},
        {"attention_bias", "attention_dropout", "hidden_activation", "tie_word_embeddings",
         "rope_parameters", "bos_token_id", "eos_token_id", "pad_token_id", "initializer_range",
         "use_cache", "dtype", "torch_dtype"},
        "Glimmer text config");
    const auto& names = value.at("architectures");
    if (!names.is_array() || names.size() != 1 || names[0] != std::string(kTextArchitecture) ||
        value.at("model_type") != std::string(kTextModelType)) {
        throw ArtifactError("text component is not " + std::string(kTextArchitecture) + "/" +
                            std::string(kTextModelType));
    }
    TextConfig out;
    out.hidden_size             = dimension(value, "hidden_size");
    out.intermediate_size       = dimension(value, "intermediate_size");
    out.num_hidden_layers       = dimension(value, "num_hidden_layers");
    out.vocab_size              = dimension(value, "vocab_size");
    out.max_position_embeddings = dimension(value, "max_position_embeddings");
    out.rms_norm_eps            = positive_float(value, "rms_norm_eps");
    out.post_norm_eps           = positive_float(value, "post_norm_eps");
    out.num_attention_heads     = dimension(value, "num_attention_heads");
    out.num_key_value_heads     = dimension(value, "num_key_value_heads");
    out.head_dim                = dimension(value, "head_dim");
    out.sliding_window          = dimension(value, "sliding_window");
    out.qk_scale                = positive_float(value, "qk_scale_factor");
    out.output_multiplier       = positive_float(value, "output_multiplier");
    out.final_logit_softcap     = positive_float(value, "final_logit_softcapping");

    fixed(value, "attention_bias", false);
    fixed(value, "attention_dropout", 0.0);
    fixed(value, "hidden_activation", "silu");
    fixed(value, "tie_word_embeddings", false);
    fixed(value, "dtype", "bfloat16");
    fixed(value, "torch_dtype", "bfloat16");
    // Training and runtime switches of the reference with no effect on the forward.
    if (value.contains("initializer_range")) { (void)positive_float(value, "initializer_range"); }
    if (value.contains("use_cache") && !value.at("use_cache").is_boolean()) {
        throw ArtifactError("use_cache must be a boolean");
    }
    token_ids(value, "bos_token_id", out.vocab_size);
    token_ids(value, "eos_token_id", out.vocab_size);
    token_ids(value, "pad_token_id", out.vocab_size);

    if (out.head_dim != kHeadDim) {
        throw ArtifactError("head_dim: supported value is " + std::to_string(kHeadDim));
    }
    if (out.sliding_window != kSlidingWindow) {
        throw ArtifactError("sliding_window: supported value is " + std::to_string(kSlidingWindow));
    }
    if (out.num_attention_heads % out.num_key_value_heads) {
        throw ArtifactError("attention query heads must be divisible by KV heads");
    }
    if (out.hidden_size % 16) {
        throw ArtifactError("hidden_size must be a multiple of the 16-element NVFP4 groups");
    }
    const std::uint64_t padded = (std::uint64_t(out.vocab_size) + kHeadRowAlignment - 1) /
                                 kHeadRowAlignment * kHeadRowAlignment;
    if (padded > std::numeric_limits<std::int32_t>::max()) {
        throw ArtifactError("vocab_size: the padded output head exceeds i32");
    }
    out.padded_vocab_size = static_cast<std::uint32_t>(padded);

    // layer_types names each layer's attention; layer_rope_theta its rotary base (0: none). Every
    // rotated layer shares one base, the rope_parameters' when present.
    const auto& types  = value.at("layer_types");
    const auto& thetas = value.at("layer_rope_theta");
    if (!types.is_array() || types.size() != out.num_hidden_layers || !thetas.is_array() ||
        thetas.size() != out.num_hidden_layers) {
        throw ArtifactError("layer_types and layer_rope_theta must name every layer");
    }
    for (std::uint32_t layer = 0; layer < out.num_hidden_layers; ++layer) {
        const std::string at = "[" + std::to_string(layer) + "]";
        if (types[layer] == "sliding_attention") {
            out.layer_types.push_back(LayerKind::Local);
        } else if (types[layer] == "full_attention") {
            out.layer_types.push_back(LayerKind::Global);
        } else {
            throw ArtifactError("layer_types" + at +
                                ": supported values are sliding_attention, full_attention");
        }
        const auto& theta = thetas[layer];
        if (!theta.is_number()) {
            throw ArtifactError("layer_rope_theta" + at + " is not a number");
        }
        if (theta.get<double>() == 0.0) {
            out.rotary.push_back(false);
            continue;
        }
        const float base = positive_float(theta, "layer_rope_theta" + at);
        if (out.rope_theta != 0 && base != out.rope_theta) {
            throw ArtifactError("layer_rope_theta: every rotated layer must share one base");
        }
        out.rope_theta = base;
        out.rotary.push_back(true);
    }
    if (value.contains("rope_parameters")) {
        const auto& rope = value.at("rope_parameters");
        artifact::require_members(rope, {}, {"rope_type", "rope_theta"}, "Glimmer rope_parameters");
        fixed(rope, "rope_type", "default");
        if (rope.contains("rope_theta") && out.rope_theta != 0 &&
            positive_float(rope, "rope_theta") != out.rope_theta) {
            throw ArtifactError("rope_parameters.rope_theta differs from layer_rope_theta");
        }
    }
    return out;
}

bool is_glimmer(const artifact::Directory& directory) {
    const auto found = directory.components.find("text");
    if (found == directory.components.end()) { return false; }
    const auto& config = found->second.config;
    const auto names   = config.find("architectures");
    const auto type    = config.find("model_type");
    return names != config.end() && names->is_array() && names->size() == 1 &&
           (*names)[0] == std::string(kTextArchitecture) && type != config.end() &&
           *type == std::string(kTextModelType);
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    try {
        if (options.purpose != EnginePurpose::Generation &&
            options.purpose != EnginePurpose::CausalScoring) {
            throw ArtifactError("unknown loading purpose");
        }
        return Config{parse_text_config(directory.component("text").config)};
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Glimmer config: ") + error.what());
    }
}

} // namespace ninfer::models::glimmer
