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

VisionConfig parse_vision_config(const Json& value) {
    artifact::require_members(value,
                              {"model_type",
                               "hidden_size",
                               "num_hidden_layers",
                               "num_attention_heads",
                               "intermediate_size",
                               "patch_size",
                               "patch_temporal",
                               "merge_size",
                               "pos_emb_height",
                               "pos_emb_width",
                               "use_ij_pos_encoding",
                               "layer_types",
                               "layer_norm_eps",
                               "hidden_act",
                               "rope_parameters",
                               "out_hidden_size",
                               "projector_hidden_size",
                               "projector_hidden_act",
                               "image_token_id",
                               "text_hidden_size"},
                              {"max_position_embeddings", "video_compression_ratio",
                               "initializer_range", "dtype", "torch_dtype", "attention_dropout"},
                              "Glimmer vision config");
    VisionConfig out;
    fixed(value, "model_type", "muse_glimmer_vision");
    fixed(value, "hidden_size", out.hidden_size);
    fixed(value, "num_hidden_layers", out.num_layers);
    fixed(value, "num_attention_heads", out.num_heads);
    fixed(value, "intermediate_size", out.intermediate_size);
    fixed(value, "patch_size", out.patch_size);
    fixed(value, "patch_temporal", out.patch_temporal);
    fixed(value, "merge_size", out.merge_size);
    fixed(value, "pos_emb_height", out.position_grid);
    fixed(value, "pos_emb_width", out.position_grid);
    fixed(value, "max_position_embeddings", out.position_grid * out.position_grid);
    // The position table is read by (row, column); the other order belongs to another release.
    fixed(value, "use_ij_pos_encoding", true);
    fixed(value, "hidden_act", "gelu");
    fixed(value, "attention_dropout", 0.0);
    fixed(value, "out_hidden_size", out.merged_features());
    fixed(value, "projector_hidden_size", out.projector_hidden_size);
    fixed(value, "projector_hidden_act", "gelu");
    fixed(value, "image_token_id", out.image_token_id);
    if (positive_float(value, "layer_norm_eps") != out.norm_eps) {
        throw ArtifactError("layer_norm_eps: supported value is 1e-05");
    }
    const auto& rope = value.at("rope_parameters");
    artifact::require_members(rope, {"rope_theta"}, {"rope_type"}, "Glimmer vision rope");
    fixed(rope, "rope_type", "default");
    if (positive_float(rope, "rope_theta") != out.rope_theta) {
        throw ArtifactError("rope_theta: supported value is 10000");
    }
    const auto& types = value.at("layer_types");
    if (!types.is_array() || types.size() != out.num_layers) {
        throw ArtifactError("vision layer_types must name every layer");
    }
    for (std::uint32_t layer = 0; layer < out.num_layers; ++layer) {
        if (types[layer] != (out.global(layer) ? "full_attention" : "window_attention")) {
            throw ArtifactError("vision layer_types[" + std::to_string(layer) +
                                "]: unsupported attention schedule");
        }
    }
    out.text_hidden_size = dimension(value, "text_hidden_size");
    return out;
}

void check_processor_config(std::string_view json, const VisionConfig& vision) {
    try {
        const auto value = artifact::parse_json(json, "processor_config.json");
        artifact::require_members(value, {"image_processor"},
                                  {"processor_class", "video_processor"}, "processor_config.json");
        const auto& image = value.at("image_processor");
        artifact::require_members(image, {"image_processor_type", "max_image_tokens", "resample"},
                                  {"do_convert_rgb", "do_resize", "do_rescale", "do_normalize",
                                   "rescale_factor", "image_mean", "image_std", "patch_size",
                                   "merge_size", "temporal_patch_size"},
                                  "image_processor");
        fixed(image, "image_processor_type", "MuseGlimmerImageProcessor");
        for (const char* flag : {"do_convert_rgb", "do_resize", "do_rescale", "do_normalize"}) {
            fixed(image, flag, true);
        }
        fixed(image, "resample", 1); // Lanczos
        fixed(image, "rescale_factor", 1.0 / 255.0);
        fixed(image, "image_mean", Json::array({0.5, 0.5, 0.5}));
        fixed(image, "image_std", Json::array({0.5, 0.5, 0.5}));
        fixed(image, "patch_size", vision.patch_size);
        fixed(image, "merge_size", vision.merge_size);
        fixed(image, "temporal_patch_size", vision.patch_temporal);
        fixed(image, "max_image_tokens", kDefaultMaxVisionTokens);
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Glimmer processor_config.json: ") + error.what());
    }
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
        Config out{parse_text_config(directory.component("text").config), std::nullopt};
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
            if (std::uint32_t(out.vision->image_token_id) >= out.text.vocab_size) {
                throw ArtifactError("vision image_token_id is outside the vocabulary");
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Glimmer config: ") + error.what());
    }
}

} // namespace ninfer::models::glimmer
