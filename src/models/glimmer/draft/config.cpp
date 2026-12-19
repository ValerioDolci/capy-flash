#include "models/glimmer/draft/config.h"

#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <string>

namespace ninfer::models::glimmer::draft {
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

void fixed(const Json& config, const char* name, const Json& expected) {
    if (config.contains(name) && config.at(name) != expected) {
        throw ArtifactError(std::string(name) + ": supported value is " + expected.dump());
    }
}

} // namespace

DFlash2Config parse_dflash2_config(const Json& value, const DFlash2Target& target) {
    try {
        // Without effect on the drafter: the target's token ids (its tokenizer decides), the
        // checkpoint's quantization record (the stored tensor formats decide), use_cache, and
        // max_window_layers (layer_types decides).
        artifact::require_members(
            value,
            {"architectures", "model_type", "hidden_size", "intermediate_size",
             "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers",
             "sliding_window", "layer_types", "is_causal", "rms_norm_eps", "vocab_size",
             "rope_parameters", "dflash_config"},
            {"max_position_embeddings", "num_target_layers", "hidden_act", "attention_bias",
             "tie_word_embeddings", "dtype", "use_sliding_window", "max_window_layers",
             "bos_token_id", "eos_token_id", "pad_token_id", "quantization_config", "use_cache"},
            "Glimmer dflash2 config");
        const auto& names = value.at("architectures");
        if (!names.is_array() || names.size() != 1 ||
            names[0] != std::string(kDFlash2Architecture) ||
            value.at("model_type") != std::string(kDFlash2ModelType)) {
            throw ArtifactError("dflash2 component is not " + std::string(kDFlash2Architecture) +
                                "/" + std::string(kDFlash2ModelType));
        }
        const auto& rope = value.at("rope_parameters");
        artifact::require_members(rope, {"rope_theta", "rope_type"}, {},
                                  "Glimmer dflash2 rope_parameters");
        fixed(rope, "rope_type", "default");
        const auto& extra = value.at("dflash_config");
        artifact::require_members(extra,
                                  {"block_size", "conv_group_size", "conv_kernel_size",
                                   "mask_token_id", "selector_rank", "selector_top_k",
                                   "target_layer_ids"},
                                  {}, "Glimmer dflash2 dflash_config");
        DFlash2Config out;
        out.hidden_size         = dimension(value, "hidden_size");
        out.num_layers          = dimension(value, "num_hidden_layers");
        out.num_attention_heads = dimension(value, "num_attention_heads");
        out.num_key_value_heads = dimension(value, "num_key_value_heads");
        out.head_dim            = dimension(value, "head_dim");
        out.intermediate_size   = dimension(value, "intermediate_size");
        out.sliding_window      = dimension(value, "sliding_window");
        out.rms_norm_eps        = positive_float(value, "rms_norm_eps");
        out.rope_theta          = positive_float(rope, "rope_theta");
        out.block_size          = dimension(extra, "block_size");
        out.conv_group_size     = dimension(extra, "conv_group_size");
        out.conv_taps           = dimension(extra, "conv_kernel_size");
        out.selector_rank       = dimension(extra, "selector_rank");
        out.selector_top_k      = dimension(extra, "selector_top_k");
        out.mask_token_id       = static_cast<std::uint32_t>(
            artifact::require_u64(extra.at("mask_token_id"), "mask_token_id", false));
        fixed(value, "is_causal", false);
        fixed(value, "hidden_act", "silu");
        fixed(value, "attention_bias", false);
        fixed(value, "tie_word_embeddings", false);
        fixed(value, "dtype", "bfloat16");
        fixed(value, "use_sliding_window", true);
        if (out.hidden_size != target.hidden_size ||
            dimension(value, "vocab_size") != target.vocab_size) {
            throw ArtifactError("hidden_size and vocab_size must be the Text component's");
        }
        if (value.contains("max_position_embeddings") &&
            dimension(value, "max_position_embeddings") < target.max_position_embeddings) {
            throw ArtifactError("max_position_embeddings is below the Text component's");
        }
        if (value.contains("num_target_layers") &&
            dimension(value, "num_target_layers") != target.num_layers) {
            throw ArtifactError("num_target_layers must be the Text component's layer count");
        }
        if (out.num_attention_heads != 4 * out.num_key_value_heads || out.head_dim != 128 ||
            out.block_size != 16 || out.conv_taps != 2 || out.conv_group_size != 16 ||
            out.hidden_size % out.conv_group_size || out.selector_rank != 256 ||
            out.selector_top_k != 16 || out.sliding_window < 2) {
            throw ArtifactError("attention, block, convolution or selector geometry is not the "
                                "supported one (D 128, four query heads per KV head, block 16, "
                                "2 taps in groups of 16, rank 256, 16 candidates)");
        }
        const auto& types = value.at("layer_types");
        if (!types.is_array() || types.size() != out.num_layers) {
            throw ArtifactError("layer_types must name every layer");
        }
        for (const auto& type : types) {
            if (type != "sliding_attention") {
                throw ArtifactError("layer_types: every layer must be sliding_attention");
            }
        }
        if (out.mask_token_id >= target.vocab_size) {
            throw ArtifactError("mask_token_id is outside the output head's vocabulary");
        }
        const auto& targets = extra.at("target_layer_ids");
        if (!targets.is_array() || targets.size() != kFeatures) {
            throw ArtifactError("target_layer_ids must name five layers");
        }
        for (std::size_t j = 0; j < kFeatures; ++j) {
            const auto id = artifact::require_u64(targets[j], "target_layer_ids", false);
            if (id >= target.num_layers || (j > 0 && id <= out.feature_layers[j - 1])) {
                throw ArtifactError("target_layer_ids must ascend strictly within the Text "
                                    "component's layers");
            }
            out.feature_layers[j] = static_cast<std::uint32_t>(id);
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Glimmer dflash2 config: ") + error.what());
    }
}

} // namespace ninfer::models::glimmer::draft
