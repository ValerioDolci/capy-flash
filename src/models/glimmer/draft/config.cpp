#include "models/glimmer/draft/config.h"

#include "models/config_members.h"

#include <cstddef>
#include <exception>
#include <string>

namespace ninfer::models::glimmer::draft {

using artifact::ArtifactError;
using artifact::Json;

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
        DFlash2Config out{drafters::parse_dflash2_geometry(value, rope,
                                                           {.model_type  = kDFlash2ModelType,
                                                            .block_size  = 16,
                                                            .hidden_size = target.hidden_size,
                                                            .vocab_size  = target.vocab_size,
                                                            .token_rows  = target.vocab_size})};
        fixed(value, "is_causal", false);
        fixed(value, "hidden_act", "silu");
        fixed(value, "attention_bias", false);
        fixed(value, "tie_word_embeddings", false);
        fixed(value, "dtype", "bfloat16");
        fixed(value, "use_sliding_window", true);
        if (value.contains("max_position_embeddings") &&
            dimension(value, "max_position_embeddings") < target.max_position_embeddings) {
            throw ArtifactError("max_position_embeddings is below the Text component's");
        }
        if (value.contains("num_target_layers") &&
            dimension(value, "num_target_layers") != target.num_layers) {
            throw ArtifactError("num_target_layers must be the Text component's layer count");
        }
        if (out.num_attention_heads != 4 * out.num_key_value_heads) {
            throw ArtifactError("the block attention needs four query heads per KV head");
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
