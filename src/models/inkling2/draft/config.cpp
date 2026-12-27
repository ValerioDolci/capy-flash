#include "models/inkling2/draft/config.h"

#include "models/config_members.h"
#include "models/inkling2/config.h"

#include <algorithm>
#include <string>

namespace ninfer::models::inkling2::draft {

using artifact::ArtifactError;
using artifact::Json;

DraftConfig parse_draft_config(const Json& value, const TextConfig& text) {
    try {
        artifact::require_members(
            value,
            {"architectures", "model_type", "hidden_size", "num_hidden_layers",
             "num_attention_heads", "num_key_value_heads", "head_dim", "intermediate_size",
             "rms_norm_eps", "rope_theta", "local_layer_ids", "sliding_window_size", "block_size",
             "markov_rank", "markov_head_type", "target_layer_ids"},
            {"max_position_embeddings", "torch_dtype", "q_bias", "o_bias"}, "Inkling 2 mtp config");
        const auto& names = value.at("architectures");
        if (!names.is_array() || names.size() != 1 || names[0] != std::string(kArchitecture) ||
            value.at("model_type") != std::string(kModelType)) {
            throw ArtifactError("mtp component is not " + std::string(kArchitecture) + "/" +
                                std::string(kModelType));
        }
        DraftConfig out;
        out.hidden_size         = dimension(value, "hidden_size");
        out.num_layers          = dimension(value, "num_hidden_layers");
        out.num_attention_heads = dimension(value, "num_attention_heads");
        out.num_key_value_heads = dimension(value, "num_key_value_heads");
        out.head_dim            = dimension(value, "head_dim");
        out.intermediate_size   = dimension(value, "intermediate_size");
        out.sliding_window      = dimension(value, "sliding_window_size");
        out.block_size          = dimension(value, "block_size");
        out.markov_rank         = dimension(value, "markov_rank");
        out.rms_norm_eps        = positive_float(value, "rms_norm_eps");
        out.rope_theta          = positive_float(value, "rope_theta");
        fixed(value, "markov_head_type", "rnn_hidden");
        fixed(value, "torch_dtype", "bfloat16");
        fixed(value, "q_bias", false);
        fixed(value, "o_bias", false);
        if (value.contains("max_position_embeddings") &&
            dimension(value, "max_position_embeddings") < text.max_position_embeddings) {
            throw ArtifactError("max_position_embeddings is below the Text component's");
        }
        if (out.hidden_size != text.hidden_size) {
            throw ArtifactError("hidden_size must be the Text component's");
        }
        if (out.num_attention_heads % out.num_key_value_heads || out.head_dim % 2 ||
            out.block_size < 2) {
            throw ArtifactError("attention geometry or block size is invalid");
        }
        out.local.assign(out.num_layers, false);
        const auto& local = value.at("local_layer_ids");
        if (!local.is_array()) { throw ArtifactError("local_layer_ids must be an array"); }
        for (const auto& id : local) {
            const auto layer = artifact::require_u64(id, "local_layer_ids", false);
            if (layer >= out.num_layers || out.local[layer]) {
                throw ArtifactError("local_layer_ids names no layer or repeats one");
            }
            out.local[layer] = true;
        }
        const auto& targets = value.at("target_layer_ids");
        if (!targets.is_array() || targets.size() != kFeatures) {
            throw ArtifactError("target_layer_ids must name four states");
        }
        // The model's own visits: a loop contrast's reference coda is not part of the schedule
        // the drafter was trained on.
        const auto visits = static_cast<std::uint64_t>(
            std::count_if(text.visits.begin(), text.visits.end(),
                          [](const Visit& visit) { return !visit.reference; }));
        for (std::size_t j = 0; j < kFeatures; ++j) {
            const auto id = artifact::require_u64(targets[j], "target_layer_ids", false);
            if (j + 1 < kFeatures) {
                if (id >= visits) {
                    throw ArtifactError("target_layer_ids: a visit outside the schedule");
                }
                out.feature_visits[j] = static_cast<std::uint32_t>(id);
            } else if (id != visits) {
                throw ArtifactError("target_layer_ids must end with the head-input sentinel " +
                                    std::to_string(visits));
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Inkling 2 mtp config: ") + error.what());
    }
}

DFlash2Config parse_dflash2_config(const Json& value, const TextConfig& text) {
    try {
        artifact::require_members(
            value,
            {"architectures", "model_type", "hidden_size", "intermediate_size",
             "num_attention_heads", "num_key_value_heads", "head_dim", "num_hidden_layers",
             "sliding_window", "rms_norm_eps", "vocab_size", "rope_theta", "dflash_config"},
            {}, "Inkling 2 dflash2 config");
        const auto& extra = value.at("dflash_config");
        artifact::require_members(extra,
                                  {"block_size", "conv_group_size", "conv_kernel_size",
                                   "final_logit_softcapping", "mask_token_id", "selector_rank",
                                   "selector_softcap_mode", "selector_top_k", "target_layer_ids"},
                                  {}, "Inkling 2 dflash2 dflash_config");
        DFlash2Config out{
            drafters::parse_dflash2_geometry(value, value,
                                             {.model_type  = kDFlash2ModelType,
                                              .block_size  = 8,
                                              .hidden_size = text.hidden_size,
                                              .vocab_size  = text.vocab_size,
                                              .token_rows  = text.unpadded_vocab_size})};
        out.selector_softcap = positive_float(extra, "final_logit_softcapping");
        fixed(extra, "selector_softcap_mode", "after_correction");
        if (out.selector_softcap != text.final_logit_softcap) {
            throw ArtifactError("final_logit_softcapping must be the Text component's soft cap");
        }
        const auto& targets = extra.at("target_layer_ids");
        if (!targets.is_array() || targets.size() != kFeatures) {
            throw ArtifactError("target_layer_ids must name four states");
        }
        // The model's own visits: a loop contrast's reference coda is not part of the schedule
        // the drafter was trained on.
        const auto visits = static_cast<std::uint64_t>(
            std::count_if(text.visits.begin(), text.visits.end(),
                          [](const Visit& visit) { return !visit.reference; }));
        for (std::size_t j = 0; j < kFeatures; ++j) {
            const auto id = artifact::require_u64(targets[j], "target_layer_ids", false);
            if (j + 1 < kFeatures) {
                if (id >= visits) {
                    throw ArtifactError("target_layer_ids: a visit outside the schedule");
                }
                out.feature_visits[j] = static_cast<std::uint32_t>(id);
            } else if (id != visits) {
                throw ArtifactError("target_layer_ids must end with the head-input sentinel " +
                                    std::to_string(visits));
            }
        }
        return out;
    } catch (const std::exception& error) {
        throw ArtifactError(std::string("Inkling 2 dflash2 config: ") + error.what());
    }
}

} // namespace ninfer::models::inkling2::draft
