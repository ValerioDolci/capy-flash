#include "models/drafters/dflash2_config.h"

#include "models/config_members.h"

#include <string>

namespace ninfer::models::drafters {

using artifact::ArtifactError;
using artifact::Json;

DFlash2Geometry parse_dflash2_geometry(const Json& config, const Json& rope,
                                       const DFlash2Requirements& required) {
    const auto& names = config.at("architectures");
    if (!names.is_array() || names.size() != 1 || names[0] != std::string(kDFlash2Architecture) ||
        config.at("model_type") != std::string(required.model_type)) {
        throw ArtifactError("dflash2 component is not " + std::string(kDFlash2Architecture) + "/" +
                            std::string(required.model_type));
    }
    const auto& block = config.at("dflash_config");
    DFlash2Geometry out;
    out.hidden_size         = dimension(config, "hidden_size");
    out.num_layers          = dimension(config, "num_hidden_layers");
    out.num_attention_heads = dimension(config, "num_attention_heads");
    out.num_key_value_heads = dimension(config, "num_key_value_heads");
    out.head_dim            = dimension(config, "head_dim");
    out.intermediate_size   = dimension(config, "intermediate_size");
    out.sliding_window      = dimension(config, "sliding_window");
    out.rms_norm_eps        = positive_float(config, "rms_norm_eps");
    out.rope_theta          = positive_float(rope, "rope_theta");
    out.block_size          = dimension(block, "block_size");
    out.conv_group_size     = dimension(block, "conv_group_size");
    out.conv_taps           = dimension(block, "conv_kernel_size");
    out.selector_rank       = dimension(block, "selector_rank");
    out.selector_top_k      = dimension(block, "selector_top_k");
    out.mask_token_id       = static_cast<std::uint32_t>(
        artifact::require_u64(block.at("mask_token_id"), "mask_token_id", false));
    if (out.hidden_size != required.hidden_size ||
        dimension(config, "vocab_size") != required.vocab_size) {
        throw ArtifactError("hidden_size and vocab_size must be the Text component's");
    }
    if (out.num_attention_heads % out.num_key_value_heads ||
        out.head_dim != std::uint32_t(kDFlash2HeadDim) || out.block_size != required.block_size ||
        out.conv_taps != 2 || out.conv_group_size != 16 || out.hidden_size % out.conv_group_size ||
        out.selector_rank != 256 || out.selector_top_k != std::uint32_t(kDFlash2Candidates) ||
        out.sliding_window < 2) {
        throw ArtifactError("attention, block, convolution or selector geometry is not the "
                            "supported one (D 128, block " +
                            std::to_string(required.block_size) +
                            ", 2 taps in groups of 16, rank 256, 16 candidates)");
    }
    if (out.mask_token_id >= required.token_rows) {
        throw ArtifactError("mask_token_id is outside the output head's vocabulary");
    }
    return out;
}

} // namespace ninfer::models::drafters
