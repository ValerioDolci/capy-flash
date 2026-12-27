#pragma once

// The configuration of the DFlash2 block drafter that its families share (the artifact's `dflash2`
// component, the drafter checkpoint's config.json). The drafter reads states of the Text forward at
// every committed position and projects them into one context vector per position (feature
// projection, context norm), whose keys and values every layer keeps over a sliding window; it
// proposes up to `block_size - 1` tokens from one non-causal forward of `num_layers` layers
// (grouped dynamic convolutions around attention and MLP) over the block [anchor, mask, ..], whose
// last hidden states score the output head's top candidates and walk them with the candidate
// selector. A family's config adds the states its drafter reads.

#include "artifact/schema.h"

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace ninfer::models::drafters {

inline constexpr std::string_view kDFlash2Architecture = "DFlash2DraftModel";

// The attention's D and the selector's candidates per column: the Ops' values.
inline constexpr std::int32_t kDFlash2HeadDim    = 128;
inline constexpr std::int32_t kDFlash2Candidates = 16;

struct DFlash2Geometry {
    std::uint32_t hidden_size         = 0;
    std::uint32_t num_layers          = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    std::uint32_t intermediate_size   = 0;
    std::uint32_t sliding_window      = 0; // a query at q sees the keys at p with q - p < window
    std::uint32_t block_size          = 0; // anchor + the most proposals
    std::uint32_t mask_token_id       = 0;
    std::uint32_t conv_taps           = 0;
    std::uint32_t conv_group_size     = 0;
    std::uint32_t selector_rank       = 0;
    std::uint32_t selector_top_k      = 0;
    float rms_norm_eps                = 0;
    float rope_theta                  = 0;

    // The most proposals of one block.
    [[nodiscard]] std::uint32_t proposals() const noexcept { return block_size - 1; }

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }

    // Rows of a convolution's kernel projection: (side, tap, group) for the input and output sides.
    [[nodiscard]] std::uint64_t conv_coefficients() const noexcept {
        return std::uint64_t(2) * conv_taps * (hidden_size / conv_group_size);
    }
};

// What a family requires of the component: its model type, the block it was trained on, the Text
// component's hidden size and vocabulary, and the head's rows that are tokens.
struct DFlash2Requirements {
    std::string_view model_type;
    std::uint32_t block_size  = 0;
    std::uint32_t hidden_size = 0;
    std::uint32_t vocab_size  = 0;
    std::uint32_t token_rows  = 0;
};

// The geometry in `config` and its `dflash_config`, with the RoPE base in `rope`, checked against
// `required` and the one supported form: D 128, two convolution taps in groups of 16, a selector of
// rank 256 over 16 candidates. The caller checks the members' names.
[[nodiscard]] DFlash2Geometry parse_dflash2_geometry(const artifact::Json& config,
                                                     const artifact::Json& rope,
                                                     const DFlash2Requirements& required);

// The geometry a rank of a block drafter computes with at tensor-parallel width `tp` (1 or 2): the
// query and KV heads and the MLP width divided by tp.
template <class Config>
[[nodiscard]] Config shard_drafter(Config config, int tp) {
    if (tp != 1 && tp != 2) {
        throw std::invalid_argument("drafter tensor parallelism must be 1 or 2");
    }
    const auto parts = static_cast<std::uint32_t>(tp);
    if (config.num_key_value_heads % parts || config.intermediate_size % parts) {
        throw std::invalid_argument("drafter heads and MLP width must divide by tp");
    }
    config.num_attention_heads /= parts;
    config.num_key_value_heads /= parts;
    config.intermediate_size /= parts;
    return config;
}

} // namespace ninfer::models::drafters
