#pragma once

// Configuration of the DFlash2 block drafter (the artifact's `dflash2` component, the drafter
// checkpoint's config.json as stored). The drafter reads the Text forward's block outputs of five
// layers at every committed position and projects them into one context vector per position
// (feature projection, context norm), whose keys and values every layer keeps over a sliding
// window. It proposes K <= `block_size - 1` tokens from one non-causal forward of `num_layers`
// layers (grouped dynamic convolutions around attention and MLP) over the block
// [anchor, mask x K], embedded by the Text token embedding without its norm; the
// last hidden states score the top candidates of the Text output head's raw logits (no multiplier,
// no soft cap) and walk them with the candidate selector.

#include "artifact/schema.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ninfer::models::glimmer::draft {

inline constexpr std::string_view kDFlash2Architecture = "DFlash2DraftModel";
inline constexpr std::string_view kDFlash2ModelType    = "qwen3";

// The Text layers whose block outputs the drafter reads (target_layer_ids).
inline constexpr std::size_t kFeatures = 5;

// What the drafter must match in the Text component.
struct DFlash2Target {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0; // rows of the output head that are tokens
    std::uint32_t num_layers              = 0;
    std::uint64_t max_position_embeddings = 0;
};

struct DFlash2Config {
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
    // Text layers in ascending order; the features are their block outputs in this order.
    std::array<std::uint32_t, kFeatures> feature_layers{};

    // The most proposals of one block.
    [[nodiscard]] std::uint32_t proposals() const noexcept { return block_size - 1; }

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }

    // Rows of the feature projection's input: the five block outputs, concatenated.
    [[nodiscard]] std::uint64_t feature_width() const noexcept {
        return std::uint64_t(kFeatures) * hidden_size;
    }

    // Rows of a convolution's kernel projection: (side, tap, group) for the input and output sides.
    [[nodiscard]] std::uint64_t conv_coefficients() const noexcept {
        return std::uint64_t(2) * conv_taps * (hidden_size / conv_group_size);
    }
};

// The `dflash2` component config. Every member is read, checked against the one supported value,
// or named as without effect; an unknown member is an error, in particular a logit multiplier, a
// soft cap or an embedding scale (the candidates score the raw logits). Supported: hidden size and
// vocabulary the Text component's, D 128 with four query heads per KV head, block 16, sliding
// non-causal attention on every layer, five strictly ascending target layers of the Text
// component, two convolution taps in groups of 16, a selector of rank 256 over 16 candidates.
[[nodiscard]] DFlash2Config parse_dflash2_config(const artifact::Json& value,
                                                 const DFlash2Target& target);

} // namespace ninfer::models::glimmer::draft
