#pragma once

// Configuration of Glimmer's DFlash2 block drafter (drafters/dflash2_config.h; the artifact's
// `dflash2` component, the drafter checkpoint's config.json as stored). The drafter reads the Text
// forward's block outputs of five layers at every committed position. It proposes K <=
// `block_size - 1` tokens from a block of K + 1 columns embedded by the Text token embedding
// without its norm; the last hidden states score the top candidates of the Text output head's raw
// logits (no multiplier, no soft cap).

#include "artifact/schema.h"
#include "models/drafters/dflash2_config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace ninfer::models::glimmer::draft {

inline constexpr std::string_view kDFlash2ModelType = "qwen3";

// The Text layers whose block outputs the drafter reads (target_layer_ids).
inline constexpr std::size_t kFeatures = 5;

// What the drafter must match in the Text component.
struct DFlash2Target {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0; // rows of the output head that are tokens
    std::uint32_t num_layers              = 0;
    std::uint64_t max_position_embeddings = 0;
};

struct DFlash2Config : drafters::DFlash2Geometry {
    // Text layers in ascending order; the features are their block outputs in this order.
    std::array<std::uint32_t, kFeatures> feature_layers{};

    // Rows of the feature projection's input: the five block outputs, concatenated.
    [[nodiscard]] std::uint64_t feature_width() const noexcept {
        return std::uint64_t(kFeatures) * hidden_size;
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
