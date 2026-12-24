#pragma once

// Muse Glimmer 1.5's image tower (component `vision`): the only geometry the engine implements is
// the released one, checked strictly when the config is parsed.

#include <cstdint>

namespace ninfer::models::glimmer {

// The largest image's merged tokens (the released processor's max_image_tokens):
// --max-vision-tokens' default.
inline constexpr std::uint32_t kDefaultMaxVisionTokens = 4096;

struct VisionConfig {
    std::uint32_t hidden_size       = 1536;
    std::uint32_t num_layers        = 50;
    std::uint32_t num_heads         = 16;
    std::uint32_t intermediate_size = 8960;
    std::uint32_t num_channels      = 3;
    std::uint32_t patch_size        = 14;
    std::uint32_t patch_temporal    = 2; // an image's frame is repeated
    std::uint32_t merge_size        = 2;
    // The position table's side, and the side of the attention window in patches.
    std::uint32_t position_grid         = 32;
    std::uint32_t projector_hidden_size = 4096;
    std::uint32_t text_hidden_size      = 6656;
    float rope_theta                    = 10000.0F;
    float norm_eps                      = 1.0e-5F; // the tower's LayerNorms
    std::int32_t image_token_id         = 200092;

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return hidden_size / num_heads; }

    [[nodiscard]] std::uint32_t patch_features() const noexcept {
        return patch_temporal * num_channels * patch_size * patch_size;
    }

    [[nodiscard]] std::uint32_t merge_area() const noexcept { return merge_size * merge_size; }

    [[nodiscard]] std::uint32_t merged_features() const noexcept {
        return hidden_size * merge_area();
    }

    // Pixels per merged token along each side.
    [[nodiscard]] std::uint32_t cell() const noexcept { return patch_size * merge_size; }

    // Layers whose patches attend over the whole image; the others attend inside their window.
    [[nodiscard]] bool global(std::uint32_t layer) const noexcept {
        return layer % 4 == 3 || layer + 1 == num_layers;
    }
};

} // namespace ninfer::models::glimmer
