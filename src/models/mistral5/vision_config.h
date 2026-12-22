#pragma once

// Mistral 5's vision tower (Pixtral, params.json "vision_encoder"): the only geometry the engine
// implements is the released one, checked strictly when the config is parsed.

#include <cstdint>

namespace ninfer::models::mistral5 {

// The largest image's merged tokens (1540 x 1540 px: 55 x 55): --max-vision-tokens' default.
inline constexpr std::uint32_t kDefaultMaxVisionTokens = 3025;

struct VisionConfig {
    std::uint32_t hidden_size       = 2048;
    std::uint32_t num_layers        = 30;
    std::uint32_t num_heads         = 16;
    std::uint32_t intermediate_size = 6144;
    std::uint32_t num_channels      = 3;
    std::uint32_t patch_size        = 14;
    std::uint32_t merge_size        = 2;
    std::uint32_t max_image_size    = 1540;
    std::uint32_t text_hidden_size  = 3072;
    float rope_theta                = 10000.0F;
    float norm_eps                  = 1.0e-5F;
    bool projector_gelu_tanh        = true;
    std::int32_t image_token_id     = 10;
    std::int32_t image_break_id     = 12;
    std::int32_t image_end_id       = 13;

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return hidden_size / num_heads; }

    [[nodiscard]] std::uint32_t patch_features() const noexcept {
        return num_channels * patch_size * patch_size;
    }

    [[nodiscard]] std::uint32_t merge_area() const noexcept { return merge_size * merge_size; }

    [[nodiscard]] std::uint32_t merged_features() const noexcept {
        return hidden_size * merge_area();
    }

    // Pixels per merged token along each side.
    [[nodiscard]] std::uint32_t cell() const noexcept { return patch_size * merge_size; }

    [[nodiscard]] std::uint32_t max_cells_per_side() const noexcept {
        return (max_image_size + cell() - 1) / cell();
    }
};

} // namespace ninfer::models::mistral5
