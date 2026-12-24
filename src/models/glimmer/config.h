#pragma once

#include "artifact/schema.h"
#include "models/glimmer/vision_config.h"
#include "models/load_options.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer {

// Text component names a Glimmer artifact carries (tools/convert/glimmer.py: the checkpoint's
// text_config with the causal-LM architecture). Nothing else selects this implementation.
inline constexpr std::string_view kTextArchitecture = "MuseGlimmerForCausalLM";
inline constexpr std::string_view kTextModelType    = "muse_glimmer_text";

// Sliding-window attention over the last `sliding_window` positions (Local), or causal attention
// over every position (Global).
enum class LayerKind : std::uint8_t { Local, Global };

// The output head's rows are padded to whole 128-row scale tiles on each of two ranks: the padded
// vocabulary is a multiple of 2 x 128 and the rows past the vocabulary are zero.
inline constexpr std::uint32_t kHeadRowAlignment = 256;

// The attention geometry the attention Ops implement (include/ninfer/ops/glimmer_attention.h).
inline constexpr std::uint32_t kHeadDim       = 128;
inline constexpr std::uint32_t kSlidingWindow = 2048;

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t intermediate_size       = 0; // F: SwiGLU width
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t vocab_size              = 0; // V: embedding rows and logits
    std::uint32_t padded_vocab_size       = 0; // Vp: output head rows, V rounded up
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0; // pre-norms, q/k norms, embedding and final norm
    float post_norm_eps                   = 0; // post-attention and post-FFN norms

    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    std::uint32_t sliding_window      = 0; // a local query at p sees keys [p - window + 1, p]
    float rope_theta                  = 0; // the rotary base of every layer with rotation
    float qk_scale                    = 0; // qk_scale_factor: q after its norm, before rounding
    float output_multiplier           = 0; // logits before the soft cap
    float final_logit_softcap         = 0;

    std::vector<LayerKind> layer_types; // per layer
    std::vector<bool> rotary;           // per layer: NEOX rotation with rope_theta, or none

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }

    // Rows of the stacked attention input: query | key | value | gate.
    [[nodiscard]] std::uint64_t attention_input_width() const noexcept {
        return 2 * query_width() + 2 * key_width();
    }

    [[nodiscard]] bool global(std::uint32_t layer) const {
        return layer_types.at(layer) == LayerKind::Global;
    }

    [[nodiscard]] std::uint32_t layers_of(LayerKind kind) const noexcept {
        std::uint32_t count = 0;
        for (const LayerKind type : layer_types) { count += type == kind ? 1U : 0U; }
        return count;
    }
};

struct Config {
    TextConfig text;
    // The `vision` component (the image tower), parsed with options.vision.
    std::optional<VisionConfig> vision;
};

// The Text component config: the checkpoint's text_config verbatim plus `architectures`
// (kTextArchitecture). Every member is read or checked against the one value this implementation
// supports; an unknown member is an error.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

// The `vision` component config (tools/convert/glimmer_vision.py: the checkpoint's vision_config
// plus its output members): every member is checked against VisionConfig's released geometry.
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& value);

// Checks the `vision` component's processor_config.json: the image processor must be the one of
// frontend/processor.h, every member at its supported value. artifact::ArtifactError otherwise.
void check_processor_config(std::string_view json, const VisionConfig& vision);

// The text component of a Glimmer artifact for `options` (Generation or CausalScoring), and its
// vision component with options.vision.
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// Whether the artifact's Text component names this implementation (architecture and model_type).
[[nodiscard]] bool is_glimmer(const artifact::Directory& directory);

} // namespace ninfer::models::glimmer
