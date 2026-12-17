#pragma once

#include "artifact/schema.h"
#include "models/inkling2/draft/config.h"
#include "models/load_options.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::inkling2 {

// Text component names an Inkling 2 artifact carries (tools/convert/inkling2.py). Nothing else
// selects this implementation; the Qwen registry does not know them.
inline constexpr std::string_view kTextArchitecture = "Inkling2LoopForCausalLM";
inline constexpr std::string_view kTextModelType    = "inkling2_loop_text";

// Sliding-window attention with static K/V convolutions (Local), or full attention with dynamic
// K/V convolutions and three attention-input queries (Global).
enum class LayerKind : std::uint8_t { Local, Global };

// One execution of a physical layer. The forward runs the visits in order: the prelude, the core
// layers once per pass, then the coda. Passes after the first reuse the core layers' weights with
// cross-pass messages and their own state slots; `slot` indexes the per-visit state (K/V and the
// four convolution tails) and does not follow the execution order. With the Logits loop contrast
// a reference coda follows (`reference`): the coda's layers again, on the state after the
// reference pass, with slots after all the others.
struct Visit {
    std::uint32_t layer = 0;
    std::uint32_t pass  = 1; // 1-based; layers outside the core run in pass 1
    std::uint32_t slot  = 0;
    LayerKind kind      = LayerKind::Local;
    bool messages       = false; // core layer in a pass after the first
    bool block_boundary = false; // layer % block_layers == 0: the input becomes a block source
    bool reference      = false; // a visit of the Logits loop contrast's reference coda
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0; // embedding rows (padded)
    std::uint32_t unpadded_vocab_size     = 0; // output head rows = logits
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0;

    // Attention: the same head geometry in every layer.
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    std::uint32_t relative_dim        = 0; // d_rel: relative-state width per query head
    std::uint32_t relative_extent     = 0; // global layers' relative-bias distance
    std::uint32_t sliding_window      = 0; // local window and local relative-bias distance
    float qk_clip_threshold           = 0;
    float relative_clip_threshold     = 0;
    std::uint32_t log_scaling_floor   = 0;
    float log_scaling_alpha           = 0;
    std::uint32_t conv_kernel         = 0; // short convolution taps

    // Mixture of experts: sigmoid router with a selection bias, no shared expert.
    std::uint32_t num_experts         = 0;
    std::uint32_t experts_per_token   = 0;
    std::uint32_t expert_intermediate = 0;
    float route_scale                 = 0;
    float gate_softcap                = 0;
    float up_softcap                  = 0;
    float final_logit_softcap         = 0;

    // Block attention residuals and the looped core [core_start, core_end).
    std::uint32_t block_layers = 0;
    std::uint32_t core_start   = 0;
    std::uint32_t core_end     = 0;
    std::uint32_t num_passes   = 0;
    std::uint32_t gate_rank    = 0; // message gate rank

    // EngineOptions::loop_contrast as applied (with_loop_contrast): mode Off when disabled.
    LoopContrastOptions contrast;

    std::vector<LayerKind> layer_types; // per physical layer
    std::vector<Visit> visits;          // execution order

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t relative_width() const noexcept {
        return std::uint64_t(num_attention_heads) * relative_dim;
    }

    [[nodiscard]] bool global(std::uint32_t layer) const {
        return layer_types.at(layer) == LayerKind::Global;
    }

    [[nodiscard]] bool core(std::uint32_t layer) const noexcept {
        return layer >= core_start && layer < core_end;
    }

    [[nodiscard]] std::uint32_t core_layers() const noexcept { return core_end - core_start; }

    // Relative-bias distance of a layer: the window for local layers, rel_extent for global ones.
    [[nodiscard]] std::uint32_t relative_bias_extent(std::uint32_t layer) const {
        return global(layer) ? relative_extent : sliding_window;
    }

    // Queries of the attention-input block residual: none for layer 0, 3 (Q, K, V) for a global
    // layer, 1 otherwise.
    [[nodiscard]] std::uint32_t attention_queries(std::uint32_t layer) const {
        return layer == 0 ? 0 : global(layer) ? 3 : 1;
    }
};

inline constexpr std::string_view kVisionModelType = "inkling2_vision";

// The `vision` component: the checkpoint's vision_config. Its geometry is the one the tower's Ops
// and the image processor implement (heads of 64, 20-pixel patches merged 2 x 2 into 40-pixel
// tiles, a 32 x 32 position table, a 4096-wide merger); the depth is free.
struct VisionConfig {
    std::uint32_t depth               = 0; // num_hidden_layers
    std::uint32_t hidden_size         = 0;
    std::uint32_t num_heads           = 0;
    std::uint32_t intermediate_size   = 0; // hidden_size * mlp_ratio
    std::uint32_t patch_size          = 0; // native_patch_size
    std::uint32_t merge_size          = 0; // adapter_merge_size
    std::uint32_t temporal_patch_size = 0; // images only: one frame per patch
    std::uint32_t position_grid       = 0; // posemb_grid_size: the side of the position table
    std::uint32_t projection_hidden   = 0; // projection_hidden_dim: the merger's width
    std::uint32_t output_hidden       = 0; // text_hidden_size: the Text component's hidden size
    float layer_norm_eps              = 0;
    float rope_theta                  = 0; // rope_parameters.rope_theta, 10000 without it

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return hidden_size / num_heads; }

    // One patch row: 3 channels of patch_size x patch_size pixels.
    [[nodiscard]] std::uint32_t patch_features() const noexcept {
        return 3 * patch_size * patch_size;
    }

    // Pixels per side of the merge_size x merge_size patches one merged token holds.
    [[nodiscard]] std::uint32_t tile() const noexcept { return merge_size * patch_size; }

    // The merger's input: one merged token's patches side by side.
    [[nodiscard]] std::uint32_t merged_features() const noexcept {
        return hidden_size * merge_size * merge_size;
    }
};

// What the frontend's image processor takes from the `vision` component's processor_config.json.
struct ImageProcessorConfig {
    std::uint32_t tile = 0;  // VisionConfig::tile()
    std::string image_token; // the text of the placeholder an image's prompt rows hold
};

struct Config {
    TextConfig text;
    std::optional<draft::DraftConfig> draft; // the `mtp` component, with the speculative backend
    std::optional<draft::DFlash2Config> dflash2; // the `dflash2` component, with its backend
    std::optional<VisionConfig> vision;          // the `vision` component, with options.vision
};

// The visits of `config` in execution order for its num_passes and contrast: parse_text_config
// fills TextConfig::visits with it, and a caller that lowers num_passes rebuilds them with it (the
// model with fewer passes of the core: the same weights and the same slots of the remaining
// visits).
[[nodiscard]] std::vector<Visit> visit_schedule(const TextConfig& config);

// `config` with the loop contrast `options` (EngineOptions::loop_contrast) and its schedule: a
// zero strength turns it off; otherwise the reference pass must precede the last pass and the
// strength be finite and positive (adaptive only with Logits).
[[nodiscard]] TextConfig with_loop_contrast(TextConfig config, const LoopContrastOptions& options);

// The Text component config: the checkpoint's text_config verbatim plus `architectures`
// (kTextArchitecture). Every member is read or checked against the one value this implementation
// supports; an unknown member is an error.
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

// The `vision` component config, read or checked like the Text one (an unknown member is an
// error); text_hidden_size must be `text`'s hidden size.
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& value, const TextConfig& text);

// The `vision` component's processor_config.json, checked against `vision` and the processor this
// family implements: tiles of VisionConfig::tile() pixels, RGB, rescale 1/255, mean and std 0.5.
[[nodiscard]] ImageProcessorConfig parse_processor_config(std::string_view json,
                                                          const VisionConfig& vision);

// The text component of an Inkling 2 artifact and, with options.speculative = Mtp, its `mtp`
// component (the DSpark drafter), with DFlash2 its `dflash2` component, with options.vision its
// `vision` component (an artifact without one refuses --vision).
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// Whether the artifact's Text component names this implementation (architecture and model_type).
[[nodiscard]] bool is_inkling2(const artifact::Directory& directory);

} // namespace ninfer::models::inkling2
