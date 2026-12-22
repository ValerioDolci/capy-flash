#pragma once

#include "artifact/schema.h"
#include "models/load_options.h"
#include "models/mistral5/vision_config.h"

#include <cstdint>
#include <optional>
#include <limits>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5 {

// Text component names a Mistral 5 artifact carries (tools/convert/mistral5.py): the checkpoint's
// params.json without vision_encoder, plus these two members. Nothing else selects this family.
inline constexpr std::string_view kTextArchitecture = "Mistral5ForCausalLM";
inline constexpr std::string_view kTextModelType    = "mistral5";
// The `mtp` component's config (its geometry is the Text config's `mtp` member).
inline constexpr std::string_view kMtpArchitecture = "Mistral5MTP";

inline constexpr std::uint32_t kNoIndex = std::numeric_limits<std::uint32_t>::max();

// A block is one mixer sublayer followed by at most one FFN sublayer of hybrid_layer_pattern:
// `M` Gated DeltaProduct, `*` sparse (DSA) attention; `-` dense relu² FFN, `E` latent MoE.
enum class Mixer : std::uint8_t { Gdp, Attention };
enum class Ffn : std::uint8_t { None, Dense, Moe };

struct Block {
    Mixer mixer = Mixer::Gdp;
    Ffn ffn     = Ffn::None;
    // Checkpoint sublayers (layers.<n>): the mixer's, and the one holding the FFN tensors with its
    // ffn_connection and ffn_norm: the mixer's own for a MoE (the `E` sublayer has no tensors),
    // the next one for a dense FFN, the mixer's for no FFN (unused).
    std::uint32_t mixer_layer = 0;
    std::uint32_t ffn_layer   = 0;
    // Ordinal among the blocks of the same kind (state, KV pool and expert-bank layer), kNoIndex
    // for the other kinds.
    std::uint32_t gdp       = kNoIndex;
    std::uint32_t attention = kNoIndex;
    std::uint32_t moe       = kNoIndex;
    std::uint32_t dense     = kNoIndex;
};

// DeepSeek-V3.2 sparse attention indexer (`dsa`), one per attention block (no sharing).
struct DsaConfig {
    std::uint32_t top_k    = 0;
    std::uint32_t heads    = 0;     // indexer heads
    std::uint32_t head_dim = 0;     // indexer head width
    float norm_eps         = 0;     // LayerNorm of the indexer's query input and key
    bool fp8_kv_cache      = false; // K/V codes FP8 E4M3 in groups of 128 (else BF16)
};

struct TextConfig {
    std::uint32_t hidden_size             = 0; // dim
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_sublayers           = 0; // n_layers: entries of hybrid_layer_pattern
    std::uint32_t max_position_embeddings = 0;
    float rms_norm_eps                    = 0; // norm_eps: every RMSNorm (no +1)

    // Attention (NoPE MQA, scale 1/sqrt(head_dim)) and its indexer.
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 0;
    DsaConfig dsa;

    // Gated DeltaProduct: as many value heads as query/key heads.
    std::uint32_t gdp_heads       = 0;
    std::uint32_t gdp_key_dim     = 0;
    std::uint32_t gdp_value_dim   = 0;
    std::uint32_t gdp_conv_kernel = 0;
    std::uint32_t gdp_householder = 0;

    // relu(cap * tanh(a / cap))² in the dense FFN, the shared expert and the routed experts.
    std::uint32_t dense_intermediate = 0; // hidden_dim
    float relu2_cap                  = 0; // squared_relu_tanh_clamp_scale

    // Latent MoE: sigmoid router with a selection bias, experts on the latent width, one shared
    // expert on the hidden width.
    std::uint32_t num_experts         = 0;
    std::uint32_t experts_per_token   = 0;
    std::uint32_t expert_intermediate = 0; // expert_hidden_dim
    std::uint32_t expert_latent       = 0; // expert_latent_dim
    std::uint32_t shared_intermediate = 0; // expert_hidden_dim * num_shared_experts
    float route_scale                 = 0; // routed_scale

    std::uint32_t residual_streams = 0; // wide residual: num_residuals

    // The MTP layer (one attention + MoE block with its own DSA, shared over `mtp_depth` steps).
    std::uint32_t mtp_layers = 0;
    std::uint32_t mtp_depth  = 0;
    DsaConfig mtp_dsa;

    std::vector<Block> blocks;

    [[nodiscard]] std::uint32_t num_blocks() const noexcept {
        return static_cast<std::uint32_t>(blocks.size());
    }

    [[nodiscard]] std::uint32_t count(Mixer mixer) const noexcept;
    [[nodiscard]] std::uint32_t count(Ffn ffn) const noexcept;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t(num_attention_heads) * head_dim;
    }

    [[nodiscard]] std::uint64_t key_width() const noexcept {
        return std::uint64_t(num_key_value_heads) * head_dim;
    }

    // Rows of the GDP input projections: q [H*dk], k [H*h*dk], v [H*h*dv] (head outer,
    // Householder index inner), the output gate [H*dv], the decay [H] and beta [H*h].
    [[nodiscard]] std::uint64_t gdp_query_rows() const noexcept {
        return std::uint64_t(gdp_heads) * gdp_key_dim;
    }

    [[nodiscard]] std::uint64_t gdp_key_rows() const noexcept {
        return std::uint64_t(gdp_heads) * gdp_householder * gdp_key_dim;
    }

    [[nodiscard]] std::uint64_t gdp_value_rows() const noexcept {
        return std::uint64_t(gdp_heads) * gdp_householder * gdp_value_dim;
    }

    [[nodiscard]] std::uint64_t gdp_gate_rows() const noexcept {
        return std::uint64_t(gdp_heads) * gdp_value_dim;
    }

    [[nodiscard]] std::uint64_t gdp_beta_rows() const noexcept {
        return std::uint64_t(gdp_heads) * gdp_householder;
    }

    // Convolution channels: the q|k|v rows.
    [[nodiscard]] std::uint64_t gdp_conv_channels() const noexcept {
        return gdp_query_rows() + gdp_key_rows() + gdp_value_rows();
    }

    // The stacked `gdp/input` parent: q|k|v|gate|decay|beta rows.
    [[nodiscard]] std::uint64_t gdp_input_rows() const noexcept {
        return gdp_conv_channels() + gdp_gate_rows() + gdp_heads + gdp_beta_rows();
    }
};

struct Config {
    TextConfig text;
    bool mtp = false; // the `mtp` component is loaded (options.mtp() and present)
    // The `vision` component (Pixtral tower), parsed with options.vision.
    std::optional<VisionConfig> vision;
};

// The `vision` component config (tools/convert/mistral5_vision.py: params.json's vision_encoder
// plus text_hidden_size): every member must be the released tower's.
[[nodiscard]] VisionConfig parse_vision_config(const artifact::Json& value);

// The Text component config: params.json without vision_encoder plus `architectures`
// (kTextArchitecture) and `model_type` (kTextModelType). Every member is read or checked against
// the one value this family implements; an unknown member is an error. The block table comes from
// hybrid_layer_pattern, and dsa.sharing must be `full` on every attention sublayer and `off`
// elsewhere (no indexer sharing).
[[nodiscard]] TextConfig parse_text_config(const artifact::Json& value);

// The text component and, with options.mtp(), the `mtp` component if the artifact has one.
[[nodiscard]] Config parse_config(const artifact::Directory& directory, const LoadOptions& options);

// Whether the artifact's Text component names this family (architecture and model_type).
[[nodiscard]] bool is_mistral5(const artifact::Directory& directory);

} // namespace ninfer::models::mistral5
