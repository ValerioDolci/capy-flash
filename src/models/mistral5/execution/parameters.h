#pragma once

#include "core/weight_view.h"
#include "models/mistral5/execution/vision.h"
#include "models/mistral5/model.h"
#include "ninfer/ops/weight_input.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

// One wide-residual connection: FP32 [3] logits.
struct ConnectionParameters {
    Tensor read, write, retain;
};

// One rank's Gated DeltaProduct (its heads at tp 2). `input` is the stacked q|k|v|gate|decay|beta
// projection; the row counts locate each section in its output.
struct GdpParameters {
    LinearParameters input;
    std::int32_t heads      = 0; // this rank's
    std::int32_t query_rows = 0, key_rows = 0, value_rows = 0, gate_rows = 0, decay_rows = 0,
                 beta_rows = 0;
    Tensor conv;        // BF16 [4, C] (ne): C = query|key|value rows
    Tensor a_log;       // FP32 [heads]
    Tensor dt_bias;     // FP32 [heads]
    Tensor output_norm; // BF16 [64*heads]
    LinearParameters output;
};

struct IndexerParameters {
    Tensor query_norm_weight, query_norm_bias; // BF16 [H]
    LinearParameters query;                    // [heads*dim, H]
    LinearParameters key_weights;              // key|head_weights [dim + heads, H]
    std::int32_t key_rows = 0, head_rows = 0;
    Tensor key_norm_weight, key_norm_bias; // BF16 [dim]
};

// One rank's DSA attention: its query heads, the replicated K/V head and indexer.
struct AttentionParameters {
    LinearParameters query;                    // the rank's query heads
    LinearParameters kv;                       // key|value rows (one K/V head)
    std::int32_t query_heads = 0, kv_rows = 0; // the rank's query heads; rows of key (= value)
    LinearParameters output;
    IndexerParameters indexer;
};

// The routed experts a rank computes from its layer banks: global ids
// [first_expert, first_expert + experts) (moe_bank_relu2), used when the state has no expert
// backend (execution/m5_experts.h). Rank r of tp 2 holds the ids [r E/2, (r+1) E/2).
struct RoutedBankParameters {
    WeightView up, down;
    std::int32_t first_expert        = 0;
    std::int32_t experts             = 0;
    ops::Relu2DownLayout down_layout = ops::Relu2DownLayout::RowMajor; // Model::expert_down_layout
};

struct MoeParameters {
    std::optional<Tensor> shortcut_read; // FP32 [3]; absent in the MTP layer
    Tensor shortcut_norm;                // BF16 [H]
    Tensor router;                       // BF16 [H, E] (ne), FP32 where it is not exact
    Tensor router_bias;                  // FP32 [E]
    LinearParameters down;               // [L, H]
    Tensor latent_norm;                  // BF16 [L]
    LinearParameters up;                 // [H, L]
    LinearParameters shared_up;          // this rank's rows
    LinearParameters shared_down;        // this rank's columns
    RoutedBankParameters bank;
    std::int32_t moe_layer = 0; // expert layer: the MoE ordinal, the MTP layer after the Text ones
};

struct DenseParameters {
    LinearParameters up, down; // this rank's rows / columns
};

struct BlockParameters {
    ConnectionParameters attn_conn;
    Tensor attn_norm;
    std::optional<GdpParameters> gdp;
    std::optional<AttentionParameters> attention;
    std::optional<ConnectionParameters> ffn_conn;
    Tensor ffn_norm;
    std::optional<MoeParameters> moe;
    std::optional<DenseParameters> dense;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head; // this rank's vocabulary rows at tp 2
    Tensor final_norm;            // BF16 [H]
    Tensor readout;               // FP32 [3]
    std::vector<BlockParameters> blocks;
};

struct MtpParameters {
    Tensor embedding_norm, hidden_norm, final_norm;
    LinearParameters stem;
    Tensor attn_norm, ffn_norm;
    AttentionParameters attention;
    MoeParameters moe;
};

struct Parameters {
    TextParameters text;
    std::optional<MtpParameters> mtp;
    // The tower's words in their one page-locked host copy, for the streaming encoder.
    std::optional<VisionHostWeights> vision;
};

// The parameters of rank `device` (its shards at tp 2). Throws std::invalid_argument, naming the
// parameter, for a view the family's Ops do not take.
[[nodiscard]] Parameters make_parameters(const Model& model, int device = 0);

} // namespace ninfer::models::mistral5::execution
