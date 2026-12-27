#pragma once

// Native operands of the DFlash2 drafter on one rank, and how a family's drafters read operands
// from their Model. Linear projections are prepared Weights; every other parameter is a contiguous
// BF16 Tensor whose ne order is the logical shape reversed. At tp 2 a rank holds its query and KV
// heads of every layer (query, key and value rows, output columns) and half of the MLP; the feature
// projection, the norms, the convolutions, the selector's projection and codebooks are replicated.

#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/drafters/dflash2_config.h"
#include "models/drafters/ranks.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::drafters {

struct DFlash2ConvOperands {
    Tensor base_kernel;                 // BF16 [2, 2, H] (ne {H, taps, sides})
    LinearParameters kernel_projection; // BF16 [4G, H]
};

struct DFlash2LayerOperands {
    Tensor input_norm, post_attention_norm; // BF16 [H]
    Tensor query_norm, key_norm;            // BF16 [D]
    // The rank's query|key|value rows [(nh_r + 2 nkv_r) D, H] when they are rows of one parent;
    // otherwise the query rows [nh_r D, H], with the key|value rows [2 nkv_r D, H] in key_value.
    LinearParameters attention_input;
    std::optional<LinearParameters> key_value;
    LinearParameters context;       // the key|value rows as the context's projection
    LinearParameters output;        // [H, nh_r D]
    LinearParameters gate_up, down; // [2 F_r, H], [H, F_r]
    DFlash2ConvOperands attention_conv, mlp_conv;
};

struct DFlash2Operands {
    LinearParameters feature_projection; // [H, features x H]
    Tensor context_norm, final_norm;     // BF16 [H]
    std::vector<DFlash2LayerOperands> layers;
    LinearParameters hidden_projection;              // BF16 [r, H]
    Tensor predecessor_codebook, successor_codebook; // BF16 [V, r] (ne {r, V})
};

// The parameters of one rank of a family's Model as operands.
template <class Model>
class OperandReader {
public:
    OperandReader(const Model& model, int device) : model_(model), device_(device) {}

    // A contiguous BF16 parameter as a Tensor with ne = the logical shape reversed.
    template <class Id>
    [[nodiscard]] Tensor tensor(Id id) const {
        const auto& bound = model_.weight(id, device_);
        const auto& shape = bound.view.shape;
        if (shape.empty() || shape.size() > 4) {
            throw std::invalid_argument(bound.name + ": direct parameter rank is not 1-4");
        }
        std::array<std::int32_t, 4> ne{1, 1, 1, 1};
        for (std::size_t i = 0; i < shape.size(); ++i) {
            const auto extent = shape[shape.size() - 1 - i];
            if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                throw std::overflow_error(bound.name + ": exceeds the Tensor integer domain");
            }
            ne[i] = static_cast<std::int32_t>(extent);
        }
        Tensor out = weight_tensor(bound.view, {ne[0], ne[1], ne[2], ne[3]});
        if (out.dtype != DType::BF16) {
            throw std::invalid_argument(bound.name + ": drafter parameters are BF16");
        }
        return out;
    }

    // One parameter as a Linear operand.
    template <class Id>
    [[nodiscard]] LinearParameters linear(Id id) const {
        return ops::prepare_linear_weight(model_.input(id, device_));
    }

    // Consecutive rows of one parent as one Linear operand (throws for separate parents); a
    // parameter with several uses is named by the use.
    template <class... Ids>
    [[nodiscard]] LinearParameters stacked(Ids... ids) const {
        const std::array<ops::WeightInput, sizeof...(Ids)> rows{model_.input(ids, device_)...};
        return ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows));
    }

private:
    const Model& model_;
    int device_;
};

// The operands of a family's DFlash2 weights on a rank of geometry `rank`. `read_attention(w, out)`
// reads the attention's input projections, which the families store differently: attention_input,
// key_value and context.
template <class Model, class Weights, class ReadAttention>
[[nodiscard]] DFlash2Operands
read_dflash2_operands(const OperandReader<Model>& p, const Weights& weights,
                      const DFlash2Geometry& rank, ReadAttention&& read_attention) {
    DFlash2Operands out;
    out.feature_projection   = p.linear(weights.feature_projection);
    out.context_norm         = p.tensor(weights.context_norm);
    out.final_norm           = p.tensor(weights.final_norm);
    out.hidden_projection    = p.linear(weights.hidden_projection);
    out.predecessor_codebook = p.tensor(weights.predecessor_codebook);
    out.successor_codebook   = p.tensor(weights.successor_codebook);
    const auto queries       = static_cast<std::int32_t>(rank.query_width());
    const auto key_values    = 2 * static_cast<std::int32_t>(rank.key_width());
    for (const auto& w : weights.layers) {
        DFlash2LayerOperands layer;
        layer.input_norm          = p.tensor(w.input_norm);
        layer.post_attention_norm = p.tensor(w.post_attention_norm);
        layer.query_norm          = p.tensor(w.query_norm);
        layer.key_norm            = p.tensor(w.key_norm);
        read_attention(w, layer);
        layer.output  = p.linear(w.output);
        layer.gate_up = p.stacked(w.gate, w.up);
        layer.down    = p.linear(w.down);
        for (auto [conv, source] : {std::pair{&layer.attention_conv, &w.attention_conv},
                                    std::pair{&layer.mlp_conv, &w.mlp_conv}}) {
            conv->base_kernel       = p.tensor(source->base_kernel);
            conv->kernel_projection = p.linear(source->kernel_projection);
        }
        const std::int32_t attention_rows =
            layer.attention_input.weight.n + (layer.key_value ? layer.key_value->weight.n : 0);
        if (attention_rows != queries + key_values || layer.context.weight.n != key_values ||
            layer.output.weight.k != queries ||
            layer.gate_up.weight.n != 2 * static_cast<std::int32_t>(rank.intermediate_size)) {
            throw std::invalid_argument("DFlash2 layer shards do not match the rank geometry");
        }
        out.layers.push_back(std::move(layer));
    }
    return out;
}

} // namespace ninfer::models::drafters
