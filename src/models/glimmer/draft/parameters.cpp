#include "models/glimmer/draft/parameters.h"

#include "core/weight_view.h"

#include <array>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer::draft {
namespace {

std::int32_t extent(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("drafter dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

class Prepare {
public:
    Prepare(const Model& model, int device) : model_(model), device_(device) {}

    // A contiguous BF16 parameter as a Tensor with ne = the logical shape reversed.
    [[nodiscard]] Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id, device_);
        const auto& shape = bound.view.shape;
        if (shape.empty() || shape.size() > 4) {
            throw std::invalid_argument(bound.name + ": direct parameter rank is not 1-4");
        }
        std::array<std::int32_t, 4> ne{1, 1, 1, 1};
        for (std::size_t i = 0; i < shape.size(); ++i) {
            ne[i] = extent(shape[shape.size() - 1 - i]);
        }
        Tensor out = weight_tensor(bound.view, {ne[0], ne[1], ne[2], ne[3]});
        if (out.dtype != DType::BF16) {
            throw std::invalid_argument(bound.name + ": drafter parameters are BF16");
        }
        return out;
    }

    [[nodiscard]] LinearParameters linear(WeightId id) const {
        return ops::prepare_linear_weight(model_.input(id, device_));
    }

    // Consecutive rows of one parent as one Linear operand, each through the named Use (throws
    // for separate parents).
    [[nodiscard]] LinearParameters stacked(std::initializer_list<WeightUseId> uses) const {
        std::vector<ops::WeightInput> rows;
        for (const auto use : uses) { rows.push_back(model_.input(use, device_)); }
        return ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows));
    }

    [[nodiscard]] LinearParameters stacked(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> rows;
        for (const auto id : ids) { rows.push_back(model_.input(id, device_)); }
        return ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows));
    }

private:
    const Model& model_;
    int device_;
};

} // namespace

DFlash2Config shard_dflash2_config(const DFlash2Config& config, int tp) {
    if (tp != 1 && tp != 2) {
        throw std::invalid_argument("drafter tensor parallelism must be 1 or 2");
    }
    const auto parts = static_cast<std::uint32_t>(tp);
    if (config.num_key_value_heads % parts || config.intermediate_size % parts) {
        throw std::invalid_argument("drafter heads and MLP width must divide by tp");
    }
    DFlash2Config out = config;
    out.num_attention_heads /= parts;
    out.num_key_value_heads /= parts;
    out.intermediate_size /= parts;
    return out;
}

DFlash2Parameters::DFlash2Parameters(const Model& source, int device, const DFlash2Config& config)
    : model(source), device(device) {
    const auto& weights = source.weights().dflash2;
    if (!weights) {
        throw std::invalid_argument("the Model was loaded without the DFlash2 drafter");
    }
    const Prepare p(source, device);
    feature_projection   = p.linear(weights->feature_projection);
    context_norm         = p.tensor(weights->context_norm);
    final_norm           = p.tensor(weights->final_norm);
    hidden_projection    = p.linear(weights->hidden_projection);
    predecessor_codebook = p.tensor(weights->predecessor_codebook);
    successor_codebook   = p.tensor(weights->successor_codebook);
    const auto D         = static_cast<std::int32_t>(config.head_dim);
    for (const auto& w : weights->layers) {
        DFlash2LayerParameters layer;
        layer.input_norm          = p.tensor(w.input_norm);
        layer.post_attention_norm = p.tensor(w.post_attention_norm);
        layer.query_norm          = p.tensor(w.query_norm);
        layer.key_norm            = p.tensor(w.key_norm);
        layer.query               = p.linear(w.query);
        layer.key_value           = p.stacked({w.key_input, w.value_input});
        layer.context             = p.stacked({w.key_context, w.value_context});
        layer.output              = p.linear(w.output);
        layer.gate_up             = p.stacked({w.gate, w.up});
        layer.down                = p.linear(w.down);
        for (auto [conv, source_conv] : {std::pair{&layer.attention_conv, &w.attention_conv},
                                         std::pair{&layer.mlp_conv, &w.mlp_conv}}) {
            conv->base_kernel       = p.tensor(source_conv->base_kernel);
            conv->kernel_projection = p.linear(source_conv->kernel_projection);
        }
        const auto nq = static_cast<std::int32_t>(config.num_attention_heads);
        const auto kv = static_cast<std::int32_t>(config.num_key_value_heads);
        if (layer.query.weight.n != D * nq || layer.key_value.weight.n != 2 * D * kv ||
            layer.context.weight.n != 2 * D * kv || layer.output.weight.k != D * nq ||
            layer.gate_up.weight.n != 2 * static_cast<std::int32_t>(config.intermediate_size)) {
            throw std::invalid_argument("DFlash2 layer shards do not match the rank geometry");
        }
        layers.push_back(layer);
    }
}

} // namespace ninfer::models::glimmer::draft
