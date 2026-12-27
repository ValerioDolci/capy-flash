#include "models/inkling2/draft/parameters.h"

#include <stdexcept>

namespace ninfer::models::inkling2::draft {
namespace {

drafters::DFlash2Operands read_dflash2(const Model& source, int device,
                                       const DFlash2Config& config) {
    const auto& weights = source.weights().dflash2;
    if (!weights) {
        throw std::invalid_argument("the Model was loaded without the DFlash2 drafter");
    }
    const drafters::OperandReader<Model> p(source, device);
    // Query, key and value rows of one parent; the key and value rows' uses: 0 the attention input,
    // 1 the context (load/draft.cpp).
    return drafters::read_dflash2_operands(
        p, *weights, config, [&](const auto& w, drafters::DFlash2LayerOperands& layer) {
            layer.attention_input =
                p.stacked(WeightUseId{w.query, 0}, WeightUseId{w.key, 0}, WeightUseId{w.value, 0});
            layer.context = p.stacked(WeightUseId{w.key, 1}, WeightUseId{w.value, 1});
        });
}

} // namespace

Parameters::Parameters(const Model& source, int device, const DraftConfig& config)
    : model(source), device(device) {
    const auto& weights = source.weights().draft;
    if (!weights) { throw std::invalid_argument("the Model was loaded without the drafter"); }
    const drafters::OperandReader<Model> p(source, device);
    fuse_weight            = p.tensor(weights->fuse_weight);
    mask_embedding         = p.tensor(weights->mask_embedding);
    final_norm             = p.tensor(weights->final_norm);
    markov_context_norm    = p.tensor(weights->markov_context_norm);
    markov_token_embedding = p.tensor(weights->markov_token_embedding);
    recurrence             = p.tensor(weights->recurrence);
    recurrence_bias        = p.tensor(weights->recurrence_bias);
    folded_output          = p.tensor(weights->folded_output);
    folded_bias            = p.tensor(weights->folded_bias);
    for (const auto& w : weights->layers) {
        LayerParameters layer;
        layer.context_norm        = p.tensor(w.context_norm);
        layer.input_norm          = p.tensor(w.input_norm);
        layer.post_attention_norm = p.tensor(w.post_attention_norm);
        layer.attention_input     = p.stacked(w.query, w.key, w.value);
        layer.output              = p.linear(w.output);
        layer.context             = p.stacked(w.context_key, w.context_value);
        layer.query_norm          = p.tensor(w.query_norm);
        layer.key_norm            = p.tensor(w.key_norm);
        layer.context_key_norm    = p.tensor(w.context_key_norm);
        layer.gate_up             = p.stacked(w.gate, w.up);
        layer.down                = p.linear(w.down);
        const auto D              = static_cast<std::int32_t>(config.head_dim);
        if (layer.attention_input.weight.n !=
                D * static_cast<std::int32_t>(config.num_attention_heads +
                                              2 * config.num_key_value_heads) ||
            layer.context.weight.n !=
                2 * D * static_cast<std::int32_t>(config.num_key_value_heads) ||
            layer.gate_up.weight.n != 2 * static_cast<std::int32_t>(config.intermediate_size)) {
            throw std::invalid_argument("drafter layer shards do not match the rank geometry");
        }
        layers.push_back(layer);
    }
}

DFlash2Parameters::DFlash2Parameters(const Model& source, int device, const DFlash2Config& config)
    : DFlash2Operands(read_dflash2(source, device, config)) {}

} // namespace ninfer::models::inkling2::draft
