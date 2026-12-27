#include "models/glimmer/draft/parameters.h"

#include <stdexcept>

namespace ninfer::models::glimmer::draft {
namespace {

drafters::DFlash2Operands read(const Model& source, int device, const DFlash2Config& config) {
    const auto& weights = source.weights().dflash2;
    if (!weights) {
        throw std::invalid_argument("the Model was loaded without the DFlash2 drafter");
    }
    const drafters::OperandReader<Model> p(source, device);
    // The query rows are a parent of their own; the key|value rows are read by two uses.
    return drafters::read_dflash2_operands(
        p, *weights, config, [&](const auto& w, drafters::DFlash2LayerOperands& layer) {
            layer.attention_input = p.linear(w.query);
            layer.key_value       = p.stacked(w.key_input, w.value_input);
            layer.context         = p.stacked(w.key_context, w.value_context);
        });
}

} // namespace

DFlash2Parameters::DFlash2Parameters(const Model& source, int device, const DFlash2Config& config)
    : DFlash2Operands(read(source, device, config)) {}

} // namespace ninfer::models::glimmer::draft
