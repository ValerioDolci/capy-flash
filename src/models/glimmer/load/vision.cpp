#include "models/glimmer/load/bindings.h"

#include <string>

namespace ninfer::models::glimmer::loading {
namespace {

VisionLayerWeights bind_layer(Bindings& b, const VisionConfig& c, std::uint32_t layer) {
    const std::uint64_t h = c.hidden_size, f = c.intermediate_size;
    const auto p     = "vision/layers/" + std::to_string(layer) + "/";
    const auto a     = p + "attention/";
    const auto input = p + "attention_input";
    VisionLayerWeights out;
    out.norm1_weight = b.direct(p + "norm1_weight", {h});
    out.norm1_bias   = b.direct(p + "norm1_bias", {h});
    out.query        = b.parameter(a + "query", {h, h}, {input}, QType::BF16);
    out.key          = b.parameter(a + "key", {h, h}, {input}, QType::BF16);
    out.value        = b.parameter(a + "value", {h, h}, {input}, QType::BF16);
    out.query_bias   = b.direct(a + "query_bias", {h});
    out.key_bias     = b.direct(a + "key_bias", {h});
    out.value_bias   = b.direct(a + "value_bias", {h});
    out.output       = b.parameter(a + "output", {h, h}, {p + "attention_output"}, QType::BF16);
    out.output_bias  = b.direct(a + "output_bias", {h});
    out.norm2_weight = b.direct(p + "norm2_weight", {h});
    out.norm2_bias   = b.direct(p + "norm2_bias", {h});
    out.fc1          = b.parameter(p + "mlp/fc1", {f, h}, {p + "mlp_input"}, QType::BF16);
    out.fc1_bias     = b.direct(p + "mlp/fc1_bias", {f});
    out.fc2          = b.parameter(p + "mlp/fc2", {h, f}, {p + "mlp_activation"}, QType::BF16);
    out.fc2_bias     = b.direct(p + "mlp/fc2_bias", {h});
    return out;
}

} // namespace

VisionWeights bind_vision(Bindings& b, const VisionConfig& c) {
    const std::uint64_t h = c.hidden_size, p = c.projector_hidden_size;
    const std::uint64_t positions = std::uint64_t(c.position_grid) * c.position_grid;
    VisionWeights out;
    out.patch_embedding    = b.parameter("vision/patch_embedding", {h, c.patch_features()},
                                         {"vision/patch_input"}, QType::BF16);
    out.position_embedding = b.direct("vision/position_embedding", {positions, h});
    out.pre_norm_weight    = b.direct("vision/pre_norm_weight", {h});
    out.pre_norm_bias      = b.direct("vision/pre_norm_bias", {h});
    out.layers.reserve(c.num_layers);
    for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
        out.layers.push_back(bind_layer(b, c, layer));
    }
    out.post_norm_weight = b.direct("vision/post_norm_weight", {h});
    out.post_norm_bias   = b.direct("vision/post_norm_bias", {h});
    out.adapter_fc1      = b.parameter("vision/adapter/fc1", {p, c.merged_features()},
                                       {"vision/adapter/input"}, QType::BF16);
    out.adapter_fc2 =
        b.parameter("vision/adapter/fc2", {p, p}, {"vision/adapter/activation"}, QType::BF16);
    out.projection = b.parameter("vision/projection", {c.text_hidden_size, p},
                                 {"vision/adapter/output"}, QType::BF16);
    return out;
}

} // namespace ninfer::models::glimmer::loading
