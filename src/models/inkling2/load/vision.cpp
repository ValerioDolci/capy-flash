#include "models/inkling2/load/bindings.h"

#include <string>

namespace ninfer::models::inkling2::loading {

VisionWeights bind_vision(Bindings& b, const VisionConfig& c) {
    const std::uint64_t h = c.hidden_size, f = c.intermediate_size;
    const auto linear = [&](const std::string& name, artifact::Shape shape, std::string input) {
        return b.parameter(name, std::move(shape), {std::move(input)}, QType::BF16);
    };
    VisionWeights out;
    out.patch_embedding =
        linear("vision/patch_embedding", {h, c.patch_features()}, "vision/patch_input");
    out.position_embedding     = b.direct("vision/position_embedding",
                                          {std::uint64_t(c.position_grid) * c.position_grid, h});
    out.class_embedding        = b.direct("vision/class_embedding", {h});
    out.cls_position_embedding = b.direct("vision/cls_position_embedding", {h});
    out.pre_norm_weight        = b.direct("vision/pre_norm_weight", {h});
    out.pre_norm_bias          = b.direct("vision/pre_norm_bias", {h});
    out.layers.reserve(c.depth);
    for (std::uint32_t layer = 0; layer < c.depth; ++layer) {
        const auto p = "vision/layers/" + std::to_string(layer) + "/";
        const auto a = p + "attention/";
        VisionLayerWeights w;
        w.norm1_weight = b.direct(p + "norm1_weight", {h});
        w.norm1_bias   = b.direct(p + "norm1_bias", {h});
        w.norm2_weight = b.direct(p + "norm2_weight", {h});
        w.norm2_bias   = b.direct(p + "norm2_bias", {h});
        w.query        = linear(a + "query", {h, h}, p + "attention_input");
        w.key          = linear(a + "key", {h, h}, p + "attention_input");
        w.value        = linear(a + "value", {h, h}, p + "attention_input");
        w.query_bias   = b.direct(a + "query_bias", {h});
        w.key_bias     = b.direct(a + "key_bias", {h});
        w.value_bias   = b.direct(a + "value_bias", {h});
        w.output       = linear(a + "output", {h, h}, p + "attention_output");
        w.output_bias  = b.direct(a + "output_bias", {h});
        w.layer_scale1 = b.direct(p + "layer_scale1", {h});
        w.layer_scale2 = b.direct(p + "layer_scale2", {h});
        w.fc1          = linear(p + "mlp/fc1", {f, h}, p + "mlp_input");
        w.fc1_bias     = b.direct(p + "mlp/fc1_bias", {f});
        w.fc2          = linear(p + "mlp/fc2", {h, f}, p + "mlp_activation");
        w.fc2_bias     = b.direct(p + "mlp/fc2_bias", {h});
        out.layers.push_back(w);
    }
    out.merger_fc1 = linear("vision/merger/fc1", {c.projection_hidden, c.merged_features()},
                            "vision/merger/input");
    out.merger_fc2 = linear("vision/merger/fc2", {c.output_hidden, c.projection_hidden},
                            "vision/merger/activation");
    return out;
}

} // namespace ninfer::models::inkling2::loading
