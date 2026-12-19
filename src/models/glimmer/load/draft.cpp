#include "models/glimmer/load/draft.h"

#include <string>

namespace ninfer::models::glimmer::loading {

DFlash2Weights bind_dflash2(Bindings& b, const draft::DFlash2Config& c, const TextConfig& text) {
    const std::uint64_t h = c.hidden_size, d = c.head_dim, f = c.intermediate_size,
                        r = c.selector_rank, taps = c.conv_taps;
    const auto q = c.query_width(), kv = c.key_width(), coefficients = c.conv_coefficients();
    const std::string context = "dflash2/context";
    DFlash2Weights out;
    out.config             = c;
    out.feature_projection = b.parameter("dflash2/feature_projection", {h, c.feature_width()},
                                         {"dflash2/target_features"}, QType::NVFP4);
    out.context_norm       = b.direct("dflash2/context_norm", {h});
    out.final_norm         = b.direct("dflash2/final_norm", {h});
    out.layers.reserve(c.num_layers);
    for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
        const auto p     = "dflash2/layers/" + std::to_string(layer) + "/";
        const auto a     = p + "attention/";
        const auto input = a + "input";
        const auto conv  = [&](const std::string& branch) {
            return DFlash2ConvWeights{b.direct(p + branch + "/base_kernel", {2, taps, h}),
                                      b.parameter(p + branch + "/kernel_projection",
                                                   {coefficients, h}, {p + branch + "/input"},
                                                   QType::BF16)};
        };
        DFlash2LayerWeights w;
        w.input_norm          = b.direct(p + "input_norm", {h});
        w.post_attention_norm = b.direct(p + "post_attention_norm", {h});
        w.query               = b.parameter(a + "query", {q, h}, {input}, QType::NVFP4);
        w.key                 = b.parameter(a + "key", {kv, h}, {input, context}, QType::NVFP4);
        w.value               = b.parameter(a + "value", {kv, h}, {input, context}, QType::NVFP4);
        w.key_input           = b.use(w.key, input);
        w.value_input         = b.use(w.value, input);
        w.key_context         = b.use(w.key, context);
        w.value_context       = b.use(w.value, context);
        w.query_norm          = b.direct(a + "query_norm", {d});
        w.key_norm            = b.direct(a + "key_norm", {d});
        w.output         = b.parameter(a + "output", {h, q}, {a + "output_input"}, QType::NVFP4);
        w.gate           = b.parameter(p + "mlp/gate", {f, h}, {p + "mlp/input"}, QType::NVFP4);
        w.up             = b.parameter(p + "mlp/up", {f, h}, {p + "mlp/input"}, QType::NVFP4);
        w.down           = b.parameter(p + "mlp/down", {h, f}, {p + "mlp/product"}, QType::NVFP4);
        w.attention_conv = conv("attention_conv");
        w.mlp_conv       = conv("mlp_conv");
        out.layers.push_back(w);
    }
    const std::string s = "dflash2/candidate_selector/";
    out.hidden_projection =
        b.parameter(s + "hidden_projection", {r, h}, {"dflash2/final_hidden"}, QType::BF16);
    out.predecessor_codebook = b.direct(s + "predecessor_codebook", {text.vocab_size, r});
    out.successor_codebook   = b.direct(s + "successor_codebook", {text.vocab_size, r});
    return out;
}

} // namespace ninfer::models::glimmer::loading
