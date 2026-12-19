#include "models/glimmer/load/bindings.h"

#include <string>

namespace ninfer::models::glimmer::loading {
namespace {

LayerWeights bind_layer(Bindings& b, const TextConfig& c, std::uint32_t layer) {
    const std::uint64_t h = c.hidden_size, f = c.intermediate_size;
    const auto q = c.query_width(), kv = c.key_width();
    const auto p = "text/layers/" + std::to_string(layer) + "/";
    LayerWeights out;
    out.input_norm          = b.direct(p + "input_norm", {h});
    out.post_attention_norm = b.direct(p + "post_attention_norm", {h});
    out.pre_ffn_norm        = b.direct(p + "pre_ffn_norm", {h});
    out.post_ffn_norm       = b.direct(p + "post_ffn_norm", {h});
    // query | key | value | gate: one parent read by one Linear (weights.h).
    const auto in       = p + "attention_input";
    out.attention.query = b.parameter(p + "attention/query", {q, h}, {in}, QType::NVFP4);
    out.attention.key   = b.parameter(p + "attention/key", {kv, h}, {in}, QType::NVFP4);
    out.attention.value = b.parameter(p + "attention/value", {kv, h}, {in}, QType::NVFP4);
    out.attention.gate  = b.parameter(p + "attention/gate", {q, h}, {in}, QType::NVFP4);
    out.attention.output =
        b.parameter(p + "attention/output", {h, q}, {p + "attention_output"}, QType::NVFP4);
    out.ffn.gate = b.parameter(p + "ffn/gate", {f, h}, {p + "ffn_input"}, QType::NVFP4);
    out.ffn.up   = b.parameter(p + "ffn/up", {f, h}, {p + "ffn_input"}, QType::NVFP4);
    out.ffn.down = b.parameter(p + "ffn/down", {h, f}, {p + "ffn_product"}, QType::NVFP4);
    return out;
}

} // namespace

TextWeights bind_text(Bindings& b, const TextConfig& c) {
    const std::uint64_t h = c.hidden_size;
    TextWeights out;
    out.token_embedding =
        b.direct("text/token_embedding", {c.vocab_size, h}, QType::NVFP4_ROW_E4M3_G16);
    // One FP32 element, stored as a scalar or a one-element vector.
    const std::string scale = "text/token_embedding_global_scale";
    if (!b.binder.contains(scale)) {
        throw artifact::ArtifactError("text/token_embedding: row-scaled NVFP4 requires " + scale);
    }
    const auto& binding = b.binder.reader().directory().bindings.at(scale);
    auto shape          = binding.whole_object
                              ? b.binder.reader().directory().tensor(binding.parts.at(0).object).shape
                              : artifact::Shape{binding.elements};
    if (binding.elements != 1) {
        throw artifact::ArtifactError(scale + ": must be one FP32 value");
    }
    out.token_embedding_global_scale = b.direct(scale, std::move(shape), QType::FP32);
    out.layers.reserve(c.num_hidden_layers);
    for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
        out.layers.push_back(bind_layer(b, c, layer));
    }
    out.final_norm      = b.direct("text/final_norm", {h});
    out.output_head     = b.parameter("text/output_head", {c.padded_vocab_size, h},
                                      {"text/final_hidden"}, QType::NVFP4);
    out.output_head_use = b.use(out.output_head, "text/final_hidden");
    return out;
}

} // namespace ninfer::models::glimmer::loading
