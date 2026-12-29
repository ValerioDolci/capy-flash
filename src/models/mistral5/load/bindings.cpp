#include "models/mistral5/load/bindings.h"

#include "artifact/views.h"

#include <string>

namespace ninfer::models::mistral5::loading {

FrontendResources bind_resources(artifact::Binder& binder) {
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    return {resource("tekken.json"), resource("params.json")};
}

WeightUseId Bindings::use(WeightId id, std::string_view input) const {
    const auto& parameter = at(id);
    for (std::size_t i = 0; i < parameter.uses.size(); ++i) {
        if (parameter.uses[i].input == input) { return {id, i}; }
    }
    throw artifact::ArtifactError(parameter.reference.name + ": unresolved Use " +
                                  std::string(input));
}

WeightId Bindings::parameter(std::string name, artifact::Shape shape,
                             std::vector<std::string> inputs, std::optional<QType> exact_format) {
    if (parameters_.contains(name)) {
        throw artifact::ArtifactError(name + ": duplicate model parameter declaration");
    }
    PendingWeight pending;
    pending.reference =
        binder.parameter(name, std::move(shape), artifact::Residency::Device, exact_format);
    for (const auto& input : inputs) {
        const auto& use = binder.use(name, input);
        if (use.activation_policy != artifact::ActivationPolicy::A16Only) {
            throw artifact::ArtifactError(name + "@" + input +
                                          ": Mistral 5 weights take 16-bit activations (A16Only)");
        }
        if (!use.auxiliaries.empty()) {
            throw artifact::ArtifactError(name + "@" + input + ": unexpected auxiliary values");
        }
        pending.uses.push_back({input, ops::LinearPolicy::A16Only});
    }
    for (const auto& part : pending.reference.binding.parts) {
        pending.source_objects.push_back(
            artifact::object_id(binder.reader().directory().object(part.object)));
    }
    const WeightId id{weights.size()};
    parameters_.emplace(std::move(name), id);
    weights.push_back(std::move(pending));
    return id;
}

void Bindings::stage(WeightId id) {
    for (const auto& part : at(id).reference.binding.parts) { binder.stage_device(part.object); }
}

WeightId Bindings::direct(std::string name, artifact::Shape shape, QType format) {
    return parameter(std::move(name), std::move(shape), {}, format);
}

namespace {

ConnectionWeights bind_connection(Bindings& b, const std::string& prefix) {
    return {b.direct(prefix + "read", {3}, QType::FP32),
            b.direct(prefix + "write", {3}, QType::FP32),
            b.direct(prefix + "retain", {3}, QType::FP32)};
}

GdpWeights bind_gdp(Bindings& b, const TextConfig& c, const std::string& prefix) {
    const auto h = c.hidden_size;
    const auto g = prefix + "gdp/";
    const std::vector<std::string> input{g + "input"};
    GdpWeights out;
    out.query = b.parameter(g + "query", {c.gdp_query_rows(), h}, input, QType::BF16);
    out.key   = b.parameter(g + "key", {c.gdp_key_rows(), h}, input, QType::BF16);
    out.value = b.parameter(g + "value", {c.gdp_value_rows(), h}, input, QType::BF16);
    out.gate  = b.parameter(g + "gate", {c.gdp_gate_rows(), h}, input, QType::BF16);
    out.decay = b.parameter(g + "decay", {c.gdp_heads, h}, input, QType::BF16);
    out.beta  = b.parameter(g + "beta", {c.gdp_beta_rows(), h}, input, QType::BF16);
    for (const auto id : {out.query, out.key, out.value, out.gate, out.decay, out.beta}) {
        b.split(id);
    }
    out.conv        = b.direct(g + "conv", {c.gdp_conv_kernel, c.gdp_conv_channels()});
    out.a_log       = b.direct(g + "A_log", {c.gdp_heads}, QType::FP32);
    out.dt_bias     = b.direct(g + "dt_bias", {c.gdp_heads}, QType::FP32);
    out.output_norm = b.direct(g + "output_norm", {c.gdp_gate_rows()});
    out.output =
        b.parameter(g + "output", {h, c.gdp_gate_rows()}, {g + "gated_output"}, QType::BF16);
    b.split(out.output);
    return out;
}

AttentionWeights bind_attention(Bindings& b, const TextConfig& c, const DsaConfig& dsa,
                                const std::string& prefix) {
    const auto h                   = c.hidden_size;
    const auto a                   = prefix + "attention/";
    const auto i                   = prefix + "indexer/";
    const std::uint64_t index_rows = std::uint64_t(dsa.heads) * dsa.head_dim;
    AttentionWeights out;
    out.query           = b.parameter(a + "query", {c.query_width(), h}, {a + "input"});
    out.key             = b.parameter(a + "key", {c.key_width(), h}, {a + "input"});
    out.value           = b.parameter(a + "value", {c.key_width(), h}, {a + "input"});
    out.output          = b.parameter(a + "output", {h, c.query_width()}, {a + "attended"});
    auto& x             = out.indexer;
    x.query_norm_weight = b.direct(i + "query_norm/weight", {h});
    x.query_norm_bias   = b.direct(i + "query_norm/bias", {h});
    x.query             = b.parameter(i + "query", {index_rows, h}, {i + "query_input"});
    x.key               = b.parameter(i + "key", {dsa.head_dim, h}, {i + "key_input"}, QType::BF16);
    x.head_weights =
        b.parameter(i + "head_weights", {dsa.heads, h}, {i + "key_input"}, QType::BF16);
    x.key_norm_weight = b.direct(i + "key_norm/weight", {dsa.head_dim});
    x.key_norm_bias   = b.direct(i + "key_norm/bias", {dsa.head_dim});
    return out;
}

MoeWeights bind_moe(Bindings& b, const TextConfig& c, const std::string& prefix,
                    bool shortcut_read) {
    const auto h = c.hidden_size;
    const auto o = prefix + "moe/";
    MoeWeights out;
    if (shortcut_read) { out.shortcut_read = b.direct(o + "shortcut_read", {3}, QType::FP32); }
    out.shortcut_norm = b.direct(o + "shortcut_norm", {h});
    out.router = b.parameter(o + "router", {c.num_experts, h}, {o + "shortcut"}, QType::FP32);
    b.narrow(out.router);
    out.router_bias = b.direct(o + "router_bias", {c.num_experts}, QType::FP32);
    out.down        = b.parameter(o + "down", {c.expert_latent, h}, {o + "shortcut"}, QType::BF16);
    out.latent_norm = b.direct(o + "latent_norm", {c.expert_latent});
    out.up          = b.parameter(o + "up", {h, c.expert_latent}, {o + "latent"}, QType::BF16);
    b.split(out.down);
    b.split(out.up);
    out.shared_up = b.parameter(o + "shared/up", {c.shared_intermediate, h}, {o + "shared/input"});
    out.shared_down =
        b.parameter(o + "shared/down", {h, c.shared_intermediate}, {o + "shared/hidden"});
    out.experts.reserve(c.num_experts);
    for (std::uint32_t e = 0; e < c.num_experts; ++e) {
        const auto ep = o + "experts/" + std::to_string(e) + "/";
        ExpertWeights expert;
        expert.up =
            b.parameter(ep + "up", {c.expert_intermediate, c.expert_latent}, {o + "expert_input"});
        expert.down =
            b.parameter(ep + "down", {c.expert_latent, c.expert_intermediate}, {ep + "product"});
        out.experts.push_back(expert);
    }
    return out;
}

} // namespace

VisionWeights bind_vision(Bindings& b, const VisionConfig& c) {
    const std::uint64_t hv = c.hidden_size, f = c.intermediate_size, h = c.text_hidden_size;
    VisionWeights out;
    out.patch_conv = b.parameter("vision/patch_conv", {hv, c.patch_features()},
                                 {"vision/patch_input"}, QType::BF16);
    out.ln_pre     = b.direct("vision/ln_pre", {hv});
    for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
        const auto p = "vision/layers/" + std::to_string(layer) + "/";
        const std::vector<std::string> attention{p + "attention_input"};
        const std::vector<std::string> mlp{p + "mlp_input"};
        VisionLayerWeights w;
        w.attention_norm = b.direct(p + "attention_norm", {hv});
        w.query          = b.parameter(p + "attention/query", {hv, hv}, attention, QType::BF16);
        w.key            = b.parameter(p + "attention/key", {hv, hv}, attention, QType::BF16);
        w.value          = b.parameter(p + "attention/value", {hv, hv}, attention, QType::BF16);
        w.output =
            b.parameter(p + "attention/output", {hv, hv}, {p + "attention_output"}, QType::BF16);
        w.ffn_norm = b.direct(p + "ffn_norm", {hv});
        w.gate     = b.parameter(p + "mlp/gate", {f, hv}, mlp, QType::BF16);
        w.up       = b.parameter(p + "mlp/up", {f, hv}, mlp, QType::BF16);
        w.down     = b.parameter(p + "mlp/down", {hv, f}, {p + "mlp_activation"}, QType::BF16);
        out.layers.push_back(w);
    }
    out.pre_norm = b.direct("vision/pre_norm", {hv});
    out.merger   = b.parameter("vision/merger", {hv, 4 * hv}, {"vision/merger/input"}, QType::BF16);
    out.adapter_in =
        b.parameter("vision/adapter_in", {h, hv}, {"vision/adapter/input"}, QType::BF16);
    out.adapter_out =
        b.parameter("vision/adapter_out", {h, h}, {"vision/adapter/activation"}, QType::BF16);
    return out;
}

TextWeights bind_text(Bindings& b, const TextConfig& c, bool mtp, bool split_head) {
    const auto h = c.hidden_size;
    TextWeights out;
    out.token_embedding = b.direct("text/token_embedding", {c.vocab_size, h});
    std::vector<std::string> head_inputs{"text/final_hidden"};
    if (mtp) { head_inputs.emplace_back("mtp/final_hidden"); }
    out.output_head =
        b.parameter("text/output_head", {c.vocab_size, h}, std::move(head_inputs), QType::BF16);
    out.output_head_use = b.use(out.output_head, "text/final_hidden");
    if (split_head) { b.split(out.output_head); }
    out.final_norm = b.direct("text/final_norm", {h});
    out.readout    = b.direct("text/readout", {3}, QType::FP32);
    for (std::uint32_t index = 0; index < c.num_blocks(); ++index) {
        const auto& block = c.blocks[index];
        const auto p      = "text/layers/" + std::to_string(index) + "/";
        BlockWeights w;
        w.attn_conn = bind_connection(b, p + "attn_conn/");
        w.attn_norm = b.direct(p + "attn_norm", {h});
        if (block.mixer == Mixer::Gdp) {
            w.gdp = bind_gdp(b, c, p);
        } else {
            w.attention = bind_attention(b, c, c.dsa, p);
        }
        if (block.ffn != Ffn::None) {
            w.ffn_conn = bind_connection(b, p + "ffn_conn/");
            w.ffn_norm = b.direct(p + "ffn_norm", {h});
        }
        if (block.ffn == Ffn::Moe) {
            w.moe = bind_moe(b, c, p, true);
        } else if (block.ffn == Ffn::Dense) {
            w.dense = DenseWeights{
                b.parameter(p + "ffn/up", {c.dense_intermediate, h}, {p + "ffn/input"}),
                b.parameter(p + "ffn/down", {h, c.dense_intermediate}, {p + "ffn/hidden"})};
        }
        out.blocks.push_back(std::move(w));
    }
    return out;
}

MtpWeights bind_mtp(Bindings& b, const TextConfig& c, const TextWeights& target) {
    const auto h        = c.hidden_size;
    const std::string p = "mtp/layers/0/";
    MtpWeights out;
    out.embedding_norm  = b.direct("mtp/embedding_norm", {h});
    out.hidden_norm     = b.direct("mtp/hidden_norm", {h});
    out.final_norm      = b.direct("mtp/final_norm", {h});
    out.stem            = b.parameter("mtp/stem", {h, 2ULL * h}, {"mtp/stem_input"});
    out.attn_norm       = b.direct(p + "attn_norm", {h});
    out.ffn_norm        = b.direct(p + "ffn_norm", {h});
    out.attention       = bind_attention(b, c, c.mtp_dsa, p);
    out.moe             = bind_moe(b, c, p, false);
    out.token_embedding = target.token_embedding;
    out.output_head     = target.output_head;
    out.output_head_use = b.use(target.output_head, "mtp/final_hidden");
    return out;
}

std::vector<BoundWeight> resolve_weights(std::vector<PendingWeight>&& pending,
                                         const artifact::MaterializedArtifact& materialized) {
    std::vector<BoundWeight> out;
    out.reserve(pending.size());
    for (auto& item : pending) {
        auto view = artifact::bind_view(item.reference, materialized);
        out.push_back({std::move(item.reference.name), std::move(item.source_objects),
                       std::move(view), std::move(item.uses)});
    }
    return out;
}

std::vector<BoundWeight> resolve_weights(std::span<const PendingWeight> pending,
                                         const artifact::MaterializedArtifact& materialized,
                                         int device) {
    std::vector<BoundWeight> out;
    out.reserve(pending.size());
    for (const auto& item : pending) {
        const auto& reference = item.reference;
        std::size_t held      = 0;
        for (const auto& part : reference.binding.parts) {
            held += materialized.has_device(part.object, device) ? 1 : 0;
        }
        WeightView view;
        if (held == reference.binding.parts.size()) {
            view = artifact::bind_view(reference, materialized, device);
        } else if (held != 0) {
            throw artifact::ArtifactError(reference.name + ": device " + std::to_string(device) +
                                          " holds only some of its parents");
        }
        out.push_back({reference.name, item.source_objects, std::move(view), item.uses});
    }
    return out;
}

} // namespace ninfer::models::mistral5::loading
