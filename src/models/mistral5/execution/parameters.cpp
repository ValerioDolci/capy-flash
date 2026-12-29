#include "models/mistral5/execution/parameters.h"

#include <array>
#include <span>
#include <string>
#include <utility>

namespace ninfer::models::mistral5::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

std::int32_t rows(const BoundWeight& weight) { return dimension(weight.view.shape.at(0)); }

class Prepare {
public:
    Prepare(const Model& model, int device) : model_(model), device_(device) {}

    [[nodiscard]] const BoundWeight& weight(WeightId id) const {
        return model_.weight(id, device_);
    }

    [[nodiscard]] LinearParameters linear(WeightId id) const {
        return with_context(weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id, device_)); });
    }

    [[nodiscard]] LinearParameters linear(WeightUseId id) const {
        return with_context(weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id, device_)); });
    }

    // Rows of one parent read by one Linear, in this order (one contiguous region per rank).
    [[nodiscard]] LinearParameters stacked(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> inputs;
        inputs.reserve(ids.size());
        for (const auto id : ids) { inputs.push_back(model_.input(id, device_)); }
        return with_context(weight(*ids.begin()).name, [&] {
            return ops::prepare_linear_weight(std::span<const ops::WeightInput>(inputs));
        });
    }

    [[nodiscard]] Tensor tensor(WeightId id) const {
        const auto& bound = weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                axes[i] = dimension(view.shape[view.shape.size() - 1 - i]);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    [[nodiscard]] ConnectionParameters connection(const ConnectionWeights& w) const {
        return {tensor(w.read), tensor(w.write), tensor(w.retain)};
    }

    [[nodiscard]] GdpParameters gdp(const GdpWeights& w) const {
        GdpParameters out;
        out.input       = stacked({w.query, w.key, w.value, w.gate, w.decay, w.beta});
        out.query_rows  = rows(weight(w.query));
        out.key_rows    = rows(weight(w.key));
        out.value_rows  = rows(weight(w.value));
        out.gate_rows   = rows(weight(w.gate));
        out.decay_rows  = rows(weight(w.decay));
        out.beta_rows   = rows(weight(w.beta));
        out.heads       = out.decay_rows;
        out.conv        = tensor(w.conv);
        out.a_log       = tensor(w.a_log);
        out.dt_bias     = tensor(w.dt_bias);
        out.output_norm = tensor(w.output_norm);
        out.output      = linear(w.output);
        return out;
    }

    [[nodiscard]] AttentionParameters attention(const AttentionWeights& w,
                                                std::uint32_t head_dim) const {
        AttentionParameters out;
        out.query           = linear(w.query);
        out.kv              = stacked({w.key, w.value});
        out.query_heads     = rows(weight(w.query)) / dimension(head_dim);
        out.kv_rows         = rows(weight(w.key));
        out.output          = linear(w.output);
        auto& x             = out.indexer;
        const auto& i       = w.indexer;
        x.query_norm_weight = tensor(i.query_norm_weight);
        x.query_norm_bias   = tensor(i.query_norm_bias);
        x.query             = linear(i.query);
        x.key_weights       = stacked({i.key, i.head_weights});
        x.key_rows          = rows(weight(i.key));
        x.head_rows         = rows(weight(i.head_weights));
        x.key_norm_weight   = tensor(i.key_norm_weight);
        x.key_norm_bias     = tensor(i.key_norm_bias);
        return out;
    }

    // Experts [first, first + count) of a layer's bank as one row range of its parent.
    [[nodiscard]] WeightView bank(const std::vector<ExpertWeights>& experts, bool up,
                                  std::size_t first, std::size_t count) const {
        const auto& head = weight(up ? experts.at(first).up : experts.at(first).down);
        const auto& tail =
            weight(up ? experts.at(first + count - 1).up : experts.at(first + count - 1).down);
        return with_context(head.name, [&] {
            if (head.view.parts.size() != 1 || tail.view.parts.size() != 1 ||
                head.view.parts[0].parent != tail.view.parts[0].parent) {
                throw std::invalid_argument("the experts of a layer must share one bank parent");
            }
            const auto& first_region = head.view.parts[0];
            const auto& last_region  = tail.view.parts[0];
            const auto rows_per      = head.view.shape.at(0);
            const auto columns       = head.view.shape.at(1);
            if (last_region.end - first_region.begin != count * rows_per * columns) {
                throw std::invalid_argument("the experts of a bank must be contiguous rows");
            }
            return WeightView{
                {count * rows_per, columns},
                {WeightRegion{first_region.parent, first_region.begin, last_region.end}}};
        });
    }

    [[nodiscard]] MoeParameters moe(const MoeWeights& w, std::int32_t moe_layer) const {
        MoeParameters out;
        if (w.shortcut_read) { out.shortcut_read = tensor(*w.shortcut_read); }
        out.shortcut_norm     = tensor(w.shortcut_norm);
        out.router            = tensor(w.router);
        out.router_bias       = tensor(w.router_bias);
        out.down              = linear(w.down);
        out.latent_norm       = tensor(w.latent_norm);
        out.up                = linear(w.up);
        out.shared_up         = linear(w.shared_up);
        out.shared_down       = linear(w.shared_down);
        out.moe_layer         = moe_layer;
        const auto ranks      = static_cast<std::size_t>(model_.device_count());
        const auto share      = w.experts.size() / ranks;
        const auto first      = share * static_cast<std::size_t>(device_);
        out.bank.up           = bank(w.experts, true, first, share);
        out.bank.down         = bank(w.experts, false, first, share);
        out.bank.first_expert = dimension(first);
        out.bank.experts      = dimension(share);
        out.bank.down_layout  = model_.expert_down_layout(moe_layer);
        return out;
    }

private:
    const Model& model_;
    int device_ = 0;
};

} // namespace

Parameters make_parameters(const Model& model, int device) {
    const Prepare prepare(model, device);
    const auto& config = model.config().text;
    const auto& w      = model.weights();
    Parameters out;
    auto& text           = out.text;
    text.token_embedding = native_weight(prepare.weight(w.text.token_embedding).view);
    text.output_head     = prepare.linear(w.text.output_head_use);
    text.final_norm      = prepare.tensor(w.text.final_norm);
    text.readout         = prepare.tensor(w.text.readout);
    text.blocks.reserve(w.text.blocks.size());
    for (std::size_t b = 0; b < w.text.blocks.size(); ++b) {
        const auto& bw    = w.text.blocks[b];
        const auto& block = config.blocks.at(b);
        BlockParameters p;
        p.attn_conn = prepare.connection(bw.attn_conn);
        p.attn_norm = prepare.tensor(bw.attn_norm);
        if (bw.gdp) { p.gdp = prepare.gdp(*bw.gdp); }
        if (bw.attention) { p.attention = prepare.attention(*bw.attention, config.head_dim); }
        if (bw.ffn_conn) {
            p.ffn_conn = prepare.connection(*bw.ffn_conn);
            p.ffn_norm = prepare.tensor(*bw.ffn_norm);
        }
        if (bw.moe) { p.moe = prepare.moe(*bw.moe, static_cast<std::int32_t>(block.moe)); }
        if (bw.dense) {
            p.dense = DenseParameters{prepare.linear(bw.dense->up), prepare.linear(bw.dense->down)};
        }
        text.blocks.push_back(std::move(p));
    }
    if (w.vision) {
        const auto& v = *w.vision;
        // The parents are HostMapped: the views' data are the page-locked host copy.
        const auto words = [&](const LinearParameters& linear) { return linear.weight.qdata; };
        VisionHostWeights host;
        host.patch_conv = words(prepare.linear(v.patch_conv));
        host.ln_pre     = prepare.tensor(v.ln_pre).data;
        for (const auto& layer : v.layers) {
            VisionHostLayer l;
            l.attention_norm = prepare.tensor(layer.attention_norm).data;
            l.qkv            = words(prepare.stacked({layer.query, layer.key, layer.value}));
            l.output         = words(prepare.linear(layer.output));
            l.ffn_norm       = prepare.tensor(layer.ffn_norm).data;
            l.gate_up        = words(prepare.stacked({layer.gate, layer.up}));
            l.down           = words(prepare.linear(layer.down));
            host.layers.push_back(l);
        }
        host.pre_norm    = prepare.tensor(v.pre_norm).data;
        host.merger      = words(prepare.linear(v.merger));
        host.adapter_in  = words(prepare.linear(v.adapter_in));
        host.adapter_out = words(prepare.linear(v.adapter_out));
        out.vision       = std::move(host);
    }
    if (w.mtp) {
        const auto& m = *w.mtp;
        MtpParameters mtp;
        mtp.embedding_norm = prepare.tensor(m.embedding_norm);
        mtp.hidden_norm    = prepare.tensor(m.hidden_norm);
        mtp.final_norm     = prepare.tensor(m.final_norm);
        mtp.stem           = prepare.linear(m.stem);
        mtp.attn_norm      = prepare.tensor(m.attn_norm);
        mtp.ffn_norm       = prepare.tensor(m.ffn_norm);
        mtp.attention      = prepare.attention(m.attention, config.head_dim);
        mtp.moe            = prepare.moe(m.moe, static_cast<std::int32_t>(config.count(Ffn::Moe)));
        out.mtp            = std::move(mtp);
    }
    return out;
}

} // namespace ninfer::models::mistral5::execution
