#include "models/glimmer/execution/parameters.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "models/glimmer/load/lora.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::execution {
namespace {

std::int32_t extent(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

class Prepare {
public:
    Prepare(const Model& model, int device) : model_(model), device_(device) {}

    TextParameters text() const {
        const auto& w = model_.weights().text;
        const auto& c = model_.config().text;
        TextParameters out;
        out.embedding = embedding(w);
        out.layers.reserve(w.layers.size());
        for (const auto& layer : w.layers) { out.layers.push_back(this->layer(layer)); }
        out.final_norm  = tensor(w.final_norm);
        out.output_head = ops::prepare_linear_weight(model_.input(w.output_head_use, device_));
        out.head_rows   = out.output_head.weight.n;
        const std::int64_t first = std::int64_t(device_) * out.head_rows;
        out.valid_rows           = std::int32_t(
            std::clamp<std::int64_t>(std::int64_t(c.vocab_size) - first, 0, out.head_rows));
        if (std::int64_t(out.head_rows) * model_.device_count() != c.padded_vocab_size) {
            throw std::invalid_argument("text/output_head: the ranks' rows are not the padded "
                                        "vocabulary");
        }
        return out;
    }

    // The parents are HostMapped: the views' data are the page-locked host copy.
    VisionHostWeights vision(const VisionWeights& w) const {
        const auto words = [&](WeightId id) { return linear(id).weight.qdata; };
        const auto pair  = [&](WeightId weight, WeightId bias) {
            return VisionHostPair{tensor(weight).data, tensor(bias).data};
        };
        const auto projection = [&](WeightId weight, WeightId bias) {
            return VisionHostPair{words(weight), tensor(bias).data};
        };
        VisionHostWeights out;
        out.patch_embedding    = words(w.patch_embedding);
        out.position_embedding = tensor(w.position_embedding).data;
        out.pre_norm           = pair(w.pre_norm_weight, w.pre_norm_bias);
        out.layers.reserve(w.layers.size());
        for (const VisionLayerWeights& l : w.layers) {
            VisionHostLayer layer;
            layer.norm1  = pair(l.norm1_weight, l.norm1_bias);
            layer.qkv    = {stacked({l.query, l.key, l.value}).weight.qdata,
                            joined({l.query_bias, l.key_bias, l.value_bias})};
            layer.output = projection(l.output, l.output_bias);
            layer.norm2  = pair(l.norm2_weight, l.norm2_bias);
            layer.fc1    = projection(l.fc1, l.fc1_bias);
            layer.fc2    = projection(l.fc2, l.fc2_bias);
            out.layers.push_back(layer);
        }
        out.post_norm   = pair(w.post_norm_weight, w.post_norm_bias);
        out.adapter_fc1 = words(w.adapter_fc1);
        out.adapter_fc2 = words(w.adapter_fc2);
        out.projection  = words(w.projection);
        return out;
    }

private:
    // The first word of BF16 vectors stored one after the other in one parent (throws otherwise).
    const void* joined(std::initializer_list<WeightId> ids) const {
        const std::byte* first = nullptr;
        const std::byte* next  = nullptr;
        for (const WeightId id : ids) {
            const Tensor part = tensor(id);
            const auto* data  = static_cast<const std::byte*>(part.data);
            if (first == nullptr) { first = data; }
            if (next != nullptr && data != next) {
                throw std::invalid_argument(model_.weight(id, device_).name +
                                            ": not stored after the previous vector");
            }
            next = data + part.bytes();
        }
        return first;
    }

    // A contiguous BF16/FP32 parameter as a Tensor with ne = the logical shape reversed.
    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id, device_);
        const auto& shape = bound.view.shape;
        if (shape.empty() || shape.size() > 4) {
            throw std::invalid_argument(bound.name + ": direct parameter rank is not 1-4");
        }
        std::array<std::int32_t, 4> ne{1, 1, 1, 1};
        for (std::size_t i = 0; i < shape.size(); ++i) {
            ne[i] = extent(shape[shape.size() - 1 - i]);
        }
        return weight_tensor(bound.view, {ne[0], ne[1], ne[2], ne[3]});
    }

    LinearParameters linear(WeightId id) const {
        return ops::prepare_linear_weight(model_.input(id, device_));
    }

    // Consecutive rows of one parent as one Linear operand (throws for separate parents).
    LinearParameters stacked(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> rows;
        rows.reserve(ids.size());
        for (const WeightId id : ids) { rows.push_back(model_.input(id, device_)); }
        return ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows));
    }

    EmbeddingParameters embedding(const TextWeights& w) const {
        const auto& bound = model_.weight(w.token_embedding, device_);
        const auto region = contiguous_weight_region(bound.view);
        const auto& g     = region.parent->geometry;
        if (g.format != QType::NVFP4_ROW_E4M3_G16 || g.layout != QuantLayout::RowInterleaved ||
            bound.view.shape.size() != 2 || region.begin != 0 ||
            region.end != weight_element_count(bound.view.shape) ||
            region.parent->data == nullptr) {
            throw std::invalid_argument(bound.name + ": the embedding gather reads a whole "
                                                     "row-interleaved NVFP4 table");
        }
        EmbeddingParameters out;
        out.table          = Tensor(const_cast<std::byte*>(region.parent->data), DType::U8,
                                    {extent(g.code_bytes_per_row), extent(bound.view.shape[0])});
        const Tensor scale = tensor(w.token_embedding_global_scale);
        if (scale.dtype != DType::FP32 || scale.numel() != 1) {
            throw std::invalid_argument("text/token_embedding_global_scale must be one FP32 value");
        }
        CUDA_CHECK(cudaMemcpy(&out.global_scale, scale.data, sizeof(float), cudaMemcpyDefault));
        if (!std::isfinite(out.global_scale) || out.global_scale <= 0.0F) {
            throw std::invalid_argument(
                "text/token_embedding_global_scale must be finite and positive");
        }
        return out;
    }

    LayerParameters layer(const LayerWeights& w) const {
        LayerParameters out;
        out.input_norm          = tensor(w.input_norm);
        out.post_attention_norm = tensor(w.post_attention_norm);
        out.pre_ffn_norm        = tensor(w.pre_ffn_norm);
        out.post_ffn_norm       = tensor(w.post_ffn_norm);
        const auto& a           = w.attention;
        out.attention_input     = stacked({a.query, a.key, a.value, a.gate});
        out.attention_output    = linear(a.output);
        out.ffn_input           = stacked({w.ffn.gate, w.ffn.up});
        out.ffn_down            = linear(w.ffn.down);
        return out;
    }

    const Model& model_;
    int device_;
};

} // namespace

std::vector<float> rotary_inverse_frequencies(const TextConfig& config) {
    if (config.rope_theta == 0.0F) { return {}; }
    const std::uint32_t half = config.head_dim / 2;
    std::vector<float> out(half);
    for (std::uint32_t i = 0; i < half; ++i) {
        const float power = std::pow(config.rope_theta, float(2 * i) / float(config.head_dim));
        out[i]            = 1.0F / power;
    }
    return out;
}

Parameters::Parameters(const Model& source, int device, const loading::Lora* lora)
    : model(source), device(device), text(Prepare(source, device).text()) {
    if (source.weights().vision) {
        vision = Prepare(source, device).vision(*source.weights().vision);
    }
    if (lora != nullptr) { upload_lora(*lora); }
    const std::vector<float> table = rotary_inverse_frequencies(source.config().text);
    if (table.empty()) { return; }
    // The table lives on the device of the rank's weights.
    cudaPointerAttributes where{};
    CUDA_CHECK(cudaPointerGetAttributes(&where, text.final_norm.data));
    const ScopedCurrentDevice scope(where.device);
    inv_freq_ = DeviceBuffer(table.size() * sizeof(float));
    inv_freq_.copy_from_host(table.data(), table.size() * sizeof(float));
    text.inv_freq = Tensor(inv_freq_.p, DType::FP32, {static_cast<std::int32_t>(table.size())});
}

void Parameters::upload_lora(const loading::Lora& lora) {
    const auto rank    = static_cast<std::size_t>(device);
    const auto& layers = lora.ranks.at(rank);
    if (layers.size() != text.layers.size()) {
        throw std::logic_error("the LoRA adapter is not sharded for this rank");
    }
    cudaPointerAttributes where{};
    CUDA_CHECK(cudaPointerGetAttributes(&where, text.final_norm.data));
    const ScopedCurrentDevice scope(where.device);
    lora_              = DeviceBuffer(lora.rank_bytes(rank));
    std::size_t offset = 0;
    const auto upload  = [&](const loading::LoraMatrix& matrix) {
        const std::size_t bytes = matrix.values.size() * sizeof(std::uint16_t);
        lora_.copy_from_host(matrix.values.data(), bytes, offset);
        LinearParameters out; // A16Only
        Weight& w       = out.weight;
        w.payload       = static_cast<const std::byte*>(lora_.p) + offset;
        w.payload_bytes = bytes;
        w.qtype         = QType::BF16;
        w.layout        = QuantLayout::Contiguous;
        w.ndim          = 2;
        w.n = w.shape[0] = w.padded_shape[0] = extent(matrix.rows);
        w.k = w.shape[1] = w.padded_shape[1] = extent(matrix.columns);
        w.qdata                              = w.payload;
        offset += loading::Lora::device_bytes(matrix);
        return out;
    };
    for (std::size_t l = 0; l < layers.size(); ++l) {
        LayerLora& to = text.layers[l].lora;
        LoraParameters* const operand[]{&to.attention_input, &to.attention_output, &to.ffn_input,
                                        &to.ffn_down};
        for (std::size_t g = 0; g < layers[l].size(); ++g) {
            const auto& group = layers[l][g];
            if (group.present()) { *operand[g] = {upload(group.a), upload(group.b)}; }
        }
    }
}

} // namespace ninfer::models::glimmer::execution
