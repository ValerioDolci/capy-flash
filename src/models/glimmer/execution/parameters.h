#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "models/glimmer/execution/vision.h"
#include "models/glimmer/model.h"
#include "ninfer/ops/weight_input.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::models::glimmer::loading {
struct Lora;
} // namespace ninfer::models::glimmer::loading

namespace ninfer::models::glimmer::execution {

// Native operands of one rank (models/glimmer/weights.h names the logical parameters). Linear
// projections are prepared Weights; every other parameter is a contiguous Tensor whose ne order
// is the logical shape reversed (a [rows, columns] matrix has ne = {columns, rows}). At tp 2 the
// split parameters are this rank's shards (load/sharding.h): 16 of 32 query heads and 1 of 2 KV
// heads for the released model, half of the FFN width and half of the padded output head.
using LinearParameters = ops::SingleProjectionWeight;

// A LoRA adapter of one Linear operand (load/lora.h): y += b (a x), a [R, K] and b [N, R] BF16.
// Absent (a.weight.n == 0) without an adapter for it.
struct LoraParameters {
    LinearParameters a, b;

    [[nodiscard]] bool present() const noexcept { return a.weight.n != 0; }
};

struct LayerLora {
    LoraParameters attention_input, attention_output, ffn_input, ffn_down;
};

struct LayerParameters {
    // BF16 [H]: the sandwich norms' gains (applied as 1 + w).
    Tensor input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm;
    // query | key | value | gate [2 nh_r D + 2 nkv_r D, H]: the rank's attention input parent.
    LinearParameters attention_input;
    LinearParameters attention_output; // [H, nh_r D], row-parallel at tp 2
    LinearParameters ffn_input;        // gate | up [2 F_r, H]
    LinearParameters ffn_down;         // [H, F_r], row-parallel at tp 2
    LayerLora lora;                    // the four Linears' adapters, absent without --lora
};

// The token embedding as the gather reads it: `table` U8 ne {H/2 + H/16, V} (row r's codes then
// its group scales), on the device or in mapped host memory, and its FP32 multiplier.
struct EmbeddingParameters {
    Tensor table;
    float global_scale = 0.0F;
};

struct TextParameters {
    EmbeddingParameters embedding;
    std::vector<LayerParameters> layers;
    Tensor final_norm;            // BF16 [H]: a scale without offset
    LinearParameters output_head; // [Vp_r, H]: this rank's rows of the padded vocabulary
    std::int32_t head_rows  = 0;  // Vp_r
    std::int32_t valid_rows = 0;  // the rank's rows below the vocabulary; the others are padding
    // FP32 [D/2] on the rank's device: inv_freq[i] = fl32(1 / fl32(theta^(2i/D))) of the rotated
    // layers (empty when no layer rotates).
    Tensor inv_freq;
};

// The rotary table of `config` on the host: fl32(1 / fl32(powf(theta, fl32(2i / D)))) for
// i < D/2, empty when no layer rotates.
[[nodiscard]] std::vector<float> rotary_inverse_frequencies(const TextConfig& config);

// Cold native preparation of one rank; every address borrows the source Model except the rotary
// table and the LoRA adapter, which this object owns on the rank's device.
class Parameters {
public:
    explicit Parameters(const Model& source) : Parameters(source, 0) {}

    // Uploads this rank's part of `lora`, when given.
    Parameters(const Model& source, int device, const loading::Lora* lora = nullptr);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    Parameters(Parameters&&)                 = delete;
    Parameters& operator=(Parameters&&)      = delete;

    const Model& model;
    const int device; // the tensor-parallel rank
    TextParameters text;
    // The image tower's words in host memory, the same on every rank; with options.vision.
    std::optional<VisionHostWeights> vision;

private:
    void upload_lora(const loading::Lora& lora);

    DeviceBuffer inv_freq_;
    DeviceBuffer lora_;
};

} // namespace ninfer::models::glimmer::execution
