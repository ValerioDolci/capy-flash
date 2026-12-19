#pragma once

// Native operands of the DFlash2 drafter on one rank (weights.h names the logical parameters,
// dflash2/). Linear projections are prepared Weights; every other parameter is a contiguous Tensor
// whose ne order is the logical shape reversed. At tp 2 a rank holds its query heads and KV heads
// of every layer (query rows, key|value rows, output columns) and half of the MLP (load/sharding.h
// rules of dflash2/); the feature projection, the norms, the convolutions, the selector's
// projection and codebooks are replicated. The drafter also reads the Text component's token
// embedding and output head (execution::TextParameters of the same rank).

#include "core/tensor.h"
#include "models/glimmer/draft/config.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/model.h"

#include <vector>

namespace ninfer::models::glimmer::draft {

using LinearParameters = execution::LinearParameters;

struct DFlash2ConvParameters {
    Tensor base_kernel;                 // BF16 [2, 2, H] (ne {H, taps, sides})
    LinearParameters kernel_projection; // BF16 [4G, H]
};

struct DFlash2LayerParameters {
    Tensor input_norm, post_attention_norm; // BF16 [H]
    Tensor query_norm, key_norm;            // BF16 [D]
    LinearParameters query;                 // [nh_r D, H]
    // The rank's key|value rows [2 nkv_r D, H] through the block's attention input Use, and the
    // same parent through the context's Use.
    LinearParameters key_value, context;
    LinearParameters output;        // [H, nh_r D]
    LinearParameters gate_up, down; // [2 F_r, H], [H, F_r]
    DFlash2ConvParameters attention_conv, mlp_conv;
};

class DFlash2Parameters {
public:
    // Requires the Model to carry the DFlash2 drafter (ModelWeights::dflash2). `config` is the
    // rank's geometry (shard_dflash2_config).
    DFlash2Parameters(const Model& source, int device, const DFlash2Config& config);
    DFlash2Parameters(const DFlash2Parameters&)            = delete;
    DFlash2Parameters& operator=(const DFlash2Parameters&) = delete;

    const Model& model;
    const int device;
    LinearParameters feature_projection; // NVFP4 [H, 5H]
    Tensor context_norm, final_norm;     // BF16 [H]
    std::vector<DFlash2LayerParameters> layers;
    LinearParameters hidden_projection;              // BF16 [r, H]
    Tensor predecessor_codebook, successor_codebook; // BF16 [V, r] (ne {r, V})
};

// The drafter geometry a rank computes with at tensor-parallel width `tp` (1 or 2): the query and
// KV heads and the MLP width divided by tp.
[[nodiscard]] DFlash2Config shard_dflash2_config(const DFlash2Config& config, int tp);

} // namespace ninfer::models::glimmer::draft
