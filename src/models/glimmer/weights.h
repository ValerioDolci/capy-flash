#pragma once

#include "core/weight_view.h"
#include "models/glimmer/draft/config.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::glimmer {

// Logical parameters of the Text component (tools/convert/glimmer.py writes them; the names are
// the artifact contract). <L> is the layer, H the hidden size, F the FFN width, V the vocabulary
// and Vp the padded output head, nh/nkv the query/KV heads of width D. "@ x" names the
// parameter's linear Use. Under text/:
//
//   token_embedding [V,H] nvfp4_row_e4m3_g16 (row_interleaved_v1): row r is H/2 bytes of E2M1
//     codes (element 2j in the low nibble of byte j), then its H/16 E4M3 group scales; no linear
//     Use, the embedding gather reads it
//   token_embedding_global_scale [1] FP32: the rows' tensor multiplier G
//   layers/<L>/input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm [H] BF16: gain 1 + w
//   layers/<L>/attention/query [nh*D,H], key [nkv*D,H], value [nkv*D,H], gate [nh*D,H]:
//     NVFP4 @ layers/<L>/attention_input, one parent in this order with one divisor
//   layers/<L>/attention/output [H,nh*D] NVFP4 @ layers/<L>/attention_output
//   layers/<L>/ffn/gate [F,H], up [F,H]: NVFP4 @ layers/<L>/ffn_input, one parent with one divisor;
//     AllowA4 with its activation divisor
//   layers/<L>/ffn/down [H,F] NVFP4 @ layers/<L>/ffn_product, AllowA4 with its activation divisor
//   final_norm [H] BF16: a scale without offset
//   output_head [Vp,H] NVFP4 @ text/final_hidden: rows V..Vp-1 are padding (codes and scales 0)
//
// The DFlash2 drafter (component dflash2, draft/config.h DFlash2Config; <i> its layer, nh/nkv its
// query/KV heads of width D, F its MLP width, G = H / 16 convolution groups, r the selector rank),
// NVFP4 projections with 16-bit activations except the convolution kernel projections and the
// selector's hidden projection (BF16). Under dflash2/:
//
//   feature_projection [H, 5H] @ target_features; context_norm [H]; final_norm [H]
//   layers/<i>/input_norm [H], post_attention_norm [H]
//   layers/<i>/attention/query [nh*D,H] @ attention/input, a parent of its own
//   layers/<i>/attention/key, value [nkv*D,H]: one parent @ attention/input and @ dflash2/context
//     (the context's keys and values)
//   layers/<i>/attention/query_norm [D], key_norm [D]; attention/output [H,nh*D] @ output_input
//   layers/<i>/mlp/gate [F,H], up [F,H]: one parent @ mlp/input; mlp/down [H,F] @ mlp/product
//   layers/<i>/{attention_conv,mlp_conv}/base_kernel [2,2,H] (side, tap, channel) and
//     kernel_projection [4G,H] @ <branch>/input: rows (side * 2 + tap) * G + group
//   candidate_selector/hidden_projection [r,H] @ final_hidden; candidate_selector/
//     predecessor_codebook, successor_codebook [V,r]

// The image tower (component vision, VisionConfig; <i> its layer, Hv its width, Fv its MLP width, P
// the projector's), BF16 as the checkpoint stores it. Under vision/:
//
//   patch_embedding [Hv, 1176] @ patch_input (frame, channel, row, column); position_embedding
//     [32 * 32, Hv], row-major over (row, column); pre_norm_weight, pre_norm_bias [Hv]
//   layers/<i>/norm1_weight, norm1_bias, norm2_weight, norm2_bias [Hv]
//   layers/<i>/attention/query, key, value [Hv,Hv]: one parent @ attention_input, and their _bias
//     [Hv] another; attention/output [Hv,Hv] @ attention_output, output_bias [Hv]
//   layers/<i>/mlp/fc1 [Fv,Hv] @ mlp_input, fc1_bias [Fv]; mlp/fc2 [Hv,Fv] @ mlp_activation,
//     fc2_bias [Hv]
//   post_norm_weight, post_norm_bias [Hv]; adapter/fc1 [P, 4 Hv] @ adapter/input, whose columns are
//     the 2x2 block's patches in raster order, k * Hv + d; adapter/fc2 [P,P] @ adapter/activation;
//     projection [H,P] @ adapter/output

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;
};

struct WeightUseId {
    WeightId parameter;
    std::size_t use_index = std::numeric_limits<std::size_t>::max();
};

struct WeightUse {
    std::string input;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    std::optional<float> activation_input_divisor;
};

struct BoundWeight {
    std::string name;
    std::vector<std::string> source_objects;
    WeightView view;
    std::vector<WeightUse> uses;
};

struct AttentionWeights {
    WeightId query, key, value, gate, output;
};

struct FfnWeights {
    WeightId gate, up, down;
};

struct LayerWeights {
    WeightId input_norm, post_attention_norm, pre_ffn_norm, post_ffn_norm;
    AttentionWeights attention;
    FfnWeights ffn;
};

struct TextWeights {
    WeightId token_embedding, token_embedding_global_scale;
    std::vector<LayerWeights> layers;
    WeightId final_norm, output_head;
    WeightUseId output_head_use;
};

struct DFlash2ConvWeights {
    WeightId base_kernel, kernel_projection;
};

struct DFlash2LayerWeights {
    WeightId input_norm, post_attention_norm;
    WeightId query, key, value, query_norm, key_norm, output;
    // The key and value rows' Uses: the block's attention input and the context.
    WeightUseId key_input, value_input, key_context, value_context;
    WeightId gate, up, down;
    DFlash2ConvWeights attention_conv, mlp_conv;
};

// The drafter's parameters and the config they were bound with.
struct DFlash2Weights {
    draft::DFlash2Config config;
    WeightId feature_projection, context_norm, final_norm;
    std::vector<DFlash2LayerWeights> layers;
    WeightId hidden_projection, predecessor_codebook, successor_codebook;
};

struct VisionLayerWeights {
    WeightId norm1_weight, norm1_bias;
    WeightId query, key, value, query_bias, key_bias, value_bias;
    WeightId output, output_bias;
    WeightId norm2_weight, norm2_bias;
    WeightId fc1, fc1_bias, fc2, fc2_bias;
};

struct VisionWeights {
    WeightId patch_embedding, position_embedding, pre_norm_weight, pre_norm_bias;
    std::vector<VisionLayerWeights> layers;
    WeightId post_norm_weight, post_norm_bias;
    WeightId adapter_fc1, adapter_fc2, projection;
};

struct ModelWeights {
    TextWeights text;
    std::optional<VisionWeights> vision; // with options.vision
    // With LoadOptions::dflash2() on an artifact with the dflash2 component.
    std::optional<DFlash2Weights> dflash2;
};

} // namespace ninfer::models::glimmer
