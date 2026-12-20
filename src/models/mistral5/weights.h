#pragma once

#include "artifact/materializer.h"
#include "core/weight_view.h"
#include "ninfer/ops/linear.h"

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

// Logical parameters (tools/convert/mistral5.py writes them; the names are the artifact contract).
// <b> is the block (config.h Block), <e> the expert; H hidden, V vocabulary, Hq/Hkv/D the attention
// heads, Hg the GDP heads (dk 128, dv 64, 3 Householder steps), I/L the expert and latent widths,
// F the dense and S the shared intermediate. "@ x" names the parameter's linear Use. Under text/:
//
//   token_embedding [V,H] BF16; output_head [V,H] BF16 @ text/final_hidden (and mtp/final_hidden)
//   final_norm [H] BF16; readout [3] FP32
//   layers/<b>/attn_conn/{read,write,retain} [3] FP32; attn_norm [H] BF16
//   layers/<b>/ffn_conn/{read,write,retain} [3] FP32; ffn_norm [H] BF16 (blocks with an FFN)
//   GDP mixer:
//     layers/<b>/gdp/{query [Hg*128], key [Hg*384], value [Hg*192], gate [Hg*64], decay [Hg],
//       beta [Hg*3]} x [H] BF16 @ gdp/input: one parent, rows in that order (per rank at tp 2)
//     layers/<b>/gdp/conv [4,Hg*704] BF16: the q|k|v depthwise taps, row 3 = current token
//     layers/<b>/gdp/{A_log,dt_bias} [Hg] FP32; gdp/output_norm [Hg*64] BF16
//     layers/<b>/gdp/output [H,Hg*64] BF16 @ gdp/gated_output
//   Attention mixer (NoPE MQA with the DSA indexer):
//     layers/<b>/attention/{query [Hq*D], key [Hkv*D], value [Hkv*D]} x [H] MXFP8 @
//       attention/input: the query alone (split by head at tp 2), key|value one parent
//     layers/<b>/attention/output [H,Hq*D] MXFP8 @ attention/attended
//     layers/<b>/indexer/query_norm/{weight,bias} [H] BF16 (LayerNorm)
//     layers/<b>/indexer/query [4*128,H] MXFP8 @ indexer/query_input
//     layers/<b>/indexer/{key [128,H], head_weights [4,H]} BF16 @ indexer/key_input: one parent
//     layers/<b>/indexer/key_norm/{weight,bias} [128] BF16 (LayerNorm)
//   Latent MoE (FFN `E`):
//     layers/<b>/moe/shortcut_read [3] FP32; moe/shortcut_norm [H] BF16
//     layers/<b>/moe/router [E,H] FP32 @ moe/shortcut; moe/router_bias [E] FP32
//     layers/<b>/moe/down [L,H] BF16 @ moe/shortcut; moe/latent_norm [L] BF16;
//       moe/up [H,L] BF16 @ moe/latent
//     layers/<b>/moe/shared/up [S,H] MXFP8 @ moe/shared/input; shared/down [H,S] MXFP8 @
//       moe/shared/hidden
//     layers/<b>/moe/experts/<e>/up [I,L] MXFP4 @ moe/expert_input; experts/<e>/down [L,I] MXFP4 @
//       moe/experts/<e>/product: one bank per matrix and layer, expert e at rows [e*I, (e+1)*I)
//       of the up bank and [e*L, (e+1)*L) of the down bank
//   Dense FFN (`-`): layers/<b>/ffn/up [F,H] MXFP8 @ ffn/input; ffn/down [H,F] MXFP8 @ ffn/hidden
//
// The MTP layer (component mtp), under mtp/: embedding_norm, hidden_norm, final_norm [H] BF16;
// stem [H,2H] MXFP8 @ mtp/stem_input; layers/0/ an attention + MoE block without connections and
// without moe/shortcut_read (attn_norm, ffn_norm, attention/*, indexer/*, moe/*).

struct WeightId {
    std::size_t index                          = std::numeric_limits<std::size_t>::max();
    friend bool operator==(WeightId, WeightId) = default;

    [[nodiscard]] bool valid() const noexcept {
        return index != std::numeric_limits<std::size_t>::max();
    }
};

struct WeightUseId {
    WeightId parameter;
    std::size_t use_index = std::numeric_limits<std::size_t>::max();
};

struct WeightUse {
    std::string input;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct BoundWeight {
    std::string name;
    std::vector<std::string> source_objects;
    WeightView view;
    std::vector<WeightUse> uses;
};

struct ConnectionWeights {
    WeightId read, write, retain;
};

struct GdpWeights {
    WeightId query, key, value, gate, decay, beta; // rows of the gdp/input parent
    WeightId conv, a_log, dt_bias, output_norm, output;
};

struct IndexerWeights {
    WeightId query_norm_weight, query_norm_bias, query;
    WeightId key, head_weights; // rows of the indexer/key_weights parent
    WeightId key_norm_weight, key_norm_bias;
};

struct AttentionWeights {
    WeightId query, key, value; // query; key|value one parent
    WeightId output;
    IndexerWeights indexer;
};

struct ExpertWeights {
    WeightId up, down;
};

struct MoeWeights {
    std::optional<WeightId> shortcut_read; // absent in the MTP layer
    WeightId shortcut_norm, router, router_bias, down, latent_norm, up;
    WeightId shared_up, shared_down;
    std::vector<ExpertWeights> experts;
};

struct DenseWeights {
    WeightId up, down;
};

struct BlockWeights {
    ConnectionWeights attn_conn;
    WeightId attn_norm;
    std::optional<GdpWeights> gdp;
    std::optional<AttentionWeights> attention;
    std::optional<ConnectionWeights> ffn_conn; // blocks with an FFN
    std::optional<WeightId> ffn_norm;
    std::optional<MoeWeights> moe;
    std::optional<DenseWeights> dense;
};

struct TextWeights {
    WeightId token_embedding, output_head, final_norm, readout;
    WeightUseId output_head_use;
    std::vector<BlockWeights> blocks;
};

struct MtpWeights {
    WeightId embedding_norm, hidden_norm, final_norm, stem;
    WeightId attn_norm, ffn_norm;
    AttentionWeights attention;
    MoeWeights moe;
    WeightId token_embedding, output_head; // the Text component's
    WeightUseId output_head_use;
};

// The vision tower (component `vision`), BF16 in one host copy (HostMapped): q|k|v and gate|up are
// rows of one parent each.
struct VisionLayerWeights {
    WeightId attention_norm, query, key, value, output, ffn_norm, gate, up, down;
};

struct VisionWeights {
    WeightId patch_conv, ln_pre, pre_norm, merger, adapter_in, adapter_out;
    std::vector<VisionLayerWeights> layers;
};

struct ModelWeights {
    TextWeights text;
    std::optional<MtpWeights> mtp;       // with the mtp component and --spec mtp
    std::optional<VisionWeights> vision; // with the vision component and --vision
};

} // namespace ninfer::models::mistral5
