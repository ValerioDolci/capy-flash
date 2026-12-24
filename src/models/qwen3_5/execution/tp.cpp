#include "models/qwen3_5/execution/tp.h"

#include "core/device_scope.h"
#include "models/qwen3_5/execution/tp2/linear_split.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/tp2/argmax.h"
#include "ninfer/ops/tp2/concat_rows.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {
namespace {

std::uint32_t divide(std::uint32_t extent, int width, const char* label) {
    const auto divisor = static_cast<std::uint32_t>(width);
    if (extent == 0 || extent % divisor != 0) {
        throw std::invalid_argument(std::string("tensor-parallel Text config: ") + label +
                                    " is not divisible by the tensor-parallel width");
    }
    return extent / divisor;
}

} // namespace

TextConfig shard_text_config(const TextConfig& config, int width) {
    if (width != 1 && width != kTensorParallelWidth) {
        throw std::invalid_argument("tensor-parallel Text config: width must be 1 or 2");
    }
    TextConfig out = config;
    if (width == 1) { return out; }
    if (config.qwen4()) {
        // Routed experts are partitioned by expert ID and the shared expert is held whole by one
        // rank per block (load/sharding.h), so the MoE geometry is unchanged on each rank; a dense
        // FFN splits its intermediate rows like the Qwen3.5 dense block's. The QSA indexer and the
        // PLE are replicated.
        if (const auto* dense = std::get_if<DenseConfig>(&out.ffn)) {
            out.ffn = DenseConfig{divide(dense->intermediate_size, width, "intermediate_size")};
        }
    } else {
        const auto& dense = std::get<DenseConfig>(out.ffn);
        out.ffn = DenseConfig{divide(dense.intermediate_size, width, "intermediate_size")};
    }
    out.vocab_size = divide(out.vocab_size, width, "vocab_size");
    if (out.attention) {
        out.attention->num_attention_heads =
            divide(out.attention->num_attention_heads, width, "num_attention_heads");
        out.attention->num_key_value_heads =
            divide(out.attention->num_key_value_heads, width, "num_key_value_heads");
    }
    if (out.gdn) {
        out.gdn->linear_num_key_heads =
            divide(out.gdn->linear_num_key_heads, width, "linear_num_key_heads");
        out.gdn->linear_num_value_heads =
            divide(out.gdn->linear_num_value_heads, width, "linear_num_value_heads");
    }
    return out;
}

namespace {

// host_exchange_capacity's terms: the one-call bytes of the widest prompt chunk, round and logits,
// and the plain residual's lane bytes (which scale with the prompt chunk).
struct HostExchangeTerms {
    std::size_t prompt = 0, round = 0, logits = 0;
    std::array<std::size_t, ops::HostExchange::kSumLanes> lanes{};
};

HostExchangeTerms host_exchange_terms(const TextConfig& config, std::uint32_t prompt_columns,
                                      std::uint32_t round_columns, std::uint32_t logit_columns,
                                      std::int32_t peer_head_rows) {
    const auto hidden = static_cast<std::size_t>(config.hidden_size);
    HostExchangeTerms terms;
    terms.prompt = hidden * prompt_columns * sizeof(std::uint16_t);
    terms.round = hidden * round_columns * (config.qwen4() ? sizeof(float) : sizeof(std::uint16_t));
    terms.logits = static_cast<std::size_t>(peer_head_rows) * logit_columns * sizeof(std::uint16_t);
    if (!config.hyper_connection) {
        const auto lanes = prefill_lane_columns(static_cast<std::int32_t>(prompt_columns));
        for (std::size_t lane = 0; lane < lanes.size(); ++lane) {
            terms.lanes[lane] =
                hidden * static_cast<std::size_t>(lanes[lane]) * sizeof(std::uint16_t);
        }
    }
    return terms;
}

} // namespace

ops::HostExchange::Capacity host_exchange_capacity(const TextConfig& config,
                                                   std::uint32_t prompt_columns,
                                                   std::uint32_t round_columns,
                                                   std::uint32_t logit_columns,
                                                   std::int32_t peer_head_rows) {
    const HostExchangeTerms terms =
        host_exchange_terms(config, prompt_columns, round_columns, logit_columns, peer_head_rows);
    ops::HostExchange::Capacity capacity;
    capacity.call_bytes = std::max({terms.prompt, terms.round, terms.logits});
    capacity.lane_bytes = terms.lanes;
    return capacity;
}

HostExchangeBound host_exchange_bound(const TextConfig& config, std::uint32_t prompt_columns,
                                      std::uint32_t round_columns, std::uint32_t logit_columns,
                                      std::int32_t peer_head_rows) {
    const HostExchangeTerms terms =
        host_exchange_terms(config, prompt_columns, round_columns, logit_columns, peer_head_rows);
    std::size_t prompt = terms.prompt;
    for (const std::size_t lane : terms.lanes) { prompt += lane; }
    if (terms.logits > prompt && terms.logits >= terms.round) { return HostExchangeBound::Logits; }
    return terms.round > prompt ? HostExchangeBound::Round : HostExchangeBound::PromptChunk;
}

std::size_t output_head_split_workspace_bytes(const LinearParameters& shard, std::int32_t first,
                                              std::int32_t last) {
    return ops::linear_workspace_capacity_bytes(shard.weight.qtype, shard.weight.n, shard.weight.k,
                                                shard.policy, first, last);
}

void output_logits_split_rank0(const std::array<Tensor, 2>& hidden,
                               const std::array<const LinearParameters*, 2>& head,
                               const std::array<Tensor, 2>& partial, const Tensor& logits,
                               const Tensor& staging,
                               const std::array<WorkspaceArena*, 2>& workspace,
                               const ExecutionContext& execution, const ops::PeerEvents& events) {
    project_column_parallel(hidden, head, partial, workspace, execution);
    Tensor gathered = logits;
    ops::concat_rows_rank0(partial, staging, gathered, execution, events);
}

void proposal_argmax_split(const std::array<Tensor, 2>& hidden,
                           const std::array<const LinearParameters*, 2>& head,
                           const std::array<Tensor, 2>& partial, const std::array<Tensor, 2>& local,
                           const std::array<Tensor, 2>& candidates,
                           const std::array<Tensor, 2>& staging, const Tensor& tokens,
                           const std::array<WorkspaceArena*, 2>& workspace,
                           const ExecutionContext& execution, const ops::PeerEvents& events) {
    const std::int32_t rows = partial[0].ne[0];
    if (partial[1].ne[0] != rows || head[0] == nullptr || head[1] == nullptr ||
        head[0]->weight.n != rows || head[1]->weight.n != rows) {
        throw std::invalid_argument(
            "tensor-parallel proposal argmax: the ranks' head blocks differ");
    }
    if (!events.live()) {
        throw std::invalid_argument("tensor-parallel proposal argmax: dead events");
    }
    project_column_parallel(hidden, head, partial, workspace, execution);
    {
        const ScopedCurrentDevice restore;
        for (int rank = 0; rank < kTensorParallelWidth; ++rank) {
            const auto r               = static_cast<std::size_t>(rank);
            const DeviceContext& owner = *execution.dev[r];
            ScopedCurrentDevice::select(owner.device);
            Tensor argmax = local[r];
            ops::argmax(partial[r], argmax, rows, owner.stream);
            Tensor packed = candidates[r];
            ops::argmax_split_pack(partial[r], argmax, rank, packed, owner.stream);
        }
    }
    // The ranks' candidates occupy disjoint digits, so the summing exchange is their exact union.
    ops::allreduce_sum(candidates, staging, execution, events);
    const ScopedCurrentDevice rank0(execution.dev[0]->device);
    Tensor selected = tokens;
    ops::argmax_split_select(candidates[0], rows, selected, execution.dev[0]->stream);
}

OrdinaryPeerFrame ordinary_peer_frame(const qwen3_5::OrdinaryDecodeState& frame) {
    return {frame.tokens,
            frame.cache_positions,
            frame.rope_positions,
            frame.text_kv_table_rows,
            frame.state_source_slots,
            frame.state_destination_slots};
}

} // namespace ninfer::models::qwen3_5::execution
