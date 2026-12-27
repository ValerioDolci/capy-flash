#pragma once

#include "ninfer/ops/softmax_attention.h"
#include "ops/softmax_attention/common/causal_partition.h"

namespace ninfer::ops::detail {

// Grouped: one CTA for all the columns, two CTAs per SM. Wide: one CTA for all the columns, one per
// SM. ParallelGrouped: tiles of kTokenTile columns, each reads the K/V again. Tiled: the prefill.
enum class Int8KvFamily { Grouped, Wide, ParallelGrouped, Tiled };

struct Int8KvCausalPlan {
    static constexpr int kTokenTile     = 8;
    static constexpr int kWideTokenTile = 16;
    Int8KvFamily family;
    int query_heads, width, batch;
    CausalAttentionExecutionEnvelope envelope;
    CausalKvPartition partition;
};

// NINFER_ATTN_PV_F16ACC=1 (opt-in): the tiled prefill runs on the ping-pong kernel
// (tiled_pp_mma.cuh), which accumulates PV in FP16 per 64-key tile.
bool int8_kv_pv_half_acc_enabled();
// Overrides NINFER_ATTN_PV_F16ACC (0 or 1; -1 keeps the environment): EngineOptions::lossy_prefill
// and tests. Not thread-safe; applies to launches made afterwards.
void int8_kv_pv_half_acc_force(int pv_half_acc) noexcept;

// sms is the launching device's SM count (causal_attention_sm_count()).
Int8KvCausalPlan make_int8_kv_causal_plan(int heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope, int sms);
std::size_t int8_kv_workspace_bytes(int heads, int batch, int min_width, int max_width,
                                    CausalAttentionExecutionEnvelope envelope);

} // namespace ninfer::ops::detail
