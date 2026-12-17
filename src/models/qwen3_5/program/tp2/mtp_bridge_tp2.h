#pragma once

// The two-device (tp 2) MTP bridge of the speculative prefill (mtp_bridge_tp2.cpp).

#include "core/tensor.h"
#include "models/qwen3_5/program/context.h"

#include <cstdint>
#include <span>

namespace ninfer::models::qwen3_5::execution {

// The bridge over both ranks: each rank resumes the split MTP head from its own retained copy of
// the target hidden.
void mtp_bridge_and_propose_tp2(PrefillContext& state, const Tensor& next_token,
                                const Tensor& previous_hidden, const Tensor& peer_previous_hidden,
                                std::int32_t position, std::span<const std::int32_t> rope_position,
                                bool build_proposal, const Tensor* next_embedding);

} // namespace ninfer::models::qwen3_5::execution
