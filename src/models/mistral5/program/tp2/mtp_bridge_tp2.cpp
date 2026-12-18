#include "models/mistral5/program/tp2/mtp_bridge_tp2.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/round_buffers.h"
#include "ninfer/ops/scalar.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::models::mistral5::execution {

// The bridge over both ranks. The hidden axis is replicated, so each rank resumes the MTP layer
// from its own retained copy of the target hidden, and every MTP input and KV page agrees across
// the ranks exactly as in the prompt alignment.
void mtp_bridge_and_propose_tp2(PrefillContext& state, const Tensor& next_token,
                                const Tensor& previous_hidden, const Tensor& peer_previous_hidden,
                                std::int32_t position, bool build_proposal) {
    const TpExecution& tp = *state.execution.tp;
    if (!tp.mtp_complete() || !tp.mtp_kv.valid()) {
        throw std::logic_error("tensor-parallel MTP bridge requires rank 1's MTP storage");
    }
    const ExecutionContext& execution           = *tp.execution;
    const DeviceContext& rank1                  = *execution.dev[1];
    mistral5::MtpPrefillState& frame            = *state.execution.io.mtp;
    const mistral5::MtpPrefillState& peer_frame = *tp.mtp;
    state.execution.work.reset();
    tp.work->reset();
    TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                     state.text_kv, state.execution.linear_attention, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, state.execution.decoder, &tp);
    card.set_routed(state.execution.routed);
    card.set_experts(state.execution.experts);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);

    TextContext::RankTensors positions{frame.target_positions.slice(0, 0, 1),
                                       peer_frame.target_positions.slice(0, 0, 1)};
    ops::set_i32_scalar(positions[0], position, state.execution.device.stream);
    {
        const ScopedCurrentDevice scope(rank1.device);
        ops::set_i32_scalar(positions[1], position, rank1.stream);
    }
    const TextContext::RankTensors hidden{previous_hidden, peer_previous_hidden};
    const TextContext::RankTensors mtp_hidden{frame.ar_hidden, peer_frame.ar_hidden};
    Tensor logits             = state.execution.io.logits.slice(1, 0, 1);
    Tensor draft0             = frame.draft_tokens.slice(0, 0, 1);
    const auto bridge_visible = static_cast<std::uint32_t>(position + 1);
    const ops::CausalAttentionExecutionEnvelope bridge_envelope{bridge_visible, bridge_visible};
    card.mtp_forward_batch(next_token, hidden, positions, bridge_envelope, mtp_hidden,
                           build_proposal ? 0 : -1, build_proposal ? &logits : nullptr,
                           build_proposal ? &draft0 : nullptr);
    if (!build_proposal) { return; }

    if (state.mtp_proposal_extent == 0 ||
        state.mtp_proposal_extent > static_cast<std::uint32_t>(frame.draft_tokens.ne[0])) {
        throw std::logic_error("MTP bridge proposal extent is outside the configured window");
    }
    // The remaining proposal steps run as the prompt's do: each rank advances its own copy of the
    // proposal position and hidden.
    TextContext::RankTensors ar_position{frame.position.slice(0, 0, 1),
                                         peer_frame.position.slice(0, 0, 1)};
    ops::set_i32_scalar(ar_position[0], position + 1, state.execution.device.stream);
    {
        const ScopedCurrentDevice scope(rank1.device);
        ops::set_i32_scalar(ar_position[1], position + 1, rank1.stream);
    }
    for (int i = 1; i < static_cast<int>(state.mtp_proposal_extent); ++i) {
        Tensor previous_token = frame.draft_tokens.slice(0, i - 1, 1);
        Tensor next_draft     = frame.draft_tokens.slice(0, i, 1);
        const TextContext::RankTensors next_hidden{state.execution.prefill_hidden.slice(1, i, 1),
                                                   tp.prefill_hidden.slice(1, i, 1)};
        const auto visible = static_cast<std::uint32_t>(position + i + 1);
        const ops::CausalAttentionExecutionEnvelope envelope{visible, visible};
        card.mtp_forward_ar_step(previous_token, mtp_hidden, ar_position, envelope, next_hidden,
                                 logits, next_draft);
        for (std::size_t r = 0; r < 2; ++r) {
            const cudaStream_t stream = r == 0 ? state.execution.device.stream : rank1.stream;
            const ScopedCurrentDevice scope(r == 0 ? state.execution.device.device : rank1.device);
            CUDA_CHECK(::ninfer::memcpy_device_async(mtp_hidden[r].data, next_hidden[r].data,
                                                     mtp_hidden[r].bytes(), stream));
            Tensor step_position = ar_position[r];
            ops::increment_i32_scalar(step_position, stream);
        }
    }
}

} // namespace ninfer::models::mistral5::execution
