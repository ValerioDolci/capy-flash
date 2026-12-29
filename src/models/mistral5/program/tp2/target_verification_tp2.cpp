// Two-device (tp 2) overload of target_verify_accept() (declared in program/context.h).

#include "core/device.h"
#include "core/device_scope.h"
#include "models/mistral5/program/context.h"
#include "models/mistral5/program/program_impl.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/speculative_round.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace ninfer::models::mistral5::execution {

void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          TargetVerifyFrameView peer, Tensor& peer_continuation_hidden_store,
                          ops::CausalAttentionExecutionEnvelope envelope) {
    if (execution.tp == nullptr) {
        throw std::logic_error("tensor-parallel target verify requires rank 1");
    }
    if (frame.replay_records == nullptr || peer.replay_records == nullptr) {
        throw std::logic_error("speculative target verify has no ReplaySSM record storage");
    }
    // Proposals, the gathered logits and acceptance are rank 0's alone.
    if (peer.proposal_q.data != nullptr) {
        throw std::logic_error("tensor-parallel target verify accepts on rank 0 only");
    }
    card.set_gdn_state_action(GdnStateAction::RecordForReplay, frame.replay_records);
    const TextContext::RankTensors hidden{frame.target_hidden, peer.target_hidden};
    card.target_verify_batch({frame.ids, peer.ids}, {frame.cache_positions, peer.cache_positions},
                             {frame.valid_columns, peer.valid_columns},
                             {frame.kv_table_rows, peer.kv_table_rows},
                             {frame.state_source_slots, peer.state_source_slots}, envelope, hidden,
                             frame.target_logits, frame.target_tokens);
    accept_verified_drafts(execution, continuation_hidden_store, frame);

    // Rank 1 reads the results across devices once rank 0's acceptance is complete, all in one
    // copy: each costs a round of the drivers' staging, whatever its size. The copy is a pull on
    // rank 1's stream over unified addressing, as the collectives' transfers.
    const DeviceContext& rank1    = *execution.tp->execution->dev[1];
    const ops::PeerEvents& events = *execution.tp->events;
    CUDA_CHECK(cudaEventRecord(events.inputs_ready(0), execution.device.stream));
    const ScopedCurrentDevice scope(rank1.device);
    CUDA_CHECK(cudaStreamWaitEvent(rank1.stream, events.inputs_ready(0), 0));
    CUDA_CHECK(::ninfer::memcpy_device_async(peer.acceptance.data, frame.acceptance.data,
                                             frame.acceptance.bytes, rank1.stream));
    ops::speculative_select_accepted_hidden(peer.target_hidden, peer.accepted_drafts,
                                            peer.selected_hidden, rank1.stream);
    ops::scatter(peer.selected_hidden, peer.state_destination_slots, peer_continuation_hidden_store,
                 rank1.stream);
}

} // namespace ninfer::models::mistral5::execution
