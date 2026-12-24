#include "models/mistral5/program/program_impl.h"
#include "models/mistral5/state/kv_view.h"
#include "core/device.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>

// Binding a sequence's KV address spaces and StateImage to the execution: the row scalars, the
// tensor views and the control scalars of a request.

namespace ninfer::models::mistral5::detail {

void ProgramImpl::set_device_i32(Tensor& tensor, std::int32_t value) {
    CUDA_CHECK(
        cudaMemcpyAsync(tensor.data, &value, sizeof(value), cudaMemcpyHostToDevice, device.stream));
}

void ProgramImpl::publish_kv_rows(const SequenceState& sequence) {
    if (!sequence.kv || !text_kv_addresses->active(sequence.kv->text)) {
        throw std::logic_error("sequence has no active KV execution mapping");
    }
    const std::int32_t row = text_kv_addresses->bound_row(sequence.kv->text);
    const std::int32_t backend_row =
        sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
    set_device_i32(io.text_kv_table_row, row);
    set_device_i32(io.backend_kv_table_row, backend_row);
    if (peer) {
        // Rank 1's prefill reads its own row scalars. Its execution tables are rank 0's mirrors,
        // so the row indices are the same; they are written whenever rank 0's are.
        const KVExecutionRowLease& peer_row = decoder->text_kv.execution_tables().mirror_row(
            text_kv_addresses->execution_row(sequence.kv->text).handle());
        if (peer_row.row_index() != row) {
            throw std::logic_error("tensor-parallel KV execution rows disagree across ranks");
        }
        set_peer_i32(peer->io.text_kv_table_row, row);
        if (sequence.kv->backend) {
            const mistral5::PagedKVCache* backend = backend_kv_cache();
            if (backend == nullptr ||
                backend->execution_tables()
                        .mirror_row(
                            backend_kv_addresses->execution_row(*sequence.kv->backend).handle())
                        .row_index() != backend_row) {
                throw std::logic_error(
                    "tensor-parallel backend KV execution rows disagree across ranks");
            }
        }
        set_peer_i32(peer->io.backend_kv_table_row, backend_row);
    }
}

mistral5::PagedKVCacheView ProgramImpl::text_kv_view(const SequenceState& sequence) const {
    if (!sequence.kv || !text_kv_addresses->active(sequence.kv->text)) {
        throw std::logic_error("sequence has no active KV execution mapping");
    }
    return mistral5::execution_view(decoder->text_kv,
                                    text_kv_addresses->execution_row(sequence.kv->text));
}

mistral5::PagedKVCacheView ProgramImpl::mtp_kv_view(const SequenceState& sequence) const {
    if (speculative_backend != SpeculativeBackend::Mtp) { return {}; }
    if (decoder->mtp_cache() == nullptr || !sequence.kv || !sequence.kv->backend ||
        !backend_kv_addresses->active(*sequence.kv->backend)) {
        throw std::logic_error("sequence has no active MTP KV execution mapping");
    }
    return mistral5::execution_view(*decoder->mtp_cache(),
                                    backend_kv_addresses->execution_row(*sequence.kv->backend));
}

Tensor ProgramImpl::peer_tail_hidden(const SequenceState& sequence) const {
    if (!peer_retains_hidden()) {
        throw std::logic_error("tensor-parallel rank 1 retains no target hidden");
    }
    const std::optional<std::int32_t> slot = committed_state_slot(sequence);
    // Rank 0's view is refreshed with every binding change; the same slot names rank 1's copy.
    if (!slot || sequence.tail_hidden.data == nullptr ||
        state_images->continuation_hidden_slot(*slot).data != sequence.tail_hidden.data) {
        throw std::logic_error("sequence tail hidden does not name its committed StateImage");
    }
    return peer->state_images->continuation_hidden_slot(*slot);
}

void ProgramImpl::reset_prefill_controls() {
    work.reset();
    set_device_i32(io.pos, 0);
    if (io.mtp) { set_device_i32(io.mtp->position, 0); }
}

void ProgramImpl::install_request(SequenceState& sequence, RequestControl& request,
                                  const AdmissionCandidateImpl& plan) {
    install_sampling(sequence, request, plan.sampling, plan.accepted_length_steps,
                     plan.summary.effective_output_tokens);
}

void ProgramImpl::size_elastic_kv(std::uint32_t text_tokens, std::uint32_t backend_tokens,
                                  std::uint32_t output_tokens) {
    if (!routed_experts.elastic) { return; }
    // The prompt and the first decode tokens, up to one step; what stays free holds experts.
    const std::uint32_t ahead = std::min<std::uint32_t>(
        output_tokens + round_columns,
        kActiveKvHostStepPages * static_cast<std::uint32_t>(kPagedKVPageSize));
    routed_experts.elastic->rebalance(
        std::min(capacity, text_tokens + ahead),
        backend_tokens == 0 ? 0U : std::min(capacity, backend_tokens + ahead));
}

void ProgramImpl::trim_host_kv() {
    decoder->text_kv.trim_host_backing();
    if (mistral5::PagedKVCache* mtp = decoder->mtp_cache()) { mtp->trim_host_backing(); }
}

} // namespace ninfer::models::mistral5::detail
