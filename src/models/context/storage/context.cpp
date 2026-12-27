#include "models/context/context_store.h"
#include "models/context/planning/context_work.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

namespace ninfer::models::context {

bool ContextStore::valid_sequence(SequenceHandle handle) const noexcept {
    if (ContractAccess::owner(handle) != this) { return false; }
    const std::uint32_t lane = ContractAccess::lane(handle).value;
    if (lane >= max_concurrency || ContractAccess::epoch(handle) != lane_epochs[lane]) {
        return false;
    }
    if (active_continuations[lane] >= continuation_capacity ||
        continuation_slots[active_continuations[lane]].role != ContinuationSlotRole::Active) {
        return false;
    }
    const Lifecycle lifecycle = requests[lane].lifecycle;
    return lifecycle == Lifecycle::Prefilling || lifecycle == Lifecycle::Active ||
           lifecycle == Lifecycle::Pending || lifecycle == Lifecycle::Finishable;
}

bool ContextStore::valid_continuation(const ContinuationHandle& handle) const noexcept {
    if (ContractAccess::owner(handle) != this) { return false; }
    const std::uint32_t index = ContractAccess::index(handle);
    return index < continuation_capacity &&
           ContractAccess::epoch(handle) == continuation_slots[index].generation &&
           continuation_slots[index].role == ContinuationSlotRole::Catalogued;
}

bool ContextStore::valid_shared_prefix(const SharedPrefixHandle& handle) const noexcept {
    if (ContractAccess::owner(handle) != this) { return false; }
    const std::uint32_t index = ContractAccess::index(handle);
    return index < shared_prefix_capacity &&
           ContractAccess::epoch(handle) == shared_prefix_slots[index].generation &&
           shared_prefix_slots[index].role == SharedPrefixSlotRole::Catalogued;
}

bool ContextStore::valid_capture_offer(const CaptureOffer& offer) const noexcept {
    if (ContractAccess::owner(offer) != this) { return false; }
    const std::uint32_t lane = ContractAccess::lane(offer).value;
    if (lane >= max_concurrency || ContractAccess::epoch(offer) != lane_epochs[lane] ||
        (requests[lane].lifecycle != Lifecycle::Prefilling &&
         requests[lane].lifecycle != Lifecycle::Active) ||
        !requests[lane].prefill) {
        return false;
    }
    const RequestControl::Prefill& prefill = *requests[lane].prefill;
    return prefill.pending_capture_offer != 0 &&
           prefill.pending_capture_offer == ContractAccess::id(offer) &&
           prefill.next_capture < prefill.capture_groups.size() &&
           prefill.cursor == prefill.capture_groups[prefill.next_capture].frontier;
}

bool ContextStore::materialization_pins(std::uint32_t index,
                                        std::uint64_t generation) const noexcept {
    const MaterializationTransaction* transaction_ptr =
        std::get_if<MaterializationTransaction>(&context_transaction_);
    if (transaction_ptr == nullptr) { return false; }
    const MaterializationTransaction& transaction = *transaction_ptr;
    if (transaction.has_source && transaction.source_index == index &&
        transaction.source_generation == generation) {
        return true;
    }
    for (std::size_t victim = 0; victim < transaction.victim_count; ++victim) {
        if (!transaction.victim_released[victim] && transaction.victim_indices[victim] == index &&
            transaction.victim_generations[victim] == generation) {
            return true;
        }
    }
    return false;
}

bool ContextStore::valid_pending(const PendingBatch& pending) const noexcept {
    if (ContractAccess::owner(pending) != this || !pending_transaction_ ||
        ContractAccess::transaction(pending) != pending_transaction_->id) {
        return false;
    }
    const auto rows = ContractAccess::rows(pending);
    if (rows.size() != pending_transaction_->size) { return false; }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (!valid_sequence(rows[row]) ||
            ContractAccess::lane(rows[row]).value != pending_transaction_->lanes[row] ||
            ContractAccess::epoch(rows[row]) != pending_transaction_->epochs[row] ||
            requests[pending_transaction_->lanes[row]].lifecycle != Lifecycle::Pending) {
            return false;
        }
    }
    return true;
}

void ContextStore::invalidate_lane(std::uint32_t lane) noexcept {
    if (lane >= max_concurrency) { return; }
    ++lane_epochs[lane];
    if (lane_epochs[lane] == 0) { ++lane_epochs[lane]; }
}

SequenceState& ContextStore::active_sequence(std::uint32_t lane) {
    if (lane >= max_concurrency) { throw std::out_of_range("active lane is out of range"); }
    const std::uint32_t index = active_continuations[lane];
    if (index >= continuation_capacity ||
        continuation_slots[index].role != ContinuationSlotRole::Active) {
        throw std::logic_error("active lane has no continuation binding");
    }
    return continuation_states[index];
}

const SequenceState& ContextStore::active_sequence(std::uint32_t lane) const {
    if (lane >= max_concurrency) { throw std::out_of_range("active lane is out of range"); }
    const std::uint32_t index = active_continuations[lane];
    if (index >= continuation_capacity ||
        continuation_slots[index].role != ContinuationSlotRole::Active) {
        throw std::logic_error("active lane has no continuation binding");
    }
    return continuation_states[index];
}

std::optional<std::uint32_t> ContextStore::allocate_continuation_slot() noexcept {
    for (std::uint32_t index = 0; index < continuation_capacity; ++index) {
        if (continuation_slots[index].role == ContinuationSlotRole::Free) {
            continuation_slots[index].role = ContinuationSlotRole::Active;
            return index;
        }
    }
    return std::nullopt;
}

bool ContextStore::can_release_continuation_slot_strict(std::uint32_t index) const {
    if (index >= continuation_capacity || !state_store || !text_kv_addresses || !text_kv_pages ||
        continuation_slots[index].role != ContinuationSlotRole::Catalogued) {
        return false;
    }
    const SequenceState& sequence = continuation_states[index];
    if (sequence.state.fork_pending || !sequence.shared_prefix_references.empty() || !sequence.kv ||
        !text_kv_addresses->can_release(sequence.kv->text)) {
        return false;
    }
    if (sequence.kv->backend) {
        if (!backend_kv_addresses || !backend_kv_pages ||
            !backend_kv_addresses->can_release(*sequence.kv->backend)) {
            return false;
        }
    }

    const auto validate_state = [&](StateImageHandle handle, bool release_object) {
        if (!state_store->valid(handle)) { return false; }
        const std::uint32_t owned = owned_checkpoint_references(sequence, handle);
        const std::uint32_t total = state_store->checkpoint_references(handle);
        if (owned > total ||
            (owned != 0 && state_store->role(handle) != StateImageRole::CheckpointImmutable)) {
            return false;
        }
        return !release_object || total != owned ||
               state_store->can_release_after_checkpoint_references(handle, owned);
    };
    const auto repeated_before_anchor = [&](std::size_t anchor_index, StateImageHandle handle) {
        if (handle == sequence.state.read || handle == sequence.state.write ||
            (sequence.rewrite_state && handle == *sequence.rewrite_state)) {
            return true;
        }
        for (std::size_t prior = 0; prior < anchor_index; ++prior) {
            if (sequence.long_anchors[prior].state == handle) { return true; }
        }
        return false;
    };

    if (sequence.endpoint_valid) {
        if (!validate_state(sequence.state.read, !sequence.state.read_has_external_owner() ||
                                                     sequence.state.read == sequence.state.write)) {
            return false;
        }
        if (sequence.state.write != sequence.state.read &&
            !validate_state(sequence.state.write, true)) {
            return false;
        }
    } else if (state_store->valid(sequence.state.read) ||
               state_store->valid(sequence.state.write) || sequence.state.borrows_read()) {
        return false;
    }
    if (sequence.rewrite_state && *sequence.rewrite_state != sequence.state.read &&
        *sequence.rewrite_state != sequence.state.write &&
        !validate_state(*sequence.rewrite_state, true)) {
        return false;
    }
    for (std::size_t anchor = 0; anchor < sequence.long_anchors.size(); ++anchor) {
        const StateImageHandle handle = sequence.long_anchors[anchor].state;
        if (!repeated_before_anchor(anchor, handle) && !validate_state(handle, true)) {
            return false;
        }
    }
    if (sequence.reserved_state) {
        const StateImageHandle handle = *sequence.reserved_state;
        bool repeated = handle == sequence.state.read || handle == sequence.state.write ||
                        (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            repeated = repeated || anchor.state == handle;
        }
        if (!repeated && !validate_state(handle, true)) { return false; }
    }
    return true;
}

void ContextStore::release_continuation_slot_strict(std::uint32_t index) noexcept {
    try {
        if (!can_release_continuation_slot_strict(index)) { std::terminate(); }
    } catch (...) { std::terminate(); }
    SequenceState& sequence = continuation_states[index];
    release_sequence_kv_strict(sequence);
    release_sequence_state_strict(sequence);
    retire_continuation_slot(index);
}

void ContextStore::release_continuation_slot_best_effort(std::uint32_t index) noexcept {
    if (index >= continuation_capacity ||
        continuation_slots[index].role == ContinuationSlotRole::Free) {
        return;
    }
    SequenceState& sequence = continuation_states[index];
    release_active_shared_references(sequence);
    release_sequence_kv(sequence);
    release_sequence_state(sequence);
    retire_continuation_slot(index);
}

void ContextStore::retire_continuation_slot(std::uint32_t index) noexcept {
    if (index >= continuation_capacity) { std::terminate(); }
    SequenceState& sequence     = continuation_states[index];
    sequence.execution_frontier = 0;
    sequence.ledger_frontier    = 0;
    sequence.ledger.clear();
    sequence.prefix_identity.clear();
    sequence.prefix_digests.clear();
    sequence.rope_delta              = 0;
    sequence.text_kv_valid           = 0;
    sequence.mtp_kv_valid            = 0;
    sequence.dflash_context_frontier = 0;
    sequence.mtp_draft_count         = 0;
    sequence.tail_hidden_valid       = false;
    sequence.endpoint_valid          = false;
    sequence.rewrite_checkpoint      = {};
    sequence.rebuild_work            = {};
    sequence.rebuild_tail_begin      = 0;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] == index) {
            active_continuations[lane] = continuation_capacity;
        }
    }
    ContinuationSlot& slot = continuation_slots[index];
    slot.role              = ContinuationSlotRole::Free;
    if (++slot.generation == 0) { ++slot.generation; }
}

PhysicalResources
ContextStore::sequence_exclusive_state_resources(const SequenceState& sequence) const {
    if (!state_store) {
        throw std::logic_error("sequence StateImage resources have no physical store");
    }
    PhysicalResources out;
    std::array<StateImageHandle, 4> states{};
    std::uint32_t state_count = 0;
    const auto add_state      = [&](StateImageHandle handle) {
        if (!state_store->valid(handle)) {
            throw std::logic_error("sequence owner has a stale StateImage");
        }
        if (!state_exclusive_to_sequence(sequence, handle)) { return; }
        for (std::uint32_t index = 0; index < state_count; ++index) {
            if (states[index] == handle) { return; }
        }
        states[state_count++]                 = handle;
        const StateReplicaResidency residency = state_store->residency(handle);
        if (residency == StateReplicaResidency::DeviceOnly ||
            residency == StateReplicaResidency::Both) {
            ++out.device.state_slots;
        }
        if (residency == StateReplicaResidency::HostOnly ||
            residency == StateReplicaResidency::Both) {
            ++out.host.state_slots;
        }
    };
    const bool has_read_state  = sequence.state.read.valid();
    const bool has_write_state = sequence.state.write.valid();
    if (has_read_state != has_write_state) {
        throw std::logic_error("sequence owner has a partial primary StateImage pair");
    }
    if (sequence.state.borrows_read() &&
        (!sequence.state.fork_pending || sequence.state.read == sequence.state.write)) {
        throw std::logic_error("sequence has an invalid borrowed StateImage source");
    }
    if (has_read_state) {
        if (!sequence.state.borrows_read() || sequence.state.read == sequence.state.write) {
            add_state(sequence.state.read);
        }
        add_state(sequence.state.write);
    }
    if (sequence.rewrite_state) { add_state(*sequence.rewrite_state); }
    if (sequence.reserved_state) { add_state(*sequence.reserved_state); }
    for (std::size_t anchor_index = 0; anchor_index < sequence.long_anchors.size();
         ++anchor_index) {
        const StateImageHandle handle = sequence.long_anchors[anchor_index].state;
        if (!state_store->valid(handle)) {
            throw std::logic_error("sequence owner has a stale long-anchor StateImage");
        }
        if (!state_exclusive_to_sequence(sequence, handle)) { continue; }
        bool seen = false;
        for (std::uint32_t index = 0; index < std::min<std::uint32_t>(state_count, states.size());
             ++index) {
            if (states[index] == handle) { seen = true; }
        }
        for (std::size_t prior = 0; !seen && prior < anchor_index; ++prior) {
            if (sequence.long_anchors[prior].state == handle) { seen = true; }
        }
        if (seen) { continue; }
        const StateReplicaResidency residency = state_store->residency(handle);
        if (residency == StateReplicaResidency::DeviceOnly ||
            residency == StateReplicaResidency::Both) {
            ++out.device.state_slots;
        }
        if (residency == StateReplicaResidency::HostOnly ||
            residency == StateReplicaResidency::Both) {
            ++out.host.state_slots;
        }
    }
    return out;
}

PhysicalResources ContextStore::owner_exclusive_resources(const SequenceState& sequence) const {
    if (!state_store || !text_kv_addresses || !text_kv_pages) {
        throw std::logic_error("sequence owner resources have no physical stores");
    }
    PhysicalResources out = sequence_exclusive_state_resources(sequence);

    {
        if (!sequence.kv) { throw std::logic_error("sequence owner has no KV address bundle"); }
        const auto add_kv = [&](const KVAddressSpaceStore& addresses,
                                const LogicalKVPageStore& pages, KVAddressSpaceHandle address,
                                std::uint32_t& device_pages) {
            if (!addresses.valid(address)) { throw std::logic_error("stale KV address space"); }
            for (std::uint32_t page = 0; page < addresses.mapped_pages(address); ++page) {
                const LogicalKVPageHandle logical = addresses.logical_page(address, page);
                // A shared logical page contributes to aggregate occupancy once. Releasing this
                // address cannot free either replica while another address still references it,
                // so it is not part of this owner's exact transition effect.
                if (pages.address_references(logical) > 1) { continue; }
                if (pages.device_resident(logical)) { ++device_pages; }
                if (pages.host_resident(logical)) {
                    if (!host_kv_extents) {
                        throw std::logic_error("missing Host KV extent store");
                    }
                    const HostKVPageReplica& replica = pages.host_replica(logical);
                    const std::size_t stride =
                        host_kv_extents->view(replica.extent).layout().page_stride;
                    if (stride > std::numeric_limits<std::size_t>::max() - out.host.kv_bytes) {
                        throw std::overflow_error("resident Host KV byte count overflow");
                    }
                    out.host.kv_bytes += stride;
                }
            }
            if (addresses.active(address)) {
                const std::uint32_t mapped      = addresses.mapped_pages(address);
                const std::uint32_t entitlement = addresses.entitlement(address);
                if (entitlement < mapped ||
                    entitlement - mapped >
                        std::numeric_limits<std::uint32_t>::max() - device_pages) {
                    throw std::logic_error("owner active KV entitlement is inconsistent");
                }
                device_pages += entitlement - mapped;
            }
        };
        add_kv(*text_kv_addresses, *text_kv_pages, sequence.kv->text, out.device.main_kv_pages);
        if (sequence.kv->backend) {
            if (!backend_kv_addresses || !backend_kv_pages) {
                throw std::logic_error("missing Backend KV stores");
            }
            add_kv(*backend_kv_addresses, *backend_kv_pages, *sequence.kv->backend,
                   out.device.backend_kv_pages);
        }
    }
    return out;
}

void ContextStore::adopt_unshared_active_kv() noexcept {
    if (has_context_transaction()) { return; }
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (active_continuations[lane] >= continuation_capacity ||
            requests[lane].lifecycle == Lifecycle::Empty) {
            continue;
        }
        try {
            const SequenceState& sequence = active_sequence(lane);
            if (!sequence.kv) { continue; }
            const PhysicalResources exclusive = owner_exclusive_resources(sequence);
            PhysicalResources& active         = requests[lane].active_resources;
            // Only ownership moves: the pages are allocated already and stay where they are.
            active.device.main_kv_pages =
                std::max(active.device.main_kv_pages, exclusive.device.main_kv_pages);
            active.device.backend_kv_pages =
                std::max(active.device.backend_kv_pages, exclusive.device.backend_kv_pages);
            active.host.kv_bytes = std::max(active.host.kv_bytes, exclusive.host.kv_bytes);
        } catch (...) {}
    }
}

PhysicalResources ContextStore::owner_exclusive_resources(const SharedPrefixState& shared) const {
    if (!state_store || !text_kv_addresses || !text_kv_pages) {
        throw std::logic_error("shared owner resources have no physical stores");
    }
    PhysicalResources out;
    {
        if (!shared.kv || !shared.identity || !state_store->valid(shared.state)) {
            throw std::logic_error("shared prefix has incomplete resident physical state");
        }
        if (state_store->checkpoint_references(shared.state) == 0) {
            throw std::logic_error("shared prefix StateImage has no checkpoint reference");
        }
        const StateReplicaResidency residency = state_store->residency(shared.state);
        if (state_store->checkpoint_references(shared.state) == 1) {
            if (residency == StateReplicaResidency::DeviceOnly ||
                residency == StateReplicaResidency::Both) {
                ++out.device.state_slots;
            }
            if (residency == StateReplicaResidency::HostOnly ||
                residency == StateReplicaResidency::Both) {
                ++out.host.state_slots;
            }
        }
        const auto add_kv = [&](const KVAddressSpaceStore& addresses,
                                const LogicalKVPageStore& pages, KVAddressSpaceHandle address,
                                std::uint32_t& device_pages) {
            if (!addresses.valid(address)) { throw std::logic_error("stale shared KV address"); }
            for (std::uint32_t page = 0; page < addresses.mapped_pages(address); ++page) {
                const LogicalKVPageHandle logical = addresses.logical_page(address, page);
                if (pages.address_references(logical) != 1) { continue; }
                if (pages.device_resident(logical)) { ++device_pages; }
                if (pages.host_resident(logical)) {
                    if (!host_kv_extents) {
                        throw std::logic_error("missing Host KV extent store");
                    }
                    const HostKVPageReplica& replica = pages.host_replica(logical);
                    const std::size_t stride =
                        host_kv_extents->view(replica.extent).layout().page_stride;
                    if (stride > std::numeric_limits<std::size_t>::max() - out.host.kv_bytes) {
                        throw std::overflow_error("shared Host KV byte count overflow");
                    }
                    out.host.kv_bytes += stride;
                }
            }
        };
        add_kv(*text_kv_addresses, *text_kv_pages, shared.kv->text, out.device.main_kv_pages);
        if (shared.kv->backend) {
            if (!backend_kv_addresses || !backend_kv_pages) {
                throw std::logic_error("missing shared Backend KV stores");
            }
            add_kv(*backend_kv_addresses, *backend_kv_pages, *shared.kv->backend,
                   out.device.backend_kv_pages);
        }
    }
    return out;
}

PhysicalResources ContextStore::physical_occupancy() const noexcept {
    PhysicalResources out;
    for (const RequestControl& request : requests) {
        if (request.lifecycle != Lifecycle::Empty) { ++out.device.active_lanes; }
    }
    if (state_store) {
        out.device.state_slots = state_store->device_occupied();
        out.host.state_slots   = state_store->host_occupied();
    }
    if (text_kv_pages) {
        const DeviceKVPagePool& pool = text_kv_pages->physical_pool();
        out.device.main_kv_pages     = pool.allocated_pages() + pool.reserved_pages();
    }
    if (backend_kv_pages) {
        const DeviceKVPagePool& pool = backend_kv_pages->physical_pool();
        out.device.backend_kv_pages  = pool.allocated_pages() + pool.reserved_pages();
    }
    if (host_kv_arena) { out.host.kv_bytes = host_kv_arena->occupied_bytes(); }
    return out;
}

PhysicalResources
ContextStore::materialization_deficit(const ResourceCandidateState& admission) const {
    // Pressure is relative to this candidate's real peak. Treating every dimension as scarce
    // would forbid Device-to-Host demotion even when Host capacity is available.
    const PhysicalResources required =
        checked_resource_sum(physical_occupancy(), admission.demand.physical_peak_additional);
    return positive_resource_difference(required, admission_capacity());
}

PhysicalResources
ContextStore::guided_materialization_deficit(const ResourceCandidateState& admission,
                                             const PhysicalDelta& pressure) const {
    // Pressure acts on the candidate's complete peak, not on its already-clamped deficit.  Applying
    // a demotion directly to a zero Host deficit would otherwise manufacture Host pressure even
    // when the arena has ample slack and steer the heuristic toward unnecessary destruction.
    const PhysicalResources projected_peak = positive_resource_difference(
        checked_resource_sum(admission.demand.physical_peak_additional, pressure.added),
        pressure.removed);
    const PhysicalResources required = checked_resource_sum(physical_occupancy(), projected_peak);
    return positive_resource_difference(required, admission_capacity());
}

bool ContextStore::physical_peak_fits(PhysicalResources peak) const noexcept {
    const PhysicalResources occupied = physical_occupancy();
    const PhysicalResources limits   = admission_capacity();
    const auto fits_u32 = [](std::uint32_t used, std::uint32_t added, std::uint32_t capacity) {
        return added <= capacity && used <= capacity - added;
    };
    const auto fits_size = [](std::size_t used, std::size_t added, std::size_t capacity) {
        return added <= capacity && used <= capacity - added;
    };
    return fits_u32(occupied.device.active_lanes, peak.device.active_lanes,
                    limits.device.active_lanes) &&
           fits_u32(occupied.device.state_slots, peak.device.state_slots,
                    limits.device.state_slots) &&
           fits_u32(occupied.device.main_kv_pages, peak.device.main_kv_pages,
                    limits.device.main_kv_pages) &&
           fits_u32(occupied.device.backend_kv_pages, peak.device.backend_kv_pages,
                    limits.device.backend_kv_pages) &&
           fits_u32(occupied.host.state_slots, peak.host.state_slots, limits.host.state_slots) &&
           fits_size(occupied.host.kv_bytes, peak.host.kv_bytes, limits.host.kv_bytes);
}

StateImageHandle
ContextStore::selected_state(const SequenceState& sequence, ReusePath reuse,
                             std::optional<runtime::CheckpointRef> checkpoint) const {
    if (reuse == ReusePath::PrivateEndpoint) {
        if (!sequence.endpoint_valid || !state_store->valid(sequence.state.read)) {
            throw std::logic_error("private endpoint StateImage is stale");
        }
        return sequence.state.read;
    }
    if (is_rewrite_checkpoint_restore(reuse) && sequence.rewrite_state &&
        state_store->valid(*sequence.rewrite_state)) {
        return *sequence.rewrite_state;
    }
    if (reuse == ReusePath::PrivateLongAnchor) {
        if (!checkpoint || checkpoint->kind != runtime::CheckpointKind::LongAnchor) {
            throw std::logic_error("long-anchor materialization has no selected checkpoint");
        }
        const auto anchor = std::find_if(sequence.long_anchors.begin(), sequence.long_anchors.end(),
                                         [&](const LongAnchorCheckpoint& candidate) {
                                             return candidate.frontier == checkpoint->frontier &&
                                                    candidate.ordinal == checkpoint->ordinal;
                                         });
        if (anchor != sequence.long_anchors.end() && state_store->valid(anchor->state)) {
            return anchor->state;
        }
    }
    throw std::logic_error("materialization path has no selected StateImage");
}

std::uint32_t
ContextStore::selected_state_consumed_references(const SequenceState& sequence, ReusePath reuse,
                                                 RewriteCheckpointDisposition rewrite_disposition,
                                                 std::optional<runtime::CheckpointRef> checkpoint,
                                                 std::uint32_t reuse_base) const {
    const StateImageHandle selected   = selected_state(sequence, reuse, checkpoint);
    std::uint32_t consumed_references = 0;
    if (is_rewrite_checkpoint_restore(reuse) &&
        rewrite_disposition != RewriteCheckpointDisposition::RetainExisting) {
        if (!sequence.rewrite_state || *sequence.rewrite_state != selected) {
            throw std::logic_error("selected rewrite StateImage is unavailable");
        }
        consumed_references = 1;
    } else if (reuse == ReusePath::PrivateEndpoint &&
               rewrite_disposition != RewriteCheckpointDisposition::RetainExisting &&
               sequence.rewrite_state && *sequence.rewrite_state == selected) {
        consumed_references = 1;
    }
    for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
        if (anchor.frontier > reuse_base && anchor.state == selected) {
            if (consumed_references == std::numeric_limits<std::uint32_t>::max()) {
                throw std::overflow_error("consumed StateImage reference inventory overflow");
            }
            ++consumed_references;
        }
    }
    const std::uint32_t references = state_store->checkpoint_references(selected);
    if (consumed_references > references) {
        throw std::logic_error("selected StateImage reference inventory is inconsistent");
    }
    return consumed_references;
}

bool ContextStore::selected_state_requires_fork(const SequenceState& sequence, ReusePath reuse,
                                                RewriteCheckpointDisposition rewrite_disposition,
                                                std::optional<runtime::CheckpointRef> checkpoint,
                                                std::uint32_t reuse_base) const {
    const StateImageHandle selected = selected_state(sequence, reuse, checkpoint);
    return state_store->checkpoint_references(selected) !=
           selected_state_consumed_references(sequence, reuse, rewrite_disposition, checkpoint,
                                              reuse_base);
}

bool ContextStore::can_retain_rewrite_checkpoint(const PreparedPromptData& prompt,
                                                 const RewriteCheckpointSpec& desired,
                                                 const SequenceState& sequence, ReusePath reuse,
                                                 std::uint32_t reuse_base) const {
    if (!sequence.rewrite_checkpoint.valid || !sequence.rewrite_state ||
        !state_store->valid(*sequence.rewrite_state) ||
        !prefix_matches(prompt, sequence.ledger, sequence.prefix_identity,
                        sequence.rewrite_checkpoint.frontier)) {
        return false;
    }
    if (sequence.rewrite_checkpoint.frontier == desired.frontier) { return true; }
    return is_rewrite_checkpoint_restore(reuse) &&
           sequence.rewrite_checkpoint.frontier == reuse_base && desired.frontier <= reuse_base;
}

std::uint32_t ContextStore::device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                   KVAddressSpaceHandle address,
                                                   std::uint32_t frontier) const {
    const std::uint32_t required = kv_pages_for_frontier(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t resident = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        if (pages.device_resident(addresses.logical_page(address, page))) { ++resident; }
    }
    return resident;
}

std::uint32_t ContextStore::shared_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                   KVAddressSpaceHandle address,
                                                   std::uint32_t frontier) const {
    const std::uint32_t required = kv_pages_for_frontier(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t shared = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        if (pages.address_references(addresses.logical_page(address, page)) <= 1) { continue; }
        if (page + 1U == required && frontier % static_cast<std::uint32_t>(kPagedKVPageSize) != 0) {
            continue;
        }
        ++shared;
    }
    return shared;
}

std::uint32_t ContextStore::shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                          KVAddressSpaceHandle address,
                                                          std::uint32_t frontier) const {
    const std::uint32_t required = kv_pages_for_frontier(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t resident = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        const LogicalKVPageHandle logical = addresses.logical_page(address, page);
        if (pages.address_references(logical) > 1 && pages.device_resident(logical)) { ++resident; }
    }
    return resident;
}

bool ContextStore::partial_tail_cow_required(const KVAddressSpaceStore& addresses,
                                             KVAddressSpaceHandle address,
                                             std::uint32_t frontier) const {
    if (frontier == 0 || frontier % static_cast<std::uint32_t>(kPagedKVPageSize) == 0) {
        return false;
    }
    const std::uint32_t required = kv_pages_for_frontier(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    const LogicalKVPageHandle tail = addresses.logical_page(address, required - 1U);
    return pages.address_references(tail) > 1 || !pages.device_resident(tail);
}

std::uint32_t
ContextStore::missing_shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                    KVAddressSpaceHandle address,
                                                    std::uint32_t frontier) const {
    const std::uint32_t required = kv_pages_for_frontier(frontier);
    if (required > addresses.mapped_pages(address)) {
        throw std::logic_error("checkpoint KV requirement exceeds address membership");
    }
    const LogicalKVPageStore& pages =
        (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
    std::uint32_t missing = 0;
    for (std::uint32_t page = 0; page < required; ++page) {
        const LogicalKVPageHandle logical = addresses.logical_page(address, page);
        if (pages.address_references(logical) > 1 && !pages.device_resident(logical)) { ++missing; }
    }
    return missing;
}

std::size_t ContextStore::host_kv_prefix_bytes(const KVAddressSpaceStore& addresses,
                                               KVAddressSpaceHandle address,
                                               std::uint32_t frontier) const noexcept {
    if (!host_kv_extents) { return 0; }
    try {
        const LogicalKVPageStore& pages =
            (&addresses == text_kv_addresses.get()) ? *text_kv_pages : *backend_kv_pages;
        const std::uint32_t required_pages = kv_pages_for_frontier(frontier);
        if (required_pages > addresses.mapped_pages(address)) { return 0; }
        std::size_t bytes = 0;
        for (std::uint32_t page = 0; page < required_pages; ++page) {
            const LogicalKVPageHandle logical = addresses.logical_page(address, page);
            if (pages.address_references(logical) > 1) { continue; }
            if (!pages.host_resident(logical)) { continue; }
            if (page + 1U == required_pages &&
                frontier % static_cast<std::uint32_t>(kPagedKVPageSize) != 0 &&
                partial_tail_cow_required(addresses, address, frontier)) {
                continue;
            }
            const std::uint32_t begin = page * static_cast<std::uint32_t>(kPagedKVPageSize);
            const std::uint32_t selected_columns =
                std::min(static_cast<std::uint32_t>(kPagedKVPageSize), frontier - begin);
            if (selected_columns != pages.committed_columns(logical)) {
                // A destructive private rewrite changes this tail page's content epoch, so its
                // old Host replica cannot remain part of the active entitlement.
                continue;
            }
            const std::size_t stride =
                host_kv_extents->view(pages.host_replica(logical).extent).layout().page_stride;
            if (stride > std::numeric_limits<std::size_t>::max() - bytes) { return 0; }
            bytes += stride;
        }
        return bytes;
    } catch (...) { return 0; }
}

CheckpointSummary ContextStore::checkpoint_summary(const SequenceState& sequence,
                                                   runtime::CheckpointRef checkpoint,
                                                   StateImageHandle state,
                                                   runtime::PrefillWork rebuild_work) const {
    if (!sequence.kv) { throw std::logic_error("checkpoint summary has no KV address space"); }
    if (checkpoint.frontier == 0) {
        throw std::logic_error("checkpoint summary has an empty frontier");
    }
    if (!state_store->valid(state)) {
        throw std::logic_error("checkpoint summary has a stale StateImage");
    }
    const StateReplicaResidency state_location = state_store->residency(state);
    runtime::ReplicaResidency residency        = runtime::ReplicaResidency::DeviceOnly;
    if (state_location == StateReplicaResidency::HostOnly) {
        residency = runtime::ReplicaResidency::HostOnly;
    } else if (state_location == StateReplicaResidency::Both) {
        residency = runtime::ReplicaResidency::Both;
    } else if (state_location != StateReplicaResidency::DeviceOnly) {
        throw std::logic_error("checkpoint StateImage has no published replica");
    }
    const std::uint32_t backend_frontier =
        backend_frontier_at(speculative_backend, checkpoint.frontier);
    const std::uint32_t identity_tag = checkpoint_identity_tag();
    return CheckpointSummary{
        .ref   = checkpoint,
        .scope = runtime::CheckpointScope::Private,
        .shortlist_key =
            {
                .digests      = sequence.prefix_digests.at(checkpoint.frontier),
                .frontier     = checkpoint.frontier,
                .identity_tag = identity_tag,
            },
        .state_residency = residency,
        .required_kv =
            {
                .main_frontier    = checkpoint.frontier,
                .backend_frontier = backend_frontier,
                .main_pages       = kv_pages_for_frontier(checkpoint.frontier),
                .backend_pages    = kv_pages_for_frontier(backend_frontier),
            },
        .rebuild_work = validated_rebuild_work(rebuild_work, checkpoint.frontier),
    };
}

ContinuationSummary ContextStore::continuation_summary(const SequenceState& sequence) const {
    ContinuationSummary summary;
    summary.long_anchors.reserve(sequence.long_anchors.size());
    populate_continuation_summary(sequence, summary);
    return summary;
}

void ContextStore::populate_continuation_summary(const SequenceState& sequence,
                                                 ContinuationSummary& summary) const {
    validate_long_anchor_ordinals(sequence.long_anchors,
                                  context_cache.max_long_anchors_per_continuation.value_or(0));
    if (summary.long_anchors.capacity() < sequence.long_anchors.size()) {
        throw std::logic_error("continuation summary backing was not reserved");
    }
    summary.endpoint.reset();
    summary.rewrite.reset();
    summary.long_anchors.clear();
    summary.active_references = 0;
    if (sequence.endpoint_valid) {
        const runtime::CheckpointRef endpoint{
            .kind     = runtime::CheckpointKind::SessionEndpoint,
            .frontier = sequence.execution_frontier,
        };
        runtime::PrefillWork endpoint_work = sequence.rebuild_work;
        summary.endpoint =
            checkpoint_summary(sequence, endpoint, sequence.state.read, endpoint_work);
    }
    if (sequence.rewrite_checkpoint.valid) {
        if (!sequence.rewrite_state) {
            throw std::logic_error("rewrite checkpoint has no StateImage");
        }
        const runtime::CheckpointRef rewrite{
            .kind     = checkpoint_kind(sequence.rewrite_checkpoint.kind),
            .frontier = sequence.rewrite_checkpoint.frontier,
        };
        summary.rewrite = checkpoint_summary(sequence, rewrite, *sequence.rewrite_state,
                                             sequence.rewrite_checkpoint.rebuild_work);
    }
    for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
        summary.long_anchors.push_back(
            checkpoint_summary(sequence,
                               runtime::CheckpointRef{.kind = runtime::CheckpointKind::LongAnchor,
                                                      .frontier = anchor.frontier,
                                                      .ordinal  = anchor.ordinal},
                               anchor.state, anchor.rebuild_work));
    }
    if (!summary.endpoint && !summary.rewrite && summary.long_anchors.empty()) {
        throw std::logic_error("private continuation has no checkpoint");
    }
    const auto* begin = continuation_states.data();
    const auto* end   = begin + continuation_capacity;
    if (&sequence >= begin && &sequence < end) {
        const std::size_t index = static_cast<std::size_t>(&sequence - begin);
        summary.active_references =
            continuation_slots[index].role == ContinuationSlotRole::Active ? 1U : 0U;
    }
}

SharedPrefixSummary ContextStore::shared_prefix_summary(const SharedPrefixState& shared) const {
    if (!shared.kv || !shared.identity || shared.frontier == 0 ||
        !state_store->valid(shared.state)) {
        throw std::logic_error("shared-prefix summary source is incomplete");
    }
    const StateReplicaResidency state_location = state_store->residency(shared.state);
    runtime::ReplicaResidency residency        = runtime::ReplicaResidency::DeviceOnly;
    if (state_location == StateReplicaResidency::HostOnly) {
        residency = runtime::ReplicaResidency::HostOnly;
    } else if (state_location == StateReplicaResidency::Both) {
        residency = runtime::ReplicaResidency::Both;
    } else if (state_location != StateReplicaResidency::DeviceOnly) {
        throw std::logic_error("shared-prefix StateImage has no published replica");
    }
    return SharedPrefixSummary{
        .checkpoint =
            {
                .ref =
                    {
                        .kind     = runtime::CheckpointKind::SharedStablePrefix,
                        .frontier = shared.frontier,
                    },
                .scope           = runtime::CheckpointScope::Shared,
                .shortlist_key   = shared.identity->shortlist_key,
                .state_residency = residency,
                .required_kv =
                    {
                        .main_frontier    = shared.frontier,
                        .backend_frontier = shared.backend_frontier,
                        .main_pages       = kv_pages_for_frontier(shared.frontier),
                        .backend_pages    = kv_pages_for_frontier(shared.backend_frontier),
                    },
                .rebuild_work = validated_rebuild_work(shared.rebuild_work, shared.frontier),
            },
        .active_references = shared.active_references,
    };
}

PrefillProgress ContextStore::advance_prefill(SequenceHandle sequence,
                                              runtime::ExecutionTiming* failed_timing,
                                              runtime::TokenMaskProvider* masks) {
    const GrammarMasks::Round mask_round(grammar_masks, masks);
    if (pending_transaction_ || !valid_sequence(sequence)) {
        throw std::logic_error("prefill sequence capability is invalid");
    }
    const std::uint32_t lane = ContractAccess::lane(sequence).value;
    if (requests[lane].lifecycle != Lifecycle::Prefilling) {
        throw std::logic_error("prefill advance requires a prefilling sequence");
    }
    try {
        runtime::PrefillStepResult step = advance_prefill_raw(lane, failed_timing);
        if (failed_timing != nullptr) { *failed_timing += step.timing; }
        return wrap_prefill(lane, std::move(step));
    } catch (...) {
        const Clock::time_point cleanup_started = Clock::now();
        clear_execution_failure_lanes(std::span<const std::uint32_t>(&lane, 1));
        if (failed_timing != nullptr) {
            failed_timing->post_host_ns += elapsed_ns(cleanup_started);
        }
        throw;
    }
}

bool ContextStore::can_clear_lane_strict(const SequenceState& sequence) const {
    const auto* begin = continuation_states.data();
    const auto* end   = begin + continuation_capacity;
    if (&sequence < begin || &sequence >= end || !state_store || !text_kv_addresses ||
        !text_kv_pages || !sequence.kv) {
        return false;
    }
    const std::uint32_t continuation = static_cast<std::uint32_t>(&sequence - begin);
    if (continuation_slots[continuation].role != ContinuationSlotRole::Active ||
        !text_kv_addresses->can_release_after_deactivate(sequence.kv->text) ||
        (sequence.kv->backend &&
         (!backend_kv_addresses || !backend_kv_pages ||
          !backend_kv_addresses->can_release_after_deactivate(*sequence.kv->backend)))) {
        return false;
    }

    for (std::size_t position = 0; position < sequence.shared_prefix_references.size();
         ++position) {
        const std::uint32_t index = sequence.shared_prefix_references[position];
        if (index >= shared_prefix_capacity ||
            shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued) {
            return false;
        }
        const std::uint32_t required = static_cast<std::uint32_t>(std::count(
            sequence.shared_prefix_references.begin(),
            sequence.shared_prefix_references.begin() + static_cast<std::ptrdiff_t>(position + 1U),
            index));
        if (shared_prefix_states[index].active_references < required) { return false; }
    }

    if (!state_store->valid(sequence.state.read) || !state_store->valid(sequence.state.write) ||
        (sequence.state.fork_pending &&
         (!sequence.state.borrows_read() ||
          !state_store->can_abort_fork(sequence.state.read, sequence.state.write)))) {
        return false;
    }
    enum class ForkEndpoint : std::uint8_t { None, Source, Destination };
    const auto validate_state = [&](StateImageHandle handle, bool release_object,
                                    ForkEndpoint fork_endpoint = ForkEndpoint::None) {
        if (!state_store->valid(handle)) { return false; }
        const std::uint32_t owned = owned_checkpoint_references(sequence, handle);
        const std::uint32_t total = state_store->checkpoint_references(handle);
        if (owned > total ||
            (owned != 0 && state_store->role(handle) != StateImageRole::CheckpointImmutable &&
             fork_endpoint != ForkEndpoint::Destination)) {
            return false;
        }
        if (!release_object || total != owned) { return true; }
        if (fork_endpoint == ForkEndpoint::Source) {
            return state_store->can_release_source_after_fork_abort(sequence.state.read,
                                                                    sequence.state.write, owned);
        }
        if (fork_endpoint == ForkEndpoint::Destination) {
            return state_store->can_release_destination_after_fork_abort(
                sequence.state.read, sequence.state.write, owned);
        }
        return state_store->can_release_after_checkpoint_references(handle, owned);
    };
    const auto duplicates_binding = [&](StateImageHandle handle) {
        return handle == sequence.state.read || handle == sequence.state.write;
    };

    if (!validate_state(sequence.state.read,
                        !sequence.state.read_has_external_owner() ||
                            sequence.state.read == sequence.state.write,
                        sequence.state.fork_pending ? ForkEndpoint::Source : ForkEndpoint::None)) {
        return false;
    }
    if (sequence.state.write != sequence.state.read &&
        !validate_state(sequence.state.write, true,
                        sequence.state.fork_pending ? ForkEndpoint::Destination
                                                    : ForkEndpoint::None)) {
        return false;
    }
    if (sequence.rewrite_state && !duplicates_binding(*sequence.rewrite_state) &&
        !validate_state(*sequence.rewrite_state, true)) {
        return false;
    }
    for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
        const StateImageHandle handle = sequence.long_anchors[index].state;
        bool repeated                 = duplicates_binding(handle) ||
                        (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (std::size_t prior = 0; !repeated && prior < index; ++prior) {
            repeated = sequence.long_anchors[prior].state == handle;
        }
        if (!repeated && !validate_state(handle, true)) { return false; }
    }
    if (sequence.reserved_state) {
        const StateImageHandle handle = *sequence.reserved_state;
        bool repeated                 = duplicates_binding(handle) ||
                        (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            repeated = repeated || anchor.state == handle;
        }
        if (!repeated && !validate_state(handle, true)) { return false; }
    }
    return true;
}

void ContextStore::release_active_shared_references_strict(SequenceState& sequence) noexcept {
    for (const std::uint32_t index : sequence.shared_prefix_references) {
        if (index >= shared_prefix_capacity ||
            shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued ||
            shared_prefix_states[index].active_references == 0) {
            std::terminate();
        }
        --shared_prefix_states[index].active_references;
    }
    sequence.shared_prefix_references.clear();
}

bool ContextStore::clear_lane_strict(SequenceState& sequence, RequestControl& request) noexcept {
    try {
        if (!can_clear_lane_strict(sequence)) { return false; }
    } catch (...) { return false; }
    const auto* begin                = continuation_states.data();
    const std::uint32_t continuation = static_cast<std::uint32_t>(&sequence - begin);
    release_active_shared_references_strict(sequence);
    release_active_sequence_kv_strict(sequence);
    release_active_sequence_state_strict(sequence);
    retire_continuation_slot(continuation);
    request.prefill.reset();
    request.lifecycle            = Lifecycle::Empty;
    request.pending              = {};
    request.active_resources     = {};
    request.optional_resources   = {};
    request.publish_continuation = true;
    request.lease_settled        = false;
    request.lease_space_limited  = false;
    request.lease_full_target    = {};
    request.lease_minimum_target = {};
    request.lease_ceiling        = 0;
    return true;
}

void ContextStore::clear_execution_failure_lanes(std::span<const std::uint32_t> lanes) noexcept {
    // A concurrent resource transaction may pin or inspect these active owners. Engine-wide
    // cleanup aborts that transaction before releasing lanes, preserving the only safe order.
    if (has_context_transaction()) { return; }
    for (const std::uint32_t lane : lanes) {
        if (lane >= max_concurrency || active_continuations[lane] >= continuation_capacity) {
            continue;
        }
        clear_lane_best_effort(active_sequence(lane), requests[lane]);
        invalidate_lane(lane);
    }
}

void ContextStore::clear_lane_best_effort(SequenceState& sequence,
                                          RequestControl& request) noexcept {
    request.prefill.reset();
    request.lifecycle            = Lifecycle::Empty;
    request.pending              = {};
    request.active_resources     = {};
    request.optional_resources   = {};
    request.publish_continuation = true;
    request.lease_settled        = false;
    request.lease_space_limited  = false;
    request.lease_full_target    = {};
    request.lease_minimum_target = {};
    request.lease_ceiling        = 0;
    const auto* begin            = continuation_states.data();
    const auto* end              = begin + continuation_capacity;
    if (&sequence >= begin && &sequence < end) {
        release_continuation_slot_best_effort(static_cast<std::uint32_t>(&sequence - begin));
    }
}

StateImageSelectors ContextStore::state_selectors(const SequenceState& sequence) const {
    if (!state_store || !state_store->valid(sequence.state.read) ||
        !state_store->valid(sequence.state.write)) {
        throw std::logic_error("sequence has no active StateImage binding");
    }
    return state_store->selectors(sequence.state.read, sequence.state.write);
}

std::uint32_t ContextStore::owned_checkpoint_references(const SequenceState& sequence,
                                                        StateImageHandle state) const noexcept {
    std::uint32_t references = 0;
    if (sequence.rewrite_state && *sequence.rewrite_state == state) { ++references; }
    for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
        if (anchor.state == state) { ++references; }
    }
    return references;
}

bool ContextStore::state_exclusive_to_sequence(const SequenceState& sequence,
                                               StateImageHandle state) const noexcept {
    if (!state_store || !state_store->valid(state)) { return false; }
    return state_store->checkpoint_references(state) ==
           owned_checkpoint_references(sequence, state);
}

std::optional<std::int32_t>
ContextStore::committed_state_slot(const SequenceState& sequence) const {
    if (!state_store->valid(sequence.state.read) || !state_store->valid(sequence.state.write) ||
        state_store->residency(sequence.state.read) == StateReplicaResidency::HostOnly ||
        state_store->residency(sequence.state.write) == StateReplicaResidency::HostOnly) {
        return std::nullopt;
    }
    const StateImageHandle committed =
        sequence.state.fork_pending ? sequence.state.read : sequence.state.write;
    return state_store->physical_slot(committed);
}

void ContextStore::refresh_state_views(SequenceState& sequence) {
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
    if (const std::optional<std::int32_t> slot = committed_state_slot(sequence)) {
        sequence.tail_hidden = state_images->continuation_hidden_slot(*slot);
    }
    if (sequence.rewrite_state && state_store->valid(*sequence.rewrite_state) &&
        state_store->residency(*sequence.rewrite_state) != StateReplicaResidency::HostOnly) {
        sequence.rewrite_checkpoint_hidden = state_images->continuation_hidden_slot(
            state_store->physical_slot(*sequence.rewrite_state));
    }
}

void ContextStore::reserve_state_entitlement(SequenceState& sequence, std::uint32_t slots) {
    const std::uint32_t owned = sequence_exclusive_state_resources(sequence).device.state_slots;
    if (slots == 0 || owned > slots) {
        throw std::logic_error("sequence StateImage entitlement is inconsistent");
    }
    if (owned == slots) { return; }
    if (slots - owned != 1 || sequence.reserved_state) {
        throw std::logic_error("sequence StateImage reservation is not a single destination");
    }
    std::optional<StateImageHandle> reserved = state_store->reserve_destination();
    if (!reserved) { throw std::bad_alloc(); }
    sequence.reserved_state = *reserved;
    if (sequence_exclusive_state_resources(sequence).device.state_slots != slots) {
        throw std::logic_error("sequence StateImage entitlement did not materialize exactly");
    }
}

bool ContextStore::carry_index_rings(SequenceState& sequence) {
    ActiveStateBinding& state = sequence.state;
    if (!state.fork_pending || state.index_rings_carried ||
        state_images->index_rings().data == nullptr) {
        return false;
    }
    const StateImageSelectors slots = state_selectors(sequence);
    state_images->copy_index_rings(slots.source, slots.destination, device.stream);
    state.index_rings_carried = true;
    return true;
}

void ContextStore::copy_state_fork(SequenceState& sequence) {
    ActiveStateBinding& state       = sequence.state;
    const StateImageSelectors slots = state_selectors(sequence);
    state_images->copy_slot(slots.source, slots.destination, device.stream,
                            !state.index_rings_carried);
    state.index_rings_carried = true;
}

void ContextStore::settle_state_fork(SequenceState& sequence) {
    if (!sequence.state.fork_pending) { return; }
    if (has_context_transaction()) {
        throw std::logic_error("StateImage Fork settlement overlaps a resource transaction");
    }
    if (state_images->index_rings().data != nullptr && !sequence.state.index_rings_carried) {
        throw std::logic_error("StateImage Fork settles without its index record rings");
    }
    const StateImageHandle source      = sequence.state.read;
    const StateImageHandle destination = sequence.state.write;
    const bool external_source         = sequence.state.read_has_external_owner();
    state_store->commit_fork(source, destination);
    sequence.state = ActiveStateBinding{.read = destination, .write = destination};
    if (!external_source && state_store->checkpoint_references(source) == 0 &&
        !state_store->release(source)) {
        throw std::logic_error("unreferenced StateImage fork source could not be released");
    }
    refresh_state_views(sequence);
}

bool ContextStore::has_unsettled_state_fork() const noexcept {
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const std::uint32_t continuation = active_continuations[lane];
        if (continuation < continuation_capacity &&
            continuation_states[continuation].state.fork_pending) {
            return true;
        }
    }
    return false;
}

void ContextStore::release_active_sequence_state_strict(SequenceState& sequence) noexcept {
    const auto fail = []() noexcept { std::terminate(); };
    if (!state_store) { fail(); }
    try {
        if (sequence.state.fork_pending) {
            state_store->abort_fork(sequence.state.read, sequence.state.write);
        }
        if (sequence.rewrite_state) {
            state_store->release_checkpoint_reference(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            state_store->release_checkpoint_reference(anchor.state);
        }

        const auto release_if_unreferenced = [&](StateImageHandle handle, bool lifetime_owned) {
            if (!lifetime_owned || !state_store->valid(handle) ||
                state_store->checkpoint_references(handle) != 0) {
                return;
            }
            if (!state_store->release(handle)) { fail(); }
        };
        const auto duplicates_binding = [&](StateImageHandle handle) {
            return handle == sequence.state.read || handle == sequence.state.write;
        };

        release_if_unreferenced(sequence.state.write, true);
        if (sequence.state.read != sequence.state.write) {
            release_if_unreferenced(sequence.state.read, !sequence.state.read_has_external_owner());
        }
        if (sequence.rewrite_state) {
            release_if_unreferenced(*sequence.rewrite_state,
                                    !duplicates_binding(*sequence.rewrite_state));
        }
        for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
            const StateImageHandle handle = sequence.long_anchors[index].state;
            bool repeated                 = duplicates_binding(handle) ||
                            (sequence.rewrite_state && handle == *sequence.rewrite_state);
            for (std::size_t prior = 0; !repeated && prior < index; ++prior) {
                repeated = sequence.long_anchors[prior].state == handle;
            }
            release_if_unreferenced(handle, !repeated);
        }
        if (sequence.reserved_state) {
            const StateImageHandle handle = *sequence.reserved_state;
            bool repeated                 = duplicates_binding(handle) ||
                            (sequence.rewrite_state && handle == *sequence.rewrite_state);
            for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
                repeated = repeated || anchor.state == handle;
            }
            release_if_unreferenced(handle, !repeated);
        }
    } catch (...) { fail(); }

    sequence.state          = {};
    sequence.rewrite_state  = std::nullopt;
    sequence.reserved_state = std::nullopt;
    sequence.endpoint_valid = false;
    sequence.long_anchors.clear();
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
}

void ContextStore::release_sequence_state_strict(SequenceState& sequence) noexcept {
    const auto fail = []() noexcept { std::terminate(); };
    if (!state_store || sequence.state.fork_pending) { fail(); }

    try {
        if (sequence.rewrite_state) {
            state_store->release_checkpoint_reference(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            state_store->release_checkpoint_reference(anchor.state);
        }

        const auto release_if_unreferenced = [&](StateImageHandle handle, bool lifetime_owned) {
            if (!lifetime_owned || !state_store->valid(handle) ||
                state_store->checkpoint_references(handle) != 0) {
                return;
            }
            if (!state_store->release(handle)) { fail(); }
        };
        const auto repeated_before_anchor = [&](std::size_t anchor_index, StateImageHandle handle) {
            if ((sequence.endpoint_valid &&
                 (handle == sequence.state.read || handle == sequence.state.write)) ||
                (sequence.rewrite_state && handle == *sequence.rewrite_state)) {
                return true;
            }
            for (std::size_t prior = 0; prior < anchor_index; ++prior) {
                if (sequence.long_anchors[prior].state == handle) { return true; }
            }
            return false;
        };

        if (sequence.endpoint_valid) {
            release_if_unreferenced(sequence.state.write, true);
            if (sequence.state.read != sequence.state.write) {
                release_if_unreferenced(sequence.state.read,
                                        !sequence.state.read_has_external_owner());
            }
        }
        if (sequence.rewrite_state) {
            const StateImageHandle handle = *sequence.rewrite_state;
            const bool duplicates_endpoint =
                sequence.endpoint_valid &&
                (handle == sequence.state.read || handle == sequence.state.write);
            release_if_unreferenced(handle, !duplicates_endpoint);
        }
        for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
            const StateImageHandle handle = sequence.long_anchors[index].state;
            release_if_unreferenced(handle, !repeated_before_anchor(index, handle));
        }
        if (sequence.reserved_state) {
            const StateImageHandle handle = *sequence.reserved_state;
            bool repeated                 = sequence.endpoint_valid &&
                            (handle == sequence.state.read || handle == sequence.state.write);
            repeated = repeated || (sequence.rewrite_state && handle == *sequence.rewrite_state);
            for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
                repeated = repeated || anchor.state == handle;
            }
            release_if_unreferenced(handle, !repeated);
        }
    } catch (...) { fail(); }

    sequence.state          = {};
    sequence.rewrite_state  = std::nullopt;
    sequence.reserved_state = std::nullopt;
    sequence.endpoint_valid = false;
    sequence.long_anchors.clear();
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
}

void ContextStore::release_sequence_state(SequenceState& sequence) noexcept {
    if (!state_store) { return; }
    if (sequence.state.fork_pending && state_store->valid(sequence.state.read) &&
        state_store->valid(sequence.state.write)) {
        try {
            state_store->abort_fork(sequence.state.read, sequence.state.write);
        } catch (...) {}
    }

    try {
        if (sequence.rewrite_state && state_store->valid(*sequence.rewrite_state) &&
            state_store->checkpoint_references(*sequence.rewrite_state) != 0) {
            state_store->release_checkpoint_reference(*sequence.rewrite_state);
        }
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            if (state_store->valid(anchor.state) &&
                state_store->checkpoint_references(anchor.state) != 0) {
                state_store->release_checkpoint_reference(anchor.state);
            }
        }
    } catch (...) {}

    const auto releasable = [&](StateImageHandle handle) { return state_store->valid(handle); };
    if (releasable(sequence.state.write)) { (void)state_store->release(sequence.state.write); }
    if (!sequence.state.read_has_external_owner() && sequence.state.read != sequence.state.write &&
        releasable(sequence.state.read)) {
        (void)state_store->release(sequence.state.read);
    }
    if (sequence.rewrite_state) {
        const StateImageHandle handle = *sequence.rewrite_state;
        const bool duplicates_binding =
            handle == sequence.state.write ||
            (!sequence.state.read_has_external_owner() && handle == sequence.state.read);
        if (!duplicates_binding && releasable(handle)) { (void)state_store->release(handle); }
    }
    for (std::size_t index = 0; index < sequence.long_anchors.size(); ++index) {
        const StateImageHandle handle = sequence.long_anchors[index].state;
        bool duplicate =
            handle == sequence.state.write ||
            (!sequence.state.read_has_external_owner() && handle == sequence.state.read) ||
            (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (std::size_t previous = 0; !duplicate && previous < index; ++previous) {
            duplicate = sequence.long_anchors[previous].state == handle;
        }
        if (!duplicate && releasable(handle)) { (void)state_store->release(handle); }
    }
    if (sequence.reserved_state) {
        const StateImageHandle handle = *sequence.reserved_state;
        bool duplicate =
            handle == sequence.state.write ||
            (!sequence.state.read_has_external_owner() && handle == sequence.state.read) ||
            (sequence.rewrite_state && handle == *sequence.rewrite_state);
        for (const LongAnchorCheckpoint& anchor : sequence.long_anchors) {
            duplicate = duplicate || anchor.state == handle;
        }
        if (!duplicate && releasable(handle)) { (void)state_store->release(handle); }
    }
    sequence.state          = {};
    sequence.rewrite_state  = std::nullopt;
    sequence.reserved_state = std::nullopt;
    sequence.endpoint_valid = false;
    sequence.long_anchors.clear();
    sequence.tail_hidden               = {};
    sequence.rewrite_checkpoint_hidden = {};
}

void ContextStore::release_active_shared_references(SequenceState& sequence) noexcept {
    for (const std::uint32_t index : sequence.shared_prefix_references) {
        if (index >= shared_prefix_capacity ||
            shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued ||
            shared_prefix_states[index].active_references == 0) {
            continue;
        }
        --shared_prefix_states[index].active_references;
    }
    sequence.shared_prefix_references.clear();
}

std::uint32_t ContextStore::backend_kv_valid(const SequenceState& sequence) const noexcept {
    if (speculative_backend == SpeculativeBackend::Mtp) { return sequence.mtp_kv_valid; }
    return 0;
}

void ContextStore::resize_sequence_kv_entitlement(SequenceState& sequence, std::uint32_t text_pages,
                                                  std::uint32_t backend_pages) {
    if (!sequence.kv || text_pages == 0 ||
        (sequence.kv->backend.has_value() != (backend_pages != 0))) {
        throw std::invalid_argument("KV resize entitlement does not match the sequence bundle");
    }
    text_kv_addresses->resize_entitlement(sequence.kv->text, text_pages);
    if (sequence.kv->backend) {
        backend_kv_addresses->resize_entitlement(*sequence.kv->backend, backend_pages);
    }
}

void ContextStore::bind_sequence_kv(SequenceState& sequence) {
    if (!sequence.kv) { throw std::logic_error("KV allocation bundle is unavailable"); }
    const std::int32_t row = static_cast<std::int32_t>(sequence.lane);
    const bool text_active = text_kv_addresses->active(sequence.kv->text);
    const bool backend_active =
        sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend);
    if (sequence.kv->backend && text_active != backend_active) {
        throw std::logic_error("KV address-space activation is not bundle-atomic");
    }
    try {
        if (!text_active) {
            text_kv_addresses->activate(sequence.kv->text,
                                        text_kv_addresses->mapped_pages(sequence.kv->text), row,
                                        device.stream);
            if (sequence.kv->backend) {
                backend_kv_addresses->activate(
                    *sequence.kv->backend,
                    backend_kv_addresses->mapped_pages(*sequence.kv->backend), row, device.stream);
            }
        }
        publish_kv_rows(sequence);
    } catch (...) {
        if (!text_active) {
            if (sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend)) {
                backend_kv_addresses->deactivate(*sequence.kv->backend);
            }
            if (text_kv_addresses->active(sequence.kv->text)) {
                text_kv_addresses->deactivate(sequence.kv->text);
            }
        }
        throw;
    }
}

void ContextStore::unbind_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    try {
        if (sequence.kv->backend && backend_kv_addresses->active(*sequence.kv->backend)) {
            backend_kv_addresses->deactivate(*sequence.kv->backend);
        }
    } catch (...) {}
    try {
        if (text_kv_addresses->active(sequence.kv->text)) {
            text_kv_addresses->deactivate(sequence.kv->text);
        }
    } catch (...) {}
}

void ContextStore::ensure_sequence_kv_lease(SequenceState& sequence, std::uint32_t main_tokens,
                                            std::uint32_t backend_tokens) {
    // Only a decode step extends the lease: materialization during admission leaves the sequence
    // holding exactly the entitlement its plan declared.
    RequestControl& request = requests[sequence.lane];
    // A settled lease is retried every round: a request that finished, or retained cache the
    // Engine moved to the Host, may have given the pool back its pages.
    if (request.lifecycle != Lifecycle::Active) { return; }
    const std::uint32_t cushion    = kv_lease_cushion_pages();
    const std::uint32_t text_pages = text_kv_addresses->entitlement(sequence.kv->text);
    const std::uint32_t backend_pages =
        sequence.kv->backend ? backend_kv_addresses->entitlement(*sequence.kv->backend) : 0U;
    // The most a lease can use: every frontier up to the request's ceiling plus the drafts a
    // round may still verify past it. A lease holding that needs no cushion beyond it, so a full
    // pool near the ceiling is not mistaken for a shortfall that ends the answer early.
    const std::uint32_t backend_ceiling =
        std::min(capacity, request.lease_ceiling + kv_lease_backend_allowance_tokens());
    const std::uint32_t reach = kv_pages_for_tokens(backend_ceiling);
    const bool main_thin =
        text_pages < reach && kv_pages_for_tokens(main_tokens) + cushion > text_pages;
    const bool backend_thin = sequence.kv->backend.has_value() && backend_tokens != 0 &&
                              backend_pages < reach &&
                              kv_pages_for_tokens(backend_tokens) + cushion > backend_pages;
    if (!main_thin && !backend_thin) { return; }

    // A full window first; when the pool cannot spare one, a step-sized extension still leaves
    // the cushion. No rung exceeds its pool, so the reservation can only fail on space. The
    // ladder ends at one page group, so free page groups are never left unused by a coarser rung.
    const auto target = [reach](std::uint32_t cap, std::uint32_t pages, std::uint32_t wanted) {
        return std::min(cap, std::max(pages, std::min(reach, wanted)));
    };
    // Saturating: with --kv-lease-window 0 the window is the whole uint32 range.
    const auto plus = [](std::uint32_t tokens, std::uint32_t extra) {
        return static_cast<std::uint32_t>(std::min<std::uint64_t>(
            std::numeric_limits<std::uint32_t>::max(), std::uint64_t{tokens} + extra));
    };
    // A materialization in progress was admitted with this lease's next growth left free and the
    // rest of the free pool counted for itself; until it publishes, the lease grows no further.
    const auto* materialization = std::get_if<MaterializationTransaction>(&context_transaction_);
    const bool limited =
        materialization != nullptr && request.lease_limit_transaction == materialization->id;
    bool clamped     = false;
    const auto clamp = [&](DeviceKVPages wanted) {
        if (!limited) { return wanted; }
        const DeviceKVPages allowed{
            .main    = std::max(text_pages, request.lease_limit.main),
            .backend = std::max(backend_pages, request.lease_limit.backend),
        };
        if (wanted.main > allowed.main || wanted.backend > allowed.backend) { clamped = true; }
        return DeviceKVPages{.main    = std::min(wanted.main, allowed.main),
                             .backend = std::min(wanted.backend, allowed.backend)};
    };
    const auto targets = [&](std::uint32_t extra_tokens) {
        return DeviceKVPages{
            .main = target(text_kv_pages->physical_pool().capacity_pages(), text_pages,
                           kv_lease_pages_for_tokens(
                               std::min(request.lease_ceiling, plus(main_tokens, extra_tokens)))),
            .backend =
                sequence.kv->backend
                    ? target(backend_kv_pages->physical_pool().capacity_pages(), backend_pages,
                             backend_thin
                                 ? kv_lease_pages_for_tokens(std::min(
                                       backend_ceiling, plus(backend_tokens, extra_tokens)))
                                 : backend_pages)
                    : 0U,
        };
    };
    const auto grow = [&](DeviceKVPages wanted) {
        if ((main_thin && wanted.main <= text_pages) ||
            (backend_thin && wanted.backend <= backend_pages)) {
            return false;
        }
        resize_sequence_kv_entitlement(sequence, wanted.main, wanted.backend);
        // The extended lease is this owner's resource effect: keep the accounting the population
        // proofs read in step with it.
        request.active_resources.device.main_kv_pages += wanted.main - text_pages;
        request.active_resources.device.backend_kv_pages += wanted.backend - backend_pages;
        request.lease_settled        = false;
        request.lease_space_limited  = false;
        request.lease_full_target    = {};
        request.lease_minimum_target = {};
        return true;
    };
    const std::uint32_t page = static_cast<std::uint32_t>(kPagedKVPageSize);
    bool space_limited       = false;
    for (const std::uint32_t extra_tokens : {kv_lease_growth_margin_tokens(), 2U * page, page}) {
        try {
            if (grow(clamp(targets(extra_tokens)))) { return; }
        } catch (const std::bad_alloc&) { space_limited = true; }
    }
    space_limited = space_limited || clamped;

    // The pools cannot extend this lease: the sequence settles where the lease still covers a
    // step, so no launch fails coverage mid-round. A space settlement records what its steps
    // asked for, so the Engine can give it retained cache pages and resume growth before the
    // request's budget is bounded.
    request.lease_settled        = true;
    request.lease_space_limited  = space_limited;
    request.lease_full_target    = targets(kv_lease_growth_margin_tokens());
    request.lease_minimum_target = targets(page);
}

std::optional<std::uint32_t>
ContextStore::device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                                std::uint32_t forced_span_tokens) const noexcept {
    if (!valid_sequence(sequence)) { return std::nullopt; }
    const std::uint32_t lane = ContractAccess::lane(sequence).value;
    if (lane >= max_concurrency || active_continuations[lane] >= continuation_capacity ||
        !requests[lane].lease_settled) {
        return std::nullopt;
    }
    const SequenceState& state = active_sequence(lane);
    if (!state.kv) { return std::nullopt; }
    // The settlement keeps the widest single step and the caller's forced control span unused,
    // so every launch it still licenses stays inside the lease.
    const std::uint32_t step = std::max(draft_window + 1U, forced_span_tokens);
    const std::uint32_t covered =
        std::min(state.kv->backend
                     ? kv_tokens_for_pages(backend_kv_addresses->entitlement(*state.kv->backend))
                     : std::numeric_limits<std::uint32_t>::max(),
                 kv_tokens_for_pages(text_kv_addresses->entitlement(state.kv->text)));
    const std::uint32_t frontier = state.execution_frontier;
    const std::uint32_t slack    = covered > frontier + step ? covered - frontier - step : 0U;
    const std::uint32_t forced   = forced_span_tokens == 0 ? 0U : forced_span_tokens + 1U;
    // Not binding yet: the lease still covers more than one further round, so growth (retried
    // every round) or the Engine's reclaim may still extend it. The budget is bounded only at the
    // edge, because a bound cannot be lifted later.
    if (slack > step + forced) { return std::nullopt; }
    return std::max(std::max(1U, slack), forced);
}

std::optional<DeviceKVLeaseShortfall>
ContextStore::device_kv_lease_shortfall(SequenceHandle sequence) const noexcept {
    if (!valid_sequence(sequence)) { return std::nullopt; }
    const std::uint32_t lane = ContractAccess::lane(sequence).value;
    if (lane >= max_concurrency || active_continuations[lane] >= continuation_capacity) {
        return std::nullopt;
    }
    const RequestControl& request = requests[lane];
    if (!request.lease_settled || !request.lease_space_limited) { return std::nullopt; }
    const SequenceState& state = active_sequence(lane);
    if (!state.kv) { return std::nullopt; }
    const auto missing = [](std::uint32_t wanted, std::uint32_t held, std::uint32_t available) {
        const std::uint32_t need = wanted > held ? wanted - held : 0U;
        return need > available ? need - available : 0U;
    };
    const std::uint32_t text_held = text_kv_addresses->entitlement(state.kv->text);
    const std::uint32_t text_free = text_kv_pages->physical_pool().available_pages();
    DeviceKVLeaseShortfall out{
        .main_pages         = missing(request.lease_full_target.main, text_held, text_free),
        .minimum_main_pages = missing(request.lease_minimum_target.main, text_held, text_free),
    };
    if (state.kv->backend && backend_kv_addresses && backend_kv_pages) {
        const std::uint32_t held  = backend_kv_addresses->entitlement(*state.kv->backend);
        const std::uint32_t free  = backend_kv_pages->physical_pool().available_pages();
        out.backend_pages         = missing(request.lease_full_target.backend, held, free);
        out.minimum_backend_pages = missing(request.lease_minimum_target.backend, held, free);
    }
    return out;
}

bool ContextStore::resume_device_kv_lease(SequenceHandle sequence) noexcept {
    const std::optional<DeviceKVLeaseShortfall> shortfall = device_kv_lease_shortfall(sequence);
    if (!shortfall || shortfall->minimum_main_pages != 0 || shortfall->minimum_backend_pages != 0) {
        return false;
    }
    RequestControl& request = requests[ContractAccess::lane(sequence).value];
    // Free pages an open materialization counts on are not this lease's (ensure_sequence_kv_lease).
    const auto* materialization = std::get_if<MaterializationTransaction>(&context_transaction_);
    if (materialization != nullptr && request.lease_limit_transaction == materialization->id) {
        return false;
    }
    request.lease_settled        = false;
    request.lease_space_limited  = false;
    request.lease_full_target    = {};
    request.lease_minimum_target = {};
    return true;
}

DeviceKVPages
ContextStore::retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept {
    if (!valid_continuation(continuation)) { return {}; }
    try {
        const PhysicalResources owned =
            owner_exclusive_resources(continuation_states[ContractAccess::index(continuation)]);
        return {.main = owned.device.main_kv_pages, .backend = owned.device.backend_kv_pages};
    } catch (...) { return {}; }
}

DeviceKVPages ContextStore::idle_device_kv_pages(const SequenceKVBundle& kv) const {
    DeviceKVPages out{.main = text_kv_addresses->idle_device_pages(kv.text)};
    if (kv.backend) {
        if (!backend_kv_addresses) { throw std::logic_error("missing Backend KV stores"); }
        out.backend = backend_kv_addresses->idle_device_pages(*kv.backend);
    }
    return out;
}

DeviceKVPages ContextStore::idle_device_kv_pages(const ContinuationHandle& continuation) const {
    if (!valid_continuation(continuation)) { return {}; }
    const SequenceState& sequence = continuation_states[ContractAccess::index(continuation)];
    return sequence.kv ? idle_device_kv_pages(*sequence.kv) : DeviceKVPages{};
}

DeviceKVPages ContextStore::idle_device_kv_pages(const SharedPrefixHandle& shared) const {
    if (!valid_shared_prefix(shared)) { return {}; }
    const SharedPrefixState& state = shared_prefix_states[ContractAccess::index(shared)];
    return state.kv ? idle_device_kv_pages(*state.kv) : DeviceKVPages{};
}

std::vector<DeviceKVPages>
ContextStore::releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                                         std::span<const SharedPrefixHandle* const> shared) const {
    std::vector<const SequenceKVBundle*> bundles;
    bundles.reserve(continuations.size() + shared.size());
    for (const ContinuationHandle* continuation : continuations) {
        if (!valid_continuation(*continuation)) {
            throw std::logic_error("releasable KV owner is not a catalogued continuation");
        }
        const SequenceState& sequence = continuation_states[ContractAccess::index(*continuation)];
        bundles.push_back(sequence.kv ? &*sequence.kv : nullptr);
    }
    for (const SharedPrefixHandle* prefix : shared) {
        if (!valid_shared_prefix(*prefix)) {
            throw std::logic_error("releasable KV owner is not a catalogued shared prefix");
        }
        const SharedPrefixState& state = shared_prefix_states[ContractAccess::index(*prefix)];
        bundles.push_back(state.kv ? &*state.kv : nullptr);
    }
    std::vector<DeviceKVPages> out(bundles.size());
    // One pass per pool over the owners that map it; `index` maps each result back to its owner.
    const auto count = [&](const KVAddressSpaceStore* addresses, auto address_of, auto assign) {
        std::vector<KVAddressSpaceHandle> owners;
        std::vector<std::size_t> index;
        for (std::size_t owner = 0; owner < bundles.size(); ++owner) {
            if (!bundles[owner]) { continue; }
            if (const std::optional<KVAddressSpaceHandle> address = address_of(*bundles[owner])) {
                owners.push_back(*address);
                index.push_back(owner);
            }
        }
        if (owners.empty()) { return; }
        if (!addresses) { throw std::logic_error("missing KV address store"); }
        const std::vector<std::uint32_t> pages = addresses->releasable_device_pages(owners);
        for (std::size_t entry = 0; entry < owners.size(); ++entry) {
            assign(out[index[entry]], pages[entry]);
        }
    };
    count(
        text_kv_addresses.get(),
        [](const SequenceKVBundle& kv) { return std::optional<KVAddressSpaceHandle>(kv.text); },
        [](DeviceKVPages& pages, std::uint32_t value) { pages.main = value; });
    count(
        backend_kv_addresses.get(), [](const SequenceKVBundle& kv) { return kv.backend; },
        [](DeviceKVPages& pages, std::uint32_t value) { pages.backend = value; });
    return out;
}

DeviceKVPages ContextStore::device_kv_available_pages() const noexcept {
    DeviceKVPages out;
    if (text_kv_pages) { out.main = text_kv_pages->physical_pool().available_pages(); }
    if (backend_kv_pages) { out.backend = backend_kv_pages->physical_pool().available_pages(); }
    return out;
}

std::optional<ContextStore::LeaseGrowth>
ContextStore::active_lease_growth(std::uint32_t lane) const noexcept {
    if (!text_kv_addresses || lane >= max_concurrency) { return std::nullopt; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle == Lifecycle::Empty || request.lifecycle == Lifecycle::Finishable ||
        active_continuations[lane] >= continuation_capacity) {
        return std::nullopt;
    }
    const SequenceState& state = active_sequence(lane);
    if (!state.kv) { return std::nullopt; }
    const std::uint64_t page   = kPagedKVPageSize;
    const std::uint64_t margin = kv_lease_growth_margin_tokens();
    const auto window          = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        (margin + page - 1U) / page, std::numeric_limits<std::uint32_t>::max()));
    // The same reach ensure_sequence_kv_lease() grows to: the request's ceiling plus the drafts a
    // round may verify past it.
    const auto ceiling        = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        capacity, std::uint64_t{request.lease_ceiling} + kv_lease_backend_allowance_tokens()));
    const std::uint32_t reach = kv_pages_for_tokens(ceiling);
    const auto next           = [&](std::uint32_t held) {
        return held < reach ? held + std::min(window, reach - held) : held;
    };
    LeaseGrowth out;
    out.held.main  = text_kv_addresses->entitlement(state.kv->text);
    out.reach.main = next(out.held.main);
    if (state.kv->backend && backend_kv_addresses) {
        out.held.backend  = backend_kv_addresses->entitlement(*state.kv->backend);
        out.reach.backend = next(out.held.backend);
    }
    return out;
}

DeviceKVPages ContextStore::active_lease_growth_pages() const noexcept {
    DeviceKVPages out;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (const std::optional<LeaseGrowth> growth = active_lease_growth(lane)) {
            out.main += growth->reach.main - growth->held.main;
            out.backend += growth->reach.backend - growth->held.backend;
        }
    }
    return out;
}

bool ContextStore::run_lease_demotion(MaterializationTransaction::PressureWork& work) noexcept {
    // The admission pressure's DemoteToHost option, run to completion at a round boundary:
    // copies on the transfer streams of both ranks, awaited, then published.
    const bool debug   = std::getenv("NINFER_LEASE_DEBUG") != nullptr;
    const auto& option = work.option;
    if (option.evicts_continuation || option.checkpoint_drops != 0 ||
        !option.dropped_checkpoints.empty() ||
        (option.main_kv_changes.empty() && option.backend_kv_changes.empty())) {
        if (debug) {
            std::fprintf(stderr,
                         "[lease] demote %s %u refused: evicts %d drops %u/%zu state %zu main %zu "
                         "backend %zu\n",
                         work.shared_owner ? "shared" : "private", work.continuation_index,
                         option.evicts_continuation, option.checkpoint_drops,
                         option.dropped_checkpoints.size(), option.state_changes.size(),
                         option.main_kv_changes.size(), option.backend_kv_changes.size());
        }
        return false;
    }
    try {
        prepare_pressure_bookkeeping(work);
        publish_pressure_host_releases(work);
        if (!work.completed) {
            context_source_ready_.record(device.stream);
            context_source_ready_.wait(device.transfer_stream);
            for (const runtime::ContextResourceClass resource :
                 {runtime::ContextResourceClass::State, runtime::ContextResourceClass::MainKV,
                  runtime::ContextResourceClass::BackendKV}) {
                prepare_pressure_work(work, resource);
            }
            if (work.submitted) {
                record_context_completion();
                synchronize_context_completion();
            }
            publish_pressure_work(work);
        }
        advance_resource_revision();
        return true;
    } catch (const std::exception& error) {
        if (debug) {
            std::fprintf(stderr, "[lease] demote %s %u failed: %s\n",
                         work.shared_owner ? "shared" : "private", work.continuation_index,
                         error.what());
        }
        synchronize_context_transfer_streams();
        abort_pressure_work(work);
        return false;
    }
}

std::optional<ContinuationSummary>
ContextStore::demote_retained_kv_for_lease(const ContinuationHandle& continuation,
                                           DeviceKVPages needed) noexcept {
    if (has_context_transaction() || pending_transaction_ || !host_kv_extents ||
        !valid_continuation(continuation)) {
        return std::nullopt;
    }
    const std::uint32_t index = ContractAccess::index(continuation);
    if (materialization_pins(index, ContractAccess::epoch(continuation)) ||
        continuation_slots[index].role != ContinuationSlotRole::Catalogued) {
        return std::nullopt;
    }
    SequenceState& sequence = continuation_states[index];
    MaterializationTransaction::PressureWork work;
    try {
        if (sequence.state.fork_pending || !sequence.kv) { return std::nullopt; }
        PhysicalResources deficit;
        deficit.device.main_kv_pages    = needed.main;
        deficit.device.backend_kv_pages = needed.backend;
        std::optional<PressureDecision> option =
            inspect_pressure_option(sequence, deficit, nullptr, nullptr, {}, {}, nullptr);
        if (!option) { return std::nullopt; }
        work.option                  = std::move(*option);
        work.continuation_index      = index;
        work.continuation_generation = continuation_slots[index].generation;
    } catch (...) { return std::nullopt; }
    if (!run_lease_demotion(work)) { return std::nullopt; }
    try {
        return continuation_summary(sequence);
    } catch (...) { std::terminate(); }
}

std::optional<SharedPrefixSummary>
ContextStore::demote_retained_shared_kv_for_lease(const SharedPrefixHandle& shared,
                                                  DeviceKVPages needed) noexcept {
    if (has_context_transaction() || pending_transaction_ || !host_kv_extents ||
        !valid_shared_prefix(shared)) {
        return std::nullopt;
    }
    const std::uint32_t index = ContractAccess::index(shared);
    if (shared_prefix_slots[index].role != SharedPrefixSlotRole::Catalogued ||
        shared_prefix_states[index].active_references != 0) {
        return std::nullopt;
    }
    MaterializationTransaction::PressureWork work;
    try {
        PhysicalResources deficit;
        deficit.device.main_kv_pages    = needed.main;
        deficit.device.backend_kv_pages = needed.backend;
        std::optional<PressureDecision> option =
            inspect_shared_pressure_option(shared_prefix_states[index], deficit, nullptr, nullptr);
        if (!option) { return std::nullopt; }
        work.option                  = std::move(*option);
        work.continuation_index      = index;
        work.continuation_generation = shared_prefix_slots[index].generation;
        work.shared_owner            = true;
    } catch (...) { return std::nullopt; }
    if (!run_lease_demotion(work)) { return std::nullopt; }
    try {
        return shared_prefix_summary(shared_prefix_states[index]);
    } catch (...) { std::terminate(); }
}

bool ContextStore::idle_device_kv_offload() const noexcept {
    return elastic_kv() && host_kv_extents != nullptr;
}

std::optional<std::size_t>
ContextStore::idle_device_kv_host_bytes(const ContinuationHandle& continuation) const noexcept {
    if (!idle_device_kv_offload() || !valid_continuation(continuation)) { return std::nullopt; }
    try {
        const SequenceState& sequence = continuation_states[ContractAccess::index(continuation)];
        if (sequence.state.fork_pending || !sequence.kv) { return std::nullopt; }
        PhysicalResources deficit;
        deficit.device.main_kv_pages    = std::numeric_limits<std::uint32_t>::max();
        deficit.device.backend_kv_pages = std::numeric_limits<std::uint32_t>::max();
        const std::optional<PressureDecision> option =
            inspect_pressure_option(sequence, deficit, nullptr, nullptr, {}, {}, nullptr);
        if (!option || (option->main_kv_changes.empty() && option->backend_kv_changes.empty())) {
            return std::nullopt;
        }
        return option->effect.added.host.kv_bytes;
    } catch (...) { return std::nullopt; }
}

std::size_t ContextStore::host_kv_free_bytes() const noexcept {
    return host_kv_arena ? host_kv_arena->free_bytes() : 0U;
}

DeviceKVCompaction ContextStore::compact_device_kv() {
    DeviceKVCompaction out;
    if (!idle_device_kv_offload() || has_context_transaction() || pending_transaction_) {
        return out;
    }
    for (const RequestControl& request : requests) {
        // A prompt in flight still borrows expert slots and maps its KV chunk by chunk.
        if (request.lifecycle != Lifecycle::Empty && request.lifecycle != Lifecycle::Active) {
            return out;
        }
    }
    out.ran            = true;
    out.columns_before = elastic_expert_columns();
    // Physical moves only: every copy is ordered on the compute streams before any later launch,
    // and the execution rows of the active addresses name the new pages before it.
    out.moved_pages = text_kv_pages->compact_device_replicas(device.stream);
    if (backend_kv_pages) {
        out.moved_pages += backend_kv_pages->compact_device_replicas(device.stream);
    }
    if (out.moved_pages != 0) {
        text_kv_addresses->republish_active(device.stream);
        if (backend_kv_addresses) { backend_kv_addresses->republish_active(device.stream); }
    }
    shrink_elastic_kv();
    // Active KV in RAM: the Host planes' RAM follows the packed extent.
    trim_host_kv();
    out.columns_after = elastic_expert_columns();
    return out;
}

DeviceKVPages
ContextStore::retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept {
    if (!valid_shared_prefix(shared)) { return {}; }
    try {
        const PhysicalResources owned =
            owner_exclusive_resources(shared_prefix_states[ContractAccess::index(shared)]);
        return {.main = owned.device.main_kv_pages, .backend = owned.device.backend_kv_pages};
    } catch (...) { return {}; }
}

void ContextStore::ensure_sequence_kv_mapped(SequenceState& sequence, std::uint32_t main_tokens,
                                             std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > capacity) {
        throw std::logic_error("KV materialization request is outside the sequence bundle");
    }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV materialization requested without an allocation");
    }
    ensure_sequence_kv_lease(sequence, main_tokens, backend_tokens);
    text_kv_addresses->ensure_mapped_to_tokens(sequence.kv->text, main_tokens, device.stream);
    if (backend_tokens != 0) {
        backend_kv_addresses->ensure_mapped_to_tokens(*sequence.kv->backend, backend_tokens,
                                                      device.stream);
    }
}

void ContextStore::commit_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                      std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > capacity ||
        (backend_tokens != 0 && !sequence.kv->backend)) {
        throw std::logic_error("KV commit request is outside the sequence bundle");
    }
    text_kv_addresses->commit_frontier(sequence.kv->text, main_tokens);
    if (sequence.kv->backend) {
        backend_kv_addresses->commit_frontier(*sequence.kv->backend, backend_tokens);
    }
}

void ContextStore::trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                                    std::uint32_t backend_tokens) {
    if (!sequence.kv || main_tokens > capacity || backend_tokens > main_tokens) {
        throw std::logic_error("KV trim request is outside the sequence bundle");
    }
    if (backend_tokens != 0 && !sequence.kv->backend) {
        throw std::logic_error("backend KV trim requested without an allocation");
    }
    text_kv_addresses->destructive_truncate(sequence.kv->text, main_tokens);
    if (sequence.kv->backend) {
        backend_kv_addresses->destructive_truncate(*sequence.kv->backend, backend_tokens);
    }
}

void ContextStore::release_sequence_growth_entitlement(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    try {
        text_kv_addresses->release_growth_entitlement(sequence.kv->text);
        if (sequence.kv->backend) {
            backend_kv_addresses->release_growth_entitlement(*sequence.kv->backend);
        }
    } catch (...) {}
}

void ContextStore::release_active_sequence_kv_strict(SequenceState& sequence) noexcept {
    if (!sequence.kv || !text_kv_addresses ||
        !text_kv_addresses->can_release_after_deactivate(sequence.kv->text) ||
        (sequence.kv->backend &&
         (!backend_kv_addresses ||
          !backend_kv_addresses->can_release_after_deactivate(*sequence.kv->backend)))) {
        std::terminate();
    }
    if (sequence.kv->backend &&
        !backend_kv_addresses->release_after_deactivate(*sequence.kv->backend)) {
        std::terminate();
    }
    if (!text_kv_addresses->release_after_deactivate(sequence.kv->text)) { std::terminate(); }
    sequence.kv.reset();
    if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}

void ContextStore::release_sequence_kv_strict(SequenceState& sequence) noexcept {
    if (!sequence.kv || !text_kv_addresses || !text_kv_addresses->can_release(sequence.kv->text)) {
        std::terminate();
    }
    if (sequence.kv->backend &&
        (!backend_kv_addresses || !backend_kv_addresses->can_release(*sequence.kv->backend))) {
        std::terminate();
    }
    if (sequence.kv->backend && !backend_kv_addresses->release(*sequence.kv->backend)) {
        std::terminate();
    }
    if (!text_kv_addresses->release(sequence.kv->text)) { std::terminate(); }
    sequence.kv.reset();
    if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}

void ContextStore::release_sequence_kv(SequenceState& sequence) noexcept {
    if (!sequence.kv) { return; }
    unbind_sequence_kv(sequence);
    if (sequence.kv->backend && backend_kv_addresses) {
        (void)backend_kv_addresses->release(*sequence.kv->backend);
    }
    if (text_kv_addresses) { (void)text_kv_addresses->release(sequence.kv->text); }
    sequence.kv.reset();
    if (host_kv_extents) { (void)host_kv_extents->release_unreferenced(); }
}


} // namespace ninfer::models::context
