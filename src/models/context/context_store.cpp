#include "models/context/context_store.h"
#include "models/context/planning/context_work.h"

#include "artifact/host_residency.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/startup.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::context {
namespace {

// The Host tiers are pinned at startup and the kernel cannot page them
// out. Pinning more than the machine can spare does not fail here but later, as an OOM kill of
// the server or of something else (Qwen3.8-Flash-Next already pins its routed experts). Refuse
// to start when the tiers would leave less than max(4 GiB, 5 % of RAM) available, and say how
// much fits. NINFER_HOST_TIER_RAM_GUARD=0 disables the check.
void require_host_tier_fits_ram(std::uint64_t state_bytes, std::uint64_t kv_bytes) {
    const std::uint64_t pinned = state_bytes + kv_bytes;
    if (pinned == 0) { return; }
    if (const char* guard = std::getenv("NINFER_HOST_TIER_RAM_GUARD");
        guard != nullptr && std::string_view(guard) == "0") {
        return;
    }
    // Free CMA counts in MemAvailable but cannot be page-locked.
    const artifact::HostMemInfo memory = artifact::read_host_meminfo();
    const std::uint64_t available =
        memory.available > memory.cma_free ? memory.available - memory.cma_free : 0;
    if (memory.available == 0 || memory.total == 0) { return; }
    const std::uint64_t reserve = std::max<std::uint64_t>(4ULL << 30, memory.total / 20U);
    if (available >= pinned + reserve) { return; }
    const std::uint64_t fits =
        available > reserve + state_bytes ? available - reserve - state_bytes : 0;
    using artifact::gib_text;
    throw std::invalid_argument(
        "the Host context tiers would pin " + gib_text(pinned) + " of RAM (state " +
        gib_text(state_bytes) + ", KV " + gib_text(kv_bytes) + ") but only " + gib_text(available) +
        " are available outside CMA and " + gib_text(reserve) +
        " must stay free: lower --host-kv-mib (at most " + std::to_string(fits >> 20) +
        " MiB with these state slots) or --host-state-slots, or set "
        "NINFER_HOST_TIER_RAM_GUARD=0 to skip this check");
}

std::uint32_t normalized_private_capacity(const ContextCacheOptions& options) {
    if (!options.max_private_continuations || *options.max_private_continuations == 0) {
        throw std::logic_error("context cache private capacity is not normalized");
    }
    return *options.max_private_continuations;
}

} // namespace

ContextStore::ContextStore(FamilyTraits traits_in, const ContextStoreOptions& options,
                           DeviceContext& device_in, DeviceContext* peer_device_in)
    : device(device_in), peer_device(peer_device_in), traits(std::move(traits_in)),
      capacity(options.capacity), kv_capacity(options.kv_capacity),
      max_concurrency(options.max_concurrency), context_cache(options.context_cache),
      continuation_capacity(normalized_private_capacity(options.context_cache)),
      shared_prefix_capacity(options.context_cache.max_shared_prefixes.value_or(0)),
      prefill_chunk(options.prefill_chunk), kv_lease_window_tokens(options.kv_lease_window_tokens),
      draft_window(options.draft_window), mtp_drafts(options.mtp_drafts),
      speculative_backend(options.speculative_backend), kv_storage(options.kv_storage),
      causal_scoring(options.causal_scoring), grammar_masks(device_in, options.max_concurrency),
      continuation_states(continuation_capacity), continuation_slots(continuation_capacity),
      shared_prefix_states(shared_prefix_capacity), shared_prefix_slots(shared_prefix_capacity),
      context_source_ready_(device_in), context_completion_(device_in),
      context_transfer_timers_{CudaEventTimer(device_in, device_in.transfer_stream),
                               CudaEventTimer(device_in, device_in.transfer_stream),
                               CudaEventTimer(device_in, device_in.transfer_stream)} {
    active_continuations.fill(continuation_capacity);
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) { lane_epochs[lane] = 1; }
}

ContextStore::~ContextStore() = default;

std::shared_ptr<const MediaControl> ContextStore::plan_media(const PreparedPromptData&) const {
    return nullptr;
}

void ContextStore::size_elastic_kv(std::uint32_t, std::uint32_t, std::uint32_t) {}

void ContextStore::trim_host_kv() {
    text_kv_pool.pages->trim_host_backing();
    if (backend_kv_pool.pages != nullptr) { backend_kv_pool.pages->trim_host_backing(); }
}

void ContextStore::open_stores(KVPool text, KVPool backend,
                               const StartupObserver& startup_observer) {
    if (text.pages == nullptr || text.tables == nullptr || !state_images ||
        (backend.pages == nullptr) != (backend.tables == nullptr)) {
        throw std::logic_error("context store opened without its pools");
    }
    if (!context_cache.max_private_continuations || !context_cache.max_shared_prefixes) {
        throw std::logic_error("context cache options are not normalized");
    }
    text_kv_pool    = text;
    backend_kv_pool = backend;
    if (peer_device != nullptr) {
        const ScopedCurrentDevice scope(peer_device->device);
        peer_context_completion_.emplace(*peer_device);
    }
    const std::uint64_t address_capacity64 =
        static_cast<std::uint64_t>(*context_cache.max_private_continuations) +
        *context_cache.max_shared_prefixes;
    if (address_capacity64 == 0 || address_capacity64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("KV address-space capacity exceeds uint32");
    }
    // One unpublished descriptor is reserved for the single in-flight active-capture snapshot.
    // Published private/shared address spaces remain bounded by P + S; the transaction slot lets a
    // full shared catalog replace one entry without releasing the old checkpoint before the new
    // snapshot has been prepared.
    if (address_capacity64 == std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("KV transaction address capacity exceeds uint32");
    }
    const auto address_capacity      = static_cast<std::uint32_t>(address_capacity64 + 1U);
    const auto logical_page_capacity = [&](const DeviceKVPagePool& pool) {
        const HostKVPageLayout host_layout =
            plan_host_kv_page_layout(pool.geometry(), pool.host_replicas());
        const std::uint64_t host_pages =
            context_cache.host_kv_capacity_bytes / host_layout.page_stride;
        const std::uint64_t total = static_cast<std::uint64_t>(pool.capacity_pages()) + host_pages;
        if (total > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("logical KV page capacity exceeds uint32");
        }
        return static_cast<std::uint32_t>(total);
    };

    text_host_kv_page_stride =
        plan_host_kv_page_layout(text.pages->geometry(), text.pages->host_replicas()).page_stride;
    text_kv_pages =
        std::make_unique<LogicalKVPageStore>(*text.pages, logical_page_capacity(*text.pages));
    text_kv_addresses = std::make_unique<KVAddressSpaceStore>(
        *text_kv_pages, *text.tables, address_capacity, text.tables->logical_page_capacity());
    const std::uint64_t host_state_bytes =
        static_cast<std::uint64_t>(state_images->host_layout().image_bytes) *
        context_cache.host_state_slots;
    require_host_tier_fits_ram(host_state_bytes, context_cache.host_kv_capacity_bytes);
    if (context_cache.host_state_slots != 0) {
        StartupPhaseScope host_state_phase(startup_observer, StartupPhase::HostStatePin,
                                           StartupProgressUnit::Bytes, host_state_bytes);
        host_state_images = std::make_unique<HostStatePool>(state_images->host_layout(),
                                                            context_cache.host_state_slots);
        host_state_phase.complete(host_state_bytes, host_state_bytes);
    }
    const std::uint64_t logical_state_capacity =
        static_cast<std::uint64_t>(state_images->slot_count()) + context_cache.host_state_slots;
    if (logical_state_capacity > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("logical StateImage capacity exceeds uint32");
    }
    state_store = std::make_unique<StateImageStore>(
        *state_images, host_state_images.get(), static_cast<std::uint32_t>(logical_state_capacity));
    pressure_private_owner_scratch_.resize(continuation_capacity);
    pressure_shared_owner_scratch_.resize(shared_prefix_capacity);
    pressure_private_drop_scratch_.resize(continuation_capacity);
    const std::size_t pressure_checkpoint_capacity =
        2U + context_cache.max_long_anchors_per_continuation.value_or(0U);
    for (auto& dropped : pressure_private_drop_scratch_) {
        dropped.reserve(pressure_checkpoint_capacity);
    }
    pressure_state_scratch_.reserve(static_cast<std::size_t>(logical_state_capacity));

    if (backend.pages != nullptr) {
        backend_host_kv_page_stride =
            plan_host_kv_page_layout(backend.pages->geometry(), backend.pages->host_replicas())
                .page_stride;
        backend_kv_pages = std::make_unique<LogicalKVPageStore>(
            *backend.pages, logical_page_capacity(*backend.pages));
        backend_kv_addresses = std::make_unique<KVAddressSpaceStore>(
            *backend_kv_pages, *backend.tables, address_capacity,
            backend.tables->logical_page_capacity());
    }
    pressure_text_page_scratch_.resize(text_kv_pages->capacity());
    pressure_text_selected_pages_.reserve(text_kv_pages->capacity());
    if (backend_kv_pages) {
        pressure_backend_page_scratch_.resize(backend_kv_pages->capacity());
        pressure_backend_selected_pages_.reserve(backend_kv_pages->capacity());
    }
    if (context_cache.host_kv_capacity_bytes != 0) {
        std::vector<HostKVPageLayout> layouts;
        layouts.push_back(
            plan_host_kv_page_layout(text.pages->geometry(), text.pages->host_replicas()));
        if (backend.pages != nullptr) {
            HostKVPageLayout backend_layout =
                plan_host_kv_page_layout(backend.pages->geometry(), backend.pages->host_replicas());
            if (backend_layout != layouts.front()) { layouts.push_back(std::move(backend_layout)); }
        }
        const auto host_kv_bytes = static_cast<std::uint64_t>(context_cache.host_kv_capacity_bytes);
        StartupPhaseScope host_kv_phase(startup_observer, StartupPhase::HostKvPin,
                                        StartupProgressUnit::Bytes, host_kv_bytes);
        host_kv_arena = std::make_unique<HostKVArena>(
            context_cache.host_kv_capacity_bytes,
            std::span<const HostKVPageLayout>(layouts.data(), layouts.size()));
        host_kv_phase.complete(host_kv_bytes, host_kv_bytes);
        std::size_t minimum_stride = layouts.front().page_stride;
        for (const HostKVPageLayout& layout : layouts) {
            minimum_stride = std::min(minimum_stride, layout.page_stride);
        }
        const std::size_t extent_capacity = context_cache.host_kv_capacity_bytes / minimum_stride;
        if (extent_capacity > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("Host KV extent capacity exceeds uint32");
        }
        if (extent_capacity != 0) {
            host_kv_extents = std::make_unique<HostKVExtentStore>(
                *host_kv_arena, static_cast<std::uint32_t>(extent_capacity));
        }
    }

    const std::size_t ledger_capacity = static_cast<std::size_t>(capacity) + 1ULL;
    for (SequenceState& sequence : continuation_states) {
        sequence.ledger.reserve(ledger_capacity);
        sequence.prefix_identity.reserve(ledger_capacity, traits.geometry);
        sequence.prefix_digests.reserve(ledger_capacity);
        sequence.long_anchors.reserve(context_cache.max_long_anchors_per_continuation.value_or(0));
        // One retained shared resume source can coexist with every fixed per-request candidate.
        sequence.shared_prefix_references.reserve(8U);
    }
    materialization_ledger_.reserve(ledger_capacity);
    materialization_identity_.reserve(ledger_capacity, traits.geometry);
    materialization_prefix_digests_.reserve(ledger_capacity);
}

void ContextStore::close_stores() noexcept {
    context_transaction_.emplace<std::monostate>();
    pending_transaction_.reset();
    for (RequestControl& request : requests) { request.prefill.reset(); }
    shared_prefix_states.clear();
    continuation_states.clear();
    disk_read_buffer.reset();
    disk_state_scratch.reset();
    disk_kv.reset();
    state_store.reset();
    host_state_images.reset();
    state_images.reset();
    host_kv_extents.reset();
    backend_kv_addresses.reset();
    backend_kv_pages.reset();
    text_kv_addresses.reset();
    text_kv_pages.reset();
    host_kv_arena.reset();
    text_kv_pool    = {};
    backend_kv_pool = {};
}

void ContextStore::record_context_completion() {
    context_completion_.record(device.transfer_stream);
    if (peer_context_completion_) {
        peer_context_completion_->record(peer_device->transfer_stream);
    }
}

bool ContextStore::context_completion_ready() const {
    return context_completion_.ready() &&
           (!peer_context_completion_ || peer_context_completion_->ready());
}

void ContextStore::synchronize_context_completion() const {
    context_completion_.synchronize();
    if (peer_context_completion_) { peer_context_completion_->synchronize(); }
}

void ContextStore::synchronize_context_transfer_streams() const {
    if (device.transfer_stream != nullptr) { (void)cudaStreamSynchronize(device.transfer_stream); }
    if (peer_device != nullptr && peer_device->transfer_stream != nullptr) {
        (void)cudaStreamSynchronize(peer_device->transfer_stream);
    }
}

void ContextStore::start_context_transfer_timer(runtime::ContextResourceClass resource) {
    context_transfer_timers_[context_resource_index(resource)].start();
}

void ContextStore::stop_context_transfer_timer(runtime::ContextResourceClass resource) {
    context_transfer_timers_[context_resource_index(resource)].record_stop();
}

runtime::ContextTransferObservation ContextStore::context_transfer_observation(
    runtime::ContextResourceClass resource, runtime::ContextTransferDirection direction,
    TransferWork work, std::uint32_t page_count, std::uint64_t state_images) const {
    const double elapsed_ns =
        static_cast<double>(
            context_transfer_timers_[context_resource_index(resource)].elapsed_ms()) *
        1'000'000.0;
    const std::uint64_t measured_ns =
        elapsed_ns >= static_cast<double>(std::numeric_limits<std::uint64_t>::max())
            ? std::numeric_limits<std::uint64_t>::max()
            : std::max<std::uint64_t>(1, static_cast<std::uint64_t>(elapsed_ns + 0.5));
    return runtime::ContextTransferObservation{
        .resource  = resource,
        .direction = direction,
        .units =
            resource == runtime::ContextResourceClass::State ? state_images : work.payload_bytes,
        .page_count = page_count,
        .work       = work,
        .elapsed_ns = measured_ns,
    };
}

} // namespace ninfer::models::context
