#pragma once

// The physical context store of a family's Program: KV address spaces and StateImages of the
// running, retained and shared sequences, their Host and disk tiers, the planning of admissions
// under pressure and the transactions that move contexts. Its rules do not depend on the model.
// A family's ProgramImpl derives from it and supplies the execution of the model (the hooks at the
// head of the class); what differs in the rules themselves is in FamilyTraits. The Engine reaches
// it through Program (program.h).
//
// Definitions: planning/ (request plans, pressure, checkpoint recovery), transactions/
// (materialization, capture, commit) and storage/ (sequences, leases, disk tier).

#include "core/device.h"
#include "core/disk_kv_cache.h"
#include "core/host_kv_arena.h"
#include "core/series_drafter.h"
#include "models/context/grammar_masks.h"
#include "models/context/planning/plan_types.h"
#include "models/context/planning/resource_projection.h"
#include "models/context/program.h"
#include "models/context/prompt.h"
#include "models/context/sequence_state.h"
#include "models/context/storage/host_kv_store.h"
#include "models/context/storage/kv_store.h"
#include "models/context/storage/prefix_identity.h"
#include "models/context/storage/state_store.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::models::context {

using ContractAccess = RuntimeContractAccess;

// The Backend (MTP) KV holds one position less than the Text KV.
[[nodiscard]] inline std::uint32_t backend_frontier_at(SpeculativeBackend backend,
                                                       std::uint32_t main_frontier) noexcept {
    if (backend == SpeculativeBackend::Mtp) { return main_frontier == 0 ? 0U : main_frontier - 1U; }
    return 0U;
}

// What differs between the families in the store's own rules.
struct FamilyTraits {
    // The positions the prompts carry.
    PromptGeometry geometry = PromptGeometry::Sequential;
    // The MTP column before a media item reads its first embedding, so an item's prefill work
    // starts one token earlier under MTP.
    bool mtp_reads_media = false;
    // A prefill chunk holds at most one media item: each item adds a chunk to the service work.
    bool media_splits_prefill = false;
    // The media payloads stay with the prompt until their encode, so a prompt with media can go
    // back to the queue when its admission finds the pools exhausted; otherwise that request fails.
    bool requeues_media = false;
    // The disk tier keeps conversations with media (their identity names the items).
    bool saves_media = false;
    // Part of the prefix identity of a checkpoint, beside the speculation and the KV storage.
    std::uint32_t identity_tag = 0;
    // Part of the disk tier's layout key: what else its records depend on.
    std::string disk_key;
};

// The numbers the store is built with, from the family's sequence plan.
struct ContextStoreOptions {
    std::uint32_t capacity        = 0;
    std::uint32_t kv_capacity     = 0;
    std::uint32_t max_concurrency = 0;
    ContextCacheOptions context_cache;
    std::uint32_t prefill_chunk          = 0;
    std::uint32_t kv_lease_window_tokens = 0; // EngineOptions::kv_lease_window_tokens
    // The widest verified window past its anchor: every plan and lease is sized for it.
    std::uint32_t draft_window = 0;
    // MTP: the drafts the MTP layer proposes each round.
    std::uint32_t mtp_drafts               = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage{};
    bool causal_scoring = false;
};

class ContextStore {
protected:
    struct MaterializationTransaction;

    // ---- What the family supplies -------------------------------------------------------------
    // Execution. Each works on lanes the store has admitted and mapped.
    //
    // The control state of a lane at the start of a request, on the compute streams:
    // reset_prefill_controls rewinds the workspace and the position scalars for a prompt that
    // starts from nothing, install_request uploads the request's sampling configuration, its
    // penalty counts and the scalars that follow from the prompt.
    virtual void reset_prefill_controls()                            = 0;
    virtual void install_request(SequenceState& sequence, RequestControl& request,
                                 const AdmissionCandidateImpl& plan) = 0;
    // One prefill step, one decode round, and the settlement of a round's accepted tokens.
    [[nodiscard]] virtual runtime::PrefillStepResult
    advance_prefill_raw(std::uint32_t lane, runtime::ExecutionTiming* failed_timing) = 0;
    [[nodiscard]] virtual runtime::BatchedGeneratedRound
    decode_raw(std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
               runtime::ExecutionTiming* failed_timing) = 0;
    [[nodiscard]] virtual runtime::ExecutionTiming resolve_pending_raw(
        std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
        std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled,
        std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
        runtime::ExecutionTiming* failed_timing) = 0;
    // Waits for rank 1 and then rank 0; at width 1 only rank 0. Throws std::runtime_error when a
    // captured exchange of the retired work timed out: the two ranks' results diverged.
    virtual void synchronize_devices() const = 0;
    // Uploads the active sequence's Text and backend KV execution rows into the prefill control
    // scalars of every rank.
    virtual void publish_kv_rows(const SequenceState& sequence) = 0;

    // Prompts and their media. validate_prompt refuses (std::invalid_argument) a prompt outside
    // the model's token domain or with media the Program cannot run. plan_media checks the items
    // against the Vision workspace once per request and returns what the prefill needs of them
    // again (may be null). start_media_prefill runs once the prompt belongs to the request,
    // before its first step: with `prefill.media` it makes `prefill.vision`, without it no item
    // is left to encode and the payloads may go.
    virtual void validate_prompt(const PreparedPromptData& prompt) const = 0;
    [[nodiscard]] virtual std::shared_ptr<const MediaControl>
    plan_media(const PreparedPromptData& prompt) const;
    virtual void start_media_prefill(RequestControl::Prefill& prefill) = 0;

    // A KV backing that follows its live pages and gives the memory to the routed-expert cache:
    // whether there is one, the expert columns it lends now, its size before a prompt maps
    // `text_tokens` and `backend_tokens` (and decodes up to `output_tokens`), and the return of
    // what the packed pages no longer need. Without one the Device pools are fixed.
    [[nodiscard]] virtual bool elastic_kv() const noexcept { return false; }

    [[nodiscard]] virtual std::int32_t elastic_expert_columns() const noexcept { return 0; }

    virtual void size_elastic_kv(std::uint32_t text_tokens, std::uint32_t backend_tokens,
                                 std::uint32_t output_tokens);

    virtual void shrink_elastic_kv() {}

    // Active KV in RAM: releases the RAM of the Host planes above the live extent.
    virtual void trim_host_kv();

public:
    struct PressureRecoveryScratch {
        struct StatePlacement {
            StateImageHandle state;
            bool device = false;
            bool host   = false;
        };

        struct OwnerProjection {
            const SequenceState* sequence    = nullptr;
            const SharedPrefixState* shared  = nullptr;
            const PressureDecision* decision = nullptr;
            runtime::PlanningOwnerId owner;
        };

        struct CheckpointProjection {
            CheckpointSummary checkpoint;
            StateImageHandle state;
            bool survives = true;
        };

        std::vector<StatePlacement> state_placements;
        std::vector<OwnerProjection> owners;
        std::vector<CheckpointProjection> checkpoints;
        std::vector<std::optional<runtime::CheckpointRecoveryAlternativeWork>> direct_work;
        ContinuationSummary continuation_summary;
    };

    // `peer_device` is rank 1's device at tensor-parallel width 2, null on one device.
    ContextStore(FamilyTraits traits, const ContextStoreOptions& options, DeviceContext& device,
                 DeviceContext* peer_device);
    virtual ~ContextStore();
    ContextStore(const ContextStore&)            = delete;
    ContextStore& operator=(const ContextStore&) = delete;

    // ---- Program calls that only the family can answer (documented in program.h) --------------
    [[nodiscard]] virtual std::vector<float> causal_score(PreparedPromptData&& prompt,
                                                          std::uint32_t first_target) = 0;
    [[nodiscard]] virtual runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing)                     = 0;
    [[nodiscard]] virtual bool sampling_bypass_hooks() const noexcept                 = 0;
    [[nodiscard]] virtual ExpertCacheRuntimeStats expert_cache_stats() const noexcept = 0;
    [[nodiscard]] virtual MemorySummary memory_summary() const noexcept               = 0;
    virtual void reset_memory_peaks() noexcept                                        = 0;
    [[nodiscard]] virtual const TpTransportStatus& tp_transport() const noexcept      = 0;
    [[nodiscard]] virtual bool peer_exchange_timed_out() const noexcept               = 0;
    virtual std::string recover_peer_transport()                                      = 0;

    // ---- The store, as Program uses it --------------------------------------------------------
    [[nodiscard]] RequestBasePlan plan_request(const PreparedPromptData& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] std::optional<AdmissionCandidate> inspect_admission(
        const PreparedPromptData& prompt, const RequestBasePlan& base, runtime::LaneId destination,
        const ContinuationHandle* source, const SharedPrefixHandle* shared_source,
        std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source);
    [[nodiscard]] std::optional<AdmissionCandidate>
    seal_materialization(const AdmissionCandidate& admission, const PreparedPromptData& prompt,
                         std::span<const ContinuationHandle* const> pressure_owners,
                         std::span<const runtime::PlanningOwnerId> pressure_owner_ids,
                         std::span<const PressureDecision* const> pressure_options,
                         std::span<const SharedPrefixHandle* const> shared_pressure_owners,
                         std::span<const runtime::PlanningOwnerId> shared_pressure_owner_ids,
                         std::span<const PressureDecision* const> shared_pressure_options);
    [[nodiscard]] std::unique_ptr<CapturePressureCandidateImpl>
    make_capture_physical_candidate(const CaptureAssessment& assessment) const;
    void select_shared_captures(AdmissionCandidate& candidate, const PreparedPromptData& prompt,
                                std::span<const std::uint32_t> frontiers);
    [[nodiscard]] runtime::PrefillWork
    shared_capture_split_prefill_work(const AdmissionCandidate& candidate,
                                      const PreparedPromptData& prompt,
                                      std::span<const std::uint32_t> frontiers);
    [[nodiscard]] runtime::PreflightStatus
    revalidate_materialization(const AdmissionCandidate& plan,
                               const PreparedPromptData& prompt) const;
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_materialization(AdmissionCandidate&& plan, PreparedPromptData&& prompt,
                            runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool
    persistent_backfill_safe(const RequestBasePlan& blocked_head,
                             const AdmissionCandidate& candidate,
                             std::span<const SequenceHandle> persistent_borrowers) const;
    [[nodiscard]] ContextTransactionProgress
    progress_context_transaction(runtime::CancellationFlagView cancellation);
    void finalize_context_transaction() noexcept;
    [[nodiscard]] bool has_context_transaction() const noexcept;
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing,
                                                  runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] CaptureAssessment
    inspect_capture(const CaptureOffer& offer, const SharedPrefixHandle* exact_shared,
                    const SharedPrefixHandle* replacement,
                    std::optional<runtime::CheckpointRef> private_replacement,
                    bool permit_shared_publication) const;
    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const ContinuationHandle& owner,
                             runtime::CheckpointRef checkpoint) const;
    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const SharedPrefixHandle& owner,
                             runtime::CheckpointRef checkpoint) const;
    [[nodiscard]] bool shared_capture_matches(const CaptureOffer& offer,
                                              const SharedPrefixHandle& shared) const;
    void skip_capture(CaptureOffer&& offer);
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_active_capture(CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
                           const SharedPrefixHandle* replacement,
                           std::optional<runtime::CheckpointRef> private_replacement,
                           bool permit_shared_publication,
                           runtime::CancellationFlagView cancellation);
    [[nodiscard]] runtime::ContextTransactionReserveStatus reserve_active_capture_with_pressure(
        CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
        const SharedPrefixHandle* replacement,
        std::optional<runtime::CheckpointRef> private_replacement, bool permit_shared_publication,
        CapturePressureCandidate&& pressure, runtime::CancellationFlagView cancellation);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing,
                                      runtime::TokenMaskProvider* masks = nullptr);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending,
                                      std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation observation,
                                      runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] FinishResult finish_cancelled(SequenceHandle sequence) noexcept;
    [[nodiscard]] FinishResult finish_terminal(SequenceHandle sequence, bool cancelled) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    [[nodiscard]] ReleaseResult release_continuation(ContinuationHandle&& continuation) noexcept;
    [[nodiscard]] std::optional<ContinuationSummary>
    drop_continuation_anchor(const ContinuationHandle& continuation,
                             runtime::CheckpointRef anchor) noexcept;
    [[nodiscard]] ReleaseResult release_shared_prefix(SharedPrefixHandle&& shared) noexcept;
    void fail_all_cleanup() noexcept;
    // The pools' capacity, and the part of it new commitments may plan on: the capacity less the
    // next lease growth of every running request (active_lease_growth_pages()).
    [[nodiscard]] PhysicalResources physical_capacity() const noexcept;
    [[nodiscard]] PhysicalResources admission_capacity() const noexcept;
    [[nodiscard]] bool isolated_request_feasible(const RequestBasePlan& base) const noexcept;

    [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
        return resource_revision_;
    }

    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;

    [[nodiscard]] SpeculativeTotals speculative_totals() const noexcept {
        return speculative_totals_;
    }

    [[nodiscard]] std::optional<std::uint32_t>
    device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                      std::uint32_t forced_span_tokens) const noexcept;
    [[nodiscard]] std::optional<DeviceKVLeaseShortfall>
    device_kv_lease_shortfall(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool resume_device_kv_lease(SequenceHandle sequence) noexcept;
    [[nodiscard]] DeviceKVPages
    retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept;
    [[nodiscard]] DeviceKVPages
    retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept;
    [[nodiscard]] DeviceKVPages idle_device_kv_pages(const ContinuationHandle& continuation) const;
    [[nodiscard]] DeviceKVPages idle_device_kv_pages(const SharedPrefixHandle& shared) const;
    [[nodiscard]] DeviceKVPages idle_device_kv_pages(const SequenceKVBundle& kv) const;
    [[nodiscard]] std::vector<DeviceKVPages>
    releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                               std::span<const SharedPrefixHandle* const> shared) const;
    [[nodiscard]] DeviceKVPages device_kv_available_pages() const noexcept;
    // Pages the running requests' leases take at their next growth: one window each, up to the
    // request's ceiling.
    [[nodiscard]] DeviceKVPages active_lease_growth_pages() const noexcept;

    // A running request's entitlements now and after that next growth.
    struct LeaseGrowth {
        DeviceKVPages held;
        DeviceKVPages reach;
    };

    [[nodiscard]] std::optional<LeaseGrowth> active_lease_growth(std::uint32_t lane) const noexcept;
    [[nodiscard]] std::optional<ContinuationSummary>
    demote_retained_kv_for_lease(const ContinuationHandle& continuation,
                                 DeviceKVPages needed) noexcept;
    [[nodiscard]] std::optional<SharedPrefixSummary>
    demote_retained_shared_kv_for_lease(const SharedPrefixHandle& shared,
                                        DeviceKVPages needed) noexcept;
    [[nodiscard]] bool idle_device_kv_offload() const noexcept;
    [[nodiscard]] std::optional<std::size_t>
    idle_device_kv_host_bytes(const ContinuationHandle& continuation) const noexcept;
    [[nodiscard]] std::size_t host_kv_free_bytes() const noexcept;
    DeviceKVCompaction compact_device_kv();

    // Disk tier (storage/disk_kv.cpp).
    void initialize_disk_cache();
    DiskCacheSave disk_cache_save_one(const std::function<bool()>& abort);
    DiskCacheSave disk_cache_save(std::uint32_t slot, const std::function<bool()>& abort);
    void disk_synchronize() const;
    [[nodiscard]] std::string disk_cache_status() const;
    // At the first step of a root prefill: loads the longest saved checkpoint the prompt begins
    // with (KV, MTP KV, StateImage) and moves the cursor there. Returns the tokens loaded (0:
    // none).
    std::uint32_t disk_cache_resume(SequenceState& sequence, RequestControl& request);
    [[nodiscard]] std::uint32_t disk_resume_tokens(const PreparedPromptData& prompt);

    DeviceContext& device;
    // Rank 1's device at tensor-parallel width 2, else null.
    DeviceContext* const peer_device;
    const FamilyTraits traits;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const ContextCacheOptions context_cache;
    const std::uint32_t continuation_capacity;
    const std::uint32_t shared_prefix_capacity;
    const std::uint32_t prefill_chunk;
    const std::uint32_t kv_lease_window_tokens;
    const std::uint32_t draft_window;
    const std::uint32_t mtp_drafts;
    const SpeculativeBackend speculative_backend;
    const KvCacheStorage kv_storage;
    const bool causal_scoring;

    // The family's page pools and execution tables, bound by open_stores: the Text KV and, with
    // MTP, the Backend KV (null without it).
    struct KVPool {
        DeviceKVPagePool* pages      = nullptr;
        KVExecutionTablePool* tables = nullptr;
    };

    KVPool text_kv_pool;
    KVPool backend_kv_pool;

    std::unique_ptr<HostKVArena> host_kv_arena;
    std::unique_ptr<LogicalKVPageStore> text_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> text_kv_addresses;
    std::unique_ptr<LogicalKVPageStore> backend_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> backend_kv_addresses;
    std::unique_ptr<HostKVExtentStore> host_kv_extents;
    std::size_t text_host_kv_page_stride    = 0;
    std::size_t backend_host_kv_page_stride = 0;
    std::unique_ptr<StateImageDevicePool> state_images;
    std::unique_ptr<HostStatePool> host_state_images;
    std::unique_ptr<StateImageStore> state_store;
    // Disk tier (storage/disk_kv.cpp): null when off. The pinned scratch holds one Host
    // StateImage, the read buffer two resume read-ahead chunks.
    std::unique_ptr<DiskKVCache> disk_kv;
    std::optional<PinnedHostBuffer> disk_state_scratch;
    std::optional<PinnedHostBuffer> disk_read_buffer;

    // Per continuation slot: the slot generation and the frontier last handed to the disk.
    struct DiskSaved {
        std::uint64_t generation = 0;
        std::uint32_t frontier   = 0;
        std::uint64_t digest     = 0; // xxh64 of the tokens up to `frontier`
    };

    std::vector<DiskSaved> disk_saved;

    // The token masks of the constrained rows and of the script mask, which the family's sampling
    // reads (rank 0).
    GrammarMasks grammar_masks;
    ::ninfer::spec::NumberTokens number_tokens; // Program::install_number_tokens; empty without

    std::vector<SequenceState> continuation_states;
    std::vector<ContinuationSlot> continuation_slots;
    std::vector<SharedPrefixState> shared_prefix_states;
    std::vector<SharedPrefixSlot> shared_prefix_slots;
    std::array<std::uint32_t, kMaximumConcurrency> active_continuations{};
    std::array<RequestControl, kMaximumConcurrency> requests;
    std::array<std::uint64_t, kMaximumConcurrency> lane_epochs{};

protected:
    friend struct PressurePlanningSessionImpl;

    // Creates the stores over the family's `text` and `backend` pools and the StateImage pool
    // (`state_images`, already made, with its tensor-parallel mirror attached), pins the Host
    // tiers and reserves the Host records. Called once from the family's constructor.
    void open_stores(KVPool text, KVPool backend, const StartupObserver& startup_observer);
    // Drops every sequence, transaction and store, in the order their capabilities need. The
    // family calls it before the pools go away (StoreScope), when the devices are idle.
    void close_stores() noexcept;

    // Closes the stores when it is destroyed: a member of the family's Program declared right
    // after the pools the stores index, so that it also covers a constructor that throws.
    class StoreScope {
    public:
        explicit StoreScope(ContextStore& store) noexcept : store_(store) {}

        ~StoreScope() { store_.close_stores(); }

        StoreScope(const StoreScope&)            = delete;
        StoreScope& operator=(const StoreScope&) = delete;

    private:
        ContextStore& store_;
    };

    // The part of a checkpoint's shortlist key that names what its KV and state depend on beside
    // the tokens.
    [[nodiscard]] std::uint32_t checkpoint_identity_tag() const noexcept {
        return static_cast<std::uint32_t>(speculative_backend) |
               (static_cast<std::uint32_t>(kv_storage) << 16U) | traits.identity_tag;
    }

    void advance_resource_revision() noexcept {
        if (++resource_revision_.value == 0) { ++resource_revision_.value; }
    }

    runtime::ProgramResourceRevision resource_revision_{.value = 1};
    SpeculativeTotals speculative_totals_;
    std::uint32_t pressure_planning_generation_ = 0;
    bool pressure_planning_active_              = false;

    struct PressurePageScratchSlot {
        std::uint32_t generation     = 0;
        std::uint32_t selected_index = std::numeric_limits<std::uint32_t>::max();
        std::uint64_t host_group     = 0;
        bool projected               = false;
        bool device                  = false;
        bool host                    = false;
        bool pressure_targeted       = false;
    };

    struct PressureSelectedPage {
        LogicalKVPageHandle page;
        std::uint32_t references = 0;
    };

    struct PressureSelectedState {
        StateImageHandle state;
        bool device = false;
        bool host   = false;
    };

    mutable std::uint32_t pressure_page_scratch_generation_ = 0;
    mutable std::vector<PressurePageScratchSlot> pressure_text_page_scratch_;
    mutable std::vector<PressurePageScratchSlot> pressure_backend_page_scratch_;
    mutable std::vector<PressureSelectedPage> pressure_text_selected_pages_;
    mutable std::vector<PressureSelectedPage> pressure_backend_selected_pages_;
    mutable std::vector<std::uint8_t> pressure_private_owner_scratch_;
    mutable std::vector<std::uint8_t> pressure_shared_owner_scratch_;
    mutable std::vector<std::vector<runtime::CheckpointRef>> pressure_private_drop_scratch_;
    mutable std::vector<PressureSelectedState> pressure_state_scratch_;

    void begin_pressure_page_scratch() const noexcept;
    [[nodiscard]] PressurePageScratchSlot& pressure_page_scratch(const LogicalKVPageStore& store,
                                                                 LogicalKVPageHandle page) const;
    [[nodiscard]] const PressurePageScratchSlot*
    find_pressure_page_scratch(const LogicalKVPageStore& store, LogicalKVPageHandle page) const;

    struct MaterializationSourceProtection {
        struct StateOwnershipCandidate {
            StateImageHandle state;
            std::uint32_t source_checkpoint_references = 0;
        };

        std::optional<std::uint32_t> private_source_index;
        bool consumed_private_source = false;
        std::optional<StateImageHandle> state;
        std::uint32_t consumed_state_references = 0;
        bool state_fork_required                = false;
        std::vector<StateOwnershipCandidate> state_ownership_candidates;
        // StateImages that the consumed source drops and another owner still references, with the
        // source's dropped checkpoint references.
        std::vector<StateOwnershipCandidate> released_state_candidates;
        std::optional<KVAddressSpaceHandle> text;
        std::uint32_t text_pages          = 0;
        std::uint32_t text_transfer_pages = 0;
        bool text_prefix_fork_required    = false;
        std::optional<KVAddressSpaceHandle> backend;
        std::uint32_t backend_pages          = 0;
        std::uint32_t backend_transfer_pages = 0;
        bool backend_prefix_fork_required    = false;
    };

    struct PendingTransaction {
        std::uint64_t id = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<std::uint64_t, kMaximumConcurrency> epochs{};
        std::size_t size = 0;
    };

    std::optional<PendingTransaction> pending_transaction_;
    std::uint64_t next_transaction_id_ = 1;

    enum class PressureTransitionPhase : std::uint8_t {
        HostReleases,
        CopyPreparation,
        CopiesInFlight,
        CopyPublication,
        Committed,
    };

    struct PressureTransition {
        PressureTransitionPhase phase = PressureTransitionPhase::HostReleases;
        std::array<TransferWork, 3> transfer_work{};
        std::array<std::uint32_t, 3> transfer_pages{};
        std::uint64_t state_images = 0;
        std::uint8_t timer_mask    = 0;
    };

    struct MaterializationTransaction {
        struct KVRestorePage {
            LogicalKVPageHandle logical;
            HostKVExtentCapability extent;
            std::uint32_t extent_page = 0;
        };

        struct PressureWork {
            struct StateChangeWork {
                std::optional<StateImageTransfer> transfer;
                bool host_released = false;
            };

            struct KVChangeWork {
                std::vector<LogicalKVPageHandle> pages;
                std::vector<DeviceKVPageHandle> sources;
                std::optional<HostKVExtentReservation> backup;
                bool host_released = false;
            };

            PressureDecision option;
            std::uint32_t continuation_index      = 0;
            std::uint64_t continuation_generation = 0;
            bool shared_owner                     = false;
            std::vector<StateChangeWork> state_changes;
            std::vector<KVChangeWork> main_kv_changes;
            std::vector<KVChangeWork> backend_kv_changes;
            PhysicalDelta committed_delta;
            bool submitted                 = false;
            bool completed                 = false;
            bool checkpoint_drop_published = false;
            bool mutation_published        = false;
            std::uint64_t spill_pages      = 0;
        };

        std::uint64_t id = 0;
        runtime::LaneId destination;
        bool has_source                        = false;
        bool has_shared_source                 = false;
        runtime::PrivateSourceMode source_mode = runtime::PrivateSourceMode::ConsumeToActive;
        std::uint32_t source_index             = 0;
        std::uint64_t source_generation        = 0;
        std::uint32_t shared_source_index      = 0;
        std::uint64_t shared_source_generation = 0;
        std::optional<MaterializationSourceResult> source_result;
        std::optional<MaterializationSharedSourceResult> shared_source_result;
        std::vector<std::uint32_t> victim_indices;
        std::vector<std::uint64_t> victim_generations;
        std::vector<bool> victim_released;
        std::vector<PressureWork> pressure;
        std::vector<MaterializationVictimResult> pressure_results;
        std::size_t pressure_cursor = 0;
        std::size_t victim_count    = 0;
        std::vector<std::uint32_t> shared_victim_indices;
        std::vector<std::uint64_t> shared_victim_generations;
        std::vector<bool> shared_victim_released;
        std::vector<MaterializationSharedVictimResult> shared_pressure_results;
        std::vector<PressureWork> shared_pressure;
        std::size_t shared_pressure_cursor = 0;
        std::size_t shared_victim_count    = 0;
        PressureTransition pressure_transition;
        std::optional<AdmissionCandidate> plan;
        std::optional<std::uint32_t> root_continuation_index;
        bool root_waiting_for_victim = false;
        std::array<StateImageHandle, 2> reserved_states{};
        std::size_t reserved_state_count = 0;
        std::optional<StateImageHandle> state_fork_destination;
        std::optional<KVAddressSpaceHandle> root_text_address;
        std::optional<KVAddressSpaceHandle> root_backend_address;
        std::optional<KVActivationReservation> text_activation;
        std::optional<KVActivationReservation> backend_activation;
        std::optional<DeviceKVPageReservation> text_source_restore_reservation;
        std::optional<DeviceKVPageReservation> backend_source_restore_reservation;
        std::optional<KVPrefixForkReservation> text_prefix_fork;
        std::optional<KVPrefixForkReservation> backend_prefix_fork;
        std::optional<LogicalKVPageHandle> text_retained_tail;
        std::optional<LogicalKVPageHandle> backend_retained_tail;
        std::optional<HostKVExtentReservation> text_retained_tail_backup;
        std::optional<HostKVExtentReservation> backend_retained_tail_backup;
        std::optional<std::uint32_t> text_activation_frontier;
        std::optional<std::uint32_t> backend_activation_frontier;
        std::optional<StateImageTransfer> state_restore;
        bool split_state_identity = false;
        std::vector<KVRestorePage> text_restores;
        std::vector<DeviceKVPageHandle> text_restore_destinations;
        std::vector<KVRestorePage> backend_restores;
        std::vector<DeviceKVPageHandle> backend_restore_destinations;
        std::vector<runtime::ContextTransferObservation> transfer_observations;
        runtime::ContextOperationCounts operations;
        bool state_restored                 = false;
        bool transfer_submitted             = false;
        std::uint8_t transfer_timer_mask    = 0;
        bool prefix_tail_submitted          = false;
        bool retained_tail_backup_submitted = false;
        bool prefix_forks_ready             = false;
        bool source_prepared                = false;
        bool cancel_pending                 = false;
        bool prepared                       = false;
        bool terminal                       = false;
    };

    std::uint64_t next_materialization_id_ = 1;
    CudaCompletionEvent context_source_ready_;
    CudaCompletionEvent context_completion_;
    std::optional<CudaCompletionEvent> peer_context_completion_;
    // Context transfers complete on rank 0's transfer stream and, at tp 2, on rank 1's: these
    // record, poll and await both.
    void record_context_completion();
    [[nodiscard]] bool context_completion_ready() const;
    void synchronize_context_completion() const;
    void synchronize_context_transfer_streams() const;
    std::vector<TokenId> materialization_ledger_;
    ResidentPrefixIdentity materialization_identity_;
    PrefixShortlistDigests materialization_prefix_digests_;

    struct ActiveCaptureTransaction {
        std::uint64_t id         = 0;
        std::uint32_t lane       = 0;
        std::uint64_t lane_epoch = 0;
        CaptureGroup group;
        bool publish_private = false;
        bool publish_shared  = false;
        bool replaces_shared = false;
        std::optional<runtime::CheckpointRef> private_replacement;
        std::optional<std::uint32_t> shared_index;
        std::uint64_t replacement_generation = 0;
        StateImageHandle source_state;
        StateImageHandle destination_state;
        CaptureStatePlacement state_placement = CaptureStatePlacement::DeviceFork;
        std::optional<StateImageTransfer> state_snapshot;
        std::optional<KVAddressSpaceHandle> active_text_destination;
        std::optional<KVAddressSpaceHandle> active_backend_destination;
        std::optional<KVActiveSnapshotReservation> text_snapshot;
        std::optional<KVActiveSnapshotReservation> backend_snapshot;
        PhysicalDelta resource_delta;
        PhysicalDelta active_entitlement_delta;
        PhysicalResources capacity_preparation_removed;
        ContinuationSummary active_summary;
        std::vector<runtime::ContextTransferRequirement> transfer_requirements;
        std::vector<runtime::ContextTransferObservation> transfer_observations;
        runtime::ContextOperationCounts operations;
        std::vector<std::uint32_t> victim_indices;
        std::vector<std::uint64_t> victim_generations;
        std::vector<MaterializationTransaction::PressureWork> pressure;
        std::vector<MaterializationVictimResult> pressure_results;
        std::vector<std::uint32_t> shared_victim_indices;
        std::vector<std::uint64_t> shared_victim_generations;
        std::vector<MaterializationTransaction::PressureWork> shared_pressure;
        std::vector<MaterializationSharedVictimResult> shared_pressure_results;
        PressureTransition pressure_transition;
        bool recycles_private_state        = false;
        bool replacement_removed           = false;
        bool prepared                      = false;
        std::uint64_t recycled_state_epoch = 0;
        bool transfer_enqueue_pending      = false;
        bool transfer_submitted            = false;
        std::uint8_t transfer_timer_mask   = 0;
        bool published                     = false;
    };

    std::uint64_t next_capture_offer_id_ = 1;

    using ContextTransaction =
        std::variant<std::monostate, MaterializationTransaction, ActiveCaptureTransaction>;
    ContextTransaction context_transaction_;

    [[nodiscard]] MaterializationResult
    progress_materialization_transaction(runtime::CancellationFlagView cancellation);
    [[nodiscard]] ActiveCaptureResult
    progress_active_capture_transaction(runtime::CancellationFlagView cancellation);
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_active_capture_impl(CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
                                const SharedPrefixHandle* replacement,
                                std::optional<runtime::CheckpointRef> private_replacement,
                                bool permit_shared_publication,
                                std::optional<CapturePressureCandidate> pressure,
                                runtime::CancellationFlagView cancellation);

    std::array<CudaEventTimer, 3> context_transfer_timers_;

    [[nodiscard]] std::optional<AdmissionCandidate>
    inspect_lane(std::uint32_t lane, const PreparedPromptData& prompt, const RequestBasePlan& base,
                 const SequenceState* source, const SharedPrefixState* shared_source,
                 std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source);
    [[nodiscard]] StartResult start_request(MaterializationTransaction& transaction);
    // Binds a materialized admission to its lane (transactions/sequence_start.cpp): the StateImage
    // and KV reservations of `transaction` become the sequence's, its frontier starts at the reused
    // prefix, its prompt KV is mapped and the family installs the request.
    void start_sequence(std::uint32_t lane, SequenceState& sequence,
                        MaterializationTransaction& transaction);
    void ordered_reset(SequenceState& sequence);
    void prepare_materialization(MaterializationTransaction& transaction);
    void enqueue_materialization_transfers(MaterializationTransaction& transaction);
    void record_materialization_transfer_observations(MaterializationTransaction& transaction);
    void publish_materialization_transfers(MaterializationTransaction& transaction);
    void prepare_prefix_forks(MaterializationTransaction& transaction);
    void prepare_consumed_source(MaterializationTransaction& transaction);
    void abort_materialization_transfers(MaterializationTransaction& transaction) noexcept;
    void prepare_pressure_bookkeeping(MaterializationTransaction::PressureWork& work);
    void prepare_pressure_work(MaterializationTransaction::PressureWork& work,
                               runtime::ContextResourceClass resource);
    void publish_pressure_host_releases(MaterializationTransaction::PressureWork& work);
    void publish_pressure_work(MaterializationTransaction::PressureWork& work) noexcept;
    void abort_pressure_work(MaterializationTransaction::PressureWork& work) noexcept;
    void start_context_transfer_timer(runtime::ContextResourceClass resource);
    void stop_context_transfer_timer(runtime::ContextResourceClass resource);
    [[nodiscard]] runtime::ContextTransferObservation context_transfer_observation(
        runtime::ContextResourceClass resource, runtime::ContextTransferDirection direction,
        TransferWork work, std::uint32_t page_count = 0, std::uint64_t state_images = 1) const;

    struct PhysicalReleaseResult {
        runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
        PhysicalDelta delta;
    };

    [[nodiscard]] PhysicalReleaseResult
    release_materialization_victim(MaterializationTransaction& transaction, std::size_t position);
    void release_materialization_staging(MaterializationTransaction& transaction) noexcept;
    [[nodiscard]] bool valid_sequence(SequenceHandle handle) const noexcept;
    [[nodiscard]] bool valid_continuation(const ContinuationHandle& handle) const noexcept;
    [[nodiscard]] bool valid_shared_prefix(const SharedPrefixHandle& handle) const noexcept;
    [[nodiscard]] bool valid_capture_offer(const CaptureOffer& offer) const noexcept;
    [[nodiscard]] bool materialization_pins(std::uint32_t index,
                                            std::uint64_t generation) const noexcept;
    [[nodiscard]] bool has_unsettled_state_fork() const noexcept;
    [[nodiscard]] bool valid_pending(const PendingBatch& pending) const noexcept;
    // Per-owner resources are intentionally distinct from global physical occupancy: an aliased
    // allocation contributes only when removing this owner would release it.
    [[nodiscard]] PhysicalResources owner_exclusive_resources(const SequenceState& sequence) const;
    [[nodiscard]] PhysicalResources
    owner_exclusive_resources(const SharedPrefixState& shared) const;
    // An active sequence's KV entitlement leaves out the prefix pages another owner still
    // references (a retained private source, a shared prefix). Releasing that owner outside the
    // request's own materialization makes them exclusive to the active sequence; this adds them
    // to its entitlement, which a later shared capture subtracts by their reference count.
    void adopt_unshared_active_kv() noexcept;
    [[nodiscard]] PhysicalResources physical_occupancy() const noexcept;
    [[nodiscard]] bool physical_peak_fits(PhysicalResources peak) const noexcept;
    [[nodiscard]] StateImageHandle
    selected_state(const SequenceState& sequence, ReusePath reuse,
                   std::optional<runtime::CheckpointRef> checkpoint) const;
    [[nodiscard]] std::uint32_t
    selected_state_consumed_references(const SequenceState& sequence, ReusePath reuse,
                                       RewriteCheckpointDisposition rewrite_disposition,
                                       std::optional<runtime::CheckpointRef> checkpoint,
                                       std::uint32_t reuse_base) const;
    [[nodiscard]] bool
    selected_state_requires_fork(const SequenceState& sequence, ReusePath reuse,
                                 RewriteCheckpointDisposition rewrite_disposition,
                                 std::optional<runtime::CheckpointRef> checkpoint,
                                 std::uint32_t reuse_base) const;
    [[nodiscard]] bool can_retain_rewrite_checkpoint(const PreparedPromptData& prompt,
                                                     const RewriteCheckpointSpec& desired,
                                                     const SequenceState& sequence, ReusePath reuse,
                                                     std::uint32_t reuse_base) const;
    [[nodiscard]] std::uint32_t device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                       KVAddressSpaceHandle address,
                                                       std::uint32_t frontier) const;
    [[nodiscard]] std::uint32_t shared_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                       KVAddressSpaceHandle address,
                                                       std::uint32_t frontier) const;
    [[nodiscard]] std::uint32_t shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                              KVAddressSpaceHandle address,
                                                              std::uint32_t frontier) const;
    [[nodiscard]] bool partial_tail_cow_required(const KVAddressSpaceStore& addresses,
                                                 KVAddressSpaceHandle address,
                                                 std::uint32_t frontier) const;
    [[nodiscard]] std::uint32_t
    missing_shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                          KVAddressSpaceHandle address,
                                          std::uint32_t frontier) const;
    [[nodiscard]] std::size_t host_kv_prefix_bytes(const KVAddressSpaceStore& addresses,
                                                   KVAddressSpaceHandle address,
                                                   std::uint32_t frontier) const noexcept;
    [[nodiscard]] CheckpointSummary checkpoint_summary(const SequenceState& sequence,
                                                       runtime::CheckpointRef checkpoint,
                                                       StateImageHandle state,
                                                       runtime::PrefillWork rebuild_work) const;
    [[nodiscard]] ContinuationSummary continuation_summary(const SequenceState& sequence) const;
    void populate_continuation_summary(const SequenceState& sequence,
                                       ContinuationSummary& summary) const;
    [[nodiscard]] SharedPrefixSummary shared_prefix_summary(const SharedPrefixState& shared) const;
    [[nodiscard]] std::optional<MaterializationSourceProtection>
    materialization_source_protection(const ResourceCandidateState& candidate) const;
    [[nodiscard]] PhysicalResources
    materialization_deficit(const ResourceCandidateState& candidate) const;
    [[nodiscard]] PhysicalResources
    guided_materialization_deficit(const ResourceCandidateState& candidate,
                                   const PhysicalDelta& pressure) const;
    [[nodiscard]] bool
    protected_materialization_page(const MaterializationSourceProtection* protection,
                                   const KVAddressSpaceStore& addresses, std::uint32_t page_offset,
                                   LogicalKVPageHandle page, bool backend) const;
    [[nodiscard]] std::optional<PressureDecision>
    inspect_pressure_option(const SequenceState& sequence, PhysicalResources deficit,
                            const MaterializationSourceProtection* protection           = nullptr,
                            const TargetKVRequirement* retained_requirement             = nullptr,
                            std::span<const runtime::CheckpointRef> dropped_checkpoints = {},
                            std::span<const StateImageHandle> released_states           = {},
                            const PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<PressureDecision>
    inspect_pressure_successors(const SequenceState& sequence, PhysicalResources residual,
                                const MaterializationSourceProtection* protection,
                                const PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<PressureDecision>
    inspect_shared_pressure_successors(const SharedPrefixState& shared, PhysicalResources residual,
                                       const MaterializationSourceProtection* protection,
                                       const PressureDecision* current = nullptr) const;
    [[nodiscard]] std::optional<PressureDecision>
    inspect_shared_pressure_option(const SharedPrefixState& shared, PhysicalResources deficit,
                                   const MaterializationSourceProtection* protection = nullptr,
                                   const PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<PressureDecision>
    inspect_shared_pressure_options(const SharedPrefixState& shared, PhysicalResources deficit,
                                    const MaterializationSourceProtection* protection = nullptr,
                                    const PressureDecision* current = nullptr) const;
    [[nodiscard]] PressureDecision inspect_eviction_option(const SequenceState& sequence) const;
    [[nodiscard]] PressureDecision
    inspect_shared_eviction_option(const SharedPrefixState& shared) const;
    [[nodiscard]] std::optional<PressureDecision>
    inspect_checkpoint_drop_option(const SequenceState& sequence,
                                   std::span<const runtime::CheckpointRef> checkpoints) const;
    [[nodiscard]] bool
    pressure_decision_valid(const SequenceState& sequence, const PressureDecision& decision,
                            const MaterializationSourceProtection* protection) const;
    [[nodiscard]] bool
    shared_pressure_decision_valid(const SharedPrefixState& shared,
                                   const PressureDecision& decision,
                                   const MaterializationSourceProtection* protection) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    checkpoint_restore_requirements(const SequenceKVBundle& kv,
                                    const TargetKVRequirement& requirement,
                                    StateImageHandle state) const;
    [[nodiscard]] bool pressure_checkpoint_recovery_impacts(
        const ResourceCandidateState& candidate,
        std::span<const ContinuationHandle* const> private_owners,
        std::span<const PressureDecision* const> private_decisions,
        std::span<const runtime::PlanningOwnerId> private_owner_ids,
        std::span<const SharedPrefixHandle* const> shared_owners,
        std::span<const PressureDecision* const> shared_decisions,
        std::span<const runtime::PlanningOwnerId> shared_owner_ids,
        std::vector<PressureCheckpointRecoveryProjection>& output,
        std::vector<runtime::CheckpointRecoveryAlternativeWork>& alternatives,
        PressureRecoveryScratch& scratch, std::uint64_t& projection_work) const;
    void publish_checkpoint_drop(SequenceState& sequence, runtime::CheckpointRef checkpoint);
    [[nodiscard]] PrefillProgress wrap_prefill(std::uint32_t lane, runtime::PrefillStepResult step);
    [[nodiscard]] PendingBatch wrap_pending(std::span<const std::uint32_t> lanes,
                                            const runtime::BatchedGeneratedRound& round);
    void invalidate_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] SequenceState& active_sequence(std::uint32_t lane);
    [[nodiscard]] const SequenceState& active_sequence(std::uint32_t lane) const;
    [[nodiscard]] std::optional<std::uint32_t> allocate_continuation_slot() noexcept;
    [[nodiscard]] bool can_release_continuation_slot_strict(std::uint32_t index) const;
    void release_continuation_slot_strict(std::uint32_t index) noexcept;
    void release_continuation_slot_best_effort(std::uint32_t index) noexcept;
    void retire_continuation_slot(std::uint32_t index) noexcept;
    void clear_execution_failure_lanes(std::span<const std::uint32_t> lanes) noexcept;
    [[nodiscard]] bool can_clear_lane_strict(const SequenceState& sequence) const;
    [[nodiscard]] bool clear_lane_strict(SequenceState& sequence, RequestControl& request) noexcept;
    void clear_lane_best_effort(SequenceState& sequence, RequestControl& request) noexcept;
    [[nodiscard]] StateImageSelectors state_selectors(const SequenceState& sequence) const;
    [[nodiscard]] PhysicalResources
    sequence_exclusive_state_resources(const SequenceState& sequence) const;
    [[nodiscard]] std::uint32_t owned_checkpoint_references(const SequenceState& sequence,
                                                            StateImageHandle state) const noexcept;
    [[nodiscard]] bool state_exclusive_to_sequence(const SequenceState& sequence,
                                                   StateImageHandle state) const noexcept;
    [[nodiscard]] bool
    compose_pressure_candidate(ResourceCandidateState& candidate,
                               std::span<const ContinuationHandle* const> pressure_owners,
                               std::span<const runtime::PlanningOwnerId> pressure_owner_ids,
                               std::span<const PressureDecision* const> pressure_options,
                               std::span<const SharedPrefixHandle* const> shared_pressure_owners,
                               std::span<const runtime::PlanningOwnerId> shared_pressure_owner_ids,
                               std::span<const PressureDecision* const> shared_pressure_options);
    [[nodiscard]] std::optional<PressureTargetProjection>
    evaluate_pressure_target(const MaterializationSourceProtection* protection,
                             std::span<const ContinuationHandle* const> pressure_owners,
                             std::span<const PressureDecision> pressure_options,
                             std::span<const SharedPrefixHandle* const> shared_pressure_owners,
                             std::span<const PressureDecision> shared_pressure_options,
                             std::vector<HostKVPageReplicaRelease>* released_host_pages) const;
    void refresh_state_views(SequenceState& sequence);
    void reserve_state_entitlement(SequenceState& sequence, std::uint32_t slots);
    // The first execution after a Fork reads `read` and writes the whole of `write`, except the
    // index record rings (StateImageSpec::index_rings), which it appends to in place. Copies them
    // to `write` on every rank, once per Fork; returns whether it enqueued the copies. Call before
    // each execution of the lane; settle_state_fork refuses a Fork whose rings stayed behind.
    bool carry_index_rings(SequenceState& sequence);
    // Fills the destination of a pending Fork no execution will write: the whole of `read`, except
    // rings already carried, which hold what the lane appended since (an exact hit's MTP bridge).
    // The caller waits for the copies, then settles the Fork.
    void copy_state_fork(SequenceState& sequence);
    void settle_state_fork(SequenceState& sequence);
    [[nodiscard]] PhysicalResources
    release_checkpoint_reference(StateImageHandle checkpoint) noexcept;
    [[nodiscard]] bool can_release_shared_prefix_state(std::uint32_t index,
                                                       SharedPrefixSlotRole expected_role) const;
    [[nodiscard]] PhysicalResources
    release_shared_prefix_state_strict(std::uint32_t index,
                                       SharedPrefixSlotRole expected_role) noexcept;
    [[nodiscard]] PhysicalResources
    install_private_capture(SequenceState& sequence, const CaptureGroup& group,
                            StateImageHandle checkpoint,
                            std::optional<runtime::CheckpointRef> replacement);
    // False, with nothing changed, when the pools cannot hold the snapshot of a shared
    // publication.
    [[nodiscard]] bool prepare_active_capture(ActiveCaptureTransaction& transaction);
    void enqueue_active_capture_transfers(ActiveCaptureTransaction& transaction);
    void abort_active_capture(ActiveCaptureTransaction& transaction) noexcept;
    [[nodiscard]] ActiveCaptureResult publish_active_capture(ActiveCaptureTransaction& transaction);
    void release_active_shared_references_strict(SequenceState& sequence) noexcept;
    void release_active_shared_references(SequenceState& sequence) noexcept;
    void release_active_sequence_state_strict(SequenceState& sequence) noexcept;
    void release_sequence_state_strict(SequenceState& sequence) noexcept;
    void release_sequence_state(SequenceState& sequence) noexcept;
    void
    commit_generated_prefix_identity(SequenceState& sequence, std::uint32_t base_ledger_frontier,
                                     std::span<const TokenId> accepted_tokens,
                                     std::optional<std::uint32_t> prefix_execution_split_after);
    // Settles a round that produced one token (the first token, or an ordinary round's).
    [[nodiscard]] runtime::ExecutionTiming
    resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                    std::uint32_t accepted_tokens, bool terminal,
                                    std::optional<std::uint32_t> prefix_execution_split_after,
                                    runtime::ExecutionTiming* failed_timing);
    void resize_sequence_kv_entitlement(SequenceState& sequence, std::uint32_t text_pages,
                                        std::uint32_t backend_pages);
    void bind_sequence_kv(SequenceState& sequence);
    void unbind_sequence_kv(SequenceState& sequence) noexcept;

    // The output window a lease holds and extends by. 0 (--kv-lease-window 0) reserves the
    // whole max_tokens at admission: the window then covers every answer and nothing grows.
    [[nodiscard]] std::uint32_t kv_lease_growth_margin_tokens() const noexcept {
        return kv_lease_window_tokens == 0 ? std::numeric_limits<std::uint32_t>::max()
                                           : std::max(prefill_chunk, kv_lease_window_tokens);
    }

    // One round's Backend requirement can sit a whole draft window above the frontier the
    // previous round checked, so the cushion absorbs that jump before the lease grows again.
    [[nodiscard]] std::uint32_t kv_lease_cushion_pages() const noexcept {
        const auto page  = static_cast<std::uint32_t>(kPagedKVPageSize);
        const auto slack = 2U * draft_window + 2U;
        return (slack + page - 1U) / page + 1U;
    }

    // The Backend lease also covers the drafts a round may still verify past the output ceiling,
    // and one forced control span.
    [[nodiscard]] std::uint32_t kv_lease_backend_allowance_tokens() const noexcept {
        return draft_window + std::min(draft_window, kMtpDecodeMaximumDrafts) + 1U;
    }

    [[nodiscard]] std::uint32_t kv_lease_pages_for_tokens(std::uint32_t tokens) const noexcept {
        return kv_pages_for_tokens(tokens) + kv_lease_cushion_pages();
    }

    [[nodiscard]] bool run_lease_demotion(MaterializationTransaction::PressureWork& work) noexcept;
    void ensure_sequence_kv_lease(SequenceState& sequence, std::uint32_t main_tokens,
                                  std::uint32_t backend_tokens);
    void ensure_sequence_kv_mapped(SequenceState& sequence, std::uint32_t main_tokens,
                                   std::uint32_t backend_tokens = 0);
    void trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                          std::uint32_t backend_tokens = 0);
    void release_sequence_growth_entitlement(SequenceState& sequence) noexcept;
    void release_active_sequence_kv_strict(SequenceState& sequence) noexcept;
    void release_sequence_kv_strict(SequenceState& sequence) noexcept;
    void release_sequence_kv(SequenceState& sequence) noexcept;
    void commit_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                            std::uint32_t backend_tokens = 0);
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState& sequence) const noexcept;
    // The Device slot of the StateImage holding `sequence`'s committed continuation (the Fork
    // source while a Fork is pending); empty when either bound image is Host-only.
    [[nodiscard]] std::optional<std::int32_t>
    committed_state_slot(const SequenceState& sequence) const;
};

} // namespace ninfer::models::context
