#pragma once
#include "models/mistral5/execution/draft_shortlist.h"
#include "models/mistral5/execution/vision.h"
#include "models/vision/prefill_plan.h"
#include "models/vision/prefill_session.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/program/m5_routed_expert_runtime.h"
#include "ninfer/ops/gated_delta_product.h"
#include "models/mistral5/program/internal.h"

#include "core/arena.h"
#include "models/mistral5/program/tp2/program_tp2.h"
#include "core/gdn_replay_records.h"
#include "core/draft_policy.h"
#include "core/suffix_drafter.h"
#include "core/host_kv_arena.h"
#include "core/disk_kv_cache.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "core/decode_graph.h"
#include "models/mistral5/program/prompt_types.h"

#include "models/mistral5/program/planning/startup.h"
#include "models/mistral5/program/storage/host_kv_store.h"
#include "models/mistral5/program/storage/kv_store.h"
#include "models/mistral5/program/storage/state_store.h"
#include "models/mistral5/program/prefix_identity.h"
#include "models/mistral5/program/planning/resource_projection.h"
#include "models/mistral5/program/planning/prompt_steps.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/validation_hooks.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <array>
#include <functional>
#include <string>
#include <string_view>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::models::mistral5::detail {

using PreparedPromptData    = mistral5::PreparedPromptData;
using RewriteCheckpointKind = mistral5::RewriteCheckpointKind;
using RewriteCheckpointSpec = mistral5::RewriteCheckpointSpec;

// Device KV is leased on demand: an active request holds a bounded window of its remaining
// output (EngineOptions::kv_lease_window_tokens) rather than the whole client budget, and extends
// it at a decode-round boundary; a full window is asked first, a step-sized extension when the
// pool cannot spare one.

using ReusePath = ninfer::PrefixReusePath;

[[nodiscard]] constexpr bool is_rewrite_checkpoint_restore(ReusePath path) noexcept {
    return path == ReusePath::PrivateTurnClosure || path == ReusePath::PrivateResponseReplay;
}

[[nodiscard]] constexpr ReusePath restore_path(RewriteCheckpointKind kind) noexcept {
    return kind == RewriteCheckpointKind::TurnClosure ? ReusePath::PrivateTurnClosure
                                                      : ReusePath::PrivateResponseReplay;
}

[[nodiscard]] constexpr runtime::CheckpointKind
checkpoint_kind(RewriteCheckpointKind kind) noexcept {
    return kind == RewriteCheckpointKind::TurnClosure ? runtime::CheckpointKind::TurnClosure
                                                      : runtime::CheckpointKind::ResponseReplay;
}

enum class RewriteCheckpointDisposition : std::uint8_t {
    RetainExisting,
    ReplaceAtCommittedFrontier,
    DropOptional,
};

struct PreparedCaptureBacking {
    std::vector<TokenId> ledger;
    mistral5::detail::ResidentPrefixIdentity prefix_identity;
};

struct PreparedCaptureIdentity {
    std::shared_ptr<const PreparedCaptureBacking> backing;
    mistral5::PrefixShortlistKey shortlist_key;
    runtime::PrefillWork rebuild_work;

    [[nodiscard]] std::span<const TokenId> ledger() const noexcept {
        if (!backing || shortlist_key.frontier > backing->ledger.size()) { return {}; }
        return std::span<const TokenId>(backing->ledger).first(shortlist_key.frontier);
    }

    [[nodiscard]] const mistral5::detail::ResidentPrefixIdentity* prefix_identity() const noexcept {
        return backing ? &backing->prefix_identity : nullptr;
    }

    [[nodiscard]] bool prefix_equals(const PreparedCaptureIdentity& other) const {
        const std::span<const TokenId> left  = ledger();
        const std::span<const TokenId> right = other.ledger();
        const auto* left_identity            = prefix_identity();
        const auto* right_identity           = other.prefix_identity();
        return left_identity != nullptr && right_identity != nullptr &&
               left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin()) &&
               left_identity->prefix_equals(*right_identity, left.size());
    }
};

struct CaptureGroup {
    std::shared_ptr<const PreparedCaptureIdentity> identity;
    std::optional<RewriteCheckpointKind> rewrite;
    std::uint32_t frontier                  = 0;
    std::uint32_t input_order               = 0;
    bool shared                             = false;
    bool long_anchor                        = false;
    SharedCandidateEvidence shared_evidence = SharedCandidateEvidence::None;
};

enum class MtpBridgeMode : std::uint8_t {
    None,
    BeforeSuffix,
    AfterExactHit,
};

} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5::detail {

enum class PressureStateDecision : std::uint8_t {
    None,
    DropEndpointDeviceDuplicate,
    DemoteEndpointToHost,
    DropEndpointHostDuplicate,
    DropRewriteDeviceDuplicate,
    DemoteRewriteToHost,
    DropRewriteHostDuplicate,
    DropSharedDeviceDuplicate,
    DemoteSharedToHost,
    DropSharedHostDuplicate,
};

enum class PressureKVDecisionKind : std::uint8_t {
    None,
    DropDeviceDuplicate,
    DemoteToHost,
    DropHostDuplicate,
};

struct PressureKVDecision {
    std::uint32_t begin_page    = 0;
    std::uint32_t page_count    = 0;
    PressureKVDecisionKind kind = PressureKVDecisionKind::None;

    [[nodiscard]] friend constexpr bool operator==(PressureKVDecision,
                                                   PressureKVDecision) noexcept = default;
};

// One Program-private complete outcome for one eligible owner. It may combine State, Main KV,
// Backend KV, and checkpoint changes; common scheduling never observes these physical decisions.
struct PressureDecision {
    std::uint64_t id = 0;
    std::vector<PressureStateDecision> state_changes;
    std::vector<PressureKVDecision> main_kv_changes;
    std::vector<PressureKVDecision> backend_kv_changes;
    std::vector<runtime::CheckpointRef> dropped_checkpoints;
    PhysicalDelta checkpoint_drop_effect;
    PhysicalDelta effect;
    std::vector<runtime::ContextTransferRequirement> transfer_requirements;
    std::uint32_t checkpoint_drops = 0;
    bool evicts_continuation       = false;
    bool shared_owner              = false;

    [[nodiscard]] friend bool operator==(const PressureDecision&,
                                         const PressureDecision&) noexcept = default;
};

struct PressureCheckpointRecoveryProjection {
    runtime::PlanningOwnerId owner;
    runtime::CheckpointRef checkpoint;
    std::uint32_t alternative_offset = 0;
    std::uint32_t alternative_count  = 0;
    bool survives                    = true;
};

struct CaptureAssessmentImpl {
    PhysicalDemand demand;
    PhysicalDelta active_entitlement_delta;
    PhysicalResources capacity_preparation_removed;
};

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    detail::PhysicalDemand root_demand;
    runtime::PrefillWork root_rebuild_work;
    std::uint32_t root_rebuild_tail_begin = 0;
    mistral5::PreparedContextCache context_cache;
    ops::SamplingConfig sampling;
    std::uint32_t accepted_length_steps       = 0;
    std::uint32_t text_kv_page_entitlement    = 0;
    std::uint32_t backend_kv_page_entitlement = 0;
    std::optional<mistral5::RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<CaptureGroup> capture_groups;
    std::vector<CaptureGroup> shared_candidates;
    mistral5::detail::PrefixShortlistDigests prefix_digests;
    std::uint32_t prefix_identity_tag = 0;
    bool allow_prefix_reuse           = false;
};

// Program-owned physical planning state shared by request materialization and active capture.
// Request scheduling fields never enter this record, and capture never becomes an admission type.
struct ResourceCandidateState {
    runtime::RequestPlanSummary summary;
    runtime::IdentityMaterializationAssessment identity_assessment;
    runtime::ProgramResourceRevision planning_revision;
    // Pressure outcomes are canonicalized against the candidate's identity peak.  Composition
    // rewrites demand to the selected post-pressure peak, so regenerating an outcome from that
    // rewritten demand would compare it against a different problem at seal time.
    detail::PhysicalResources identity_pressure_deficit;
    // A structurally valid pressure target can still be blocked by Host extent geometry even when
    // aggregate free bytes are sufficient. Keep the blocked allocation work explicit so a child
    // target can release Host replicas instead of being mistaken for a structurally invalid node.
    std::size_t blocked_host_allocation_bytes = 0;
    detail::PhysicalDemand demand;
    // Resources released by consuming this private owner alone. Shared aliases are intentionally
    // absent; complete pressure targets settle their joint reference graph separately.
    detail::PhysicalResources source_resources;
    ReusePath reuse                                  = ReusePath::Root;
    std::uint32_t reuse_base                         = 0;
    RewriteCheckpointDisposition rewrite_disposition = RewriteCheckpointDisposition::DropOptional;
    bool has_source                                  = false;
    bool has_shared_source                           = false;
    std::optional<runtime::CheckpointRef> selected_checkpoint;
    std::uint32_t source_index             = 0;
    std::uint64_t source_generation        = 0;
    std::uint32_t shared_source_index      = 0;
    std::uint64_t shared_source_generation = 0;
    runtime::PrefillWork remaining_prefill_work;
    std::vector<runtime::ContextTransferRequirement> transfer_requirements;
    runtime::PrivateSourceMode source_mode = runtime::PrivateSourceMode::ConsumeToActive;
    detail::PhysicalResources active_optional_resources;
    bool state_fork_required          = false;
    bool text_prefix_fork_required    = false;
    bool backend_prefix_fork_required = false;
    bool needs_transfer               = false;
    std::vector<mistral5::detail::PressureDecision> pressure_options;
    std::vector<runtime::PlanningOwnerId> pressure_owner_ids;
    std::vector<std::uint32_t> pressure_indices;
    std::vector<std::uint64_t> pressure_generations;
    std::vector<mistral5::detail::PressureDecision> shared_pressure_options;
    std::vector<runtime::PlanningOwnerId> shared_pressure_owner_ids;
    std::vector<std::uint32_t> shared_pressure_indices;
    std::vector<std::uint64_t> shared_pressure_generations;
};

struct AdmissionCandidateImpl : ResourceCandidateState {
    MtpBridgeMode mtp_bridge = MtpBridgeMode::None;
    bool prepare_mtp         = false;
    std::vector<CaptureGroup> capture_groups;
    std::vector<CaptureGroup> shared_candidates;
    ops::SamplingConfig sampling;
    std::uint32_t accepted_length_steps       = 0;
    std::uint32_t text_kv_page_entitlement    = 0;
    std::uint32_t backend_kv_page_entitlement = 0;
    runtime::LaneId destination{};
    std::uint64_t destination_epoch = 0;
    runtime::PrefillWork root_rebuild_work;
    std::uint32_t root_rebuild_tail_begin = 0;
    bool text_retained_tail_release       = false;
    bool backend_retained_tail_release    = false;
};

struct CapturePressureCandidateImpl : ResourceCandidateState {};

} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5::detail {

using AdmissionCandidateImpl       = mistral5::detail::AdmissionCandidateImpl;
using CapturePressureCandidateImpl = mistral5::detail::CapturePressureCandidateImpl;
using ResourceCandidateState       = mistral5::detail::ResourceCandidateState;
using RequestBasePlanImpl          = mistral5::detail::RequestBasePlanImpl;
using CapturePressureCandidate     = mistral5::CapturePressureCandidate;

enum class PendingKind : std::uint8_t {
    None,
    Begin,
    Ordinary,
    Speculative,
};

struct PendingCandidate {
    PendingKind kind            = PendingKind::None;
    std::uint32_t base_E        = 0;
    std::uint32_t base_S        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t produced      = 0;
};

enum class Lifecycle : std::uint8_t {
    Empty,
    Prefilling,
    Active,
    Pending,
    Finishable,
};

enum class ContinuationSlotRole : std::uint8_t {
    Free,
    ReservedMaterialization,
    Active,
    Catalogued,
};

struct ContinuationSlot {
    ContinuationSlotRole role = ContinuationSlotRole::Free;
    std::uint64_t generation  = 1;
};

struct RewriteCheckpoint {
    bool valid                 = false;
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
    runtime::PrefillWork rebuild_work;
};

struct LongAnchorCheckpoint {
    StateImageHandle state;
    std::uint32_t frontier = 0;
    std::uint32_t ordinal  = 0;
    runtime::PrefillWork rebuild_work;
};

struct SequenceKVBundle {
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    bool split_topk                      = false; // GraphExecutionProfile::split_topk
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
};

struct DecodeGraphFamily;
// Installs profile `profile_index` of `family` in `topology`'s executable: an update, or a
// re-instantiation where the attention's split top-k changes the node topology (split_topk differs
// from the installed profile's), which an update would only try and fail.
void install_graph_definition(DecodeGraphFamily& family, DecodeGraphTopology& topology,
                              std::size_t profile_index);

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
};

// Target model continuation for one logical sequence. This state remains meaningful after the
// request which produced it has finished, so it is deliberately separate from request lifecycle,
// output, sampling, and round-control state.
struct SequenceState {
    std::optional<SequenceKVBundle> kv;
    ActiveStateBinding state;
    std::optional<StateImageHandle> rewrite_state;
    std::optional<StateImageHandle> reserved_state;
    Tensor tail_hidden;
    Tensor rewrite_checkpoint_hidden;
    std::uint32_t lane = 0;

    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    mistral5::detail::ResidentPrefixIdentity prefix_identity;
    mistral5::detail::PrefixShortlistDigests prefix_digests;
    std::uint32_t text_kv_valid = 0;
    std::uint32_t mtp_kv_valid  = 0;
    std::array<TokenId, mistral5::kMtpDecodeMaximumDrafts> mtp_drafts{};
    std::uint32_t mtp_draft_count = 0;
    // Calibration (validation.mtp_calibration_log): the log-probabilities of the pending proposals.
    std::array<float, mistral5::kMtpDecodeMaximumDrafts> mtp_draft_logprobs{};
    bool tail_hidden_valid = false;
    bool endpoint_valid    = false;
    RewriteCheckpoint rewrite_checkpoint;
    std::vector<LongAnchorCheckpoint> long_anchors;
    std::vector<std::uint32_t> shared_prefix_references;
    runtime::PrefillWork rebuild_work;
    std::uint32_t rebuild_tail_begin = 0;
};

struct SharedPrefixState {
    std::optional<SequenceKVBundle> kv;
    StateImageHandle state;
    std::shared_ptr<const PreparedCaptureIdentity> identity;
    std::uint32_t frontier         = 0;
    std::uint32_t backend_frontier = 0;
    bool tail_hidden_valid         = false;
    runtime::PrefillWork rebuild_work;
    std::uint32_t active_references = 0;
};

enum class SharedPrefixSlotRole : std::uint8_t {
    Free,
    ReservedCapture,
    ReservedReplacement,
    Catalogued,
};

struct SharedPrefixSlot {
    SharedPrefixSlotRole role = SharedPrefixSlotRole::Free;
    std::uint64_t generation  = 1;
};

// Request/round control is not retained with a reusable SequenceState. A later concurrent Engine
// gives every occupied request slot its own instance of this state.
struct RequestControl {
    Lifecycle lifecycle = Lifecycle::Empty;
    PendingCandidate pending;
    ops::SamplingConfig sampling_host;
    GenerationTimings timings;
    SpeculativeStats speculative_stats;
    // Bound of speculative_stats.accepted_lengths, reserved at install; 0 records nothing.
    std::uint32_t accepted_length_steps = 0;
    detail::PhysicalResources active_resources;
    detail::PhysicalResources optional_resources;
    bool publish_continuation = true;
    // Device KV lease: the largest frontier the lease may ever cover (the request's own output
    // ceiling); whether it can no longer be extended; whether that is for lack of pool space, and
    // the entitlements its full and smallest growth steps asked for.
    std::uint32_t lease_ceiling = 0;
    bool lease_settled          = false;
    bool lease_space_limited    = false;
    DeviceKVPages lease_full_target;
    DeviceKVPages lease_minimum_target;
    // While materialization `lease_limit_transaction` is open, the entitlements this lease may
    // grow to: what it held when that request was admitted plus the growth admission left free.
    std::uint64_t lease_limit_transaction = 0;
    DeviceKVPages lease_limit;

    struct Prefill {
        PreparedPromptData prompt;
        std::vector<CaptureGroup> capture_groups;
        std::size_t next_capture            = 0;
        std::uint64_t pending_capture_offer = 0;
        std::uint32_t base                  = 0;
        std::uint32_t cursor                = 0;
        std::uint32_t prompt_tokens         = 0;
        std::uint32_t initial_mtp_extent    = 0;
        double elapsed_seconds              = 0.0;
        bool prepare_mtp                    = false;
        ReusePath reuse                     = ReusePath::Root;
        MtpBridgeMode mtp_bridge            = MtpBridgeMode::None;
        // Disk tier: the resume was tried; the frontier it loaded (0: none). The MTP
        // bridge then runs at this frontier instead of `base` (which stays the admitted reuse).
        bool disk_attempted     = false;
        std::uint32_t disk_base = 0;
        // The images of the suffix: encoded once each, before the first chunk that reads them.
        std::unique_ptr<vision::PrefillSession> vision;
    };

    std::optional<Prefill> prefill;
};

class ProgramImpl {
public:
    struct PressureRecoveryScratch {
        struct StatePlacement {
            StateImageHandle state;
            bool device = false;
            bool host   = false;
        };

        struct OwnerProjection {
            const SequenceState* sequence                      = nullptr;
            const SharedPrefixState* shared                    = nullptr;
            const mistral5::detail::PressureDecision* decision = nullptr;
            runtime::PlanningOwnerId owner;
        };

        struct CheckpointProjection {
            mistral5::CheckpointSummary checkpoint;
            StateImageHandle state;
            bool survives = true;
        };

        std::vector<StatePlacement> state_placements;
        std::vector<OwnerProjection> owners;
        std::vector<CheckpointProjection> checkpoints;
        std::vector<std::optional<runtime::CheckpointRecoveryAlternativeWork>> direct_work;
        mistral5::ContinuationSummary continuation_summary;
    };

    // `execution_in` and `peer_parameters_in` are null at tensor-parallel width 1. At width 2
    // `device` is execution_in->dev[0] and `peer_parameters_in` is Parameters(model, 1).
    ProgramImpl(const execution::ProgramParameters& parameters, const SequencePlanImpl& plan,
                DeviceContext& device, const StartupObserver& startup_observer,
                ExecutionContext* execution_in                         = nullptr,
                const execution::ProgramParameters* peer_parameters_in = nullptr);
    ~ProgramImpl() noexcept;

    [[nodiscard]] RequestBasePlan plan_request(const PreparedPromptData& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] std::vector<float> causal_score(PreparedPromptData&& prompt,
                                                  std::uint32_t first_target);
    [[nodiscard]] std::optional<AdmissionCandidate> inspect_admission(
        const PreparedPromptData& prompt, const RequestBasePlan& base, runtime::LaneId destination,
        const ContinuationHandle* source, const SharedPrefixHandle* shared_source,
        std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source);
    [[nodiscard]] std::optional<AdmissionCandidate> seal_materialization(
        const AdmissionCandidate& admission, const PreparedPromptData& prompt,
        std::span<const ContinuationHandle* const> pressure_owners,
        std::span<const runtime::PlanningOwnerId> pressure_owner_ids,
        std::span<const mistral5::detail::PressureDecision* const> pressure_options,
        std::span<const SharedPrefixHandle* const> shared_pressure_owners,
        std::span<const runtime::PlanningOwnerId> shared_pressure_owner_ids,
        std::span<const mistral5::detail::PressureDecision* const> shared_pressure_options);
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
    [[nodiscard]] bool sampling_bypass_hooks() const noexcept;
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing);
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
    [[nodiscard]] std::optional<mistral5::ContinuationSummary>
    drop_continuation_anchor(const ContinuationHandle& continuation,
                             runtime::CheckpointRef anchor) noexcept;
    [[nodiscard]] ReleaseResult release_shared_prefix(SharedPrefixHandle&& shared) noexcept;
    void fail_all_cleanup() noexcept;
    // The pools' capacity, and the part of it new commitments may plan on: the capacity less the
    // next lease growth of every running request (active_lease_growth_pages()).
    [[nodiscard]] detail::PhysicalResources physical_capacity() const noexcept;
    [[nodiscard]] detail::PhysicalResources admission_capacity() const noexcept;
    [[nodiscard]] bool isolated_request_feasible(const RequestBasePlan& base) const noexcept;

    [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
        return resource_revision_;
    }

    [[nodiscard]] mistral5::PhysicalUsageSnapshot physical_usage() const noexcept;

    [[nodiscard]] SpeculativeTotals speculative_totals() const noexcept {
        return speculative_totals_;
    }

    [[nodiscard]] ninfer::ExpertCacheRuntimeStats expert_cache_stats() const noexcept {
        return routed_experts.stats();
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

    [[nodiscard]] MemorySummary memory_summary() const noexcept;

    void reset_memory_peaks() noexcept;

    friend struct mistral5::detail::PressurePlanningSessionImpl;
    friend class ValidationHooks;

    const execution::ProgramParameters& parameters;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const ContextCacheOptions context_cache;
    const std::uint32_t continuation_capacity;
    const std::uint32_t shared_prefix_capacity;
    const std::uint32_t prefill_chunk;
    // > 0: the arenas' width, prompt chunks up to prefill_chunk run on lent workspace.
    const std::uint32_t base_prefill_chunk;
    const std::uint32_t kv_lease_window_tokens; // EngineOptions::kv_lease_window_tokens
    // The widest verified window past its anchor: every round buffer, plan and lease is sized for
    // it. MTP: mtp_drafts, or a wider prompt-lookup window when lookup is on.
    const std::uint32_t draft_window;
    // MTP: the drafts the MTP layer proposes each round (--draft-tokens, or --adaptive-draft).
    const std::uint32_t mtp_drafts;
    // MTP: the columns a round verifies when the draft policy does not choose them (mtp_graphs):
    // --draft-tokens + 1.
    const std::uint32_t mtp_base_width;
    // MTP: --round-columns (0 = off); a round of several rows past it verifies a narrower window.
    const std::uint32_t round_columns;
    const SpeculativeBackend speculative_backend;
    const KvCacheStorage kv_storage;
    const bool use_cuda_graph;
    const bool causal_scoring;
    const std::size_t kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    const WorkspacePlan workspace_plan;
    // Active KV in RAM: the Host K/V planes both ranks' DecoderStates share (null when off).
    std::shared_ptr<mistral5::DsaHostKv> host_kv;
    // The two-device (tp 2) runtime. The position matters: rank 1's storage and the mailbox are
    // declared before rank 0's storage and the graph families so that they are destroyed after
    // them.
public:
    // Tensor-parallel rank 1 (width 2 only). It holds rank 0's workspace layout and rank 0's
    // persistent layout (SequencePlanImpl::peer_persistent) on ExecutionContext::dev[1]; its KV
    // page pools, KV execution tables and StateImages are mirrors that rank 0's pools drive, so
    // rank 0's bookkeeping names both ranks' storage. Rank 1 reads the Text and MTP KV, the
    // GDP/hidden StateImages, its ReplaySSM records, the prefill hidden and KV rows, and the
    // ordinary or MTP decode frame. Declared before rank 0's storage so it is destroyed after it:
    // rank 0's execution tables hold rank 1's row leases until they are destroyed, and rank 0's
    // graphs hold rank 1 nodes and events.
    struct PeerRuntime {
        PeerRuntime(DeviceContext& device, const SequencePlanImpl& plan,
                    std::shared_ptr<mistral5::DsaHostKv> host_kv);

        [[nodiscard]] static const PersistentLayout& layout(const SequencePlanImpl& plan);

        DeviceContext& device;
        DeviceArena persistent;
        DeviceArena workspace_storage;
        WorkspaceArena work;
        std::unique_ptr<execution::RoutedLane> routed_lane;
        std::unique_ptr<mistral5::DecoderState> decoder;
        std::unique_ptr<mistral5::StateImageDevicePool> state_images;
        std::optional<GdnReplayRecords> replay_records;
        std::optional<ops::GdpReplayFoldPlan> replay_fold;
        // As ProgramImpl::replay_records_at / replay_fold_at, rank 1's.
        std::array<std::optional<GdnReplayRecords>, mistral5::kReplayWidths> replay_records_at;
        std::array<std::optional<ops::GdpReplayFoldPlan>, mistral5::kReplayWidths> replay_fold_at;
        mistral5::RoundState io;
        Tensor prefill_hidden;
        // Causal scoring only: rank 1's copy of the staged hidden columns, the input of its half
        // of the vocabulary-split output head.
        Tensor score_hidden;
        // Views rank 1's ordinary decode frame; empty under a speculative backend.
        execution::OrdinaryPeerFrame ordinary;
    };

    ExecutionContext* execution_context                 = nullptr;
    const execution::ProgramParameters* peer_parameters = nullptr;
    std::unique_ptr<PeerRuntime> peer;
    // Vision: the streaming tower's encoder (on the vision rank's device, made at the first image)
    // and the largest handoff an item took.
    std::unique_ptr<execution::VisionEncoder> vision_encoder;
    std::size_t vision_handoff_peak_bytes = 0;
    // A PrefillSession for the suffix images `uses` of `prompt` (its items and payloads).
    [[nodiscard]] std::unique_ptr<vision::PrefillSession>
    start_vision_prefill(PreparedPromptData& prompt, std::vector<vision::UseSpan> uses);
    // Host tier at tp 2: rank 1's half of every context transfer runs on its transfer stream.
    // peer_transfer_order_ orders each one after rank 1's compute stream (the mirrored pools
    // record and wait it); peer_context_completion_ is context_completion_'s rank 1 twin.
    std::optional<CudaCompletionEvent> peer_transfer_order_;
    std::optional<CudaCompletionEvent> peer_context_completion_;
    // The captured all-reduces' pinned-host transport (tp 2 with CUDA Graphs, unless disabled),
    // attached to peer_events. Declared before peer_events, which points to it, and before the
    // graph families, whose kernels address its slab: both are destroyed first.
    std::optional<ops::PeerMailbox> peer_mailbox;
    // The eager all-reduces' pinned-host transport (prefill chunks), attached to peer_events
    // without P2P. Declared before peer_events, which points to it.
    std::optional<ops::HostExchange> host_exchange;
    // The split-phase sums' direct-copy lanes, attached to peer_events with peer
    // access and no HostExchange. Declared before peer_events, which points to it.
    std::optional<ops::PeerLanes> peer_lanes;
    std::optional<ops::PeerEvents> peer_events;
    std::optional<DecodeGraphPeerBridge> graph_bridge;
    std::optional<execution::TpExecution> tp_execution;
    // Filled at construction: which transport the captured all-reduces ended up with.
    TpTransportStatus tp_transport_status;

    // Exchanges one probe payload through peer_mailbox inside a two-device graph before any
    // decode graph is captured. A hang (WSL2's GPU virtualization is the known case) or a slow
    // round trip drops the mailbox: peer_events falls back to the staged copies for good.
    void probe_peer_mailbox();

    // Called by prepare_graphs() after a mailbox exchange timed out in a graph's first launch (and
    // by recover_peer_transport() after one timed out while serving), with both devices idle:
    // discards every captured graph and steps the transport down once, from the mailbox everywhere
    // to the mailbox with the MTP draft phase on the staged copies (MTP only), then to the staged
    // copies everywhere. `when` completes the recorded reason ("an exchange timed out <when>").
    // Returns false when nothing is left to step down to. The replacement mailbox is fresh: the
    // hung one's words have diverged.
    bool degrade_peer_mailbox(std::string_view when);

    // Program::recover_peer_transport: steps down after an exchange timed out while serving and
    // captures the graphs again, as at startup. Requires an empty Program.
    std::string recover_peer_transport();

    [[nodiscard]] bool tensor_parallel() const noexcept { return peer != nullptr; }

    [[nodiscard]] const execution::TpExecution* tp_binding() const noexcept {
        return tp_execution ? &*tp_execution : nullptr;
    }

    [[nodiscard]] const DecodeGraphPeerBridge* graph_peer_bridge() const noexcept {
        return graph_bridge ? &*graph_bridge : nullptr;
    }

    // A prefill call's copy of tp_execution naming `sequence`'s rank-1 MTP KV row; empty at
    // width 1.
    [[nodiscard]] std::optional<execution::TpExecution>
    prefill_tp_binding(const SequenceState& sequence) const;

    // Waits for rank 1 and then rank 0; at width 1 only rank 0. Throws std::runtime_error when a
    // captured mailbox exchange of the retired work timed out: the two ranks' results diverged.
    void synchronize_devices() const;

    // MemorySummary::cuda_graph_observed_bytes, measured once by prepare_graphs().
    std::array<std::size_t, 2> graph_observed_bytes{};

    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    // The routed stream R of the Text forward and its arena (null: the serial order).
    std::unique_ptr<execution::RoutedLane> routed_lane;
    std::unique_ptr<mistral5::DecoderState> decoder;
    std::unique_ptr<HostKVArena> host_kv_arena;
    std::unique_ptr<LogicalKVPageStore> text_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> text_kv_addresses;
    std::unique_ptr<LogicalKVPageStore> backend_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> backend_kv_addresses;
    std::unique_ptr<HostKVExtentStore> host_kv_extents;
    std::size_t text_host_kv_page_stride    = 0;
    std::size_t backend_host_kv_page_stride = 0;
    std::unique_ptr<mistral5::StateImageDevicePool> state_images;
    std::unique_ptr<mistral5::HostStatePool> host_state_images;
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
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdpReplayFoldPlan> replay_fold;
    // The records and their fold at every width a round may verify (index = verified columns): an
    // MTP round mtp_drafts + 1, a prompt-lookup round wider.
    std::array<std::optional<GdnReplayRecords>, mistral5::kReplayWidths> replay_records_at;
    std::array<std::optional<ops::GdpReplayFoldPlan>, mistral5::kReplayWidths> replay_fold_at;
    mistral5::RoundState io;
    Tensor prefill_hidden;
    std::optional<Tensor> score_hidden;
    Tensor sampling_config;
    Tensor token_counts;

    // Structured output (program/grammar_masks.cpp). Device 0 only (rank 0 samples alone):
    // [ceil(V/32), positions, max_concurrency] mask words, one slot per lane; its pinned twin
    // (plus one staged prefill SamplingConfig per lane); the provider of the current Program call
    // and the dead-end position bits of its compact rows.
    Tensor grammar_masks_device;
    std::optional<PinnedHostBuffer> grammar_masks_host;
    runtime::TokenMaskProvider* round_masks = nullptr;
    std::array<std::uint32_t, kMaximumConcurrency> grammar_dead_positions{};

    class RoundMaskScope {
    public:
        RoundMaskScope(ProgramImpl& program, runtime::TokenMaskProvider* masks) noexcept;
        ~RoundMaskScope();
        RoundMaskScope(const RoundMaskScope&)            = delete;
        RoundMaskScope& operator=(const RoundMaskScope&) = delete;

    private:
        ProgramImpl& program_;
    };

    [[nodiscard]] bool row_constrained(std::size_t row) const noexcept;
    [[nodiscard]] std::size_t grammar_mask_positions() const noexcept;

    // Byte offset of the staged prefill configs in grammar_masks_host: after the mask words,
    // rounded up to alignof(SamplingConfig) (the mask bytes are only a multiple of 4).
    [[nodiscard]] static constexpr std::size_t
    grammar_staged_config_offset(std::size_t mask_bytes) noexcept {
        constexpr std::size_t alignment = alignof(ops::SamplingConfig);
        return (mask_bytes + alignment - 1U) / alignment * alignment;
    }

    // Script mask (EngineOptions::masked_scripts), device 0 only: [ceil(V/32)] allowed-token
    // words uploaded once (install_script_mask) and their host copy, which a structured-output
    // mask is intersected with. Empty when no script is masked.
    Tensor script_mask_device;
    std::vector<std::uint32_t> script_mask_host;
    void install_script_mask(std::span<const std::uint32_t> words);
    // The mask of a row without a structured-output constraint: the script mask at every
    // position (stride 0), or {} (no mask) when no script is masked.
    [[nodiscard]] ops::SamplingMask script_sampling_mask() const noexcept;

    // Fills the lane's slot with the row's masks for (drafts.size() + 1) positions, uploads it on
    // the device stream (before the launch) and returns the row's SamplingMask; an unconstrained
    // row gets script_sampling_mask().
    [[nodiscard]] ops::SamplingMask fill_grammar_mask(std::size_t row, std::uint32_t lane,
                                                      std::span<const TokenId> drafts);
    void bind_prefill_grammar_mask(SequenceState& sequence, RequestControl& request);

    std::vector<SequenceState> continuation_states;
    std::vector<ContinuationSlot> continuation_slots;
    std::vector<SharedPrefixState> shared_prefix_states;
    std::vector<SharedPrefixSlot> shared_prefix_slots;
    std::array<std::uint32_t, kMaximumConcurrency> active_continuations{};
    std::array<RequestControl, kMaximumConcurrency> requests;
    std::array<std::uint64_t, kMaximumConcurrency> lane_epochs{};

    DecodeGraphFamily ordinary_graphs;
    DecodeGraphFamily mtp_graphs;
    // The draft policy: MTP rounds verify mtp_base_width columns
    // (mtp_graphs); a one-row round may verify another window of `lookup_widths` columns (bit w),
    // each with its own one-row graphs: a prompt lookup window (--prompt-lookup; Strata's suffix
    // drafter) or, with --adaptive-draft, the MTP's own drafts cut to the window their stated
    // probabilities favour.
    bool lookup_enabled    = false;
    bool adaptive_enabled  = false;
    unsigned lookup_widths = 0;
    // The drafts a round makes for the next one. mtp_graphs draft mtp_low_drafts (--draft-tokens;
    // mtp_drafts without the adaptive window), the narrow windows of --round-columns
    // (mtp_low_graphs) what they verify, the policy's other windows (mtp_wide_graphs) mtp_drafts.
    // With the adaptive window a one-row round drafts mtp_drafts after a round that kept every
    // draft it verified (the window widens after windows whose drafts were all kept), or when its
    // own window is wider than the base one.
    std::uint32_t mtp_low_drafts = 0;
    std::array<DecodeGraphFamily, mistral5::kMtpDecodeMaximumWidth + 1> mtp_low_graphs;
    bool adaptive_draft_more = false;
    std::optional<::ninfer::spec::DraftPolicy> lookup_policy;
    // One suffix drafter per lane over its ledger, and the lane epoch it was built for (a new
    // request in the lane starts it again).
    std::array<std::unique_ptr<::ninfer::spec::SuffixDrafter>, kMaximumConcurrency> lookup_drafters;
    std::array<std::uint64_t, kMaximumConcurrency> lookup_epochs{};
    std::array<DecodeGraphFamily, mistral5::kMtpDecodeMaximumWidth + 1> mtp_wide_graphs;

    // A one-row round's outcome, given to the policy when the next round starts: its time then
    // covers verify, draft and its own commit (the replay fold runs at the next round's start),
    // as Strata times a round.
    struct LookupObservation {
        bool pending = false;
        bool lookup  = false;
        int t        = 0;
        int accepted = 0;
        int match    = 0;
        // Adaptive window: the stated probabilities of the verified drafts (t - 1 of them).
        bool chances = false;
        std::array<float, mistral5::kMtpDecodeMaximumDrafts> chance{};
        std::uint32_t lane  = 0;
        std::uint64_t epoch = 0; // the lane's request (lane_epochs) the round belonged to
        std::chrono::steady_clock::time_point started{};
        double round_seconds = 0.0; // launch to completion, when the next round is not this lane's
        bool more            = false; // adaptive window: the round drafted the more drafts
        int avail            = 0;     // the drafts it chose its window from
    } lookup_observation;

    // The verified columns of the last launched MTP round (its commit reads them).
    std::uint32_t mtp_round_width = 0;
    // Whether that round's drafts carry their log-probabilities (adaptive window).
    bool mtp_round_logprobs = false;
    // The columns the graph representative of an MTP capture lays out (0 = mtp_base_width).
    std::uint32_t representative_mtp_width = 0;

    std::optional<PinnedHostBuffer> round_host;
    std::optional<PinnedHostBuffer> score_logprobs_host;
    TokenId* host_tokens = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    mistral5::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    mistral5::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    mistral5::MtpDecodeIngress* mtp_host_ingress = nullptr;
    mistral5::MtpDecodeEgress* mtp_host_egress   = nullptr;

    std::size_t workspace_logical_peak_bytes = 0;

    // Rank 1's commit work (fold) joined into rank 0's stream when the commit does not wait.
    std::optional<CudaCompletionEvent> peer_commit_event;
    // Validation and diagnostic hooks of the rounds (null when none is set).
    std::unique_ptr<ValidationHooks> validation;
    // MTP: the draft shortlist head (RoundState::draft_shortlist), when planned.
    std::unique_ptr<execution::DraftShortlist> draft_shortlist;
    // The routed experts of every rank (execution/m5_experts.h).
    M5RoutedExpertRuntime routed_experts;

    // Runs `body`, an execution outside the decode rounds and prefill chunks (the MTP bridge), as
    // one expert window: observed and awaited after it, abandoned once the devices are idle when
    // it fails.
    template <class Body>
    void in_expert_window(Body&& body) {
        std::optional<execution::ExpertWindow> window;
        routed_experts.open_window(window, *this, execution::M5Window::Prompt);
        try {
            body();
            window->observe();
            synchronize_devices();
            window->end();
        } catch (...) {
            try {
                synchronize_devices();
            } catch (...) {}
            window.reset();
            throw;
        }
    }

private:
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

            mistral5::detail::PressureDecision option;
            std::uint32_t continuation_index      = 0;
            std::uint64_t continuation_generation = 0;
            bool shared_owner                     = false;
            std::vector<StateChangeWork> state_changes;
            std::vector<KVChangeWork> main_kv_changes;
            std::vector<KVChangeWork> backend_kv_changes;
            detail::PhysicalDelta committed_delta;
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
    // Context transfers complete on rank 0's transfer stream and, at tp 2, on rank 1's: these
    // record, poll and await both (tp2/program_impl_tp2.cpp).
    void record_context_completion();
    [[nodiscard]] bool context_completion_ready() const;
    void synchronize_context_completion() const;
    void synchronize_context_transfer_streams() const;
    std::vector<TokenId> materialization_ledger_;
    mistral5::detail::ResidentPrefixIdentity materialization_identity_;
    mistral5::detail::PrefixShortlistDigests materialization_prefix_digests_;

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
        mistral5::CaptureStatePlacement state_placement =
            mistral5::CaptureStatePlacement::DeviceFork;
        std::optional<StateImageTransfer> state_snapshot;
        std::optional<KVAddressSpaceHandle> active_text_destination;
        std::optional<KVAddressSpaceHandle> active_backend_destination;
        std::optional<KVActiveSnapshotReservation> text_snapshot;
        std::optional<KVActiveSnapshotReservation> backend_snapshot;
        detail::PhysicalDelta resource_delta;
        detail::PhysicalDelta active_entitlement_delta;
        detail::PhysicalResources capacity_preparation_removed;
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
        detail::PhysicalDelta delta;
    };

    [[nodiscard]] PhysicalReleaseResult
    release_materialization_victim(MaterializationTransaction& transaction, std::size_t position);
    void start_sequence(std::uint32_t lane, SequenceState& sequence,
                        MaterializationTransaction& transaction);
    void release_materialization_staging(MaterializationTransaction& transaction) noexcept;
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill_raw(std::uint32_t lane, runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_raw(std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
               runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_prefill_raw(std::uint32_t lane, bool terminal, runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::ExecutionTiming resolve_pending_raw(
        std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
        std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled,
        std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
        runtime::ExecutionTiming* failed_timing);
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
    [[nodiscard]] detail::PhysicalResources
    owner_exclusive_resources(const SequenceState& sequence) const;
    [[nodiscard]] detail::PhysicalResources
    owner_exclusive_resources(const SharedPrefixState& shared) const;
    // An active sequence's KV entitlement leaves out the prefix pages another owner still
    // references (a retained private source, a shared prefix). Releasing that owner outside the
    // request's own materialization makes them exclusive to the active sequence; this adds them
    // to its entitlement, which a later shared capture subtracts by their reference count.
    void adopt_unshared_active_kv() noexcept;
    [[nodiscard]] detail::PhysicalResources physical_occupancy() const noexcept;
    [[nodiscard]] bool physical_peak_fits(detail::PhysicalResources peak) const noexcept;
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
    [[nodiscard]] mistral5::CheckpointSummary
    checkpoint_summary(const SequenceState& sequence, runtime::CheckpointRef checkpoint,
                       StateImageHandle state, runtime::PrefillWork rebuild_work) const;
    [[nodiscard]] mistral5::ContinuationSummary
    continuation_summary(const SequenceState& sequence) const;
    void populate_continuation_summary(const SequenceState& sequence,
                                       mistral5::ContinuationSummary& summary) const;
    [[nodiscard]] mistral5::SharedPrefixSummary
    shared_prefix_summary(const SharedPrefixState& shared) const;
    [[nodiscard]] std::optional<MaterializationSourceProtection>
    materialization_source_protection(const ResourceCandidateState& candidate) const;
    [[nodiscard]] detail::PhysicalResources
    materialization_deficit(const ResourceCandidateState& candidate) const;
    [[nodiscard]] detail::PhysicalResources
    guided_materialization_deficit(const ResourceCandidateState& candidate,
                                   const detail::PhysicalDelta& pressure) const;
    [[nodiscard]] bool
    protected_materialization_page(const MaterializationSourceProtection* protection,
                                   const KVAddressSpaceStore& addresses, std::uint32_t page_offset,
                                   LogicalKVPageHandle page, bool backend) const;
    [[nodiscard]] std::optional<mistral5::detail::PressureDecision>
    inspect_pressure_option(const SequenceState& sequence, detail::PhysicalResources deficit,
                            const MaterializationSourceProtection* protection           = nullptr,
                            const mistral5::TargetKVRequirement* retained_requirement   = nullptr,
                            std::span<const runtime::CheckpointRef> dropped_checkpoints = {},
                            std::span<const StateImageHandle> released_states           = {},
                            const mistral5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<mistral5::detail::PressureDecision>
    inspect_pressure_successors(const SequenceState& sequence, detail::PhysicalResources residual,
                                const MaterializationSourceProtection* protection,
                                const mistral5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<mistral5::detail::PressureDecision>
    inspect_shared_pressure_successors(
        const SharedPrefixState& shared, detail::PhysicalResources residual,
        const MaterializationSourceProtection* protection,
        const mistral5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] std::optional<mistral5::detail::PressureDecision> inspect_shared_pressure_option(
        const SharedPrefixState& shared, detail::PhysicalResources deficit,
        const MaterializationSourceProtection* protection = nullptr,
        const mistral5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<mistral5::detail::PressureDecision> inspect_shared_pressure_options(
        const SharedPrefixState& shared, detail::PhysicalResources deficit,
        const MaterializationSourceProtection* protection = nullptr,
        const mistral5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] mistral5::detail::PressureDecision
    inspect_eviction_option(const SequenceState& sequence) const;
    [[nodiscard]] mistral5::detail::PressureDecision
    inspect_shared_eviction_option(const SharedPrefixState& shared) const;
    [[nodiscard]] std::optional<mistral5::detail::PressureDecision>
    inspect_checkpoint_drop_option(const SequenceState& sequence,
                                   std::span<const runtime::CheckpointRef> checkpoints) const;
    [[nodiscard]] bool
    pressure_decision_valid(const SequenceState& sequence,
                            const mistral5::detail::PressureDecision& decision,
                            const MaterializationSourceProtection* protection) const;
    [[nodiscard]] bool
    shared_pressure_decision_valid(const SharedPrefixState& shared,
                                   const mistral5::detail::PressureDecision& decision,
                                   const MaterializationSourceProtection* protection) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    checkpoint_restore_requirements(const SequenceKVBundle& kv,
                                    const mistral5::TargetKVRequirement& requirement,
                                    StateImageHandle state) const;
    [[nodiscard]] bool pressure_checkpoint_recovery_impacts(
        const ResourceCandidateState& candidate,
        std::span<const ContinuationHandle* const> private_owners,
        std::span<const mistral5::detail::PressureDecision* const> private_decisions,
        std::span<const runtime::PlanningOwnerId> private_owner_ids,
        std::span<const SharedPrefixHandle* const> shared_owners,
        std::span<const mistral5::detail::PressureDecision* const> shared_decisions,
        std::span<const runtime::PlanningOwnerId> shared_owner_ids,
        std::vector<mistral5::detail::PressureCheckpointRecoveryProjection>& output,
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
    void ordered_reset(SequenceState& sequence);
    [[nodiscard]] StateImageSelectors state_selectors(const SequenceState& sequence) const;
    [[nodiscard]] detail::PhysicalResources
    sequence_exclusive_state_resources(const SequenceState& sequence) const;
    [[nodiscard]] std::uint32_t owned_checkpoint_references(const SequenceState& sequence,
                                                            StateImageHandle state) const noexcept;
    [[nodiscard]] bool state_exclusive_to_sequence(const SequenceState& sequence,
                                                   StateImageHandle state) const noexcept;
    [[nodiscard]] bool compose_pressure_candidate(
        ResourceCandidateState& candidate,
        std::span<const ContinuationHandle* const> pressure_owners,
        std::span<const runtime::PlanningOwnerId> pressure_owner_ids,
        std::span<const mistral5::detail::PressureDecision* const> pressure_options,
        std::span<const SharedPrefixHandle* const> shared_pressure_owners,
        std::span<const runtime::PlanningOwnerId> shared_pressure_owner_ids,
        std::span<const mistral5::detail::PressureDecision* const> shared_pressure_options);
    [[nodiscard]] std::optional<detail::PressureTargetProjection> evaluate_pressure_target(
        const MaterializationSourceProtection* protection,
        std::span<const ContinuationHandle* const> pressure_owners,
        std::span<const mistral5::detail::PressureDecision> pressure_options,
        std::span<const SharedPrefixHandle* const> shared_pressure_owners,
        std::span<const mistral5::detail::PressureDecision> shared_pressure_options,
        std::vector<HostKVPageReplicaRelease>* released_host_pages) const;
    void refresh_state_views(SequenceState& sequence);
    void reserve_state_entitlement(SequenceState& sequence, std::uint32_t slots);
    void settle_state_fork(SequenceState& sequence);
    [[nodiscard]] detail::PhysicalResources
    release_checkpoint_reference(StateImageHandle checkpoint) noexcept;
    [[nodiscard]] bool can_release_shared_prefix_state(std::uint32_t index,
                                                       SharedPrefixSlotRole expected_role) const;
    [[nodiscard]] detail::PhysicalResources
    release_shared_prefix_state_strict(std::uint32_t index,
                                       SharedPrefixSlotRole expected_role) noexcept;
    [[nodiscard]] detail::PhysicalResources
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
    void prepare_graphs();
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config, std::uint32_t accepted_length_steps,
                          std::uint32_t output_tokens);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    // Retains column `column` of the final-normed prefill chunk as `sequence`'s target tail
    // hidden. At tensor-parallel width 2 under MTP, rank 1 retains the same column of its own
    // chunk in the same StateImage slot of its mirror pool.
    void copy_tail(SequenceState& sequence, std::int32_t column);
    void copy_round_token();
    void
    commit_generated_prefix_identity(SequenceState& sequence, std::uint32_t base_ledger_frontier,
                                     std::span<const TokenId> accepted_tokens,
                                     std::optional<std::uint32_t> prefix_execution_split_after);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                    std::uint32_t accepted_tokens, bool terminal,
                                    std::optional<std::uint32_t> prefix_execution_split_after,
                                    runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill(SequenceState& sequence, RequestControl& request,
                    runtime::ExecutionTiming* failed_timing);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    void mark_workspace_usage(std::size_t phase_bytes) noexcept;
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_ordinary_batch(std::span<const std::uint32_t> lanes,
                          std::span<const runtime::RoundBudget> budgets,
                          runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets,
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

    // The tokens of the next prefill step, `segment` tokens before the next capture frontier or
    // the end of the prompt (runtime_support::prompt_step_tokens).
    [[nodiscard]] std::uint32_t prompt_step_tokens(std::uint32_t segment) const noexcept {
        return runtime_support::prompt_step_tokens(segment, prefill_chunk, false);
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
        return draft_window + std::min(draft_window, mistral5::kMtpDecodeMaximumDrafts) + 1U;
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
    [[nodiscard]] mistral5::PagedKVCache* backend_kv_cache() noexcept;
    [[nodiscard]] const mistral5::PagedKVCache* backend_kv_cache() const noexcept;
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState& sequence) const noexcept;
    [[nodiscard]] mistral5::PagedKVCacheView text_kv_view(const SequenceState& sequence) const;
    [[nodiscard]] mistral5::PagedKVCacheView mtp_kv_view(const SequenceState& sequence) const;

    // The two-device (tp 2) helpers; definitions in program/tp2/program_impl_tp2.cpp and the other
    // program/tp2 sources.
private:
    // Constructor steps at tensor-parallel width 2: the width checks and rank 1's runtime, events
    // and mailbox (before rank 0's storage is carved), then rank 1's TpExecution binding (after
    // rank 0's round state exists).
    void construct_tensor_parallel(const SequencePlanImpl& plan, ExecutionContext* execution_in,
                                   const execution::ProgramParameters* peer_parameters_in);
    void bind_tensor_parallel_execution();
    // The Device slot of the StateImage holding `sequence`'s committed continuation (the Fork
    // source while a Fork is pending); empty when either bound image is Host-only.
    [[nodiscard]] std::optional<std::int32_t>
    committed_state_slot(const SequenceState& sequence) const;
    // Rank 1's copy of an I32 control scalar, uploaded on rank 1's stream.
    void set_peer_i32(Tensor& tensor, std::int32_t value);
    void attach_tensor_parallel_mirrors();
    // Tensor-parallel causal scoring: the complete [V,C] logits of rank 0's staged hidden
    // columns [H,C] through the vocabulary-split output head, gathered on rank 0.
    void project_score_tile_split(const Tensor& hidden, const Tensor& logits);

    // True when rank 1 keeps its own copy of every retained target hidden: at tensor-parallel
    // width 2 under MTP, whose bridge reads it on both ranks.
    [[nodiscard]] bool peer_retains_hidden() const noexcept {
        return peer != nullptr && speculative_backend == SpeculativeBackend::Mtp;
    }

    // Rank 1's copy of `sequence.tail_hidden` (peer_retains_hidden() only).
    [[nodiscard]] Tensor peer_tail_hidden(const SequenceState& sequence) const;
    // Uploads the active sequence's Text and backend KV execution rows into the prefill control
    // scalars of every rank.
    void publish_kv_rows(const SequenceState& sequence);
};

} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5::detail {

struct PressurePlanningSessionImpl {
    using Core                         = ProgramImpl;
    using AdmissionCandidate           = mistral5::AdmissionCandidate;
    using CapturePressureCandidate     = mistral5::CapturePressureCandidate;
    using AdmissionCandidateImpl       = mistral5::detail::AdmissionCandidateImpl;
    using CapturePressureCandidateImpl = mistral5::detail::CapturePressureCandidateImpl;
    using CandidateState               = mistral5::detail::ResourceCandidateState;
    using ContinuationHandle           = mistral5::ContinuationHandle;
    using SharedPrefixHandle           = mistral5::SharedPrefixHandle;

    struct Owner {
        const ContinuationHandle* private_handle = nullptr;
        const SharedPrefixHandle* shared_handle  = nullptr;
        runtime::PlanningOwnerId id;
        bool shared = false;
    };

    struct PhysicalCandidateBinding {
        const CandidateState* state                 = nullptr;
        const AdmissionCandidateImpl* admission     = nullptr;
        const CapturePressureCandidateImpl* capture = nullptr;
    };

    struct TargetNode {
        std::uint32_t candidate_index      = 0;
        std::uint32_t victim_choice_offset = 0;
        std::uint32_t victim_choice_count  = 0;
        std::optional<detail::PhysicalResources> assessed_residual;
        std::uint32_t next_expansion_owner = 0;
        std::uint32_t stable_ordinal       = 0;
        bool root_maximal                  = false;
    };

    struct CandidateVictimOptions {
        std::uint32_t owner_index = 0;
        std::vector<PressureDecision> decisions;
        std::uint16_t eviction_choice = 0;
    };

    struct CandidateOptions {
        std::vector<CandidateVictimOptions> victims;
        bool populated = false;
    };

    struct PreparedOwnerDecision {
        std::uint32_t candidate_index = 0;
        std::uint32_t victim_index    = 0;
        std::uint16_t choice          = 0;
        PressureDecision decision;
    };

    struct AssessmentSlot {
        std::vector<runtime::PressureOwnerOutcome> owner_outcomes;
        std::vector<runtime::PressureCheckpointRecoveryImpact> checkpoint_impacts;
        std::vector<runtime::CheckpointRecoveryAlternativeWork> recovery_alternatives;
        std::uint32_t generation = 1;
        bool leased              = false;
    };

    struct ConstructionOption {
        std::size_t victim = 0;
        PressureDecision decision;
        bool identity = false;
    };

    struct ConstructionSlot {
        std::vector<std::uint16_t> choices;
        std::vector<ConstructionOption> options;
        std::size_t next_owner        = 0;
        std::size_t next_option       = 0;
        std::uint32_t candidate_index = 0;
        std::uint32_t generation      = 0;
        std::uint32_t scan_generation = 1;
        detail::PhysicalResources residual;
        bool restore = false;
        bool leased  = false;
    };

    PressurePlanningSessionImpl(
        Core& owner, std::span<const PhysicalCandidateBinding> physical_candidates,
        std::span<const runtime::PlanningCandidateId> admission_candidate_ids,
        std::span<const ContinuationHandle* const> private_owners,
        std::span<const runtime::PlanningOwnerId> private_owner_ids,
        std::span<const SharedPrefixHandle* const> shared_owners,
        std::span<const runtime::PlanningOwnerId> shared_owner_ids);
    ~PressurePlanningSessionImpl() noexcept;

    [[nodiscard]] mistral5::PressureTargetHandle
    identity_target(runtime::PlanningCandidateId candidate) const;
    [[nodiscard]] mistral5::PressureTargetHandle
    root_maximal_target(runtime::PlanningCandidateId root_candidate);
    [[nodiscard]] mistral5::PressureTargetHandle
    maximal_target(runtime::PlanningCandidateId candidate);
    [[nodiscard]] mistral5::PressureConstructionCursor
    begin_construction(mistral5::PressureTargetHandle target, bool restore = false);
    [[nodiscard]] runtime::PressureConstructionStep
    next_construction_option(mistral5::PressureConstructionCursor& cursor);
    void choose_construction(mistral5::PressureConstructionCursor& cursor,
                             runtime::PressureConstructionOptionId option);
    [[nodiscard]] std::optional<mistral5::PressureTargetHandle>
    construction_target(const mistral5::PressureConstructionCursor& cursor);
    [[nodiscard]] ConstructionSlot&
    construction_slot(const mistral5::PressureConstructionCursor& cursor);
    static void release_construction(const void*, std::uint32_t, std::uint32_t) noexcept;
    [[nodiscard]] runtime::PressureTargetGuidance
    guidance_choices(std::uint32_t candidate_index, std::span<const std::uint16_t> choices,
                     std::uint32_t ordinal,
                     std::optional<std::size_t> override_owner = std::nullopt,
                     const PressureDecision* override_decision = nullptr);
    [[nodiscard]] detail::PhysicalResources
    construction_residual(std::uint32_t candidate_index,
                          std::span<const std::uint16_t> choices) const;
    [[nodiscard]] runtime::PressureTargetGuidance guidance(mistral5::PressureTargetHandle target);
    [[nodiscard]] mistral5::AssessedPressureTarget assess(mistral5::PressureTargetHandle target);
    [[nodiscard]] mistral5::PreparedPressureExpansion
    prepare_expansion(mistral5::PressureTargetHandle parent,
                      std::uint32_t maximum_owners = std::numeric_limits<std::uint32_t>::max());
    [[nodiscard]] mistral5::PressureExpansionView
    commit_expansion(mistral5::PreparedPressureExpansion&& prepared);
    void discard_expansion(mistral5::PreparedPressureExpansion&& prepared) noexcept;
    [[nodiscard]] runtime::PrefillWork
    shared_capture_split_prefill_work(const mistral5::AssessedPressureTarget& assessed,
                                      const PreparedPromptData& prompt,
                                      std::span<const std::uint32_t> frontiers) const;
    [[nodiscard]] std::optional<AdmissionCandidate>
    seal(mistral5::AssessedPressureTarget&& assessed, const PreparedPromptData& prompt,
         runtime::FinalScheduleIntent intent);
    [[nodiscard]] std::optional<CapturePressureCandidate>
    seal_capture(mistral5::AssessedPressureTarget&& assessed);

    [[nodiscard]] bool valid(mistral5::PressureTargetHandle target) const noexcept;
    [[nodiscard]] std::uint32_t candidate_index(runtime::PlanningCandidateId candidate) const;
    [[nodiscard]] std::span<const std::uint16_t> victim_choices(const TargetNode& target) const;
    [[nodiscard]] TargetNode* find_target(std::uint32_t candidate_index,
                                          std::span<const std::uint16_t> choices) noexcept;
    [[nodiscard]] const TargetNode*
    find_target(std::uint32_t candidate_index,
                std::span<const std::uint16_t> choices) const noexcept;
    [[nodiscard]] std::uint32_t intern_target(std::uint32_t candidate_index,
                                              std::span<const std::uint16_t> choices,
                                              bool root_maximal = false);
    void index_target(std::uint32_t target_index);
    void populate_options(std::uint32_t candidate_index);
    [[nodiscard]] std::vector<PressureDecision>
    pressure_successors(const CandidateVictimOptions& victim_options,
                        const detail::PhysicalResources& residual,
                        const Core::MaterializationSourceProtection& protection,
                        const PressureDecision* current) const;
    [[nodiscard]] std::uint32_t acquire_assessment_slot();
    static void release_assessment_slot(const void* owner, std::uint32_t slot,
                                        std::uint32_t generation) noexcept;

    Core* program = nullptr;
    runtime::ProgramResourceRevision resource_revision;
    std::uint32_t generation         = 1;
    std::uint32_t scratch_generation = 1;
    std::vector<PhysicalCandidateBinding> candidates;
    std::vector<runtime::PlanningCandidateId> candidate_ids;
    std::vector<Owner> owners;
    std::vector<CandidateOptions> candidate_options;
    std::vector<TargetNode> targets;
    std::vector<std::uint16_t> target_choice_arena;
    std::vector<std::uint16_t> choice_scratch;
    std::vector<std::uint32_t> target_hash_table;
    std::vector<TargetNode> expansion_scratch;
    std::vector<PreparedOwnerDecision> prepared_owner_decisions;
    std::vector<mistral5::PressureTargetHandle> committed_children;
    std::vector<const ContinuationHandle*> selected_private_owners;
    std::vector<runtime::PlanningOwnerId> selected_private_owner_ids;
    std::vector<const PressureDecision*> selected_private_decisions;
    std::vector<const SharedPrefixHandle*> selected_shared_owners;
    std::vector<runtime::PlanningOwnerId> selected_shared_owner_ids;
    std::vector<const PressureDecision*> selected_shared_decisions;
    std::vector<const ContinuationHandle*> recovery_private_owners;
    std::vector<const PressureDecision*> recovery_private_decisions;
    std::vector<runtime::PlanningOwnerId> recovery_private_owner_ids;
    std::vector<const SharedPrefixHandle*> recovery_shared_owners;
    std::vector<const PressureDecision*> recovery_shared_decisions;
    std::vector<runtime::PlanningOwnerId> recovery_shared_owner_ids;
    std::vector<const PressureDecision*> projected_owner_decisions;
    std::vector<runtime::PressureOwnerOutcome> assessment_outcomes;
    std::vector<PressureCheckpointRecoveryProjection> assessment_impact_projections;
    std::vector<runtime::CheckpointRecoveryAlternativeWork> assessment_recovery_alternatives;
    Core::PressureRecoveryScratch recovery_scratch;
    std::vector<runtime::PressureOwnerOutcome> guidance_outcomes;
    std::vector<runtime::PressureCheckpointOutcome> guidance_checkpoint_changes;
    std::vector<runtime::PressureOwnerRecoveryGuidance> guidance_recovery;
    std::array<ConstructionSlot, 4> construction_slots;
    std::uint32_t construction_generation = 0;
    std::array<AssessmentSlot, 2> assessment_slots;
    std::uint32_t prepared_new_count = 0;
    std::uint32_t prepared_owner_end = 0;
    std::size_t scratch_choice_mark  = 0;
    bool scratch_live                = false;
};



} // namespace ninfer::models::mistral5::detail
