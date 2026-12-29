#pragma once

#include "models/lanes/program.h"

#include <stdexcept>
#include <string>
#include <utility>

// The definitions of the lane Program contract. Only the source of a family that instantiates it
// (program/program.cpp) includes this file, after the family's own types:
//
//   template struct ninfer::models::lanes::ProgramContract<ProgramFamily>;
namespace ninfer::models::lanes {

// Device memory the startup takes beyond a layout without a drafter's round allowance (the
// instantiation of the decode graph, for a moment) or without a graph allowance (the kernels' code
// of the first launches).
constexpr std::size_t kStartupMarginBytes = std::size_t{24} << 20;

template <class Family>
ProgramContract<Family>::CaptureAssessment::CaptureAssessment() = default;

template <class Family>
ProgramContract<Family>::SequencePlan::SequencePlan(
    std::unique_ptr<PlannedSequence<Layout>> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::SequencePlan::SequencePlan(SequencePlan&&) noexcept = default;

template <class Family>
typename ProgramContract<Family>::SequencePlan&
ProgramContract<Family>::SequencePlan::operator=(SequencePlan&&) noexcept = default;

template <class Family>
ProgramContract<Family>::SequencePlan::~SequencePlan() = default;

template <class Family>
std::uint32_t ProgramContract<Family>::SequencePlan::capacity() const noexcept {
    return impl_ != nullptr ? impl_->layout.capacity : 0;
}

template <class Family>
std::uint32_t ProgramContract<Family>::SequencePlan::kv_capacity() const noexcept {
    return impl_ != nullptr ? impl_->kv_capacity : 0;
}

template <class Family>
std::uint32_t ProgramContract<Family>::SequencePlan::max_concurrency() const noexcept {
    return impl_ != nullptr ? impl_->layout.max_concurrency : 0;
}

template <class Family>
std::size_t ProgramContract<Family>::SequencePlan::device_reservation_bytes() const noexcept {
    return impl_ != nullptr ? impl_->device_reservation_bytes : 0;
}

template <class Family>
std::size_t ProgramContract<Family>::SequencePlan::workspace_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->layout.workspace_bytes : 0;
}

template <class Family>
ProgramContract<Family>::SequencePlanner::SequencePlanner(
    std::unique_ptr<SequencePlannerState<Layout>> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept = default;

template <class Family>
typename ProgramContract<Family>::SequencePlanner&
ProgramContract<Family>::SequencePlanner::operator=(SequencePlanner&&) noexcept = default;

template <class Family>
ProgramContract<Family>::SequencePlanner::~SequencePlanner() = default;

template <class Family>
const runtime::SequenceCapacityCurve&
ProgramContract<Family>::SequencePlanner::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ != nullptr ? impl_->curve : empty;
}

template <class Family>
std::size_t ProgramContract<Family>::SequencePlanner::kv_pool_bytes(
    std::uint32_t main_page_groups) const noexcept {
    return impl_ != nullptr ? impl_->layout.page_group_bytes * main_page_groups : 0;
}

template <class Family>
std::size_t ProgramContract<Family>::SequencePlanner::state_image_bytes() const noexcept {
    if constexpr (Family::kContextPool) {
        return impl_ != nullptr ? impl_->layout.image_bytes : 0;
    } else {
        return 0;
    }
}

template <class Family>
std::size_t ProgramContract<Family>::SequencePlanner::head_screen_bytes() const noexcept {
    if constexpr (Family::kHeadScreen) {
        return impl_ != nullptr ? impl_->layout.head_screen_bytes : 0;
    } else {
        return 0;
    }
}

template <class Family>
typename ProgramContract<Family>::SequencePlan ProgramContract<Family>::SequencePlanner::finalize(
    std::uint32_t main_page_groups, std::uint32_t state_images, bool head_screen) && {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    auto plan          = std::make_unique<PlannedSequence<Layout>>();
    plan->layout       = impl_->layout;
    std::size_t beside = 0;
    if constexpr (Family::kContextPool) {
        beside += plan->layout.take_state_images(state_images);
    } else if (state_images != 0) {
        refuse_call<Family>("a state image beside the lanes");
    }
    if constexpr (Family::kHeadScreen) {
        if (head_screen) { beside += plan->layout.take_head_screen(); }
    } else if (head_screen) {
        refuse_call<Family>("a screen of the output head");
    }
    plan->main_page_groups         = main_page_groups;
    plan->kv_capacity              = impl_->curve.resolved_tokens(main_page_groups);
    plan->device_reservation_bytes = impl_->curve.reservation_bytes(main_page_groups) + beside;
    impl_.reset();
    return SequencePlan(std::move(plan));
}

template <class Family>
ProgramContract<Family>::RequestBasePlan::RequestBasePlan(
    std::unique_ptr<RequestBasePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept = default;

template <class Family>
typename ProgramContract<Family>::RequestBasePlan&
ProgramContract<Family>::RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;

template <class Family>
ProgramContract<Family>::RequestBasePlan::~RequestBasePlan() = default;

template <class Family>
const runtime::RequestPlanSummary&
ProgramContract<Family>::RequestBasePlan::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

template <class Family>
const runtime::PreparedContextCache&
ProgramContract<Family>::RequestBasePlan::context_cache() const noexcept {
    static const PreparedContextCache empty;
    return impl_ != nullptr ? impl_->context_cache : empty;
}

template <class Family>
std::optional<typename ProgramContract<Family>::PrefixShortlistKey>
ProgramContract<Family>::RequestBasePlan::prefix_shortlist_key(
    std::uint32_t frontier) const noexcept {
    if (impl_ == nullptr || frontier == 0 || frontier >= impl_->digests.size()) {
        return std::nullopt;
    }
    return PrefixShortlistKey{.digests      = impl_->digests[frontier],
                              .frontier     = frontier,
                              .identity_tag = kPrefixIdentityTag};
}

template <class Family>
std::optional<runtime::PrefillWork>
ProgramContract<Family>::RequestBasePlan::shared_candidate_rebuild_work(
    std::uint32_t frontier) const noexcept {
    if constexpr (Family::kContextPool) {
        if (impl_ == nullptr || frontier == 0 || frontier != impl_->cut) { return std::nullopt; }
        return impl_->cut_work;
    } else {
        return std::nullopt;
    }
}

template <class Family>
ProgramContract<Family>::AdmissionCandidate::AdmissionCandidate(
    std::unique_ptr<AdmissionCandidateImpl> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::AdmissionCandidate::AdmissionCandidate(AdmissionCandidate&&) noexcept =
    default;

template <class Family>
typename ProgramContract<Family>::AdmissionCandidate&
ProgramContract<Family>::AdmissionCandidate::operator=(AdmissionCandidate&&) noexcept = default;

template <class Family>
ProgramContract<Family>::AdmissionCandidate::~AdmissionCandidate() = default;

template <class Family>
const runtime::RequestPlanSummary&
ProgramContract<Family>::AdmissionCandidate::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

template <class Family>
const runtime::IdentityMaterializationAssessment&
ProgramContract<Family>::AdmissionCandidate::identity_assessment() const noexcept {
    static const runtime::IdentityMaterializationAssessment empty;
    return impl_ != nullptr ? impl_->identity : empty;
}

template <class Family>
ProgramContract<Family>::CapturePressureCandidate::CapturePressureCandidate(
    std::unique_ptr<CapturePressureCandidateImpl> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::CapturePressureCandidate::CapturePressureCandidate(
    CapturePressureCandidate&&) noexcept = default;

template <class Family>
typename ProgramContract<Family>::CapturePressureCandidate&
ProgramContract<Family>::CapturePressureCandidate::operator=(CapturePressureCandidate&&) noexcept =
    default;

template <class Family>
ProgramContract<Family>::CapturePressureCandidate::~CapturePressureCandidate() = default;

template <class Family>
ProgramContract<Family>::PressurePlanningSession::PressurePlanningSession(
    std::unique_ptr<PressurePlanningSessionImpl> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::PressurePlanningSession::PressurePlanningSession(
    PressurePlanningSession&&) noexcept = default;

template <class Family>
typename ProgramContract<Family>::PressurePlanningSession&
ProgramContract<Family>::PressurePlanningSession::operator=(PressurePlanningSession&&) noexcept =
    default;

template <class Family>
ProgramContract<Family>::PressurePlanningSession::~PressurePlanningSession() = default;

template <class Family>
typename ProgramContract<Family>::PressureTargetHandle
ProgramContract<Family>::PressurePlanningSession::identity_target(
    runtime::PlanningCandidateId candidate) const {
    return impl_->identity_target(candidate);
}

template <class Family>
typename ProgramContract<Family>::PressureTargetHandle
ProgramContract<Family>::PressurePlanningSession::root_maximal_target(
    runtime::PlanningCandidateId root_candidate) {
    return impl_->root_maximal_target(root_candidate);
}

template <class Family>
typename ProgramContract<Family>::PressureTargetHandle
ProgramContract<Family>::PressurePlanningSession::maximal_target(
    runtime::PlanningCandidateId candidate) {
    return impl_->maximal_target(candidate);
}

template <class Family>
typename ProgramContract<Family>::PressureConstructionCursor
ProgramContract<Family>::PressurePlanningSession::begin_construction(PressureTargetHandle target,
                                                                     bool restore) {
    return impl_->begin_construction(target, restore);
}

template <class Family>
runtime::PressureConstructionStep
ProgramContract<Family>::PressurePlanningSession::next_construction_option(
    PressureConstructionCursor& cursor) {
    return impl_->next_construction_option(cursor);
}

template <class Family>
void ProgramContract<Family>::PressurePlanningSession::choose_construction(
    PressureConstructionCursor& cursor, runtime::PressureConstructionOptionId option) {
    impl_->choose_construction(cursor, option);
}

template <class Family>
std::optional<typename ProgramContract<Family>::PressureTargetHandle>
ProgramContract<Family>::PressurePlanningSession::construction_target(
    const PressureConstructionCursor& cursor) {
    return impl_->construction_target(cursor);
}

template <class Family>
runtime::PressureTargetGuidance
ProgramContract<Family>::PressurePlanningSession::guidance(PressureTargetHandle target) {
    return impl_->guidance(target);
}

template <class Family>
typename ProgramContract<Family>::AssessedPressureTarget
ProgramContract<Family>::PressurePlanningSession::assess(PressureTargetHandle target) {
    return impl_->assess(target);
}

// A child acts on one more owner: there are few, so an expansion is always complete.
template <class Family>
typename ProgramContract<Family>::PreparedPressureExpansion
ProgramContract<Family>::PressurePlanningSession::prepare_expansion(PressureTargetHandle parent,
                                                                    std::uint32_t) {
    return impl_->prepare_expansion(parent);
}

template <class Family>
typename ProgramContract<Family>::PressureExpansionView
ProgramContract<Family>::PressurePlanningSession::commit_expansion(
    PreparedPressureExpansion&& prepared) {
    return impl_->commit_expansion(std::move(prepared));
}

template <class Family>
void ProgramContract<Family>::PressurePlanningSession::discard_expansion(
    PreparedPressureExpansion&&) noexcept {}

// The prefill stops at the end of the leading block whether it is captured or not.
template <class Family>
runtime::PrefillWork
ProgramContract<Family>::PressurePlanningSession::shared_capture_split_prefill_work(
    const AssessedPressureTarget& assessed, const PreparedPrompt&,
    std::span<const std::uint32_t>) const {
    return assessed.assessment_.machine_work.remaining_prefill_work;
}

template <class Family>
std::optional<typename ProgramContract<Family>::ResourcePlan>
ProgramContract<Family>::PressurePlanningSession::seal(AssessedPressureTarget&& assessed,
                                                       const PreparedPrompt&,
                                                       runtime::FinalScheduleIntent intent) {
    if (impl_ == nullptr || assessed.session_ != impl_.get() || !assessed.executable_) {
        throw std::logic_error(std::string(Family::kName) +
                               " pressure: the target cannot be sealed");
    }
    if (assessed.assessment_.physical_status != runtime::MaterializationPhysicalStatus::Feasible) {
        return std::nullopt;
    }
    impl_->schedule_captures(*assessed.executable_->impl_, intent.shared_capture_frontiers);
    return ResourcePlan(std::move(*assessed.executable_), impl_->revision(), false);
}

template <class Family>
std::optional<typename ProgramContract<Family>::CapturePressurePlan>
ProgramContract<Family>::PressurePlanningSession::seal_capture(AssessedPressureTarget&& assessed) {
    if (impl_ == nullptr || assessed.session_ != impl_.get() || !assessed.capture_executable_) {
        throw std::logic_error(std::string(Family::kName) +
                               " pressure: the capture target cannot be sealed");
    }
    if (assessed.assessment_.physical_status != runtime::MaterializationPhysicalStatus::Feasible) {
        return std::nullopt;
    }
    return CapturePressurePlan(std::move(*assessed.capture_executable_), impl_->revision());
}

template <class Family>
ProgramContract<Family>::CapturePressurePlanningSession::CapturePressurePlanningSession(
    CapturePressurePlanningSession&&) noexcept = default;

template <class Family>
typename ProgramContract<Family>::CapturePressurePlanningSession&
ProgramContract<Family>::CapturePressurePlanningSession::operator=(
    CapturePressurePlanningSession&&) noexcept = default;

template <class Family>
ProgramContract<Family>::CapturePressurePlanningSession::~CapturePressurePlanningSession() =
    default;

template <class Family>
typename ProgramContract<Family>::PressureTargetHandle
ProgramContract<Family>::CapturePressurePlanningSession::identity_target() const {
    return session_.identity_target(candidate_id());
}

template <class Family>
runtime::PressureTargetGuidance
ProgramContract<Family>::CapturePressurePlanningSession::guidance(PressureTargetHandle target) {
    return session_.guidance(target);
}

template <class Family>
typename ProgramContract<Family>::AssessedPressureTarget
ProgramContract<Family>::CapturePressurePlanningSession::assess(PressureTargetHandle target) {
    return session_.assess(target);
}

template <class Family>
typename ProgramContract<Family>::PreparedPressureExpansion
ProgramContract<Family>::CapturePressurePlanningSession::prepare_expansion(
    PressureTargetHandle parent) {
    return session_.prepare_expansion(parent);
}

template <class Family>
typename ProgramContract<Family>::PressureExpansionView
ProgramContract<Family>::CapturePressurePlanningSession::commit_expansion(
    PreparedPressureExpansion&& prepared) {
    return session_.commit_expansion(std::move(prepared));
}

template <class Family>
void ProgramContract<Family>::CapturePressurePlanningSession::discard_expansion(
    PreparedPressureExpansion&& prepared) noexcept {
    session_.discard_expansion(std::move(prepared));
}

template <class Family>
std::optional<typename ProgramContract<Family>::CapturePressurePlan>
ProgramContract<Family>::CapturePressurePlanningSession::seal(AssessedPressureTarget&& assessed) {
    return session_.seal_capture(std::move(assessed));
}

template <class Family>
ProgramContract<Family>::Program::Program(std::unique_ptr<ProgramImpl> impl) noexcept
    : impl_(std::move(impl)) {}

template <class Family>
ProgramContract<Family>::Program::~Program() noexcept = default;

template <class Family>
typename ProgramContract<Family>::RequestBasePlan
ProgramContract<Family>::Program::plan_request(const PreparedPrompt& prompt,
                                               const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(prompt, options);
}

template <class Family>
std::vector<float> ProgramContract<Family>::Program::causal_score(PreparedPrompt&& prompt,
                                                                  std::uint32_t first_target) {
    return impl_->causal_score(std::move(prompt), first_target);
}

template <class Family>
std::uint32_t ProgramContract<Family>::Program::disk_resume_tokens(const PreparedPrompt&) {
    return 0;
}

template <class Family>
runtime::LaneId
ProgramContract<Family>::Program::admission_lane(const ContinuationHandle* source) const
    requires(Family::kContextPool)
{
    return impl_->admission_lane(source);
}

template <class Family>
std::optional<typename ProgramContract<Family>::AdmissionCandidate>
ProgramContract<Family>::Program::inspect_admission(
    const PreparedPrompt& prompt, const RequestBasePlan& base, runtime::LaneId destination,
    const ContinuationHandle* source, const SharedPrefixHandle* shared_source,
    std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source) {
    return impl_->inspect_admission(prompt, base, destination, source, shared_source, checkpoint,
                                    must_retain_private_source);
}

template <class Family>
std::optional<typename ProgramContract<Family>::ResourcePlan>
ProgramContract<Family>::Program::seal_identity(const AdmissionCandidate& candidate,
                                                const PreparedPrompt&,
                                                runtime::FinalScheduleIntent intent) {
    std::optional<AdmissionCandidate> sealed = impl_->seal_identity(candidate, intent);
    if (!sealed) { return std::nullopt; }
    return ResourcePlan(std::move(*sealed), impl_->resource_revision(), false);
}

template <class Family>
typename ProgramContract<Family>::PressurePlanningSession
ProgramContract<Family>::Program::begin_pressure_planning(
    std::span<const AdmissionCandidate* const> candidates,
    std::span<const runtime::PlanningCandidateId> candidate_ids,
    std::span<const ContinuationHandle* const> private_owners,
    std::span<const runtime::PlanningOwnerId> private_owner_ids,
    std::span<const SharedPrefixHandle* const> shared_owners,
    std::span<const runtime::PlanningOwnerId> shared_owner_ids) {
    return PressurePlanningSession(impl_->begin_pressure_planning(candidates, candidate_ids,
                                                                  private_owners, private_owner_ids,
                                                                  shared_owners, shared_owner_ids));
}

template <class Family>
runtime::PrefillWork ProgramContract<Family>::Program::shared_capture_split_prefill_work(
    const AdmissionCandidate& candidate, const PreparedPrompt&, std::span<const std::uint32_t>) {
    return candidate.identity_assessment().machine_work.remaining_prefill_work;
}

template <class Family>
runtime::ContextTransactionReserveStatus
ProgramContract<Family>::Program::start_resource_transaction(
    ResourcePlan&& plan, PreparedPrompt&& prompt, runtime::CancellationFlagView cancellation) {
    if (plan.resource_revision() != impl_->resource_revision()) {
        return runtime::ContextTransactionReserveStatus::Aborted;
    }
    return impl_->start_resource_transaction(std::move(plan.admission_), std::move(prompt),
                                             cancellation);
}

template <class Family>
std::optional<typename ProgramContract<Family>::PersistentBackfillProof>
ProgramContract<Family>::Program::prove_persistent_backfill(const RequestBasePlan&,
                                                            const ResourcePlan&,
                                                            std::span<const SequenceHandle>) const {
    return std::nullopt;
}

template <class Family>
typename ProgramContract<Family>::ContextTransactionProgress
ProgramContract<Family>::Program::progress_context_transaction(
    runtime::CancellationFlagView cancellation) {
    return impl_->progress_context_transaction(cancellation);
}

template <class Family>
void ProgramContract<Family>::Program::finalize_context_transaction() noexcept {
    impl_->finalize_context_transaction();
}

template <class Family>
bool ProgramContract<Family>::Program::has_context_transaction() const noexcept {
    return impl_->has_context_transaction();
}

template <class Family>
typename ProgramContract<Family>::PrefillProgress
ProgramContract<Family>::Program::advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing,
                                                  runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, failed_timing, masks);
}

// Nothing private is captured: a conversation's checkpoints are its endpoint and its prompt anchor.
template <class Family>
typename ProgramContract<Family>::CaptureAssessment
ProgramContract<Family>::Program::inspect_capture(
    const CaptureOffer& offer, const SharedPrefixHandle* exact_shared,
    const SharedPrefixHandle* replacement,
    std::optional<runtime::CheckpointRef> private_replacement,
    bool permit_shared_publication) const {
    if (private_replacement) { refuse_call<Family>("a private capture"); }
    return impl_->inspect_capture(offer, exact_shared, replacement, permit_shared_publication);
}

template <class Family>
std::vector<runtime::CheckpointRecoveryAlternativeWork>
ProgramContract<Family>::Program::checkpoint_recovery_work(
    const ContinuationHandle& owner, runtime::CheckpointRef checkpoint) const {
    return impl_->checkpoint_recovery_work(owner, checkpoint);
}

template <class Family>
std::vector<runtime::CheckpointRecoveryAlternativeWork>
ProgramContract<Family>::Program::checkpoint_recovery_work(const SharedPrefixHandle& owner,
                                                           runtime::CheckpointRef) const {
    return impl_->checkpoint_recovery_work(owner);
}

template <class Family>
typename ProgramContract<Family>::CapturePressurePlanningSession
ProgramContract<Family>::Program::begin_capture_pressure_planning(
    const CaptureAssessment& assessment, std::span<const ContinuationHandle* const> private_owners,
    std::span<const runtime::PlanningOwnerId> private_owner_ids,
    std::span<const SharedPrefixHandle* const> shared_owners,
    std::span<const runtime::PlanningOwnerId> shared_owner_ids) {
    auto session = impl_->begin_capture_pressure_planning(
        assessment, private_owners, private_owner_ids, shared_owners, shared_owner_ids);
    return CapturePressurePlanningSession(
        CapturePressureCandidate(
            std::make_unique<CapturePressureCandidateImpl>(assessment.implementation->candidate)),
        PressurePlanningSession(std::move(session)));
}

template <class Family>
bool ProgramContract<Family>::Program::shared_capture_matches(
    const CaptureOffer& offer, const SharedPrefixHandle& shared) const {
    return impl_->shared_capture_matches(offer, shared);
}

template <class Family>
void ProgramContract<Family>::Program::skip_capture(CaptureOffer&& offer) {
    impl_->skip_capture(std::move(offer));
}

template <class Family>
runtime::ContextTransactionReserveStatus ProgramContract<Family>::Program::reserve_active_capture(
    CaptureOffer&&, const SharedPrefixHandle*, const SharedPrefixHandle*,
    std::optional<runtime::CheckpointRef>, bool, runtime::CancellationFlagView) {
    refuse_call<Family>("a private capture");
}

template <class Family>
runtime::ContextTransactionReserveStatus
ProgramContract<Family>::Program::reserve_active_capture_with_pressure(
    CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
    const SharedPrefixHandle* replacement,
    std::optional<runtime::CheckpointRef> private_replacement, bool permit_shared_publication,
    CapturePressurePlan&& plan, runtime::CancellationFlagView cancellation) {
    if (exact_shared != nullptr || private_replacement || !permit_shared_publication ||
        plan.pressure_.impl_ == nullptr) {
        refuse_call<Family>("a private capture");
    }
    return impl_->reserve_active_capture(std::move(offer), replacement, *plan.pressure_.impl_,
                                         plan.resource_revision(), cancellation);
}

template <class Family>
typename ProgramContract<Family>::PendingBatch ProgramContract<Family>::Program::decode(
    std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, failed_timing, masks);
}

template <class Family>
bool ProgramContract<Family>::Program::sampling_bypass_hooks() const noexcept {
    return false;
}

template <class Family>
runtime::ExecutionTiming ProgramContract<Family>::Program::append_forced_tokens(
    std::span<const SequenceHandle> sequences, std::span<const TokenId> row_major_tokens,
    std::uint32_t row_stride, std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    runtime::ExecutionTiming*) {
    return impl_->append_forced_tokens(sequences, row_major_tokens, row_stride,
                                       prefix_execution_splits);
}

template <class Family>
typename ProgramContract<Family>::CommitResult ProgramContract<Family>::Program::commit(
    PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
    runtime::CommitObservation observation, runtime::ExecutionTiming*) {
    return impl_->commit(std::move(pending), decisions, observation);
}

template <class Family>
typename ProgramContract<Family>::DiscardResult
ProgramContract<Family>::Program::abort_pending(PendingBatch&& pending) noexcept {
    return impl_->abort_pending(std::move(pending));
}

template <class Family>
typename ProgramContract<Family>::FinishResult
ProgramContract<Family>::Program::finish(SequenceHandle sequence) noexcept {
    return impl_->finish(sequence);
}

template <class Family>
typename ProgramContract<Family>::FinishResult
ProgramContract<Family>::Program::finish_cancelled(SequenceHandle sequence) noexcept {
    return impl_->finish(sequence);
}

template <class Family>
typename ProgramContract<Family>::AbortResult
ProgramContract<Family>::Program::abort(SequenceHandle sequence) noexcept {
    return impl_->abort(sequence);
}

template <class Family>
std::optional<std::uint32_t> ProgramContract<Family>::Program::device_kv_lease_settlement_tokens(
    SequenceHandle sequence, std::uint32_t forced_span_tokens) const noexcept {
    return impl_->device_kv_lease_settlement_tokens(sequence, forced_span_tokens);
}

template <class Family>
std::optional<typename ProgramContract<Family>::DeviceKVLeaseShortfall>
ProgramContract<Family>::Program::device_kv_lease_shortfall(
    SequenceHandle sequence) const noexcept {
    return impl_->device_kv_lease_shortfall(sequence);
}

template <class Family>
bool ProgramContract<Family>::Program::resume_device_kv_lease(SequenceHandle sequence) noexcept {
    return impl_->resume_device_kv_lease(sequence);
}

template <class Family>
typename ProgramContract<Family>::DeviceKVPages
ProgramContract<Family>::Program::retained_device_kv_pages(
    const ContinuationHandle& continuation) const noexcept {
    return impl_->retained_device_kv_pages(continuation);
}

template <class Family>
typename ProgramContract<Family>::DeviceKVPages
ProgramContract<Family>::Program::retained_device_kv_pages(
    const SharedPrefixHandle& shared) const noexcept {
    return impl_->retained_device_kv_pages(shared);
}

// What moving an idle owner to the Host could free: nothing, without a Host tier.
template <class Family>
typename ProgramContract<Family>::DeviceKVPages
ProgramContract<Family>::Program::idle_device_kv_pages(const ContinuationHandle&) const {
    return {};
}

template <class Family>
typename ProgramContract<Family>::DeviceKVPages
ProgramContract<Family>::Program::idle_device_kv_pages(const SharedPrefixHandle&) const {
    return {};
}

template <class Family>
std::vector<typename ProgramContract<Family>::DeviceKVPages>
ProgramContract<Family>::Program::releasable_device_kv_pages(
    std::span<const ContinuationHandle* const> continuations,
    std::span<const SharedPrefixHandle* const> shared) const {
    return impl_->releasable_device_kv_pages(continuations, shared);
}

template <class Family>
typename ProgramContract<Family>::DeviceKVPages
ProgramContract<Family>::Program::device_kv_available_pages() const noexcept {
    return impl_->device_kv_available_pages();
}

template <class Family>
std::optional<typename ProgramContract<Family>::ContinuationSummary>
ProgramContract<Family>::Program::demote_retained_kv_for_lease(const ContinuationHandle&,
                                                               DeviceKVPages) noexcept {
    return std::nullopt;
}

template <class Family>
std::optional<typename ProgramContract<Family>::SharedPrefixSummary>
ProgramContract<Family>::Program::demote_retained_shared_kv_for_lease(const SharedPrefixHandle&,
                                                                      DeviceKVPages) noexcept {
    return std::nullopt;
}

template <class Family>
bool ProgramContract<Family>::Program::idle_device_kv_offload() const noexcept {
    return false;
}

template <class Family>
std::optional<std::size_t> ProgramContract<Family>::Program::idle_device_kv_host_bytes(
    const ContinuationHandle&) const noexcept {
    return std::nullopt;
}

template <class Family>
std::size_t ProgramContract<Family>::Program::host_kv_free_bytes() const noexcept {
    return 0;
}

template <class Family>
typename ProgramContract<Family>::DeviceKVCompaction
ProgramContract<Family>::Program::compact_device_kv() {
    return {};
}

template <class Family>
bool ProgramContract<Family>::Program::disk_cache_enabled() const noexcept {
    return false;
}

template <class Family>
std::uint32_t ProgramContract<Family>::Program::disk_cache_idle_ms() const noexcept {
    return 0;
}

template <class Family>
typename ProgramContract<Family>::DiskCacheSave
ProgramContract<Family>::Program::disk_cache_save_one(const std::function<bool()>&) {
    return DiskCacheSave::NothingToSave;
}

template <class Family>
std::uint32_t ProgramContract<Family>::Program::disk_cache_flush_seconds() const noexcept {
    return 0;
}

template <class Family>
bool ProgramContract<Family>::Program::disk_cache_drain(std::chrono::steady_clock::time_point) {
    return true;
}

template <class Family>
std::string ProgramContract<Family>::Program::disk_cache_status() const {
    return {};
}

template <class Family>
typename ProgramContract<Family>::ReleaseResult
ProgramContract<Family>::Program::release_continuation(ContinuationHandle&& continuation) noexcept {
    return impl_->release_continuation(std::move(continuation));
}

template <class Family>
std::optional<typename ProgramContract<Family>::ContinuationSummary>
ProgramContract<Family>::Program::drop_continuation_anchor(const ContinuationHandle&,
                                                           runtime::CheckpointRef) noexcept {
    return std::nullopt;
}

template <class Family>
typename ProgramContract<Family>::ReleaseResult
ProgramContract<Family>::Program::release_shared_prefix(SharedPrefixHandle&& shared) noexcept {
    return impl_->release_shared_prefix(std::move(shared));
}

template <class Family>
void ProgramContract<Family>::Program::fail_all_cleanup() noexcept {
    impl_->fail_all_cleanup();
}

template <class Family>
bool ProgramContract<Family>::Program::isolated_request_feasible(
    const RequestBasePlan& base) const noexcept {
    return impl_->isolated_request_feasible(base);
}

template <class Family>
runtime::ProgramResourceRevision
ProgramContract<Family>::Program::resource_revision() const noexcept {
    return impl_->resource_revision();
}

template <class Family>
typename ProgramContract<Family>::PhysicalUsageSnapshot
ProgramContract<Family>::Program::physical_usage() const noexcept {
    return impl_->physical_usage();
}

template <class Family>
SpeculativeTotals ProgramContract<Family>::Program::speculative_totals() const noexcept {
    return impl_->speculative_totals();
}

template <class Family>
MemorySummary ProgramContract<Family>::Program::memory_summary() const noexcept {
    return impl_->memory_summary();
}

template <class Family>
void ProgramContract<Family>::Program::reset_memory_peaks() noexcept {
    impl_->reset_memory_peaks();
}

template <class Family>
const TpTransportStatus& ProgramContract<Family>::Program::tp_transport() const noexcept {
    return impl_->tp_transport();
}

template <class Family>
bool ProgramContract<Family>::Program::peer_exchange_timed_out() const noexcept {
    return false;
}

template <class Family>
std::string ProgramContract<Family>::Program::recover_peer_transport() {
    refuse_call<Family>("peer transport recovery");
}

template <class Family>
std::unique_ptr<typename ProgramContract<Family>::Program>
ProgramContract<Family>::Access::make_program(std::unique_ptr<ProgramImpl> impl) {
    return std::unique_ptr<Program>(new Program(std::move(impl)));
}

template <class Family>
typename ProgramContract<Family>::SequencePlanner ProgramContract<Family>::make_sequence_planner(
    const Parameters& parameters, const Parameters* peer_parameters, ExecutionContext& execution,
    const EngineOptions& options) {
    if ((peer_parameters != nullptr) != (execution.tp == 2) || options.tp != execution.tp) {
        throw std::logic_error(std::string(Family::kName) +
                               " sequence planner does not match the tensor-parallel width");
    }
    auto planner         = std::make_unique<SequencePlannerState<Layout>>();
    planner->layout      = Family::plan_layout(parameters, peer_parameters, options);
    const Layout& layout = planner->layout;
    // Every lane addresses max_context positions of global KV; the pool is that and no more. What
    // a context pool keeps shares it with the running requests.
    const std::uint32_t lane_pages =
        (layout.capacity + layout.page_tokens - 1U) / layout.page_tokens;
    runtime::SequenceCapacityCurve& curve = planner->curve;
    curve.main_page_tokens                = layout.page_tokens;
    curve.minimum_main_page_groups        = lane_pages;
    curve.maximum_main_page_groups        = lane_pages * layout.max_concurrency;
    curve.minimum_device_reservation_bytes =
        layout.fixed_bytes + layout.page_group_bytes * lane_pages;
    curve.bytes_per_additional_main_page_group = layout.page_group_bytes;
    curve.startup_margin_bytes =
        layout.draft_tokens > 0 && layout.cuda_graph ? 0 : kStartupMarginBytes;
    return SequencePlanner(std::move(planner));
}

template <class Family>
std::unique_ptr<typename ProgramContract<Family>::Program>
ProgramContract<Family>::create_program(const Parameters& parameters,
                                        const Parameters* peer_parameters, SequencePlan&& plan,
                                        ExecutionContext& execution) {
    if (plan.impl_ == nullptr) {
        throw std::logic_error(std::string(Family::kName) + " sequence plan is empty");
    }
    PlannedSequence<Layout> planned = *plan.impl_;
    plan.impl_.reset();
    // The plan's page groups are one pool for several lanes and for what a context pool keeps (at
    // least one request at max_context fits by the curve).
    Layout& layout = planned.layout;
    if (layout.max_concurrency > 1 || (Family::kContextPool && layout.context_cache)) {
        layout.pool_pages = planned.main_page_groups;
    }
    return std::unique_ptr<Program>(
        new Program(Family::make_program(parameters, peer_parameters, planned, execution)));
}

} // namespace ninfer::models::lanes
