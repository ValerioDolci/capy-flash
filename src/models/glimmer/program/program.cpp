#include "models/glimmer/program/program.h"

#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/program/program_impl.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer {
namespace {

[[noreturn]] void unsupported(const char* what) {
    throw std::logic_error(std::string("Glimmer Program: ") + what +
                           " is not supported (the context cache keeps finished conversations and "
                           "shared leading blocks on the device, without a Host tier)");
}

} // namespace

CaptureAssessment::CaptureAssessment() = default;

SequencePlan::SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlan::SequencePlan(SequencePlan&&) noexcept            = default;
SequencePlan& SequencePlan::operator=(SequencePlan&&) noexcept = default;
SequencePlan::~SequencePlan()                                  = default;

std::uint32_t SequencePlan::capacity() const noexcept {
    return impl_ != nullptr ? impl_->layout.capacity : 0;
}

std::uint32_t SequencePlan::kv_capacity() const noexcept {
    return impl_ != nullptr ? impl_->kv_capacity : 0;
}

std::uint32_t SequencePlan::max_concurrency() const noexcept {
    return impl_ != nullptr ? impl_->layout.max_concurrency : 0;
}

std::size_t SequencePlan::device_reservation_bytes() const noexcept {
    return impl_ != nullptr ? impl_->device_reservation_bytes : 0;
}

std::size_t SequencePlan::workspace_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->layout.workspace_bytes : 0;
}

SequencePlanner::SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept            = default;
SequencePlanner& SequencePlanner::operator=(SequencePlanner&&) noexcept = default;
SequencePlanner::~SequencePlanner()                                     = default;

const runtime::SequenceCapacityCurve& SequencePlanner::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ != nullptr ? impl_->curve : empty;
}

std::size_t SequencePlanner::kv_pool_bytes(std::uint32_t main_page_groups) const noexcept {
    return impl_ != nullptr ? impl_->layout.page_group_bytes * main_page_groups : 0;
}

std::size_t SequencePlanner::state_image_bytes() const noexcept {
    return impl_ != nullptr ? impl_->layout.image_bytes : 0;
}

SequencePlan SequencePlanner::finalize(std::uint32_t main_page_groups,
                                       std::uint32_t state_images) && {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    if (state_images != 0 && !impl_->layout.context_cache) {
        throw std::logic_error("state images need the context cache");
    }
    const std::size_t image_bytes = impl_->layout.image_bytes * state_images;
    auto plan                     = std::make_unique<detail::SequencePlanImpl>();
    plan->layout                  = impl_->layout;
    plan->layout.image_slots      = state_images;
    if (state_images <= plan->layout.max_concurrency) { plan->layout.shared_prefix_tokens = 0; }
    plan->layout.fixed_bytes += image_bytes;
    plan->main_page_groups         = main_page_groups;
    plan->kv_capacity              = impl_->curve.resolved_tokens(main_page_groups);
    plan->device_reservation_bytes = impl_->curve.reservation_bytes(main_page_groups) + image_bytes;
    impl_.reset();
    return SequencePlan(std::move(plan));
}

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::RequestBasePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const PreparedContextCache& RequestBasePlan::context_cache() const noexcept {
    static const PreparedContextCache empty;
    return impl_ != nullptr ? impl_->context_cache : empty;
}

std::optional<PrefixShortlistKey>
RequestBasePlan::prefix_shortlist_key(std::uint32_t frontier) const noexcept {
    if (impl_ == nullptr || frontier == 0 || frontier >= impl_->digests.size()) {
        return std::nullopt;
    }
    return PrefixShortlistKey{.digests      = impl_->digests[frontier],
                              .frontier     = frontier,
                              .identity_tag = detail::kPrefixIdentityTag};
}

std::optional<runtime::PrefillWork>
RequestBasePlan::shared_candidate_rebuild_work(std::uint32_t frontier) const noexcept {
    if (impl_ == nullptr || frontier == 0 || frontier != impl_->cut) { return std::nullopt; }
    return impl_->cut_work;
}

AdmissionCandidate::AdmissionCandidate(
    std::unique_ptr<detail::AdmissionCandidateImpl> impl) noexcept
    : impl_(std::move(impl)) {}

AdmissionCandidate::AdmissionCandidate(AdmissionCandidate&&) noexcept            = default;
AdmissionCandidate& AdmissionCandidate::operator=(AdmissionCandidate&&) noexcept = default;
AdmissionCandidate::~AdmissionCandidate()                                        = default;

const runtime::RequestPlanSummary& AdmissionCandidate::summary() const noexcept {
    static const runtime::RequestPlanSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

const runtime::IdentityMaterializationAssessment&
AdmissionCandidate::identity_assessment() const noexcept {
    static const runtime::IdentityMaterializationAssessment empty;
    return impl_ != nullptr ? impl_->identity : empty;
}

CapturePressureCandidate::CapturePressureCandidate(
    std::unique_ptr<detail::CapturePressureCandidateImpl> impl) noexcept
    : impl_(std::move(impl)) {}

CapturePressureCandidate::CapturePressureCandidate(CapturePressureCandidate&&) noexcept = default;
CapturePressureCandidate&
CapturePressureCandidate::operator=(CapturePressureCandidate&&) noexcept = default;
CapturePressureCandidate::~CapturePressureCandidate()                    = default;

PressurePlanningSession::PressurePlanningSession(
    std::unique_ptr<detail::PressurePlanningSessionImpl> impl) noexcept
    : impl_(std::move(impl)) {}

PressurePlanningSession::PressurePlanningSession(PressurePlanningSession&&) noexcept = default;
PressurePlanningSession&
PressurePlanningSession::operator=(PressurePlanningSession&&) noexcept = default;
PressurePlanningSession::~PressurePlanningSession()                    = default;

PressureTargetHandle
PressurePlanningSession::identity_target(runtime::PlanningCandidateId candidate) const {
    return impl_->identity_target(candidate);
}

PressureTargetHandle
PressurePlanningSession::root_maximal_target(runtime::PlanningCandidateId root_candidate) {
    return impl_->root_maximal_target(root_candidate);
}

PressureTargetHandle
PressurePlanningSession::maximal_target(runtime::PlanningCandidateId candidate) {
    return impl_->maximal_target(candidate);
}

PressureConstructionCursor PressurePlanningSession::begin_construction(PressureTargetHandle target,
                                                                       bool restore) {
    return impl_->begin_construction(target, restore);
}

runtime::PressureConstructionStep
PressurePlanningSession::next_construction_option(PressureConstructionCursor& cursor) {
    return impl_->next_construction_option(cursor);
}

void PressurePlanningSession::choose_construction(PressureConstructionCursor& cursor,
                                                  runtime::PressureConstructionOptionId option) {
    impl_->choose_construction(cursor, option);
}

std::optional<PressureTargetHandle>
PressurePlanningSession::construction_target(const PressureConstructionCursor& cursor) {
    return impl_->construction_target(cursor);
}

runtime::PressureTargetGuidance PressurePlanningSession::guidance(PressureTargetHandle target) {
    return impl_->guidance(target);
}

AssessedPressureTarget PressurePlanningSession::assess(PressureTargetHandle target) {
    return impl_->assess(target);
}

// A child acts on one more conversation: there are few, so an expansion is always complete.
PreparedPressureExpansion PressurePlanningSession::prepare_expansion(PressureTargetHandle parent,
                                                                     std::uint32_t) {
    return impl_->prepare_expansion(parent);
}

PressureExpansionView
PressurePlanningSession::commit_expansion(PreparedPressureExpansion&& prepared) {
    return impl_->commit_expansion(std::move(prepared));
}

void PressurePlanningSession::discard_expansion(PreparedPressureExpansion&&) noexcept {}

// The prefill stops at the end of the leading block whether it is captured or not.
runtime::PrefillWork
PressurePlanningSession::shared_capture_split_prefill_work(const AssessedPressureTarget& assessed,
                                                           const PreparedPrompt&,
                                                           std::span<const std::uint32_t>) const {
    return assessed.assessment_.machine_work.remaining_prefill_work;
}

std::optional<ResourcePlan> PressurePlanningSession::seal(AssessedPressureTarget&& assessed,
                                                          const PreparedPrompt&,
                                                          runtime::FinalScheduleIntent intent) {
    if (impl_ == nullptr || assessed.session_ != impl_.get() || !assessed.executable_) {
        throw std::logic_error("Glimmer pressure: the target cannot be sealed");
    }
    if (assessed.assessment_.physical_status != runtime::MaterializationPhysicalStatus::Feasible) {
        return std::nullopt;
    }
    detail::schedule_captures(*assessed.executable_->impl_, intent.shared_capture_frontiers);
    return ResourcePlan(std::move(*assessed.executable_), impl_->revision(), false);
}

std::optional<CapturePressurePlan>
PressurePlanningSession::seal_capture(AssessedPressureTarget&& assessed) {
    if (impl_ == nullptr || assessed.session_ != impl_.get() || !assessed.capture_executable_) {
        throw std::logic_error("Glimmer pressure: the capture target cannot be sealed");
    }
    if (assessed.assessment_.physical_status != runtime::MaterializationPhysicalStatus::Feasible) {
        return std::nullopt;
    }
    return CapturePressurePlan(std::move(*assessed.capture_executable_), impl_->revision());
}

CapturePressurePlanningSession::CapturePressurePlanningSession(
    CapturePressurePlanningSession&&) noexcept = default;
CapturePressurePlanningSession&
CapturePressurePlanningSession::operator=(CapturePressurePlanningSession&&) noexcept = default;
CapturePressurePlanningSession::~CapturePressurePlanningSession()                    = default;

PressureTargetHandle CapturePressurePlanningSession::identity_target() const {
    return session_.identity_target(candidate_id());
}

runtime::PressureTargetGuidance
CapturePressurePlanningSession::guidance(PressureTargetHandle target) {
    return session_.guidance(target);
}

AssessedPressureTarget CapturePressurePlanningSession::assess(PressureTargetHandle target) {
    return session_.assess(target);
}

PreparedPressureExpansion
CapturePressurePlanningSession::prepare_expansion(PressureTargetHandle parent) {
    return session_.prepare_expansion(parent);
}

PressureExpansionView
CapturePressurePlanningSession::commit_expansion(PreparedPressureExpansion&& prepared) {
    return session_.commit_expansion(std::move(prepared));
}

void CapturePressurePlanningSession::discard_expansion(
    PreparedPressureExpansion&& prepared) noexcept {
    session_.discard_expansion(std::move(prepared));
}

std::optional<CapturePressurePlan>
CapturePressurePlanningSession::seal(AssessedPressureTarget&& assessed) {
    return session_.seal_capture(std::move(assessed));
}

Program::Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept : impl_(std::move(impl)) {}

Program::~Program() noexcept = default;

RequestBasePlan Program::plan_request(const PreparedPrompt& prompt,
                                      const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(prompt, options);
}

std::vector<float> Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target) {
    return impl_->causal_score(std::move(prompt), first_target);
}

std::uint32_t Program::disk_resume_tokens(const PreparedPrompt&) { return 0; }

runtime::LaneId Program::admission_lane(const ContinuationHandle* source) const {
    return impl_->admission_lane(source);
}

std::optional<AdmissionCandidate> Program::inspect_admission(
    const PreparedPrompt& prompt, const RequestBasePlan& base, runtime::LaneId destination,
    const ContinuationHandle* source, const SharedPrefixHandle* shared_source,
    std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source) {
    return impl_->inspect_admission(prompt, base, destination, source, shared_source, checkpoint,
                                    must_retain_private_source);
}

std::optional<ResourcePlan> Program::seal_identity(const AdmissionCandidate& candidate,
                                                   const PreparedPrompt&,
                                                   runtime::FinalScheduleIntent intent) {
    std::optional<AdmissionCandidate> sealed = impl_->seal_identity(candidate, intent);
    if (!sealed) { return std::nullopt; }
    return ResourcePlan(std::move(*sealed), impl_->resource_revision(), false);
}

PressurePlanningSession
Program::begin_pressure_planning(std::span<const AdmissionCandidate* const> candidates,
                                 std::span<const runtime::PlanningCandidateId> candidate_ids,
                                 std::span<const ContinuationHandle* const> private_owners,
                                 std::span<const runtime::PlanningOwnerId> private_owner_ids,
                                 std::span<const SharedPrefixHandle* const> shared_owners,
                                 std::span<const runtime::PlanningOwnerId> shared_owner_ids) {
    return PressurePlanningSession(impl_->begin_pressure_planning(candidates, candidate_ids,
                                                                  private_owners, private_owner_ids,
                                                                  shared_owners, shared_owner_ids));
}

runtime::PrefillWork Program::shared_capture_split_prefill_work(const AdmissionCandidate& candidate,
                                                                const PreparedPrompt&,
                                                                std::span<const std::uint32_t>) {
    return candidate.identity_assessment().machine_work.remaining_prefill_work;
}

runtime::ContextTransactionReserveStatus
Program::start_resource_transaction(ResourcePlan&& plan, PreparedPrompt&& prompt,
                                    runtime::CancellationFlagView cancellation) {
    if (plan.resource_revision() != impl_->resource_revision()) {
        return runtime::ContextTransactionReserveStatus::Aborted;
    }
    return impl_->start_resource_transaction(std::move(plan.admission_), std::move(prompt),
                                             cancellation);
}

std::optional<PersistentBackfillProof>
Program::prove_persistent_backfill(const RequestBasePlan&, const ResourcePlan&,
                                   std::span<const SequenceHandle>) const {
    return std::nullopt;
}

ContextTransactionProgress
Program::progress_context_transaction(runtime::CancellationFlagView cancellation) {
    return impl_->progress_context_transaction(cancellation);
}

void Program::finalize_context_transaction() noexcept { impl_->finalize_context_transaction(); }

bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }

PrefillProgress Program::advance_prefill(SequenceHandle sequence,
                                         runtime::ExecutionTiming* failed_timing,
                                         runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, failed_timing, masks);
}

// Nothing private is captured: a conversation's checkpoints are its endpoint and its prompt anchor.
CaptureAssessment
Program::inspect_capture(const CaptureOffer& offer, const SharedPrefixHandle* exact_shared,
                         const SharedPrefixHandle* replacement,
                         std::optional<runtime::CheckpointRef> private_replacement,
                         bool permit_shared_publication) const {
    if (private_replacement) { unsupported("a private capture"); }
    return impl_->inspect_capture(offer, exact_shared, replacement, permit_shared_publication);
}

std::vector<runtime::CheckpointRecoveryAlternativeWork>
Program::checkpoint_recovery_work(const ContinuationHandle& owner,
                                  runtime::CheckpointRef checkpoint) const {
    return impl_->checkpoint_recovery_work(owner, checkpoint);
}

std::vector<runtime::CheckpointRecoveryAlternativeWork>
Program::checkpoint_recovery_work(const SharedPrefixHandle& owner, runtime::CheckpointRef) const {
    return impl_->checkpoint_recovery_work(owner);
}

CapturePressurePlanningSession Program::begin_capture_pressure_planning(
    const CaptureAssessment& assessment, std::span<const ContinuationHandle* const> private_owners,
    std::span<const runtime::PlanningOwnerId> private_owner_ids,
    std::span<const SharedPrefixHandle* const> shared_owners,
    std::span<const runtime::PlanningOwnerId> shared_owner_ids) {
    auto session = impl_->begin_capture_pressure_planning(
        assessment, private_owners, private_owner_ids, shared_owners, shared_owner_ids);
    return CapturePressurePlanningSession(
        CapturePressureCandidate(std::make_unique<detail::CapturePressureCandidateImpl>(
            assessment.implementation->candidate)),
        PressurePlanningSession(std::move(session)));
}

bool Program::shared_capture_matches(const CaptureOffer& offer,
                                     const SharedPrefixHandle& shared) const {
    return impl_->shared_capture_matches(offer, shared);
}

void Program::skip_capture(CaptureOffer&& offer) { impl_->skip_capture(std::move(offer)); }

runtime::ContextTransactionReserveStatus
Program::reserve_active_capture(CaptureOffer&&, const SharedPrefixHandle*,
                                const SharedPrefixHandle*, std::optional<runtime::CheckpointRef>,
                                bool, runtime::CancellationFlagView) {
    unsupported("a private capture");
}

runtime::ContextTransactionReserveStatus Program::reserve_active_capture_with_pressure(
    CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
    const SharedPrefixHandle* replacement,
    std::optional<runtime::CheckpointRef> private_replacement, bool permit_shared_publication,
    CapturePressurePlan&& plan, runtime::CancellationFlagView cancellation) {
    if (exact_shared != nullptr || private_replacement || !permit_shared_publication ||
        plan.pressure_.impl_ == nullptr) {
        unsupported("a private capture");
    }
    return impl_->reserve_active_capture(std::move(offer), replacement, *plan.pressure_.impl_,
                                         plan.resource_revision(), cancellation);
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences,
                             std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed_timing,
                             runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, failed_timing, masks);
}

bool Program::sampling_bypass_hooks() const noexcept { return false; }

runtime::ExecutionTiming
Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                              std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                              std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                              runtime::ExecutionTiming*) {
    return impl_->append_forced_tokens(sequences, row_major_tokens, row_stride,
                                       prefix_execution_splits);
}

CommitResult Program::commit(PendingBatch&& pending,
                             std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation observation, runtime::ExecutionTiming*) {
    return impl_->commit(std::move(pending), decisions, observation);
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    return impl_->abort_pending(std::move(pending));
}

FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }

FinishResult Program::finish_cancelled(SequenceHandle sequence) noexcept {
    return impl_->finish(sequence);
}

AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }

std::optional<std::uint32_t>
Program::device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                           std::uint32_t forced_span_tokens) const noexcept {
    return impl_->device_kv_lease_settlement_tokens(sequence, forced_span_tokens);
}

std::optional<DeviceKVLeaseShortfall>
Program::device_kv_lease_shortfall(SequenceHandle sequence) const noexcept {
    return impl_->device_kv_lease_shortfall(sequence);
}

bool Program::resume_device_kv_lease(SequenceHandle sequence) noexcept {
    return impl_->resume_device_kv_lease(sequence);
}

DeviceKVPages
Program::retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept {
    return impl_->retained_device_kv_pages(continuation);
}

DeviceKVPages Program::retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept {
    return impl_->retained_device_kv_pages(shared);
}

// What moving an idle owner to the Host could free: nothing, without a Host tier.
DeviceKVPages Program::idle_device_kv_pages(const ContinuationHandle&) const { return {}; }

DeviceKVPages Program::idle_device_kv_pages(const SharedPrefixHandle&) const { return {}; }

std::vector<DeviceKVPages>
Program::releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                                    std::span<const SharedPrefixHandle* const> shared) const {
    return impl_->releasable_device_kv_pages(continuations, shared);
}

DeviceKVPages Program::device_kv_available_pages() const noexcept {
    return impl_->device_kv_available_pages();
}

std::optional<ContinuationSummary> Program::demote_retained_kv_for_lease(const ContinuationHandle&,
                                                                         DeviceKVPages) noexcept {
    return std::nullopt;
}

std::optional<SharedPrefixSummary>
Program::demote_retained_shared_kv_for_lease(const SharedPrefixHandle&, DeviceKVPages) noexcept {
    return std::nullopt;
}

bool Program::idle_device_kv_offload() const noexcept { return false; }

std::optional<std::size_t>
Program::idle_device_kv_host_bytes(const ContinuationHandle&) const noexcept {
    return std::nullopt;
}

std::size_t Program::host_kv_free_bytes() const noexcept { return 0; }

DeviceKVCompaction Program::compact_device_kv() { return {}; }

bool Program::disk_cache_enabled() const noexcept { return false; }

std::uint32_t Program::disk_cache_idle_ms() const noexcept { return 0; }

DiskCacheSave Program::disk_cache_save_one(const std::function<bool()>&) {
    return DiskCacheSave::NothingToSave;
}

std::uint32_t Program::disk_cache_flush_seconds() const noexcept { return 0; }

bool Program::disk_cache_drain(std::chrono::steady_clock::time_point) { return true; }

std::string Program::disk_cache_status() const { return {}; }

ReleaseResult Program::release_continuation(ContinuationHandle&& continuation) noexcept {
    return impl_->release_continuation(std::move(continuation));
}

std::optional<ContinuationSummary>
Program::drop_continuation_anchor(const ContinuationHandle&, runtime::CheckpointRef) noexcept {
    return std::nullopt;
}

ReleaseResult Program::release_shared_prefix(SharedPrefixHandle&& shared) noexcept {
    return impl_->release_shared_prefix(std::move(shared));
}

void Program::fail_all_cleanup() noexcept { impl_->fail_all_cleanup(); }

bool Program::isolated_request_feasible(const RequestBasePlan& base) const noexcept {
    return impl_->isolated_request_feasible(base);
}

runtime::ProgramResourceRevision Program::resource_revision() const noexcept {
    return impl_->resource_revision();
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }

SpeculativeTotals Program::speculative_totals() const noexcept {
    return impl_->speculative_totals();
}

MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

void Program::reset_memory_peaks() noexcept { impl_->reset_memory_peaks(); }

const TpTransportStatus& Program::tp_transport() const noexcept { return impl_->tp_transport(); }

bool Program::peer_exchange_timed_out() const noexcept { return false; }

std::string Program::recover_peer_transport() { unsupported("peer transport recovery"); }

std::unique_ptr<Program>
detail::RuntimeContractAccess::make_program(std::unique_ptr<ProgramImpl> impl) {
    return std::unique_ptr<Program>(new Program(std::move(impl)));
}

SequencePlanner make_sequence_planner(const execution::Parameters& parameters,
                                      const execution::Parameters* peer_parameters,
                                      ExecutionContext& execution, const EngineOptions& options) {
    if ((peer_parameters != nullptr) != (execution.tp == 2) || options.tp != execution.tp) {
        throw std::logic_error("Glimmer sequence planner does not match the tensor-parallel width");
    }
    auto planner    = std::make_unique<detail::SequencePlannerImpl>();
    planner->layout = detail::plan_sequence_layout(parameters, peer_parameters, options);
    const detail::SequenceLayout& layout = planner->layout;
    // Every lane addresses max_context positions of global KV; the pool is that and no more. With
    // the context cache the kept conversations share it with the running requests.
    const std::uint32_t lane_pages =
        (layout.capacity + layout.page_tokens - 1U) / layout.page_tokens;
    runtime::SequenceCapacityCurve& curve = planner->curve;
    curve.main_page_tokens                = layout.page_tokens;
    curve.minimum_main_page_groups        = lane_pages;
    curve.maximum_main_page_groups        = lane_pages * layout.max_concurrency;
    curve.minimum_device_reservation_bytes =
        layout.fixed_bytes + layout.page_group_bytes * lane_pages;
    curve.bytes_per_additional_main_page_group = layout.page_group_bytes;
    return SequencePlanner(std::move(planner));
}

std::unique_ptr<Program> create_program(const execution::Parameters& parameters,
                                        const execution::Parameters* peer_parameters,
                                        SequencePlan&& plan, ExecutionContext& execution,
                                        const StartupObserver&) {
    if (plan.impl_ == nullptr) { throw std::logic_error("Glimmer sequence plan is empty"); }
    detail::SequencePlanImpl finalized = *plan.impl_;
    plan.impl_.reset();
    // The plan's page groups are one pool for several lanes and for the conversations the context
    // cache keeps (at least one request at max_context fits by the curve).
    detail::SequenceLayout& layout = finalized.layout;
    if (layout.max_concurrency > 1 || layout.context_cache) {
        layout.pool_pages = finalized.main_page_groups;
    }
    auto runtime =
        detail::make_program_execution(parameters, peer_parameters, finalized.layout, execution);
    return std::unique_ptr<Program>(
        new Program(std::make_unique<detail::ProgramImpl>(finalized, std::move(runtime))));
}

} // namespace ninfer::models::glimmer
