#include "models/glimmer/program/program_impl.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::models::glimmer::detail {
namespace {

// The targets a session names beside the candidates' identities: the planner's budget of optional
// targets and the root-maximal one (materialization_planner.h).
constexpr std::size_t kMaximumTargets = 4097;

// Assessments and cursors hold no session storage to give back.
void release_nothing(const void*, std::uint32_t, std::uint32_t) noexcept {}

} // namespace

PressurePlanningSessionImpl::PressurePlanningSessionImpl(
    const ProgramImpl& program, std::span<const AdmissionCandidate* const> candidates,
    std::span<const runtime::PlanningCandidateId> candidate_ids, std::vector<Owner> owners)
    : program_(program), revision_(program.resource_revision()),
      candidate_ids_(candidate_ids.begin(), candidate_ids.end()), owners_(std::move(owners)) {
    if (candidates.empty() || candidates.size() != candidate_ids.size()) {
        throw std::logic_error("Glimmer pressure: the candidates are invalid");
    }
    candidates_.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i] == nullptr || candidates[i]->impl_ == nullptr) {
            throw std::logic_error("Glimmer pressure: an admission candidate is empty");
        }
        candidates_.push_back(*candidates[i]->impl_);
        candidates_.back().claims.clear();
    }
    name_identities();
}

PressurePlanningSessionImpl::PressurePlanningSessionImpl(
    const ProgramImpl& program, const CapturePressureCandidateImpl& capture,
    std::vector<Owner> owners)
    : program_(program), revision_(program.resource_revision()), capture_(capture),
      candidate_ids_{CapturePressurePlanningSession::candidate_id()}, owners_(std::move(owners)) {
    capture_->claims.clear();
    name_identities();
}

void PressurePlanningSessionImpl::name_identities() {
    for (std::uint32_t i = 0; i < candidate_ids_.size(); ++i) {
        (void)name(
            Target{.candidate = i,
                   .actions   = std::vector<ResidentAction>(owners_.size(), ResidentAction::Keep)});
    }
}

std::uint32_t PressurePlanningSessionImpl::candidate_index(runtime::PlanningCandidateId id) const {
    const auto found = std::find(candidate_ids_.begin(), candidate_ids_.end(), id);
    if (found == candidate_ids_.end()) {
        throw std::logic_error("Glimmer pressure: unknown admission candidate");
    }
    return static_cast<std::uint32_t>(found - candidate_ids_.begin());
}

std::uint32_t PressurePlanningSessionImpl::target_index(PressureTargetHandle handle) const {
    if (handle.session_ != this || handle.index_ >= targets_.size()) {
        throw std::logic_error("Glimmer pressure: unknown target");
    }
    return handle.index_;
}

PressureTargetHandle PressurePlanningSessionImpl::handle(std::uint32_t target) const {
    PressureTargetHandle out;
    out.session_    = this;
    out.generation_ = 1;
    out.index_      = target;
    return out;
}

bool PressurePlanningSessionImpl::is_source(std::uint32_t candidate, std::size_t owner) const {
    if (capture_) { return false; }
    const AdmissionCandidateImpl& admission = candidates_[candidate];
    return admission.source != AdmissionSource::Root &&
           admission.source_generation == owners_[owner].generation;
}

std::string PressurePlanningSessionImpl::key(const Target& target) {
    std::string out = std::to_string(target.candidate) + ":";
    for (const ResidentAction action : target.actions) {
        out.push_back(static_cast<char>('0' + static_cast<int>(action)));
    }
    return out;
}

std::uint32_t PressurePlanningSessionImpl::name(Target&& target) {
    const auto [entry, added] =
        names_.try_emplace(key(target), static_cast<std::uint32_t>(targets_.size()));
    if (added) { targets_.push_back(std::move(target)); }
    return entry->second;
}

PressureTargetHandle
PressurePlanningSessionImpl::identity_target(runtime::PlanningCandidateId id) const {
    return handle(candidate_index(id)); // named first, in candidate order
}

PressureTargetHandle PressurePlanningSessionImpl::maximal_target(runtime::PlanningCandidateId id) {
    Target target{.candidate = candidate_index(id),
                  .actions   = std::vector<ResidentAction>(owners_.size(), ResidentAction::Evict)};
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
        if (is_source(target.candidate, owner)) { target.actions[owner] = ResidentAction::Keep; }
    }
    return handle(name(std::move(target)));
}

PressureTargetHandle
PressurePlanningSessionImpl::root_maximal_target(runtime::PlanningCandidateId id) {
    if (candidates_[candidate_index(id)].source != AdmissionSource::Root) {
        throw std::logic_error("Glimmer pressure: the root candidate has a source");
    }
    const PressureTargetHandle target = maximal_target(id);
    root_maximal_                     = target.index_;
    return target;
}

std::vector<ResidentClaim> PressurePlanningSessionImpl::claims(const Target& target) const {
    std::vector<ResidentClaim> out;
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
        if (target.actions[owner] == ResidentAction::Keep) { continue; }
        out.push_back({.owner      = owners_[owner].id,
                       .generation = owners_[owner].generation,
                       .action     = target.actions[owner]});
    }
    return out;
}

AdmissionCandidateImpl PressurePlanningSessionImpl::admission(const Target& target) const {
    AdmissionCandidateImpl out = candidates_[target.candidate];
    out.claims                 = claims(target);
    return out;
}

CapturePressureCandidateImpl PressurePlanningSessionImpl::capture(const Target& target) const {
    CapturePressureCandidateImpl out = *capture_;
    out.claims                       = claims(target);
    return out;
}

AdmissionFit PressurePlanningSessionImpl::fit(const Target& target) const {
    return capture_ ? program_.fit(capture(target)) : program_.fit(admission(target));
}

std::vector<PressurePlanningSessionImpl::Target>
PressurePlanningSessionImpl::options(const Target& target, bool restore) const {
    std::vector<Target> out;
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
        if (is_source(target.candidate, owner)) { continue; }
        for (const ResidentAction action :
             {ResidentAction::Keep, ResidentAction::Reduce, ResidentAction::Evict}) {
            const bool changes =
                restore ? action < target.actions[owner] : action > target.actions[owner];
            if (!changes ||
                (action == ResidentAction::Reduce && owners_[owner].checkpoints.size() < 2U)) {
                continue;
            }
            out.push_back(target);
            out.back().actions[owner] = action;
        }
    }
    return out;
}

PressurePlanningSessionImpl::Cursor&
PressurePlanningSessionImpl::cursor_of(const PressureConstructionCursor& cursor) {
    if (cursor.session_ != this || cursor.slot_ >= cursors_.size()) {
        throw std::logic_error("Glimmer pressure: unknown construction cursor");
    }
    return cursors_[cursor.slot_];
}

PressureConstructionCursor
PressurePlanningSessionImpl::begin_construction(PressureTargetHandle target, bool restore) {
    cursors_.push_back({.target = target_index(target), .restore = restore});
    return PressureConstructionCursor(this, static_cast<std::uint32_t>(cursors_.size() - 1U), 1,
                                      release_nothing);
}

runtime::PressureConstructionStep
PressurePlanningSessionImpl::next_construction_option(PressureConstructionCursor& cursor) {
    Cursor& state                       = cursor_of(cursor);
    const std::vector<Target> available = options(targets_[state.target], state.restore);
    // Giving something back only counts while the target still fits.
    while (state.restore && state.next < available.size() &&
           !fit(available[state.next]).feasible()) {
        ++state.next;
    }
    runtime::PressureConstructionStep step;
    if (state.next < available.size()) {
        step.option   = {.cursor_generation = cursor.generation_,
                         .scan_generation   = state.scan,
                         .index             = state.next};
        step.guidance = describe(available[state.next], state.next);
        ++state.next;
    }
    step.exhausted = state.next >= available.size();
    return step;
}

void PressurePlanningSessionImpl::choose_construction(
    PressureConstructionCursor& cursor, runtime::PressureConstructionOptionId option) {
    Cursor& state                 = cursor_of(cursor);
    std::vector<Target> available = options(targets_[state.target], state.restore);
    if (option.cursor_generation != cursor.generation_ || option.scan_generation != state.scan ||
        option.index >= available.size()) {
        throw std::logic_error("Glimmer pressure: unknown construction option");
    }
    state.chosen = std::move(available[option.index]);
}

std::optional<PressureTargetHandle>
PressurePlanningSessionImpl::construction_target(const PressureConstructionCursor& cursor) {
    Cursor& state = cursor_of(cursor);
    if (!state.chosen) { throw std::logic_error("Glimmer pressure: no option was chosen"); }
    if (targets_.size() >= candidates_.size() + kMaximumTargets &&
        !names_.contains(key(*state.chosen))) {
        return std::nullopt;
    }
    state.target = name(std::move(*state.chosen));
    state.chosen.reset();
    state.next = 0;
    ++state.scan;
    return handle(state.target);
}

bool PressurePlanningSessionImpl::keeps_endpoint(std::uint32_t candidate,
                                                 const Owner& owner) const {
    return owner.lane && (capture_ || *owner.lane != candidates_[candidate].destination.value);
}

void PressurePlanningSessionImpl::collect_outcomes(const Target& target) {
    outcomes_.clear();
    impacts_.clear();
    const auto evicts_block = [&](std::uint64_t block) {
        for (std::size_t index = 0; index < owners_.size(); ++index) {
            if (owners_[index].generation == block) {
                return target.actions[index] == ResidentAction::Evict;
            }
        }
        return false; // requests run from it: nobody evicts it
    };
    for (std::size_t index = 0; index < owners_.size(); ++index) {
        const ResidentAction action = target.actions[index];
        if (action == ResidentAction::Keep) { continue; }
        const Owner& owner  = owners_[index];
        const bool evicted  = action == ResidentAction::Evict;
        const bool endpoint = keeps_endpoint(target.candidate, owner);
        const bool block    = owner.block != 0 && !evicts_block(owner.block);
        outcomes_.push_back(
            {.owner               = owner.id,
             .disposition         = evicted ? runtime::VictimDisposition::Evicted
                                            : runtime::VictimDisposition::Retained,
             .degradation_units   = evicted ? 2U : 1U,
             .dropped_checkpoints = evicted ? std::uint32_t(owner.checkpoints.size()) : 1U});
        for (const Owner::Checkpoint& checkpoint : owner.checkpoints) {
            const bool is_endpoint =
                checkpoint.ref.kind == runtime::CheckpointKind::SessionEndpoint;
            impacts_.push_back({.owner                = owner.id,
                                .checkpoint           = checkpoint.ref,
                                .target_recovery_work = evicted && block ? checkpoint.from_block
                                                        : evicted        ? checkpoint.from_root
                                                        : endpoint       ? checkpoint.from_endpoint
                                                                         : checkpoint.from_anchor,
                                .survives             = !evicted && is_endpoint == endpoint});
        }
    }
}

runtime::PressureTargetGuidance PressurePlanningSessionImpl::describe(const Target& target,
                                                                      std::uint32_t ordinal) {
    const AdmissionFit fit = this->fit(target);
    collect_outcomes(target);
    constexpr std::uint64_t kUnit = 1ULL << 20U;
    runtime::PressureTargetGuidance out;
    out.physical.unsatisfied_constraints =
        std::uint32_t(fit.missing_pages != 0) + std::uint32_t(fit.missing_images != 0);
    out.physical.estimated_remaining_steps = out.physical.unsatisfied_constraints;
    out.physical.normalized_residual_q20 =
        kUnit * fit.missing_pages / std::max(1U, fit.needed_pages) + kUnit * fit.missing_images;
    if (!capture_) {
        out.estimated_machine_work = candidates_[target.candidate].identity.machine_work;
        out.source_mode            = candidates_[target.candidate].identity.source_mode;
    }
    out.owner_outcomes        = outcomes_;
    out.candidate             = candidate_ids_[target.candidate];
    out.stable_target_ordinal = ordinal;
    for (const runtime::PressureOwnerOutcome& outcome : outcomes_) {
        out.degradation_units += outcome.degradation_units;
        out.dropped_checkpoints += outcome.dropped_checkpoints;
    }
    // The common estimate prices a checkpoint listed as lost, and those of an evicted owner, at
    // the rebuild from the root. The one a reduced conversation loses may be recovered from the
    // other, and an evicted conversation's from the block it starts with, which only the
    // assessment prices: the first stays out of checkpoint_changes, and the estimate is
    // incomplete.
    out.recovery_estimate_complete = true;
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
        const ResidentAction action = target.actions[owner];
        if (action == ResidentAction::Reduce ||
            (action == ResidentAction::Evict && owners_[owner].block != 0)) {
            out.recovery_estimate_complete = false;
        }
    }
    return out;
}

runtime::PressureTargetGuidance PressurePlanningSessionImpl::guidance(PressureTargetHandle target) {
    const std::uint32_t index = target_index(target);
    return describe(targets_[index], index);
}

AssessedPressureTarget PressurePlanningSessionImpl::assess(PressureTargetHandle handle) {
    const std::uint32_t index = target_index(handle);
    const Target& target      = targets_[index];
    const bool feasible       = fit(target).feasible();
    collect_outcomes(target);
    runtime::PressureTargetAssessment out;
    out.physical_status       = feasible ? runtime::MaterializationPhysicalStatus::Feasible
                                         : runtime::MaterializationPhysicalStatus::Infeasible;
    out.owner_outcomes        = outcomes_;
    out.checkpoint_impacts    = impacts_;
    out.candidate             = candidate_ids_[target.candidate];
    out.stable_target_ordinal = index;
    for (const runtime::PressureOwnerOutcome& outcome : outcomes_) {
        out.degradation_units += outcome.degradation_units;
        out.dropped_checkpoints += outcome.dropped_checkpoints;
    }
    if (capture_) {
        out.expandable = !feasible && !options(target, false).empty();
        return AssessedPressureTarget(
            this, 1, index, out, 0, 0, release_nothing, std::nullopt,
            CapturePressureCandidate(
                std::make_unique<CapturePressureCandidateImpl>(capture(target))));
    }
    auto admitted = std::make_unique<AdmissionCandidateImpl>(admission(target));
    admitted->identity.physical_status = out.physical_status;
    out.source_mode                    = admitted->identity.source_mode;
    out.machine_work                   = admitted->identity.machine_work;
    // Taking more helps a target that does not fit yet, or one that continues no conversation and
    // evicts none: the catalog may need the cell of an evicted conversation.
    bool frees_cell = false;
    for (std::size_t owner = 0; owner < owners_.size(); ++owner) {
        frees_cell |= !owners_[owner].shared && target.actions[owner] == ResidentAction::Evict;
    }
    const bool needs_cell =
        admitted->source == AdmissionSource::Root || admitted->source == AdmissionSource::Block;
    out.expandable = (!feasible || (needs_cell && !frees_cell)) && !options(target, false).empty();
    out.root_maximal = root_maximal_ && *root_maximal_ == index;
    return AssessedPressureTarget(this, 1, index, out, 0, 0, release_nothing,
                                  AdmissionCandidate(std::move(admitted)), std::nullopt);
}

PreparedPressureExpansion
PressurePlanningSessionImpl::prepare_expansion(PressureTargetHandle parent) {
    const std::uint32_t index = target_index(parent);
    const Target& target      = targets_[index];
    // Only owners after the last one the target acts on: every combination has one parent.
    std::size_t first = owners_.size();
    while (first > 0 && target.actions[first - 1U] == ResidentAction::Keep) { --first; }
    expansion_.clear();
    std::uint32_t added = 0;
    for (Target& child : options(target, false)) {
        if (!std::equal(child.actions.begin(), child.actions.begin() + std::ptrdiff_t(first),
                        target.actions.begin())) {
            continue;
        }
        added += names_.contains(key(child)) ? 0U : 1U;
        expansion_.push_back(std::move(child));
    }
    return PreparedPressureExpansion(this, 1, ++expansion_generation_, index, added);
}

PressureExpansionView
PressurePlanningSessionImpl::commit_expansion(PreparedPressureExpansion&& prepared) {
    if (prepared.session_ != this || prepared.scratch_generation_ != expansion_generation_) {
        throw std::logic_error("Glimmer pressure: the prepared expansion is stale");
    }
    children_.clear();
    for (Target& child : expansion_) { children_.push_back(handle(name(std::move(child)))); }
    expansion_.clear();
    return {.children            = children_,
            .new_canonical_count = prepared.new_canonical_count_,
            .complete            = true};
}

} // namespace ninfer::models::glimmer::detail
