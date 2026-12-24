#pragma once

#include "models/lanes/program.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::lanes {

// The pressure search of a Program without a context pool, where pressure has one answer: the root
// admission with every kept owner evicted. The family's begin_pressure_planning() fills it.
template <class Family>
struct RootPressureSession {
    using Contract                   = ProgramContract<Family>;
    using AdmissionCandidate         = typename Contract::AdmissionCandidate;
    using AdmissionCandidateImpl     = typename Contract::AdmissionCandidateImpl;
    using AssessedPressureTarget     = typename Contract::AssessedPressureTarget;
    using PreparedPressureExpansion  = typename Contract::PreparedPressureExpansion;
    using PressureConstructionCursor = typename Contract::PressureConstructionCursor;
    using PressureExpansionView      = typename Contract::PressureExpansionView;
    using PressureTargetHandle       = typename Contract::PressureTargetHandle;

    std::optional<AdmissionCandidateImpl> root;
    runtime::PlanningCandidateId root_id;
    std::vector<runtime::PressureOwnerOutcome> outcomes;
    // Every checkpoint of an evicted owner is lost; recovery = prefill from the root.
    std::vector<std::vector<runtime::CheckpointRecoveryAlternativeWork>> recovery;
    std::vector<runtime::PressureCheckpointRecoveryImpact> impacts;
    runtime::ProgramResourceRevision resource_revision;

    [[nodiscard]] runtime::ProgramResourceRevision revision() const noexcept {
        return resource_revision;
    }

    [[nodiscard]] PressureTargetHandle root_maximal_target(runtime::PlanningCandidateId id) const {
        if (!root || root_id != id) { refuse("the root candidate is unknown"); }
        PressureTargetHandle target;
        target.session_    = this;
        target.generation_ = 1;
        target.index_      = 0;
        return target;
    }

    [[nodiscard]] AssessedPressureTarget assess(PressureTargetHandle target) const {
        if (!root || target.session_ != this || target.generation_ != 1) {
            refuse("unknown target");
        }
        runtime::PressureTargetAssessment assessment;
        assessment.physical_status     = root->identity.physical_status;
        assessment.source_mode         = runtime::PrivateSourceMode::ConsumeToActive;
        assessment.machine_work        = root->identity.machine_work;
        assessment.owner_outcomes      = outcomes;
        assessment.checkpoint_impacts  = impacts;
        assessment.dropped_checkpoints = static_cast<std::uint32_t>(impacts.size());
        assessment.candidate           = root_id;
        assessment.root_maximal        = true;
        return AssessedPressureTarget(
            this, 1, 0, assessment, 0, 0, nullptr,
            AdmissionCandidate(std::make_unique<AdmissionCandidateImpl>(*root)), std::nullopt);
    }

    static void schedule_captures(AdmissionCandidateImpl&,
                                  std::span<const std::uint32_t> frontiers) {
        if (!frontiers.empty()) { refuse("no prefix is captured"); }
    }

    // The search from a candidate's own source or towards a cheaper target.
    [[nodiscard]] PressureTargetHandle identity_target(runtime::PlanningCandidateId) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] PressureTargetHandle maximal_target(runtime::PlanningCandidateId) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] PressureConstructionCursor begin_construction(PressureTargetHandle, bool) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] runtime::PressureConstructionStep
    next_construction_option(PressureConstructionCursor&) const {
        refuse(kOneTarget);
    }

    void choose_construction(PressureConstructionCursor&,
                             runtime::PressureConstructionOptionId) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] std::optional<PressureTargetHandle>
    construction_target(const PressureConstructionCursor&) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] runtime::PressureTargetGuidance guidance(PressureTargetHandle) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] PreparedPressureExpansion prepare_expansion(PressureTargetHandle) const {
        refuse(kOneTarget);
    }

    [[nodiscard]] PressureExpansionView commit_expansion(PreparedPressureExpansion&&) const {
        refuse(kOneTarget);
    }

private:
    static constexpr const char* kOneTarget = "the one target is the root with nothing kept";

    [[noreturn]] static void refuse(const char* what) {
        throw std::logic_error(std::string(Family::kName) + " pressure: " + what);
    }
};

} // namespace ninfer::models::lanes
