#pragma once

#include "models/glimmer/frontend/prepared_prompt.h"
#include "models/lanes/program.h"

#include <cstdint>
#include <memory>

namespace ninfer::models::glimmer {

struct Config;

namespace execution {
class Parameters;
}

namespace detail {
struct SequenceLayout;
struct RequestBasePlanImpl;
struct AdmissionCandidateImpl;
struct CapturePressureCandidateImpl;
struct CaptureAssessmentImpl;
struct PressurePlanningSessionImpl;
class ProgramImpl;
} // namespace detail

// The Glimmer Program behind the common contract. It serves up to sixteen requests at a time. Its
// context cache keeps finished conversations on the device (each with an endpoint and the prompt
// anchor) while the KV pool and the state images last, and resumes a request from the one it
// continues, matched by token identity without session keys; and the leading blocks (the system
// message and the tools) that conversations start with, each read once and shared.
struct ProgramFamily {
    static constexpr const char* kName = "Glimmer";
    static constexpr const char* kLimits =
        "the context cache keeps finished conversations and shared leading blocks on the device, "
        "without a Host tier";
    static constexpr bool kContextPool = true;
    static constexpr bool kHeadScreen  = true;

    using PreparedPrompt               = glimmer::PreparedPrompt;
    using Parameters                   = execution::Parameters;
    using Layout                       = detail::SequenceLayout;
    using RequestBasePlanImpl          = detail::RequestBasePlanImpl;
    using AdmissionCandidateImpl       = detail::AdmissionCandidateImpl;
    using CapturePressureCandidateImpl = detail::CapturePressureCandidateImpl;
    using CaptureAssessmentImpl        = detail::CaptureAssessmentImpl;
    using PressurePlanningSessionImpl  = detail::PressurePlanningSessionImpl;
    using ProgramImpl                  = detail::ProgramImpl;

    [[nodiscard]] static Layout plan_layout(const Parameters& parameters,
                                            const Parameters* peer_parameters,
                                            const EngineOptions& options);
    [[nodiscard]] static std::unique_ptr<ProgramImpl>
    make_program(const Parameters& parameters, const Parameters* peer_parameters,
                 const lanes::PlannedSequence<Layout>& plan, ExecutionContext& execution);
};

using ProgramTypes = lanes::ProgramContract<ProgramFamily>;

using AdmissionCandidate             = ProgramTypes::AdmissionCandidate;
using AssessedPressureTarget         = ProgramTypes::AssessedPressureTarget;
using CaptureAssessment              = ProgramTypes::CaptureAssessment;
using CapturePressureCandidate       = ProgramTypes::CapturePressureCandidate;
using CapturePressurePlanningSession = ProgramTypes::CapturePressurePlanningSession;
using CommitResult                   = ProgramTypes::CommitResult;
using ContextTransactionProgress     = ProgramTypes::ContextTransactionProgress;
using MaterializationResult          = ProgramTypes::MaterializationResult;
using PendingBatch                   = ProgramTypes::PendingBatch;
using PrefillProgress                = ProgramTypes::PrefillProgress;
using PreparedPressureExpansion      = ProgramTypes::PreparedPressureExpansion;
using PressureConstructionCursor     = ProgramTypes::PressureConstructionCursor;
using PressureExpansionView          = ProgramTypes::PressureExpansionView;
using PressureTargetHandle           = ProgramTypes::PressureTargetHandle;
using Program                        = ProgramTypes::Program;
using RequestBasePlan                = ProgramTypes::RequestBasePlan;
using lanes::TpTransportStatus;
using runtime::AbortResult;
using runtime::ActiveCaptureResult;
using runtime::CaptureOffer;
using runtime::CheckpointSummary;
using runtime::ContinuationHandle;
using runtime::ContinuationSummary;
using runtime::DeviceKVLeaseShortfall;
using runtime::DeviceKVPages;
using runtime::DiscardResult;
using runtime::FinishResult;
using runtime::MaterializationSharedVictimResult;
using runtime::MaterializationSourceResult;
using runtime::MaterializationVictimResult;
using runtime::PhysicalUsageSnapshot;
using runtime::PrefixShortlistKey;
using runtime::PreparedContextCache;
using runtime::ReleaseResult;
using runtime::SequenceHandle;
using runtime::SharedPrefixHandle;
using runtime::SharedPrefixPublication;
using runtime::SharedPrefixSummary;
using runtime::StartResult;
using runtime::TargetKVRequirement;

namespace detail {
using RuntimeContractAccess = ProgramTypes::Access;
} // namespace detail

} // namespace ninfer::models::glimmer

// Instantiated in program.cpp.
extern template struct ninfer::models::lanes::ProgramContract<
    ninfer::models::glimmer::ProgramFamily>;
