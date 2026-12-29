#pragma once

#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/lanes/program.h"
#include "models/lanes/root_pressure.h"

#include <cstdint>
#include <memory>

namespace ninfer::models::inkling2 {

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

class ProgramImpl;
} // namespace detail

// The Inkling 2 Program behind the common contract. Its context cache keeps the last sequence of
// the one lane on the device (an endpoint and the prompt anchor) and resumes a request from it,
// matched by token identity.
struct ProgramFamily {
    static constexpr const char* kName = "Inkling 2";
    static constexpr const char* kLimits =
        "one request at a time; the context cache keeps one resident sequence with its prompt "
        "anchor on the device";
    static constexpr bool kContextPool = false;
    static constexpr bool kHeadScreen  = false;

    using PreparedPrompt               = inkling2::PreparedPrompt;
    using Parameters                   = execution::Parameters;
    using Layout                       = detail::SequenceLayout;
    using RequestBasePlanImpl          = detail::RequestBasePlanImpl;
    using AdmissionCandidateImpl       = detail::AdmissionCandidateImpl;
    using CapturePressureCandidateImpl = detail::CapturePressureCandidateImpl;
    using CaptureAssessmentImpl        = detail::CaptureAssessmentImpl;
    using PressurePlanningSessionImpl  = lanes::RootPressureSession<ProgramFamily>;
    using ProgramImpl                  = detail::ProgramImpl;

    [[nodiscard]] static Layout plan_layout(const Parameters& parameters,
                                            const Parameters* peer_parameters,
                                            const EngineOptions& options);
    [[nodiscard]] static std::unique_ptr<ProgramImpl>
    make_program(const Parameters& parameters, const Parameters* peer_parameters,
                 const lanes::PlannedSequence<Layout>& plan, ExecutionContext& execution);
};

using ProgramTypes = lanes::ProgramContract<ProgramFamily>;

using AdmissionCandidate         = ProgramTypes::AdmissionCandidate;
using CommitResult               = ProgramTypes::CommitResult;
using ContextTransactionProgress = ProgramTypes::ContextTransactionProgress;
using MaterializationResult      = ProgramTypes::MaterializationResult;
using PendingBatch               = ProgramTypes::PendingBatch;
using PrefillProgress            = ProgramTypes::PrefillProgress;
using Program                    = ProgramTypes::Program;
using RequestBasePlan            = ProgramTypes::RequestBasePlan;
using lanes::TpTransportStatus;
using runtime::AbortResult;
using runtime::CheckpointSummary;
using runtime::ContinuationHandle;
using runtime::ContinuationSummary;
using runtime::DeviceKVPages;
using runtime::DiscardResult;
using runtime::FinishResult;
using runtime::MaterializationSourceResult;
using runtime::PhysicalUsageSnapshot;
using runtime::PrefixShortlistKey;
using runtime::PreparedContextCache;
using runtime::ReleaseResult;
using runtime::SequenceHandle;
using runtime::SharedPrefixHandle;
using runtime::StartResult;
using runtime::TargetKVRequirement;

namespace detail {
using RuntimeContractAccess = ProgramTypes::Access;
} // namespace detail

} // namespace ninfer::models::inkling2

// Instantiated in program.cpp.
extern template struct ninfer::models::lanes::ProgramContract<
    ninfer::models::inkling2::ProgramFamily>;
