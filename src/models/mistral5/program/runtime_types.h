#pragma once
#include "models/mistral5/program/prompt_types.h"
#include "models/mistral5/program/program.h"

namespace ninfer::models::mistral5 {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes {
    using Frontend                   = mistral5::Frontend;
    using PreparedPrompt             = mistral5::PreparedPrompt;
    using OutputSession              = mistral5::OutputSession;
    using PublishedOutput            = mistral5::PublishedOutput;
    using SequencePlanner            = mistral5::SequencePlanner;
    using SequencePlan               = mistral5::SequencePlan;
    using RequestBasePlan            = mistral5::RequestBasePlan;
    using AdmissionCandidate         = mistral5::AdmissionCandidate;
    using ResourcePlan               = mistral5::ResourcePlan;
    using PersistentBackfillProof    = mistral5::PersistentBackfillProof;
    using SequenceHandle             = mistral5::SequenceHandle;
    using ContinuationHandle         = mistral5::ContinuationHandle;
    using SharedPrefixHandle         = mistral5::SharedPrefixHandle;
    using CaptureOffer               = mistral5::CaptureOffer;
    using CacheSessionKey            = mistral5::PreparedSessionKey;
    using ContinuationSummary        = mistral5::ContinuationSummary;
    using SharedPrefixSummary        = mistral5::SharedPrefixSummary;
    using PressurePlanningSession    = mistral5::PressurePlanningSession;
    using PressureTargetHandle       = mistral5::PressureTargetHandle;
    using AssessedPressureTarget     = mistral5::AssessedPressureTarget;
    using CapturePressurePlan        = mistral5::CapturePressurePlan;
    using MaterializationResult      = mistral5::MaterializationResult;
    using ContextTransactionProgress = mistral5::ContextTransactionProgress;
    using CaptureAssessment          = mistral5::CaptureAssessment;
    using ActiveCaptureResult        = mistral5::ActiveCaptureResult;
    using PendingBatch               = mistral5::PendingBatch;
    using StartResult                = mistral5::StartResult;
    using PrefillProgress            = mistral5::PrefillProgress;
    using CommitResult               = mistral5::CommitResult;
    using DiscardResult              = mistral5::DiscardResult;
    using FinishResult               = mistral5::FinishResult;
    using AbortResult                = mistral5::AbortResult;
    using ReleaseResult              = mistral5::ReleaseResult;
    using Program                    = mistral5::Program;
};

} // namespace ninfer::models::mistral5
