#pragma once
#include "models/context/program.h"
#include "models/context/prompt.h"

namespace ninfer::models::context {

// The types EngineCore reads from a family over the context store, except the family's own:
// Frontend, OutputSession, PublishedOutput, SequencePlanner and SequencePlan.
struct RuntimeTypes {
    using PreparedPrompt             = context::PreparedPrompt;
    using RequestBasePlan            = context::RequestBasePlan;
    using AdmissionCandidate         = context::AdmissionCandidate;
    using ResourcePlan               = context::ResourcePlan;
    using PersistentBackfillProof    = context::PersistentBackfillProof;
    using SequenceHandle             = context::SequenceHandle;
    using ContinuationHandle         = context::ContinuationHandle;
    using SharedPrefixHandle         = context::SharedPrefixHandle;
    using CaptureOffer               = context::CaptureOffer;
    using CacheSessionKey            = context::PreparedSessionKey;
    using ContinuationSummary        = context::ContinuationSummary;
    using SharedPrefixSummary        = context::SharedPrefixSummary;
    using PressurePlanningSession    = context::PressurePlanningSession;
    using PressureTargetHandle       = context::PressureTargetHandle;
    using AssessedPressureTarget     = context::AssessedPressureTarget;
    using CapturePressurePlan        = context::CapturePressurePlan;
    using MaterializationResult      = context::MaterializationResult;
    using ContextTransactionProgress = context::ContextTransactionProgress;
    using CaptureAssessment          = context::CaptureAssessment;
    using ActiveCaptureResult        = context::ActiveCaptureResult;
    using PendingBatch               = context::PendingBatch;
    using StartResult                = context::StartResult;
    using PrefillProgress            = context::PrefillProgress;
    using CommitResult               = context::CommitResult;
    using DiscardResult              = context::DiscardResult;
    using FinishResult               = context::FinishResult;
    using AbortResult                = context::AbortResult;
    using ReleaseResult              = context::ReleaseResult;
    using Program                    = context::Program;
};

} // namespace ninfer::models::context
