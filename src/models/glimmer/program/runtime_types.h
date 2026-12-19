#pragma once
#include "models/glimmer/frontend/frontend.h"
#include "models/glimmer/program/program.h"

namespace ninfer::models::glimmer {

// The common request controller is instantiated once for this concrete model implementation.
struct RuntimeTypes {
    using Frontend                   = glimmer::Frontend;
    using PreparedPrompt             = glimmer::PreparedPrompt;
    using OutputSession              = glimmer::OutputSession;
    using PublishedOutput            = glimmer::PublishedOutput;
    using SequencePlanner            = glimmer::SequencePlanner;
    using SequencePlan               = glimmer::SequencePlan;
    using RequestBasePlan            = glimmer::RequestBasePlan;
    using AdmissionCandidate         = glimmer::AdmissionCandidate;
    using ResourcePlan               = glimmer::ResourcePlan;
    using PersistentBackfillProof    = glimmer::PersistentBackfillProof;
    using SequenceHandle             = glimmer::SequenceHandle;
    using ContinuationHandle         = glimmer::ContinuationHandle;
    using SharedPrefixHandle         = glimmer::SharedPrefixHandle;
    using CaptureOffer               = glimmer::CaptureOffer;
    using CacheSessionKey            = glimmer::PreparedSessionKey;
    using ContinuationSummary        = glimmer::ContinuationSummary;
    using SharedPrefixSummary        = glimmer::SharedPrefixSummary;
    using PressurePlanningSession    = glimmer::PressurePlanningSession;
    using PressureTargetHandle       = glimmer::PressureTargetHandle;
    using AssessedPressureTarget     = glimmer::AssessedPressureTarget;
    using CapturePressurePlan        = glimmer::CapturePressurePlan;
    using MaterializationResult      = glimmer::MaterializationResult;
    using ContextTransactionProgress = glimmer::ContextTransactionProgress;
    using CaptureAssessment          = glimmer::CaptureAssessment;
    using ActiveCaptureResult        = glimmer::ActiveCaptureResult;
    using PendingBatch               = glimmer::PendingBatch;
    using StartResult                = glimmer::StartResult;
    using PrefillProgress            = glimmer::PrefillProgress;
    using CommitResult               = glimmer::CommitResult;
    using DiscardResult              = glimmer::DiscardResult;
    using FinishResult               = glimmer::FinishResult;
    using AbortResult                = glimmer::AbortResult;
    using ReleaseResult              = glimmer::ReleaseResult;
    using Program                    = glimmer::Program;
};

} // namespace ninfer::models::glimmer
