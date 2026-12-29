#pragma once

#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/prepared_context.h"
#include "runtime/contract/program_handles.h"
#include "runtime/contract/program_values.h"
#include "runtime/contract/resources.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer {
struct ExecutionContext;
} // namespace ninfer

// The Program contract of the families whose Program runs its requests in lanes: one plain sequence
// state per request (KV pages of a pool, and the family's own rings or tails), on the device only.
// The common Engine core instantiates over these types; a family names what is its own in a traits
// struct, writes the ProgramImpl behind the calls and instantiates the contract once
// (program_impl.h).
namespace ninfer::models::lanes {

// The transport of the tp 2 all-reduces; see LoadSummary::tp_transport. Empty at tp 1.
struct TpTransportStatus {
    std::string transport;
    double probe_ms = 0.0;
    std::string fallback;
    std::size_t slot_bytes = 0;
    std::string proposal_head;
    std::string drafter;
    std::string eager_transport;
    std::string prefill_overlap;
};

// The version of a prompt's prefix identity (vision::prefix_digests).
inline constexpr std::uint32_t kPrefixIdentityTag = 1;

// What the planner holds: the family's per-rank layout and the device bytes it takes as a function
// of the KV pool's page groups.
template <class Layout>
struct SequencePlannerState {
    Layout layout;
    runtime::SequenceCapacityCurve curve;
};

// The layout with its pool chosen.
template <class Layout>
struct PlannedSequence {
    Layout layout;
    std::uint32_t main_page_groups       = 0;
    std::uint32_t kv_capacity            = 0;
    std::size_t device_reservation_bytes = 0;
};

// The error of a contract call that Family's Program does not answer.
template <class Family>
[[noreturn]] void refuse_call(const char* what) {
    throw std::logic_error(std::string(Family::kName) + " Program: " + what +
                           " is not supported (" + Family::kLimits + ")");
}

// What Family says:
//   kName            the family in messages
//   kLimits          what its Program does not do, in the message of a refused call
//   kContextPool     the context cache is a pool beside the lanes: finished conversations and
//                    shared leading blocks, on pages of the KV pool and state images. Otherwise it
//                    is what the lane ran last (root_pressure.h, no_shared_prefixes.h).
//   kHeadScreen      its drafter reads the output head through a screen of it where the startup's
//                    memory has room for one (state_images.h)
//   PreparedPrompt, Parameters (one rank's weights), Layout (the per-rank layout)
//   RequestBasePlanImpl, AdmissionCandidateImpl, CapturePressureCandidateImpl,
//   CaptureAssessmentImpl, PressurePlanningSessionImpl, ProgramImpl
//                    the state behind the contract's opaque types
//   plan_layout()    the layout of `max_context` and `max_concurrency` lanes over the weights
//   make_program()   the ProgramImpl over a finished plan, with its device state
template <class Family>
struct ProgramContract {
    using PreparedPrompt               = typename Family::PreparedPrompt;
    using Parameters                   = typename Family::Parameters;
    using Layout                       = typename Family::Layout;
    using RequestBasePlanImpl          = typename Family::RequestBasePlanImpl;
    using AdmissionCandidateImpl       = typename Family::AdmissionCandidateImpl;
    using CapturePressureCandidateImpl = typename Family::CapturePressureCandidateImpl;
    using CaptureAssessmentImpl        = typename Family::CaptureAssessmentImpl;
    using PressurePlanningSessionImpl  = typename Family::PressurePlanningSessionImpl;
    using ProgramImpl                  = typename Family::ProgramImpl;

    // The family-independent values and handles of the contract
    // (runtime/contract/program_values.h, program_handles.h, prepared_context.h).
    using AbortResult                       = runtime::AbortResult;
    using ActiveCaptureResult               = runtime::ActiveCaptureResult;
    using CacheSessionKey                   = runtime::PreparedSessionKey;
    using CaptureOffer                      = runtime::CaptureOffer;
    using CaptureStatePlacement             = runtime::CaptureStatePlacement;
    using CommitRowResult                   = runtime::CommitRowResult;
    using ContinuationHandle                = runtime::ContinuationHandle;
    using ContinuationSummary               = runtime::ContinuationSummary;
    using DeviceKVCompaction                = runtime::DeviceKVCompaction;
    using DeviceKVLeaseShortfall            = runtime::DeviceKVLeaseShortfall;
    using DeviceKVPages                     = runtime::DeviceKVPages;
    using DiscardResult                     = runtime::DiscardResult;
    using DiskCacheSave                     = runtime::DiskCacheSave;
    using FinishResult                      = runtime::FinishResult;
    using MaterializationSharedSourceResult = runtime::MaterializationSharedSourceResult;
    using MaterializationSharedVictimResult = runtime::MaterializationSharedVictimResult;
    using MaterializationSourceResult       = runtime::MaterializationSourceResult;
    using MaterializationVictimResult       = runtime::MaterializationVictimResult;
    using PhysicalUsageSnapshot             = runtime::PhysicalUsageSnapshot;
    using PrefixShortlistKey                = runtime::PrefixShortlistKey;
    using PreparedContextCache              = runtime::PreparedContextCache;
    using ReleaseResult                     = runtime::ReleaseResult;
    using SequenceHandle                    = runtime::SequenceHandle;
    using SharedPrefixHandle                = runtime::SharedPrefixHandle;
    using SharedPrefixSummary               = runtime::SharedPrefixSummary;
    using StartResult                       = runtime::StartResult;

    class SequencePlanner;
    class PressurePlanningSession;
    class CapturePressurePlanningSession;
    class CapturePressurePlan;
    class Program;
    struct Access;

    class SequencePlan {
    public:
        SequencePlan(SequencePlan&&) noexcept;
        SequencePlan& operator=(SequencePlan&&) noexcept;
        ~SequencePlan();

        SequencePlan(const SequencePlan&)            = delete;
        SequencePlan& operator=(const SequencePlan&) = delete;

        [[nodiscard]] std::uint32_t capacity() const noexcept;
        [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
        [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
        [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
        [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;

    private:
        explicit SequencePlan(std::unique_ptr<PlannedSequence<Layout>> impl) noexcept;
        std::unique_ptr<PlannedSequence<Layout>> impl_;

        friend class SequencePlanner;
        friend ProgramContract;
    };

    class SequencePlanner {
    public:
        SequencePlanner(SequencePlanner&&) noexcept;
        SequencePlanner& operator=(SequencePlanner&&) noexcept;
        ~SequencePlanner();

        SequencePlanner(const SequencePlanner&)            = delete;
        SequencePlanner& operator=(const SequencePlanner&) = delete;

        [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
        // One rank's global-attention KV pool device bytes at `main_page_groups` pages.
        [[nodiscard]] std::size_t kv_pool_bytes(std::uint32_t main_page_groups) const noexcept;
        // One rank's device bytes of one state image of the context pool (0 without one), and of
        // the drafter's screen of the output head (0 without one). The curve's reservation holds
        // neither; finalize adds `state_images` of the first and, with `head_screen`, the second.
        [[nodiscard]] std::size_t state_image_bytes() const noexcept;
        [[nodiscard]] std::size_t head_screen_bytes() const noexcept;
        [[nodiscard]] SequencePlan finalize(std::uint32_t main_page_groups,
                                            std::uint32_t state_images, bool head_screen) &&;

    private:
        explicit SequencePlanner(std::unique_ptr<SequencePlannerState<Layout>> impl) noexcept;
        std::unique_ptr<SequencePlannerState<Layout>> impl_;

        friend ProgramContract;
    };

    class RequestBasePlan {
    public:
        RequestBasePlan(RequestBasePlan&&) noexcept;
        RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
        ~RequestBasePlan();

        RequestBasePlan(const RequestBasePlan&)            = delete;
        RequestBasePlan& operator=(const RequestBasePlan&) = delete;

        [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;
        [[nodiscard]] const PreparedContextCache& context_cache() const noexcept;
        [[nodiscard]] std::optional<PrefixShortlistKey>
        prefix_shortlist_key(std::uint32_t frontier) const noexcept;
        [[nodiscard]] std::optional<runtime::PrefillWork>
        shared_candidate_rebuild_work(std::uint32_t frontier) const noexcept;

    public:
        explicit RequestBasePlan(std::unique_ptr<RequestBasePlanImpl> impl) noexcept;
        std::unique_ptr<RequestBasePlanImpl> impl_;
    };

    class AdmissionCandidate {
    public:
        AdmissionCandidate(AdmissionCandidate&&) noexcept;
        AdmissionCandidate& operator=(AdmissionCandidate&&) noexcept;
        ~AdmissionCandidate();

        AdmissionCandidate(const AdmissionCandidate&)            = delete;
        AdmissionCandidate& operator=(const AdmissionCandidate&) = delete;

        [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;
        [[nodiscard]] const runtime::IdentityMaterializationAssessment&
        identity_assessment() const noexcept;

    public:
        // The family's planning state: only its Program reads it.
        explicit AdmissionCandidate(std::unique_ptr<AdmissionCandidateImpl> impl) noexcept;
        std::unique_ptr<AdmissionCandidateImpl> impl_;
    };

    // The physical capture-pressure candidate: it has no request summary and no admission API.
    class CapturePressureCandidate {
    public:
        CapturePressureCandidate(CapturePressureCandidate&&) noexcept;
        CapturePressureCandidate& operator=(CapturePressureCandidate&&) noexcept;
        ~CapturePressureCandidate();

        CapturePressureCandidate(const CapturePressureCandidate&)            = delete;
        CapturePressureCandidate& operator=(const CapturePressureCandidate&) = delete;

    public:
        explicit CapturePressureCandidate(
            std::unique_ptr<CapturePressureCandidateImpl> impl) noexcept;
        std::unique_ptr<CapturePressureCandidateImpl> impl_;
    };

    // A sealed pressure-only post-state for one active capture. Its payload is Program-private and
    // cannot be inspected or executed through the request-admission interface.
    class CapturePressurePlan {
    public:
        CapturePressurePlan(CapturePressurePlan&&) noexcept            = default;
        CapturePressurePlan& operator=(CapturePressurePlan&&) noexcept = default;
        ~CapturePressurePlan()                                         = default;

        CapturePressurePlan(const CapturePressurePlan&)            = delete;
        CapturePressurePlan& operator=(const CapturePressurePlan&) = delete;

        [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
            return revision_;
        }

    private:
        CapturePressurePlan(CapturePressureCandidate&& pressure,
                            runtime::ProgramResourceRevision revision) noexcept
            : pressure_(std::move(pressure)), revision_(revision) {}

        CapturePressureCandidate pressure_;
        runtime::ProgramResourceRevision revision_;

        friend class Program;
        friend class PressurePlanningSession;
    };

    // A sealed Program-owned physical decision.  ResourceManager may retain it and inspect the
    // request-level summary, but cannot see allocator quantities, references, reservations, or
    // stage deltas.  Start validates the bound Program revision before performing any mutation.
    class ResourcePlan {
    public:
        ResourcePlan(ResourcePlan&&) noexcept            = default;
        ResourcePlan& operator=(ResourcePlan&&) noexcept = default;
        ~ResourcePlan()                                  = default;

        ResourcePlan(const ResourcePlan&)            = delete;
        ResourcePlan& operator=(const ResourcePlan&) = delete;

        [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept {
            return admission_.summary();
        }

        [[nodiscard]] bool needs_transfer() const noexcept { return needs_transfer_; }

        [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
            return revision_;
        }

    private:
        ResourcePlan(AdmissionCandidate&& admission, runtime::ProgramResourceRevision revision,
                     bool needs_transfer) noexcept
            : admission_(std::move(admission)), revision_(revision),
              needs_transfer_(needs_transfer) {}

        AdmissionCandidate admission_;
        runtime::ProgramResourceRevision revision_;
        bool needs_transfer_ = false;

        friend class Program;
        friend class PressurePlanningSession;
    };

    // A Program-minted proof that one FIFO borrower cannot consume the maximum physical entitlement
    // reserved for the blocked head.  Common scheduling binds the opaque proof to logical
    // identities and a revision; it cannot inspect or reproduce the resource arithmetic.
    class PersistentBackfillProof {
    public:
        PersistentBackfillProof(PersistentBackfillProof&&) noexcept            = default;
        PersistentBackfillProof& operator=(PersistentBackfillProof&&) noexcept = default;

        PersistentBackfillProof(const PersistentBackfillProof&)            = delete;
        PersistentBackfillProof& operator=(const PersistentBackfillProof&) = delete;

        [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
            return revision_;
        }

    private:
        explicit PersistentBackfillProof(runtime::ProgramResourceRevision revision) noexcept
            : revision_(revision) {}

        runtime::ProgramResourceRevision revision_;

        friend class Program;
    };

    class PressureTargetHandle {
    public:
        PressureTargetHandle() noexcept = default;

        [[nodiscard]] friend constexpr bool operator==(PressureTargetHandle,
                                                       PressureTargetHandle) noexcept = default;

    private:
        const void* session_      = nullptr;
        std::uint32_t generation_ = 0;
        std::uint32_t index_      = 0;

        friend PressurePlanningSessionImpl;

        friend class PressurePlanningSession;
    };

    class PressureConstructionCursor {
    public:
        PressureConstructionCursor(PressureConstructionCursor&& other) noexcept
            : session_(std::exchange(other.session_, nullptr)), slot_(other.slot_),
              generation_(other.generation_), release_(other.release_) {}

        PressureConstructionCursor& operator=(PressureConstructionCursor&&)      = delete;
        PressureConstructionCursor(const PressureConstructionCursor&)            = delete;
        PressureConstructionCursor& operator=(const PressureConstructionCursor&) = delete;

        ~PressureConstructionCursor() {
            if (session_) { release_(session_, slot_, generation_); }
        }

    private:
        PressureConstructionCursor(const void* session, std::uint32_t slot,
                                   std::uint32_t generation,
                                   void (*release)(const void*, std::uint32_t,
                                                   std::uint32_t) noexcept)
            : session_(session), slot_(slot), generation_(generation), release_(release) {}

        const void* session_;
        std::uint32_t slot_;
        std::uint32_t generation_;
        void (*release_)(const void*, std::uint32_t, std::uint32_t) noexcept;

        friend PressurePlanningSessionImpl;
    };

    class AssessedPressureTarget {
    public:
        AssessedPressureTarget(AssessedPressureTarget&& other) noexcept
            : session_(std::exchange(other.session_, nullptr)),
              session_generation_(std::exchange(other.session_generation_, 0)),
              target_index_(other.target_index_), assessment_(other.assessment_),
              assessment_slot_(std::exchange(other.assessment_slot_, 0)),
              assessment_slot_generation_(std::exchange(other.assessment_slot_generation_, 0)),
              release_slot_(std::exchange(other.release_slot_, nullptr)),
              executable_(std::move(other.executable_)),
              capture_executable_(std::move(other.capture_executable_)) {}

        ~AssessedPressureTarget() { reset(); }

        AssessedPressureTarget& operator=(AssessedPressureTarget&& other) noexcept {
            if (this == &other) { return *this; }
            reset();
            session_                    = std::exchange(other.session_, nullptr);
            session_generation_         = std::exchange(other.session_generation_, 0);
            target_index_               = other.target_index_;
            assessment_                 = other.assessment_;
            assessment_slot_            = std::exchange(other.assessment_slot_, 0);
            assessment_slot_generation_ = std::exchange(other.assessment_slot_generation_, 0);
            release_slot_               = std::exchange(other.release_slot_, nullptr);
            executable_                 = std::move(other.executable_);
            capture_executable_         = std::move(other.capture_executable_);
            return *this;
        }

        AssessedPressureTarget(const AssessedPressureTarget&)            = delete;
        AssessedPressureTarget& operator=(const AssessedPressureTarget&) = delete;

        [[nodiscard]] const runtime::PressureTargetAssessment& assessment() const noexcept {
            return assessment_;
        }

    private:
        AssessedPressureTarget(
            const void* session, std::uint32_t session_generation, std::uint32_t target_index,
            runtime::PressureTargetAssessment assessment, std::uint32_t assessment_slot,
            std::uint32_t assessment_slot_generation,
            void (*release_slot)(const void*, std::uint32_t, std::uint32_t) noexcept,
            std::optional<AdmissionCandidate>&& executable,
            std::optional<CapturePressureCandidate>&& capture_executable) noexcept
            : session_(session), session_generation_(session_generation),
              target_index_(target_index), assessment_(assessment),
              assessment_slot_(assessment_slot),
              assessment_slot_generation_(assessment_slot_generation), release_slot_(release_slot),
              executable_(std::move(executable)),
              capture_executable_(std::move(capture_executable)) {}

        void reset() noexcept {
            if (session_ != nullptr && release_slot_ != nullptr) {
                release_slot_(session_, assessment_slot_, assessment_slot_generation_);
            }
            session_                    = nullptr;
            session_generation_         = 0;
            assessment_slot_            = 0;
            assessment_slot_generation_ = 0;
            release_slot_               = nullptr;
        }

        const void* session_              = nullptr;
        std::uint32_t session_generation_ = 0;
        std::uint32_t target_index_       = 0;
        runtime::PressureTargetAssessment assessment_;
        std::uint32_t assessment_slot_                                            = 0;
        std::uint32_t assessment_slot_generation_                                 = 0;
        void (*release_slot_)(const void*, std::uint32_t, std::uint32_t) noexcept = nullptr;
        std::optional<AdmissionCandidate> executable_;
        std::optional<CapturePressureCandidate> capture_executable_;

        friend class PressurePlanningSession;
        friend PressurePlanningSessionImpl;
    };

    class PreparedPressureExpansion {
    public:
        PreparedPressureExpansion(PreparedPressureExpansion&& other) noexcept
            : session_(std::exchange(other.session_, nullptr)),
              session_generation_(std::exchange(other.session_generation_, 0)),
              scratch_generation_(std::exchange(other.scratch_generation_, 0)),
              parent_index_(other.parent_index_), new_canonical_count_(other.new_canonical_count_) {
        }

        PreparedPressureExpansion& operator=(PreparedPressureExpansion&&)      = delete;
        PreparedPressureExpansion(const PreparedPressureExpansion&)            = delete;
        PreparedPressureExpansion& operator=(const PreparedPressureExpansion&) = delete;

        [[nodiscard]] std::uint32_t new_canonical_count() const noexcept {
            return new_canonical_count_;
        }

    private:
        PreparedPressureExpansion(const void* session, std::uint32_t session_generation,
                                  std::uint32_t scratch_generation, std::uint32_t parent_index,
                                  std::uint32_t new_canonical_count) noexcept
            : session_(session), session_generation_(session_generation),
              scratch_generation_(scratch_generation), parent_index_(parent_index),
              new_canonical_count_(new_canonical_count) {}

        const void* session_               = nullptr;
        std::uint32_t session_generation_  = 0;
        std::uint32_t scratch_generation_  = 0;
        std::uint32_t parent_index_        = 0;
        std::uint32_t new_canonical_count_ = 0;

        friend class PressurePlanningSession;
        friend PressurePlanningSessionImpl;
    };

    struct PressureExpansionView {
        std::span<const PressureTargetHandle> children;
        std::uint32_t new_canonical_count = 0;
        bool complete                     = true;
    };

    class PressurePlanningSession {
    public:
        PressurePlanningSession(PressurePlanningSession&&) noexcept;
        PressurePlanningSession& operator=(PressurePlanningSession&&) noexcept;
        ~PressurePlanningSession();

        PressurePlanningSession(const PressurePlanningSession&)            = delete;
        PressurePlanningSession& operator=(const PressurePlanningSession&) = delete;

        [[nodiscard]] PressureTargetHandle
        identity_target(runtime::PlanningCandidateId candidate) const;
        [[nodiscard]] PressureTargetHandle
        root_maximal_target(runtime::PlanningCandidateId root_candidate);
        [[nodiscard]] PressureTargetHandle maximal_target(runtime::PlanningCandidateId candidate);
        [[nodiscard]] PressureConstructionCursor begin_construction(PressureTargetHandle target,
                                                                    bool restore = false);
        [[nodiscard]] runtime::PressureConstructionStep
        next_construction_option(PressureConstructionCursor& cursor);
        void choose_construction(PressureConstructionCursor& cursor,
                                 runtime::PressureConstructionOptionId option);
        [[nodiscard]] std::optional<PressureTargetHandle>
        construction_target(const PressureConstructionCursor& cursor);
        [[nodiscard]] runtime::PressureTargetGuidance guidance(PressureTargetHandle target);
        [[nodiscard]] AssessedPressureTarget assess(PressureTargetHandle target);
        [[nodiscard]] PreparedPressureExpansion
        prepare_expansion(PressureTargetHandle parent,
                          std::uint32_t maximum_owners = std::numeric_limits<std::uint32_t>::max());
        [[nodiscard]] PressureExpansionView commit_expansion(PreparedPressureExpansion&& prepared);
        void discard_expansion(PreparedPressureExpansion&& prepared) noexcept;
        [[nodiscard]] runtime::PrefillWork
        shared_capture_split_prefill_work(const AssessedPressureTarget& assessed,
                                          const PreparedPrompt& prompt,
                                          std::span<const std::uint32_t> frontiers) const;
        [[nodiscard]] std::optional<ResourcePlan> seal(AssessedPressureTarget&& assessed,
                                                       const PreparedPrompt& prompt,
                                                       runtime::FinalScheduleIntent intent);
        [[nodiscard]] std::optional<CapturePressurePlan>
        seal_capture(AssessedPressureTarget&& assessed);

    private:
        explicit PressurePlanningSession(
            std::unique_ptr<PressurePlanningSessionImpl> impl) noexcept;

        std::unique_ptr<PressurePlanningSessionImpl> impl_;

        friend class Program;
    };

    // Typed pressure domain for one active capture. The capture candidate remains Program-owned and
    // cannot be inspected, sealed, or executed as a request admission candidate.
    class CapturePressurePlanningSession {
    public:
        CapturePressurePlanningSession(CapturePressurePlanningSession&&) noexcept;
        CapturePressurePlanningSession& operator=(CapturePressurePlanningSession&&) noexcept;
        ~CapturePressurePlanningSession();

        CapturePressurePlanningSession(const CapturePressurePlanningSession&)            = delete;
        CapturePressurePlanningSession& operator=(const CapturePressurePlanningSession&) = delete;

        [[nodiscard]] PressureTargetHandle identity_target() const;
        [[nodiscard]] runtime::PressureTargetGuidance guidance(PressureTargetHandle target);
        [[nodiscard]] AssessedPressureTarget assess(PressureTargetHandle target);
        [[nodiscard]] PreparedPressureExpansion prepare_expansion(PressureTargetHandle parent);
        [[nodiscard]] PressureExpansionView commit_expansion(PreparedPressureExpansion&& prepared);
        void discard_expansion(PreparedPressureExpansion&& prepared) noexcept;
        [[nodiscard]] std::optional<CapturePressurePlan> seal(AssessedPressureTarget&& assessed);

        [[nodiscard]] static constexpr runtime::PlanningCandidateId candidate_id() noexcept {
            return runtime::PlanningCandidateId{.value = 0};
        }

    private:
        CapturePressurePlanningSession(CapturePressureCandidate&& candidate,
                                       PressurePlanningSession&& session) noexcept
            : candidate_(std::move(candidate)), session_(std::move(session)) {}

        CapturePressureCandidate candidate_;
        PressurePlanningSession session_;

        friend class Program;
    };

    class PendingBatch {
    public:
        PendingBatch() noexcept = default;
        ~PendingBatch()         = default;

        PendingBatch(PendingBatch&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)),
              transaction_(std::exchange(other.transaction_, 0)), rows_(other.rows_),
              row_count_(std::exchange(other.row_count_, 0)), tokens_(other.tokens_),
              row_counts_(other.row_counts_), row_stride_(other.row_stride_),
              timing_(other.timing_), constraint_failed_(other.constraint_failed_) {
            other.tokens_     = {};
            other.row_counts_ = {};
            other.row_stride_ = 0;
            other.timing_     = {};
        }

        PendingBatch& operator=(PendingBatch&&)      = delete;
        PendingBatch(const PendingBatch&)            = delete;
        PendingBatch& operator=(const PendingBatch&) = delete;

        [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }

        [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }

        [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept {
            return row_counts_;
        }

        [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }

        [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

        // Structured output: execution reached a position of this row whose language had no legal
        // token (its produced span ends in a placeholder). The Engine fails only that request.
        [[nodiscard]] bool constraint_failed(std::size_t row) const noexcept {
            return row < row_count_ && constraint_failed_[row];
        }

    private:
        const void* owner_         = nullptr;
        std::uint64_t transaction_ = 0;
        std::array<SequenceHandle, kMaximumEngineConcurrency> rows_{};
        std::size_t row_count_ = 0;
        std::span<const TokenId> tokens_;
        std::span<const std::int32_t> row_counts_;
        std::uint32_t row_stride_ = 0;
        runtime::ExecutionTiming timing_;
        std::array<bool, kMaximumEngineConcurrency> constraint_failed_{};

        friend Access;
    };

    struct PrefillProgress {
        runtime::BeginSummary summary;
        std::uint32_t processed_prompt_tokens    = 0;
        std::uint32_t disk_resumed_prompt_tokens = 0;
        bool complete                            = false;
        runtime::ExecutionTiming timing;
        std::optional<PendingBatch> pending;
        std::optional<CaptureOffer> capture;
    };

    struct CaptureAssessment {
        CaptureAssessment();

        // Program retains the physical assessment in this opaque package-private payload.
        std::shared_ptr<CaptureAssessmentImpl> implementation;
        PrefixShortlistKey shortlist_key;
        SharedCandidateEvidence shared_evidence = SharedCandidateEvidence::None;
        runtime::PrefillWork protected_rebuild_work;
        std::vector<runtime::ContextTransferRequirement> transfer_requirements;
        std::vector<runtime::CheckpointRecoveryAlternativeWork> projected_recovery_work;
        std::vector<runtime::CheckpointRef> private_replacement_candidates;
        std::uint32_t frontier                = 0;
        bool publishes_private                = false;
        bool publishes_shared                 = false;
        bool needs_transfer                   = false;
        bool physically_feasible              = false;
        bool recycles_private_state           = false;
        CaptureStatePlacement state_placement = CaptureStatePlacement::DeviceFork;
    };

    struct MaterializationResult {
        runtime::ContextTransactionStatus status = runtime::ContextTransactionStatus::Aborted;
        std::optional<StartResult> published;
        std::optional<MaterializationSourceResult> source;
        std::optional<MaterializationSharedSourceResult> shared_source;
        std::vector<MaterializationVictimResult> victims;
        std::vector<MaterializationSharedVictimResult> shared_victims;
        std::vector<runtime::ContextTransferObservation> transfer_observations;
        runtime::ContextOperationCounts operations;
        // Aborted because a pool could not supply a reservation the transaction needed (the Engine
        // fails the request alone). No lane Program aborts for this reason.
        bool capacity_exhausted = false;
    };

    using ContextTransactionProgress = std::variant<runtime::ContextTransactionInProgress,
                                                    MaterializationResult, ActiveCaptureResult>;

    struct CommitResult {
        std::array<CommitRowResult, kMaximumEngineConcurrency> rows{};
        // A prompt-frontier capture becomes valid only after the generated Begin token is
        // committed. Keeping the move-only capability row-aligned avoids exposing provisional
        // prompt state.
        std::array<std::optional<CaptureOffer>, kMaximumEngineConcurrency> captures{};
        std::size_t row_count = 0;
        runtime::ExecutionTiming timing;
    };

    class Program {
    public:
        ~Program() noexcept;

        Program(const Program&)            = delete;
        Program& operator=(const Program&) = delete;
        Program(Program&&)                 = delete;
        Program& operator=(Program&&)      = delete;

        // Engine owns scheduling and logical residency policy. Program owns physical lanes, opaque
        // capabilities, model state and one immutable pending transaction at a time.
        [[nodiscard]] RequestBasePlan
        plan_request(const PreparedPrompt& prompt,
                     const runtime::ResolvedExecutionOptions& options);
        [[nodiscard]] std::vector<float> causal_score(PreparedPrompt&& prompt,
                                                      std::uint32_t first_target);
        // Prompt tokens a root admission would resume from the disk tier (0 without one).
        [[nodiscard]] std::uint32_t disk_resume_tokens(const PreparedPrompt& prompt);
        // The free lane for a request that continues `source` (null: from the root). Without a
        // context pool the lanes do not differ and the resource manager takes the first free one.
        [[nodiscard]] runtime::LaneId admission_lane(const ContinuationHandle* source) const
            requires(Family::kContextPool);
        [[nodiscard]] std::optional<AdmissionCandidate> inspect_admission(
            const PreparedPrompt& prompt, const RequestBasePlan& base, runtime::LaneId destination,
            const ContinuationHandle* source, const SharedPrefixHandle* shared_source,
            std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source);
        [[nodiscard]] std::optional<ResourcePlan>
        seal_identity(const AdmissionCandidate& candidate, const PreparedPrompt& prompt,
                      runtime::FinalScheduleIntent intent);
        [[nodiscard]] PressurePlanningSession
        begin_pressure_planning(std::span<const AdmissionCandidate* const> candidates,
                                std::span<const runtime::PlanningCandidateId> candidate_ids,
                                std::span<const ContinuationHandle* const> private_owners,
                                std::span<const runtime::PlanningOwnerId> private_owner_ids,
                                std::span<const SharedPrefixHandle* const> shared_owners,
                                std::span<const runtime::PlanningOwnerId> shared_owner_ids);
        [[nodiscard]] runtime::PrefillWork
        shared_capture_split_prefill_work(const AdmissionCandidate& candidate,
                                          const PreparedPrompt& prompt,
                                          std::span<const std::uint32_t> frontiers);
        [[nodiscard]] runtime::ContextTransactionReserveStatus
        start_resource_transaction(ResourcePlan&& plan, PreparedPrompt&& prompt,
                                   runtime::CancellationFlagView cancellation);
        [[nodiscard]] std::optional<PersistentBackfillProof>
        prove_persistent_backfill(const RequestBasePlan& blocked_head,
                                  const ResourcePlan& candidate,
                                  std::span<const SequenceHandle> persistent_borrowers) const;
        [[nodiscard]] ContextTransactionProgress
        progress_context_transaction(runtime::CancellationFlagView cancellation);
        void finalize_context_transaction() noexcept;
        [[nodiscard]] bool has_context_transaction() const noexcept;
        // `masks` (structured output): the request's first-token mask; null for an unconstrained
        // one.
        [[nodiscard]] PrefillProgress
        advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming* failed_timing = nullptr,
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
        [[nodiscard]] CapturePressurePlanningSession
        begin_capture_pressure_planning(const CaptureAssessment& assessment,
                                        std::span<const ContinuationHandle* const> private_owners,
                                        std::span<const runtime::PlanningOwnerId> private_owner_ids,
                                        std::span<const SharedPrefixHandle* const> shared_owners,
                                        std::span<const runtime::PlanningOwnerId> shared_owner_ids);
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
            std::optional<runtime::CheckpointRef> private_replacement,
            bool permit_shared_publication, CapturePressurePlan&& pressure,
            runtime::CancellationFlagView cancellation);
        // `masks` (structured output): token masks of the constrained rows, filled on the host
        // before the round's launch; null when no row is constrained (the round is then unchanged).
        [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                          std::span<const runtime::RoundBudget> budgets,
                                          runtime::ExecutionTiming* failed_timing = nullptr,
                                          runtime::TokenMaskProvider* masks       = nullptr);
        // Development hooks that replace sampled tokens are active; constrained requests are
        // refused then. The lane families have none.
        [[nodiscard]] bool sampling_bypass_hooks() const noexcept;
        // Advance each live sequence with its exact target-owned token row. This does not sample or
        // advance sampler RNG/occurrence state; callers own output publication and budget
        // accounting. Each optional execution split is relative to its row's forced-token span.
        [[nodiscard]] runtime::ExecutionTiming
        append_forced_tokens(std::span<const SequenceHandle> sequences,
                             std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                             std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                             runtime::ExecutionTiming* failed_timing = nullptr);
        [[nodiscard]] CommitResult
        commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
               runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
               runtime::ExecutionTiming* failed_timing = nullptr);
        [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
        [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
        // Terminal settlement of a cancelled request. The sequence is catalogued at its committed
        // frontier like a finished turn (same result contract as finish); the Engine falls back to
        // abort when the Program cannot retain it.
        [[nodiscard]] FinishResult finish_cancelled(SequenceHandle sequence) noexcept;
        [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
        // Device KV lease: an active sequence holds its prompt plus a bounded window of its output,
        // extended at a decode-round boundary up to its own output ceiling. When the pools cannot
        // extend it the lease settles: the sequence then finishes at the frontier the lease covers
        // with its generation limit reason, instead of failing a launch on coverage. This reports
        // how many further model tokens that finish licenses (`forced_span_tokens`: the largest
        // forced control span the caller may still apply); absent while the lease can grow.
        [[nodiscard]] std::optional<std::uint32_t>
        device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                          std::uint32_t forced_span_tokens) const noexcept;
        // A lease settled for lack of pool space (not its ceiling): the pages its next growth step
        // still misses. The caller may free retained cache and resume the lease first.
        [[nodiscard]] std::optional<DeviceKVLeaseShortfall>
        device_kv_lease_shortfall(SequenceHandle sequence) const noexcept;
        // Re-opens growth once the smallest step fits; false while it still does not.
        [[nodiscard]] bool resume_device_kv_lease(SequenceHandle sequence) noexcept;
        // Device KV pages that releasing this retained owner would return to the pools: the pages
        // it maps alone.
        [[nodiscard]] DeviceKVPages
        retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept;
        [[nodiscard]] DeviceKVPages
        retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept;
        // Device KV pages this retained owner maps that no active sequence reads, alone or with
        // other retained owners: what moving its KV to the Host can free. A page that two idle
        // owners share (a conversation's continuation and the shared prefix it was built on) is in
        // neither owner's retained_device_kv_pages, and returns to the pool when one of them moves
        // it to the Host or when both are released. A stale handle yields no pages; an inconsistent
        // KV store throws.
        [[nodiscard]] DeviceKVPages
        idle_device_kv_pages(const ContinuationHandle& continuation) const;
        [[nodiscard]] DeviceKVPages idle_device_kv_pages(const SharedPrefixHandle& shared) const;
        // For each listed retained owner (distinct), continuations first, then shared prefixes: the
        // Device KV pages it maps that releasing all the listed owners together returns to the
        // pools, i.e. pages no active sequence reads and no owner outside the list maps. A page the
        // listed owners share counts for each of them. Stale handles throw.
        [[nodiscard]] std::vector<DeviceKVPages>
        releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                                   std::span<const SharedPrefixHandle* const> shared) const;
        // Unreserved pages of the Device KV pools (Main and, with a backend, Backend).
        [[nodiscard]] DeviceKVPages device_kv_available_pages() const noexcept;
        // Moves `needed` Device KV pages of an idle retained continuation to the Host tier (the
        // admission pressure's DemoteToHost option, run synchronously), so a lease can take them
        // without losing the conversation. Returns its summary after the move; absent when there is
        // no Host tier, no room in it, or the owner cannot be moved now (nothing then changes).
        [[nodiscard]] std::optional<ContinuationSummary>
        demote_retained_kv_for_lease(const ContinuationHandle& continuation,
                                     DeviceKVPages needed) noexcept;
        // The same for an idle shared prefix: shared and private owners hold the same prefix pages,
        // so freeing them takes both moves.
        [[nodiscard]] std::optional<SharedPrefixSummary>
        demote_retained_shared_kv_for_lease(const SharedPrefixHandle& shared,
                                            DeviceKVPages needed) noexcept;
        // Idle KV to the Host: with elastic KV and a Host KV tier the Device keeps only the
        // KV of active requests. The Engine moves the Device KV of idle retained owners to the Host
        // (demote_retained_*_for_lease with every page) and then calls compact_device_kv(), which
        // packs the remaining Device pages into the lowest physical pages and gives the KV backing
        // no longer needed back to the routed-expert cache at once. Between execution units only,
        // with no context transaction and no request prefilling; otherwise (or without elastic KV
        // and a Host KV tier) it does nothing and returns ran = false.
        [[nodiscard]] bool idle_device_kv_offload() const noexcept;
        // Host KV bytes that moving every movable Device KV page of this idle continuation would
        // take (absent when none can move now), and the Host KV tier's free bytes.
        [[nodiscard]] std::optional<std::size_t>
        idle_device_kv_host_bytes(const ContinuationHandle& continuation) const noexcept;
        [[nodiscard]] std::size_t host_kv_free_bytes() const noexcept;
        DeviceKVCompaction compact_device_kv();
        // Disk tier of the context cache (ContextCacheOptions::disk_directory). Off: every
        // call is a no-op. Between execution units only, with no context transaction.
        [[nodiscard]] bool disk_cache_enabled() const noexcept;
        // ContextCacheOptions::disk_idle_ms (0: no idle export).
        [[nodiscard]] std::uint32_t disk_cache_idle_ms() const noexcept;
        // Writes one retained conversation that is not on disk yet (most tokens first): Saved when
        // it was handed to the writer thread, NothingToSave, Aborted when `abort` returned true
        // (the partial record is dropped; tried again later) or Failed (not tried again).
        [[nodiscard]] DiskCacheSave disk_cache_save_one(const std::function<bool()>& abort);
        [[nodiscard]] std::uint32_t disk_cache_flush_seconds() const noexcept;
        // Waits for the writer thread (pending records are dropped at the deadline).
        bool disk_cache_drain(std::chrono::steady_clock::time_point deadline);
        // One line for the log: records, bytes, hits, writes.
        [[nodiscard]] std::string disk_cache_status() const;
        [[nodiscard]] ReleaseResult
        release_continuation(ContinuationHandle&& continuation) noexcept;
        // Drops one long anchor of an idle catalogued continuation and keeps the rest of it.
        // Returns the continuation's new summary, or nothing (and no change) when the drop is not
        // possible now.
        [[nodiscard]] std::optional<ContinuationSummary>
        drop_continuation_anchor(const ContinuationHandle& continuation,
                                 runtime::CheckpointRef anchor) noexcept;
        [[nodiscard]] ReleaseResult release_shared_prefix(SharedPrefixHandle&& shared) noexcept;
        void fail_all_cleanup() noexcept;

        [[nodiscard]] bool isolated_request_feasible(const RequestBasePlan& base) const noexcept;
        [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept;
        [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
        [[nodiscard]] SpeculativeTotals speculative_totals() const noexcept;

        // Every expert a family has stays on the GPU: no slot cache.
        [[nodiscard]] ExpertCacheRuntimeStats expert_cache_stats() const noexcept { return {}; }

        [[nodiscard]] MemorySummary memory_summary() const noexcept;
        void reset_memory_peaks() noexcept;
        [[nodiscard]] const TpTransportStatus& tp_transport() const noexcept;
        // A captured tensor-parallel exchange timed out (the pinned-host mailbox's sticky hang
        // word; under WSL2 an exchange occasionally hangs while serving). The work in flight
        // diverged between the ranks, but the poller gave up after a bounded spin, so both devices
        // are idle and usable.
        [[nodiscard]] bool peer_exchange_timed_out() const noexcept;
        // After such a timeout, once fail_all_cleanup() has left no request, context transaction or
        // retained context: steps the transport down once, as a hang in a graph's first launch does
        // at startup (mailbox, then the draft phase on the staged copies, then the copies
        // everywhere), and captures the CUDA Graphs again. Returns the transport now in use; throws
        // when the graphs cannot be captured again.
        std::string recover_peer_transport();

    private:
        explicit Program(std::unique_ptr<ProgramImpl> impl) noexcept;
        std::unique_ptr<ProgramImpl> impl_;

        friend Access;
        friend ProgramContract;
    };

    // The handles' fields (runtime::detail::ProgramHandleAccess) and the PendingBatch's.
    struct Access : runtime::detail::ProgramHandleAccess {
        using runtime::detail::ProgramHandleAccess::consume;
        using runtime::detail::ProgramHandleAccess::owner;

        [[nodiscard]] static PendingBatch make_pending(const void* owner, std::uint64_t transaction,
                                                       std::span<const SequenceHandle> rows,
                                                       std::span<const TokenId> tokens,
                                                       std::span<const std::int32_t> row_counts,
                                                       std::uint32_t row_stride,
                                                       runtime::ExecutionTiming timing) {
            PendingBatch out;
            out.owner_       = owner;
            out.transaction_ = transaction;
            out.row_count_   = rows.size();
            for (std::size_t i = 0; i < rows.size(); ++i) { out.rows_[i] = rows[i]; }
            out.tokens_     = tokens;
            out.row_counts_ = row_counts;
            out.row_stride_ = row_stride;
            out.timing_     = timing;
            return out;
        }

        // The Program over `impl`, for a test that runs one over an execution of its own.
        [[nodiscard]] static std::unique_ptr<Program>
        make_program(std::unique_ptr<ProgramImpl> impl);

        static void set_constraint_failed(PendingBatch& pending, std::size_t row, bool failed) {
            pending.constraint_failed_.at(row) = failed;
        }

        [[nodiscard]] static const void* owner(const PendingBatch& pending) noexcept {
            return pending.owner_;
        }

        [[nodiscard]] static std::uint64_t transaction(const PendingBatch& pending) noexcept {
            return pending.transaction_;
        }

        [[nodiscard]] static std::span<const SequenceHandle>
        rows(const PendingBatch& pending) noexcept {
            return {pending.rows_.data(), pending.row_count_};
        }

        static void consume(PendingBatch& pending) noexcept {
            pending.owner_       = nullptr;
            pending.transaction_ = 0;
            pending.row_count_   = 0;
            pending.tokens_      = {};
            pending.row_counts_  = {};
            pending.row_stride_  = 0;
            pending.timing_      = {};
        }
    };

    // The per-rank layout of a Program over `parameters` (rank 0) and, at tp 2, `peer_parameters`
    // (rank 1; null at tp 1), on execution.dev[r].
    [[nodiscard]] static SequencePlanner make_sequence_planner(const Parameters& parameters,
                                                               const Parameters* peer_parameters,
                                                               ExecutionContext& execution,
                                                               const EngineOptions& options);
    [[nodiscard]] static std::unique_ptr<Program> create_program(const Parameters& parameters,
                                                                 const Parameters* peer_parameters,
                                                                 SequencePlan&& plan,
                                                                 ExecutionContext& execution);
};

} // namespace ninfer::models::lanes
