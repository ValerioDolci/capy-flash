#pragma once

#include "models/glimmer/frontend/frontend.h"
#include "models/glimmer/program/drafter_choice.h"
#include "models/glimmer/program/drafter_costs.h"
#include "models/glimmer/program/execution.h"
#include "models/glimmer/program/program.h"
#include "models/glimmer/program/speculative/shape.h"
#include "models/prompt_end.h"
#include "models/vision/prefill_plan.h"
#include "models/vision/prefill_session.h"
#include "models/vision/prompt_media.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::glimmer::detail {

// The widest decode round: an anchor and the drafter's most drafts (state/kv_state.h).
inline constexpr std::size_t kMaxRoundWidth = speculative::kMaxWidth;

// The shortest leading block (the system message and the tools) that conversations share: one
// automatic prefill chunk. The instructions of an ordinary chat are a few hundred tokens: reading
// them again costs less than the state image a shared block holds, and their prompts keep the
// chunks they have without sharing.
inline constexpr std::uint32_t kSharedPrefixTokens = 1024;

// The most prompt tokens of one call while other lanes decode: they take a step after every call.
inline constexpr std::uint32_t kSharedPrefillTokens = 2048;

// A call over a prompt: its tokens, and those of the call that reads them when no other lane is
// running, by which the Ops choose between routes with bits of their own
// (ops::GlimmerAttentionEnvelope::route_tokens).
struct PromptCall {
    std::uint32_t tokens       = 0;
    std::uint32_t route_tokens = 0;
};

// The next call over a stretch of a prompt with `read` tokens behind it and `left` to read. With no
// other lane running (`alone`) the calls are the stretch's prefill chunks of `widest`, above
// kSharedPrefillTokens in whole multiples of it. Up to kMaxRoundWidth columns compute the bits of
// one column, so the tokens that kSharedPrefillTokens at a time would leave to such a narrow last
// call get it here too. Beside other lanes the same calls are cut every kSharedPrefillTokens: with
// their route_tokens a prompt computes the same bits whatever the other lanes do.
[[nodiscard]] constexpr PromptCall prompt_call(std::uint32_t read, std::uint32_t left,
                                               std::uint32_t widest, bool alone) noexcept {
    constexpr std::uint32_t kUnit = kSharedPrefillTokens;
    if (widest > kUnit) { widest = widest / kUnit * kUnit; }
    std::uint32_t from = read - read % widest, to = std::min(from + widest, read + left);
    const std::uint32_t tail = (to - from) % kUnit;
    if (to - from > kUnit && tail <= kMaxRoundWidth) { (read < to - tail ? to : from) = to - tail; }
    return {alone ? to - read : std::min(to - read, kUnit), to - from};
}

// Per-rank layout chosen at startup. One Main KV page group holds `page_tokens` positions of every
// global layer's K/V; the local layers' rings are fixed per lane, and a state image holds a copy of
// one lane's.
struct SequenceLayout {
    std::uint32_t capacity        = 0; // max_context
    std::uint32_t max_concurrency = 0;
    std::uint32_t prefill_chunk   = 0;
    std::uint32_t page_tokens     = 0;
    KvCacheStorage kv_cache       = KvCacheStorage::BFloat16; // of the global layers
    std::size_t fixed_bytes       = 0; // per rank, independent of the KV page count
    std::size_t page_group_bytes  = 0; // per rank, one Main KV page group
    std::size_t workspace_bytes   = 0; // per rank, the forward's (rank_workspace_bytes)
    // Per rank, one state image: rings, drafter context, and with shared leading blocks one page
    // group.
    std::size_t image_bytes           = 0;
    std::uint32_t image_slots         = 0; // state images (context cache); in fixed_bytes
    std::size_t graph_allowance_bytes = 0; // per rank, warmup and decode graph; in fixed_bytes
    bool context_cache                = false;
    bool cuda_graph                   = false; // single-token decode replays one captured graph
    // Drafts per speculative round (--spec dflash2|auto --draft-tokens K with the artifact's
    // drafter); 0: no drafter, every decode step is ordinary. With auto (draft_backend) the
    // Program chooses a round or an ordinary step for every decode step (DrafterChoice). With
    // --adaptive-draft N a round of one row drafts K or N tokens (adaptive_drafts; 0 without) and
    // verifies as many of them as pay (speculative/width.h).
    std::uint32_t draft_tokens       = 0;
    std::uint32_t adaptive_drafts    = 0;
    SpeculativeBackend draft_backend = SpeculativeBackend::None;
    // The forward's planned bounds: columns of the widest speculative round over every row
    // (speculative/shape.h), of a call (the prefill chunk, or that round when wider) and logit
    // columns (scoring blocks, or that round when wider).
    std::uint32_t round_columns  = 0;
    std::uint32_t forward_tokens = 0;
    std::uint32_t logit_columns  = 0;
    std::size_t draft_bytes = 0; // per rank, the drafter's state, workspace and round; in fixed
    // Per rank, what the drafter takes more to find its candidates through a screen of the output
    // head (draft/dflash2.h); 0 without a drafter. In fixed_bytes with head_screen, which the plan
    // chooses where they fit beside the KV pool and the state images.
    std::size_t head_screen_bytes = 0;
    bool head_screen              = false;
    // The Main KV page groups (the plan's) as one pool, shared by the running requests and, with
    // the context cache, the kept conversations. Without the cache a request holds the pages of all
    // its positions from admission to release; with it, those of its lease (kv_lease_window). 0 at
    // one lane without the context cache, which owns every page.
    std::uint32_t pool_pages = 0;
    // With the context cache: the output positions a request's pages cover beyond its prompt, at
    // admission and at each extension; 0: its whole output from admission.
    std::uint32_t kv_lease_window = 0;
    // With the context cache: a prompt whose leading block is at least this long is read up to the
    // block's end first, a state other conversations may start from; 0: no block is shared. That
    // needs an image more than the lanes, so that the running requests keep their prompt anchors.
    std::uint32_t shared_prefix_tokens = 0;
    // With --vision: the image regions of each rank's workspace past the forward's (the encoding
    // rank `vision_rank` encodes over the forward's part; at tp 2 the other rank only receives
    // each image's merged embeddings).
    std::array<std::optional<vision::WorkspacePlan>, 2> vision;
    int vision_rank                    = 0;
    std::uint32_t vision_prompt_tokens = 0; // the merged tokens of one prompt's images, at most

    // Takes `count` state images into fixed_bytes and returns their bytes. Leading blocks are
    // shared only with an image more than the lanes.
    std::size_t take_state_images(std::uint32_t count) {
        if (count != 0 && !context_cache) {
            throw std::logic_error("state images need the context cache");
        }
        const std::size_t bytes = image_bytes * count;
        image_slots             = count;
        if (count <= max_concurrency) { shared_prefix_tokens = 0; }
        fixed_bytes += bytes;
        return bytes;
    }

    // Takes the drafter's screen into fixed_bytes and returns its bytes.
    std::size_t take_head_screen() {
        if (head_screen_bytes == 0 || head_screen) {
            throw std::logic_error("a head screen needs a drafter without one");
        }
        head_screen = true;
        fixed_bytes += head_screen_bytes;
        return head_screen_bytes;
    }

    // Rank `rank`'s workspace: the forward's and its image regions; the larger of the ranks' is in
    // fixed_bytes.
    [[nodiscard]] std::size_t rank_workspace_bytes(int rank) const noexcept {
        const auto& plan = vision[static_cast<std::size_t>(rank)];
        return plan ? plan->capacity_bytes : workspace_bytes;
    }
};

using SequencePlanImpl = lanes::PlannedSequence<SequenceLayout>;
using lanes::kPrefixIdentityTag;

// The work of reading a prompt's tokens [from, to) in chunks of `chunk`, one of which ends at `cut`
// when that is between them, with the images `vision` among them.
[[nodiscard]] runtime::PrefillWork prompt_work(std::uint32_t from, std::uint32_t to,
                                               std::uint32_t cut, std::uint32_t chunk,
                                               const vision::PrefillVisionWork& vision) noexcept;

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    PreparedContextCache context_cache;
    ResolvedSamplingParameters sampling;
    std::vector<vision::PrefixDigest> digests; // empty when the request may not reuse a prefix
    // The end of a leading block long enough to share, where the prompt's prefill stops once (0:
    // none), and the work of reading it.
    std::uint32_t cut = 0;
    runtime::PrefillWork cut_work;
};

// Where an admission starts from: the root, a kept conversation's endpoint or prompt anchor, or a
// shared leading block.
enum class AdmissionSource : std::uint8_t { Root, Endpoint, Anchor, Block };

// What an admission or a capture does to a kept conversation it does not continue, or to a shared
// block (kept or evicted). Reduce leaves the conversation one of its two checkpoints and frees the
// image of the other: the prompt anchor, a prefix of the endpoint, or the endpoint when it is
// still in a lane the request does not take, where it needs no image.
enum class ResidentAction : std::uint8_t { Keep, Reduce, Evict };

struct ResidentClaim {
    runtime::PlanningOwnerId owner;
    std::uint64_t generation = 0; // the conversation's or the block's
    ResidentAction action    = ResidentAction::Keep;
};

struct AdmissionCandidateImpl {
    runtime::RequestPlanSummary summary;
    runtime::IdentityMaterializationAssessment identity;
    runtime::LaneId destination;
    ResolvedSamplingParameters sampling;
    AdmissionSource source          = AdmissionSource::Root;
    std::uint64_t source_generation = 0; // the conversation it continues, or the block it reuses
    // The tokens its source has run: the reused ones, or the whole prompt when it is asked again,
    // whose last token then counts as read by the request (PromptEnd).
    std::uint32_t frontier = 0;
    vision::PrefillVisionWork vision; // the images past the reused tokens
    // The conversations and blocks it degrades (never Keep): empty unless pressure planning chose
    // them.
    std::vector<ResidentClaim> claims;
    // RequestBasePlanImpl::cut; whether the block is offered for sharing when the prefill gets
    // there, and on what evidence.
    std::uint32_t cut                = 0;
    bool capture                     = false;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
};

// The captures the common manager scheduled for the request: its leading block's end, or none.
void schedule_captures(AdmissionCandidateImpl& admission, std::span<const std::uint32_t> frontiers);

// The sharing of the leading block that lane `lane` has just read, as offer `offer`: the state
// goes to an image, in the place of the block `replacement` (0: beside the others).
struct CapturePressureCandidateImpl {
    std::uint32_t lane        = 0;
    std::uint64_t offer       = 0;
    std::uint64_t replacement = 0;
    std::vector<ResidentClaim> claims;
};

// What an admission or a capture still misses once its claims are carried out.
struct AdmissionFit {
    std::uint32_t needed_pages   = 0; // of the pool, for the request's positions at admission
    std::uint32_t missing_pages  = 0;
    std::uint32_t missing_images = 0;
    bool lane_free               = false; // a capture: the offer stands

    [[nodiscard]] bool feasible() const noexcept {
        return lane_free && missing_pages == 0 && missing_images == 0;
    }
};

class ProgramImpl;

// The targets of one pressure search: a candidate, one of several admissions or the one capture,
// and what it does to every kept conversation and shared block. The common planners walk them
// (materialization_planner.h, shared_capture_planner.h) and price what each loses; this session
// only says what fits. Targets are numbered as they are first named, the candidates' identities
// first.
struct PressurePlanningSessionImpl {
    struct Owner {
        // A checkpoint, and how it is recovered when only the anchor is left, only the endpoint,
        // only the shared block it starts with, or nothing.
        struct Checkpoint {
            using Recovery = std::vector<runtime::CheckpointRecoveryAlternativeWork>;
            runtime::CheckpointRef ref;
            Recovery from_anchor, from_endpoint, from_block, from_root;
        };

        runtime::PlanningOwnerId id;
        std::uint64_t generation = 0;
        bool shared              = false;  // a block, not a conversation
        std::optional<std::uint32_t> lane; // where its endpoint still is
        std::uint64_t block = 0;           // the living shared block it starts with
        std::vector<Checkpoint> checkpoints;
    };

    struct Target {
        std::uint32_t candidate = 0;
        std::vector<ResidentAction> actions; // per owner
    };

    struct Cursor {
        std::uint32_t target = 0;
        std::uint32_t next   = 0; // the option the next scan step describes
        std::uint32_t scan   = 1;
        bool restore         = false; // options give back what the target takes, else take more
        std::optional<Target> chosen;
    };

    PressurePlanningSessionImpl(const ProgramImpl& program,
                                std::span<const AdmissionCandidate* const> candidates,
                                std::span<const runtime::PlanningCandidateId> candidate_ids,
                                std::vector<Owner> owners);
    PressurePlanningSessionImpl(const ProgramImpl& program,
                                const CapturePressureCandidateImpl& capture,
                                std::vector<Owner> owners);

    [[nodiscard]] PressureTargetHandle identity_target(runtime::PlanningCandidateId id) const;
    // Every owner but the candidate's source evicted.
    [[nodiscard]] PressureTargetHandle maximal_target(runtime::PlanningCandidateId id);
    [[nodiscard]] PressureTargetHandle root_maximal_target(runtime::PlanningCandidateId id);
    [[nodiscard]] PressureConstructionCursor begin_construction(PressureTargetHandle target,
                                                                bool restore);
    [[nodiscard]] runtime::PressureConstructionStep
    next_construction_option(PressureConstructionCursor& cursor);
    void choose_construction(PressureConstructionCursor& cursor,
                             runtime::PressureConstructionOptionId option);
    [[nodiscard]] std::optional<PressureTargetHandle>
    construction_target(const PressureConstructionCursor& cursor);
    [[nodiscard]] runtime::PressureTargetGuidance guidance(PressureTargetHandle target);
    [[nodiscard]] AssessedPressureTarget assess(PressureTargetHandle target);
    [[nodiscard]] PreparedPressureExpansion prepare_expansion(PressureTargetHandle parent);
    [[nodiscard]] PressureExpansionView commit_expansion(PreparedPressureExpansion&& prepared);

    static void schedule_captures(AdmissionCandidateImpl& admission,
                                  std::span<const std::uint32_t> frontiers) {
        detail::schedule_captures(admission, frontiers);
    }

    [[nodiscard]] runtime::ProgramResourceRevision revision() const noexcept { return revision_; }

private:
    [[nodiscard]] std::uint32_t candidate_index(runtime::PlanningCandidateId id) const;
    [[nodiscard]] std::uint32_t target_index(PressureTargetHandle handle) const;
    [[nodiscard]] PressureTargetHandle handle(std::uint32_t target) const;
    // The first targets, one per candidate.
    void name_identities();
    // Whether `owner` is what the candidate starts from: no action applies to it.
    [[nodiscard]] bool is_source(std::uint32_t candidate, std::size_t owner) const;
    [[nodiscard]] static std::string key(const Target& target);
    // The number of `target`, named now if it is new.
    std::uint32_t name(Target&& target);
    [[nodiscard]] std::vector<ResidentClaim> claims(const Target& target) const;
    [[nodiscard]] AdmissionCandidateImpl admission(const Target& target) const;
    [[nodiscard]] CapturePressureCandidateImpl capture(const Target& target) const;
    [[nodiscard]] AdmissionFit fit(const Target& target) const;
    // The options of a construction step from `target`: one owner's action changed.
    [[nodiscard]] std::vector<Target> options(const Target& target, bool restore) const;
    [[nodiscard]] runtime::PressureTargetGuidance describe(const Target& target,
                                                           std::uint32_t ordinal);
    // Whether Reduce leaves the owner its endpoint rather than its anchor.
    [[nodiscard]] bool keeps_endpoint(std::uint32_t candidate, const Owner& owner) const;
    void collect_outcomes(const Target& target);
    [[nodiscard]] Cursor& cursor_of(const PressureConstructionCursor& cursor);

    const ProgramImpl& program_;
    runtime::ProgramResourceRevision revision_;
    std::vector<AdmissionCandidateImpl> candidates_;
    std::optional<CapturePressureCandidateImpl> capture_; // the one candidate, without admissions
    std::vector<runtime::PlanningCandidateId> candidate_ids_;
    std::vector<Owner> owners_;
    std::vector<Target> targets_;
    std::unordered_map<std::string, std::uint32_t> names_;
    std::optional<std::uint32_t> root_maximal_;
    std::vector<Cursor> cursors_;
    std::vector<Target> expansion_; // the children of the last prepared expansion
    std::uint32_t expansion_generation_ = 0;
    // What the last guidance, assessment or expansion returned views of.
    std::vector<runtime::PressureOwnerOutcome> outcomes_;
    std::vector<runtime::PressureCheckpointRecoveryImpact> impacts_;
    std::vector<PressureTargetHandle> children_;
};

struct CaptureAssessmentImpl {
    CapturePressureCandidateImpl candidate;
};

class ProgramImpl {
public:
    ProgramImpl(SequencePlanImpl plan, std::unique_ptr<ProgramExecution> execution);

    [[nodiscard]] RequestBasePlan plan_request(const PreparedPrompt& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    // The free lane for a request that continues `source` (null: from the root): the one that still
    // holds its endpoint, otherwise the one whose own kept endpoint is the cheapest to move.
    [[nodiscard]] runtime::LaneId admission_lane(const ContinuationHandle* source) const;
    [[nodiscard]] std::vector<float> causal_score(PreparedPrompt&& prompt,
                                                  std::uint32_t first_target);
    [[nodiscard]] std::optional<AdmissionCandidate>
    inspect_admission(const PreparedPrompt& prompt, const RequestBasePlan& base,
                      runtime::LaneId destination, const ContinuationHandle* source,
                      const SharedPrefixHandle* shared_source,
                      std::optional<runtime::CheckpointRef> checkpoint, bool retain_source);
    [[nodiscard]] std::unique_ptr<PressurePlanningSessionImpl>
    begin_pressure_planning(std::span<const AdmissionCandidate* const> candidates,
                            std::span<const runtime::PlanningCandidateId> candidate_ids,
                            std::span<const ContinuationHandle* const> private_owners,
                            std::span<const runtime::PlanningOwnerId> private_owner_ids,
                            std::span<const SharedPrefixHandle* const> shared_owners,
                            std::span<const runtime::PlanningOwnerId> shared_owner_ids);
    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const ContinuationHandle& owner,
                             runtime::CheckpointRef checkpoint) const;
    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const SharedPrefixHandle& owner) const;
    [[nodiscard]] ReleaseResult release_continuation(ContinuationHandle&& continuation) noexcept;
    [[nodiscard]] ReleaseResult release_shared_prefix(SharedPrefixHandle&& shared) noexcept;
    // What `admission` or `capture` still misses with its claims carried out.
    [[nodiscard]] AdmissionFit fit(const AdmissionCandidateImpl& admission) const;
    [[nodiscard]] AdmissionFit fit(const CapturePressureCandidateImpl& capture) const;
    // The sealed copy of `candidate`; Program binds it to the current revision.
    [[nodiscard]] std::optional<AdmissionCandidate>
    seal_identity(const AdmissionCandidate& candidate, runtime::FinalScheduleIntent intent);
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    start_resource_transaction(AdmissionCandidate&& admission, PreparedPrompt&& prompt,
                               runtime::CancellationFlagView cancellation);
    [[nodiscard]] ContextTransactionProgress
    progress_context_transaction(runtime::CancellationFlagView cancellation);
    void finalize_context_transaction() noexcept;
    [[nodiscard]] bool has_context_transaction() const noexcept;
    // The capture of a shared leading block: advance_prefill() offers the state at the block's end
    // when the admission's plan holds it; the common manager inspects the offer, plans what makes
    // room for it and reserves the transaction that progress_context_transaction() runs, or skips
    // it. The sequence reads on afterwards, on the block's pages.
    [[nodiscard]] CaptureAssessment inspect_capture(const CaptureOffer& offer,
                                                    const SharedPrefixHandle* exact_shared,
                                                    const SharedPrefixHandle* replacement,
                                                    bool permit_shared_publication) const;
    [[nodiscard]] bool shared_capture_matches(const CaptureOffer& offer,
                                              const SharedPrefixHandle& shared) const;
    [[nodiscard]] std::unique_ptr<PressurePlanningSessionImpl>
    begin_capture_pressure_planning(const CaptureAssessment& assessment,
                                    std::span<const ContinuationHandle* const> private_owners,
                                    std::span<const runtime::PlanningOwnerId> private_owner_ids,
                                    std::span<const SharedPrefixHandle* const> shared_owners,
                                    std::span<const runtime::PlanningOwnerId> shared_owner_ids);
    void skip_capture(CaptureOffer&& offer);
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_active_capture(CaptureOffer&& offer, const SharedPrefixHandle* replacement,
                           const CapturePressureCandidateImpl& plan,
                           runtime::ProgramResourceRevision revision,
                           runtime::CancellationFlagView cancellation);
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing,
                                                  runtime::TokenMaskProvider* masks);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing,
                                      runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending,
                                      std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation observation);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    // Catalogues the sequence, which keeps its KV pages and its state on the device, when the
    // request publishes a continuation.
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    // The lease of a running request, with the context cache: its pages grow one window at a time
    // before they are needed (extend_lane). When the pool has none left the Engine first releases
    // idle conversations for what the shortfall says and resumes the lease; a lease that still
    // cannot grow ends the answer after the tokens the settlement says, which its pages cover with
    // `forced_tokens` control tokens among them.
    [[nodiscard]] std::optional<DeviceKVLeaseShortfall>
    device_kv_lease_shortfall(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool resume_device_kv_lease(SequenceHandle sequence) noexcept;
    [[nodiscard]] std::optional<std::uint32_t>
    device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                      std::uint32_t forced_tokens) const noexcept;
    // The pages that come back when the owner alone is released, and those of each listed owner
    // that come back once all of them are.
    [[nodiscard]] DeviceKVPages
    retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept;
    [[nodiscard]] DeviceKVPages
    retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept;
    [[nodiscard]] std::vector<DeviceKVPages>
    releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                               std::span<const SharedPrefixHandle* const> shared) const;
    void fail_all_cleanup() noexcept;
    [[nodiscard]] bool isolated_request_feasible(const RequestBasePlan& base) const noexcept;

    [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
        return revision_;
    }

    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;

    [[nodiscard]] SpeculativeTotals speculative_totals() const noexcept {
        return speculative_totals_;
    }

    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    void reset_memory_peaks() noexcept;

    [[nodiscard]] const TpTransportStatus& tp_transport() const noexcept { return transport_; }

    [[nodiscard]] DeviceKVPages device_kv_available_pages() const noexcept;

private:
    using Clock = std::chrono::steady_clock;

    // The full pages of a leading block at the head of a sequence's pages, when it shares them:
    // with the block while it lives, and with every sequence that started from it. The pages are
    // the pool's again when the last of these is gone.
    struct BlockUse {
        std::uint64_t block = 0; // the block's generation; 0 = no shared page
        std::uint32_t pages = 0;
    };

    // The images of a prompt during its prefill: the session that encodes each one the prefill
    // reads once, on the items and patch rows it holds.
    struct VisionPrefill {
        std::vector<vision::Item> items;
        std::vector<std::shared_ptr<const vision::Payload>> payloads;
        std::unique_ptr<vision::PrefillSession> session;
    };

    struct Lane {
        bool occupied       = false;
        bool poisoned       = false; // a discarded round left execution state ahead of tokens
        std::uint64_t epoch = 0;
        std::vector<TokenId> tokens; // prompt, then every committed generated token
        std::uint32_t prompt_tokens = 0;
        std::uint32_t prefilled     = 0;
        std::uint32_t executed      = 0; // tokens[executed..) have not run through the forward
        std::uint32_t reused        = 0; // prompt tokens taken from a kept conversation
        PrefixReusePath path        = PrefixReusePath::Root;
        std::uint32_t anchor        = 0; // frontier of the prompt anchor's image; 0 = not saved
        // The state image the prompt anchor goes to, the lane's from admission (none: the request
        // publishes no continuation, or the other running requests hold every image).
        std::optional<std::uint32_t> anchor_image;
        PromptEnd end; // after the prompt's last token, once it has run
        runtime::RequestPlanSummary summary;
        ResolvedSamplingParameters sampling;
        GenerationTimings timings;
        SpeculativeStats speculative;
        DrafterChoice choice;           // --spec auto: a round or an ordinary step
        bool after_steps       = false; // --spec auto: the last decode step was an ordinary one
        std::uint32_t kv_pages = 0;     // pool pages the lane holds (with a pool)
        bool lease_short       = false; // the pool could not extend them as far as it should
        BlockUse block;                 // the shared pages among them
        std::uint32_t cut                = 0;     // AdmissionCandidateImpl::cut
        bool capture                     = false; // the block's end is still to be offered
        SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
        std::uint64_t offer              = 0; // the capture offer that stands; 0 = none
        Clock::time_point started;
        Clock::time_point first_token;
        std::vector<vision::Item> vision_items; // the prompt's images (their identity)
        // While the prompt's images before its end are prefilled: their encoding.
        std::unique_ptr<VisionPrefill> vision_prefill;
    };

    // A conversation kept on the device after its request finished, catalogued as one continuation
    // with an endpoint (every executed token) and the prompt anchor: the pool pages of its global
    // K/V, which both share, and a state image for each. The last one to finish in a lane keeps its
    // endpoint in the lane's own state (`lane`) until another conversation takes the lane, so
    // continuing it copies nothing; an endpoint image beside it is the first one to go
    // (take_image).
    struct Resident {
        std::uint64_t generation = 0;
        std::vector<TokenId> tokens;            // the executed ones
        std::vector<vision::Item> vision_items; // the images among them
        std::vector<std::int32_t> pages;
        std::uint32_t anchor = 0; // the prompt anchor's frontier; 0 = none
        PromptEnd end;            // at the checkpoint that ends the prompt, while it is kept
        std::optional<std::uint32_t> anchor_image, endpoint_image;
        std::optional<std::uint32_t> lane;
        BlockUse block;

        [[nodiscard]] std::uint32_t executed() const noexcept {
            return static_cast<std::uint32_t>(tokens.size());
        }

        [[nodiscard]] bool endpoint() const noexcept { return lane || endpoint_image; }

        [[nodiscard]] std::uint32_t images() const noexcept {
            return std::uint32_t(anchor_image.has_value()) +
                   std::uint32_t(endpoint_image.has_value());
        }
    };

    // A leading block (the system message and the tools, text alone) that conversations start with,
    // read once: the state at its end, catalogued as one shared prefix. Its full pages of global
    // K/V stay those of the lane that read them, used by both; the state image holds the rest: the
    // rings, the drafter's context and the K/V of the last page when the block ends inside it. A
    // request that starts from the block reads the same pages and restores the image, the last page
    // into one of its own, so nobody writes a shared page. Evicted, the block gives up its image
    // and its use of the pages. There are at most as many as leave an image to every lane.
    struct Block {
        std::uint64_t generation = 0;
        std::vector<TokenId> tokens;
        std::vector<std::int32_t> pages; // the full ones
        std::optional<std::uint32_t> image;

        [[nodiscard]] BlockUse use() const noexcept {
            return {.block = generation, .pages = std::uint32_t(pages.size())};
        }
    };

    struct OpenMaterialization {
        runtime::LaneId lane;
        AdmissionCandidateImpl admission;
        PreparedPrompt prompt;
        bool published = false;
    };

    struct OpenCapture {
        CapturePressureCandidateImpl plan;
        bool published = false;
    };

    // What is free once claims are carried out, counting what the pool and the images get back.
    struct Room {
        std::uint64_t pages  = 0;
        std::uint64_t images = 0;
        std::uint32_t moving = 0; // endpoints that need an image, since their lane is taken
        std::uint32_t blocks = 0; // left
    };

    // The licensed tokens of the round, row-major with `row_stride` columns per row: one for an
    // ordinary step, up to draft_tokens + 1 for a speculative round (`speculative` rows), whose
    // state holds `frontier` + row_counts[row] positions until the commit keeps fewer.
    struct Pending {
        std::uint64_t transaction = 0;
        std::uint32_t row_stride  = 1;
        std::array<TokenId, kMaximumEngineConcurrency * kMaxRoundWidth> tokens{};
        std::array<std::int32_t, kMaximumEngineConcurrency> row_counts{};
        std::array<bool, kMaximumEngineConcurrency> prefill{};
        std::array<bool, kMaximumEngineConcurrency> speculative{};
        std::array<std::uint32_t, kMaximumEngineConcurrency> frontier{};
    };

    // The most drafts of a round of one row (with --adaptive-draft those of the longer block), 0
    // without a drafter.
    [[nodiscard]] std::uint32_t most_drafts() const noexcept {
        const std::uint32_t drafts = execution_->draft_tokens();
        return drafts == 0 ? 0U : std::max(drafts, plan_.layout.adaptive_drafts);
    }

    // Whether lane `lane`'s next decode step is a speculative round, and how many drafts it
    // verifies within the budget and the context.
    [[nodiscard]] std::optional<std::uint32_t>
    speculative_extent(const Lane& lane, const runtime::RoundBudget& budget) const noexcept;

    [[nodiscard]] std::uint32_t pages_of(std::uint32_t positions) const noexcept;
    // The positions a request may write (prompt, output, a round's drafts), and those its pages
    // cover at admission: all of them, or with the context cache the prompt and one lease window,
    // so that a long output limit does not evict the kept conversations before it is used.
    [[nodiscard]] std::uint32_t request_positions(std::uint32_t prompt_tokens,
                                                  std::uint32_t output_tokens) const noexcept;
    [[nodiscard]] std::uint32_t
    admission_positions(const runtime::RequestPlanSummary& summary) const noexcept;
    // With the context cache, before a decode step: the positions the step may write; those the
    // lane's pages should reach, a further step and a page more, so that a pool with no page left
    // is known while the answer can still go on or end; and those an extension covers, one lease
    // window more. None is beyond the request's own positions.
    [[nodiscard]] std::uint32_t step_positions(const Lane& lane) const noexcept;
    [[nodiscard]] std::uint32_t secure_positions(const Lane& lane) const noexcept;
    [[nodiscard]] std::uint32_t extended_positions(const Lane& lane) const noexcept;
    // Extends the lane's pages when they end before its secure positions, as far as the pool has
    // pages, and notes whether they fall short of them.
    void extend_lane(Lane& lane);
    // The pages the next extensions of the running requests take: not an admission's.
    [[nodiscard]] std::uint64_t reserved_pages() const noexcept;
    // The images an admission may count on once no kept conversation holds any.
    [[nodiscard]] std::uint32_t obtainable_images() const noexcept;

    // A row of a decode step whose sequence has only its last token to execute; `extent`: the
    // drafts it verifies when the step is a round.
    struct StepRow {
        std::size_t row         = 0; // of the batch
        std::uint32_t index     = 0; // its lane
        Lane* lane              = nullptr;
        std::uint32_t remaining = 0; // the tokens it may still generate
        std::uint32_t extent    = 0;
    };

    // The rows among `rows` that take a round of drafts together, with their extents, removed from
    // it (none: every row takes an ordinary step). A row the drafter has no complete context of, or
    // whose answer ends, joins with the extent it can, 0 included, while another row drafts.
    [[nodiscard]] std::vector<StepRow> take_round(std::vector<StepRow>& rows);
    // One round, or one ordinary step, of the rows in one call.
    void draft_together(std::span<const StepRow> rows);
    void step_together(std::span<const StepRow> rows);
    // What batch row `row` got from a round of `extent` drafts, or from an ordinary step.
    void record_round(std::size_t row, Lane& lane, std::uint32_t extent,
                      std::span<const TokenId> licensed);
    void record_step(std::size_t row, Lane& lane, TokenId token, double seconds);

    // The batch of pending_'s tokens, whose rows fail where their constraint has no token left.
    [[nodiscard]] PendingBatch make_pending(std::span<const SequenceHandle> sequences,
                                            std::uint32_t row_stride,
                                            runtime::ExecutionTiming timing);

    // decode() of more than one row: one call over every row with one token to execute.
    [[nodiscard]] PendingBatch decode_rows(std::span<const SequenceHandle> sequences,
                                           std::span<const runtime::RoundBudget> budgets,
                                           Clock::time_point begin,
                                           runtime::ExecutionTiming* failed_timing);

    [[nodiscard]] Lane* lane_of(SequenceHandle sequence) noexcept;
    [[nodiscard]] const Lane* lane_of(SequenceHandle sequence) const noexcept;
    [[nodiscard]] SequenceHandle handle_of(std::uint32_t lane) const noexcept;
    void bump_revision() noexcept;
    void release_lane(Lane& lane) noexcept;
    // The admission's work: the prompt's suffix past the reused tokens, read up to `cut` first.
    [[nodiscard]] runtime::IdentityMaterializationAssessment
    assessment(const AdmissionCandidateImpl& admission) const;
    // The room beside the conversations and blocks that `claims` leave, for a request that takes
    // lane `lane` (none: a capture) and starts from the owner `source` (0: none), which stays out
    // of the count.
    [[nodiscard]] Room room(std::span<const ResidentClaim> claims,
                            std::optional<std::uint32_t> lane, std::uint64_t source) const;
    // The pages the pool gets back when the owners for which `leaves(generation)` holds go: theirs
    // alone, and a block's shared ones when nobody else uses them.
    template <class Leaves>
    [[nodiscard]] std::uint64_t freed_pages(Leaves&& leaves) const;
    // Whether a running request, a conversation or the block for which `leaves(generation)` does
    // not hold uses the shared pages of block `block`.
    template <class Leaves>
    [[nodiscard]] bool stays_used(std::uint64_t block, Leaves&& leaves) const;
    // Whether what `claims` name is still there.
    [[nodiscard]] bool claimable(std::span<const ResidentClaim> claims) const noexcept;
    // Reports `claims` of a request that takes lane `lane` (none: a capture), aligned, after
    // carrying them out with `commit`.
    void apply_claims(std::span<const ResidentClaim> claims, std::optional<std::uint32_t> lane,
                      bool commit, std::vector<MaterializationVictimResult>& victims,
                      std::vector<MaterializationSharedVictimResult>& shared_victims);
    [[nodiscard]] ActiveCaptureResult progress_capture(runtime::CancellationFlagView cancellation);
    [[nodiscard]] std::vector<PressurePlanningSessionImpl::Owner>
    pressure_owners(std::span<const ContinuationHandle* const> private_owners,
                    std::span<const runtime::PlanningOwnerId> private_owner_ids,
                    std::span<const SharedPrefixHandle* const> shared_owners,
                    std::span<const runtime::PlanningOwnerId> shared_owner_ids) const;
    [[nodiscard]] const Resident* resident_of(const ContinuationHandle& handle) const noexcept;
    [[nodiscard]] const Resident* resident_of(std::uint64_t generation) const noexcept;
    [[nodiscard]] Resident* resident_of(std::uint64_t generation) noexcept;
    // The kept conversation whose endpoint is still in the lane.
    [[nodiscard]] const Resident* resident_in(std::uint32_t lane) const noexcept;
    // The shared block of a handle or a generation; null when there is none any more.
    [[nodiscard]] const Block* block_of(const SharedPrefixHandle& handle) const noexcept;
    [[nodiscard]] const Block* block_of(std::uint64_t generation) const noexcept;
    // The lane whose leading block `offer` offers; null when it does not stand any more.
    [[nodiscard]] const Lane* lane_of(const CaptureOffer& offer) const noexcept;
    // The state after `tokens`, with the images of `items` among them.
    [[nodiscard]] CheckpointSummary checkpoint(std::span<const TokenId> tokens,
                                               const std::vector<vision::Item>& items,
                                               runtime::CheckpointKind kind,
                                               std::uint32_t ordinal) const;
    [[nodiscard]] ContinuationSummary resident_summary(const Resident& resident) const;
    // Returns the conversation's pages and images and forgets it.
    void drop_resident(std::uint64_t generation) noexcept;
    void drop_block(std::uint64_t generation) noexcept;
    void drop_owners() noexcept;
    // A free image, or the one of an endpoint that is also in a lane.
    [[nodiscard]] std::uint32_t take_image();
    void free_image(std::optional<std::uint32_t>& image) noexcept;
    [[nodiscard]] std::uint64_t service_work(const runtime::RequestPlanSummary& summary,
                                             std::uint32_t cut,
                                             const vision::PrefillVisionWork& vision) const;
    // The prompt's position where the prefill stops for a leading block worth sharing; 0: none.
    [[nodiscard]] std::uint32_t cut_of(const PreparedPrompt& prompt) const;
    // The blocks that leave an image to every lane.
    [[nodiscard]] std::uint32_t block_limit() const noexcept;

    SequencePlanImpl plan_;
    std::unique_ptr<ProgramExecution> execution_;
    std::vector<Lane> lanes_;
    std::optional<OpenMaterialization> transaction_;
    std::optional<OpenCapture> capture_;
    std::vector<Resident> residents_;
    std::vector<Block> blocks_;
    std::vector<std::uint32_t> free_images_; // state images nothing holds
    std::uint64_t next_generation_ = 1;      // of the conversations and the blocks
    std::uint64_t next_offer_      = 1;
    Pending pending_;
    runtime::RowConstraints constraints_; // of the current call's rows
    std::uint64_t next_transaction_ = 1;
    std::uint64_t next_epoch_       = 1;
    runtime::ProgramResourceRevision revision_{.value = 1};
    SpeculativeTotals speculative_totals_;
    TpTransportStatus transport_;
    // --spec auto: the decode steps' costs by context, per number of rows that step together (index
    // rows - 1), timed at startup and while it runs.
    std::array<StepCosts, speculative::kMaxRows> costs_;
};

} // namespace ninfer::models::glimmer::detail
