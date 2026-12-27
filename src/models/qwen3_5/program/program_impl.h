#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "models/context/context_store.h"
#include "models/context/decode_graphs.h"
#include "core/elastic_arena.h"
#include "models/qwen3_5/program/tp2/program_tp2.h"
#include "models/qwen3_5/execution/tp2/gdn_gating_overlap.h"
#include "core/gdn_replay_records.h"
#include "core/draft_policy.h"
#include "core/suffix_drafter.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "core/decode_graph.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/program/storage/qwen4_elastic.h"
#include "models/qwen3_5/program/qwen4_ple_runtime.h"
#include "models/qwen3_5/program/qwen4_routed_expert_runtime.h"
#include "models/context/planning/prompt_steps.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/qwen4_draft_head.h"
#include "models/qwen3_5/execution/qwen4_experts.h"
#include "models/qwen3_5/execution/forward_runtime.h"
#include "models/qwen3_5/execution/qwen4_tfdump.h"
#include "models/qwen3_5/program/validation_hooks.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <array>
#include <functional>
#include <string>
#include <string_view>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::models::qwen3_5::detail {

using execution::dimension;

// One rank's elastic arena over the elastic bytes of `layout`; null without elastic KV.
[[nodiscard]] std::unique_ptr<ElasticArena>
make_elastic_arena(const SequencePlanImpl& plan, const PersistentLayout& layout, int device);

// The family's Program over the common context store: rank storage, decode graphs, execution, and
// the hooks through which the store runs them (models/context/context_store.h).
class ProgramImpl final : public ContextStore {
public:
    // `execution_in` and `peer_parameters_in` are null at tensor-parallel width 1. At width 2
    // `device` is execution_in->dev[0] and `peer_parameters_in` is Parameters(model, 1).
    ProgramImpl(const execution::Parameters& parameters, const SequencePlanImpl& plan,
                DeviceContext& device, const StartupObserver& startup_observer,
                ExecutionContext* execution_in                  = nullptr,
                const execution::Parameters* peer_parameters_in = nullptr);
    ~ProgramImpl() noexcept override;

    // The hooks of the context store.
    void reset_prefill_controls() override;
    void install_request(SequenceState& sequence, RequestControl& request,
                         const AdmissionCandidateImpl& plan) override;
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill_raw(std::uint32_t lane, runtime::ExecutionTiming* failed_timing) override;
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_raw(std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
               runtime::ExecutionTiming* failed_timing) override;
    [[nodiscard]] runtime::ExecutionTiming resolve_pending_raw(
        std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
        std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled,
        std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
        runtime::ExecutionTiming* failed_timing) override;
    void synchronize_devices() const override;
    void publish_kv_rows(const SequenceState& sequence) override;
    void validate_prompt(const PreparedPromptData& prompt) const override;
    [[nodiscard]] std::shared_ptr<const MediaControl>
    plan_media(const PreparedPromptData& prompt) const override;
    void start_media_prefill(RequestControl::Prefill& prefill) override;

    [[nodiscard]] bool elastic_kv() const noexcept override {
        return qwen4_routed.elastic != nullptr;
    }

    [[nodiscard]] std::int32_t elastic_expert_columns() const noexcept override {
        return qwen4_routed.elastic->stats().columns;
    }

    void size_elastic_kv(std::uint32_t text_tokens, std::uint32_t backend_tokens,
                         std::uint32_t output_tokens) override;
    void shrink_elastic_kv() override;

    // The Program calls the family answers.
    [[nodiscard]] std::vector<float> causal_score(PreparedPromptData&& prompt,
                                                  std::uint32_t first_target) override;
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing) override;
    [[nodiscard]] bool sampling_bypass_hooks() const noexcept override;

    [[nodiscard]] ninfer::ExpertCacheRuntimeStats expert_cache_stats() const noexcept override {
        return qwen4_routed.stats();
    }

    [[nodiscard]] MemorySummary memory_summary() const noexcept override;
    void reset_memory_peaks() noexcept override;

    [[nodiscard]] const TpTransportStatus& tp_transport() const noexcept override {
        return tp_transport_status;
    }

    [[nodiscard]] bool peer_exchange_timed_out() const noexcept override {
        return peer_mailbox && peer_mailbox->hang_reported();
    }

    // Steps the transport down after an exchange timed out while serving and captures the graphs
    // again, as at startup. Requires an empty Program.
    std::string recover_peer_transport() override;

    friend class ValidationHooks;
    friend class Qwen4PleRuntime;

    const execution::Parameters& parameters;
    // Merged-token ceiling of all media of one prompt, capped at `capacity`.
    const std::uint32_t prompt_vision_tokens;
    // Qwen4Exp prompt chunks of more than this many columns run on lent workspace and
    // prefill_hidden holds this many columns (0 = off: prefill_hidden holds prefill_chunk).
    const std::uint32_t qwen4_prompt_base_chunk;
    // MTP: the columns a round verifies when the draft policy does not choose them (mtp_graphs):
    // --draft-tokens + 1.
    const std::uint32_t mtp_base_width;
    // MTP: --round-columns (0 = off); a round of several rows past it verifies a narrower window.
    const std::uint32_t round_columns;
    const ProposalHead proposal_head;
    const bool vision_enabled;
    // The tensor-parallel rank that holds the Vision tower and encodes; 0 at width 1.
    const int vision_rank;
    const bool use_cuda_graph;
    const std::size_t kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    const WorkspacePlan workspace_plan;
#include "models/qwen3_5/program/tp2/program_impl_public.inc"

    // Elastic KV (plan.inputs.elastic_kv): the KV page planes and the expert slot pools, in their
    // own VMM arena (PersistentLayout::elastic_bytes) whose KV pages and elastic expert columns are
    // backed on demand (Qwen4ElasticVram); everything else stays in `persistent`.
    std::unique_ptr<ElasticArena> elastic_arena;
    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    std::unique_ptr<qwen3_5::DecoderState> decoder;
    // The store indexes the pools of `decoder` and `state_images`: closed before they go away.
    StoreScope store_scope{*this};
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdnReplayFoldPlan> replay_fold;
    // The records and their fold at every width a round may verify (index = verified columns): an
    // MTP round mtp_drafts + 1, a prompt-lookup round wider; a DFlash2 round its drafts + 1.
    std::array<std::optional<GdnReplayRecords>, qwen3_5::kReplayWidths> replay_records_at;
    std::array<std::optional<ops::GdnReplayFoldPlan>, qwen3_5::kReplayWidths> replay_fold_at;
    std::optional<DFlashPersistentState> dflash;
    qwen3_5::RoundState io;
    Tensor prefill_hidden;
    std::optional<Tensor> score_hidden;
    Tensor sampling_config;
    Tensor token_counts;

    DecodeGraphFamily ordinary_graphs;
    DecodeGraphFamily mtp_graphs;
    DecodeGraphFamily dflash_graphs;
    // DFlash2 adaptive draft window (--adaptive-draft N): draft_window is N, every batch size runs
    // dflash_base_drafts (--draft-tokens) in dflash_graphs, and a one-row round drafts and verifies
    // the drafts of `dflash_sizes` (bit k) in dflash_wide_graphs[k], k chosen by the draft policy
    // from the acceptance of the row's recent rounds. dflash_round_drafts: the drafts of the last
    // launched round (its commit folds and selects at that width); representative_dflash_drafts:
    // the drafts a capture's representative lays out (0 = dflash_base_drafts).
    std::uint32_t dflash_base_drafts = 0;
    unsigned dflash_sizes            = 0;
    std::array<DecodeGraphFamily, qwen3_5::kDFlashDecodeMaximumDrafts + 1> dflash_wide_graphs;
    std::uint32_t dflash_round_drafts          = 0;
    std::uint32_t representative_dflash_drafts = 0;

    // The last one-row DFlash2 round's outcome, given to the policy when the next round starts.
    struct DFlashObservation {
        bool pending       = false;
        int t              = 0;
        int accepted       = 0;
        std::uint32_t lane = 0;
        std::chrono::steady_clock::time_point started{};
        double round_seconds = 0.0;
    } dflash_observation;

    // The draft policy: MTP rounds verify mtp_base_width columns
    // (mtp_graphs); a one-row round may verify another window of `lookup_widths` columns (bit w),
    // each with its own one-row graphs: a prompt lookup window (--prompt-lookup; Strata's suffix
    // drafter) or, with --adaptive-draft, the MTP's own drafts cut to the window their stated
    // probabilities favour.
    bool lookup_enabled    = false;
    bool adaptive_enabled  = false;
    unsigned lookup_widths = 0;
    // The drafts a round makes for the next one. mtp_graphs draft mtp_low_drafts (--draft-tokens;
    // mtp_drafts without the adaptive window), the narrow windows of --round-columns
    // (mtp_low_graphs) what they verify, the policy's other windows (mtp_wide_graphs) mtp_drafts.
    // With the adaptive window a one-row round drafts mtp_drafts after a round that kept every
    // draft it verified (the window widens after windows whose drafts were all kept), or when its
    // own window is wider than the base one.
    std::uint32_t mtp_low_drafts = 0;
    std::array<DecodeGraphFamily, qwen3_5::kMtpDecodeMaximumWidth + 1> mtp_low_graphs;
    bool adaptive_draft_more = false;
    std::optional<::ninfer::spec::DraftPolicy> lookup_policy;
    // One suffix drafter per lane over its ledger, and the lane epoch it was built for (a new
    // request in the lane starts it again).
    std::array<std::unique_ptr<::ninfer::spec::SuffixDrafter>, kMaximumConcurrency> lookup_drafters;
    std::array<std::uint64_t, kMaximumConcurrency> lookup_epochs{};
    std::array<DecodeGraphFamily, qwen3_5::kMtpDecodeMaximumWidth + 1> mtp_wide_graphs;

    // A one-row round's outcome, given to the policy when the next round starts: its time then
    // covers verify, draft and its own commit (the replay fold runs at the next round's start),
    // as Strata times a round.
    struct LookupObservation {
        bool pending = false;
        bool lookup  = false;
        int t        = 0;
        int accepted = 0;
        int match    = 0;
        // Adaptive window: the stated probabilities of the verified drafts (t - 1 of them).
        bool chances = false;
        std::array<float, qwen3_5::kMtpDecodeMaximumDrafts> chance{};
        std::uint32_t lane  = 0;
        std::uint64_t epoch = 0; // the lane's request (lane_epochs) the round belonged to
        std::chrono::steady_clock::time_point started{};
        double round_seconds = 0.0; // launch to completion, when the next round is not this lane's
        bool more            = false; // adaptive window: the round drafted the more drafts
        int avail            = 0;     // the drafts it chose its window from
    } lookup_observation;

    // The verified columns of the last launched MTP round (its commit reads them).
    std::uint32_t mtp_round_width = 0;
    // Whether that round's drafts carry their log-probabilities (adaptive window).
    bool mtp_round_logprobs = false;
    // The columns the graph representative of an MTP capture lays out (0 = mtp_base_width).
    std::uint32_t representative_mtp_width = 0;

    std::optional<PinnedHostBuffer> round_host;
    std::optional<PinnedHostBuffer> score_logprobs_host;
    TokenId* host_tokens = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    qwen3_5::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    qwen3_5::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    qwen3_5::MtpDecodeIngress* mtp_host_ingress = nullptr;
    qwen3_5::MtpDecodeEgress* mtp_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> dflash_host;
    qwen3_5::DFlashDecodeIngress* dflash_host_ingress          = nullptr;
    qwen3_5::DFlashDecodeEgress* dflash_host_egress            = nullptr;
    qwen3_5::DFlashPrefillIngress* dflash_prefill_host_ingress = nullptr;

    std::size_t workspace_logical_peak_bytes = 0;
    std::size_t vision_handoff_peak_bytes    = 0;

    // Qwen4Exp (one device or tp 2): routed experts, PLE (n-gram gather and its pinned staging),
    // the validation dump, and the runtime record every Qwen4Exp TextContext reads.
    Qwen4RoutedExpertRuntime qwen4_routed;
    // PLE: n-gram gather, staging, deferred decode rows (empty without PLE).
    Qwen4PleRuntime qwen4_ple;
    // tp 2: rank 1's enqueued work as rank 0's stream last joined it (join_peer_stream).
    std::optional<CudaCompletionEvent> peer_stream_event;
    // Validation and diagnostic hooks of the rounds (null when none is set).
    std::unique_ptr<ValidationHooks> validation;
    std::optional<execution::ForwardRuntime> forward_runtime_record;
    // The draft shortlist proposal head (ForwardRuntime::draft_head of rank 0), when planned.
    std::optional<execution::Qwen4DraftHead> qwen4_draft_head;
    // tp 2: rank 1's runtime record (TpExecution::qwen4).
    std::optional<execution::ForwardRuntime> qwen4_peer_runtime_record;

    [[nodiscard]] const execution::ForwardRuntime* forward_runtime() const noexcept {
        return forward_runtime_record ? &*forward_runtime_record : nullptr;
    }

    void construct_qwen4(const SequencePlanImpl& plan, DeviceSpan backing);

    // Runs `body` (an execution outside the decode rounds and prefill chunks, e.g. the MTP
    // prefix-reuse bridge) as one prompt window when Qwen4Exp experts are bound: begin, body,
    // observe, device synchronization, end. Without them `body` runs as is.
    template <class Body>
    void in_qwen4_window(Body&& body) {
        if (!qwen4_routed.experts) {
            body();
            return;
        }
        qwen4_routed.begin_window(*this, execution::Qwen4Window::Prompt);
        try {
            body();
            qwen4_routed.observe_window(*this);
            synchronize_devices();
            qwen4_routed.end_window(*this);
        } catch (...) {
            try {
                synchronize_devices();
            } catch (...) {}
            qwen4_routed.abandon_window(*this);
            throw;
        }
    }

private:
    [[nodiscard]] runtime::ExecutionTiming
    resolve_prefill_raw(std::uint32_t lane, bool terminal, runtime::ExecutionTiming* failed_timing);
    void prepare_graphs();
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config, std::uint32_t accepted_length_steps,
                          std::uint32_t output_tokens);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    // Retains column `column` of the final-normed prefill chunk as `sequence`'s target tail
    // hidden. At tensor-parallel width 2 under MTP, rank 1 retains the same column of its own
    // chunk in the same StateImage slot of its mirror pool.
    void copy_tail(SequenceState& sequence, std::int32_t column);
    void copy_round_token();
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill(SequenceState& sequence, RequestControl& request,
                    runtime::ExecutionTiming* failed_timing);
    void enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                       std::span<const std::uint32_t> starts,
                                       std::span<const std::uint32_t> counts);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    void mark_workspace_usage(std::size_t phase_bytes) noexcept;
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_ordinary_batch(std::span<const std::uint32_t> lanes,
                          std::span<const runtime::RoundBudget> budgets,
                          runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets,
                     runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_dflash_batch(std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed_timing);

    // The tokens of the next prefill step, `segment` tokens before the next capture frontier or
    // the end of the prompt (context::prompt_step_tokens): equal widths for routed experts
    // while their cache lends a whole chunk.
    [[nodiscard]] std::uint32_t prompt_step_tokens(std::uint32_t segment) const noexcept {
        const bool equal_widths =
            qwen4_routed.experts != nullptr && qwen4_routed.experts->prompt_chunk_columns() >=
                                                   static_cast<std::int64_t>(prefill_chunk);
        return context::prompt_step_tokens(segment, prefill_chunk, equal_widths);
    }

    // The MTP KV under MTP, null without it.
    [[nodiscard]] qwen3_5::PagedKVCache* backend_kv_cache() noexcept {
        return speculative_backend == SpeculativeBackend::Mtp ? decoder->mtp_cache() : nullptr;
    }

    [[nodiscard]] qwen3_5::PagedKVCacheView text_kv_view(const SequenceState& sequence) const;
    [[nodiscard]] qwen3_5::PagedKVCacheView mtp_kv_view(const SequenceState& sequence) const;

    // The StateImage slots of the lane's next execution (a prompt call or a decode round), which
    // appends its QSA index records to the destination's rings: a pending Fork's are carried there
    // first.
    [[nodiscard]] StateImageSelectors execution_state_slots(SequenceState& sequence);

    // tp 2: rank 0's stream follows everything enqueued on rank 1's. A decode round is one graph
    // launched on rank 0's stream, so it follows rank 1's own stream only through this.
    void join_peer_stream();

#include "models/qwen3_5/program/tp2/program_impl_private.inc"
};

} // namespace ninfer::models::qwen3_5::detail
