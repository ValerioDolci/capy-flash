#pragma once
#include "models/mistral5/execution/draft_shortlist.h"
#include "models/mistral5/execution/head_screen.h"
#include "models/mistral5/execution/vision.h"
#include "models/vision/prefill_plan.h"
#include "models/vision/prefill_session.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/program/m5_routed_expert_runtime.h"
#include "ninfer/ops/gated_delta_product.h"
#include "models/mistral5/program/internal.h"

#include "core/arena.h"
#include "core/elastic_arena.h"
#include "models/context/context_store.h"
#include "models/context/decode_graphs.h"
#include "models/mistral5/program/tp2/program_tp2.h"
#include "core/gdn_replay_records.h"
#include "core/draft_policy.h"
#include "core/series_drafter.h"
#include "core/suffix_drafter.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/sampling.h"
#include "core/decode_graph.h"
#include "models/mistral5/program/prompt_types.h"

#include "models/mistral5/program/planning/startup.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/validation_hooks.h"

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

namespace ninfer::models::mistral5::detail {

using execution::dimension;

// One device's arena of the elastic indexer keys of `layout` (storage/elastic_index.h); null
// without them.
[[nodiscard]] std::unique_ptr<ElasticArena> make_index_arena(const PersistentLayout& layout,
                                                             int device);

// The family's Program over the common context store: rank storage, decode graphs, execution, and
// the hooks through which the store runs them (models/context/context_store.h).
class ProgramImpl final : public ContextStore {
public:
    // `execution_in` and `peer_parameters_in` are null at tensor-parallel width 1. At width 2
    // `device` is execution_in->dev[0] and `peer_parameters_in` is Parameters(model, 1).
    ProgramImpl(const execution::ProgramParameters& parameters, const SequencePlanImpl& plan,
                DeviceContext& device, const StartupObserver& startup_observer,
                ExecutionContext* execution_in                         = nullptr,
                const execution::ProgramParameters* peer_parameters_in = nullptr);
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
    void start_media_prefill(RequestControl::Prefill& prefill) override;
    void trim_host_kv() override;
    // Active KV in RAM: the indexer keys' backing (storage/elastic_index.h).
    void size_elastic_kv(std::uint32_t text_tokens, std::uint32_t backend_tokens,
                         std::uint32_t output_tokens) override;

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
        return routed_experts.stats();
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

    const execution::ProgramParameters& parameters;
    // > 0: the arenas' width, prompt chunks up to prefill_chunk run on lent workspace.
    const std::uint32_t base_prefill_chunk;
    // MTP: the columns a round verifies when the draft policy does not choose them (mtp_graphs):
    // --draft-tokens + 1.
    const std::uint32_t mtp_base_width;
    // MTP: --round-columns (0 = off); a round of several rows past it verifies a narrower window.
    const std::uint32_t round_columns;
    const bool use_cuda_graph;
    const std::size_t kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    const WorkspacePlan workspace_plan;
    // Active KV in RAM: the Host K/V planes both ranks' DecoderStates share (null when off).
    std::shared_ptr<mistral5::DsaHostKv> host_kv;
    // The two-device (tp 2) runtime. The position matters: rank 1's storage and the mailbox are
    // declared before rank 0's storage and the graph families so that they are destroyed after
    // them.
public:
    // Tensor-parallel rank 1 (width 2 only). It holds rank 0's workspace layout and rank 0's
    // persistent layout (SequencePlanImpl::peer_persistent) on ExecutionContext::dev[1]; its KV
    // page pools, KV execution tables and StateImages are mirrors that rank 0's pools drive, so
    // rank 0's bookkeeping names both ranks' storage. Rank 1 reads the Text and MTP KV, the
    // GDP/hidden StateImages, its ReplaySSM records, the prefill hidden and KV rows, and the
    // ordinary or MTP decode frame. Declared before rank 0's storage so it is destroyed after it:
    // rank 0's execution tables hold rank 1's row leases until they are destroyed, and rank 0's
    // graphs hold rank 1 nodes and events.
    struct PeerRuntime {
        PeerRuntime(DeviceContext& device, const SequencePlanImpl& plan,
                    std::shared_ptr<mistral5::DsaHostKv> host_kv);

        [[nodiscard]] static const PersistentLayout& layout(const SequencePlanImpl& plan);

        DeviceContext& device;
        std::unique_ptr<ElasticArena> index_arena; // as ProgramImpl::index_arena
        DeviceArena persistent;
        DeviceArena workspace_storage;
        WorkspaceArena work;
        std::unique_ptr<execution::RoutedLane> routed_lane;
        std::unique_ptr<mistral5::DecoderState> decoder;
        std::unique_ptr<mistral5::StateImageDevicePool> state_images;
        std::optional<GdnReplayRecords> replay_records;
        std::optional<ops::GdpReplayFoldPlan> replay_fold;
        // As ProgramImpl::replay_records_at / replay_fold_at, rank 1's.
        std::array<std::optional<GdnReplayRecords>, mistral5::kReplayWidths> replay_records_at;
        std::array<std::optional<ops::GdpReplayFoldPlan>, mistral5::kReplayWidths> replay_fold_at;
        mistral5::RoundState io;
        Tensor prefill_hidden;
        // Causal scoring only: rank 1's copy of the staged hidden columns, the input of its half
        // of the vocabulary-split output head.
        Tensor score_hidden;
        // Views rank 1's ordinary decode frame; empty under a speculative backend.
        execution::OrdinaryPeerFrame ordinary;
    };

    ExecutionContext* execution_context                 = nullptr;
    const execution::ProgramParameters* peer_parameters = nullptr;
    std::unique_ptr<PeerRuntime> peer;
    // Vision: the streaming tower's encoder (on the vision rank's device, made at the first image)
    // and the largest handoff an item took.
    std::unique_ptr<execution::VisionEncoder> vision_encoder;
    std::size_t vision_handoff_peak_bytes = 0;
    // Host tier at tp 2: rank 1's half of every context transfer runs on its transfer stream.
    // peer_transfer_order_ orders each one after rank 1's compute stream (the mirrored pools
    // record and wait it).
    std::optional<CudaCompletionEvent> peer_transfer_order_;
    // The captured all-reduces' pinned-host transport (tp 2 with CUDA Graphs, unless disabled),
    // attached to peer_events. Declared before peer_events, which points to it, and before the
    // graph families, whose kernels address its slab: both are destroyed first.
    std::optional<ops::PeerMailbox> peer_mailbox;
    // The eager all-reduces' pinned-host transport (prefill chunks), attached to peer_events
    // without P2P. Declared before peer_events, which points to it.
    std::optional<ops::HostExchange> host_exchange;
    // The split-phase sums' direct-copy lanes, attached to peer_events with peer
    // access and no HostExchange. Declared before peer_events, which points to it.
    std::optional<ops::PeerLanes> peer_lanes;
    std::optional<ops::PeerEvents> peer_events;
    std::optional<DecodeGraphPeerBridge> graph_bridge;
    std::optional<execution::TpExecution> tp_execution;
    // Filled at construction: which transport the captured all-reduces ended up with.
    TpTransportStatus tp_transport_status;

    // Exchanges one probe payload through peer_mailbox inside a two-device graph before any
    // decode graph is captured. A hang (WSL2's GPU virtualization is the known case) or a slow
    // round trip drops the mailbox: peer_events falls back to the staged copies for good.
    void probe_peer_mailbox();

    // Called by prepare_graphs() after a mailbox exchange timed out in a graph's first launch (and
    // by recover_peer_transport() after one timed out while serving), with both devices idle:
    // discards every captured graph and steps the transport down once, from the mailbox everywhere
    // to the mailbox with the MTP draft phase on the staged copies (MTP only), then to the staged
    // copies everywhere. `when` completes the recorded reason ("an exchange timed out <when>").
    // Returns false when nothing is left to step down to. The replacement mailbox is fresh: the
    // hung one's words have diverged.
    bool degrade_peer_mailbox(std::string_view when);

    [[nodiscard]] bool tensor_parallel() const noexcept { return peer != nullptr; }

    [[nodiscard]] const execution::TpExecution* tp_binding() const noexcept {
        return tp_execution ? &*tp_execution : nullptr;
    }

    [[nodiscard]] const DecodeGraphPeerBridge* graph_peer_bridge() const noexcept {
        return graph_bridge ? &*graph_bridge : nullptr;
    }

    // A prefill call's copy of tp_execution naming `sequence`'s rank-1 MTP KV row; empty at
    // width 1.
    [[nodiscard]] std::optional<execution::TpExecution>
    prefill_tp_binding(const SequenceState& sequence) const;

    // MemorySummary::cuda_graph_observed_bytes, measured once by prepare_graphs().
    std::array<std::size_t, 2> graph_observed_bytes{};

    // Elastic indexer keys (storage/elastic_index.h): the indexer and staging planes, apart from
    // the persistent storage; null when they are part of it.
    std::unique_ptr<ElasticArena> index_arena;
    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    // The routed stream R of the Text forward and its arena (null: the serial order).
    std::unique_ptr<execution::RoutedLane> routed_lane;
    std::unique_ptr<mistral5::DecoderState> decoder;
    // The store indexes the pools of `decoder` and `state_images`: closed before they go away.
    StoreScope store_scope{*this};
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdpReplayFoldPlan> replay_fold;
    // The records and their fold at every width a round may verify (index = verified columns): an
    // MTP round mtp_drafts + 1, a prompt-lookup round wider.
    std::array<std::optional<GdnReplayRecords>, mistral5::kReplayWidths> replay_records_at;
    std::array<std::optional<ops::GdpReplayFoldPlan>, mistral5::kReplayWidths> replay_fold_at;
    mistral5::RoundState io;
    Tensor prefill_hidden;
    std::optional<Tensor> score_hidden;
    Tensor sampling_config;
    Tensor token_counts;

    DecodeGraphFamily ordinary_graphs;
    DecodeGraphFamily mtp_graphs;
    // The draft policy: MTP rounds verify mtp_base_width columns
    // (mtp_graphs); a one-row round may verify another window of `lookup_widths` columns (bit w),
    // each with its own one-row graphs: a prompt lookup window (--prompt-lookup; Strata's suffix
    // drafter) or, with --adaptive-draft, the MTP's own drafts cut to the window their stated
    // probabilities favour.
    bool lookup_enabled         = false;
    bool adaptive_enabled       = false;
    std::uint64_t lookup_widths = 0;
    // The drafts a round makes for the next one. mtp_graphs draft mtp_low_drafts (--draft-tokens;
    // mtp_drafts without the adaptive window), the narrow windows of --round-columns
    // (mtp_low_graphs) what they verify, the policy's other windows (mtp_wide_graphs) mtp_drafts,
    // past the MTP's widest window mtp_low_drafts (wide_window_drafts).
    // With the adaptive window a one-row round drafts mtp_drafts after a round that kept every
    // draft it verified (the window widens after windows whose drafts were all kept), or when its
    // own window is wider than the base one.
    std::uint32_t mtp_low_drafts = 0;
    std::array<DecodeGraphFamily, mistral5::kMtpDecodeMaximumWidth + 1> mtp_low_graphs;
    bool adaptive_draft_more = false;
    std::optional<::ninfer::spec::DraftPolicy> lookup_policy;
    // One suffix drafter per lane over its ledger, and the lane epoch it was built for (a new
    // request in the lane starts it again).
    std::array<std::unique_ptr<::ninfer::spec::SuffixDrafter>, kMaximumConcurrency> lookup_drafters;
    std::array<std::uint64_t, kMaximumConcurrency> lookup_epochs{};
    // Beside it the drafter of rows that count on, over the end of the same ledger.
    std::array<std::unique_ptr<::ninfer::spec::SeriesDrafter>, kMaximumConcurrency> series_drafters;
    std::array<DecodeGraphFamily, mistral5::kMtpDecodeMaximumWidth + 1> mtp_wide_graphs;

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
        std::array<float, mistral5::kMtpDecodeMaximumDrafts> chance{};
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
    mistral5::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    mistral5::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    mistral5::MtpDecodeIngress* mtp_host_ingress = nullptr;
    mistral5::MtpDecodeEgress* mtp_host_egress   = nullptr;

    std::size_t workspace_logical_peak_bytes = 0;

    // Rank 1's commit work (fold) joined into rank 0's stream when the commit does not wait.
    std::optional<CudaCompletionEvent> peer_commit_event;
    // Validation and diagnostic hooks of the rounds (null when none is set).
    std::unique_ptr<ValidationHooks> validation;
    // The output head and its screen (RoundState::head_screen), but for causal scoring.
    std::unique_ptr<execution::HeadScreen> head_screen;
    // MTP: the draft shortlist head (RoundState::draft_shortlist), when planned.
    std::unique_ptr<execution::DraftShortlist> draft_shortlist;
    // The routed experts of every rank (execution/m5_experts.h).
    M5RoutedExpertRuntime routed_experts;

    // Runs `body`, an execution outside the decode rounds and prefill chunks (the MTP bridge), as
    // one expert window: observed and awaited after it, abandoned once the devices are idle when
    // it fails.
    template <class Body>
    void in_expert_window(Body&& body) {
        std::optional<execution::ExpertWindow> window;
        routed_experts.open_window(window, *this, execution::M5Window::Prompt);
        try {
            body();
            window->observe();
            synchronize_devices();
            window->end();
        } catch (...) {
            try {
                synchronize_devices();
            } catch (...) {}
            window.reset();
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
    // Before a decode round launches: whether these rows need every logit (HeadScreen::set_every).
    // Penalties and masks can move a choice past the unadjusted leading rows, and validation reads
    // the whole column.
    void require_logits(std::span<const ops::SamplingConfig> rows);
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

    // The widest prompt chunk this Program can run now: the widest the offload backend lends a
    // workspace for, or the base chunk when it lends none.
    [[nodiscard]] std::uint32_t widest_prefill_chunk() const noexcept;

    // Whether a prefill call now runs a pass of chunks on that workspace.
    [[nodiscard]] bool prefills_in_passes() const noexcept {
        return base_prefill_chunk > 0 && widest_prefill_chunk() > base_prefill_chunk;
    }

    // The MTP KV under MTP, null without it.
    [[nodiscard]] mistral5::PagedKVCache* backend_kv_cache() noexcept {
        return speculative_backend == SpeculativeBackend::Mtp ? decoder->mtp_cache() : nullptr;
    }

    [[nodiscard]] mistral5::PagedKVCacheView text_kv_view(const SequenceState& sequence) const;
    [[nodiscard]] mistral5::PagedKVCacheView mtp_kv_view(const SequenceState& sequence) const;

    // The two-device (tp 2) helpers; definitions in program/tp2/program_impl_tp2.cpp and the other
    // program/tp2 sources.
private:
    // Constructor steps at tensor-parallel width 2: the width checks and rank 1's runtime, events
    // and mailbox (before rank 0's storage is carved), then rank 1's TpExecution binding (after
    // rank 0's round state exists).
    void construct_tensor_parallel(const SequencePlanImpl& plan, ExecutionContext* execution_in,
                                   const execution::ProgramParameters* peer_parameters_in);
    // Last, once the routed experts have chosen the prompt's chunks: the eager all-reduces'
    // HostExchange, where the pair needs one.
    void construct_host_exchange(const SequencePlanImpl& plan);
    void bind_tensor_parallel_execution();
    // Rank 1's copy of an I32 control scalar, uploaded on rank 1's stream.
    void set_peer_i32(Tensor& tensor, std::int32_t value);
    void attach_tensor_parallel_mirrors();
    // Tensor-parallel causal scoring: the complete [V,C] logits of rank 0's staged hidden
    // columns [H,C] through the vocabulary-split output head, gathered on rank 0.
    void project_score_tile_split(const Tensor& hidden, const Tensor& logits);

    // True when rank 1 keeps its own copy of every retained target hidden: at tensor-parallel
    // width 2 under MTP, whose bridge reads it on both ranks.
    [[nodiscard]] bool peer_retains_hidden() const noexcept {
        return peer != nullptr && speculative_backend == SpeculativeBackend::Mtp;
    }

    // Rank 1's copy of `sequence.tail_hidden` (peer_retains_hidden() only).
    [[nodiscard]] Tensor peer_tail_hidden(const SequenceState& sequence) const;
};

} // namespace ninfer::models::mistral5::detail
