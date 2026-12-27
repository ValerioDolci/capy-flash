#pragma once
#include "models/mistral5/vision_config.h"
#include "models/vision/prefill_session.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/internal.h"

#include "core/dtype.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/mistral5/state/decoder_state.h"
#include "models/mistral5/program/round_buffers.h"
#include "models/context/storage/state_image.h"
#include "models/load_options.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::detail {

using TensorLayout                              = TensorRegion;
inline constexpr std::uint32_t kCausalScoreTile = 1024;

struct PersistentLayout {
    mistral5::DecoderStateLayout decoder;
    mistral5::StateImageDeviceLayout state_images;
    std::optional<GdnReplayRecordLayout> replay_records;
    mistral5::RoundStateLayout round;
    TensorLayout prefill_hidden;
    std::optional<TensorLayout> score_hidden;
    std::optional<TensorLayout> token_counts;
    std::optional<TensorLayout> sampling_config;
    std::optional<TensorLayout> grammar_masks;
    // EngineOptions::masked_scripts: the allowed-token words every sampled row reads.
    std::optional<TensorLayout> script_mask;
    std::size_t bytes            = 0;
    std::size_t kv_payload_bytes = 0;
    // Elastic indexer keys: the layout of the index arena (storage/elastic_index.h); 0 = the
    // indexer planes are part of `bytes`.
    std::size_t index_bytes = 0;
};

// The transient workspace of each phase on one rank: `capacity` is the arena of the rank's stream
// (M), `routed_capacity` the arena of its routed stream (R, execution::RoutedStream). Both ranks
// allocate the larger rank's figure of each.
struct WorkspacePlan {
    std::size_t text_prefill     = 0;
    std::size_t ordinary_round   = 0;
    std::size_t mtp_prefill      = 0;
    std::size_t mtp_round        = 0;
    std::size_t causal_score     = 0;
    std::size_t general_capacity = 0;
    std::size_t capacity         = 0;
    std::size_t routed_capacity  = 0;
    // Prompt chunks wider than the arenas, on workspace the offload backend lends.
    execution::PromptWorkspacePlan prompt;
    // With Vision: the encoding rank's plan (the tower's encode overlays the general prefix, the
    // item's handoff follows it) and at tp 2 the other rank's (the handoff only).
    std::optional<vision::WorkspacePlan> vision;
    std::optional<vision::WorkspacePlan> vision_receiver;
    std::size_t receiver_capacity = 0;

    [[nodiscard]] const vision::WorkspacePlan* rank_vision(int rank,
                                                           int vision_rank) const noexcept {
        if (vision_receiver && rank != vision_rank) { return &*vision_receiver; }
        return vision ? &*vision : nullptr;
    }

    [[nodiscard]] std::size_t rank_capacity(int rank, int vision_rank) const noexcept {
        return vision_receiver && rank != vision_rank ? receiver_capacity : capacity;
    }
};

struct SequencePlanningInputs {
    const execution::ProgramParameters* parameters = nullptr;
    // Rank 1's Parameters at tp 2 (null at tp 1).
    const execution::ProgramParameters* peer_parameters = nullptr;
    std::uint32_t capacity                              = 0;
    std::uint32_t max_concurrency                       = 1;
    std::uint32_t prefill_chunk                         = 0;
    std::uint32_t kv_lease_window_tokens = 0; // 0: whole max_tokens reserved at admission
    // The widest verified window past its anchor (every round buffer is sized for it).
    std::uint32_t draft_window = 0;
    // MTP: the drafts the MTP layer proposes each round (0 = draft_window). Below draft_window
    // only with prompt lookup or the adaptive window, whose windows may be wider.
    std::uint32_t mtp_drafts = 0;
    // MTP: the drafts a round verifies when the draft policy does not choose its window (several
    // rows, validation, the first round after a prompt); 0 = mtp_drafts.
    std::uint32_t mtp_base_drafts = 0;
    // MTP: --round-columns (0 = off), the narrower windows of rounds of several rows.
    std::uint32_t round_columns = 0;
    // MTP: prompt lookup windows, and the adaptive window from the drafts' stated probabilities.
    bool prompt_lookup   = false;
    bool adaptive_window = false;
    // MTP: --head-screen, the 2-bit screen of the output head for the verifications.
    bool head_screen                       = false;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage              = KvCacheStorage::BFloat16;
    models::LoadOptions features;
    bool use_cuda_graph = true;
    bool causal_scoring = false;
    // EngineOptions::masked_scripts is not empty: plan the script mask
    // (Program::install_script_mask).
    bool script_mask = false;
    int device       = 0;
    // Tensor-parallel width. At 2 the GDP state, the StateImages and the replay records are one
    // rank's (half of the GDP heads); the KV pools are replicated, and both
    // ranks allocate the same layout.
    int tp = 1;
    // At tp 2 with CUDA Graphs: captured all-reduces use the PeerMailbox transport.
    bool tp_mailbox = true;
    ContextCacheOptions context_cache;
    // The routed-expert backend (EngineOptions::routed_experts), built at Program construction in
    // the device memory the plan leaves.
    RoutedExpertOptions experts;
    // MTP: the draft shortlist file (EngineOptions::speculative draft_shortlist, or the artifact's
    // sidecar), empty = full-vocabulary proposals; draft_shortlist_rows > 0 keeps the first N IDs.
    std::string draft_shortlist;
    std::uint32_t draft_shortlist_rows = 0;
    // Active KV in RAM (EngineOptions::kv_ram_active, kv_ram_region_tokens, kv_ram_cache_blocks).
    bool kv_ram_active                 = false;
    std::uint32_t kv_ram_region_tokens = 0;
    std::uint32_t kv_ram_cache_blocks  = 0;
    // EngineOptions::validation (tests and validation drivers).
    ValidationOptions validation;
    // With Vision: merged tokens of the largest image (--max-vision-tokens).
    std::uint32_t max_vision_item_tokens = kDefaultMaxVisionTokens;
};

} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5::detail {

struct SequencePlanImpl {
    // The options the plan was built from, unchanged.
    SequencePlanningInputs inputs;
    std::uint32_t kv_capacity      = 0;
    std::uint32_t main_page_groups = 0;
    // The prompt chunk: inputs.prefill_chunk, or wider when prompt chunks run on the workspace the
    // offload expert backend lends (base_chunk).
    std::uint32_t prefill_chunk = 0;
    // > 0 when prompt chunks wider than this run on lent workspace: the arenas and prefill_hidden
    // are planned for this width, prefill_chunk is the widest prompt chunk planned
    // (WorkspacePlan::prompt).
    std::uint32_t base_chunk = 0;
    // Rank 0's persistent layout, and at tp 2 rank 1's (the same layout).
    PersistentLayout persistent;
    std::optional<PersistentLayout> peer_persistent;
    WorkspacePlan workspace;
    std::size_t graph_allowance_bytes = 0;
    // Per rank: the larger rank's persistent layout, both workspace arenas and the graph allowance.
    std::size_t device_reservation_bytes = 0;

    // `rank`'s persistent device bytes.
    [[nodiscard]] std::size_t persistent_bytes(int rank) const noexcept {
        const PersistentLayout& own = rank == 0 || !peer_persistent ? persistent : *peer_persistent;
        return own.bytes + own.index_bytes;
    }

    // Bytes of device_reservation_bytes that `rank` does not allocate at tp 2: the persistent
    // bytes past its own layout.
    [[nodiscard]] std::size_t unallocated_reservation_bytes(int rank) const noexcept {
        return std::max(persistent_bytes(0), persistent_bytes(1)) - persistent_bytes(rank);
    }
};

struct SequencePlannerImpl {
    SequencePlanningInputs inputs;
    runtime::SequenceCapacityCurve curve;
    std::unique_ptr<SequencePlanImpl> minimum;
};

} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5::detail {

[[nodiscard]] std::unique_ptr<mistral5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::ProgramParameters& parameters,
                           const execution::ProgramParameters* peer_parameters,
                           DeviceContext& device, const EngineOptions& options);
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<mistral5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups);

} // namespace ninfer::models::mistral5::detail
