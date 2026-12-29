#pragma once

// The Program's entry points into the Mistral 5 Text forward (execution/forward.h), the output
// head and the MTP layer (execution/forward/mtp.h), at one device or over the two ranks of tp 2.
// A TextContext is built per call from the Program's operands (program/context.h); rank 0's
// operands come from its constructor, rank 1's from TpExecution, and both ranks run every call in
// lockstep on their own streams.
//
// Carried hidden: every column the Program keeps (decode, verification, StateImage, the MTP
// rounds) is x_final BF16 [H], the final-normed readout of the wide residual: the output head's
// input and the MTP layer's h. The MTP layer's output x' (its final norm applied) has the same
// shape and feeds the head and the next depth.

#include "models/vision/prefill_session.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/execution/routed_lane.h"
#include "models/mistral5/execution/tp.h"
#include "models/mistral5/state/decoder_state.h"
#include "models/mistral5/state/kv_view.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/m5_head_screen.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/softmax_attention.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::mistral5 {
struct RoundState;
struct MtpPrefillState;
struct OrdinaryDecodeState;
} // namespace ninfer::models::mistral5

namespace ninfer::models::mistral5::execution {

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

// Where the carried hidden columns (prefill_hidden, `carried` columns wide) hold the last column of
// a prompt chunk of `columns` columns: at its own index, or in the last column for a chunk wider
// than they are. TextContext::prefill_chunk leaves it there and the Program's tail copy reads it.
[[nodiscard]] constexpr std::int32_t carried_last_column(std::int32_t columns,
                                                         std::int32_t carried) noexcept {
    return std::min(columns, carried) - 1;
}

struct PrefillChunkResult {
    std::uint32_t processed_tokens  = 0;
    std::uint32_t last_chunk_tokens = 0; // of those, the last chunk's (a pass runs several)
    bool finalized                  = false;
    runtime::ExecutionTiming timing;
};

// Rank 1's copy of the ordinary decode control: the Program uploads the same
// OrdinaryDecodeIngress record into a frame of the same layout on rank 1 (first B entries read).
// Its KV execution rows name the same pages: rank 0's KVExecutionTablePool replays every acquire
// and publication onto rank 1's mirror at the same row index.
struct OrdinaryPeerFrame {
    Tensor tokens;                  // I32 [capacity]
    Tensor cache_positions;         // I32 [capacity]
    Tensor text_kv_table_rows;      // I32 [capacity]
    Tensor state_source_slots;      // I32 [capacity]
    Tensor state_destination_slots; // I32 [capacity]
};

[[nodiscard]] OrdinaryPeerFrame ordinary_peer_frame(const mistral5::OrdinaryDecodeState& frame);

// Prompt chunks wider than the Program's arenas (planned for `base_chunk` columns) run on device
// memory the offload backend lends for the prompt (M5RoutedExperts::prompt_workspace): one span per
// GPU, the routed stream's arena first (`routed_bytes`), then the main arena with the chunk's
// x_final. Per planned width (ascending, the last one the Program's prompt chunk) the bytes of the
// span, and what each further chunk of a pass adds to them (prompt_pass_chunk_bytes); a chunk takes
// the narrowest planned width that holds it. base_chunk 0: none.
struct PromptWorkspacePlan {
    struct Step {
        std::int32_t columns         = 0;
        std::size_t bytes            = 0;
        std::size_t routed_bytes     = 0;
        std::size_t pass_chunk_bytes = 0;
    };

    std::int32_t base_chunk = 0;
    std::vector<Step> steps;

    // The narrowest planned width that holds `columns` (null: none).
    [[nodiscard]] const Step* step(std::int32_t columns) const noexcept {
        for (const Step& s : steps) {
            if (columns <= s.columns) { return &s; }
        }
        return nullptr;
    }
};

// A rank's routed-expert backend and its stored banks (ForwardState::experts); rank 0's also the
// Program's lent prompt workspace plan (null: none).
struct RankExperts {
    M5RoutedExperts* backend = nullptr;
    std::span<const M5ExpertBank> banks;
    const PromptWorkspacePlan* prompt = nullptr;
};

// Everything a TextContext needs to drive rank 1 in lockstep with rank 0. The TextContext's
// DeviceContext must be `execution->dev[0]`. All members are borrowed from the Program.
struct TpExecution {
    const ExecutionContext* execution   = nullptr; // tp == 2
    const ops::PeerEvents* events       = nullptr;
    const ProgramParameters* parameters = nullptr; // rank 1's
    WorkspaceArena* work                = nullptr; // rank 1's transient arena
    // Rank 1's GDP state pool (its heads), slot for slot with rank 0's.
    LinearAttentionStatePool* linear_attention = nullptr;
    // Rank 1's Main pool: the KV is replicated; its page pool and execution
    // tables are rank 0's mirrors, so a rank-0 execution row names the same pages on rank 1.
    const mistral5::PagedKVCache* text_cache = nullptr;
    // I32 [1] on rank 1: the prefill execution row, equal to rank 0's RoundState
    // text_kv_table_row.
    Tensor text_kv_table_row;
    const OrdinaryPeerFrame* ordinary = nullptr;
    // Rank 1's ReplaySSM records of its GDP heads, written by the verification of an MTP round.
    const GdnReplayRecords* replay_records = nullptr;
    // MTP: rank 1's MTP pool, its view of the prefilling sequence's MTP row (set per prefill
    // call), its MTP execution row (I32 [1]) and its prefill frame (proposal hidden, position).
    const mistral5::PagedKVCache* mtp_cache = nullptr;
    mistral5::PagedKVCacheView mtp_kv;
    Tensor backend_kv_table_row;
    const mistral5::MtpPrefillState* mtp = nullptr;
    // BF16 [H, prefill_chunk] on rank 1: its copy of the chunk's x_final.
    Tensor prefill_hidden;
    // The captured draft phase keeps its all-reduces on the staged copies
    // (PeerEvents::StagedScope).
    bool staged_draft_collectives = false;
    // Rank 1's pools (text_cache and mtp_cache are its members).
    const DecoderState* decoder = nullptr;
    // Rank 1's routed stream (null: the serial order on its stream).
    RoutedLane* routed = nullptr;
    // Rank 1's routed-expert backend (null: moe_bank_relu2).
    const RankExperts* experts = nullptr;

    [[nodiscard]] bool complete() const noexcept {
        return execution != nullptr && events != nullptr && parameters != nullptr &&
               work != nullptr && linear_attention != nullptr && decoder != nullptr &&
               text_cache != nullptr;
    }

    [[nodiscard]] bool mtp_complete() const noexcept {
        return mtp_cache != nullptr && mtp != nullptr && prefill_hidden.data != nullptr &&
               backend_kv_table_row.data != nullptr && replay_records != nullptr;
    }
};

// Page-locked bytes of the HostExchange for the widest exchanges a Program plans: prompt chunks
// of up to `prompt_columns` (BF16 [H,T] all-reduces), rounds of up to `round_columns` (FP32
// latent partials [L,T]) and the vocabulary-split head gathered over `logit_columns` columns
// (rank 1's `peer_head_rows` BF16 rows); with prompt passes of up to `pass_chunks` chunks, the
// lanes of their overlapped exchanges (Forward::run_pass).
[[nodiscard]] ops::HostExchange::Capacity
host_exchange_capacity(const TextConfig& config, std::uint32_t prompt_columns,
                       std::uint32_t round_columns, std::uint32_t logit_columns,
                       std::int32_t peer_head_rows, std::uint32_t pass_chunks);

enum class HostExchangeBound { PromptChunk, Round, Logits };
[[nodiscard]] HostExchangeBound host_exchange_bound(const TextConfig& config,
                                                    std::uint32_t prompt_columns,
                                                    std::uint32_t round_columns,
                                                    std::uint32_t logit_columns,
                                                    std::int32_t peer_head_rows);

// Workspace of one rank's vocabulary shard of the output head over [first, last] columns.
[[nodiscard]] std::size_t output_head_split_workspace_bytes(const LinearParameters& shard,
                                                            std::int32_t first, std::int32_t last);

// The complete logits BF16 [V,C] on rank 0 from each rank's head input x[r] BF16 [H,C] through
// its vocabulary shard head[r] (rank 0's rows first): each rank projects its rows, rank 0 pulls
// rank 1's block and interleaves both column by column (one kernel, so a captured graph node takes
// any column count). Partials and staging come from each rank's arena.
void output_logits_split_rank0(const std::array<Tensor, 2>& x,
                               const std::array<const LinearParameters*, 2>& head, Tensor& logits,
                               const std::array<WorkspaceArena*, 2>& work,
                               const ExecutionContext& execution, const ops::PeerEvents& events);

// One expert window over both ranks' backends (m5_experts.h window protocol): begun at
// construction, observed once the execution is enqueued, ended after the devices completed it;
// abandoned when destroyed unended (a failed execution). No-op without backends.
class ExpertWindow {
public:
    ExpertWindow(std::array<const RankExperts*, 2> experts, std::array<cudaStream_t, 2> streams,
                 std::array<int, 2> devices, M5Window kind);
    ~ExpertWindow();
    ExpertWindow(const ExpertWindow&)            = delete;
    ExpertWindow& operator=(const ExpertWindow&) = delete;

    void observe();
    void end();

private:
    std::array<M5RoutedExperts*, 2> backends_{};
    std::array<cudaStream_t, 2> streams_{};
    std::array<int, 2> devices_{};
    bool open_ = false;
};

// A sampling step on the logits a call produces (logits FP32): ops::sample draws from the BF16
// copy, then the greedy rows are selected again on the FP32 logits (ops::greedy_argmax_f32, with
// the rows' penalties and masks), so a greedy token never depends on the BF16 rounding.
struct SampleRequest {
    const ops::SamplingConfig* configs = nullptr; // device SamplingConfig[B]; null: greedy
    const Tensor* positions            = nullptr; // I32 [B] logical positions (with configs)
    std::int32_t purpose               = 0;       // ops::SamplePurpose
    Tensor* out                        = nullptr; // I32 [B]
};

class TextContext {
public:
    using RankTensors = std::array<Tensor, kTensorParallelWidth>;

    // `kv`/`mtp_kv`: the prefilling sequence's rows (prefill only); `decoder`: rank 0's pools.
    TextContext(DeviceContext& ctx, const ProgramParameters& parameters, WorkspaceArena& work,
                mistral5::PagedKVCacheView kv, LinearAttentionStatePool& state,
                mistral5::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base, mistral5::PagedKVCacheView mtp_kv = {},
                const DecoderState* decoder = nullptr, const TpExecution* tp = nullptr);
    ~TextContext();
    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    // The prompt's rewrite execution frontiers (absolute, sorted): a prefill chunk ends on the
    // last one inside it unless something else ends it, and its GDP recurrence restarts at each.
    void set_prefill_rewrite_frontiers(std::span<const std::uint32_t> frontiers) noexcept {
        prefill_rewrite_frontiers_ = frontiers;
    }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    // The column a prefill chunk ends on at the split frontier is copied into `output` (and at
    // tp 2 rank 1's into `peer_output`).
    void set_rewrite_checkpoint_hidden_output(Tensor* output,
                                              Tensor* peer_output = nullptr) noexcept {
        rewrite_checkpoint_hidden_output_      = output;
        peer_rewrite_checkpoint_hidden_output_ = peer_output;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);

    void set_taps(ForwardTaps* taps) noexcept { taps_ = taps; }

    // Rank 0's routed stream; with it (and rank 1's in TpExecution at tp 2) the Text forward runs
    // its two streams, else the serial order.
    void set_routed(RoutedLane* lane) noexcept { routed_ = lane; }

    // Rank 0's routed-expert backend (rank 1's in TpExecution); a prefill chunk opens its own
    // expert window, the Program opens the others.
    void set_experts(const RankExperts* experts) noexcept { experts_ = experts; }

    // One prompt chunk from `begin` (the sequence's KV base): at most prefill_chunk tokens, cut at
    // the split frontier. With `finalize_at_end` and the chunk reaching the end, the first token
    // is sampled into RoundState::token and, with MTP, the prompt's proposal is drafted.
    // Chunks on the workspace the expert backend lends run as one pass with the ones after them in
    // the nominal length (Forward::run_pass), as many as the backend can hold: the chunks, and so
    // the results, are those of one call per chunk.
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(std::span<const int> full_ids, std::uint32_t begin, std::uint32_t nominal_length,
                  bool finalize_at_end, vision::PrefillSession* vision = nullptr);

    // One column per lane: ids/cache_positions/kv_table_rows/slots I32 [B]; hidden BF16 [H,B]
    // receives x_final; logits BF16 [V,B] on rank 0.
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits, const SampleRequest* sample = nullptr);

    // W columns per lane in record mode: ids/positions I32 [W,B]; hidden BF16 [H,W,B];
    // logits BF16 [V,W,B] and target_tokens I32 [W,B] (argmax) on rank 0.
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& valid_columns, const Tensor& kv_table_rows,
                             const Tensor& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens);
    void target_verify_batch(const RankTensors& ids, const RankTensors& cache_positions,
                             const RankTensors& valid_columns, const RankTensors& kv_table_rows,
                             const RankTensors& linear_state_source_slots,
                             ops::CausalAttentionExecutionEnvelope envelope,
                             const RankTensors& hidden, Tensor& logits, Tensor& target_tokens);

    // The MTP layer over W columns per lane: ids I32 [W,B] per rank (rank 1's empty: copied from
    // rank 0), h BF16 [H,W,B] per rank, out BF16 [H,W,B] per rank; appends the columns' MTP K/V.
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden);
    void mtp_forward_decode_batch(const RankTensors& ids, const RankTensors& hidden,
                                  const RankTensors& cache_positions,
                                  const RankTensors& valid_columns,
                                  const RankTensors& kv_table_rows,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  const RankTensors& mtp_hidden);

    // The full output head over x' BF16 [H,B] per rank: logits BF16 [V,>=B] and the argmax
    // draft_tokens I32 [B] on rank 0; `draft_logprobs` FP32 [B] each draft's log-probability.
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                           Tensor* draft_logprobs = nullptr);
    void mtp_propose_batch(const RankTensors& hidden, Tensor& logits, Tensor& draft_tokens,
                           Tensor* draft_logprobs = nullptr);

    // The prefilling sequence's MTP layer over T columns (positions I32 [T]) at its MTP row
    // (RoundState backend_kv_table_row); with `logits_column` >= 0 that column's proposal.
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token);
    void mtp_forward_batch(const Tensor& ids, const RankTensors& hidden,
                           const RankTensors& positions,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           const RankTensors& mtp_hidden, int logits_column, Tensor* logits,
                           Tensor* draft_token);
    // One autoregressive proposal step of the prefilling sequence.
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
    void mtp_forward_ar_step(const Tensor& token, const RankTensors& previous_hidden,
                             const RankTensors& position,
                             ops::CausalAttentionExecutionEnvelope envelope,
                             const RankTensors& mtp_hidden, Tensor& logits, Tensor& draft_token);

    // The complete logits BF16 [V,1] on rank 0 of one retained x_final [H,1]; at tp 2
    // `peer_hidden` is rank 1's copy, or null to copy rank 0's.
    void logits_from_hidden(const Tensor& hidden, const Tensor* peer_hidden, Tensor& logits,
                            const SampleRequest* sample = nullptr);

private:
    [[nodiscard]] bool tp2() const noexcept { return tp_ != nullptr; }

    [[nodiscard]] int width() const noexcept { return tp2() ? kTensorParallelWidth : 1; }

    [[nodiscard]] bool mtp_enabled() const noexcept;
    [[nodiscard]] const ProgramParameters& rank_parameters(int rank) const noexcept;
    [[nodiscard]] WorkspaceArena& rank_work(int rank) const noexcept;
    [[nodiscard]] cudaStream_t rank_stream(int rank) const noexcept;
    [[nodiscard]] int rank_device(int rank) const noexcept;
    [[nodiscard]] DeviceExecutionView rank_execution_view(int rank) const noexcept;
    [[nodiscard]] LinearAttentionStatePool& rank_state(int rank) const noexcept;
    [[nodiscard]] const DecoderState& rank_decoder(int rank, const char* call) const;
    [[nodiscard]] const GdnReplayRecords& rank_replay_records(int rank) const;
    [[nodiscard]] const MtpParameters& rank_mtp(int rank, const char* call) const;
    void reset_arenas();

    [[nodiscard]] ForwardRank<WorkspaceArena> forward_rank(int rank, const ForwardColumns& columns,
                                                           const ForwardState& state) const;
    [[nodiscard]] ForwardCollectives collectives() const noexcept;

    // Rank 0's `source` into rank 1's `destination`, after rank 0's stream. Eagerly through the
    // HostExchange where one is attached: a wide prompt chunk works in the expert slots, and with
    // elastic slots a peer cannot address them.
    void copy_to_rank1(const Tensor& source, const Tensor& destination);
    // Each rank's copy of rank 0's device ids (rank 1's in its arena, after rank 0's stream).
    [[nodiscard]] RankTensors rank_ids(const Tensor& ids);
    // The complete logits on rank 0 from each rank's head input (vocabulary-split at tp 2).
    // FP32 logits from the head (ops::head_f32 per rank, the vocabulary shards gathered on rank 0
    // at tp 2) into rank 0's arena, returned; their BF16 copy into `logits`. The caller holds the
    // arena scope that keeps the FP32 logits.
    [[nodiscard]] Tensor head_logits(const RankTensors& x, Tensor& logits);
    // As head_logits over two row blocks of head weights: `first` over x[0] on rank 0 and `second`
    // (null: none) over x[1] on rank 1 at tp 2, over x[0] on rank 0 at tp 1. FP32 [rows, C], rows
    // = first's then second's; `logits` (contiguous, rows * C) receives the BF16 copy.
    [[nodiscard]] Tensor block_logits(const RankTensors& x, Tensor& logits,
                                      const ops::SplitBf16& first, const ops::SplitBf16* second);
    // As block_logits without the BF16 copy, scoring only the rows that `leading` can read in some
    // column (ops::head_f32_screened, execution/head_screen.h); the others hold -inf. `every`, a
    // device-readable word or null: nonzero, every row.
    [[nodiscard]] Tensor leading_logits(const RankTensors& x, const ops::HeadScreen& first,
                                        const ops::HeadScreen* second, ops::HeadLeading leading,
                                        const std::int32_t* every);
    // A decode round's logits, as head_logits: the rows that the sampler and the argmax can read,
    // -inf elsewhere; every row in calls wider than HeadScreenView::columns.
    [[nodiscard]] Tensor round_logits(const RankTensors& x, Tensor& logits);
    void sample_logits(const Tensor& logits, const Tensor& logits_f32, const SampleRequest& sample);
    // The argmax drafts of the head, or with RoundState::draft_shortlist of the shortlist rows
    // (execution/draft_shortlist.h). Their log-probabilities need every row's logit, whose BF16
    // copy then goes to `logits`; without them only the rows that can win are scored.
    void propose(const RankTensors& hidden, Tensor& logits, Tensor& draft_tokens,
                 Tensor* draft_logprobs);

    // The MTP layer over `columns` of each rank (MTP pool), `append_only`: K/V and indexer keys
    // only (prompt columns that propose nothing).
    void mtp_columns(const RankTensors& ids, const RankTensors& hidden, RankTensors& out,
                     const ForwardColumns& columns, std::array<const Tensor*, 2> rank_columns,
                     bool append_only, std::array<const Tensor*, 2> image_rows = {},
                     std::array<const Tensor*, 2> image_columns = {});
    // The MTP layer over a prompt chunk: column c reads the embedding of prompt position
    // base + c + 1, the merged image row there when `image`'s item has one.
    void mtp_prompt_chunk(std::span<const int> prompt, std::uint32_t base, int len, bool is_last,
                          const RankTensors& xf, const RankTensors& positions,
                          const vision::Chunk* image);
    void mtp_drafts(RankTensors& ar_hidden, std::uint32_t max_visible);

    DeviceContext& ctx_;
    const ProgramParameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    mistral5::PagedKVCacheView kv_;
    mistral5::PagedKVCacheView mtp_kv_;
    const DecoderState* decoder_ = nullptr;
    LinearAttentionStatePool& state_;
    mistral5::RoundState& io_;
    Tensor& prefill_hidden_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const TpExecution* tp_ = nullptr;
    std::optional<TextConfig> shard_config_;
    std::int32_t linear_state_source_slot_      = 0;
    std::int32_t linear_state_destination_slot_ = 0;
    GdnStateAction gdn_state_action_            = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_     = nullptr;
    std::int64_t prefill_split_frontier_        = -1;
    std::span<const std::uint32_t> prefill_rewrite_frontiers_;
    Tensor* rewrite_checkpoint_hidden_output_      = nullptr;
    Tensor* peer_rewrite_checkpoint_hidden_output_ = nullptr;
    std::uint32_t mtp_proposal_extent_             = 0;
    const ops::SamplingConfig* sampling_config_    = nullptr;
    ForwardTaps* taps_                             = nullptr;
    RoutedLane* routed_                            = nullptr;
    const RankExperts* experts_                    = nullptr;
};

} // namespace ninfer::models::mistral5::execution
