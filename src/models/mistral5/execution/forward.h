#pragma once

// The Text forward of Mistral 5 at one device or at tensor-parallel width 2
// (docs/maintainer/mistral5-model.md). 40 blocks over a 3-stream wide residual S (FP32 [H,3,T]); a
// block is a mixer (Gated DeltaProduct or DSA attention) and at most one FFN (dense relu² or latent
// MoE). Every residual write is fused with the reads that follow it (ops::wide_residual_step): the
// pending write of the previous sublayer, then this block's attention and shortcut reads.
//
// Two streams per rank: M (the rank's stream) runs the residual, the mixer, the shared expert and
// the dense FFN; R (ForwardRank::routed) runs the router, the latent down projection and the routed
// experts on the shortcut read, which is ready before the mixer. One event M -> R (shortcut_ready)
// and one R -> M (routed_ready) per MoE block; each stream has its own workspace arena. The routed
// partial P (FP32 [L,T]) is joined on M, which at tp 2 sums it across ranks (allreduce_sum_f32,
// X1), normalizes it and projects it up: the collectives run on the ExecutionContext's streams, so
// X1 sits on M after the join (step R3 keeps its R name but runs on M). The two-stream form issues
// the same Ops on the same operands as the serial order M1, R1, R2, M2, M3, M4, R3:
// ForwardRank::routed = null runs that serial order on M.
//
// One template serves execution (Arena = WorkspaceArena) and startup sizing (Arena =
// WorkspaceLayoutBuilder: the same allocations in the same scopes, each Op replaced by its declared
// scratch), as the Qwen forward does.
//
// Tensor parallelism (load/sharding.h): each rank holds the whole residual and computes the
// replicated work (connections, router, latent projections, K/V and indexer) on its own copy; the
// exchanges are X0 (mixer output, BF16 all-reduce), X1 (routed partial, FP32 all-reduce) and X2
// (shared expert or dense FFN output, BF16 all-reduce); in captured decode the X1 and X2 of a MoE
// block share one exchange (pairs_exchange). The routed experts run through the expert
// backend of execution/m5_experts.h; a state without one (the driver's tests) has rank r compute
// the expert ids [r E/2, (r+1) E/2) of the whole layer banks (ops::moe_bank_relu2,
// RoutedBankParameters).

#include "core/device.h"
#include "core/device_scope.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/kv_staging.h"
#include "models/mistral5/execution/m5_experts.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/execution/tp2/exchange_prefetch.h"
#include "models/mistral5/state/decoder_state.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/wide_residual.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <span>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace ninfer::models::mistral5::execution {

// The columns one forward processes: W columns of B lanes (prefill: W = T, B = 1).
struct ForwardColumns {
    std::int32_t width              = 0;
    std::int32_t batch              = 0;
    const Tensor* cache_positions   = nullptr; // I32 [W,B]
    const Tensor* valid_columns     = nullptr; // null or I32 [B]
    const Tensor* table_rows        = nullptr; // I32 [B]: the lanes' KV execution-table rows
    std::uint32_t max_visible       = 0;       // envelope: largest visible key count of any column
    bool prefill                    = true;    // prefill: chunked GDP from scalar slots
    std::int32_t source_slot        = 0;       // prefill GDP state slots
    std::int32_t destination_slot   = 0;
    const Tensor* source_slots      = nullptr; // I32 [B]: GDP state and convolution selectors
    const Tensor* destination_slots = nullptr; // I32 [B]
    std::int32_t first_position     = 0;       // absolute position of column 0 (taps)
    // Speculative verification (W columns per lane): GDP writes its records instead of its
    // state; the commit folds the accepted prefix (GdpReplayFoldPlan).
    const GdnReplayRecords* replay_records = nullptr;
    // A prefill chunk across rewrite execution frontiers: the chunk-relative columns where the
    // GDP recurrence restarts (sorted, inside (0, width)); the rest of the block runs once.
    std::span<const std::int32_t> gdp_restarts;
    // A prefill chunk with image rows: the merged embeddings BF16 [H, V] that replace the token
    // embeddings of the chunk's columns `image_columns` (I32 [V]); null otherwise.
    const Tensor* image_rows    = nullptr;
    const Tensor* image_columns = nullptr;
};

// Teacher-forcing and diagnostic taps (execution/m5_tfdump.h): called with the rank-0 tensors
// after a block (S FP32 [H,3,T]), on the routing (ids I32 [k,T], weights FP32 [k,T]), on the
// indexer selection (selected I32 [top_k,W,B], counts I32 [W,B]) and on the head's input
// (x BF16 [H,T]). Execution only; `stream` is rank 0's M stream.
class ForwardTaps {
public:
    virtual ~ForwardTaps()                                               = default;
    [[nodiscard]] virtual bool wants(std::int32_t block) const           = 0;
    virtual void hidden(std::int32_t block, const Tensor& streams, std::int32_t first_position,
                        cudaStream_t stream)                             = 0;
    virtual void route(std::int32_t block, const Tensor& ids, const Tensor& weights,
                       std::int32_t first_position, cudaStream_t stream) = 0;
    virtual void topk(std::int32_t block, const Tensor& selected, const Tensor& counts,
                      std::int32_t first_position, cudaStream_t stream)  = 0;
    virtual void final_hidden(const Tensor& x, std::int32_t first_position,
                              cudaStream_t stream)                       = 0;

    // Intermediates of a block (precision diagnostics): rank `rank`'s tensor `name` of `columns`
    // columns (BF16 or FP32, [rows, columns] with rows = numel / columns), on that rank's M stream
    // with its device current. None by default.
    [[nodiscard]] virtual bool wants_intermediates(std::int32_t /*block*/) const { return false; }

    virtual void intermediate(std::int32_t /*block*/, const char* /*name*/, int /*rank*/,
                              const Tensor& /*tensor*/, std::int32_t /*columns*/,
                              std::int32_t /*first_position*/, cudaStream_t /*stream*/) {}
};

struct ForwardState {
    const DecoderState* kv           = nullptr; // Main pool (attention blocks)
    LinearAttentionStatePool* linear = nullptr; // GDP recurrent and convolution state
    ForwardTaps* taps                = nullptr;
    // The rank's routed-expert backend (execution/m5_experts.h) and the stored banks of every
    // expert layer (MoeParameters::moe_layer: the MoE blocks, then the MTP layer); without it the
    // routed experts run ops::moe_bank_relu2 on the layer banks.
    M5RoutedExperts* experts = nullptr;
    std::span<const M5ExpertBank> expert_banks;
};

// The expert geometry of a Text config (the latent width, the expert width, the routed experts
// and top-k).
[[nodiscard]] inline ops::Relu2ExpertGeometry routed_expert_geometry(const TextConfig& config) {
    return {dimension(config.expert_latent), dimension(config.expert_intermediate),
            dimension(config.num_experts), dimension(config.experts_per_token)};
}

// Workspace of the routed experts of one call over [first, last] columns, for either path (the
// backend's routed() and run(), or ops::moe_bank_relu2).
[[nodiscard]] inline std::size_t routed_experts_workspace_bytes(const TextConfig& config,
                                                                std::int32_t last) {
    const ops::Relu2ExpertGeometry g = routed_expert_geometry(config);
    return std::max(ops::moe_bank_relu2_workspace_bytes(g.top_k, g.intermediate, last),
                    M5RoutedExperts::routed_workspace_bytes(g, last) +
                        M5RoutedExperts::workspace_bytes(g, last));
}

// A pass of prompt chunks overlaps its exchanges (Forward::run_pass) up to this many chunks of up
// to this many columns: chunk i's X0 and X2 take lane i of the split all-reduce, its X1 lane
// kPassOverlapChunks + i.
inline constexpr std::size_t kPassOverlapChunks   = 2;
inline constexpr std::int32_t kPassOverlapColumns = 16384;

// The routed stream R of one rank and its events (created on the rank's device).
struct RoutedStream {
    cudaStream_t stream        = nullptr;
    cudaEvent_t shortcut_ready = nullptr; // recorded on M after the shortcut read
    cudaEvent_t routed_ready   = nullptr; // recorded on R after the routed partial
    // routed_ready of each chunk of a pass whose exchanges overlap (Forward::run_pass).
    std::array<cudaEvent_t, kPassOverlapChunks> pass_ready{};
};

// One rank's operands. `config` is the rank's geometry (shard_text_config at tp 2). At tp 2 the
// rank's M stream must be the ExecutionContext's stream of its device (the collectives run there).
template <class Arena>
struct ForwardRank {
    const TextConfig* config     = nullptr;
    const Parameters* parameters = nullptr;
    Arena* work                  = nullptr; // M's arena
    Arena* routed_work           = nullptr; // R's arena (with `routed`)
    cudaStream_t stream          = nullptr;
    std::optional<RoutedStream> routed; // none: the serial order on M
    DeviceExecutionView execution{};
    int device = 0;
    ForwardColumns columns;
    ForwardState state;
};

// The two-device transport of an executing tp 2 forward.
struct ForwardCollectives {
    const ExecutionContext* execution = nullptr;
    const ops::PeerEvents* events     = nullptr;
};

// At tp 2 a prompt chunk of at least this many columns over at least this many visible keys splits
// the DSA selection, which both ranks need whole and which grows with the visible keys: each rank
// selects for half the columns and the halves are exchanged (ops::allgather_halves). A column's
// selection depends on that column alone, so it is the one the whole chunk's call makes.
inline constexpr std::int32_t kSplitSelectionColumns = 1024;
inline constexpr std::uint32_t kSplitSelectionKeys   = 16384;

// Bytes per column of the widest all-reduce of a prompt chunk, BF16 [H,T] or the FP32 [L,T] routed
// partial: what a HostExchange's one-call buffers are sized for (host_exchange_capacity). A chunk
// whose half selection, I32 [top_k, T/2], does not fit in them is not split.
[[nodiscard]] constexpr std::size_t exchange_column_bytes(const TextConfig& config) noexcept {
    return std::max(static_cast<std::size_t>(config.hidden_size) * sizeof(std::uint16_t),
                    static_cast<std::size_t>(config.expert_latent) * sizeof(float));
}

// One prompt chunk of a pass (Forward::run_pass): each rank's columns, ids I32 [T] and x_final
// BF16 [H,T].
struct PassChunk {
    std::array<ForwardColumns, 2> columns;
    std::array<Tensor, 2> ids, x_final;
};

// Bytes of M's arena each chunk of a pass after the first adds, for chunks of up to `columns`
// columns: its own operands (TextContext::prefill_chunk) and what stays live between its blocks
// (run_pass, at tp 2 with overlapped exchanges).
[[nodiscard]] std::size_t prompt_pass_chunk_bytes(const TextConfig& config, std::int32_t columns,
                                                  int tp);

template <class Arena>
class Forward {
public:
    static constexpr bool kExecute = std::is_same_v<Arena, WorkspaceArena>;
    using Rank                     = ForwardRank<Arena>;
    using RankTensors              = std::array<Tensor, 2>;

    // One device.
    Forward(const TextConfig& config, Rank rank, std::int32_t first, std::int32_t last)
        : Forward(config, std::array<Rank, 2>{std::move(rank), Rank{}}, 1, {}, first, last) {}

    // `width` ranks of `ranks` (rank 0 first). `config` is the logical Text config; [first, last]
    // is the interval of column counts this forward is planned for.
    Forward(const TextConfig& config, std::array<Rank, 2> ranks, int width,
            ForwardCollectives collectives, std::int32_t first, std::int32_t last);

    [[nodiscard]] std::int32_t hidden() const { return dimension(config_.hidden_size); }

    // ids I32 [T] per rank; x_final BF16 [H,T] per rank receives the readout of the last
    // residual, normalized with text/final_norm (the output head's input and the MTP's hidden).
    void run(const RankTensors& ids, RankTensors& x_final);

    // One device.
    void run(const Tensor& ids, Tensor& x_final);

    // Consecutive prompt chunks, block by block: each block runs every chunk in order before the
    // next block does. Every call has the operands and the width it has when the chunks run one
    // after the other with run() (a chunk's K/V and GDP state at a block depend on the earlier
    // chunks' at that block only), so the results are the same, and an expert backend that copies a
    // layer's experts for a call copies them once for all the chunks.
    // At tp 2 with the split all-reduce (ops::allreduce_sum_split_available) a block runs in three
    // parts, each for every chunk before the next part: the mixer, the FFN, the join. A chunk's X0
    // moves while the other chunks' mixers compute, its X2 and X1 while their FFNs do; the next
    // part of the chunk that reads the sum waits for it on M. Same Ops, same operands, same bits.
    void run_pass(std::span<PassChunk> chunks);

private:
    // ---- Operands and arenas (forward/core.h) -------------------------------------------------
    [[nodiscard]] static std::size_t at(int r) { return static_cast<std::size_t>(r); }

    [[nodiscard]] const Parameters& parameters(int r) const { return *r_[at(r)].parameters; }

    [[nodiscard]] const BlockParameters& block(int r, std::size_t b) const {
        return parameters(r).text.blocks[b];
    }

    [[nodiscard]] Arena& work(int r) const { return *r_[at(r)].work; }

    [[nodiscard]] Arena& routed_work(int r) const {
        return r_[at(r)].routed ? *r_[at(r)].routed_work : *r_[at(r)].work;
    }

    [[nodiscard]] cudaStream_t s(int r) const { return r_[at(r)].stream; }

    [[nodiscard]] cudaStream_t routed_stream(int r) const {
        return r_[at(r)].routed ? r_[at(r)].routed->stream : r_[at(r)].stream;
    }

    [[nodiscard]] const ForwardColumns& c(int r) const { return r_[at(r)].columns; }

    [[nodiscard]] const ForwardState& state(int r) const { return r_[at(r)].state; }

    // The per-rank geometry; identical on both ranks.
    [[nodiscard]] const TextConfig& rc() const { return *r_[0].config; }

    [[nodiscard]] std::int32_t columns() const {
        if constexpr (kExecute) {
            return r_[0].columns.width * r_[0].columns.batch;
        } else {
            return last_;
        }
    }

    template <class Body>
    void each(Body&& body) {
        if constexpr (kExecute) {
            if (width_ == 2) {
                const ScopedCurrentDevice restore;
                for (int r = 0; r < width_; ++r) {
                    ScopedCurrentDevice::select(r_[at(r)].device);
                    body(r);
                }
                return;
            }
        }
        for (int r = 0; r < width_; ++r) { body(r); }
    }

    [[nodiscard]] RankTensors alloc(DType dtype, std::initializer_list<std::int32_t> shape);
    [[nodiscard]] RankTensors alloc_routed(DType dtype, std::initializer_list<std::int32_t> shape);

    // Planning: scratch of `bytes` on M's arena (`routed`: R's) of `rank` (every rank: -1).
    void reserve(std::size_t bytes, int rank = -1, bool routed = false);

    // Rank r's Linear on `stream` with the arena of that stream; in planning its scratch over
    // [first, last].
    void linear(int r, const Tensor& x, const LinearParameters& p, Tensor& out,
                bool routed = false);

    // Rows [row0, row0 + rows) of a contiguous [R,T] matrix as a contiguous [rows,T] tensor: a
    // view for one column, else a copy into `destination`.
    Tensor split_rows(int r, const Tensor& source, std::int32_t row0, std::int32_t rows,
                      const Tensor& destination);

    // At tp 2 one BF16 all-reduce of `x` (the ranks' row-parallel partials) on M; nothing at one
    // device. In a pass with overlapped exchanges it begins on the chunk's lane, and settle()
    // completes it before the chunk's next part.
    void exchange(RankTensors& x, const RankTensors& staging);
    void settle();
    [[nodiscard]] bool overlaps(std::span<const PassChunk> chunks) const;

    // Rank r's intermediate `name` of block b to the taps that want it (ForwardTaps), read on
    // the stream that wrote it (`routed`: R).
    void tap(std::size_t b, const char* name, int r, const Tensor& tensor, bool routed = false);

    // ---- tp 2 decode L2 prefetch (forward/prefetch.h) -------------------------------------------
    // Bytes of the block's BF16 exchanges X0 and X2 ([H,T]).
    [[nodiscard]] std::size_t exchange_bytes() const;
    // The mailbox budget of X0 and X2 in captured tp 2 decode; 0 otherwise (prefill, one device,
    // eager or staged exchanges, prefetch off).
    [[nodiscard]] std::size_t exchange_prefetch() const;
    // Hands each rank's hint to its next exchange.
    void stage_prefetch(const std::array<ExchangePrefetch, 2>& hint);
    // Appends the leading rows of block b's mixer input that fit `bytes` (past the last block:
    // the output head); returns their bytes.
    std::size_t append_mixer_input(int r, std::size_t b, std::size_t bytes,
                                   ExchangePrefetch& out) const;
    // After block b's mixer exchange (X0): the FFN's up projection, or without an FFN the next
    // block's mixer input.
    [[nodiscard]] std::array<ExchangePrefetch, 2> mixer_hint(std::size_t b,
                                                             std::size_t bytes) const;
    // After block b's FFN exchange (X2): with routed experts, where the join then waits for the
    // host's experts, up to half the L2: the latent up projection, then the next block's mixer
    // input; else the next block's mixer input.
    [[nodiscard]] std::array<ExchangePrefetch, 2> ffn_hint(std::size_t b, std::size_t bytes) const;

    // ---- Wide residual (forward/residual.h) -----------------------------------------------------
    // The pending residual write: the last sublayer's output (u1: the shared expert's, beside the
    // routed u0) under its connection's write and retention logits; `block` names the block whose
    // last write it is (its S is tapped right after the write).
    struct Pending {
        RankTensors u0, u1;
        bool second = false;
        std::array<const ConnectionParameters*, 2> connection{};
        std::int32_t block = -1;
        bool ffn           = false; // the FFN's write (else the mixer's)
    };

    struct Residual {
        RankTensors streams; // FP32 [H,3,T]
        std::optional<Pending> pending;
    };

    // One read of a step: the rank's read logit and norm weight, normalized into `out`.
    struct Read {
        std::array<const Tensor*, 2> logit{};
        std::array<const Tensor*, 2> norm{};
        RankTensors* out = nullptr;
    };

    void embed(const RankTensors& ids, Residual& residual);
    // The pending write (if any), then one or two reads of the updated S (wide_residual_step).
    void step(Residual& residual, const Read& first, const Read* second);
    void readout(Residual& residual, RankTensors& x_final);
    [[nodiscard]] Read attention_read(std::size_t b, RankTensors& out) const;
    [[nodiscard]] Read shortcut_read(std::size_t b, RankTensors& out) const;
    [[nodiscard]] Read ffn_read(std::size_t b, RankTensors& out) const;
    void set_pending(Residual& residual, std::size_t b, const RankTensors& u0,
                     const RankTensors* u1, bool ffn);

    // ---- Blocks (forward/blocks.h) --------------------------------------------------------------
    struct Buffers {
        RankTensors x_mix, sc, x_ffn, u_mix, ffn_out, routed, staging; // M, BF16 [H,T]
        RankTensors ids, weights, latent, partial;                     // R: [k,T] I32/FP32, [L,T]
        RankTensors route_work; // R: router FP32 [2E,T] (T <= kMoeSigmoidRouteWorkspaceMaxColumns)
        RankTensors partial_staging; // M: X1 staging FP32 [L,T]
    };

    Buffers buffers();
    // The first `columns` columns of every buffer.
    [[nodiscard]] Buffers narrow(const Buffers& buffers, std::int32_t columns) const;
    // Block b in its three parts: the residual step, the routed experts on R and the mixer with X0;
    // the FFN read and the shared expert or dense FFN with X2, then the wait for R and X1; the
    // latent norm and the up projection of the routed experts' sum.
    void run_block(std::size_t b, Residual& residual, Buffers& buffers);
    void mixer_part(std::size_t b, Residual& residual, Buffers& buffers);
    void ffn_part(std::size_t b, Residual& residual, Buffers& buffers);
    void join_part(std::size_t b, Residual& residual, Buffers& buffers);
    void gdp_mixer(std::size_t b, const RankTensors& x, RankTensors& u, const RankTensors& staging);
    void dsa_mixer(std::size_t b, const RankTensors& x, RankTensors& u, const RankTensors& staging);
    // Whether each rank selects the keys of half the chunk's columns (kSplitSelectionColumns).
    [[nodiscard]] bool splits_selection() const;
    // R1-R2 on R: router and latent down projection of the shortcut, the routed partial.
    void moe_routed(std::size_t b, Buffers& buffers);
    // Whether X2 of a MoE block waits for the routed partial and shares X1's exchange
    // (ops::allreduce_sum_pair): captured tp 2 decode with the mailbox.
    [[nodiscard]] bool pairs_exchange() const;
    // The join on M: the wait for R and X1 at tp 2 (begun on the chunk's lane in a pass with
    // overlapped exchanges; with pairs_exchange() X2 too); then the latent norm and the up
    // projection into buffers.routed.
    void moe_exchange(std::size_t b, Buffers& buffers);
    void moe_join(std::size_t b, Buffers& buffers);
    // tp 2: tells each rank's expert backend that MoE block b's routed all-reduce (X1) is
    // enqueued on M (M5RoutedExperts::exchanged).
    void experts_exchanged(std::size_t b);
    // relu² FFN on M (the shared expert or the dense FFN): up with relu², down, X2 at tp 2 (with
    // `pair` left to moe_exchange()).
    void relu2_ffn(std::size_t b, const RankTensors& x, std::array<const LinearParameters*, 2> up,
                   std::array<const LinearParameters*, 2> down, std::int32_t intermediate,
                   RankTensors& out, const RankTensors& staging, bool pair);

    const TextConfig& config_;
    std::array<Rank, 2> r_;
    int width_ = 1;
    ForwardCollectives tp_;
    std::int32_t first_ = 1;
    std::int32_t last_  = 1;
    int lane_           = -1; // the lane of the chunk's split exchanges; -1: one-call exchanges
    // Begun exchanges of each chunk: X0 or X2 (lane i), X1 (partial_lane(i)).
    std::array<bool, kPassOverlapChunks> open_{}, partial_open_{};

    [[nodiscard]] static constexpr int partial_lane(int lane) {
        return lane + static_cast<int>(kPassOverlapChunks);
    }
};

extern template class Forward<WorkspaceArena>;
extern template class Forward<WorkspaceLayoutBuilder>;

} // namespace ninfer::models::mistral5::execution
