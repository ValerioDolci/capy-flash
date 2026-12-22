#pragma once

// The Text forward of Glimmer, at one device or at tensor-parallel width 2. Mathematics: the
// unweighted norm of the token embedding, then per layer the sandwich
//
//   h = rmsnorm(x, 1 + input_norm);  q|k|v|gate = W h;  q, k = qk_prep(q, k)
//   a = sigmoid(gate) * attention(q, k, v)         (window 2048 on local layers, causal on global)
//   x = x + rmsnorm(Wo a, 1 + post_attention_norm)
//   x = x + rmsnorm(Wdown(silu(Wgate h') * Wup h'), 1 + post_ffn_norm),  h' = rmsnorm(x, 1 + pre)
//
// and the output head over rmsnorm(x, final_norm): logits = cap * tanh(m (W x) / cap) in FP32.
//
// One call processes T >= 1 consecutive tokens of one sequence (a prefill block, or T = 1 for a
// decode step) against that sequence's KvState, which it advances by T positions, or the same
// number of tokens of each of B rows (ForwardColumns::rows).
//
// One template serves execution (Arena = WorkspaceArena: allocates and launches) and workspace
// sizing (Arena = WorkspaceLayoutBuilder: the same allocations in the same scopes, each Op
// replaced by its declared scratch), so the planned workspace is the executed one by construction
// (forward_workspace_bytes).
//
// Tensor parallelism (width 2, load/sharding.h): each rank holds the whole BF16 residual and
// issues the replicated work (norms, residual adds) on its own stream; the per-rank shards are
// the attention heads with their gate rows (16/1 of 32/2), half of the FFN width and half of the
// padded output head. A layer exchanges twice: the attention output projection and the FFN down
// projection (row-parallel, one BF16 all-reduce each). The logits are gathered on rank 0.
// A prompt chunk that prefill_overlap_split cuts in two halves overlaps these exchanges with
// compute (forward/overlap.h): the halves run as two consecutive chunks issued block by block,
// each block's all-reduce moving on its half's HostExchange lane while the other half computes
// and its combine folded into the half's next residual step, with the bits of the chunk as one
// call.
//
// This header declares the forward. Its members are defined by responsibility in forward/ (core,
// layer, attention, ffn, overlap, head) and instantiated once for execution and once for planning
// in forward.cpp; callers include this header only.

#include "core/arena.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/glimmer/config.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/state/kv_state.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ninfer::models::glimmer::execution {

// Teacher-forcing taps of an executing forward (a test driver's dumps, tfdump/1). Points: `layer`
// 0..L-1 with part "" (the layer's output x, BF16 [H,T]); `layer` = kHeadTap with part "embed"
// (the normed embedding, BF16 [H,T]), "final" (the output head's input, BF16 [H,T]) or "logits"
// (rank 0's capped logits of the logit columns, FP32 [Vp,n]). Column t is sequence position
// first_position + t (the logits' column j is position first_position + T - n + j); a call under
// the half-chunk overlap hands each layer's output as two column windows, one per half, each with
// its own first_position. capture() receives rank 0's copy with rank 0's device current; at tp 2
// compare_ranks() also receives both copies of a replicated value.
class ForwardTap {
public:
    static constexpr std::int32_t kHeadTap = -1;

    virtual ~ForwardTap()                                                             = default;
    [[nodiscard]] virtual bool wants(std::int32_t layer, std::string_view part) const = 0;
    virtual void capture(std::int32_t layer, std::string_view part, const Tensor& value,
                         std::int32_t first_position, cudaStream_t stream)            = 0;

    virtual void compare_ranks(std::int32_t layer, std::string_view part, const Tensor& rank0,
                               const Tensor& rank1, cudaStream_t stream0, cudaStream_t stream1) {
        (void)layer, (void)part, (void)rank0, (void)rank1, (void)stream0, (void)stream1;
    }
};

// The states a speculative drafter reads from every column of a call: the outputs x of the
// layers in `layers`, concatenated per column. `features` is the rank's BF16 ne {H * layers, T}
// destination (each column a contiguous H * layers vector, columns at any larger stride): rows
// [H j, H (j + 1)) of column t hold the output of layer layers[j] at position first_position + t.
// The forward copies each listed layer's output there; a call with a sink computes the same bits
// as one without. At tp 2 each rank fills its own destination from its own copy of the replicated
// residual.
struct FeatureSink {
    std::vector<std::uint32_t> layers;
    Tensor features;
};

// One rank's operands. `config` is the rank's geometry (shard_text_config at tp 2, the logical
// config at one device); `device` is the CUDA device (read at tp 2); `state`, `positions` and
// `features` are read only when executing.
template <class Arena>
struct ForwardRank {
    const TextConfig* config     = nullptr;
    const Parameters* parameters = nullptr;
    Arena* work                  = nullptr;
    cudaStream_t stream          = nullptr;
    int device                   = 0;
    const KvState* state         = nullptr;
    const Tensor* positions      = nullptr; // device I32 [T]: first_position + t (or row b's)
    const FeatureSink* features  = nullptr;
};

// The two-device transport of an executing tp 2 forward.
struct ForwardCollectives {
    const ExecutionContext* execution = nullptr;
    const ops::PeerEvents* events     = nullptr;
};

// The tokens of one call: T columns of one sequence starting at absolute position
// `first_position` (the positions the state already holds). `logit_columns` = the number of last
// columns whose logits the head computes (0: none, the head is skipped).
//
// With `rows` > 1 the T columns are T / rows consecutive tokens of each of `rows` sequences (a
// decode step, or a round's anchors and drafts): batch row b holds columns [b T / rows,
// (b + 1) T / rows), at their positions in ForwardRank::positions, over the lane in
// KvState::rows()[b]. Such a call has no taps; its sinks receive every column.
//
// The global attention's envelope: [min_visible_keys, max_visible_keys] bounds the largest p + 1
// of the call's queries over every row. Zero (one row only): the call's own first_position +
// width. A captured call that replays at other positions passes the range it replays over.
struct ForwardColumns {
    std::int32_t width             = 0;
    std::int32_t first_position    = 0;
    std::int32_t logit_columns     = 0;
    std::int32_t rows              = 1;
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
};

// Rank 0's logits of the last `logit_columns` columns: FP32 [Vp, n], capped as the head computes
// them, the rows past the vocabulary at -inf.
struct ForwardLogits {
    Tensor* logits = nullptr;
};

// The extents a planned forward covers: calls of up to `max_tokens` columns (one row), of up to
// `max_rows` rows of one column or of several rows of more columns, up to `max_row_columns` in all
// (0: none, at most max_tokens), `max_logit_columns` logit columns, positions up to `max_context`
// (the global attention's envelope).
struct ForwardBounds {
    std::int32_t max_tokens        = 1;
    std::int32_t max_logit_columns = 0;
    std::int32_t max_rows          = 1;
    std::int32_t max_row_columns   = 0;
    std::uint32_t max_context      = 1;
};

// The half-chunk overlap of a tp 2 prompt chunk of `len` columns (forward/overlap.h): the width of
// its first half, or 0 to run the chunk without it. A multiple of 128 with both halves at least
// 384 columns, so each half takes the whole chunk's Op routes and column tiles and every column
// gets the bits of the chunk as one call.
[[nodiscard]] constexpr std::int32_t prefill_overlap_split(std::int32_t len) noexcept {
    constexpr std::int32_t kAlign = 128, kMinHalf = 384;
    const std::int32_t split = len / 2 / kAlign * kAlign;
    return split >= kMinHalf && len - split >= kMinHalf ? split : 0;
}

// The widest first and second half of prefill_overlap_split over every chunk of 1..max_tokens
// columns ({0, 0} when none is cut): the columns of the overlap's two exchange lanes.
[[nodiscard]] std::array<std::int32_t, 2> prefill_overlap_widths(std::int32_t max_tokens) noexcept;

template <class Arena>
class Forward {
public:
    static constexpr bool kExecute = std::is_same_v<Arena, WorkspaceArena>;
    using Rank                     = ForwardRank<Arena>;
    using RankTensors              = std::array<Tensor, 2>;

    // `width` ranks of `ranks` (rank 0 first). `config` is the logical Text config; at width 2
    // `collectives` must be complete when executing (planning ignores it).
    Forward(const TextConfig& config, std::array<Rank, 2> ranks, int width,
            ForwardCollectives collectives, ForwardBounds bounds);

    // ids: per rank I32 [T] (the same tokens). Executes the layers and, when
    // columns.logit_columns > 0, the head into `out` (rank 0). Advances every rank's state.
    // Planning: the arguments' tensors are not read; every width of the bounds is planned.
    void run(const RankTensors& ids, const ForwardColumns& columns, const ForwardLogits& out,
             ForwardTap* taps = nullptr);

private:
    // ---- Operands and arena (forward/core.h) ----------------------------------------------------
    [[nodiscard]] static std::size_t at(int r) { return static_cast<std::size_t>(r); }

    [[nodiscard]] const TextParameters& text(int r) const { return r_[at(r)].parameters->text; }

    [[nodiscard]] const LayerParameters& layer(int r, std::uint32_t l) const {
        return text(r).layers[l];
    }

    [[nodiscard]] const TextConfig& rc() const { return *r_[0].config; }

    [[nodiscard]] Arena& work(int r) const { return *r_[at(r)].work; }

    [[nodiscard]] cudaStream_t s(int r) const { return r_[at(r)].stream; }

    [[nodiscard]] const KvState& state(int r) const { return *r_[at(r)].state; }

    [[nodiscard]] std::int32_t hidden() const;

    // Runs body(r) for each rank, with that rank's device current at tp 2 when executing.
    template <class Body>
    void each(Body&& body);

    struct Scopes {
        std::array<std::optional<typename Arena::Scope>, 2> held;
    };

    [[nodiscard]] Scopes scopes();
    [[nodiscard]] RankTensors alloc(DType dtype, std::initializer_list<std::int32_t> shape);
    void reserve(std::size_t bytes, int rank = -1);

    // Rank r's Linear; in planning its scratch over every planned width.
    void linear(int r, const Tensor& x, const LinearParameters& p, ops::LinearPolicy policy,
                Tensor& out);
    // The row-parallel projection of every rank's `x` by its `w` into the exchanged `y` (one
    // Linear at width 1). In a block of the half-chunk overlap it only begins the all-reduce, on
    // the half's lane; the half's next block finishes it.
    void row_parallel(const RankTensors& x, std::array<const LinearParameters*, 2> w,
                      ops::LinearPolicy policy, RankTensors& y);
    // The same projection of u = silu_mul(gate_up) from every rank's gate|up projection `gate_up`
    // (ops::swiglu_linear, which then never stores u past the decode widths), with row_parallel()'s
    // all-reduce, begun only in a block of the half-chunk overlap.
    void row_parallel_swiglu(const RankTensors& gate_up, std::array<const LinearParameters*, 2> w,
                             ops::LinearPolicy policy, RankTensors& y);

    // At tp 2, for each rank's next captured exchange of a [H, T_] BF16 value: the leading rows of
    // that rank's `next` weight (the GEMM after the exchange), up to the mailbox's prefetch budget,
    // to prefetch into L2 while the exchange waits on PCIe (PeerMailbox::set_l2_prefetch). No-op
    // without a captured mailbox; changes no result bit.
    void stage_prefetch(std::array<const Weight*, 2> next);

    // Hands the tap rank 0's copy (and at tp 2 both copies) of `value` when it wants the point.
    void tap(std::int32_t layer, std::string_view part, const RankTensors& value);

    // Copies layer `l`'s output into the call's feature sinks when they list it: `x` holds the
    // call's columns from `first` on.
    void sink(std::uint32_t l, const RankTensors& x, std::int32_t first = 0);

    // ---- The layers (forward/layer.h) -----------------------------------------------------------
    void embed(const RankTensors& ids, RankTensors& x);
    // Layer `l` on the residual x (updated in place); h holds the layer's normed input on entry and
    // the next layer's (after the last layer the head's input) on return.
    void layer_step(std::uint32_t l, RankTensors& x, RankTensors& h);
    // x = x + rmsnorm(y, 1 + gain, post_norm_eps), then h = the norm `next` of x, on every rank:
    // the next layer's input norm, the FFN's pre norm or, after the last layer, the final norm.
    // With `peer`, y is the sum y + peer of a received all-reduce (allreduce_sum_receive), formed
    // by the same Op with the combine's arithmetic.
    void residual(const RankTensors& y, Tensor LayerParameters::* gain, std::uint32_t l,
                  RankTensors& x, Tensor LayerParameters::* next, std::uint32_t next_layer,
                  RankTensors& h, const RankTensors* peer = nullptr);

    // ---- Attention (forward/attention.h) --------------------------------------------------------
    // The gated attention of layer l from the normed input h to the exchanged output y BF16 [H,T].
    void attention(std::uint32_t l, const RankTensors& h, RankTensors& y);
    void attention_rank(std::uint32_t l, int r, const Tensor& h, Tensor& o);

    // ---- FFN (forward/ffn.h) --------------------------------------------------------------------
    // The SwiGLU FFN of layer l from the normed input h to the exchanged output z BF16 [H,T].
    void ffn(std::uint32_t l, const RankTensors& h, RankTensors& z);

    // ---- The half-chunk overlap (forward/overlap.h) ---------------------------------------------
    // One half of the chunk: its columns [first, first + count) of the chunk's buffers and its
    // positions; `open` while its last block's all-reduce is in flight on lane `lane` (y holds
    // rank r's partial, staging the peer's once received).
    struct Half {
        int lane           = 0;
        std::int32_t first = 0;
        std::int32_t count = 0;
        RankTensors x, h, y, staging, positions;
        bool open = false;
    };

    // The chunk's columns, envelope and positions, restored after each half's block.
    struct Chunk {
        std::int32_t width          = 0;
        std::int32_t first_position = 0;
        std::uint32_t min_keys      = 0;
        std::uint32_t max_keys      = 0;
        std::array<const Tensor*, 2> positions{};
    };

    // The first half's width when this call runs under the overlap, else 0 (tp 2, one row, its
    // own envelope, the split exchange available).
    [[nodiscard]] std::int32_t overlap_split(const ForwardColumns& columns) const;
    // The layers of the chunk as two halves of `widths` columns (x, h as for layer_step; on return
    // h holds the head's input). Planning: the overlap's buffers and blocks at those widths.
    void overlap_layers(std::array<std::int32_t, 2> widths, RankTensors& x, RankTensors& h);
    // Issues body(half) as a call over the half's columns: receives the half's open exchange
    // first (its sum is formed by the residual step the body runs first); the block's
    // row_parallel begins the next one on the half's lane.
    template <class Body>
    void half_block(Half& half, const Chunk& chunk, Body&& body);
    void receive_half(Half& half);
    void restore_chunk(const Chunk& chunk);
    // After a failure: completes every open lane, so the exchange can serve the next call.
    void abandon_halves(std::array<Half, 2>& halves) noexcept;
    // Layer l's output, the half's columns of x: the taps and the feature sinks.
    void half_output(std::uint32_t l, const Half& half);

    // ---- Head (forward/head.h) ------------------------------------------------------------------
    // From hn = rmsnorm(x, final_norm), computed by the last layer's residual step.
    void head(const RankTensors& hn, const ForwardColumns& columns, const ForwardLogits& out);

    const TextConfig& config_;
    std::array<Rank, 2> r_;
    int width_ = 1;
    ForwardCollectives tp_;
    ForwardBounds bounds_;
    // The executing call's columns and batch rows (T_ / B_ columns each) and its envelope.
    std::int32_t T_              = 1;
    std::int32_t B_              = 1;
    std::int32_t first_position_ = 0;
    std::uint32_t min_keys_      = 1;
    std::uint32_t max_keys_      = 1;
    ForwardTap* tap_             = nullptr;
    // The half whose block is being issued (the half-chunk overlap), or null.
    Half* half_ = nullptr;
};

extern template class Forward<WorkspaceArena>;
extern template class Forward<WorkspaceLayoutBuilder>;

// Workspace bytes each rank's arena needs for every call within `bounds` (the same Forward in
// planning mode). `ranks[r]` supplies rank r's config and Parameters (work/state/positions
// unused).
[[nodiscard]] std::size_t forward_workspace_bytes(const TextConfig& config,
                                                  std::array<ForwardRank<WorkspaceArena>, 2> ranks,
                                                  int width, ForwardBounds bounds);

// Page-locked bytes of the tp 2 HostExchange for calls of up to `max_tokens` columns and up to
// `max_logit_columns` logit columns: the BF16 all-reduces of [hidden, T] and rank 1's
// `peer_head_rows` FP32 logit rows (as BF16 words) gathered on rank 0, and on lanes 0 and 1 the
// half-chunk overlap's halves (prefill_overlap_widths).
[[nodiscard]] ops::HostExchange::Capacity host_exchange_capacity(std::int32_t hidden,
                                                                 std::int32_t peer_head_rows,
                                                                 std::int32_t max_tokens,
                                                                 std::int32_t max_logit_columns);

} // namespace ninfer::models::glimmer::execution
