#pragma once

// The Text forward of Glimmer, at one device or at tensor-parallel width 2. Mathematics: the
// unweighted norm of the token embedding (an image's merged embeddings in its columns:
// ForwardImage), then per layer the sandwich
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
// A prompt chunk that prefill_slices cuts overlaps these exchanges with compute
// (forward/overlap.h): its slices run as consecutive chunks issued block by block, each block's
// all-reduce moving on its slice's split-exchange lane (HostExchange without peer access,
// PeerLanes with it) while the other slices compute and its combine folded into the slice's next
// residual step, with the bits of the chunk as one call.
//
// With a LoRA adapter (docs/maintainer/glimmer-lora.md) each Linear's output takes B (A x) before
// its first reader, and a row-parallel projection's partial before the all-reduce. Without one the
// forward launches exactly the Ops above.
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

#include <algorithm>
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
// first_position + t (the logits' column j is position first_position + T - n + j); a call that
// runs in slices hands each layer's output as one column window per slice, each with its own
// first_position. capture() receives rank 0's copy with rank 0's device current; at tp 2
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

// The states a speculative drafter reads from the last n columns of a call, [first, T): the outputs
// x of the layers in `layers`, concatenated per column. `features` is the rank's BF16 destination
// ne {H * layers, n} (each column a contiguous H * layers vector, columns at any larger stride):
// rows [H j, H (j + 1)) of column t hold the output of layer layers[j] at position
// first_position + first + t. The forward copies each listed layer's output there; a call with a
// sink computes the same bits as one without. At tp 2 each rank fills its own destination from its
// own copy of the replicated residual.
struct FeatureSink {
    std::vector<std::uint32_t> layers;
    Tensor features;
    std::int32_t first = 0;
};

// One rank's merged image embeddings for a call of one sequence: `rows` BF16 [H, n], columns
// [column, column + n) of the call. They replace the normed embeddings of those columns' tokens.
struct ForwardImage {
    std::int32_t column = 0;
    Tensor rows;
};

// One rank's operands. `config` is the rank's geometry (shard_text_config at tp 2, the logical
// config at one device); `device` is the CUDA device (read at tp 2); `state`, `positions`,
// `features` and `image` are read only when executing.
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
    const ForwardImage* image    = nullptr; // on every rank or none, at the same columns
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
// KvState::rows()[b]. Such a call has no taps.
//
// The global attention's envelope: [min_visible_keys, max_visible_keys] bounds the largest p + 1
// of the call's queries over every row. Zero (one row only): the call's own first_position +
// width. A captured call that replays at other positions passes the range it replays over.
//
// `route_tokens`: when the call is a piece of a longer one whose bits it must give, the tokens of
// that one (0: the call's own tokens per row). The Ops whose bits depend on the tokens of a call
// choose their route by it (ops::GlimmerAttentionEnvelope), in the slices of a chunk too.
struct ForwardColumns {
    std::int32_t width             = 0;
    std::int32_t first_position    = 0;
    std::int32_t logit_columns     = 0;
    std::int32_t rows              = 1;
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
    std::uint32_t route_tokens     = 0;
};

// The logits of the last `logit_columns` columns, FP32, capped as the head computes them, the rows
// past the vocabulary at -inf: every row on rank 0 in `logits` [Vp, n], or, where `rows` is given,
// each rank's own rows in (*rows)[r] [Vp_r, n], which then stay on their rank.
struct ForwardLogits {
    Tensor* logits              = nullptr;
    std::array<Tensor, 2>* rows = nullptr;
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
    KvCacheStorage kv_storage      = KvCacheStorage::BFloat16; // of the global layers
};

// The slices of a tp 2 prompt chunk (forward/overlap.h): [i width, (i + 1) width), the last one to
// the chunk's end; count 0 when the chunk runs as one call.
struct PrefillSlices {
    std::int32_t count = 0;
    std::int32_t width = 0;

    [[nodiscard]] constexpr std::int32_t columns(std::int32_t slice,
                                                 std::int32_t len) const noexcept {
        return slice + 1 < count ? width : len - slice * width;
    }
};

inline constexpr std::int32_t kMinPrefillSlice  = 384;
inline constexpr std::int32_t kMaxPrefillSlices = ops::HostExchange::kSumLanes;

// About 1,024 columns each, at least two and as even as the bounds allow: `width` is a multiple of
// 256 (the widest token tile of the projections), or of 128 (of the attention) where a slice would
// have fewer than kMinPrefillSlice columns. So a slice takes the whole chunk's Op routes and column
// tiles and every column gets the bits of the chunk as one call.
[[nodiscard]] constexpr PrefillSlices prefill_slices(std::int32_t len) noexcept {
    if (len < 2 * kMinPrefillSlice) { return {}; }
    PrefillSlices out{.count = std::clamp((len + 512) / 1024, 2, kMaxPrefillSlices)};
    const auto widest = [&](std::int32_t width) {
        return std::max(width, len - (out.count - 1) * width);
    };
    for (const std::int32_t align : {256, 128}) {
        const std::int32_t below = len / out.count / align * align;
        for (const std::int32_t width : {below, below + align}) {
            if (std::min(width, len - (out.count - 1) * width) >= kMinPrefillSlice &&
                (out.width == 0 || widest(width) < widest(out.width))) {
                out.width = width;
            }
        }
        if (out.width != 0) { break; }
    }
    return out;
}

// The widest call of up to `max_tokens` columns that prefill_slices leaves whole.
[[nodiscard]] constexpr std::int32_t unsliced_columns(std::int32_t max_tokens) noexcept {
    return std::min(max_tokens, 2 * kMinPrefillSlice - 1);
}

// The widest slice of each index over every chunk of 1..max_tokens columns: the columns of its
// exchange lane.
[[nodiscard]] std::array<std::int32_t, kMaxPrefillSlices>
prefill_slice_widths(std::int32_t max_tokens) noexcept;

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
    // out += b (a x) of rank r's adapter `p`, both products BF16; nothing when p is absent.
    void lora_add(int r, const Tensor& x, const LoraParameters& p, Tensor& out);

    // Every rank's adapter of layer l's operand `p`.
    [[nodiscard]] std::array<const LoraParameters*, 2> lora(std::uint32_t l,
                                                            LoraParameters LayerLora::* p) const {
        return {&(layer(0, l).lora.*p), width_ == 2 ? &(layer(1, l).lora.*p) : nullptr};
    }

    // The row-parallel projection of every rank's `x` by its `w` into the exchanged `y` (one
    // Linear at width 1), each rank's partial with its adapter `lora`. In a block of a slice it
    // only begins the all-reduce, on the slice's lane, and the slice's next block finishes it
    // (close_slice).
    void row_parallel(const RankTensors& x, std::array<const LinearParameters*, 2> w,
                      ops::LinearPolicy policy, std::array<const LoraParameters*, 2> lora,
                      RankTensors& y);
    // The same projection of u = silu_mul(gate_up) from every rank's gate|up projection `gate_up`
    // (ops::swiglu_linear, which then never stores u past the decode widths), with row_parallel()'s
    // all-reduce. An adapter stores u for itself.
    void row_parallel_swiglu(const RankTensors& gate_up, std::array<const LinearParameters*, 2> w,
                             ops::LinearPolicy policy, std::array<const LoraParameters*, 2> lora,
                             RankTensors& y);

    // At tp 2, for each rank's next captured exchange of a [H, T_] BF16 value: the leading rows of
    // that rank's `next` weight (the GEMM after the exchange), up to exchange_prefetch_bytes(T_),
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

    // ---- The slices of a prompt chunk (forward/overlap.h) ---------------------------------------
    // One slice of the chunk: its columns [first, first + count) of the chunk's buffers and its
    // positions; `open` while its last block's all-reduce is in flight on lane `lane`. Once that is
    // received y holds rank r's partial and staging the peer's (`split`); without the split
    // exchange y holds the sum.
    struct Slice {
        int lane           = 0;
        std::int32_t first = 0;
        std::int32_t count = 0;
        RankTensors x, h, y, staging, positions;
        bool split = false;
        bool open  = false;

        [[nodiscard]] const RankTensors* peer() const { return split ? &staging : nullptr; }
    };

    // The chunk's columns, envelope and positions, restored after each slice's block.
    struct Chunk {
        std::int32_t width          = 0;
        std::int32_t first_position = 0;
        std::uint32_t min_keys      = 0;
        std::uint32_t max_keys      = 0;
        std::array<const Tensor*, 2> positions{};
    };

    // The slices this call runs in (tp 2, one row, its own envelope), or none.
    [[nodiscard]] PrefillSlices slices_of(const ForwardColumns& columns) const;
    // The layers of the chunk in slices of `widths` columns (0: no more slices); x, h as for
    // layer_step, on return h holds the head's input. Planning: the slices' buffers and blocks at
    // those widths.
    void sliced_layers(const std::array<std::int32_t, kMaxPrefillSlices>& widths, RankTensors& x,
                       RankTensors& h);
    // Issues body(slice) as a call over the slice's columns: receives the slice's open exchange
    // first (its sum is formed by the residual step the body runs first); the block's
    // row_parallel begins the next one on the slice's lane.
    template <class Body>
    void slice_block(Slice& slice, const Chunk& chunk, Body&& body);
    // The all-reduce of the block's partials: begun on the slice's lane, or whole without the split
    // exchange (peer access without its lanes).
    void close_slice(RankTensors& y);
    void receive_slice(Slice& slice);
    void restore_chunk(const Chunk& chunk);
    // After a failure: completes every open lane, so the exchange can serve the next call.
    void abandon_slices(std::vector<Slice>& slices) noexcept;
    // Layer l's output, the slice's columns of x: the taps and the feature sinks.
    void slice_output(std::uint32_t l, const Slice& slice);

    // ---- Head (forward/head.h) ------------------------------------------------------------------
    // From hn = rmsnorm(x, final_norm), computed by the last layer's residual step.
    void head(const RankTensors& hn, const ForwardColumns& columns, const ForwardLogits& out);

    const TextConfig& config_;
    std::array<Rank, 2> r_;
    int width_ = 1;
    ForwardCollectives tp_;
    ForwardBounds bounds_;
    // The executing call's columns and batch rows (T_ / B_ columns each), its envelope and the
    // tokens per row its Ops choose their route by (ForwardColumns::route_tokens; planning: 0).
    std::int32_t T_              = 1;
    std::int32_t B_              = 1;
    std::int32_t first_position_ = 0;
    std::uint32_t min_keys_      = 1;
    std::uint32_t max_keys_      = 1;
    std::uint32_t route_tokens_  = 0;
    ForwardTap* tap_             = nullptr;
    // The slice whose block is being issued, or null.
    Slice* slice_ = nullptr;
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
// `max_logit_columns` logit columns: the BF16 all-reduces of [hidden, T] of the calls that run
// without slices and rank 1's `peer_head_rows` FP32 logit rows (as BF16 words) gathered on rank 0,
// and on lane i the chunks' slices i (prefill_slice_widths).
[[nodiscard]] ops::HostExchange::Capacity host_exchange_capacity(std::int32_t hidden,
                                                                 std::int32_t peer_head_rows,
                                                                 std::int32_t max_tokens,
                                                                 std::int32_t max_logit_columns);

} // namespace ninfer::models::glimmer::execution
