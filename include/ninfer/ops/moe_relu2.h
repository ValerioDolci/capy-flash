#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight_view.h"
#include "ninfer/ops/moe_bank.h"
#include "ninfer/ops/moe_grouped.h"
#include "ninfer/ops/moe_slots.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Routed experts with a squared ReLU of a capped pre-activation and no gate (Mistral 5): each
// expert is two mxfp4 matrices, W1 [I, H] (up) and W2 [H, I] (down), with A16 activations (BF16,
// never quantized). The same per-position formula is computed over whole layer banks
// (moe_bank_relu2), over the slots of an expert cache for decode windows (moe_slots_relu2) and over
// those slots grouped by expert for any width (moe_grouped_relu2). Each writes an FP32 partial;
// the routed output of the block is the sum of the partials (banks, devices and the CPU part).
//
// Weights: mxfp4_e2m1_g32_ue8m0 in block_scale_k32_v1,
//   W[n,c] = e2m1(code[n,c]) * 2^(s[n,c/32] - 127),
// code[n,c] in the low nibble of byte c/2 of row n for even c, in its high nibble for odd c; the
// scale words s are in [2, 252], so every weight is +-0 or an exact normal BF16 number.

// The geometry of a relu² routed-expert layer: hidden width H, expert intermediate width I,
// routed experts E and experts per token K (top-k).
struct Relu2ExpertGeometry {
    std::int32_t hidden = 0, intermediate = 0, experts = 0, top_k = 0;

    // Bytes of one expert's four planes, its row blocks of the layer's up and down banks: the
    // codes [I, H/2] and scales [I, H/32] of W1, the codes [H, I/2] and scales [H, I/32] of W2.
    [[nodiscard]] constexpr std::int64_t up_code_bytes() const noexcept {
        return static_cast<std::int64_t>(intermediate) * hidden / 2;
    }

    [[nodiscard]] constexpr std::int64_t up_scale_bytes() const noexcept {
        return static_cast<std::int64_t>(intermediate) * hidden / 32;
    }

    [[nodiscard]] constexpr std::int64_t down_code_bytes() const noexcept {
        return static_cast<std::int64_t>(hidden) * intermediate / 2;
    }

    [[nodiscard]] constexpr std::int64_t down_scale_bytes() const noexcept {
        return static_cast<std::int64_t>(hidden) * intermediate / 32;
    }

    [[nodiscard]] constexpr std::int64_t expert_bytes() const noexcept {
        return up_code_bytes() + up_scale_bytes() + down_code_bytes() + down_scale_bytes();
    }

    friend constexpr bool operator==(const Relu2ExpertGeometry&,
                                     const Relu2ExpertGeometry&) = default;
};

// Mistral 5 Nano: hidden 768 (the latent after moe/down), 512 experts of width 4096, top-10.
inline constexpr Relu2ExpertGeometry kMoeM5Nano{768, 4096, 512, 10};
static_assert(kMoeM5Nano.expert_bytes() == 3'342'336);

// Order of the bytes in the W2 planes of an expert, the same bytes per plane in both.
enum class Relu2DownLayout : std::uint8_t {
    // By rows (outputs), as the artifact stores the bank. No Op reads it: a bank mapped from the
    // artifact is turned on its way to the GPUs.
    RowMajor,
    // By neurons (src/ops/moe_relu2/neuron_major.h): the CPU executor, moe_slots_relu2 and the
    // narrow calls of the other two Ops read the weights of the active neurons only.
    NeuronMajor,
};

// The stacked weights of one bank: E' experts with contiguous global ids
// [first_expert, first_expert + E'). Both views are rank-2 matrices covering one contiguous range
// of whole rows of one mxfp4 (block_scale_k32_v1) parent:
//   up   [E'*I, H]: rows [e'*I, (e'+1)*I) are expert e''s W1
//   down [E'*H, I]: rows [e'*H, (e'+1)*H) are expert e''s W2
// H, I and E' are read from the view shapes: H = up.shape[1], I = down.shape[1],
// E' = down.shape[0] / H, and up.shape[0] must equal E' * I. With NeuronMajor down planes the bytes
// of an expert's rows hold its W2 in that order.
struct MoeBankRelu2 {
    const WeightView& up;
    const WeightView& down;
    std::int32_t first_expert   = 0;
    Relu2DownLayout down_layout = Relu2DownLayout::NeuronMajor;
};

/**
 * Workspace bytes of moe_bank_relu2 for every T in [1, max_tokens] with `top_k` positions per
 * token and expert intermediate width I = `intermediate`.
 */
[[nodiscard]] std::size_t moe_bank_relu2_workspace_bytes(std::int32_t top_k,
                                                         std::int32_t intermediate,
                                                         std::int32_t max_tokens);

/**
 * Op: relu² routed experts of one mxfp4 bank, FP32 partial
 *
 * Math / indexing, per token t < T and position j < k, with e = ids[j,t] and
 * b = e - bank.first_expert:
 *   (t,j) is in the bank iff 0 <= b < E' (ids outside, including -1, contribute nothing)
 *   W1 = up rows [b*I, (b+1)*I), W2 = down rows [b*H, (b+1)*H), exact values of the format
 *   a   = W1 . x[:,t]                                   [I]
 *   h   = BF16( relu(16 * tanh(a / 16))^2 )             [I]
 *   o   = W2 . h                                        [H]
 *   S[:,t] = sum over j with (t,j) in the bank, in increasing j, of weights[j,t] * o_j
 *            (+0 when no (t,j) of the token is in the bank)
 *   Store: partial[:,t] = S[:,t]
 *   Accumulate: partial[:,t] = fl32(partial[:,t] + S[:,t])
 * An expert repeated in a token row counts with each of its weights.
 *
 * Logical shapes: x BF16 [H,T]; ids I32 [k,T] (global expert ids, -1 = none, as written by
 *   moe_sigmoid_route); weights FP32 [k,T]; partial FP32 [H,T]; bank as MoeBankRelu2.
 * Supported domain: (H, I) = (kMoeM5Nano.hidden, kMoeM5Nano.intermediate); T >= 1;
 *   1 <= k <= 64; E' >= 1; first_expert >= 0; bank.down_layout NeuronMajor; contiguous tensors,
 *   x 16-byte aligned; scale words in [2, 252]; both parents resident on the stream's device or in
 *   mapped page-locked host memory it reads in place.
 * Numeric (A16): h is the one semantic rounding (BF16, round to nearest even), the input of W2;
 *   a and o are FP32 accumulations over the exact weights and the represented BF16 activations,
 *   not rounded; the activation is evaluated in FP32 from a; S is the FP32 sum of the FP32
 *   products weights[j,t] * o_j in top-k order. Deterministic and bit-reproducible for given
 *   inputs, T and room in the workspace; Accumulate adds exactly the S that Store would write.
 *   FP64 oracle from the exact weights and the represented input, with the BF16 rounding of h.
 *   A call runs in passes of as many columns as the workspace holds. A narrow pass sums o over the
 *   active neurons alone (h > 0) and a wide one over all of them, in two orders: P columns are
 *   narrow when P <= kMoeSlotsMaxTokens or P * k <= 4 E'. The bits of a column do not depend on the
 *   other columns, only on which of the two its pass is.
 * Effects: writes `partial` only (every element in Store mode); `partial` must not overlap the
 *   inputs, the weights or the workspace.
 * Workspace: at least moe_bank_relu2_workspace_bytes(k, I, T) bytes of `workspace`; no state
 *   between calls.
 * Execution: stream ordered, no host synchronization, CUDA Graph capturable (ids and weights are
 *   read at execution; the launch is sized from T and the view shapes).
 */
void moe_bank_relu2(const Tensor& x, const Tensor& ids, const Tensor& weights,
                    const MoeBankRelu2& bank, MoeBankOutput mode, Tensor& partial,
                    WorkspaceArena& workspace, cudaStream_t stream);

// One GPU's relu² slot pool (every layer's slots). A slot holds one routed expert of geometry
// (H, I) in four planes, the expert's row blocks of its layer banks:
//   up_codes    [I, H/2] bytes of W1 codes      up_scales   [I, H/32] UE8M0 words
//   down_codes  [I, H/2] bytes of W2 codes      down_scales [I/32, H] UE8M0 words
// the down planes in the NeuronMajor order.
// Plane q of slot s begins at q.base + s * q.stride. Code planes need 16-byte aligned bases and
// strides, scale planes 4-byte, and 16-byte too for moe_relu2_expert_copy. A stored bank seen as a
// pool (slot = expert id) may hold its W2 planes RowMajor, for the copy that turns them.
struct Relu2SlotPool {
    MoeSlotPlane up_codes, up_scales, down_codes, down_scales;
    std::int32_t slots          = 0;
    Relu2DownLayout down_layout = Relu2DownLayout::NeuronMajor;
};

// One layer's view: its geometry and, in slot_table I32 [N], the slot of routed expert e < N in
// the pool or -1 (not on this GPU). N is the layer's E for moe_grouped_relu2, any N >= 1 for
// moe_slots_relu2, where an id >= N is not resident.
struct Relu2SlotsLayer {
    Relu2ExpertGeometry geometry;
    Tensor slot_table;
};

/**
 * Workspace bytes of moe_slots_relu2 at `geometry` for every T in [1, max_tokens].
 */
[[nodiscard]] std::size_t moe_slots_relu2_workspace_bytes(const Relu2ExpertGeometry& geometry,
                                                          std::int32_t max_tokens);

/**
 * Op: relu² routed experts over the experts resident in a slot pool, decode windows
 *
 * Math / indexing, per token t < T and position k < K, with e = routed_ids[k,t]:
 *   s(k,t) = slot_table[e] if 0 <= e < N and 0 <= slot_table[e] < pool.slots, else none
 *   W1(s), W2(s) = the exact values of slot s's planes (format as moe_bank_relu2)
 *   partial[:,t] = sum over k with s(k,t), in increasing k, of routed_weights[k,t] *
 *                  W2(s) . BF16( relu(16 * tanh(W1(s) . x[:,t] / 16))^2 )
 *   Store: out[:,t] = partial[:,t]; Accumulate: out[:,t] = fl32(out[:,t] + partial[:,t]).
 * Positions without a slot contribute nothing (missing experts are computed by the caller, e.g.
 * the CPU executor); a token, or the whole call, without any resident expert gets 0 (Store) or
 * keeps `out` (Accumulate). An expert repeated in a token row counts with each of its weights.
 *
 * Logical shapes, with (H, I, E, K) = layer.geometry: x BF16 [H,T]; routed_ids I32 [K,T];
 *   routed_weights FP32 [K,T]; out FP32 [H,T]; slot_table [N], 1 <= N <= 2^30.
 * Supported domain: layer.geometry == kMoeM5Nano; 1 <= T <= kMoeSlotsMaxTokens; pool.slots >= 1
 *   and pool.down_layout NeuronMajor; plane alignment as Relu2SlotPool; slot scale words in
 *   [2, 252].
 * Numeric (A16, as moe_bank_relu2): the BF16 rounding of h is the one semantic rounding; FP32
 *   accumulation of both products over the exact weights; the partial is the FP32 sum over k in
 *   top-k order (deterministic, bit-reproducible, and independent of which slot holds an
 *   expert). The bits of a narrow call of moe_bank_relu2. FP64 oracle as moe_bank_relu2.
 * Effects: writes `out` only; must not overlap any input or the workspace.
 * Workspace: moe_slots_relu2_workspace_bytes(geometry, T) bytes of `workspace`, no state between
 *   calls.
 * Execution: stream ordered, no host synchronization, CUDA Graph capturable (table, slots and
 *   ids are read at execution).
 */
void moe_slots_relu2(const Tensor& x, const Tensor& routed_ids, const Tensor& routed_weights,
                     const Relu2SlotsLayer& layer, const Relu2SlotPool& pool, MoeSlotsOutput mode,
                     Tensor& out, WorkspaceArena& workspace, cudaStream_t stream);

// Columns of one piece of moe_grouped_relu2, a multiple of kMoeGroupedChunkColumns. Every piece
// reads the weights of all its experts again: on NemoChonk's prefill (512 experts, top-10) 4096
// columns take 18 to 20 % less kernel time per column than 2048; wider pieces gain nothing more and
// need more workspace.
inline constexpr std::int32_t kMoeGroupedRelu2Columns = 4096;
static_assert(kMoeGroupedRelu2Columns % kMoeGroupedChunkColumns == 0);

/**
 * Workspace bytes of moe_grouped_relu2 at `geometry` for every T in [1, max_tokens].
 */
[[nodiscard]] std::size_t moe_grouped_relu2_workspace_bytes(const Relu2ExpertGeometry& geometry,
                                                            std::int32_t max_tokens);

/**
 * Op: relu² routed experts over the experts of a slot pool, grouped by expert (any width)
 *
 * Math / indexing: as moe_slots_relu2 with MoeSlotsOutput::Store, with N = E:
 *   out[:,t] = partial[:,t]   (0 for a token without any resident expert)
 * A call wider than kMoeGroupedRelu2Columns runs in pieces of that width, each the up projection,
 * the down projection and the merge; bit-identical to calling the pieces separately.
 *
 * Logical shapes, with (H, I, E, K) = layer.geometry: x BF16 [H,T]; routed_ids I32 [K,T];
 *   routed_weights FP32 [K,T]; out FP32 [H,T]; slot_table [E].
 * Supported domain: layer.geometry == kMoeM5Nano; T >= 1; 1 <= pool.slots and
 *   pool.slots * H < 2^31; pool.down_layout NeuronMajor; every plane's stride at least its
 *   per-expert bytes and a multiple of 16; slot scale words in [2, 252].
 * Numeric: as moe_bank_relu2, a piece of T <= kMoeSlotsMaxTokens or T * K <= 4 E columns being
 *   narrow (the bits of moe_slots_relu2); deterministic and independent of the slot that holds an
 *   expert and of the grouping order.
 * Effects: writes `out` only; must not overlap any input or the workspace.
 * Workspace: moe_grouped_relu2_workspace_bytes(geometry, T) bytes of `workspace`, no state
 *   between calls.
 * Execution: stream ordered, no host synchronization, CUDA Graph capturable (the grid is sized
 *   from T; the slot table is read at execution).
 */
void moe_grouped_relu2(const Tensor& x, const Tensor& routed_ids, const Tensor& routed_weights,
                       const Relu2SlotsLayer& layer, const Relu2SlotPool& pool, Tensor& out,
                       WorkspaceArena& workspace, cudaStream_t stream);

/**
 * moe_grouped_relu2 that reports each piece: a call wider than kMoeGroupedRelu2Columns calls
 * `piece_done` on the host, in column order, right after enqueuing the merge of each piece, so the
 * caller can enqueue work on the final columns while later pieces run; a narrower call reports
 * [0, T) once. Same results as moe_grouped_relu2.
 */
void moe_grouped_relu2(const Tensor& x, const Tensor& routed_ids, const Tensor& routed_weights,
                       const Relu2SlotsLayer& layer, const Relu2SlotPool& pool, Tensor& out,
                       WorkspaceArena& workspace, cudaStream_t stream,
                       const MoeGroupedPieceDone& piece_done);

} // namespace ninfer::ops
