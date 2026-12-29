#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "ninfer/ops/gdn_replay.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

inline constexpr std::int32_t kGdpKeyDim      = 128;
inline constexpr std::int32_t kGdpValueDim    = 64;
inline constexpr std::int32_t kGdpHouseholder = 3;

/**
 * Returns the transient arena capacity gated_delta_product requires for `heads` heads at every T
 * in the inclusive interval [min_tokens, max_tokens]; zero when the private implementation needs
 * no transient storage. Throws for an unsupported head count or an invalid interval.
 */
[[nodiscard]] std::size_t gated_delta_product_workspace_bytes(std::int32_t heads,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

/**
 * Op: gated_delta_product (Gated DeltaProduct, 3 Householder updates per token)
 *
 * Math / indexing (independently for every head h < H, t increasing from 0 to T-1; S_h is the
 * FP32 matrix state[:,:,h] with S_h[v,i] stored at state[i,v,h], i < 128 key, v < 64 value):
 *   g     = -exp(A_log[h]) * softplus(f32(a[h,t]) + dt_bias[h])
 *   beta_j = sigmoid(f32(b[j,h,t]))                                         (j < 3)
 *   kh_j  = k[:,j,h,t] / sqrt(sum_i k[i,j,h,t]^2 + 1e-6)
 *   qh    = q[:,h,t] / sqrt(sum_i q[i,h,t]^2 + 1e-6) * 128^-1/2
 *   S_h  <- exp(g) * S_h                                    (decay once per token)
 *   S_h  <- S_h + beta_j * (v[:,j,h,t] - S_h kh_j) kh_j^T   (j = 0, 1, 2 in order)
 *   out[:,h,t] = S_h qh
 *   softplus(x) = log(1 + exp(x)); sigmoid(x) = 1 / (1 + exp(-x)). The final S_h is the new
 *   state. q, k, v are the convolved and SiLU-activated projections, not normalized.
 *
 * Logical shapes:
 *   q [128,H,T]; k [128,3,H,T]; v [64,3,H,T]; a [H,T]; b [3,H,T]; A_log, dt_bias [H];
 *   state_in, state_out [128,64,H]; out [64,H,T]. H in {24, 12}, T >= 1.
 *
 * Supported domain:
 *   q, k, v, a, b, out contiguous BF16; A_log, dt_bias, states contiguous FP32.
 *
 * Numeric:
 *   The oracle evaluates the recurrence (output and final state) naively in FP64 from the
 *   represented inputs and the FP32 initial state. The BF16 out is promoted and compared directly
 *   with the FP64 output; the FP32 final state with the FP64 state. The master state stays FP32;
 *   operand, staging and accumulator precision, the chunked decomposition and reduction order are
 *   implementation choices.
 *
 * Effects:
 *   Writes all of out and of state_out. state_in and state_out are disjoint or exactly the same
 *   storage; no other operand overlaps either state or another operand.
 *
 * Workspace:
 *   Caller-owned transient storage reported by gated_delta_product_workspace_bytes, scoped to the
 *   call.
 *
 * Execution:
 *   Stream ordered on execution.stream; execution.multiprocessor_count may shape the launch. CUDA
 *   Graph capturable, no host synchronization.
 */
void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a,
                         const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                         WorkspaceArena& workspace, const Tensor& state_in, Tensor& state_out,
                         Tensor& out, DeviceExecutionView execution);

/**
 * Op: gated_delta_product_batch_update (one token for each of B state-pool slots)
 *
 * The recurrence of gated_delta_product for T = 1 on B independent rows; the B rows are the
 * column axis of every activation: q [128,H,B], k [128,3,H,B], v [64,3,H,B], a [H,B], b [3,H,B],
 * out [64,H,B] (BF16); A_log, dt_bias FP32 [H]; states FP32 [128,64,H,Slots]; source_slots and
 * destination_slots device I32 [B]. B in [1,8], H in {24, 12}. Row r starts from the slot
 * source_slots[r] and publishes its new state to destination_slots[r]; the two may be equal (in
 * place). Destination slots are distinct across rows and none is another row's source.
 *
 * Numeric: the oracle and criterion of gated_delta_product. Effects: writes out and the
 * destination slots only. Workspace: none. Execution: stream ordered on `stream`, CUDA Graph
 * capturable, no host synchronization.
 *
 * Launch contract: the kernel is a programmatic dependent of the kernel enqueued just before it
 * and loads the source state slots and both selectors while that kernel still runs; those must
 * therefore be complete before the preceding kernel starts (not written by it). The activations
 * and A_log, dt_bias are read after the dependency wait or are weights.
 */
void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                      const Tensor& a, const Tensor& b, const Tensor& A_log,
                                      const Tensor& dt_bias, Tensor& states,
                                      const Tensor& source_slots, const Tensor& destination_slots,
                                      Tensor& out, cudaStream_t stream);

/**
 * Op: gated_delta_product_replay_record (MTP verification without state writes)
 *
 * Evaluates B independent rows of the gated_delta_product recurrence over W columns each, from
 * the slots initial_slots[r] of states, without writing any state. Shapes (the Householder index
 * j folds into the leading axis so that every operand stays four-dimensional):
 *   q BF16 [128,H,W,B]; k BF16 [384,H,W,B] with k[128j+i,h,w,r] = component i of k_j;
 *   v BF16 [192,H,W,B] with v[64j+i,h,w,r] = component i of v_j; a BF16 [H,W,B];
 *   b BF16 [3,H,W,B]; A_log, dt_bias FP32 [H]; states FP32 [128,64,H,Slots];
 *   valid_columns empty (every row dense) or device I32 [B] with values in [1,W];
 *   initial_slots device I32 [B] in [0,Slots); out BF16 [64,H,W,B].
 *   W in [2,32], B in [1,8], H in {24, 12}.
 *
 * Records (the GdnReplayRecords layer planes with qk_heads = value_heads = 3H): for every valid
 * column, key_record BF16 [128,3H,W,B] and value_record BF16 [64,3H,W,B] receive bit copies of k
 * and v (record head 3h+j holds k_j, v_j of head h), and gate_record FP32 [2,3H,W,B] receives
 * {g_j, beta_j} for record head 3h+j, where g_0 is the FP32 g the recurrence applies, g_1 = g_2 =
 * +0, and beta_j is the FP32 beta_j it applies. The invalid record suffix is unchanged; the invalid
 * out suffix is exact BF16 zero.
 *
 * Numeric: valid outputs are bit-identical to gated_delta_product_batch_update applied column by
 * column from the same initial state and represented inputs. Effects: writes out and the valid
 * record prefix only; inputs, states, records and out are pairwise disjoint. Workspace: none.
 * Execution: stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 *
 * Launch contract: as gated_delta_product_batch_update, for the states at initial_slots,
 * initial_slots and valid_columns.
 */
void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                       const Tensor& a, const Tensor& b, const Tensor& A_log,
                                       const Tensor& dt_bias, const Tensor& states,
                                       const Tensor& valid_columns, const Tensor& initial_slots,
                                       Tensor& key_record, Tensor& value_record,
                                       Tensor& gate_record, Tensor& out, cudaStream_t stream);

/**
 * Prepared Op: gdp_replay_fold
 *
 * Replays each row's [0,commit_columns) record prefix (written by gated_delta_product_replay_record
 * and gdp_conv_silu) across every registered GDP layer into the row's destination slot.
 * rows[b] maps to physical record row b; rows.size() is in [1, records.spec.record_capacity].
 * Slots are in [0, states.spec.slot_count); a row may be in place; destinations are distinct and
 * none is another active row's source. commit_columns is in [0, records.spec.width]; zero is a
 * strict no-op for the row (nothing read, nothing written).
 *
 * For a positive extent, the recurrent state of the destination slot is bit-identical to the state
 * gated_delta_product_batch_update publishes after the same commit_columns columns from the
 * source slot with the same represented inputs, and the convolution history becomes
 * tail_3(old_history || conv_record[0:commit_columns]), bit for bit.
 *
 * Geometry: records.spec has qk_heads = value_heads = 3H, key_dim 128, value_dim 64,
 * conv_channels 704H, width in [2,32]; states.spec has the same layer count, value_heads H,
 * key_head_dim 128, value_head_dim 64, conv_channels 704H, conv_width 3, BF16 convolution history.
 * H in {24, 12}, any positive layer count. Construction validates the immutable geometry, layout,
 * address ranges and disjointness once; execute() validates rows only. Bound addresses must stay
 * valid for the plan lifetime; CUDA Graph capture copies row descriptors by value. No workspace or
 * device allocation; stream ordered, no host synchronization.
 */
class GdpReplayFoldPlan {
public:
    GdpReplayFoldPlan(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states);

    void execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const;

private:
    GdnReplayRecords records_;
    LinearAttentionStateAllLayersView states_;
};

/**
 * Op: gdp_conv_silu (depthwise causal convolution of width 4 with SiLU on the q|k|v channels)
 *
 * Math / indexing (channel c < C, column w < W, row r < B):
 *   u[c,-3..-1] = conv_states[c,0..2,source_slots[r]] (oldest first); u[c,w] = x[c,w,r]
 *   y[c,w,r]    = bf16( silu( sum_{j<4} f32(weight[c,j]) * f32(u[c,w-3+j]) ) )
 *   silu(x) = x / (1 + exp(-x)). Rows of y are written in order to q_out [0,128H),
 *   k_out [128H,512H) and v_out [512H,704H).
 *
 * Logical shapes:
 *   x [C,W,B] (the q|k|v rows of the GDP input projection); weight [C,4] (ne0 = C, the layout
 *   of causal_conv1d_silu); conv_states [C,3,Slots]; source_slots, destination_slots device
 *   I32 [B];
 *   conv_record [C,W,B] or null; q_out [128H,W,B]; k_out [384H,W,B]; v_out [192H,W,B].
 *   C = 704H with H in {24, 12} (16896 | 8448); W >= 1; B in [1,8].
 *
 * Supported domain:
 *   Every tensor contiguous BF16 and 16-byte aligned, except the I32 selectors (4-byte aligned).
 *   Selector values lie in [0,Slots) (device data, not validated on the host).
 *
 * Numeric:
 *   The oracle evaluates y naively in FP64 from the represented inputs; the BF16 outputs are
 *   compared with it. Accumulator precision is an implementation choice.
 *
 * Effects:
 *   Writes all of q_out, k_out, v_out. With commit_state, slot destination_slots[r] receives the
 *   last 3 columns of [conv_states[:,:,source_slots[r]] | x[:,:,r]] (destination may equal source;
 *   destinations distinct and none another row's source); without it, no state is written and
 *   destination_slots is not read. A non-null conv_record receives a bit copy of x. No operand
 *   overlaps another.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 *   Launch contract: a programmatic dependent of the kernel enqueued just before it that loads
 *   both selectors and the source histories while that kernel still runs; those must be complete
 *   before the preceding kernel starts (not written by it). x is read after the dependency wait.
 */
void gdp_conv_silu(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                   const Tensor& source_slots, const Tensor& destination_slots, bool commit_state,
                   Tensor* conv_record, Tensor& q_out, Tensor& k_out, Tensor& v_out,
                   cudaStream_t stream);

// Record planes of one layer for gdp_decode_layer (verification); views of GdnReplayRecords.
struct GdpLayerRecords {
    Tensor& conv;  // BF16 [704H,W,B]
    Tensor& key;   // BF16 [128,3H,W,B]
    Tensor& value; // BF16 [64,3H,W,B]
    Tensor& gate;  // FP32 [2,3H,W,B]
};

/**
 * Op: gdp_decode_layer (one GDP layer of decode or verification in one launch)
 *
 * Math / indexing:
 *   The composition, bit for bit, of
 *     gdp_conv_silu(x, conv_weight, conv_states, source_slots, destination_slots,
 *                   commit_state = (records == null), records ? &records->conv : null, q, k, v);
 *     records == null: gated_delta_product_batch_update(q, k, v, a, b, A_log, dt_bias, states,
 *                        source_slots, destination_slots, o)                    (W = 1)
 *     records != null: gated_delta_product_replay_record(q, k, v, a, b, A_log, dt_bias, states,
 *                        valid_columns, source_slots, records->key, records->value,
 *                        records->gate, o)                                        (W in [2,32])
 *     gdp_output_gate_norm(o, z, norm_weight, eps, y);
 *   q, k, v and o are not materialized.
 *
 * Logical shapes:
 *   x [704H,W,B]; conv_weight [704H,4]; conv_states [704H,3,Slots]; a [H,W,B]; b [3,H,W,B];
 *   z [64H,W,B]; A_log, dt_bias [H]; norm_weight [64H]; states [128,64,H,Slots];
 *   source_slots, destination_slots I32 [B]; valid_columns empty or I32 [B]; y [64H,W,B].
 *   H in {24, 12}, B in [1,8].
 *
 * Supported domain, Numeric, Effects:
 *   Those of the composed Ops; destination_slots is read only when records == null.
 *   x, a, b and z may be row blocks of one wider matrix: each column is contiguous, and column
 *   (w, r) starts w + W r strides after the first (the stride is that operand's own). The other
 *   operands are contiguous.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization. Launch contract:
 *   as gated_delta_product_batch_update and gdp_conv_silu (states, histories, selectors and
 *   valid_columns complete before the preceding kernel starts).
 */
void gdp_decode_layer(const Tensor& x, const Tensor& conv_weight, Tensor& conv_states,
                      const Tensor& a, const Tensor& b, const Tensor& z, const Tensor& A_log,
                      const Tensor& dt_bias, const Tensor& norm_weight, float eps, Tensor& states,
                      const Tensor& source_slots, const Tensor& destination_slots,
                      const Tensor& valid_columns, const GdpLayerRecords* records, Tensor& y,
                      cudaStream_t stream);

/**
 * Op: gdp_output_gate_norm (gate, then grouped RMSNorm)
 *
 * Math / indexing (d < 64, h < H, t < T):
 *   m[d]      = f32(o[d,h,t]) * silu(f32(z[d,h,t]))
 *   y[64h+d,t] = bf16( m[d] / sqrt((1/64) sum_d m[d]^2 + eps) * f32(weight[64h+d]) )
 *
 * Logical shapes:
 *   o, z [64,H,T]; weight [64H]; y [64H,T]. H >= 1, T >= 1.
 *
 * Supported domain:
 *   All tensors contiguous BF16 and 4-byte aligned; eps finite and positive.
 *
 * Numeric:
 *   The oracle evaluates the formula in FP64 from the represented inputs; y is compared with it.
 *   m is not rounded. Reduction order and private precision are implementation choices.
 *
 * Effects:
 *   Writes all of y; y overlaps no input.
 *
 * Workspace:
 *   None.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable, no host synchronization.
 */
void gdp_output_gate_norm(const Tensor& o, const Tensor& z, const Tensor& weight, float eps,
                          Tensor& y, cudaStream_t stream);

} // namespace ninfer::ops
