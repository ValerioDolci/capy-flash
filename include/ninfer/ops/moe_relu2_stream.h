#pragma once

// ninfer::ops - copies of the relu² routed experts (moe_relu2.h) from a stored bank into device
// slots by the SMs, and the prefill streaming built on them, planned on the device from the call's
// own routing.
//
// A prefill chunk routes its tokens very unevenly over a layer's experts (Mistral 5 Nano, 8192
// tokens of text: on average 93 of the 512 experts get no token, half of them fewer than 34). An
// expert backend that streams a layer's non-resident experts into a ring of device slots before
// the expert kernel therefore copies many experts it never uses, or that the CPU would compute in
// less time than their copy takes. The two Ops below decide from the routing itself, right after
// the router, without a host round trip:
//   * moe_relu2_stream_plan counts each expert's routes, chooses the experts the host computes
//     (the least routed ones, while the host's estimated time stays within the copy time of the
//     rest) and writes the layer's slot table and the list of experts to copy;
//   * moe_relu2_stream_copy copies the listed experts from the host-mapped banks into the ring
//     with loads issued by the SMs, so they share the PCIe link with the copy engine instead of
//     queueing in front of its transfers (a host-staged exchange then does not wait behind a
//     layer of experts). The copies come in groups, each with its own slot table, so the expert
//     kernel of a group can run while the next group copies;
//   * moe_relu2_stream_merge adds a group's FP32 partial into the layer's.
//
// moe_relu2_expert_copy and moe_relu2_pick_copy copy experts chosen elsewhere: the fills of an
// expert cache (a list known to the host) and the picks of a miss split (a list in device memory).
// The three copies read a host bank whose down planes are NeuronMajor (Relu2DownLayout), as the CPU
// executor of the missing experts reads them, and write slots by rows.

#include "core/tensor.h"
#include "ninfer/ops/moe_relu2.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::ops {

// The host share's cost model, in microseconds: the host computes its experts while a GPU copies
// its experts and then runs the layer's expert kernel, so the host's time is bounded by both.
struct Relu2StreamCost {
    float host_expert  = 0.0F; // per expert the host computes
    float host_token   = 0.0F; // per routed token of such an expert
    float link         = 0.0F; // per expert copied to one GPU
    float device_route = 0.0F; // per route a GPU's expert kernel computes
};

// One GPU's plan of a streamed layer.
struct Relu2StreamPlan {
    // Expert e belongs to the GPU e % partitions; this GPU streams the partition `partition`.
    std::int32_t partitions = 1;
    std::int32_t partition  = 0;
    // The ring: pool slots [ring_first, ring_first + ring_slots), at least the partition's
    // experts.
    std::int32_t ring_first = 0;
    std::int32_t ring_slots = 0;
    // The host computes the least-routed experts (cost model below); false: none.
    bool host_share = false;
    Relu2StreamCost cost;
    // Copy groups, 1 to kRelu2StreamMaxGroups.
    std::int32_t groups = 1;
    // Plan every expert as routed (c(e) = 1 for all e; `ids` is not read and may be empty):
    // the plan of a layer issued before its routing is known (a copy ahead). No host share.
    bool every_expert = false;
};

inline constexpr std::int32_t kRelu2StreamMaxGroups = 4;

// Layout of a plan (I32 words, device memory): the header, then the ids of the experts to copy.
inline constexpr std::int32_t kRelu2StreamCopies      = 0; // experts copied to this GPU
inline constexpr std::int32_t kRelu2StreamHostExperts = 1; // experts the host computes
inline constexpr std::int32_t kRelu2StreamRouted      = 2; // experts with at least one route
inline constexpr std::int32_t kRelu2StreamHostRoutes  = 3; // routes of the host's experts
inline constexpr std::int32_t kRelu2StreamGroupEnds   = 4; // [kRelu2StreamMaxGroups] copy ends
inline constexpr std::int32_t kRelu2StreamHeader      = 8;
inline constexpr std::int32_t kRelu2StreamPlanWords   = kRelu2StreamHeader + 512;

/**
 * Op: plan of one layer's streamed prefill call
 *
 * Math, with E = 512, P = plan.partitions, c(e) = |{(j,t) : j < K, t < T, ids[j,t] == e}| (ids
 * outside [0, E), including -1, count for no expert):
 *   R = {e : c(e) >= 1}, ordered by (c(e), e) ascending.
 *   Host share H: the longest prefix of R in that order such that
 *     sum over e in H of (cost.host_expert + cost.host_token * c(e))
 *       <= max over p < P of (cost.link * |R_p \ H| + cost.device_route * sum over e in
 *          R_p \ H of c(e)),   R_p = {e in R : e % P == p},
 *   when plan.host_share; H = {} otherwise. The bound counts every expert of R \ H as copied
 *   (whatever is resident), so H depends on `ids` alone: GPUs that plan the same routing take the
 *   same H.
 *   Copies: the e in R \ H with e % P == plan.partition that are not resident (`resident` given
 *   and resident[e] >= 0), ascending; the i-th (copy rank i of n) goes to ring slot
 *   plan.ring_first + i and to copy group g(i) = floor(i * G / n), G = plan.groups.
 *   slot_table (I32 [E], group 0): resident[e] for the resident ones, ring_first + i for the
 *   copies of group 0, -1 for every other e. group_tables (I32 [(G - 1) * E], groups 1..G-1,
 *   when G > 1): ring_first + i for the copies of that group, -1 for every other e.
 *   host_table[e] (I32 [E], when given): -1 for e in H, 0 otherwise (the residency the host's
 *   publish reads: the host computes the routes of H, on every partition).
 *   plan_out (I32 [kRelu2StreamPlanWords]): [kRelu2StreamCopies] = the copies n,
 *   [kRelu2StreamGroupEnds + g] = ceil((g + 1) * n / G) for g < G (n for the others: group g
 *   copies [end of g - 1, end of g)), [kRelu2StreamHeader + i] = the i-th copied expert, the
 *   other header words as named above.
 *   With plan.every_expert, c(e) = 1 for every e (R = every expert) and `ids` is not read.
 * Logical shapes: ids I32 [K,T] (moe_sigmoid_route's; any, even empty, with every_expert),
 *   resident I32 [E] or null.
 * Supported domain: E = kMoeM5Nano.experts; T >= 1, K * T < 2^22; 1 <= P <= 2,
 *   0 <= partition < P, ring_slots >= ceil(E / P); non-negative costs;
 *   1 <= G <= kRelu2StreamMaxGroups; distinct buffers.
 * Numeric: integer counts; the host share's sums in FP32 (each product, then each sum,
 *   rounded), in the order above, by one thread: deterministic.
 * Effects: writes slot_table, group_tables, host_table and plan_out only.
 * Execution: one CTA, stream ordered, no host synchronization, CUDA Graph capturable (ids and
 *   resident are read at execution).
 */
void moe_relu2_stream_plan(const Tensor& ids, const std::int32_t* resident,
                           const Relu2StreamPlan& plan, std::int32_t* slot_table,
                           std::int32_t* group_tables, std::int32_t* host_table,
                           std::int32_t* plan_out, cudaStream_t stream);

/**
 * Op: copy of one group of the planned experts into the ring
 *
 * Math: for i in [b, c), b = 0 for group 0 else plan_out[kRelu2StreamGroupEnds + group - 1],
 *   c = plan_out[kRelu2StreamGroupEnds + group], e = plan_out[kRelu2StreamHeader + i], each of
 *   the four planes q (up codes, up scales, down codes, down scales, kMoeM5Nano's bytes):
 *     pool.q.base + (ring_first + i) * pool.q.stride  <-  bank.q.base + e * bank.q.stride
 *   the up planes byte for byte, the down planes from the NeuronMajor to the RowMajor order.
 * Logical shapes: `bank` the layer's stored experts as a slot pool (slot = expert id, in mapped
 *   page-locked host memory or on the device), `pool` this GPU's slot pool.
 * Supported domain: c <= pool.slots - ring_first; every plane base and stride 16-byte aligned;
 *   bank.down_layout NeuronMajor and pool.down_layout RowMajor; 0 <= group <
 *   kRelu2StreamMaxGroups; 1 <= blocks <= 1024.
 * Effects: writes the n ring slots only.
 * Execution: `blocks` CTAs of 128 threads, each with at most 6 KiB of the bank in flight; stream
 *   ordered (plan_out read at execution), CUDA Graph capturable. Launch it on a high-priority
 *   stream to take SMs as the kernels beside it retire.
 */
void moe_relu2_stream_copy(const std::int32_t* plan_out, const Relu2SlotPool& bank,
                           const Relu2SlotPool& pool, std::int32_t ring_first, std::int32_t group,
                           std::int32_t blocks, cudaStream_t stream);

/**
 * Op: copy of picked experts into the first slots of a pool
 *
 * As moe_relu2_stream_copy with the experts e = picks[i], i in [0, *count), into slot i of `pool`:
 * `picks` and `count` are in device memory, read at execution.
 */
void moe_relu2_pick_copy(const std::int32_t* picks, const std::int32_t* count,
                         const Relu2SlotPool& bank, const Relu2SlotPool& pool, std::int32_t blocks,
                         cudaStream_t stream);

// One expert of moe_relu2_expert_copy: where its planes are (up codes, up scales, down codes, down
// scales) in host memory the device reads in place, and in the slot that receives them.
struct Relu2ExpertCopy {
    std::array<const void*, 4> bank{};
    std::array<void*, 4> slot{};
};

inline constexpr std::int32_t kRelu2CopyMaxExperts = 16;

/**
 * Op: copy of listed experts into their slots
 *
 * As moe_relu2_stream_copy for the experts of a host list, read at the call: every plane by its own
 * address, 16-byte aligned, the down planes NeuronMajor in the bank and RowMajor in the slot.
 * Supported domain: at most kRelu2CopyMaxExperts experts (none: nothing is launched);
 *   1 <= blocks <= 1024.
 */
void moe_relu2_expert_copy(std::span<const Relu2ExpertCopy> experts, std::int32_t blocks,
                           cudaStream_t stream);

/**
 * Op: merge of a copy group's partial
 *
 * Math: partial[i] = fl32(partial[i] + part[i]) for every element.
 * Logical shapes: partial and part FP32 of the same shape, contiguous, distinct.
 * Execution: stream ordered, CUDA Graph capturable.
 */
void moe_relu2_stream_merge(Tensor& partial, const Tensor& part, cudaStream_t stream);

} // namespace ninfer::ops
