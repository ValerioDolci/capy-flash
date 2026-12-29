#pragma once
#include "models/vision/prefill_session.h"
#include "models/mistral5/program/internal.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/softmax_attention.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/round_buffers.h"
#include "models/mistral5/state/decoder_state.h"
#include "models/mistral5/state/kv_view.h"
#include "models/mistral5/program/prompt_types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace ninfer::models::mistral5::execution {

using mistral5::PreparedPromptData;

struct ExecutionCore {
    DeviceContext& device;
    const execution::ProgramParameters& parameters;
    WorkspaceArena& work;
    LinearAttentionStatePool& linear_attention;
    const GdnReplayRecords* replay_records;
    mistral5::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    // Tensor-parallel width 2 only: rank 1's operands, which every Text call built from this core
    // (prefill, forced tokens, ordinary decode) drives in lockstep, and the bridge that enrolls
    // rank 1's stream in a decode-graph capture.
    const TpExecution* tp                     = nullptr;
    const DecodeGraphPeerBridge* graph_bridge = nullptr;
    // Rank 0's pools (Main and MTP).
    const DecoderState* decoder = nullptr;
    // Rank 0's routed stream of the Text forward (null: the serial order).
    execution::RoutedLane* routed = nullptr;
    // Rank 0's routed-expert backend (null: moe_bank_relu2 on the layer banks).
    const execution::RankExperts* experts = nullptr;
};

struct PrefillContext {
    ExecutionCore execution;
    mistral5::PagedKVCacheView text_kv;
    mistral5::PagedKVCacheView mtp_kv;
    const mistral5::PagedKVCache& text_cache;
    const mistral5::PagedKVCache* mtp_cache;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t state_source_slot      = 0;
    std::int32_t state_destination_slot = 0;
    std::uint32_t mtp_proposal_extent   = 0;
    // Tensor-parallel width 2 under MTP: rank 1's column of the StateImage rank 0's
    // `rewrite_checkpoint_hidden` names (the same slot of rank 1's mirror pool).
    Tensor* peer_rewrite_checkpoint_hidden = nullptr;
    // The prompt's rewrite execution frontiers (TextContext::set_prefill_rewrite_frontiers).
    std::span<const std::uint32_t> rewrite_frontiers;
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const mistral5::PagedKVCache& text_cache;
    mistral5::OrdinaryDecodeState& frame;
    const mistral5::OrdinaryDecodeIngress& host_ingress;
    mistral5::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // Tensor-parallel width 2 only: rank 1's frame, which receives the same host ingress record.
    mistral5::OrdinaryDecodeState* peer_frame = nullptr;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const mistral5::PagedKVCache& text_cache;
    const mistral5::PagedKVCache& mtp_cache;
    mistral5::MtpDecodeState& frame;
    const mistral5::MtpDecodeIngress& host_ingress;
    mistral5::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // Tensor-parallel width 2 only: rank 1's frame, which receives the same host ingress record,
    // and rank 1's continuation hidden store.
    mistral5::MtpDecodeState* peer_frame   = nullptr;
    Tensor* peer_continuation_hidden_store = nullptr;
    // Also write every proposal's log-probability to the egress (MTP calibration log).
    bool draft_logprobs = false;
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    std::array<ops::CausalAttentionExecutionEnvelope, kMaximumMtpDraftTokens - 1> ar;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    DeviceSpan acceptance; // MtpDecodeState::acceptance
    Tensor selected_hidden;
    // Replay: when bound, copied over target_tokens before acceptance,
    // so the accepted count and the bonus token follow the reference continuation.
    Tensor forced_targets;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
// After the verify forward: the drafts the target accepts and, per lane, the hidden of its last
// accepted column into the continuation store (both device counts).
void accept_verified_drafts(ExecutionCore& execution, Tensor& continuation_hidden_store,
                            TargetVerifyFrameView& frame);
void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::CausalAttentionExecutionEnvelope envelope);
// Tensor-parallel width 2: both ranks verify their halves of the model, each with its own frame
// view and ReplaySSM records. Acceptance (greedy, or sparse over `frame`'s proposal distribution)
// runs on rank 0 alone over the gathered logits; rank 1 copies its results (the frames'
// `acceptance`), and both ranks select and publish their accepted hidden. `peer.replay_records` are
// rank 1's; `peer` carries no proposal distribution.
void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          TargetVerifyFrameView peer, Tensor& peer_continuation_hidden_store,
                          ops::CausalAttentionExecutionEnvelope envelope);

[[nodiscard]] PrefillChunkResult prefill_text_chunk(PrefillContext& state,
                                                    std::span<const TokenId> ids,
                                                    std::uint32_t nominal_length,
                                                    std::optional<std::uint32_t> split_frontier,
                                                    bool finalize_at_end);

// A prefill chunk of a prompt with images: `session` cuts it before the next image's rows and
// encodes its image; the image's merged embeddings replace its rows' token embeddings.
[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, std::span<const TokenId> ids,
                         vision::PrefillSession& session, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    // Rank 1's retained copy at tensor-parallel width 2; null on one device.
    const Tensor* peer_previous_hidden = nullptr;
    std::int32_t position              = 0;
};

// Samples the token after `absolute_position` - 1 from its retained hidden (a zero-suffix prefix
// hit): the final-normed x_final through the output head. At tensor-parallel width 2
// `peer_hidden` is rank 1's retained copy when it keeps one (MTP), else rank 0's is copied to
// rank 1.
void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose, const Tensor* peer_hidden = nullptr);
// Resumes the MTP head at `position` from the retained target hidden of that position. At
// tensor-parallel width 2 `peer_previous_hidden` is rank 1's retained copy (the same StateImage
// slot of its mirror pool) and both ranks run the split head; it is null on one device.
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, const Tensor* peer_previous_hidden,
                            std::int32_t position, bool build_proposal);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched. The
// round verifies `columns` columns and drafts `k`: columns == k + 1 for an MTP round, more for a
// prompt-lookup round.
void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size,
                              std::uint32_t columns, std::uint32_t k,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t columns,
                      std::uint32_t k, MtpCausalAttentionEnvelopes envelopes,
                      DecodeGraphExecutable* executable);

} // namespace ninfer::models::mistral5::execution
