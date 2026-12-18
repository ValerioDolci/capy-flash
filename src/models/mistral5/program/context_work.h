#pragma once

#include "models/mistral5/program/program_impl.h"
#include <chrono>

namespace ninfer::models::mistral5::execution {
struct MtpCausalAttentionEnvelopes;
} // namespace ninfer::models::mistral5::execution

namespace ninfer::models::mistral5::detail {

using execution::dimension;
using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point started) noexcept;

std::int32_t checked_i32(std::uint32_t value, const char* label);

std::uint32_t kv_pages_for_frontier(std::uint32_t frontier) noexcept;

std::size_t context_resource_index(runtime::ContextResourceClass resource);

runtime::PrefillWork validated_rebuild_work(runtime::PrefillWork work, std::uint32_t frontier);

void validate_long_anchor_ordinals(std::span<const LongAnchorCheckpoint> anchors,
                                   std::size_t capacity);

void advance_rebuild_work(SequenceState& sequence, std::uint32_t frontier,
                          std::uint32_t prefill_chunk);

std::optional<mistral5::TargetKVRequirement>
retained_requirement_after_drops(const mistral5::ContinuationSummary& summary,
                                 std::span<const runtime::CheckpointRef> dropped) noexcept;

runtime::ContextTransferRequirement
state_transfer_requirement(const StateImageHostLayout& layout,
                           runtime::ContextTransferDirection direction);

runtime::ContextTransferRequirement
kv_transfer_requirement(runtime::ContextResourceClass resource,
                        runtime::ContextTransferDirection direction, const HostKVPageLayout& layout,
                        std::uint32_t pages, std::uint32_t contiguous_runs = 1);

bool pressure_state_drops_host(mistral5::detail::PressureStateDecision change) noexcept;

bool pressure_state_demotes(mistral5::detail::PressureStateDecision change) noexcept;

std::optional<StateImageHandle>
pressure_state_source(mistral5::detail::PressureStateDecision change, const SequenceState* sequence,
                      const SharedPrefixState* shared);

detail::PhysicalResources checked_resource_sum(detail::PhysicalResources left,
                                               detail::PhysicalResources right);

// `site` names the accounting step in the exception, so an underflow report says which ledger
// disagreed and in which dimension.
detail::PhysicalResources checked_resource_difference(detail::PhysicalResources value,
                                                      detail::PhysicalResources removed,
                                                      const char* site = nullptr);

detail::PhysicalResources positive_resource_difference(detail::PhysicalResources value,
                                                       detail::PhysicalResources removed) noexcept;

execution::MtpCausalAttentionEnvelopes
mtp_causal_attention_envelopes(std::uint32_t max_frontier, std::uint32_t k, std::uint32_t capacity);
// A round that verifies `width` columns and then drafts `drafts` (an MTP round: width ==
// drafts + 1; a prompt-lookup round verifies a wider window).
execution::MtpCausalAttentionEnvelopes mtp_causal_attention_envelopes(std::uint32_t max_frontier,
                                                                      std::uint32_t width,
                                                                      std::uint32_t drafts,
                                                                      std::uint32_t capacity);

} // namespace ninfer::models::mistral5::detail
