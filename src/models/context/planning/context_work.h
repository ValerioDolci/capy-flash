#pragma once

// Small arithmetic of the context store: resource sums and differences, the work of a transfer or
// of a rebuild, and what a set of dropped checkpoints leaves required.

#include "models/context/context_store.h"

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>

namespace ninfer::models::context {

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

std::optional<TargetKVRequirement>
retained_requirement_after_drops(const ContinuationSummary& summary,
                                 std::span<const runtime::CheckpointRef> dropped) noexcept;

runtime::ContextTransferRequirement
state_transfer_requirement(const StateImageHostLayout& layout,
                           runtime::ContextTransferDirection direction,
                           bool dflash_local_only = false);

runtime::ContextTransferRequirement
kv_transfer_requirement(runtime::ContextResourceClass resource,
                        runtime::ContextTransferDirection direction, const HostKVPageLayout& layout,
                        std::uint32_t pages, std::uint32_t contiguous_runs = 1);

bool pressure_state_drops_host(PressureStateDecision change) noexcept;

bool pressure_state_demotes(PressureStateDecision change) noexcept;

std::optional<StateImageHandle> pressure_state_source(PressureStateDecision change,
                                                      const SequenceState* sequence,
                                                      const SharedPrefixState* shared);

PhysicalResources checked_resource_sum(PhysicalResources left, PhysicalResources right);

// `site` names the accounting step in the exception, so an underflow report says which ledger
// disagreed and in which dimension.
PhysicalResources checked_resource_difference(PhysicalResources value, PhysicalResources removed,
                                              const char* site = nullptr);

PhysicalResources positive_resource_difference(PhysicalResources value,
                                               PhysicalResources removed) noexcept;

} // namespace ninfer::models::context
