#include "models/context/context_store.h"
#include "models/context/planning/context_work.h"
#include "models/context/planning/rebuild_work.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>

namespace ninfer::models::context {

std::uint64_t elapsed_ns(Clock::time_point started) noexcept {
    const auto elapsed =
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
    return elapsed > 0 ? static_cast<std::uint64_t>(elapsed) : 0;
}

std::int32_t checked_i32(std::uint32_t value, const char* label) {
    if (value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t kv_pages_for_frontier(std::uint32_t frontier) noexcept {
    return frontier == 0 ? 0U : 1U + (frontier - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::size_t context_resource_index(runtime::ContextResourceClass resource) {
    switch (resource) {
    case runtime::ContextResourceClass::State:
        return 0;
    case runtime::ContextResourceClass::MainKV:
        return 1;
    case runtime::ContextResourceClass::BackendKV:
        return 2;
    }
    throw std::logic_error("unknown context resource class");
}

runtime::PrefillWork validated_rebuild_work(runtime::PrefillWork work, std::uint32_t frontier) {
    if (work.tokens != frontier) {
        throw std::logic_error("checkpoint rebuild work does not match its frontier");
    }
    return work;
}

void validate_long_anchor_ordinals(std::span<const LongAnchorCheckpoint> anchors,
                                   std::size_t capacity) {
    if (anchors.size() > capacity) {
        throw std::logic_error("long-anchor set exceeds configured capacity");
    }
    for (std::size_t index = 0; index < anchors.size(); ++index) {
        const std::uint32_t ordinal = anchors[index].ordinal;
        if (ordinal == 0 || ordinal > capacity) {
            throw std::logic_error("long-anchor ordinal is outside configured slots");
        }
        for (std::size_t previous = 0; previous < index; ++previous) {
            if (anchors[previous].ordinal == ordinal) {
                throw std::logic_error("long-anchor ordinals are not unique");
            }
        }
    }
}

void advance_rebuild_work(SequenceState& sequence, std::uint32_t frontier,
                          std::uint32_t prefill_chunk) {
    advance_segmented_rebuild_work(sequence.rebuild_work, sequence.rebuild_tail_begin,
                                   sequence.execution_frontier, frontier, prefill_chunk);
}

std::optional<TargetKVRequirement>
retained_requirement_after_drops(const ContinuationSummary& summary,
                                 std::span<const runtime::CheckpointRef> dropped) noexcept {
    if (dropped.empty()) { return std::nullopt; }
    TargetKVRequirement requirement;
    std::size_t found  = 0;
    bool surviving     = false;
    const auto include = [&](const CheckpointSummary& checkpoint) {
        const auto match = std::find(dropped.begin(), dropped.end(), checkpoint.ref);
        if (match != dropped.end()) {
            ++found;
            return;
        }
        surviving = true;
        requirement.main_frontier =
            std::max(requirement.main_frontier, checkpoint.required_kv.main_frontier);
        requirement.backend_frontier =
            std::max(requirement.backend_frontier, checkpoint.required_kv.backend_frontier);
        requirement.main_pages =
            std::max(requirement.main_pages, checkpoint.required_kv.main_pages);
        requirement.backend_pages =
            std::max(requirement.backend_pages, checkpoint.required_kv.backend_pages);
    };
    if (summary.endpoint) { include(*summary.endpoint); }
    if (summary.rewrite) { include(*summary.rewrite); }
    for (const CheckpointSummary& anchor : summary.long_anchors) { include(anchor); }
    if (found != dropped.size() || !surviving || requirement.main_frontier == 0 ||
        requirement.main_pages == 0) {
        return std::nullopt;
    }
    return requirement;
}

runtime::ContextTransferRequirement
state_transfer_requirement(const StateImageHostLayout& layout,
                           runtime::ContextTransferDirection direction, bool dflash_local_only) {
    return runtime::ContextTransferRequirement{
        .resource   = runtime::ContextResourceClass::State,
        .direction  = direction,
        .units      = 1,
        .page_count = 0,
        .work       = dflash_local_only ? dflash_local_transfer_work(layout)
                                        : state_image_transfer_work(layout),
    };
}

runtime::ContextTransferRequirement
kv_transfer_requirement(runtime::ContextResourceClass resource,
                        runtime::ContextTransferDirection direction, const HostKVPageLayout& layout,
                        std::uint32_t pages, std::uint32_t contiguous_runs) {
    const TransferWork work = direction == runtime::ContextTransferDirection::DeviceToDevice
                                  ? plan_device_kv_copy_work(layout, pages)
                                  : plan_host_kv_transfer_work(layout, pages, contiguous_runs);
    return runtime::ContextTransferRequirement{
        .resource   = resource,
        .direction  = direction,
        .units      = work.payload_bytes,
        .page_count = pages,
        .work       = work,
    };
}

bool pressure_state_drops_host(PressureStateDecision change) noexcept {
    return change == PressureStateDecision::DropEndpointHostDuplicate ||
           change == PressureStateDecision::DropRewriteHostDuplicate ||
           change == PressureStateDecision::DropSharedHostDuplicate;
}

bool pressure_state_demotes(PressureStateDecision change) noexcept {
    return change == PressureStateDecision::DemoteEndpointToHost ||
           change == PressureStateDecision::DemoteRewriteToHost ||
           change == PressureStateDecision::DemoteSharedToHost;
}

std::optional<StateImageHandle> pressure_state_source(PressureStateDecision change,
                                                      const SequenceState* sequence,
                                                      const SharedPrefixState* shared) {
    switch (change) {
    case PressureStateDecision::None:
        return std::nullopt;
    case PressureStateDecision::DropEndpointDeviceDuplicate:
    case PressureStateDecision::DemoteEndpointToHost:
    case PressureStateDecision::DropEndpointHostDuplicate:
        if (sequence == nullptr) {
            throw std::logic_error("private pressure State action targets a shared owner");
        }
        return sequence->state.read;
    case PressureStateDecision::DropRewriteDeviceDuplicate:
    case PressureStateDecision::DemoteRewriteToHost:
    case PressureStateDecision::DropRewriteHostDuplicate:
        if (sequence == nullptr || !sequence->rewrite_state) {
            throw std::logic_error("pressure rewrite StateImage disappeared");
        }
        return *sequence->rewrite_state;
    case PressureStateDecision::DropSharedDeviceDuplicate:
    case PressureStateDecision::DemoteSharedToHost:
    case PressureStateDecision::DropSharedHostDuplicate:
        if (shared == nullptr) {
            throw std::logic_error("shared pressure State action targets a private owner");
        }
        return shared->state;
    }
    throw std::logic_error("pressure StateImage action is invalid");
}

PhysicalResources checked_resource_sum(PhysicalResources left, PhysicalResources right) {
    const auto add_u32 = [](std::uint32_t a, std::uint32_t b, const char* label) {
        if (b > std::numeric_limits<std::uint32_t>::max() - a) { throw std::overflow_error(label); }
        return static_cast<std::uint32_t>(a + b);
    };
    if (right.host.kv_bytes > std::numeric_limits<std::size_t>::max() - left.host.kv_bytes) {
        throw std::overflow_error("Host KV resource sum overflow");
    }
    return PhysicalResources{
        .device =
            {
                .active_lanes  = add_u32(left.device.active_lanes, right.device.active_lanes,
                                         "active-lane resource sum overflow"),
                .state_slots   = add_u32(left.device.state_slots, right.device.state_slots,
                                         "StateImage resource sum overflow"),
                .main_kv_pages = add_u32(left.device.main_kv_pages, right.device.main_kv_pages,
                                         "Main KV resource sum overflow"),
                .backend_kv_pages =
                    add_u32(left.device.backend_kv_pages, right.device.backend_kv_pages,
                            "Backend KV resource sum overflow"),
            },
        .host =
            {
                .state_slots = add_u32(left.host.state_slots, right.host.state_slots,
                                       "Host StateImage resource sum overflow"),
                .kv_bytes    = left.host.kv_bytes + right.host.kv_bytes,
            },
    };
}

PhysicalResources checked_resource_difference(PhysicalResources value, PhysicalResources removed,
                                              const char* site) {
    const auto underflow = [&](const char* dimension, std::uint64_t held, std::uint64_t taken) {
        std::string message = "resource subtraction underflow";
        if (site != nullptr) { message += std::string(" in ") + site; }
        message += std::string(" (") + dimension + " " + std::to_string(held) + " - " +
                   std::to_string(taken) + ")";
        throw std::logic_error(message);
    };
    if (removed.device.active_lanes > value.device.active_lanes) {
        underflow("active lanes", value.device.active_lanes, removed.device.active_lanes);
    }
    if (removed.device.state_slots > value.device.state_slots) {
        underflow("Device StateImages", value.device.state_slots, removed.device.state_slots);
    }
    if (removed.device.main_kv_pages > value.device.main_kv_pages) {
        underflow("Main KV pages", value.device.main_kv_pages, removed.device.main_kv_pages);
    }
    if (removed.device.backend_kv_pages > value.device.backend_kv_pages) {
        underflow("Backend KV pages", value.device.backend_kv_pages,
                  removed.device.backend_kv_pages);
    }
    if (removed.host.state_slots > value.host.state_slots) {
        underflow("Host StateImages", value.host.state_slots, removed.host.state_slots);
    }
    if (removed.host.kv_bytes > value.host.kv_bytes) {
        underflow("Host KV bytes", value.host.kv_bytes, removed.host.kv_bytes);
    }
    return PhysicalResources{
        .device =
            {
                .active_lanes     = value.device.active_lanes - removed.device.active_lanes,
                .state_slots      = value.device.state_slots - removed.device.state_slots,
                .main_kv_pages    = value.device.main_kv_pages - removed.device.main_kv_pages,
                .backend_kv_pages = value.device.backend_kv_pages - removed.device.backend_kv_pages,
            },
        .host =
            {
                .state_slots = value.host.state_slots - removed.host.state_slots,
                .kv_bytes    = value.host.kv_bytes - removed.host.kv_bytes,
            },
    };
}

PhysicalResources positive_resource_difference(PhysicalResources value,
                                               PhysicalResources removed) noexcept {
    const auto positive_u32 = [](std::uint32_t left, std::uint32_t right) {
        return left > right ? left - right : 0U;
    };
    return PhysicalResources{
        .device =
            {
                .active_lanes =
                    positive_u32(value.device.active_lanes, removed.device.active_lanes),
                .state_slots = positive_u32(value.device.state_slots, removed.device.state_slots),
                .main_kv_pages =
                    positive_u32(value.device.main_kv_pages, removed.device.main_kv_pages),
                .backend_kv_pages =
                    positive_u32(value.device.backend_kv_pages, removed.device.backend_kv_pages),
            },
        .host =
            {
                .state_slots = positive_u32(value.host.state_slots, removed.host.state_slots),
                .kv_bytes    = value.host.kv_bytes > removed.host.kv_bytes
                                   ? value.host.kv_bytes - removed.host.kv_bytes
                                   : 0U,
            },
    };
}

} // namespace ninfer::models::context
