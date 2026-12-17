#pragma once

// Values of the Program contract that every model family returns alike: physical diagnostics,
// checkpoint summaries and the plain results of context transactions and request ends. Each
// family's program.h names them in its own namespace; handles, pending batches and the results
// that carry family state stay there.

#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::runtime {

// Read-only diagnostics sampled from the real Program stores.  This is not an accounting input.
// The `_lease_pages` fields split the un-written growth reservation of active requests out of the
// corresponding `device_*_kv_pages` totals: KV that exists versus KV a request may still write.
struct PhysicalUsageSnapshot {
    ProgramResourceRevision resource_revision;
    std::uint32_t device_state_slots            = 0;
    std::uint32_t host_state_slots              = 0;
    std::uint32_t device_main_kv_pages          = 0;
    std::uint32_t device_backend_kv_pages       = 0;
    std::uint32_t device_main_kv_lease_pages    = 0;
    std::uint32_t device_backend_kv_lease_pages = 0;
    std::size_t host_kv_bytes                   = 0;

    [[nodiscard]] friend constexpr bool operator==(const PhysicalUsageSnapshot&,
                                                   const PhysicalUsageSnapshot&) noexcept = default;
};

// Device KV pages a settled lease still needs beyond what its pools can currently reserve.
struct DeviceKVLeaseShortfall {
    std::uint32_t main_pages            = 0; // the full growth step
    std::uint32_t backend_pages         = 0;
    std::uint32_t minimum_main_pages    = 0; // the smallest growth step
    std::uint32_t minimum_backend_pages = 0;
};

struct DeviceKVPages {
    std::uint32_t main    = 0;
    std::uint32_t backend = 0;
};

// Program::disk_cache_save_one (disk tier of the context cache).
enum class DiskCacheSave : std::uint8_t {
    NothingToSave,
    Saved,
    Aborted,
    Failed,
};

// Program::compact_device_kv (idle KV to the Host).
struct DeviceKVCompaction {
    bool ran                    = false;
    std::uint32_t moved_pages   = 0; // Device replicas packed into lower physical pages
    std::int32_t columns_before = 0; // active elastic expert columns
    std::int32_t columns_after  = 0;
};

// Program-minted shortlist metadata. It only narrows catalog inspection; Program still performs
// exact token, position, media and runtime-mode verification before a checkpoint can be selected.
struct PrefixShortlistKey {
    std::array<std::uint64_t, 2> digests{};
    std::uint32_t frontier     = 0;
    std::uint32_t identity_tag = 0;

    [[nodiscard]] friend constexpr bool operator==(PrefixShortlistKey,
                                                   PrefixShortlistKey) noexcept = default;
};

struct TargetKVRequirement {
    std::uint32_t main_frontier    = 0;
    std::uint32_t backend_frontier = 0;
    std::uint32_t main_pages       = 0;
    std::uint32_t backend_pages    = 0;

    [[nodiscard]] friend constexpr bool operator==(TargetKVRequirement,
                                                   TargetKVRequirement) noexcept = default;
};

struct CheckpointSummary {
    CheckpointRef ref;
    CheckpointScope scope = CheckpointScope::Private;
    PrefixShortlistKey shortlist_key;
    ReplicaResidency state_residency = ReplicaResidency::DeviceOnly;
    TargetKVRequirement required_kv;
    PrefillWork rebuild_work;

    [[nodiscard]] friend bool operator==(const CheckpointSummary&,
                                         const CheckpointSummary&) noexcept = default;
};

struct ContinuationSummary {
    std::optional<CheckpointSummary> endpoint;
    std::optional<CheckpointSummary> rewrite;
    std::vector<CheckpointSummary> long_anchors;
    std::uint32_t active_references = 0;

    [[nodiscard]] friend bool operator==(const ContinuationSummary&,
                                         const ContinuationSummary&) noexcept = default;
};

struct SharedPrefixSummary {
    CheckpointSummary checkpoint;
    std::uint32_t active_references = 0;

    [[nodiscard]] friend bool operator==(const SharedPrefixSummary&,
                                         const SharedPrefixSummary&) noexcept = default;
};

enum class CaptureStatePlacement : std::uint8_t {
    DeviceFork,
    HostSnapshot,
};

struct MaterializationVictimResult {
    PlanningOwnerId owner;
    VictimDisposition disposition = VictimDisposition::Retained;
    bool pressure_committed       = false;
    std::optional<ContinuationSummary> final_summary;
};

struct MaterializationSharedVictimResult {
    PlanningOwnerId owner;
    VictimDisposition disposition = VictimDisposition::Retained;
    bool pressure_committed       = false;
    std::optional<SharedPrefixSummary> final_summary;
};

struct MaterializationSourceResult {
    PrivateSourceMode mode = PrivateSourceMode::Retain;
    std::optional<ContinuationSummary> final_summary;
};

struct MaterializationSharedSourceResult {
    std::optional<SharedPrefixSummary> final_summary;
};

struct CommitRowResult {
    CommitDisposition disposition = CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct DiscardResult {
    ConsumeStatus status  = ConsumeStatus::InvariantMismatch;
    std::size_t row_count = 0;
};

struct AbortResult {
    ConsumeStatus status = ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ReleaseResult {
    ConsumeStatus status = ConsumeStatus::InvariantMismatch;
};

} // namespace ninfer::runtime
