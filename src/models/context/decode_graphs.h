#pragma once
#include "core/decode_graph.h"
#include "core/device.h"
#include "models/context/sequence_state.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

// The CUDA graphs of the decode rounds and the bookkeeping every decode round shares. A family
// captures one definition per profile (its program/graphs.cpp) and runs its own round bodies
// (its program/decode.cpp).
namespace ninfer::models::context {

// One tier of execution frontiers [min, max] whose rounds record the same graph.
struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
    // The tier whose rounds also launch the attention's split top-k (ops::kQsaSplitTopkMinKeys).
    // Same topology class; switching to or from it re-instantiates the executable.
    bool split_topk = false;
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    bool split_topk                      = false; // GraphExecutionProfile::split_topk
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
};

// Installs profile `profile_index` of `family` in `topology`'s executable: an update, or a
// re-instantiation where the split top-k changes the node topology (split_topk differs from
// the installed profile's), which an update would only try and fail.
void install_graph_definition(DecodeGraphFamily& family, DecodeGraphTopology& topology,
                              std::size_t profile_index);

// Tiers that start at frontier 0, end at `max_frontier` and leave no gap; std::logic_error
// otherwise.
void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label);

// Free bytes of `device`, as the driver reports them.
[[nodiscard]] std::size_t free_device_bytes(int device);

// Instantiates one executable per topology of `family`, uploads every profile once and launches
// each topology's first one on what `prepare(frontier, batch_size)` lays out. `synchronize` waits
// for every device a graph has nodes on: a tensor-parallel executable is uploaded and launched
// from rank 0's stream as one unit, but its rank 1 nodes retire on rank 1.
void instantiate_graph_family(
    DecodeGraphFamily& family, const char* label, DeviceContext& device,
    const std::function<void(std::uint32_t frontier, std::uint32_t batch_size)>& prepare,
    const std::function<void()>& synchronize);

struct RoundGraph {
    DecodeGraphProfile& profile;
    DecodeGraphExecutable* executable;
};

// The CUDA Graph profile that covers a round of `batch_size` rows up to `frontier`, installed in
// its topology's executable.
[[nodiscard]] RoundGraph select_round_graph(DecodeGraphFamily& family, std::size_t batch_size,
                                            std::uint32_t frontier, const char* label);

// Membership common to every decode round: at least one row, no more rows than lanes, one budget
// per row.
void require_round_membership(std::span<const std::uint32_t> lanes,
                              std::span<const runtime::RoundBudget> budgets,
                              std::uint32_t max_concurrency, const char* label);

// The lane of `row` exists and does not repeat an earlier row's lane.
void require_round_lane(std::span<const std::uint32_t> lanes, std::size_t row,
                        std::uint32_t max_concurrency, const char* label);

// Between rounds the ledger holds the executed tokens plus the one the next round executes, and
// the prefix identity and digests cover the whole ledger.
[[nodiscard]] bool ledger_at_decode_frontier(const SequenceState& sequence);

// Drafts the row's budget leaves room for: every verified row also commits its bonus token.
[[nodiscard]] std::uint32_t drafts_within_budget(const runtime::RoundBudget& budget) noexcept;

// Speculative statistics of one verified row: `extent` drafts verified, `accepted` of them taken.
// A row verified without drafts is a fallback step. `totals` sums them over every request.
void record_speculative_row(RequestControl& request, SpeculativeTotals& totals,
                            std::uint32_t extent, std::int32_t accepted);

// The row's round is executed and awaits resolution: `produced` tokens past `base_S`.
void set_round_pending(RequestControl& request, PendingKind kind, std::uint32_t base_E,
                       std::uint32_t base_S, std::uint32_t produced, double seconds);

} // namespace ninfer::models::context
