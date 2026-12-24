#pragma once

// The family's own part of the Program contract: the sequence plan, the planner that sizes it and
// the factory of the Program. The Program itself, its plans and its transaction values are the
// common ones (models/context/program.h).

#include "models/context/program.h"
#include "models/mistral5/program/prompt_types.h"
#include "ninfer/types.h"
#include "runtime/contract/resources.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ninfer {
struct DeviceContext;
struct ExecutionContext;
} // namespace ninfer

namespace ninfer::models::mistral5 {

// The names of the common context store (models/context), beside the family's own.
using namespace context;

struct Config;

namespace execution {
struct ProgramParameters;
}

namespace detail {
struct SequencePlanImpl;
struct SequencePlannerImpl;
class ProgramImpl;
} // namespace detail

class SequencePlanner;

class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;

public:
    // Family-private construction/storage seam; exact packages expose only the completed alias.
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl> impl_;

    friend class SequencePlanner;

    friend class detail::ProgramImpl;
};

class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    // Bytes of the curve's per-rank reservation that `rank` does not allocate, whatever the page
    // count: at tp 2, the persistent bytes of the smaller rank layout.
    [[nodiscard]] std::size_t unallocated_reservation_bytes(int rank) const noexcept;
    // One rank's KV page-pool device bytes (Text + MTP pools) at `main_page_groups` Text
    // pages (the MTP pool has its lanes' draft pages more), the curve's minimum page count, and
    // the number of KV planes.
    [[nodiscard]] std::size_t kv_pool_bytes(std::uint32_t main_page_groups) const noexcept;
    [[nodiscard]] std::uint32_t kv_pool_pages() const noexcept;
    [[nodiscard]] std::size_t kv_plane_count() const noexcept;
    [[nodiscard]] SequencePlan finalize(std::uint32_t main_page_groups) &&;

public:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlannerImpl> impl_;

    friend SequencePlanner make_sequence_planner(const execution::ProgramParameters&,
                                                 DeviceContext&, const EngineOptions&);
};

[[nodiscard]] SequencePlanner make_sequence_planner(const execution::ProgramParameters& parameters,
                                                    DeviceContext& device,
                                                    const EngineOptions& options);

// Page-locked Host bytes a Program of `options` allocates on all its ranks for active KV in RAM
// (EngineOptions::kv_ram_active: the Host planes of the text KV pool); 0 without it. They share the
// page-locked limit with the host-mapped weights, which are placed first (LoadPlan::
// reserve_host_pinned_bytes).
[[nodiscard]] std::uint64_t active_kv_host_pinned_bytes(const Config& config,
                                                        const EngineOptions& options);

// Tensor-parallel width 2, with Parameters(model, 0) and Parameters(model, 1) of one two-device
// Model.
[[nodiscard]] SequencePlanner
make_sequence_planner(const execution::ProgramParameters& parameters,
                      const execution::ProgramParameters& peer_parameters, DeviceContext& device,
                      const EngineOptions& options);

[[nodiscard]] std::unique_ptr<Program>
create_program(const execution::ProgramParameters& parameters, SequencePlan&& plan,
               DeviceContext& device, const StartupObserver& startup_observer);

// Tensor-parallel width 2: `parameters` and `peer_parameters` are Parameters(model, 0) and
// Parameters(model, 1) of one two-device Model; rank r executes on execution.dev[r]. The plan
// must come from a planner configured with tp 2.
[[nodiscard]] std::unique_ptr<Program>
create_program(const execution::ProgramParameters& parameters,
               const execution::ProgramParameters& peer_parameters, SequencePlan&& plan,
               ExecutionContext& execution, const StartupObserver& startup_observer);

} // namespace ninfer::models::mistral5
