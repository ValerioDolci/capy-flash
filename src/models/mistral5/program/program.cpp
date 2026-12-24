#include "models/mistral5/program/internal.h"
#include "models/mistral5/program/prompt_types.h"
#include "models/mistral5/program/planning/startup.h"
#include "models/mistral5/program/program_impl.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {


SequencePlan::SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlan::SequencePlan(SequencePlan&&) noexcept = default;

SequencePlan& SequencePlan::operator=(SequencePlan&&) noexcept = default;

SequencePlan::~SequencePlan() = default;

std::uint32_t SequencePlan::capacity() const noexcept {
    return impl_ != nullptr ? impl_->inputs.capacity : 0;
}

std::uint32_t SequencePlan::kv_capacity() const noexcept {
    return impl_ != nullptr ? impl_->kv_capacity : 0;
}

std::uint32_t SequencePlan::max_concurrency() const noexcept {
    return impl_ != nullptr ? impl_->inputs.max_concurrency : 0;
}

std::size_t SequencePlan::device_reservation_bytes() const noexcept {
    return impl_ != nullptr ? impl_->device_reservation_bytes : 0;
}

std::size_t SequencePlan::workspace_capacity_bytes() const noexcept {
    return impl_ != nullptr ? impl_->workspace.capacity : 0;
}

SequencePlanner::SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept
    : impl_(std::move(impl)) {}

SequencePlanner::SequencePlanner(SequencePlanner&&) noexcept = default;

SequencePlanner& SequencePlanner::operator=(SequencePlanner&&) noexcept = default;

SequencePlanner::~SequencePlanner() = default;

std::size_t SequencePlanner::unallocated_reservation_bytes(int rank) const noexcept {
    return impl_ != nullptr && impl_->minimum != nullptr
               ? impl_->minimum->unallocated_reservation_bytes(rank)
               : 0;
}

std::size_t SequencePlanner::kv_pool_bytes(std::uint32_t main_page_groups) const noexcept {
    if (impl_ == nullptr || impl_->minimum == nullptr) { return 0; }
    const auto& d = impl_->minimum->persistent.decoder;
    // Page-major planes: a pool's device bytes are its bytes per page times its pages.
    const auto per_page = [](const mistral5::PagedKVCacheLayout& pool) {
        return pool.pages.spec.page_group_count == 0
                   ? std::size_t{0}
                   : pool.pages.payload_bytes() / pool.pages.spec.page_group_count;
    };
    const std::uint32_t text_pages = d.text_kv.pages.spec.page_group_count;
    std::size_t bytes              = per_page(d.text_kv) * main_page_groups;
    if (d.mtp_kv) {
        bytes += per_page(*d.mtp_kv) *
                 (main_page_groups + (d.mtp_kv->pages.spec.page_group_count - text_pages));
    }
    return bytes;
}

std::uint32_t SequencePlanner::kv_pool_pages() const noexcept {
    return impl_ != nullptr && impl_->minimum != nullptr
               ? impl_->minimum->persistent.decoder.text_kv.pages.spec.page_group_count
               : 0;
}

std::size_t SequencePlanner::kv_plane_count() const noexcept {
    if (impl_ == nullptr || impl_->minimum == nullptr) { return 0; }
    const auto& d = impl_->minimum->persistent.decoder;
    // Device planes only: active KV in RAM keeps the others in Host memory (no elastic range).
    const auto devices = [](const mistral5::PagedKVCacheLayout& pool) {
        return static_cast<std::size_t>(
            std::count_if(pool.pages.planes.begin(), pool.pages.planes.end(),
                          [](const DeviceKVPlaneLayout& plane) { return !plane.geometry.host; }));
    };
    return devices(d.text_kv) + (d.mtp_kv ? devices(*d.mtp_kv) : 0);
}

const runtime::SequenceCapacityCurve& SequencePlanner::capacity_curve() const noexcept {
    static const runtime::SequenceCapacityCurve empty;
    return impl_ != nullptr ? impl_->curve : empty;
}

SequencePlan SequencePlanner::finalize(std::uint32_t main_page_groups) && {
    if (impl_ == nullptr) { throw std::logic_error("sequence planner is empty"); }
    return SequencePlan(detail::finalize_sequence_plan_impl(std::move(impl_), main_page_groups));
}

SequencePlanner make_sequence_planner(const execution::ProgramParameters& parameters,
                                      DeviceContext& device, const EngineOptions& options) {
    return SequencePlanner(
        detail::make_sequence_planner_impl(parameters, nullptr, device, options));
}

SequencePlanner make_sequence_planner(const execution::ProgramParameters& parameters,
                                      const execution::ProgramParameters& peer_parameters,
                                      DeviceContext& device, const EngineOptions& options) {
    return SequencePlanner(
        detail::make_sequence_planner_impl(parameters, &peer_parameters, device, options));
}

std::unique_ptr<Program> create_program(const execution::ProgramParameters& parameters,
                                        SequencePlan&& plan, DeviceContext& device,
                                        const StartupObserver& startup_observer) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("sequence plan is empty"); }
    if (plan.impl_->inputs.parameters != &parameters) {
        throw std::invalid_argument("sequence plan belongs to another model instance");
    }
    auto impl =
        std::make_unique<detail::ProgramImpl>(parameters, *plan.impl_, device, startup_observer);
    plan.impl_.reset();
    return std::make_unique<Program>(std::move(impl));
}

std::unique_ptr<Program> create_program(const execution::ProgramParameters& parameters,
                                        const execution::ProgramParameters& peer_parameters,
                                        SequencePlan&& plan, ExecutionContext& execution,
                                        const StartupObserver& startup_observer) {
    if (plan.impl_ == nullptr) { throw std::invalid_argument("sequence plan is empty"); }
    if (plan.impl_->inputs.parameters != &parameters) {
        throw std::invalid_argument("sequence plan belongs to another model instance");
    }
    if (execution.tp != 2 || plan.impl_->inputs.tp != 2 || !execution.dev[0] || !execution.dev[1]) {
        throw std::invalid_argument("tensor-parallel Program requires a two-device plan and "
                                    "ExecutionContext");
    }
    auto impl = std::make_unique<detail::ProgramImpl>(
        parameters, *plan.impl_, *execution.dev[0], startup_observer, &execution, &peer_parameters);
    plan.impl_.reset();
    return std::make_unique<Program>(std::move(impl));
}

} // namespace ninfer::models::mistral5
