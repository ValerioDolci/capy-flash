#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/qwen4_layer_profile.h"
#include "ops/host_moe/host_moe_executor.h"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {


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
    const auto per_page = [](const qwen3_5::PagedKVCacheLayout& pool) {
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
    const auto devices = [](const qwen3_5::PagedKVCacheLayout& pool) {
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

bool gguf_routed_experts(const execution::Parameters& parameters) {
    return parameters.qwen4 && parameters.model.config().text.qwen4_routed_experts() &&
           !parameters.qwen4->layers.empty() && parameters.qwen4->layers.front().moe().experts.gguf;
}

std::vector<std::string> resolve_routed_expert_options(const execution::Parameters& parameters,
                                                       bool two_devices,
                                                       RoutedExpertOptions& options) {
    std::vector<std::string> log;
    const bool gguf_banks = gguf_routed_experts(parameters);
    if (parameters.qwen4 && parameters.model.config().text.qwen4_routed_experts() &&
        options.backend == RoutedExpertBackend::Resident) {
        log.push_back(
            options.host_layers == 0
                ? "routed experts: resident, every expert of each GPU's partition in VRAM\n"
                : "routed experts: resident, those of " + std::to_string(options.host_layers) +
                      " layers in page-locked RAM and copied to VRAM as they are used\n");
        return log;
    }
    if (parameters.qwen4 && parameters.model.config().text.qwen4_routed_experts()) {
        // CPU threads of the missing experts: an explicit value (--expert-cpu-threads) wins, 0 is
        // resolved from this machine.
        auto& e                = options;
        std::uint32_t& threads = gguf_banks ? e.gguf_cpu_threads : e.cpu_threads;
        std::string reason     = "set by the caller (--expert-cpu-threads)";
        if (threads == 0) {
            threads = static_cast<std::uint32_t>(ops::host::auto_expert_cpu_threads(
                ops::host::host_cpu_topology(), gguf_banks, &reason));
            reason  = "auto: " + reason;
        }
        log.push_back("routed experts: " + std::to_string(threads) +
                      " CPU threads for the missing experts (" + reason + ")\n");
    }
    if (gguf_banks) {
        // ggml block expert banks run without prefill expert streaming and the
        // miss split (not implemented for them): plan and run so.
        auto& e = options;
        // Without --stream-min-tokens the threshold follows the device count: at tp 2 the CPU
        // path costs ~0.45 s + ~1 ms per token of TTFT and the ring a flat ~0.85-0.95 s up to
        // ~600 tokens; at one GPU the ring leaves part of each layer to the CPU
        // (Qwen4OffloadOptions::gguf_cpu_expert_us).
        const std::uint32_t gguf_min = e.stream_min_tokens_set ? e.stream_min_tokens
                                       : two_devices           ? 600U
                                                               : 256U;
        if (e.stream_min_tokens > 0 || e.miss_split.mode != MissSplitMode::Off) {
            log.push_back("routed experts: ggml block banks; prefill experts on the GPU from " +
                          std::to_string(gguf_min) + " tokens" +
                          (e.stream_min_tokens_set ? "" : " (default for this device count)") +
                          ", miss split off\n");
        }
        e.gguf_stream_min_tokens = e.stream_min_tokens > 0 ? gguf_min : 0; // the GGUF prefill ring
        e.cpu_threads            = e.gguf_cpu_threads;
        e.stream_min_tokens      = 0;
        e.miss_split.mode        = MissSplitMode::Off;
    }
    return log;
}

std::int64_t offloaded_expert_slot_bytes(const execution::Parameters& parameters,
                                         const EngineOptions& options) {
    // A dense Qwen4Exp FFN has no routed experts, so no slot.
    if (!parameters.qwen4 || !parameters.model.config().text.qwen4_routed_experts() ||
        options.routed_experts.backend != RoutedExpertBackend::Offload) {
        return 0;
    }
    // Under MTP the MTP layer is one more cache layer (planning: Qwen4PersistentLayout).
    const bool mtp = options.speculative.backend == SpeculativeBackend::Mtp && parameters.qwen4_mtp;
    const auto layers = static_cast<std::int32_t>(parameters.qwen4->layers.size()) + (mtp ? 1 : 0);
    if (gguf_routed_experts(parameters)) {
        // ggml block banks: one slot of every cache layer, each its own size; the per-layer base
        // slot profile moves slots between layers of different sizes, so the larger of the
        // profile-weighted and the uniform bytes (an elastic column is uniform).
        std::vector<std::int64_t> bytes;
        for (const auto& layer : parameters.qwen4->layers) {
            bytes.push_back(execution::Qwen4OffloadExperts::gguf_slot_bytes(layer.moe().experts));
        }
        if (mtp) {
            bytes.push_back(execution::Qwen4OffloadExperts::gguf_slot_bytes(
                parameters.qwen4_mtp->layer.moe().experts));
        }
        constexpr std::int32_t kProbe = 100;
        const auto base               = execution::Qwen4OffloadExperts::layer_slot_profile(
            layers, static_cast<std::int32_t>(parameters.qwen4->layers.size()), kProbe, 0,
            static_cast<std::int32_t>(options.tp),
            qwen4_exclusive_layers(options.routed_experts.exclusive_layers));
        std::int64_t uniform = 0, weighted = 0;
        for (std::size_t l = 0; l < bytes.size(); ++l) {
            uniform += bytes[l];
            weighted += bytes[l] * base[l];
        }
        return std::max(uniform, (weighted + kProbe - 1) / kProbe);
    }
    return execution::Qwen4OffloadExperts::slot_bytes(layers);
}

std::int64_t offloaded_expert_split_bytes(const execution::Parameters& parameters,
                                          const EngineOptions& options) {
    if (offloaded_expert_slot_bytes(parameters, options) == 0 ||
        !execution::staged_miss_split(options.routed_experts)) {
        return 0;
    }
    // Planning: four scratch planes, the I32 [512] table and the pick list, each arena-aligned.
    return execution::Qwen4OffloadExperts::slot_bytes(1) * execution::kMissSplitSlots + 6 * 4096;
}

SequencePlanner make_sequence_planner(const execution::Parameters& parameters,
                                      DeviceContext& device, const EngineOptions& options) {
    return SequencePlanner(
        detail::make_sequence_planner_impl(parameters, nullptr, device, options));
}

SequencePlanner make_sequence_planner(const execution::Parameters& parameters,
                                      const execution::Parameters& peer_parameters,
                                      DeviceContext& device, const EngineOptions& options) {
    return SequencePlanner(
        detail::make_sequence_planner_impl(parameters, &peer_parameters, device, options));
}

std::unique_ptr<Program> create_program(const execution::Parameters& parameters,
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

std::unique_ptr<Program> create_program(const execution::Parameters& parameters,
                                        const execution::Parameters& peer_parameters,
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

} // namespace ninfer::models::qwen3_5
