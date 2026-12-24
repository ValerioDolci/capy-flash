#include "models/mistral5/execution/m5_expert_stream.h"

#include "core/device.h"       // CUDA_CHECK
#include "core/device_scope.h" // ScopedCurrentDevice

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {

M5ExpertStream::M5ExpertStream(Config config) : config_(std::move(config)) {
    const Config& c = config_;
    if (c.layers <= 0 || c.experts != 512 || c.partitions < 1 || c.partitions > 2 ||
        c.tables == nullptr || c.banks.size() != static_cast<std::size_t>(c.layers) ||
        c.partition < 0 || c.partition >= c.partitions || c.copy_blocks < 1 ||
        c.copy_blocks > 1024 || c.groups < 1 || c.groups > ops::kRelu2StreamMaxGroups ||
        c.pool.up_codes.base == nullptr ||
        (!c.streamable.empty() && c.streamable.size() != static_cast<std::size_t>(c.layers))) {
        throw std::invalid_argument("Mistral 5 expert stream: invalid configuration");
    }
    ScopedCurrentDevice scope(c.device);
    int lowest = 0, highest = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lowest, &highest));
    CUDA_CHECK(cudaStreamCreateWithPriority(&copy_, cudaStreamNonBlocking, highest));
    void* plans = nullptr;
    CUDA_CHECK(cudaMalloc(&plans,
                          static_cast<std::size_t>(c.layers) * kLayerWords * sizeof(std::int32_t)));
    plans_ = static_cast<std::int32_t*>(plans);
    planned_.assign(static_cast<std::size_t>(c.layers), nullptr);
    ready_.assign(static_cast<std::size_t>(c.layers) * c.groups, nullptr);
    for (cudaEvent_t& e : planned_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    for (cudaEvent_t& e : ready_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    planned_layers_.assign(static_cast<std::size_t>(c.layers), 0);
}

M5ExpertStream::~M5ExpertStream() {
    if (cudaSetDevice(config_.device) != cudaSuccess) { return; }
    if (copy_ != nullptr) { (void)cudaStreamSynchronize(copy_); }
    for (cudaEvent_t e : planned_) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    for (cudaEvent_t e : ready_) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    if (copy_ != nullptr) { (void)cudaStreamDestroy(copy_); }
    if (plans_ != nullptr) { (void)cudaFree(plans_); }
}

void M5ExpertStream::begin_window(cudaEvent_t wait_first, std::int32_t ring_first,
                                  std::int32_t ring_slots) {
    const std::int32_t partition_experts =
        (config_.experts + config_.partitions - 1) / config_.partitions;
    if (ring_first < 0 || ring_slots < partition_experts ||
        ring_first + ring_slots > config_.pool.slots) {
        throw std::invalid_argument("Mistral 5 expert stream: the ring needs at least one layer of "
                                    "this device's partition inside the pool");
    }
    wait_first_ = wait_first;
    ring_first_ = ring_first;
    ring_slots_ = ring_slots;
    open_       = true;
    std::fill(planned_layers_.begin(), planned_layers_.end(), 0);
    ahead_.assign(planned_layers_.size(), 0);
    whole_.assign(planned_layers_.size(), 0);
}

void M5ExpertStream::plan(std::int32_t layer, const Tensor& ids, const std::int32_t* resident,
                          const ops::Relu2StreamCost* host_share, bool host_table,
                          cudaStream_t compute) {
    if (layer >= 0 && static_cast<std::size_t>(layer) < ahead_.size() &&
        ahead_[static_cast<std::size_t>(layer)] != 0) {
        if (host_share != nullptr || host_table) {
            throw std::logic_error("Mistral 5 expert stream: a layer planned ahead takes no "
                                   "host share");
        }
        ahead_[static_cast<std::size_t>(layer)] = 0; // planned, copying since plan_ahead
        return;
    }
    issue(layer, ids, resident, host_share, host_table, false, compute);
}

void M5ExpertStream::plan_ahead(std::int32_t layer, const std::int32_t* resident,
                                cudaStream_t compute) {
    const Tensor none(nullptr, DType::I32, {1, 1});
    issue(layer, none, resident, nullptr, false, true, compute);
    ahead_.at(static_cast<std::size_t>(layer)) = 1;
    whole_.at(static_cast<std::size_t>(layer)) = 1;
}

void M5ExpertStream::issue(std::int32_t layer, const Tensor& ids, const std::int32_t* resident,
                           const ops::Relu2StreamCost* host_share, bool host_table, bool every,
                           cudaStream_t compute) {
    if (!open_) { throw std::logic_error("Mistral 5 expert stream: no open window"); }
    if (!streams(layer)) {
        throw std::logic_error("Mistral 5 expert stream: layer " + std::to_string(layer) +
                               " is not streamed (pageable bank)");
    }
    const auto l = static_cast<std::size_t>(layer);
    ScopedCurrentDevice scope(config_.device);
    ops::Relu2StreamPlan p;
    p.partitions   = config_.partitions;
    p.partition    = config_.partition;
    p.ring_first   = ring_first_;
    p.ring_slots   = ring_slots_;
    p.host_share   = host_share != nullptr;
    p.groups       = config_.groups;
    p.every_expert = every;
    if (host_share != nullptr) { p.cost = *host_share; }
    std::int32_t* words = plan_words(layer);
    ops::moe_relu2_stream_plan(
        ids, resident, p, config_.tables + l * config_.experts,
        config_.groups > 1 ? words + ops::kRelu2StreamPlanWords + 512 : nullptr,
        host_table ? words + ops::kRelu2StreamPlanWords : nullptr, words, compute);
    CUDA_CHECK(cudaEventRecord(planned_[l], compute));
    if (wait_first_ != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(copy_, wait_first_, 0));
        wait_first_ = nullptr;
    }
    CUDA_CHECK(cudaStreamWaitEvent(copy_, planned_[l], 0));
    for (std::int32_t g = 0; g < config_.groups; ++g) {
        ops::moe_relu2_stream_copy(words, config_.banks[l], config_.pool, ring_first_, g,
                                   config_.copy_blocks, copy_);
        CUDA_CHECK(cudaEventRecord(ready_[l * config_.groups + g], copy_));
    }
    planned_layers_[l] = 1;
}

void M5ExpertStream::acquire(std::int32_t layer, std::int32_t group, cudaStream_t compute) {
    if (layer < 0 || layer >= config_.layers || group < 0 || group >= config_.groups ||
        planned_layers_[static_cast<std::size_t>(layer)] == 0) {
        throw std::logic_error("Mistral 5 expert stream: layer " + std::to_string(layer) +
                               " acquired before its plan");
    }
    CUDA_CHECK(cudaStreamWaitEvent(
        compute, ready_[static_cast<std::size_t>(layer) * config_.groups + group], 0));
}

void M5ExpertStream::end_window() noexcept {
    if (copy_ != nullptr && cudaSetDevice(config_.device) == cudaSuccess) {
        (void)cudaStreamSynchronize(copy_);
    }
    open_       = false;
    wait_first_ = nullptr;
}

M5ExpertStream::Stats M5ExpertStream::read_stats() const {
    Stats s;
    ScopedCurrentDevice scope(config_.device);
    std::int32_t header[ops::kRelu2StreamHeader] = {};
    for (std::int32_t l = 0; l < config_.layers; ++l) {
        if (planned_layers_[static_cast<std::size_t>(l)] == 0) { continue; }
        CUDA_CHECK(cudaMemcpy(header, plan_words(l), sizeof(header), cudaMemcpyDeviceToHost));
        ++s.layers;
        s.streamed += header[ops::kRelu2StreamCopies];
        s.host += header[ops::kRelu2StreamHostExperts];
        s.routed += header[ops::kRelu2StreamRouted];
    }
    s.bytes = s.streamed * ops::kMoeM5Nano.expert_bytes();
    return s;
}

} // namespace ninfer::models::mistral5::execution
