#pragma once

// GPU <-> CPU handshake of the relu² routed experts a layer computes on the host: the protocol,
// flags, routing log, miss split and accumulate of ops::host::HostMoeMailbox
// (ops/host_moe/host_moe_mailbox.h, whose header comment describes it and whose shared types and
// device-share functions this one uses), with HostRelu2Executor serving the doorbells.
// Adapted from src/ops/host_moe/host_moe_mailbox.h.

#include "ops/host_moe/host_moe_mailbox.h"
#include "ops/host_relu2/host_relu2_executor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::ops::host {

struct HostRelu2Residency;

struct HostRelu2MailboxConfig {
    int device                = 0;
    std::int32_t layers       = 0;
    std::int32_t max_tokens   = kHostMaxTokens; // tokens of one publish (any; buffers scale)
    std::int32_t top_k        = 0;
    std::int32_t hidden       = 0;
    std::int32_t intermediate = 0;
    std::vector<int> cpus; // pool cpus; cpus[0] runs the service thread
    // `cpus` is the caller's explicit list (RoutedExpertOptions::cpus): each cpu is checked.
    bool cpus_explicit = false;
    HostRelu2Executor::Options executor;
    double idle_ms              = 200.0;
    std::int64_t trace_capacity = 0; // timing records kept (0 = no trace)
    // Routing log for the owner's cache policy (publish_table): per layer the full routed ids of
    // up to this many tokens (0 = no log).
    std::int32_t route_log_tokens = 0;
    // %globaltimer stamps per layer (publish_table, stamp, accumulate), for timing breakdowns.
    bool gpu_stamps = false;
};

class HostRelu2Mailbox {
public:
    static constexpr std::uint32_t kReleased = 0x7fffffffU;

    // `layers[l]` = host banks of MoE layer l; they must outlive the mailbox.
    HostRelu2Mailbox(HostRelu2MailboxConfig config, std::vector<HostRelu2Layer> layers);
    ~HostRelu2Mailbox();
    HostRelu2Mailbox(const HostRelu2Mailbox&)            = delete;
    HostRelu2Mailbox& operator=(const HostRelu2Mailbox&) = delete;

    // Capturable. x [tokens, hidden], ids / alpha [tokens, top_k] on the device; device_slot
    // [tokens, top_k] = slot of the routed expert on this device or -1 (nullptr: all on the host).
    void publish(cudaStream_t stream, std::int32_t layer, std::int32_t tokens,
                 const __nv_bfloat16* x, const std::int32_t* ids, const float* alpha,
                 const std::int32_t* device_slot) const;
    // Capturable. As publish, for a device that holds an expert iff slot_table[id] >= 0
    // (slot_table: the layer's I32 [experts] table, read on the device at execution), and logs
    // the full routed ids at token offset `log_offset` of the layer's routing log (requires
    // route_log_tokens >= log_offset + tokens). With a split (mode != Off; tokens <= 8,
    // share.reads required) the device's share of the misses is left out of the host's ids and
    // written to `share` (HostMoeSplit, HostMoeDeviceShare), and its size to the routing log.
    void publish_table(cudaStream_t stream, std::int32_t layer, std::int32_t tokens,
                       const __nv_bfloat16* x, const std::int32_t* ids, const float* alpha,
                       const std::int32_t* slot_table, std::int32_t experts,
                       std::int32_t log_offset, const HostMoeSplit& split = {},
                       const HostMoeDeviceShare& share = {}) const;
    // Capturable. Only the routing log of `layer`, as publish_table writes it (ids at token offset
    // `log_offset`, then the published flag): no x, no doorbell, the host executor is not involved
    // (a prefill call whose routed experts all run on the device). Requires a routing log.
    void log_routes(cudaStream_t stream, std::int32_t layer, std::int32_t tokens,
                    const std::int32_t* ids, std::int32_t log_offset) const;
    // Capturable. Writes the device %globaltimer into stamp `index` of `layer` (gpu_stamps only).
    void stamp(cudaStream_t stream, std::int32_t layer, std::int32_t index) const;
    // Capturable. Waits for layer's host partial and adds it: y [tokens, hidden] BF16 (y = bf16(y +
    // p)).
    void accumulate(cudaStream_t stream, std::int32_t layer, std::int32_t tokens,
                    __nv_bfloat16* y) const;
    // Same, into an FP32 accumulator: y += device_partial (FP32 [tokens, hidden] in device memory,
    // when given: e.g. the device's own reads of host experts), then y += the host partial.
    void accumulate(cudaStream_t stream, std::int32_t layer, std::int32_t tokens, float* y,
                    const float* device_partial = nullptr) const;

    void release() noexcept;

    [[nodiscard]] bool failed() const noexcept { return failed_.load(std::memory_order_acquire); }

    [[nodiscard]] std::string error() const;

    [[nodiscard]] HostMoeRouteLog route_log(std::int32_t layer) const noexcept;
    // Device experts / routes of `layer`'s split publishes since the flags were cleared.
    [[nodiscard]] std::int64_t device_share_experts(std::int32_t layer) const noexcept;
    [[nodiscard]] std::int64_t device_share_routes(std::int32_t layer) const noexcept;

    // Host experts / calls served since construction (all layers; any thread).
    [[nodiscard]] std::int64_t host_experts_served() const noexcept {
        return served_experts_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::int64_t host_calls_served() const noexcept {
        return served_calls_.load(std::memory_order_relaxed);
    }

    // Cost fit (--miss-split calibrate): the service records up to `max_samples` decode calls
    // with host experts from now on; samples() copies them (any thread).
    void collect_cost_samples(std::int64_t max_samples);
    [[nodiscard]] std::vector<HostMoeCostSample> cost_samples() const;

    // Clears every layer's `published` word and split words (no window in flight).
    void clear_route_flags() noexcept;
    // Stamps of `layer` (gpu_stamps; nullptr otherwise): kStampCount words, device clock.
    [[nodiscard]] const volatile std::uint64_t* gpu_stamps(std::int32_t layer) const noexcept;
    // Offset to add to a device %globaltimer value to get now_ns() time (min over `rounds` probes,
    // error ~1 us). Uses `stream`; call with no window in flight.
    [[nodiscard]] std::int64_t calibrate_clock(cudaStream_t stream, int rounds = 32) const;

    // Records served so far (in order); call with no window in flight.
    [[nodiscard]] std::vector<HostMoeTraceRecord> trace() const;
    void clear_trace() noexcept;
    [[nodiscard]] static std::int64_t now_ns() noexcept;

    // Calls of `layer` served so far (incremented right after its done flag is written): the
    // host executor is idle for that layer once the count moved past a value read before the
    // layer's doorbell.
    [[nodiscard]] std::uint32_t served(std::int32_t layer) const noexcept {
        return served_[static_cast<std::size_t>(layer)].load(std::memory_order_acquire);
    }

private:
    struct SlotView {
        volatile std::uint32_t* ready  = nullptr;
        volatile std::uint32_t* done   = nullptr;
        volatile std::uint32_t* tokens = nullptr;
        volatile std::uint32_t* active = nullptr;
        std::int32_t* ids              = nullptr;
        float* alpha                   = nullptr;
        std::uint16_t* x               = nullptr;
        float* out                     = nullptr;
    };

    [[nodiscard]] SlotView slot(std::int32_t layer) const noexcept;
    void publish_impl(cudaStream_t stream, std::int32_t layer, std::int32_t tokens,
                      const __nv_bfloat16* x, const std::int32_t* ids, const float* alpha,
                      const HostRelu2Residency& resident, std::int32_t log_offset) const;
    [[nodiscard]] unsigned long long* accumulate_stamp(std::int32_t layer) const noexcept;
    void service();
    void serve(HostRelu2Executor& executor, std::int32_t layer);

    HostRelu2MailboxConfig config_;
    std::vector<HostRelu2Layer> layers_;
    std::size_t ids_off_ = 0, alpha_off_ = 0, x_off_ = 0, out_off_ = 0;
    std::size_t log_off_ = 0, log_stride_ = 0, stamp_off_ = 0, clock_off_ = 0;
    std::byte* host_   = nullptr; // mapped allocation (same address on the device: UVA)
    std::byte* device_ = nullptr;

    std::thread service_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> failed_{false};
    std::atomic<int> started_{0}; // 1 = running, -1 = startup failed
    mutable std::mutex error_mutex_;
    std::string error_;
    std::vector<HostMoeTraceRecord> trace_;
    std::atomic<std::int64_t> trace_size_{0};
    std::unique_ptr<std::atomic<std::uint32_t>[]> served_;
    std::atomic<std::int64_t> served_experts_{0};
    std::atomic<std::int64_t> served_calls_{0};
    std::atomic<std::int64_t> cost_capacity_{0};
    mutable std::mutex cost_mutex_;
    std::vector<HostMoeCostSample> cost_samples_;
};


} // namespace ninfer::ops::host
