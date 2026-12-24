#pragma once

// Prefill expert streaming of the Mistral 5 offload backend (M5OffloadExperts).
//
// A layer of a wide chunk (m5_experts.h, kM5StreamAheadColumns) is planned ahead of its routing
// instead, after the previous layer's expert kernels (plan_ahead: every non-resident expert of
// the partition), so its copies overlap the next block's mixer.
//
// A prefill chunk of a few thousand tokens routes to most experts of every layer, very unevenly
// (8192 tokens of text: ~90 of the 512 experts get no token, half of them fewer than ~34). Per
// layer, right after the router, the layer is planned on the device from its own routing
// (ops::moe_relu2_stream_plan): the experts no token routes to are left out, the least-routed ones
// go to the host executor while its estimated time stays within the copy time of the others (when
// the backend asks for a host share), and the rest run on the GPU, from their cache slot when
// resident, else copied from the pinned host bank into a ring of device slots
// (ops::moe_relu2_stream_copy, SM loads over PCIe on a high-priority copy stream: the copy engine
// stays free for the tp 2 exchanges, which would otherwise queue behind a whole layer of experts).
// The copies come in `groups` groups (ascending ids, each with its own slot table): the compute
// stream waits for a group's copy before that group's expert kernel (ops::moe_grouped_relu2), so
// the kernel of a group overlaps the copy of the next.
//
// The ring is a contiguous run of slot-pool slots the backend took from the ExpertCache for the
// duration (the base slots of its last few layers, or the slots of elastic columns), given per
// window, so streaming costs no device memory beyond the pool. A layer is planned on the compute
// stream after the previous layer's expert kernel (the routed stream runs them in order) and its
// copy waits for its plan, so every layer copies into the ring from its first slot and no copy
// overwrites a slot an expert kernel still reads.

#include "core/tensor.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/moe_relu2_stream.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace ninfer::models::mistral5::execution {

class M5ExpertStream {
public:
    struct Config {
        int device           = 0;
        std::int32_t layers  = 0; // streamable layers [0, layers): the Text layers
        std::int32_t experts = 512;
        std::vector<ops::Relu2SlotPool> banks; // [layers] the pinned host banks (slot = expert)
        ops::Relu2SlotPool pool;               // this device's slot pool
        std::int32_t* tables = nullptr;        // device I32 [layers * experts]
        // Experts e with e % partitions == partition are this device's (tp 2: one stream per
        // GPU, each over its own link); the others are -1 in its tables and never copied.
        std::int32_t partitions = 1;
        std::int32_t partition  = 0;
        // Pinned fallback: [layers] 0 = the layer's bank is pageable and never streamed
        // (its prefill calls take the backend's CPU path); empty = every layer streams.
        std::vector<std::uint8_t> streamable;
        std::int32_t copy_blocks = 16; // CTAs of each copy kernel
        std::int32_t groups      = 1;  // copy groups, 1..ops::kRelu2StreamMaxGroups
    };

    [[nodiscard]] bool streams(std::int32_t layer) const noexcept {
        return layer >= 0 && layer < config_.layers &&
               (config_.streamable.empty() ||
                config_.streamable[static_cast<std::size_t>(layer)] != 0);
    }

    // Counters of a window's planned layers (read_stats).
    struct Stats {
        std::int64_t layers   = 0;
        std::int64_t streamed = 0; // experts copied
        std::int64_t bytes    = 0;
        std::int64_t host     = 0; // experts left to the host executor
        std::int64_t routed   = 0; // experts with at least one route
    };

    explicit M5ExpertStream(Config config);
    ~M5ExpertStream();
    M5ExpertStream(const M5ExpertStream&)            = delete;
    M5ExpertStream& operator=(const M5ExpertStream&) = delete;

    // Starts a window. `wait_first` (may be null) is waited for before the window's first copy
    // (the ExpertCache's lend event). The window's ring is the pool slots
    // [ring_first, ring_first + ring_slots), at least one layer of this device's partition, which
    // nothing else reads or writes until end_window.
    void begin_window(cudaEvent_t wait_first, std::int32_t ring_first, std::int32_t ring_slots);
    // Plans `layer` from its routing `ids` I32 [K,T] on `compute` and copies the planned experts
    // on the copy stream. `resident`: this device's published slot table of the layer (null when
    // the layer holds no residents, e.g. lent); `host_share`: the cost model of the host's share
    // (null: none); with `host_table` the plan also writes the host's publish table
    // (host_table(layer)).
    void plan(std::int32_t layer, const Tensor& ids, const std::int32_t* resident,
              const ops::Relu2StreamCost* host_share, bool host_table, cudaStream_t compute);
    // Plans `layer` before its routing is known: every expert of this device's partition the
    // `resident` table does not hold (ops::Relu2StreamPlan::every_expert), on `compute`, and
    // starts its copies; the layer's plan() then keeps this plan (its routing goes to the
    // tables only through the expert kernel's ids). The ring must be free of the previous
    // layer's experts when `compute` reaches the plan: issue it after that layer's expert
    // kernels. No host share.
    void plan_ahead(std::int32_t layer, const std::int32_t* resident, cudaStream_t compute);

    // Whether this window planned `layer` ahead: its tables then name every expert of the
    // partition, so they serve any call of the layer until the next layer's plan reuses the ring.
    [[nodiscard]] bool holds_partition(std::int32_t layer) const {
        return whole_.at(static_cast<std::size_t>(layer)) != 0;
    }

    // The compute stream waits for the copies of `group` of `layer` (after plan()).
    void acquire(std::int32_t layer, std::int32_t group, cudaStream_t compute);
    // Waits for every copy issued (window end or failure).
    void end_window() noexcept;
    // The counters of the last window's planned layers (after end_window; reads the device).
    [[nodiscard]] Stats read_stats() const;

    // Device slot table of `group` of `layer` (valid on the compute stream after plan()).
    [[nodiscard]] const std::int32_t* table(std::int32_t layer, std::int32_t group) const {
        if (group == 0) {
            return config_.tables + static_cast<std::size_t>(layer) * config_.experts;
        }
        return plan_words(layer) + ops::kRelu2StreamPlanWords + 512 +
               static_cast<std::size_t>(group - 1) * 512;
    }

    // Device publish table of `layer` for the host executor (-1: the host computes the expert).
    [[nodiscard]] const std::int32_t* host_table(std::int32_t layer) const {
        return plans_ + static_cast<std::size_t>(layer) * kLayerWords + ops::kRelu2StreamPlanWords;
    }

    [[nodiscard]] const Config& config() const noexcept { return config_; }

private:
    // Per layer: the plan, the host table, the tables of groups 1.. .
    static constexpr std::int32_t kLayerWords =
        ops::kRelu2StreamPlanWords + 512 * ops::kRelu2StreamMaxGroups;

    [[nodiscard]] std::int32_t* plan_words(std::int32_t layer) const {
        return plans_ + static_cast<std::size_t>(layer) * kLayerWords;
    }

    Config config_;
    cudaStream_t copy_   = nullptr;    // high priority
    std::int32_t* plans_ = nullptr;    // device [layers][kLayerWords]
    std::vector<cudaEvent_t> planned_; // [layers] after the plan on the compute stream
    std::vector<cudaEvent_t> ready_;   // [layers * groups] after each copy on the copy stream

    // Window state.
    cudaEvent_t wait_first_  = nullptr;
    std::int32_t ring_first_ = 0;
    std::int32_t ring_slots_ = 0;
    bool open_               = false;
    std::vector<std::uint8_t> planned_layers_; // [layers] planned in this window
    std::vector<std::uint8_t> ahead_;          // [layers] planned ahead, plan() not yet called
    std::vector<std::uint8_t> whole_;          // [layers] planned ahead in this window

    void issue(std::int32_t layer, const Tensor& ids, const std::int32_t* resident,
               const ops::Relu2StreamCost* host_share, bool host_table, bool every,
               cudaStream_t compute);
};

} // namespace ninfer::models::mistral5::execution
