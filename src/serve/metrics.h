#pragma once

#include "ninfer/types.h"
#include "serve/gpu_telemetry.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

struct EngineCounters {
    std::uint64_t prefill     = 0;
    std::uint64_t decode      = 0;
    std::uint64_t reused      = 0;
    bool has_experts          = false;
    std::uint64_t cpu_experts = 0;
    std::uint64_t gpu_experts = 0;

    void add(const RuntimeStats& stats) noexcept;
};

struct EngineMetrics {
    bool loaded = false;
    EngineCounters counters;
    std::uint32_t running = 0;
    std::uint32_t waiting = 0;
    std::optional<double> kv_usage;
};

struct ServerMetrics {
    std::uint64_t completed = 0;
    std::uint64_t failed    = 0;
    std::uint64_t rejected  = 0;
    std::vector<GpuTelemetrySample> gpus;
};

[[nodiscard]] std::string render_prometheus(const EngineMetrics& engine,
                                            const ServerMetrics& server);

} // namespace ninfer::serve
