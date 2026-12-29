#include "serve/metrics.h"

#include <functional>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>
#include <utility>

namespace ninfer::serve {

void EngineCounters::add(const RuntimeStats& stats) noexcept {
    prefill += stats.computed_prefill_tokens;
    decode += stats.committed_decode_tokens;
    reused += stats.reused_prompt_tokens;
    if (stats.expert_cache.present) {
        has_experts = true;
        cpu_experts += stats.expert_cache.decode_cpu_experts;
        gpu_experts += stats.expert_cache.decode_gpu_experts;
    }
}

std::string render_prometheus(const EngineMetrics& engine, const ServerMetrics& server) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(15);

    const auto describe = [&](std::string_view name, std::string_view help, std::string_view type) {
        out << "# HELP capy_flash_" << name << ' ' << help << '\n'
            << "# TYPE capy_flash_" << name << ' ' << type << '\n';
    };
    const auto gauge = [&](std::string_view name, std::string_view help, auto value) {
        describe(name, help, "gauge");
        out << "capy_flash_" << name << ' ' << value << '\n';
    };
    const auto counter = [&](std::string_view name, std::string_view help, std::uint64_t value) {
        describe(name, help, "counter");
        out << "capy_flash_" << name << ' ' << value << '\n';
    };

    gauge("engine_loaded", "Whether the Engine is loaded.", engine.loaded);
    gauge("requests_running", "Requests running in the Engine.", engine.running);
    gauge("requests_waiting", "Requests waiting in the Engine queue.", engine.waiting);
    if (engine.kv_usage) {
        gauge("kv_cache_usage_ratio",
              "Fraction of main device KV pages occupied, including leases.", *engine.kv_usage);
    }
    counter("requests_completed_total", "Generation requests completed successfully.",
            server.completed);
    counter("requests_failed_total", "Generation requests that failed after starting.",
            server.failed);
    counter("requests_rejected_total", "Generation requests rejected before starting.",
            server.rejected);

    const auto& counts = engine.counters;
    counter("prefill_tokens_total", "Prompt tokens computed by the Engine.", counts.prefill);
    counter("decode_tokens_total", "Decode tokens committed by the Engine.", counts.decode);
    counter("prefix_cache_hit_tokens_total", "Prompt tokens reused from cache.", counts.reused);
    if (counts.has_experts) {
        counter("decode_cpu_experts_total", "Decode expert misses computed on the CPU.",
                counts.cpu_experts);
        counter("decode_gpu_experts_total", "Decode expert misses computed on the GPU.",
                counts.gpu_experts);
    }

    // Group devices by family. An unavailable NVML field is different from a measured zero.
    const auto gpu_gauge = [&](std::string_view name, std::string_view help, auto read) {
        bool first = true;
        for (const auto& gpu : server.gpus) {
            const auto& value = std::invoke(read, gpu);
            if (!value) { continue; }
            if (first) {
                describe(name, help, "gauge");
                first = false;
            }
            out << "capy_flash_" << name << "{device=\"" << gpu.device << "\"} " << *value << '\n';
        }
    };
    gpu_gauge("gpu_utilization_ratio", "Fraction of time the GPU was busy.",
              [](const GpuTelemetrySample& gpu) -> std::optional<double> {
                  if (!gpu.utilization_percent) { return std::nullopt; }
                  return *gpu.utilization_percent / 100.0;
              });
    gpu_gauge("gpu_memory_used_bytes", "Device memory in use.",
              &GpuTelemetrySample::memory_used_bytes);
    gpu_gauge("gpu_temperature_celsius", "GPU temperature in degrees Celsius.",
              &GpuTelemetrySample::temperature_celsius);
    gpu_gauge("gpu_power_watts", "GPU board power draw in watts.",
              &GpuTelemetrySample::power_watts);
    return std::move(out).str();
}

} // namespace ninfer::serve
