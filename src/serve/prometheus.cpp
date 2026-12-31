#include "serve/metrics.h"

#include <functional>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>
#include <utility>

namespace ninfer::serve {

namespace {

// Prometheus text format 0.0.4. Names and help are fixed literals, and the sole
// label is a numeric CUDA device ID.
class Exposition {
public:
    Exposition() {
        out_.imbue(std::locale::classic());
        out_ << std::setprecision(15);
    }

    void gauge(std::string_view name, std::string_view help, auto value) {
        sample(name, help, "gauge", value);
    }

    void counter(std::string_view name, std::string_view help, std::uint64_t value) {
        sample(name, help, "counter", value);
    }

    void devices(std::string_view name, std::string_view help,
                 const std::vector<GpuTelemetrySample>& gpus, auto read) {
        // Emit metadata once, and only if a device supplied a reading.
        bool first = true;
        for (const auto& gpu : gpus) {
            const auto& value = std::invoke(read, gpu);
            if (!value) { continue; }
            if (first) {
                describe(name, help, "gauge");
                first = false;
            }
            out_ << "capy_flash_" << name << "{device=\"" << gpu.device << "\"} " << *value << '\n';
        }
    }

    [[nodiscard]] std::string finish() && { return std::move(out_).str(); }

private:
    void describe(std::string_view name, std::string_view help, std::string_view type) {
        out_ << "# HELP capy_flash_" << name << ' ' << help << '\n'
             << "# TYPE capy_flash_" << name << ' ' << type << '\n';
    }

    void sample(std::string_view name, std::string_view help, std::string_view type, auto value) {
        describe(name, help, type);
        out_ << "capy_flash_" << name << ' ' << value << '\n';
    }

    std::ostringstream out_;
};

std::optional<double> utilization_ratio(const GpuTelemetrySample& gpu) {
    if (!gpu.utilization_percent) { return std::nullopt; }
    return *gpu.utilization_percent / 100.0;
}

} // namespace

std::string render_prometheus(const EngineMetrics& engine, const ServerMetrics& server) {
    Exposition out;
    out.gauge("engine_loaded", "Whether the Engine is loaded.", engine.loaded);
    out.gauge("requests_running", "Requests running in the Engine.", engine.running);
    out.gauge("requests_waiting", "Requests waiting in the Engine queue.", engine.waiting);
    if (engine.kv_usage) {
        out.gauge("kv_cache_usage_ratio",
                  "Fraction of main device KV pages occupied, including leases.", *engine.kv_usage);
    }
    out.counter("requests_completed_total", "Generation requests completed successfully.",
                server.completed);
    out.counter("requests_failed_total", "Generation requests that failed after starting.",
                server.failed);
    out.counter("requests_rejected_total", "Generation requests rejected before starting.",
                server.rejected);

    const auto& counts = engine.counters;
    out.counter("prefill_tokens_total", "Prompt tokens computed by the Engine.", counts.prefill);
    out.counter("decode_tokens_total", "Decode tokens committed by the Engine.", counts.decode);
    out.counter("prefix_cache_hit_tokens_total", "Prompt tokens reused from cache.", counts.reused);
    if (counts.has_experts) {
        out.counter("decode_cpu_experts_total", "Decode expert misses computed on the CPU.",
                    counts.cpu_experts);
        out.counter("decode_gpu_experts_total", "Decode expert misses computed on the GPU.",
                    counts.gpu_experts);
    }

    out.devices("gpu_utilization_ratio", "Fraction of time the GPU was busy.", server.gpus,
                utilization_ratio);
    out.devices("gpu_memory_used_bytes", "Device memory in use.", server.gpus,
                &GpuTelemetrySample::memory_used_bytes);
    out.devices("gpu_temperature_celsius", "GPU temperature in degrees Celsius.", server.gpus,
                &GpuTelemetrySample::temperature_celsius);
    out.devices("gpu_power_watts", "GPU board power draw in watts.", server.gpus,
                &GpuTelemetrySample::power_watts);
    return std::move(out).finish();
}

} // namespace ninfer::serve
