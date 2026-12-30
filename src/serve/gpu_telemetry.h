#pragma once

// GPU clock, power, temperature, utilization and memory samples for the request JSONL `throughput`
// event and GET /stats. The NVIDIA Management Library is loaded at run time (dlopen of
// libnvidia-ml.so.1, installed with the driver), so the build needs no NVML headers or link
// dependency and a host without it simply records no samples. Sampling runs on the statistics
// threads, never on the request path. Both readers share one handle per board.

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::serve {

struct GpuTelemetryDevice {
    int device = 0;   // CUDA device id, as in --devices.
    std::string uuid; // "GPU-xxxxxxxx-...", the identity NVML and CUDA share.
};

// One device at the end of a statistics interval. A value is empty when NVML could not read it.
struct GpuTelemetrySample {
    int device = 0;
    std::optional<std::uint32_t> sm_clock_mhz;
    std::optional<std::uint32_t> memory_clock_mhz;
    // NVML board power draw (the driver's own short average), at the end of the interval.
    std::optional<double> power_watts;
    // Energy the board consumed since the previous sample, i.e. over the interval.
    std::optional<double> energy_joules;
    std::optional<std::uint32_t> temperature_celsius;
    // NVML clocks-event (throttle) reason bits active at the end of the interval.
    std::optional<std::uint64_t> clock_event_reasons;
    // For GET /stats: the driver's utilization over its last sample period, device memory, the
    // first fan's speed and the enforced power limit.
    std::optional<std::uint32_t> utilization_percent;
    std::optional<std::uint32_t> memory_utilization_percent;
    std::optional<std::uint64_t> memory_used_bytes;
    std::optional<std::uint64_t> memory_total_bytes;
    std::optional<std::uint32_t> fan_percent;
    std::optional<double> power_limit_watts;
};

// Stable names of the NVML clocks-event reason bits, lowest bit first; an undefined bit is named
// by its hexadecimal value.
[[nodiscard]] std::vector<std::string> clock_event_reason_names(std::uint64_t reasons);

struct GpuLoss {
    GpuTelemetryDevice identity;
    std::optional<GpuTelemetrySample> last_sample;
    std::chrono::milliseconds age{};
};

class GpuTelemetry {
public:
    // Called once per lost device during startup or on whichever statistics thread
    // observes the loss first. Different boards can report concurrently. Optional
    // counters that the driver cannot read do not imply device loss.
    using LossHandler = std::function<void(const GpuLoss&)>;
    explicit GpuTelemetry(std::vector<GpuTelemetryDevice> devices, LossHandler on_loss = {});
    ~GpuTelemetry();

    GpuTelemetry(const GpuTelemetry&)            = delete;
    GpuTelemetry& operator=(const GpuTelemetry&) = delete;

    // False when libnvidia-ml.so.1 or nvmlInit is unavailable.
    [[nodiscard]] bool available() const noexcept;

    // Resolved once at startup, in construction order. Unknown names are empty.
    [[nodiscard]] std::vector<std::string> names() const;

    // Each reader has its own energy baseline. Concurrent polls of the same board are
    // serialized so neither reader can reuse a lost handle or overwrite its last good sample.
    // One entry per device in construction order, or nullopt when NVML is unavailable.
    enum class Reader { Live, RequestLog };
    [[nodiscard]] std::optional<std::vector<GpuTelemetrySample>> sample(Reader reader);

private:
    struct Library;
    struct Device;
    std::unique_ptr<Library> library_;
    LossHandler on_loss_;
    std::vector<Device> devices_;
};

} // namespace ninfer::serve
