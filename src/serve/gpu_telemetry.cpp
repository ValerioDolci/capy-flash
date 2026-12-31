#include "serve/gpu_telemetry.h"

#include <dlfcn.h>

#include <cstdio>
#include <iterator>
#include <mutex>
#include <utility>

namespace ninfer::serve {
namespace {

// The subset of the NVML C ABI used here (nvml.h, stable since the r3xx drivers). Enumerations
// are passed as int, the C ABI of an enum argument.
using NvmlReturn                     = int;
using NvmlDevice                     = struct NvmlDeviceOpaque*;
constexpr NvmlReturn kNvmlSuccess    = 0;
constexpr NvmlReturn kNvmlGpuIsLost  = 15; // NVML_ERROR_GPU_IS_LOST
constexpr int kNvmlClockSm           = 1;  // NVML_CLOCK_SM
constexpr int kNvmlClockMemory       = 2;  // NVML_CLOCK_MEM
constexpr int kNvmlTemperatureGpu    = 0;  // NVML_TEMPERATURE_GPU
constexpr const char* kNvmlLibrary   = "libnvidia-ml.so.1";
constexpr const char* kReasonNames[] = {
    "gpu_idle",                    // 0x1
    "applications_clocks_setting", // 0x2: application or locked clocks
    "sw_power_cap",                // 0x4
    "hw_slowdown",                 // 0x8
    "sync_boost",                  // 0x10
    "sw_thermal_slowdown",         // 0x20
    "hw_thermal_slowdown",         // 0x40
    "hw_power_brake_slowdown",     // 0x80
    "display_clock_setting",       // 0x100
};

using InitFn         = NvmlReturn (*)();
using ShutdownFn     = NvmlReturn (*)();
using HandleByUuidFn = NvmlReturn (*)(const char*, NvmlDevice*);
using ClockInfoFn    = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
using PowerUsageFn   = NvmlReturn (*)(NvmlDevice, unsigned int*);
using TotalEnergyFn  = NvmlReturn (*)(NvmlDevice, unsigned long long*);
using TemperatureFn  = NvmlReturn (*)(NvmlDevice, int, unsigned int*);
using EventReasonsFn = NvmlReturn (*)(NvmlDevice, unsigned long long*);

struct NvmlUtilization { // nvmlUtilization_t
    unsigned int gpu;
    unsigned int memory;
};

struct NvmlMemory { // nvmlMemory_t (v1)
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

using UtilizationFn = NvmlReturn (*)(NvmlDevice, NvmlUtilization*);
using MemoryInfoFn  = NvmlReturn (*)(NvmlDevice, NvmlMemory*);
using FanSpeedFn    = NvmlReturn (*)(NvmlDevice, unsigned int*);
using PowerLimitFn  = NvmlReturn (*)(NvmlDevice, unsigned int*);
using NameFn        = NvmlReturn (*)(NvmlDevice, char*, unsigned int);

template <class Function>
Function symbol(void* handle, const char* name) {
    return reinterpret_cast<Function>(::dlsym(handle, name));
}

} // namespace

struct GpuTelemetry::Library {
    void* handle                  = nullptr;
    bool initialized              = false;
    ShutdownFn shutdown           = nullptr;
    HandleByUuidFn handle_by_uuid = nullptr;
    ClockInfoFn clock_info        = nullptr;
    PowerUsageFn power_usage      = nullptr;
    TotalEnergyFn total_energy    = nullptr;
    TemperatureFn temperature     = nullptr;
    EventReasonsFn event_reasons  = nullptr;
    UtilizationFn utilization     = nullptr;
    MemoryInfoFn memory_info      = nullptr;
    FanSpeedFn fan_speed          = nullptr;
    PowerLimitFn power_limit      = nullptr;
    NameFn name                   = nullptr;

    Library() {
        handle = ::dlopen(kNvmlLibrary, RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) { return; }
        const auto init = symbol<InitFn>(handle, "nvmlInit_v2");
        shutdown        = symbol<ShutdownFn>(handle, "nvmlShutdown");
        handle_by_uuid  = symbol<HandleByUuidFn>(handle, "nvmlDeviceGetHandleByUUID");
        if (init == nullptr || shutdown == nullptr || handle_by_uuid == nullptr ||
            init() != kNvmlSuccess) {
            return;
        }
        initialized  = true;
        clock_info   = symbol<ClockInfoFn>(handle, "nvmlDeviceGetClockInfo");
        power_usage  = symbol<PowerUsageFn>(handle, "nvmlDeviceGetPowerUsage");
        total_energy = symbol<TotalEnergyFn>(handle, "nvmlDeviceGetTotalEnergyConsumption");
        temperature  = symbol<TemperatureFn>(handle, "nvmlDeviceGetTemperature");
        // Renamed from "throttle" to "clocks event" reasons in the r535 API; same bits.
        event_reasons = symbol<EventReasonsFn>(handle, "nvmlDeviceGetCurrentClocksEventReasons");
        if (event_reasons == nullptr) {
            event_reasons =
                symbol<EventReasonsFn>(handle, "nvmlDeviceGetCurrentClocksThrottleReasons");
        }
        utilization = symbol<UtilizationFn>(handle, "nvmlDeviceGetUtilizationRates");
        memory_info = symbol<MemoryInfoFn>(handle, "nvmlDeviceGetMemoryInfo");
        fan_speed   = symbol<FanSpeedFn>(handle, "nvmlDeviceGetFanSpeed");
        power_limit = symbol<PowerLimitFn>(handle, "nvmlDeviceGetEnforcedPowerLimit");
        name        = symbol<NameFn>(handle, "nvmlDeviceGetName");
    }

    ~Library() {
        if (initialized) { (void)shutdown(); }
        if (handle != nullptr) { (void)::dlclose(handle); }
    }

    Library(const Library&)            = delete;
    Library& operator=(const Library&) = delete;
};

struct GpuTelemetry::Device {
    void open(const Library& nvml, GpuTelemetryDevice id, const LossHandler& on_loss) {
        identity = std::move(id);
        if (!nvml.initialized || identity.uuid.empty()) { return; }

        NvmlDevice resolved = nullptr;
        const auto status   = nvml.handle_by_uuid(identity.uuid.c_str(), &resolved);
        if (status != kNvmlSuccess) {
            if (status == kNvmlGpuIsLost && on_loss) { on_loss(loss()); }
            return;
        }
        if (!resolved) { return; }
        handle          = resolved;
        char buffer[96] = {};
        if (read(nvml.name, buffer, sizeof(buffer))) { name = buffer; }
        if (!handle && on_loss) { on_loss(loss()); }
    }

    GpuTelemetrySample sample(const Library& nvml, Reader reader, const LossHandler& on_loss) {
        GpuTelemetrySample result{.device = identity.device};
        std::unique_lock lock(mutex);
        if (!handle) { return result; }

        poll(nvml, reader, result);
        if (handle) {
            if (on_loss) { remember(result); }
            return result;
        }

        // Only the reader that retired the handle reaches here. Snapshot under the lock,
        // then let the other reader continue while the log sink runs.
        if (on_loss) {
            const auto report = loss();
            lock.unlock();
            on_loss(report);
        }
        return {.device = identity.device};
    }

    std::string name;

private:
    GpuTelemetryDevice identity;
    std::mutex mutex;
    NvmlDevice handle = nullptr;
    std::optional<unsigned long long> live_energy_mj;
    std::optional<unsigned long long> log_energy_mj;
    std::optional<GpuTelemetrySample> last_sample;
    std::chrono::steady_clock::time_point sampled_at{};

    void remember(const GpuTelemetrySample& sample) {
        // A poll with only unrelated counters (e.g. the fixed power limit) must not
        // displace the last readings we can actually report.
        if (!(sample.sm_clock_mhz || sample.memory_clock_mhz || sample.power_watts ||
              sample.temperature_celsius || sample.clock_event_reasons)) {
            return;
        }
        last_sample = sample;
        sampled_at  = std::chrono::steady_clock::now();
    }

    bool read(auto query, auto... args) {
        if (!handle || !query) { return false; }
        const auto status = query(handle, args...);
        if (status == kNvmlGpuIsLost) { handle = nullptr; }
        return status == kNvmlSuccess;
    }

    GpuLoss loss() const {
        using namespace std::chrono;
        const auto age = last_sample ? duration_cast<milliseconds>(steady_clock::now() - sampled_at)
                                     : milliseconds::zero();
        return {identity, last_sample, age};
    }

    void poll(const Library& nvml, Reader reader, GpuTelemetrySample& sample) {
        auto& previous_energy_mj = reader == Reader::Live ? live_energy_mj : log_energy_mj;
        unsigned int value       = 0;
        if (read(nvml.clock_info, kNvmlClockSm, &value)) { sample.sm_clock_mhz = value; }
        if (read(nvml.clock_info, kNvmlClockMemory, &value)) { sample.memory_clock_mhz = value; }
        if (read(nvml.power_usage, &value)) {
            sample.power_watts = static_cast<double>(value) * 1.0e-3;
        }
        if (read(nvml.temperature, kNvmlTemperatureGpu, &value)) {
            sample.temperature_celsius = value;
        }
        unsigned long long counter = 0;
        if (read(nvml.event_reasons, &counter)) { sample.clock_event_reasons = counter; }
        std::optional<unsigned long long> energy;
        if (read(nvml.total_energy, &counter)) { energy = counter; }
        if (energy && previous_energy_mj && *energy >= *previous_energy_mj) {
            sample.energy_joules = static_cast<double>(*energy - *previous_energy_mj) * 1.0e-3;
        }
        previous_energy_mj = energy;
        NvmlUtilization utilization{};
        if (read(nvml.utilization, &utilization)) {
            sample.utilization_percent        = utilization.gpu;
            sample.memory_utilization_percent = utilization.memory;
        }
        NvmlMemory memory{};
        if (read(nvml.memory_info, &memory)) {
            sample.memory_used_bytes  = memory.used;
            sample.memory_total_bytes = memory.total;
        }
        if (read(nvml.fan_speed, &value)) { sample.fan_percent = value; }
        if (read(nvml.power_limit, &value)) {
            sample.power_limit_watts = static_cast<double>(value) * 1.0e-3;
        }
    }
};

std::vector<std::string> clock_event_reason_names(std::uint64_t reasons) {
    std::vector<std::string> names;
    for (unsigned bit = 0; bit < 64; ++bit) {
        const std::uint64_t mask = std::uint64_t{1} << bit;
        if ((reasons & mask) == 0) { continue; }
        if (bit < std::size(kReasonNames)) {
            names.emplace_back(kReasonNames[bit]);
        } else {
            char name[24];
            std::snprintf(name, sizeof(name), "0x%llx", static_cast<unsigned long long>(mask));
            names.emplace_back(name);
        }
    }
    return names;
}

GpuTelemetry::GpuTelemetry(std::vector<GpuTelemetryDevice> devices, LossHandler on_loss)
    : library_(std::make_unique<Library>()), on_loss_(std::move(on_loss)),
      devices_(devices.size()) {
    for (std::size_t i = 0; i < devices.size(); ++i) {
        devices_[i].open(*library_, std::move(devices[i]), on_loss_);
    }
}

GpuTelemetry::~GpuTelemetry() = default;

bool GpuTelemetry::available() const noexcept { return library_->initialized; }

std::vector<std::string> GpuTelemetry::names() const {
    std::vector<std::string> names;
    names.reserve(devices_.size());
    for (const auto& device : devices_) { names.push_back(device.name); }
    return names;
}

std::optional<std::vector<GpuTelemetrySample>> GpuTelemetry::sample(Reader reader) {
    if (!available()) { return std::nullopt; }
    std::vector<GpuTelemetrySample> samples;
    samples.reserve(devices_.size());
    for (auto& device : devices_) { samples.push_back(device.sample(*library_, reader, on_loss_)); }
    return samples;
}

} // namespace ninfer::serve
