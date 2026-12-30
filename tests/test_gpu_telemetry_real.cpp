// Real NVML on the local GPUs: every CUDA device resolves by UUID and reports a clock, power, a
// temperature and an energy delta. Skips (77) on a host without CUDA devices or NVML. Reads only
// device properties and NVML counters: no CUDA context, no device memory.
#include "serve/gpu_telemetry.h"
#include "serve/request_log.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

int main() {
    using namespace ninfer::serve;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("skip: no CUDA device");
        return 77;
    }
    std::vector<GpuTelemetryDevice> devices;
    for (int device = 0; device < count; ++device) {
        devices.push_back(
            {.device = device, .uuid = query_server_log_environment(device).gpu_uuid});
    }
    int failures = 0;
    GpuTelemetry telemetry(devices, [&](const GpuLoss& loss) {
        std::printf("unexpected GPU loss on CUDA device %d (%s)\n", loss.identity.device,
                    loss.identity.uuid.c_str());
        ++failures;
    });
    if (!telemetry.available()) {
        std::puts("skip: libnvidia-ml.so.1 unavailable");
        return 77;
    }
    const auto names = telemetry.names();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        std::printf("CUDA device %d: %s %s\n", devices[i].device, devices[i].uuid.c_str(),
                    names.at(i).c_str());
        if (devices[i].uuid.empty()) { ++failures; }
    }
    const auto baseline = telemetry.sample(GpuTelemetry::Reader::Live);
    if (!baseline || baseline->size() != devices.size()) {
        std::puts("baseline sample does not cover every device");
        return 1;
    }
    for (const GpuTelemetrySample& sample : *baseline) {
        if (sample.energy_joules) {
            std::printf("device %d: the baseline sample reported an energy delta\n", sample.device);
            ++failures;
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const auto log_baseline = telemetry.sample(GpuTelemetry::Reader::RequestLog);
    if (!log_baseline || log_baseline->size() != devices.size()) { return 1; }
    for (const auto& sample : *log_baseline) {
        if (sample.energy_joules) {
            std::printf("device %d: JSONL reused the live energy baseline\n", sample.device);
            ++failures;
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const auto started = std::chrono::steady_clock::now();
    const auto samples = telemetry.sample(GpuTelemetry::Reader::Live);
    const double sample_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started)
            .count();
    if (!samples || samples->size() != devices.size()) { return 1; }
    const auto log_samples = telemetry.sample(GpuTelemetry::Reader::RequestLog);
    if (!log_samples || log_samples->size() != devices.size()) { return 1; }
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& sample = samples->at(i);
        const auto& logged = log_samples->at(i);
        if (sample.device != devices[i].device || logged.device != devices[i].device ||
            !logged.energy_joules || *logged.energy_joules <= 0.0) {
            std::printf("device %d: unexpected CUDA order or missing JSONL energy delta\n",
                        devices[i].device);
            ++failures;
        }
        std::printf("device %d: sm %u MHz, mem %u MHz, %.2f W, %.3f J in 1 s, %u C, reasons",
                    sample.device, sample.sm_clock_mhz.value_or(0),
                    sample.memory_clock_mhz.value_or(0), sample.power_watts.value_or(-1.0),
                    sample.energy_joules.value_or(-1.0), sample.temperature_celsius.value_or(0));
        for (const std::string& name :
             clock_event_reason_names(sample.clock_event_reasons.value_or(0))) {
            std::printf(" %s", name.c_str());
        }
        std::puts("");
        if (!sample.sm_clock_mhz || *sample.sm_clock_mhz == 0 || !sample.memory_clock_mhz ||
            !sample.power_watts || *sample.power_watts <= 0.0 || !sample.temperature_celsius ||
            !sample.energy_joules || *sample.energy_joules <= 0.0 || !sample.clock_event_reasons) {
            std::printf("device %d: an NVML value is missing or zero\n", sample.device);
            ++failures;
        }
    }
    std::printf("one sample of %zu devices: %.0f us\n", samples->size(), sample_us);
    if (failures == 0) { std::puts("ok"); }
    return failures == 0 ? 0 : 1;
}
