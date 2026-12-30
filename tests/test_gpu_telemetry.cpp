#include "serve/gpu_telemetry.h"
#include "serve/operational_log.h"

#include <atomic>
#include <barrier>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

using namespace ninfer::serve;
using Reader = GpuTelemetry::Reader;

void check_interleaved_readers() {
    std::vector<GpuLoss> losses;
    GpuTelemetry telemetry({{3, "GPU-flaky"},
                            {0, "GPU-healthy"},
                            {5, "GPU-unknown"},
                            {2, "GPU-absent"},
                            {7, "GPU-unnamed"},
                            {1, ""}},
                           [&](const GpuLoss& loss) { losses.push_back(loss); });
    require(telemetry.available(), "test NVML library missing");
    require(losses.size() == 2 && losses[0].identity.device == 2 && !losses[0].last_sample,
            "expected an explicit loss during UUID lookup");
    require(telemetry.names() == std::vector<std::string>{"A", "A", "", "", "", ""},
            "names must retain CUDA order");
    require(losses.size() == 2 && losses.back().identity.device == 7 &&
                render_gpu_loss(losses.back()).message.find("no previous sample") !=
                    std::string::npos,
            "loss during name lookup should have no history");

    const auto first = telemetry.sample(Reader::Live).value();
    require(first.size() == 6 && first[0].temperature_celsius == 74 && !first[0].energy_joules &&
                !first[1].energy_joules,
            "unsupported counters and first energy baseline");
    const auto missing = telemetry.sample(Reader::RequestLog).value();
    require(!missing[0].temperature_celsius && !missing[0].power_watts &&
                missing[0].power_limit_watts == 300 && !missing[1].energy_joules &&
                losses.size() == 2,
            "transient driver errors must not imply loss or replay stale values");

    const auto interrupted = telemetry.sample(Reader::RequestLog).value();
    require(interrupted[0].device == 3 && !interrupted[0].power_watts &&
                !interrupted[0].temperature_celsius && interrupted[1].energy_joules == 1,
            "partial readings leaked after loss");
    require(losses.size() == 3, "expected one loss during polling");
    const auto& loss = losses.back();
    require(loss.identity.device == 3 && loss.identity.uuid == "GPU-flaky" && loss.last_sample &&
                loss.last_sample->temperature_celsius == 74 &&
                loss.last_sample->power_watts == 122.5,
            "expected the last diagnostic sample for the matching CUDA device");
    const auto log = render_gpu_loss(loss);
    require(log.severity == OperationalSeverity::Error &&
                log.message.find("NVML_ERROR_GPU_IS_LOST") != std::string::npos &&
                log.message.find("CUDA device 3 (GPU-flaky)") != std::string::npos &&
                log.message.find("74 C") != std::string::npos &&
                log.message.find("122.5 W") != std::string::npos &&
                log.message.find("sw_power_cap") != std::string::npos &&
                log.message.find("hw_thermal_slowdown") != std::string::npos,
            "loss diagnostic missing context");

    require(telemetry.names().at(0) == "A", "device loss erased the startup identity");
    const auto next = telemetry.sample(Reader::Live).value();
    require(losses.size() == 3 && !next[0].power_watts && next[1].device == 0 &&
                next[1].temperature_celsius == 52 && next[1].energy_joules == 3,
            "a lost device must stay silent without disrupting the other board");
}

void check_concurrent_loss() {
    // The fake fails on the last counter of the second poll. Neither caller should see
    // a partial sample, even if the other caller is still delivering the notification.
    std::atomic<int> reports{0};
    std::barrier start(2);
    std::barrier delivery(2);
    GpuTelemetry telemetry({{9, "GPU-racing"}}, [&](const GpuLoss& loss) {
        require(loss.identity.device == 9 && loss.last_sample &&
                    loss.last_sample->power_watts == 122.5,
                "lost the baseline under contention");
        require(++reports == 1, "duplicate loss callback");
        delivery.arrive_and_wait();
    });
    require(telemetry.sample(Reader::Live).value().at(0).power_watts == 122.5, "missing baseline");
    std::atomic<bool> first{true};
    const auto run = [&](Reader reader) {
        start.arrive_and_wait();
        const auto sample = telemetry.sample(reader).value().at(0);
        require(telemetry.names().at(0) == "A", "reading the cached name queried a lost board");
        require(sample.device == 9 && !sample.power_watts && !sample.energy_joules &&
                    !sample.clock_event_reasons,
                "a reader returned data for a lost device");
        // Exactly one reader returns before the loss callback completes.
        if (first.exchange(false)) { delivery.arrive_and_wait(); }
    };
    std::thread live(run, Reader::Live);
    run(Reader::RequestLog);
    live.join();
    require(reports == 1, "concurrent polls must report one loss");
}
} // namespace

int main() {
    check_interleaved_readers();
    check_concurrent_loss();
}
