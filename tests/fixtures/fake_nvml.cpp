// Loaded only by the GPU telemetry test. An unexpected call after device loss fails the test.
#include <cstdlib>
#include <string_view>

namespace {
struct Board {
    unsigned polls = 0;
    bool lost      = false;
};

Board flaky, healthy, unnamed, racing;
constexpr int lost        = 15;
constexpr int unsupported = 3;
} // namespace

extern "C" {
int nvmlInit_v2() { return 0; }

int nvmlShutdown() { return 0; }

int nvmlDeviceGetHandleByUUID(const char* uuid, Board** handle) {
    const std::string_view id(uuid);
    if (id == "GPU-absent") { return lost; }
    if (id == "GPU-unknown") { return 6; }
    if (id == "GPU-flaky") {
        *handle = &flaky;
    } else if (id == "GPU-unnamed") {
        *handle = &unnamed;
    } else if (id == "GPU-racing") {
        *handle = &racing;
    } else if (id == "GPU-healthy") {
        *handle = &healthy;
    } else {
        std::abort();
    }
    return 0;
}

int nvmlDeviceGetName(Board* gpu, char* name, unsigned) {
    if (gpu->lost) { std::abort(); }
    if (gpu == &unnamed) {
        gpu->lost = true;
        return lost;
    }
    name[0] = 'A';
    name[1] = 0;
    return 0;
}

int nvmlDeviceGetPowerUsage(Board* gpu, unsigned* mw) {
    if (gpu->lost) { std::abort(); }
    ++gpu->polls;
    if (gpu == &flaky && gpu->polls == 2) { return 999; }
    *mw = gpu->polls == 1 ? 122500 : 250000;
    return 0;
}

int nvmlDeviceGetTemperature(Board* gpu, int, unsigned* temperature) {
    if (gpu == &flaky) {
        if (gpu->polls == 2) { return 999; }
        if (gpu->polls == 3) {
            gpu->lost = true;
            return lost;
        }
    }
    *temperature = gpu == &flaky ? 74 : 52;
    return 0;
}

int nvmlDeviceGetCurrentClocksEventReasons(Board* gpu, unsigned long long* reasons) {
    if (gpu->lost) { std::abort(); }
    if (gpu == &flaky && gpu->polls == 2) { return 999; }
    *reasons = 0x44;
    return 0;
}

int nvmlDeviceGetEnforcedPowerLimit(Board* gpu, unsigned* mw) {
    if (gpu->lost) { std::abort(); }
    if (gpu == &racing && gpu->polls == 2) {
        gpu->lost = true;
        return lost;
    }
    *mw = 300000;
    return 0;
}

int nvmlDeviceGetTotalEnergyConsumption(Board* gpu, unsigned long long* mj) {
    if (gpu->lost) { std::abort(); }
    if (gpu == &flaky) { return unsupported; }
    *mj = gpu->polls * 1000;
    return 0;
}
}
