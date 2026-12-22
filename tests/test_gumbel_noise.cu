// The noise of core/gumbel_noise.h on the device against the Host's: the same (seed, position,
// token) within kGumbelTolerance * max(1, |g|), and the same draw among 16 tokens except where the
// two best scores are within the tolerance.

#include "core/arena.h"
#include "core/device.h"
#include "core/gumbel_noise.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

constexpr int kDraws    = 1 << 22;
constexpr int kPerGroup = 16;

NINFER_GUMBEL_HD std::uint64_t seed_of(int i) {
    return ninfer::gumbel_mix(static_cast<std::uint64_t>(i >> 12)) >> (i % 3 == 0 ? 40 : 0);
}

NINFER_GUMBEL_HD std::uint32_t position_of(int i) {
    return static_cast<std::uint32_t>(i / kPerGroup) * 37U % 1048576U;
}

NINFER_GUMBEL_HD std::uint32_t token_of(int i) {
    return static_cast<std::uint32_t>(i) * 40503U % 202048U;
}

__global__ void noise_kernel(float* out) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kDraws; i += gridDim.x * blockDim.x) {
        out[i] = ninfer::gumbel_noise(seed_of(i), position_of(i), token_of(i));
    }
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    ninfer::DeviceBuffer buffer(std::size_t(kDraws) * sizeof(float));
    noise_kernel<<<512, 256>>>(static_cast<float*>(buffer.p));
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> device(kDraws);
    CUDA_CHECK(cudaMemcpy(device.data(), buffer.p, buffer.bytes, cudaMemcpyDeviceToHost));

    double worst = 0, worst_absolute = 0;
    int same = 0, turned = 0, unexplained = 0;
    for (int first = 0; first < kDraws; first += kPerGroup) {
        int host_best = first, device_best = first;
        float best = -INFINITY, second = -INFINITY;
        for (int i = first; i < first + kPerGroup; ++i) {
            const float host        = ninfer::gumbel_noise(seed_of(i), position_of(i), token_of(i));
            const double difference = std::abs(double(host) - double(device[std::size_t(i)]));
            same += host == device[std::size_t(i)];
            worst_absolute = std::max(worst_absolute, difference);
            worst          = std::max(worst, difference / std::max(1.0, std::abs(double(host))));
            if (host > best) {
                second    = best;
                best      = host;
                host_best = i;
            } else {
                second = std::max(second, host);
            }
            if (device[std::size_t(i)] > device[std::size_t(device_best)]) { device_best = i; }
        }
        if (host_best != device_best) {
            ++turned;
            unexplained +=
                best - second > 2 * ninfer::kGumbelTolerance * std::max(1.0F, std::abs(best));
        }
    }
    std::printf("  %d draws: %.2f %% the same bits, largest difference %.3g, relative to "
                "max(1, |g|) %.3g (tolerance %.3g); %d of %d draws among %d tokens differ\n",
                kDraws, 100.0 * same / kDraws, worst_absolute, worst,
                double(ninfer::kGumbelTolerance), turned, kDraws / kPerGroup, kPerGroup);
    const bool ok = worst <= double(ninfer::kGumbelTolerance) && unexplained == 0;
    std::printf("%s gumbel noise, device against Host\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
}
