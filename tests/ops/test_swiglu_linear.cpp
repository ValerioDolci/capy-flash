// swiglu_linear on one two-device rank's down projection at hidden 6656, FFN 19968 (weight
// [6656,9984], gate_up [19968,T]): under every policy and at the widths of every route of the
// [6656,9984] Linear (A16 up to 16 columns, then the A4 MMA and TMA tiles), the output has the bits
// of silu_mul followed by that Linear on the same stream, on a stream and replayed from a captured
// graph.
//
// Usage: ninfer_swiglu_linear_test
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/swiglu_linear.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;

constexpr std::int32_t kN = 6656, kK = 9984;
constexpr std::uint32_t kSeed = 1907U;

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

std::uint16_t to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

// Gate and up values over twelve binades of both signs: silu's FP32 arithmetic, its round to BF16
// and the A4 group scales all see inexact values.
std::vector<std::uint16_t> make_gate_up(std::int32_t columns) {
    std::vector<std::uint16_t> values(static_cast<std::size_t>(2 * kK) * columns);
    std::uint32_t state = kSeed * 2654435761U + 1U;
    for (auto& value : values) {
        state                 = state * 1664525U + 1013904223U;
        const int exponent    = static_cast<int>((state >> 8) % 12U) - 8;
        const float mantissa  = 1.0F + static_cast<float>((state >> 16) & 127U) / 128.0F;
        const float magnitude = std::ldexp(mantissa, exponent);
        value                 = to_bf16((state & 1U) ? -magnitude : magnitude);
    }
    return values;
}

std::vector<std::uint16_t> download(const void* device, std::size_t count) {
    std::vector<std::uint16_t> host(count);
    check(cudaMemcpy(host.data(), device, count * 2, cudaMemcpyDeviceToHost), "download");
    return host;
}

int run() {
    constexpr std::array<std::int32_t, 20> kWidths{
        1, 2, 16, 17, 18, 32, 33, 64, 65, 127, 128, 129, 256, 257, 640, 641, 768, 769, 1024, 2048};
    constexpr std::int32_t kMax = kWidths.back();
    const auto packed           = test::linear::make_nvfp4_weight(kN, kK, kSeed);
    DeviceBuffer payload(packed.payload.size());
    payload.copy_from_host(packed.payload.data(), packed.payload.size());
    Weight weight               = packed.device_weight(payload.p);
    weight.weight_scale_divisor = 1228.8F;
    const auto gh               = make_gate_up(kMax);
    DeviceBuffer gate_up(gh.size() * 2), u(static_cast<std::size_t>(kK) * kMax * 2),
        chained(static_cast<std::size_t>(kN) * kMax * 2),
        fused(static_cast<std::size_t>(kN) * kMax * 2);
    gate_up.copy_from_host(gh.data(), gh.size() * 2);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int failures = 0;
    try {
        for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8,
                                  ops::LinearPolicy::AllowA4, ops::LinearPolicy::AllowA4Decode}) {
            DeviceArena workspace(std::max<std::size_t>(
                256, std::max(ops::linear_workspace_capacity_bytes(QType::NVFP4, kN, kK, policy, 1,
                                                                   kMax),
                              ops::swiglu_linear_workspace_capacity_bytes(QType::NVFP4, kN, kK,
                                                                          policy, 1, kMax))));
            for (const std::int32_t tokens : kWidths) {
                Tensor tg(gate_up.p, DType::BF16, {2 * kK, tokens});
                Tensor tu(u.p, DType::BF16, {kK, tokens});
                Tensor tc(chained.p, DType::BF16, {kN, tokens});
                Tensor tf(fused.p, DType::BF16, {kN, tokens});
                const std::size_t count = static_cast<std::size_t>(kN) * tokens;
                ops::silu_mul(tg.slice(0, 0, kK), tg.slice(0, kK, kK), tu, stream);
                ops::linear(tu, weight, tc, policy, workspace, stream);
                check(cudaStreamSynchronize(stream), "chain");
                const std::vector<std::uint16_t> reference = download(chained.p, count);
                const auto fused_call                      = [&] {
                    check(cudaMemsetAsync(fused.p, 0x7f, count * 2, stream), "memset");
                    ops::swiglu_linear(tg, weight, tf, policy, workspace, stream);
                };
                fused_call();
                check(cudaStreamSynchronize(stream), "swiglu_linear");
                const std::vector<std::uint16_t> streamed = download(fused.p, count);
                std::vector<std::uint16_t> replayed;
                if (tokens <= 65) {
                    cudaGraph_t graph    = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                          "capture");
                    fused_call();
                    check(cudaStreamEndCapture(stream, &graph), "end capture");
                    check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
                    check(cudaGraphLaunch(exec, stream), "replay");
                    check(cudaStreamSynchronize(stream), "replay");
                    replayed = download(fused.p, count);
                    cudaGraphExecDestroy(exec);
                    cudaGraphDestroy(graph);
                }
                const std::array<const std::vector<std::uint16_t>*, 2> results{&streamed,
                                                                               &replayed};
                for (const auto* got : results) {
                    if (got->empty()) continue;
                    std::size_t mismatches = 0, first = count;
                    for (std::size_t i = 0; i < count; ++i) {
                        if ((*got)[i] != reference[i]) {
                            if (first == count) first = i;
                            ++mismatches;
                        }
                    }
                    if (mismatches != 0) {
                        std::cerr << "swiglu_linear policy " << static_cast<int>(policy)
                                  << " T=" << tokens << (got == &streamed ? " stream" : " graph")
                                  << ": " << mismatches
                                  << " mismatch(es) against silu_mul + Linear, first at row "
                                  << first % kN << " column " << first / kN << '\n';
                        ++failures;
                    }
                }
            }
        }
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    cudaStreamDestroy(stream);
    return failures;
}

} // namespace

int main() {
    if (!test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures = run();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " swiglu_linear NVFP4 hidden 6656\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "swiglu_linear NVFP4 hidden 6656: " << error.what() << '\n';
        return 1;
    }
}
