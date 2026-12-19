// linear_swiglu on one two-device rank's gate|up at hidden 6656, FFN 19968 ([19968,6656], out
// [9984,T]). chain: under every policy and at the widths of every route, the output has the bits
// of the [19968,6656] Linear followed by silu_mul on the same stream, on a stream and replayed
// from a captured graph; with it the Linear's bits per column up to 16 columns carry over.
// oracle: against the float64 SwiGLU oracle (linear_swiglu_test_common), A16 and A4.
//
// Usage: ninfer_linear_swiglu_nvfp4_glimmer_test [chain|oracle]   (both without arguments)
#include "ops/linear/linear_test_common.h"
#include "ops/linear_swiglu/linear_swiglu_test_common.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/silu_mul.h"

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

constexpr std::int32_t kRows = 19968, kK = 6656, kOut = kRows / 2;
constexpr std::uint32_t kSeed = 1821U;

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

// Magnitudes over twelve binades with a few large opposite pairs per column, as the Linear's
// columns test makes them: inexact FP32 sums, so that a gate or up value the epilogue did not round
// to BF16 as the Linear stores it changes the BF16 output.
std::vector<std::uint16_t> make_activations(std::int32_t columns) {
    std::vector<std::uint16_t> xh(static_cast<std::size_t>(kK) * columns);
    std::uint32_t state = kSeed * 2654435761U + 1U;
    for (auto& value : xh) {
        state                 = state * 1664525U + 1013904223U;
        const int exponent    = static_cast<int>((state >> 8) % 12U) - 10;
        const float mantissa  = 1.0F + static_cast<float>((state >> 16) & 127U) / 128.0F;
        const float magnitude = std::ldexp(mantissa, exponent);
        value                 = to_bf16((state & 1U) ? -magnitude : magnitude);
    }
    for (std::int32_t t = 0; t < columns; ++t) {
        const std::uint16_t big  = to_bf16(64.0F * (1.0F + static_cast<float>(t % 64) / 64.0F));
        const std::size_t column = static_cast<std::size_t>(t) * kK;
        const std::int32_t first = 5 + 3 * (t % 64), second = first + 128 * (kK / 256);
        xh[column + static_cast<std::size_t>(first)]  = big;
        xh[column + static_cast<std::size_t>(second)] = static_cast<std::uint16_t>(big ^ 0x8000U);
    }
    return xh;
}

std::vector<std::uint16_t> download(const void* device, std::size_t count) {
    std::vector<std::uint16_t> host(count);
    check(cudaMemcpy(host.data(), device, count * 2, cudaMemcpyDeviceToHost), "download");
    return host;
}

int run_chain() {
    constexpr std::array<std::int32_t, 21> kWidths{1,  2,  3,  4,  5,  7,  8,  9,   12,  15, 16,
                                                   17, 18, 31, 32, 33, 64, 65, 129, 300, 641};
    constexpr std::int32_t kMax = kWidths.back();
    const auto packed           = test::linear::make_nvfp4_weight(kRows, kK, kSeed);
    DeviceBuffer payload(packed.payload.size());
    payload.copy_from_host(packed.payload.data(), packed.payload.size());
    Weight weight               = packed.device_weight(payload.p);
    weight.weight_scale_divisor = 1228.8F;
    const auto xh               = make_activations(kMax);
    DeviceBuffer x(xh.size() * 2), gate_up(static_cast<std::size_t>(kRows) * kMax * 2),
        chained(static_cast<std::size_t>(kOut) * kMax * 2),
        fused(static_cast<std::size_t>(kOut) * kMax * 2);
    x.copy_from_host(xh.data(), xh.size() * 2);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int failures = 0;
    try {
        for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8,
                                  ops::LinearPolicy::AllowA4, ops::LinearPolicy::AllowA4Decode}) {
            DeviceArena workspace(std::max<std::size_t>(
                256, std::max(ops::linear_workspace_capacity_bytes(QType::NVFP4, kRows, kK, policy,
                                                                   1, kMax),
                              ops::linear_swiglu_workspace_capacity_bytes(QType::NVFP4, kRows, kK,
                                                                          policy, 1, kMax))));
            for (const std::int32_t tokens : kWidths) {
                Tensor tx(x.p, DType::BF16, {kK, tokens});
                Tensor tg(gate_up.p, DType::BF16, {kRows, tokens});
                Tensor tc(chained.p, DType::BF16, {kOut, tokens});
                Tensor tf(fused.p, DType::BF16, {kOut, tokens});
                const std::size_t count = static_cast<std::size_t>(kOut) * tokens;
                ops::linear(tx, weight, tg, policy, workspace, stream);
                ops::silu_mul(tg.slice(0, 0, kOut), tg.slice(0, kOut, kOut), tc, stream);
                check(cudaStreamSynchronize(stream), "chain");
                const auto reference  = download(chained.p, count);
                const auto fused_call = [&] {
                    check(cudaMemsetAsync(fused.p, 0x7f, count * 2, stream), "memset");
                    ops::linear_swiglu(tx, weight, tf, policy, workspace, stream);
                };
                fused_call();
                check(cudaStreamSynchronize(stream), "linear_swiglu");
                const std::vector<std::uint16_t> streamed = download(fused.p, count);
                std::vector<std::uint16_t> replayed;
                if (tokens <= 33) {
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
                        std::cerr << "chain policy " << static_cast<int>(policy) << " T=" << tokens
                                  << (got == &streamed ? " stream" : " graph") << ": " << mismatches
                                  << " mismatch(es) against Linear + silu_mul, first"
                                  << " at row " << first % kOut << " column " << first / kOut
                                  << '\n';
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

int run_oracle() {
    using namespace ninfer::test::linear_swiglu;
    constexpr std::array<std::int32_t, 8> kA16{1, 2, 8, 9, 16, 17, 32, 33};
    constexpr std::array<std::int32_t, 6> kA4{17, 32, 33, 64, 65, 129};
    int failures = run_profile("LinearSwiGLU NVFP4_A16 hidden 6656",
                               {QType::NVFP4, kRows, kK, kOut, 1823U, ActivationCompute::A16}, kA16,
                               std::array<std::int32_t, 2>{1, 16});
    failures += run_profile("LinearSwiGLU NVFP4_A4 hidden 6656",
                            {QType::NVFP4, kRows, kK, kOut, 1825U, ActivationCompute::A4}, kA4,
                            std::array<std::int32_t, 1>{65});
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (!test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "";
    if (!mode.empty() && mode != "chain" && mode != "oracle") {
        std::cerr << "unknown mode " << mode << '\n';
        return 2;
    }
    try {
        int failures = 0;
        if (mode.empty() || mode == "chain") failures += run_chain();
        if (mode.empty() || mode == "oracle") failures += run_oracle();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearSwiGLU NVFP4 hidden 6656\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearSwiGLU NVFP4 hidden 6656: " << error.what() << '\n';
        return 1;
    }
}
