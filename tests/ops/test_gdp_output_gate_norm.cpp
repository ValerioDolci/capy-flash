#include "ninfer/ops/gated_delta_product.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// Pointwise: one FP32 sum of 64 squares, SiLU and the products (about 1e-6 relative) and one
// BF16 rounding of each element (at most u = 2^-8 relative); the bound is 2u = 2^-7 relative (the
// criterion of rmsnorm_f32), with an absolute floor of 1e-6 for elements whose ideal is near zero.
constexpr PointwiseCriterion kGateNormCriterion{/*absolute*/ 1.0e-6, /*relative*/ 0x1.0p-7};
constexpr float kEps = 1.0e-5F;
constexpr int kGroup = 64;

struct Case {
    std::int32_t heads;
    std::int32_t tokens;
    float magnitude;
    bool graph;
    std::uint32_t seed;
};

std::vector<float> bf16_values(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

int run_case(const Case& c, cudaStream_t stream) {
    const std::size_t n        = static_cast<std::size_t>(kGroup) * c.heads * c.tokens;
    const std::vector<float> o = bf16_values(n, c.seed, -c.magnitude, c.magnitude);
    const std::vector<float> z = bf16_values(n, c.seed + 1, -6.0F, 6.0F);
    const std::vector<float> weight =
        bf16_values(static_cast<std::size_t>(kGroup) * c.heads, c.seed + 2, -2.0F, 2.0F);
    DeviceBuffer d_o = to_device_bf16(o), d_z = to_device_bf16(z), d_w = to_device_bf16(weight);
    GuardedDeviceBuffer d_y(n * 2);
    d_y.fill(0xff);
    const Tensor t_o(d_o.p, DType::BF16, {kGroup, c.heads, c.tokens});
    const Tensor t_z(d_z.p, DType::BF16, {kGroup, c.heads, c.tokens});
    const Tensor t_w(d_w.p, DType::BF16, {kGroup * c.heads});
    Tensor t_y(d_y.data(), DType::BF16, {kGroup * c.heads, c.tokens});
    if (c.graph) {
        cudaGraph_t captured = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        ops::gdp_output_gate_norm(t_o, t_z, t_w, kEps, t_y, stream);
        cuda_check(cudaStreamEndCapture(stream, &captured), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
        cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_check(cudaStreamSynchronize(stream), "sync");
        cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
        cuda_check(cudaGraphDestroy(captured), "destroy graph");
    } else {
        ops::gdp_output_gate_norm(t_o, t_z, t_w, kEps, t_y, stream);
        cuda_check(cudaStreamSynchronize(stream), "sync");
    }

    std::vector<double> expected(n);
    for (std::size_t group = 0; group < n / kGroup; ++group) {
        const std::size_t head = group % static_cast<std::size_t>(c.heads);
        double m[kGroup];
        double squares = 0.0;
        for (int d = 0; d < kGroup; ++d) {
            const double zv = z[group * kGroup + d];
            m[d]            = double(o[group * kGroup + d]) * zv / (1.0 + std::exp(-zv));
            squares += m[d] * m[d];
        }
        const double inv = 1.0 / std::sqrt(squares / kGroup + double(kEps));
        for (int d = 0; d < kGroup; ++d) {
            expected[group * kGroup + d] = m[d] * inv * double(weight[head * kGroup + d]);
        }
    }
    const std::string id = "gdp_output_gate_norm H=" + std::to_string(c.heads) +
                           " T=" + std::to_string(c.tokens) +
                           " |o|<=" + std::to_string(c.magnitude) + (c.graph ? " graph" : "");
    int failures = d_y.verify_guards(id);
    failures += verify_pointwise(id, from_device_bf16(d_y.data(), n), expected, kGateNormCriterion);
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

int run_invalid(cudaStream_t stream) {
    DeviceBuffer o(64 * 12 * 2), z(64 * 12 * 2), w(64 * 12 * 2), y(64 * 12 * 2);
    const Tensor t_o(o.p, DType::BF16, {64, 12, 1});
    const Tensor t_z(z.p, DType::BF16, {64, 12, 1});
    const Tensor t_w(w.p, DType::BF16, {64 * 12});
    Tensor t_y(y.p, DType::BF16, {64 * 12, 1});
    int failures = 0;
    failures += expect_invalid_argument("group of 128", [&] {
        const Tensor bad(o.p, DType::BF16, {128, 6, 1});
        ops::gdp_output_gate_norm(bad, t_z, t_w, kEps, t_y, stream);
    });
    failures += expect_invalid_argument("y over o", [&] {
        Tensor over(o.p, DType::BF16, {64 * 12, 1});
        ops::gdp_output_gate_norm(t_o, t_z, t_w, kEps, over, stream);
    });
    failures += expect_invalid_argument(
        "zero eps", [&] { ops::gdp_output_gate_norm(t_o, t_z, t_w, 0.0F, t_y, stream); });
    std::cout << (failures ? "FAIL" : "OK") << " gdp_output_gate_norm invalid arguments\n";
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        failures += run_case({24, 1, 3.0F, false, 1}, stream);
        failures += run_case({12, 1, 3.0F, true, 2}, stream);
        failures += run_case({12, 4, 3.0F, false, 3}, stream);
        failures += run_case({24, 37, 0.01F, false, 4}, stream); // eps comparable to the mean
        failures += run_case({24, 4096, 3.0F, false, 5}, stream);
        failures += run_case({1, 5, 100.0F, false, 6}, stream);
        failures += run_invalid(stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "gdp_output_gate_norm: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " gdp_output_gate_norm\n";
    return failures ? 1 : 0;
}
