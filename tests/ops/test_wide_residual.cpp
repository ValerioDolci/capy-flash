#include "ninfer/ops/wide_residual.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <array>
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

// Streams: ret*S + g*u in FP32 from gains rounded once from FP64. The bound is 2 FP32 units
// (2^-22 relative) of the scale |ret*S| + |g*u| of the two terms, against the FP64 update.
constexpr double kStreamBound = 0x1.0p-22;
// Reads: the criterion of rmsnorm_f32 (one FP32 reduction over H, one BF16 rounding per element).
constexpr PointwiseCriterion kWideReadCriterion{/*absolute*/ 1.0e-6, /*relative*/ 1.0 / 128.0};
constexpr float kEps = 1.0e-5F;

struct Case {
    std::int32_t width;
    std::int32_t tokens;
    int inputs; // 0: no write; 1: u0; 2: u0 + u1
    int reads;
    bool graph;
    std::uint32_t seed;
};

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

std::vector<float> bf16_values(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

void synchronize(cudaStream_t stream) { cuda_check(cudaStreamSynchronize(stream), "sync"); }

template <class Call>
void run_on(cudaStream_t stream, bool graph, Call&& call) {
    if (!graph) {
        call();
        synchronize(stream);
        return;
    }
    cudaGraph_t captured = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    call();
    cuda_check(cudaStreamEndCapture(stream, &captured), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
    cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
    synchronize(stream);
    cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
    cuda_check(cudaGraphDestroy(captured), "destroy graph");
}

int run_step_case(const Case& c, cudaStream_t stream) {
    const std::int64_t H = c.width;
    const std::int64_t T = c.tokens;
    const std::size_t n  = static_cast<std::size_t>(H * T);
    // Streams start near a shared embedding (as in the model) with per-stream drift.
    std::vector<float> base(n), drift(3 * n), streams(3 * n);
    fill_uniform(base, c.seed, -1.0F, 1.0F);
    fill_uniform(drift, c.seed + 1, -0.25F, 0.25F);
    for (std::int64_t t = 0; t < T; ++t) {
        for (int s = 0; s < 3; ++s) {
            for (std::int64_t h = 0; h < H; ++h) {
                streams[(t * 3 + s) * H + h] =
                    base[t * H + h] + drift[(t * 3 + s) * H + h] * static_cast<float>(1 + s);
            }
        }
    }
    const std::vector<float> u0 = bf16_values(n, c.seed + 2, -2.0F, 2.0F);
    const std::vector<float> u1 = bf16_values(n, c.seed + 3, -2.0F, 2.0F);
    std::vector<float> logits(3 * 4);
    fill_uniform(logits, c.seed + 4, -3.0F, 3.0F); // write, retention, read 0, read 1
    const std::vector<float> norm0 = bf16_values(H, c.seed + 5, -2.0F, 2.0F);
    const std::vector<float> norm1 = bf16_values(H, c.seed + 6, 0.5F, 1.5F);

    GuardedDeviceBuffer d_streams(3 * n * sizeof(float));
    d_streams.copy_from_host(streams.data(), 3 * n * sizeof(float));
    DeviceBuffer d_u0 = to_device_bf16(u0), d_u1 = to_device_bf16(u1);
    DeviceBuffer d_logits = to_device_f32(logits);
    DeviceBuffer d_norm0 = to_device_bf16(norm0), d_norm1 = to_device_bf16(norm1);
    std::array<GuardedDeviceBuffer, 2> d_out{GuardedDeviceBuffer(n * 2),
                                             GuardedDeviceBuffer(n * 2)};
    d_out[0].fill(0xff);
    d_out[1].fill(0xff);

    auto* logit_base = static_cast<float*>(d_logits.p);
    Tensor t_streams(d_streams.data(), DType::FP32, {c.width, 3, c.tokens});
    const Tensor t_u0(d_u0.p, DType::BF16, {c.width, c.tokens});
    const Tensor t_u1(d_u1.p, DType::BF16, {c.width, c.tokens});
    const Tensor t_write(logit_base, DType::FP32, {3});
    const Tensor t_retention(logit_base + 3, DType::FP32, {3});
    const Tensor t_read0(logit_base + 6, DType::FP32, {3});
    const Tensor t_read1(logit_base + 9, DType::FP32, {3});
    const Tensor t_norm0(d_norm0.p, DType::BF16, {c.width});
    const Tensor t_norm1(d_norm1.p, DType::BF16, {c.width});
    Tensor t_out0(d_out[0].data(), DType::BF16, {c.width, c.tokens});
    Tensor t_out1(d_out[1].data(), DType::BF16, {c.width, c.tokens});
    const std::array<ops::WideRead, 2> reads{ops::WideRead{t_read0, t_norm0, t_out0},
                                             ops::WideRead{t_read1, t_norm1, t_out1}};
    const ops::WideWrite write{t_write, t_retention};
    run_on(stream, c.graph, [&] {
        ops::wide_residual_step(t_streams, c.inputs > 0 ? &t_u0 : nullptr,
                                c.inputs > 1 ? &t_u1 : nullptr, c.inputs > 0 ? &write : nullptr,
                                std::span<const ops::WideRead>(reads.data(), c.reads), kEps,
                                stream);
    });

    // FP64 oracle from the represented inputs.
    std::array<double, 3> ret{}, gain{};
    std::array<std::array<double, 3>, 2> mix{};
    for (int s = 0; s < 3; ++s) {
        ret[s]    = 1.0 - 0.1 * sigmoid(-double(logits[3 + s]));
        gain[s]   = 2.0 * sigmoid(double(logits[s]));
        mix[0][s] = sigmoid(double(logits[6 + s]));
        mix[1][s] = sigmoid(double(logits[9 + s]));
    }
    std::vector<double> updated(3 * n), scale(3 * n);
    for (std::int64_t t = 0; t < T; ++t) {
        for (int s = 0; s < 3; ++s) {
            for (std::int64_t h = 0; h < H; ++h) {
                const std::size_t i = static_cast<std::size_t>((t * 3 + s) * H + h);
                const double old    = streams[i];
                if (c.inputs == 0) {
                    updated[i] = old;
                    continue;
                }
                double u = u0[t * H + h];
                if (c.inputs > 1) { u += u1[t * H + h]; }
                updated[i] = ret[s] * old + gain[s] * u;
                scale[i]   = std::abs(ret[s] * old) + std::abs(gain[s] * u);
            }
        }
    }
    std::array<std::vector<double>, 2> expected{std::vector<double>(n), std::vector<double>(n)};
    for (int r = 0; r < c.reads; ++r) {
        const std::vector<float>& norm = r == 0 ? norm0 : norm1;
        for (std::int64_t t = 0; t < T; ++t) {
            std::vector<double> m(static_cast<std::size_t>(H));
            double squares = 0.0;
            for (std::int64_t h = 0; h < H; ++h) {
                double v = 0.0;
                for (int s = 0; s < 3; ++s) { v += mix[r][s] * updated[(t * 3 + s) * H + h]; }
                m[h] = v;
                squares += v * v;
            }
            const double inv = 1.0 / std::sqrt(squares / double(H) + double(kEps));
            for (std::int64_t h = 0; h < H; ++h) {
                expected[r][t * H + h] = m[h] * inv * double(norm[h]);
            }
        }
    }

    const std::string id = "wide_residual_step H=" + std::to_string(c.width) +
                           " T=" + std::to_string(c.tokens) +
                           " inputs=" + std::to_string(c.inputs) +
                           " reads=" + std::to_string(c.reads) + (c.graph ? " graph" : "");
    int failures = d_streams.verify_guards(id + " streams");
    std::vector<float> got_streams(3 * n);
    d_streams.copy_to_host(got_streams.data(), 3 * n * sizeof(float));
    if (c.inputs == 0) {
        failures += verify_exact((id + " streams unchanged").c_str(), got_streams, streams);
    } else {
        double worst = 0.0;
        for (std::size_t i = 0; i < 3 * n; ++i) {
            const double error = std::abs(double(got_streams[i]) - updated[i]);
            const double limit = kStreamBound * scale[i];
            const double ratio = limit > 0.0 ? error / limit : (error > 0.0 ? 1e300 : 0.0);
            if (!(ratio <= worst)) { worst = ratio; }
        }
        if (!(worst <= 1.0)) {
            std::cerr << id << ": stream error " << worst << " x the bound\n";
            ++failures;
        }
        std::cout << "  " << id << " streams: max error / bound = " << worst << '\n';
    }
    for (int r = 0; r < c.reads; ++r) {
        failures += d_out[r].verify_guards(id + " out");
        const std::vector<double> got = from_device_bf16(d_out[r].data(), n);
        failures +=
            verify_pointwise(id + " out" + std::to_string(r), got, expected[r], kWideReadCriterion);
    }
    if (c.reads == 1) {
        const std::vector<std::uint16_t> untouched = from_device<std::uint16_t>(d_out[1].data(), n);
        failures += verify_exact((id + " unused out").c_str(), untouched,
                                 std::vector<std::uint16_t>(n, 0xffff));
    }
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

int run_init_case(std::int32_t width, std::int32_t tokens, cudaStream_t stream) {
    const std::size_t n = static_cast<std::size_t>(width) * tokens;
    const std::vector<float> e =
        bf16_values(n, 99U + static_cast<std::uint32_t>(width), -4.0F, 4.0F);
    DeviceBuffer d_e = to_device_bf16(e);
    GuardedDeviceBuffer d_streams(3 * n * sizeof(float));
    d_streams.fill(0xff);
    const Tensor t_e(d_e.p, DType::BF16, {width, tokens});
    Tensor t_streams(d_streams.data(), DType::FP32, {width, 3, tokens});
    run_on(stream, false, [&] { ops::wide_residual_init(t_e, t_streams, stream); });
    std::vector<float> expected(3 * n);
    for (std::int32_t t = 0; t < tokens; ++t) {
        for (int s = 0; s < 3; ++s) {
            for (std::int32_t h = 0; h < width; ++h) {
                expected[(static_cast<std::size_t>(t) * 3 + s) * width + h] =
                    e[static_cast<std::size_t>(t) * width + h];
            }
        }
    }
    std::vector<float> got(3 * n);
    d_streams.copy_to_host(got.data(), 3 * n * sizeof(float));
    const std::string id =
        "wide_residual_init H=" + std::to_string(width) + " T=" + std::to_string(tokens);
    int failures = d_streams.verify_guards(id) + verify_exact(id.c_str(), got, expected);
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

int run_invalid(cudaStream_t stream) {
    constexpr std::int32_t H = 64;
    DeviceBuffer streams(H * 3 * 4 * 2), u(H * 2), logits(12 * 4), weight(H * 2), out(H * 2);
    Tensor t_streams(streams.p, DType::FP32, {H, 3, 1});
    const Tensor t_u(u.p, DType::BF16, {H, 1});
    const Tensor t_logit(logits.p, DType::FP32, {3});
    const Tensor t_weight(weight.p, DType::BF16, {H});
    Tensor t_out(out.p, DType::BF16, {H, 1});
    const ops::WideWrite write{t_logit, t_logit};
    const std::array<ops::WideRead, 3> reads{ops::WideRead{t_logit, t_weight, t_out},
                                             ops::WideRead{t_logit, t_weight, t_out},
                                             ops::WideRead{t_logit, t_weight, t_out}};
    const std::span<const ops::WideRead> one(reads.data(), 1);
    int failures = 0;
    failures += expect_invalid_argument("bf16 streams", [&] {
        Tensor bad(streams.p, DType::BF16, {H, 3, 1});
        ops::wide_residual_step(bad, &t_u, nullptr, &write, one, kEps, stream);
    });
    failures += expect_invalid_argument("write without u0", [&] {
        ops::wide_residual_step(t_streams, nullptr, nullptr, &write, one, kEps, stream);
    });
    failures += expect_invalid_argument("u0 without write", [&] {
        ops::wide_residual_step(t_streams, &t_u, nullptr, nullptr, one, kEps, stream);
    });
    failures += expect_invalid_argument("no read", [&] {
        ops::wide_residual_step(t_streams, &t_u, nullptr, &write, {}, kEps, stream);
    });
    failures += expect_invalid_argument("three reads", [&] {
        ops::wide_residual_step(t_streams, &t_u, nullptr, &write, reads, kEps, stream);
    });
    failures += expect_invalid_argument("aliased outs", [&] {
        ops::wide_residual_step(t_streams, &t_u, nullptr, &write,
                                std::span<const ops::WideRead>(reads.data(), 2), kEps, stream);
    });
    failures += expect_invalid_argument("H not a multiple of 8", [&] {
        Tensor bad(streams.p, DType::FP32, {60, 3, 1});
        ops::wide_residual_init(Tensor(u.p, DType::BF16, {60, 1}), bad, stream);
    });
    failures += expect_invalid_argument("out over streams", [&] {
        Tensor over(streams.p, DType::BF16, {H, 1});
        const std::array<ops::WideRead, 1> aliased{ops::WideRead{t_logit, t_weight, over}};
        ops::wide_residual_step(t_streams, &t_u, nullptr, &write, aliased, kEps, stream);
    });
    std::cout << (failures ? "FAIL" : "OK") << " wide_residual invalid arguments\n";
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
        failures += run_init_case(3072, 1, stream);
        failures += run_init_case(3072, 37, stream);
        failures += run_init_case(8, 3, stream);
        failures += run_init_case(16384, 2, stream);
        // Decode (write of two inputs, two reads), the M3 shape (one input, one read), no write,
        // the H range of the two chunk forms, and a prefill extent.
        failures += run_step_case({3072, 1, 2, 2, false, 1}, stream);
        failures += run_step_case({3072, 1, 1, 1, false, 2}, stream);
        failures += run_step_case({3072, 1, 2, 2, true, 3}, stream);
        failures += run_step_case({3072, 5, 0, 2, false, 4}, stream);
        failures += run_step_case({3072, 3, 0, 1, true, 5}, stream);
        failures += run_step_case({3072, 300, 2, 2, false, 6}, stream);
        failures += run_step_case({3072, 1024, 1, 2, false, 7}, stream);
        failures += run_step_case({8, 4, 2, 1, false, 8}, stream);
        failures += run_step_case({1000, 3, 2, 2, false, 9}, stream);
        failures += run_step_case({8192, 2, 2, 2, false, 10}, stream);
        failures += run_step_case({8200, 2, 1, 2, false, 11}, stream);
        failures += run_step_case({16384, 2, 2, 1, false, 12}, stream);
        failures += run_invalid(stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "wide_residual: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " wide_residual\n";
    return failures ? 1 : 0;
}
