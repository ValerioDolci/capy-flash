// linear_relu2 (MXFP8 A16 projection, then relu(16 tanh(a/16))^2) against the FP64 formula over the
// exact-decoded weight, and against ops::linear with an FP32 output followed by the activation in
// FP64, on every registered shape at decode and prefill widths. The MXFP8 fixture (format oracle,
// weight and activation generators) is the one of tests/ops/linear/test_mxfp8_a16.cpp.
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_relu2.h"
#include "ops/op_tester.h"

#include "core/arena.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// Pointwise, f(a) = relu(16 tanh(a/16))^2 at the FP64 a: |got - f| <= 2^-7 |f| + d (2 sqrt(f) + d)
// + 1e-6, where d = 2e-5 max|a| + 1e-6 is the gross FP32 accumulation bound of the MXFP8 Linear
// (its FP32-output criterion) and |f(a') - f(a)| <= |a' - a| (2 r + |a' - a|) with r = sqrt(f).
// 2^-7 is twice the BF16 unit roundoff of the output (u = 2^-8).
constexpr double kRelative     = 0x1.0p-7;
constexpr double kAccumulation = 2.0e-5;
constexpr double kFloor        = 1.0e-6;
// Against ops::linear's FP32 a: only the FP32 activation and the BF16 rounding remain.
constexpr PointwiseCriterion kAgainstLinear{1.0e-6, 0x1.0p-7};

double relu2(double a) {
    const double r = std::max(16.0 * std::tanh(a / 16.0), 0.0);
    return r * r;
}

double decode_e4m3fn(std::uint8_t code) {
    const int sign     = code >> 7;
    const int exponent = (code >> 3) & 0xf;
    const int mantissa = code & 0x7;
    if (exponent == 0xf && mantissa == 0x7) throw std::invalid_argument("E4M3FN NaN code");
    const double magnitude = exponent == 0 ? std::ldexp(mantissa / 8.0, -6)
                                           : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
    return sign ? -magnitude : magnitude;
}

struct Mxfp8Host {
    std::int32_t n = 0, k = 0;
    std::vector<std::uint8_t> payload;
    std::size_t scale_offset = 0;

    double weight(std::int32_t row, std::int32_t col) const {
        return decode_e4m3fn(payload[static_cast<std::size_t>(row) * k + col]) *
               std::ldexp(1.0, static_cast<int>(
                                   payload[scale_offset + static_cast<std::size_t>(row) * (k / 32) +
                                           col / 32]) -
                                   127);
    }
};

Mxfp8Host make_mxfp8(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    Mxfp8Host host;
    host.n                  = n;
    host.k                  = k;
    const std::size_t codes = static_cast<std::size_t>(n) * k;
    host.scale_offset       = (codes + 255) / 256 * 256;
    host.payload.assign(host.scale_offset + static_cast<std::size_t>(n) * (k / 32), 0);
    std::mt19937 rng(seed);
    for (std::size_t i = 0; i < codes; ++i) {
        std::uint8_t c;
        do { c = static_cast<std::uint8_t>(rng()); } while ((c & 0x7f) == 0x7f);
        host.payload[i] = c;
    }
    std::uniform_int_distribution<int> common(110, 124);
    std::uniform_int_distribution<int> rare(100, 140);
    for (std::size_t i = 0; i < static_cast<std::size_t>(n) * (k / 32); ++i) {
        host.payload[host.scale_offset + i] =
            static_cast<std::uint8_t>(rng() % 64 == 0 ? rare(rng) : common(rng));
    }
    return host;
}

Weight device_weight(const Mxfp8Host& host, const void* device_payload) {
    const auto* base = static_cast<const std::uint8_t*>(device_payload);
    Weight w;
    w.payload       = device_payload;
    w.payload_bytes = host.payload.size();
    w.qtype         = QType::MXFP8_E4M3FN_G32_UE8M0;
    w.layout        = QuantLayout::BlockScaleK32;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = host.n;
    w.k = w.shape[1] = w.padded_shape[1] = host.k;
    w.qdata                              = base;
    w.scales                             = base + host.scale_offset;
    w.qhigh                              = nullptr;
    w.group_size                         = 32;
    w.group                              = 32;
    w.scale_dtype                        = DType::U8;
    w.scale_ne[0]                        = host.k / 32;
    w.scale_ne[1]                        = host.n;
    w.scale_nb[0]                        = 1;
    w.scale_nb[1]                        = host.k / 32;
    w.scale_nb[2] = w.scale_nb[3] = static_cast<std::int64_t>(host.k / 32) * host.n;
    return w;
}

// Activations scaled so that the projection spans the cap: with these weights |a| reaches about
// 2^-18 of its value at unit activations, i.e. up to a few times 16, most columns inside the
// curved part of the activation.
std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (std::int32_t token = 0; token < t; ++token) {
        const float magnitude = std::ldexp(1.0F, static_cast<int>(rng() % 7) - 3 - 18);
        for (std::int32_t col = 0; col < k; ++col) {
            bits[static_cast<std::size_t>(token) * k + col] = f32_to_bf16(normal(rng) * magnitude);
        }
    }
    return bits;
}

std::vector<std::int32_t> oracle_rows(std::int32_t n) {
    std::vector<std::int32_t> rows;
    for (std::int32_t i = 0; i < 20; ++i) rows.push_back(i);
    for (std::int32_t i = n - 20; i < n; ++i) rows.push_back(i);
    for (std::int32_t d : {-17, -9, -8, -1, 0, 1, 8, 15, 16}) rows.push_back(n / 2 / 64 * 64 + d);
    for (std::int32_t s = 0; s < 32; ++s) {
        rows.push_back(
            static_cast<std::int32_t>((static_cast<std::int64_t>(n) * (2 * s + 1)) / 64));
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

int run_case(std::int32_t n, std::int32_t k, std::int32_t t, std::uint32_t seed,
             cudaStream_t stream) {
    const Mxfp8Host host = make_mxfp8(n, k, seed);
    DeviceBuffer payload(host.payload.size());
    payload.copy_from_host(host.payload.data(), payload.bytes);
    const Weight weight                 = device_weight(host, payload.p);
    const std::vector<std::uint16_t> xb = make_activation(k, t, seed + 1);
    DeviceBuffer x                      = to_device(xb);
    GuardedDeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    out.fill(0xff);
    DeviceBuffer linear_out(static_cast<std::size_t>(n) * t * 4);
    const Tensor tx(x.p, DType::BF16, {k, t});
    Tensor tout(out.data(), DType::BF16, {n, t});
    Tensor tlinear(linear_out.p, DType::FP32, {n, t});
    const std::size_t bytes = std::max(
        ops::linear_relu2_workspace_bytes(n, k, t, t),
        ops::linear_workspace_capacity_bytes(weight.qtype, n, k, ops::LinearPolicy::A16Only, t, t));
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    ops::linear_relu2(tx, weight, tout, workspace, stream);
    ops::linear(tx, weight, tlinear, ops::LinearPolicy::A16Only, workspace, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");

    const std::string id =
        "linear_relu2 [" + std::to_string(n) + "," + std::to_string(k) + "] T=" + std::to_string(t);
    int failures = out.verify_guards(id);
    const std::vector<std::uint16_t> got_bits =
        from_device<std::uint16_t>(out.data(), out.bytes() / 2);
    const std::vector<float> a_linear =
        from_device<float>(linear_out.p, static_cast<std::size_t>(n) * t);

    // FP64 oracle on a spread of rows (all columns).
    const std::vector<std::int32_t> rows = oracle_rows(n);
    std::vector<double> a(rows.size() * t);
    std::vector<double> xv(xb.size());
    for (std::size_t i = 0; i < xb.size(); ++i) { xv[i] = bf16_to_f32(xb[i]); }
    double max_a = 0.0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        std::vector<double> w(static_cast<std::size_t>(k));
        for (std::int32_t col = 0; col < k; ++col) { w[col] = host.weight(rows[r], col); }
        for (std::int32_t token = 0; token < t; ++token) {
            double acc = 0.0;
            for (std::int32_t col = 0; col < k; ++col) {
                acc += w[col] * xv[static_cast<std::size_t>(token) * k + col];
            }
            a[r * t + token] = acc;
            max_a            = std::max(max_a, std::abs(acc));
        }
    }
    const double d     = kAccumulation * max_a + kFloor;
    double worst       = 0.0;
    std::size_t curved = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        for (std::int32_t token = 0; token < t; ++token) {
            const std::size_t index = static_cast<std::size_t>(token) * n + rows[r];
            const double got        = bf16_to_f32(got_bits[index]);
            const double ideal      = relu2(a[r * t + token]);
            const double limit      = kRelative * ideal + d * (2.0 * std::sqrt(ideal) + d) + kFloor;
            worst                   = std::max(worst, std::abs(got - ideal) / limit);
            curved += (a[r * t + token] > 0.0 && a[r * t + token] < 48.0) ? 1 : 0;
        }
    }
    if (!(worst <= 1.0)) {
        std::cerr << id << ": FP64 oracle error " << worst << " x the bound\n";
        ++failures;
    }
    // Every element against ops::linear's FP32 accumulator with the activation in FP64.
    std::vector<double> got_all(got_bits.size()), from_linear(got_bits.size());
    for (std::size_t i = 0; i < got_bits.size(); ++i) {
        got_all[i]     = bf16_to_f32(got_bits[i]);
        from_linear[i] = relu2(a_linear[i]);
    }
    failures += verify_pointwise(id + " vs linear", got_all, from_linear, kAgainstLinear);
    std::cout << (failures ? "FAIL " : "OK ") << id << " (oracle error / bound " << worst
              << ", max|a| " << max_a << ", " << curved << "/" << rows.size() * t
              << " in (0, 48))\n";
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
        std::uint32_t seed = 1;
        for (const auto& [n, k] : std::array<std::array<std::int32_t, 2>, 4>{
                 {{4096, 3072}, {2048, 3072}, {12288, 3072}, {6144, 3072}}}) {
            // GEMV widths (1, 5), the MMA crossover (6, 8) and prefill.
            for (const std::int32_t t : {1, 5, 6, 8, 64, 512}) {
                failures += run_case(n, k, t, seed, stream);
                seed += 2;
            }
        }
        failures += expect_invalid_argument("unregistered shape", [&] {
            (void)ops::linear_relu2_workspace_bytes(4608, 3072, 1, 1);
        });
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "linear_relu2: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " linear_relu2\n";
    return failures ? 1 : 0;
}
