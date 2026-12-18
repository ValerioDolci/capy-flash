// The Mistral 5 Nano MXFP8 entries of the Linear registry
// (src/ops/linear/mxfp8/mxfp8_dispatch.cpp): every shape against the FP64 product of the
// exact-decoded weight (the A16 Linear criterion of tests/ops/linear/test_mxfp8_a16.cpp), and the
// same values as a BF16 bank through ops::linear, compared bit for bit. The parity is reported, not
// required: the codec promises an exact decode (each weight is one BF16 value), not the arithmetic
// of another route. The MXFP8 fixture is the one of tests/ops/linear/test_mxfp8_a16.cpp.
#include "ninfer/ops/linear.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include "core/arena.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

// BF16 out: one BF16 unit roundoff relative L2; gross two units of the largest reference.
constexpr ReductionCriterion kBf16Criterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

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
        const std::uint8_t scale =
            payload[scale_offset + static_cast<std::size_t>(row) * (k / 32) + col / 32];
        return decode_e4m3fn(payload[static_cast<std::size_t>(row) * k + col]) *
               std::ldexp(1.0, static_cast<int>(scale) - 127);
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

std::vector<std::uint16_t> make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (std::int32_t token = 0; token < t; ++token) {
        const float magnitude = std::ldexp(1.0F, static_cast<int>(rng() % 7) - 3);
        for (std::int32_t col = 0; col < k; ++col) {
            bits[static_cast<std::size_t>(token) * k + col] = f32_to_bf16(normal(rng) * magnitude);
        }
    }
    return bits;
}

std::vector<std::int32_t> oracle_rows(std::int32_t n) {
    std::vector<std::int32_t> rows;
    for (std::int32_t i = 0; i < std::min(n, 20); ++i) rows.push_back(i);
    for (std::int32_t i = std::max(0, n - 20); i < n; ++i) rows.push_back(i);
    for (std::int32_t s = 0; s < 32; ++s) {
        rows.push_back(
            static_cast<std::int32_t>((static_cast<std::int64_t>(n) * (2 * s + 1)) / 64));
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

struct Parity {
    std::size_t mismatches = 0;
    int max_ulp            = 0;
};

std::vector<std::uint16_t> run_linear(const Tensor& x, const Weight& w, std::int32_t n,
                                      std::int32_t t, cudaStream_t stream) {
    const std::size_t bytes =
        ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, ops::LinearPolicy::A16Only, t, t);
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    GuardedDeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    out.fill(0xff);
    Tensor tout(out.data(), DType::BF16, {n, t});
    ops::linear(x, w, tout, ops::LinearPolicy::A16Only, workspace, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");
    if (out.verify_guards("linear out") != 0) { throw std::runtime_error("guard overwritten"); }
    return from_device<std::uint16_t>(out.data(), static_cast<std::size_t>(n) * t);
}

int run_shape(std::int32_t n, std::int32_t k, std::uint32_t seed, cudaStream_t stream,
              Parity& parity_total) {
    const Mxfp8Host host = make_mxfp8(n, k, seed);
    DeviceBuffer payload(host.payload.size());
    payload.copy_from_host(host.payload.data(), payload.bytes);
    const Weight mx = device_weight(host, payload.p);
    direct_bf16_weight::HostWeight bank;
    bank.n = n;
    bank.k = k;
    bank.bits.resize(static_cast<std::size_t>(n) * k);
    for (std::int32_t row = 0; row < n; ++row) {
        for (std::int32_t col = 0; col < k; ++col) {
            const auto value         = static_cast<float>(host.weight(row, col));
            const std::uint16_t bits = f32_to_bf16(value);
            if (bf16_to_f32(bits) != value) {
                throw std::logic_error("decoded weight is not BF16");
            }
            bank.bits[static_cast<std::size_t>(row) * k + col] = bits;
        }
    }
    const direct_bf16_weight::DeviceWeight bf16(std::move(bank));

    int failures = 0;
    for (const std::int32_t t : {1, 5, 6, 8, 64, 512}) {
        const std::vector<std::uint16_t> xb =
            make_activation(k, t, seed + static_cast<std::uint32_t>(t));
        DeviceBuffer x = to_device(xb);
        const Tensor tx(x.p, DType::BF16, {k, t});
        const std::vector<std::uint16_t> got      = run_linear(tx, mx, n, t, stream);
        const std::vector<std::uint16_t> bank_out = run_linear(tx, bf16.view(), n, t, stream);

        const std::vector<std::int32_t> rows = oracle_rows(n);
        std::vector<double> ideal, actual;
        for (const std::int32_t row : rows) {
            std::vector<double> w(static_cast<std::size_t>(k));
            for (std::int32_t col = 0; col < k; ++col) { w[col] = host.weight(row, col); }
            for (std::int32_t token = 0; token < t; ++token) {
                double acc = 0.0;
                for (std::int32_t col = 0; col < k; ++col) {
                    acc += w[col] * bf16_to_f32(xb[static_cast<std::size_t>(token) * k + col]);
                }
                ideal.push_back(acc);
                actual.push_back(bf16_to_f32(got[static_cast<std::size_t>(token) * n + row]));
            }
        }
        const std::string id =
            "mxfp8 [" + std::to_string(n) + "," + std::to_string(k) + "] T=" + std::to_string(t);
        failures += verify_reduction(id, actual, ideal, kBf16Criterion);

        Parity parity;
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (got[i] == bank_out[i]) { continue; }
            ++parity.mismatches;
            // Distance in BF16 units of the two outputs (same-sign values; otherwise a large one).
            const int distance = ((got[i] ^ bank_out[i]) & 0x8000) != 0
                                     ? 1 << 15
                                     : std::abs(int(got[i] & 0x7fff) - int(bank_out[i] & 0x7fff));
            parity.max_ulp     = std::max(parity.max_ulp, distance);
        }
        parity_total.mismatches += parity.mismatches;
        parity_total.max_ulp = std::max(parity_total.max_ulp, parity.max_ulp);
        std::cout << (failures ? "FAIL " : "OK ") << id << "  parity with the BF16 bank: "
                  << (parity.mismatches == 0
                          ? std::string("same bits")
                          : std::to_string(parity.mismatches) + "/" + std::to_string(got.size()) +
                                " differ, max " + std::to_string(parity.max_ulp) + " BF16 units")
                  << '\n';
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    Parity parity;
    try {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        std::uint32_t seed = 1;
        for (const auto& [n, k] : std::array<std::array<std::int32_t, 2>, 11>{{{4608, 3072},
                                                                               {2560, 3072},
                                                                               {3072, 4096},
                                                                               {3072, 2048},
                                                                               {512, 3072},
                                                                               {3072, 12288},
                                                                               {3072, 6144},
                                                                               {4096, 3072},
                                                                               {2048, 3072},
                                                                               {12288, 3072},
                                                                               {6144, 3072}}}) {
            failures += run_shape(n, k, seed, stream, parity);
            seed += 100;
        }
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "m5 linear shapes: " << error.what() << '\n';
        return 1;
    }
    std::cout << "parity with the BF16 bank over every shape and T: "
              << (parity.mismatches == 0
                      ? std::string("same bits")
                      : std::to_string(parity.mismatches) + " elements differ, max " +
                            std::to_string(parity.max_ulp) + " BF16 units")
              << '\n';
    std::cout << (failures ? "FAIL" : "OK") << " m5 linear shapes\n";
    return failures ? 1 : 0;
}
