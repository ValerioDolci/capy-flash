// The BF16 -> Q8_G32_FP16 re-encoding of the opt-in Q8 GDP input (src/ops/linear/q8/q8_encode.h).
//
// q8_encode_bf16_rows: bit for bit against the CPU form of its definition (per 32 columns the FP16
// scale is min(amax / 127, 65504) in FP32 rounded to nearest, the codes round-to-nearest-even of
// x / scale in FP32 clamped to [-127, 127], 0 for a zero scale), on rows of the Mistral 5 Nano GDP
// input width (K 3072), an odd row count and short rows, with groups that are all zero, hold one
// outlier, sit at and past the largest magnitude an FP16 scale covers (127 * 65504), or are small
// enough that the scale is an FP16 subnormal.
// q8_reencode_bf16_weight_in_place: the Weight it returns over the re-encoded bytes of a BF16
// [9264, 3072] matrix (one tp 2 rank's GDP input) gives, through ops::linear at T = 1, 2, 4, 8, 16
// and 64, the FP64 product of its decoded codes within the BF16 output rounding (relative RMS
// below 4e-3), and its planes are the encoder's; with two devices the matrix sits on device 1 and
// the current device is restored.
#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/linear/q8/q8_encode.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

std::uint16_t half_bits(float value) {
    const __half h = __float2half_rn(value);
    std::uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float half_value(std::uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

// BF16 values of [rows, k] with the special groups at fixed places.
std::vector<float> make_rows(std::int32_t rows, std::int32_t k, std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(rows) * k);
    fill_uniform(x, seed, -1.0F, 1.0F);
    for (std::int32_t r = 0; r < rows; ++r) {
        float* row        = x.data() + static_cast<std::size_t>(r) * k;
        const float scale = std::ldexp(1.0F, (r % 9) - 6);
        for (std::int32_t i = 0; i < k; ++i) row[i] *= scale;
        if (k < 192) continue;
        for (int i = 0; i < 32; ++i) row[i] = 0.0F;                             // all zero
        row[32 + (r % 32)] = 40.0F * scale;                                     // one outlier
        for (int i = 0; i < 32; ++i) row[64 + i] = (i % 2 ? -8.0e6F : 8.0e6F);  // scale's top
        for (int i = 0; i < 32; ++i) row[96 + i] *= 1.0e-6F;                    // subnormal scale
        for (int i = 0; i < 32; ++i) row[128 + i] = (i % 3 ? 2.0e7F : -3.0e9F); // past the top
    }
    round_to_bf16(x);
    return x;
}

// Counts the scales and codes that differ from the CPU form of the definition.
std::size_t mismatches(const std::vector<float>& x, const std::vector<std::int8_t>& codes,
                       const std::vector<std::uint16_t>& scales) {
    std::size_t bad = 0;
    for (std::size_t g = 0; g < scales.size(); ++g) {
        float amax = 0.0F;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[g * 32 + i]));
        const std::uint16_t scale = half_bits(std::fmin(amax / 127.0F, 65504.0F));
        if (scales[g] != scale) ++bad;
        const float d = half_value(scale);
        for (int i = 0; i < 32; ++i) {
            const float q = d > 0.0F ? std::nearbyint(x[g * 32 + i] / d) : 0.0F;
            if (codes[g * 32 + i] !=
                static_cast<std::int8_t>(std::fmin(std::fmax(q, -127.0F), 127.0F)))
                ++bad;
        }
    }
    return bad;
}

std::vector<std::uint16_t> to_bf16_bits(const std::vector<float>& x) {
    std::vector<std::uint16_t> bits(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) bits[i] = f32_to_bf16(x[i]);
    return bits;
}

int check_rows(const std::string& label, std::int32_t rows, std::int32_t k, std::uint32_t seed) {
    const std::vector<float> x = make_rows(rows, k, seed);
    const auto bits            = to_bf16_bits(x);
    const std::size_t groups   = static_cast<std::size_t>(rows) * (k / 32);
    GuardedDeviceBuffer source(bits.size() * 2), codes(x.size()), scales(groups * 2);
    source.copy_from_host(bits.data(), source.bytes());
    codes.fill(0x5a);
    scales.fill(0x5a);
    ops::detail::q8_encode_bf16_rows(source.data(), codes.data(), scales.data(), rows, k, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const std::size_t bad = mismatches(x, from_device<std::int8_t>(codes.data(), x.size()),
                                       from_device<std::uint16_t>(scales.data(), groups));
    const int failures    = source.verify_guards(label + " source") +
                         codes.verify_guards(label + " codes") +
                         scales.verify_guards(label + " scales") + (bad != 0 ? 1 : 0);
    std::cout << "CASE " << label << " rows=" << rows << " k=" << k << " mismatches=" << bad
              << (failures ? " FAIL" : " ok") << '\n';
    return failures;
}

int check_weight(int device) {
    constexpr std::int32_t n = 9264;
    constexpr std::int32_t k = 3072;
    // Weights of a projection's magnitude (no special groups: the product is the point here).
    std::vector<float> w(static_cast<std::size_t>(n) * k);
    fill_uniform(w, 907U, -0.05F, 0.05F);
    round_to_bf16(w);
    const auto bits = to_bf16_bits(w);
    CUDA_CHECK(cudaSetDevice(device));
    GuardedDeviceBuffer matrix(bits.size() * 2);
    matrix.copy_from_host(bits.data(), matrix.bytes());
    CUDA_CHECK(cudaSetDevice(0));

    Weight bf16{};
    bf16.payload = bf16.qdata = matrix.data();
    bf16.payload_bytes        = matrix.bytes();
    bf16.qtype                = QType::BF16;
    bf16.layout               = QuantLayout::Contiguous;
    bf16.ndim                 = 2;
    bf16.shape[0] = bf16.padded_shape[0] = bf16.n = n;
    bf16.shape[1] = bf16.padded_shape[1] = bf16.k = k;
    const Weight q8 = ops::detail::q8_reencode_bf16_weight_in_place(bf16);
    int current     = -1;
    CUDA_CHECK(cudaGetDevice(&current));
    int failures = matrix.verify_guards("weight matrix");
    if (current != 0) {
        std::cerr << "weight: the current device was not restored\n";
        ++failures;
    }
    const auto codes = from_device<std::int8_t>(q8.qdata, static_cast<std::size_t>(n) * k);
    const auto scales =
        from_device<std::uint16_t>(q8.scales, static_cast<std::size_t>(n) * (k / 32));
    const std::size_t bad = mismatches(w, codes, scales);
    if (bad != 0 || q8.qtype != QType::Q8_G32_FP16 || q8.layout != QuantLayout::RowSplit) {
        std::cerr << "weight: planes or descriptor differ from the encoder (" << bad << ")\n";
        ++failures;
    }

    CUDA_CHECK(cudaSetDevice(device));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    DeviceArena scratch(256);
    for (const std::int32_t t : {1, 2, 4, 8, 16, 64}) {
        std::vector<float> x(static_cast<std::size_t>(k) * t);
        fill_uniform(x, 911U + static_cast<std::uint32_t>(t), -2.0F, 2.0F);
        round_to_bf16(x);
        const auto xbits = to_bf16_bits(x);
        GuardedDeviceBuffer dx(xbits.size() * 2), dout(static_cast<std::size_t>(n) * t * 2);
        dx.copy_from_host(xbits.data(), dx.bytes());
        dout.fill(0xff);
        Tensor tx(dx.data(), DType::BF16, {k, t});
        Tensor tout(dout.data(), DType::BF16, {n, t});
        ops::linear(tx, q8, tout, ops::LinearPolicy::A16Only, scratch, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto out = from_device<std::uint16_t>(dout.data(), static_cast<std::size_t>(n) * t);
        double err2 = 0.0, ref2 = 0.0;
        for (std::int32_t c = 0; c < t; ++c) {
            for (std::int32_t r = c % 7; r < n; r += 7) {
                double acc = 0.0;
                for (std::int32_t g = 0; g < k / 32; ++g) {
                    const double d = half_value(scales[static_cast<std::size_t>(r) * (k / 32) + g]);
                    double sum     = 0.0;
                    for (int i = 0; i < 32; ++i) {
                        sum += static_cast<double>(
                                   codes[static_cast<std::size_t>(r) * k + g * 32 + i]) *
                               x[static_cast<std::size_t>(c) * k + g * 32 + i];
                    }
                    acc += sum * d;
                }
                const double got = bf16_to_f32(out[static_cast<std::size_t>(c) * n + r]);
                err2 += (got - acc) * (got - acc);
                ref2 += acc * acc;
            }
        }
        const double rel = std::sqrt(err2 / ref2);
        const int bad_t =
            (rel < 4e-3 ? 0 : 1) + dx.verify_guards("weight x") + dout.verify_guards("weight out");
        failures += bad_t;
        std::cout << "CASE weight device=" << device << " T=" << t << " rel_rms=" << rel
                  << (bad_t ? " FAIL" : " ok") << '\n';
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaSetDevice(0));
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    int failures = 0;
    try {
        failures += check_rows("mistral5 gdp rows", 9264, 3072, 811U);
        failures += check_rows("odd rows", 37, 3072, 821U);
        failures += check_rows("short rows", 5, 128, 823U);
        failures += check_weight(devices >= 2 ? 1 : 0);
    } catch (const std::exception& error) {
        std::cerr << "q8_encode test error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << "q8_encode: " << failures << " failures\n";
        return 1;
    }
    std::cout << "OK q8 re-encoding\n";
    return 0;
}
