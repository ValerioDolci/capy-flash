// ops::scaled_residual_add, bit for bit against x + gamma*update evaluated in FP64 with its two
// BF16 roundings. Every case must also contain elements where one rounding of the exact
// x + gamma*update gives other bits, so that a single-rounding kernel cannot pass.
#include "ninfer/ops/scaled_residual_add.h"

#include "ops/op_tester.h"

#include <cfenv>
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

// One round-to-nearest-even rounding of v to BF16 (8 significant bits), for normal values.
double bf16_rne(double v) {
    if (v == 0.0) return v;
    int exponent = 0;
    (void)std::frexp(v, &exponent);
    const double ulp = std::ldexp(1.0, exponent - 8);
    return std::nearbyint(v / ulp) * ulp;
}

struct Inputs {
    std::int32_t features = 0;
    std::int32_t tokens   = 0;
    std::vector<std::uint16_t> gamma, update, x;
};

std::uint16_t bits_of(double value) { return f32_to_bf16(static_cast<float>(value)); }

double value_of(std::uint16_t bits) { return bf16_to_f32(bits); }

// Products from LayerScale-sized gammas up to gammas near one, so that the product lands both far
// below and near the rounding step of x.
Inputs random_inputs(std::int32_t features, std::int32_t tokens, std::uint32_t seed) {
    Inputs in{features, tokens, {}, {}, {}};
    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> mantissa(1.0, 2.0);
    std::uniform_int_distribution<int> sign(0, 1);
    const auto draw = [&](int lo, int hi) {
        std::uniform_int_distribution<int> exponent(lo, hi);
        const double value = std::ldexp(mantissa(generator), exponent(generator));
        return bits_of(sign(generator) != 0 ? -value : value);
    };
    for (std::int32_t d = 0; d < features; ++d) in.gamma.push_back(draw(-12, 0));
    for (std::size_t i = 0; i < std::size_t(features) * tokens; ++i) {
        in.update.push_back(draw(-3, 3));
        in.x.push_back(draw(-2, 2));
    }
    return in;
}

// Ties of the product rounding and of the sum rounding, and products that round onto a tie of
// the sum: x = 1, gamma = 1 + 2^-7, update = (1 - 2^-8) * 2^-8 gives a product just above 2^-8
// that rounds to 2^-8, so the sum ties and goes to even (1), while one rounding gives 1 + 2^-7.
Inputs seam_inputs() {
    Inputs in{8, 4, {}, {}, {}};
    const double gammas[8] = {1.5, 0x1p-8, 1.0 + 0x1p-7, -(1.0 + 0x1p-7), 0.75, 3.0, 0x1p-4, 1.0};
    for (const double gamma : gammas) in.gamma.push_back(bits_of(gamma));
    const double updates[4] = {1.0 + 0x1p-7, 1.0, (1.0 - 0x1p-8) * 0x1p-8,
                               -(1.0 - 0x1p-8) * 0x1p-6};
    const double xs[4]      = {1.0, 1.0 + 0x1p-7, 1.0 + 0x1p-6, 2.0 - 0x1p-7};
    for (int t = 0; t < 4; ++t) {
        for (int d = 0; d < 8; ++d) {
            in.update.push_back(bits_of(updates[(t + d) % 4]));
            in.x.push_back(bits_of(xs[(t + 3 * d) % 4]));
        }
    }
    return in;
}

int run_case(const std::string& label, const Inputs& in, std::size_t offset = 0) {
    const std::size_t count = in.x.size();
    std::vector<std::uint16_t> expected(count);
    std::int64_t single_rounding_differs = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double gamma  = value_of(in.gamma[i % std::size_t(in.features)]);
        const double scaled = gamma * value_of(in.update[i]);
        const double x      = value_of(in.x[i]);
        expected[i]         = bits_of(bf16_rne(x + bf16_rne(scaled)));
        single_rounding_differs += bits_of(bf16_rne(x + scaled)) != expected[i];
    }

    GuardedDeviceBuffer gamma(in.gamma.size() * 2), update((count + offset) * 2),
        x((count + offset) * 2);
    gamma.copy_from_host(in.gamma.data(), gamma.bytes());
    update.copy_from_host(in.update.data(), count * 2, offset * 2);
    x.copy_from_host(in.x.data(), count * 2, offset * 2);
    Tensor gamma_tensor(gamma.data(), DType::BF16, {in.features});
    Tensor update_tensor(static_cast<std::uint16_t*>(update.data()) + offset, DType::BF16,
                         {in.features, in.tokens});
    Tensor x_tensor(static_cast<std::uint16_t*>(x.data()) + offset, DType::BF16,
                    {in.features, in.tokens});
    ops::scaled_residual_add(gamma_tensor, update_tensor, x_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_exact((label + " x").c_str(),
                                from_device<std::uint16_t>(x_tensor.data, count), expected);
    failures += verify_exact((label + " gamma unchanged").c_str(),
                             from_device<std::uint16_t>(gamma.data(), in.gamma.size()), in.gamma);
    failures += verify_exact((label + " update unchanged").c_str(),
                             from_device<std::uint16_t>(update_tensor.data, count), in.update);
    failures += gamma.verify_guards(label + " gamma guards");
    failures += update.verify_guards(label + " update guards");
    failures += x.verify_guards(label + " x guards");
    if (single_rounding_differs == 0) {
        std::cerr << label << ": no element separates the two roundings from one\n";
        ++failures;
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::fesetround(FE_TONEAREST);
    int failures = 0;
    failures += run_case("seams D=8", seam_inputs());
    for (const std::int32_t tokens : {1, 145, 2593}) {
        failures += run_case("D=1024 T=" + std::to_string(tokens),
                             random_inputs(1024, tokens, 17U + static_cast<std::uint32_t>(tokens)));
    }
    failures += run_case("D=1024 T=145 unaligned", random_inputs(1024, 145, 5U), 1);
    failures += run_case("D=1000 T=3", random_inputs(1000, 3, 7U));
    failures += run_case("D=37 T=7", random_inputs(37, 7, 9U));

    DeviceBuffer buffer(64 * 4 * 2);
    Tensor gamma(buffer.p, DType::BF16, {64});
    Tensor matrix(buffer.p, DType::BF16, {64, 2});
    failures += expect_invalid_argument("gamma [D+1]", [&] {
        Tensor x = matrix;
        ops::scaled_residual_add(Tensor(buffer.p, DType::BF16, {65}), matrix, x, nullptr);
    });
    failures += expect_invalid_argument("update [D,T+1]", [&] {
        Tensor x = matrix;
        ops::scaled_residual_add(gamma, Tensor(buffer.p, DType::BF16, {64, 3}), x, nullptr);
    });
    failures += expect_invalid_argument("FP32 x", [&] {
        Tensor x(buffer.p, DType::FP32, {64, 2});
        ops::scaled_residual_add(gamma, matrix, x, nullptr);
    });
    // gamma, then two [64,1] columns: x may not alias update or hold gamma.
    auto* column = static_cast<std::uint16_t*>(buffer.p) + 64;
    Tensor first(column, DType::BF16, {64, 1});
    Tensor second(column + 64, DType::BF16, {64, 1});
    failures += expect_invalid_argument("update aliasing x", [&] {
        Tensor x = first;
        ops::scaled_residual_add(gamma, first, x, nullptr);
    });
    failures += expect_invalid_argument("gamma inside x", [&] {
        Tensor x(buffer.p, DType::BF16, {64, 1});
        ops::scaled_residual_add(gamma, second, x, nullptr);
    });
    std::cout << (failures == 0 ? "OK" : "FAIL") << " scaled_residual_add\n";
    return failures == 0 ? 0 : 1;
}
