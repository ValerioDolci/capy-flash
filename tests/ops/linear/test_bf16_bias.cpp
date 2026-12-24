// ops::linear with a bias operand against an FP64 oracle: the Vision tower shapes at the GEMV
// widths, the first tiled width and the tower's segment lengths; Muse Glimmer's tower shapes
// (shapes/glimmer.cu), whose tensor-core route also gives the generic route's bits; a shape
// registered without a bias, which the bias form must not take to its tuned route; a cancellation
// case, where the bias removes the projection up to its BF16 rounding, that a projection rounded
// before the bias is added cannot pass; weights in other formats refused by name.
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "ops/direct_bf16_weight.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

// The BF16 A16 criterion of the Linear suite.
constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float bound) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-bound, bound);
    std::vector<std::uint16_t> bits(count);
    for (auto& value : bits) value = f32_to_bf16(distribution(generator));
    return bits;
}

std::vector<std::int32_t> sampled(std::int32_t extent, std::initializer_list<std::int32_t> more) {
    std::vector<std::int32_t> result;
    for (const std::int32_t i :
         {0, 1, 7, 8, 15, 16, 63, 64, 65, extent / 2, extent - 65, extent - 64, extent - 1}) {
        if (i >= 0 && i < extent) result.push_back(i);
    }
    for (const std::int32_t i : more) {
        if (i >= 0 && i < extent) result.push_back(i);
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

struct Case {
    std::vector<std::uint16_t> x, bias;
};

// Every column for T <= 16; else sampled columns with every row and sampled rows with every
// column. Returns the failures; `two_roundings` also requires a projection rounded before the
// bias to fail the criterion, `generic_bits` the generic route's bits.
int run_case(const std::string& label, DeviceWeight& weight, std::int32_t tokens, const Case& in,
             bool two_roundings = false, bool generic_bits = false) {
    const std::int32_t n = weight.host.n, k = weight.host.k;
    DeviceBuffer x = to_device(in.x), bias = to_device(in.bias);
    GuardedDeviceBuffer out(static_cast<std::size_t>(n) * tokens * 2);
    out.fill(0xff);
    Tensor x_tensor(x.p, DType::BF16, {k, tokens});
    Tensor bias_tensor(bias.p, DType::BF16, {n});
    Tensor out_tensor(out.data(), DType::BF16, {n, tokens});
    ops::linear(x_tensor, weight.view(), bias_tensor, out_tensor, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::uint16_t>(out.data(), static_cast<std::size_t>(n) * tokens);

    std::vector<std::int32_t> columns = sampled(tokens, {});
    if (tokens <= 16) {
        columns.resize(static_cast<std::size_t>(tokens));
        for (std::int32_t t = 0; t < tokens; ++t) columns[static_cast<std::size_t>(t)] = t;
    }
    const std::vector<std::int32_t> rows = sampled(n, {n / 3, 2 * n / 3});
    std::vector<double> actual, expected, rounded_first;
    std::vector<float> column(static_cast<std::size_t>(k));
    for (std::int32_t t = 0; t < tokens; ++t) {
        const bool every_row = std::binary_search(columns.begin(), columns.end(), t);
        for (std::int32_t c = 0; c < k; ++c) {
            column[static_cast<std::size_t>(c)] =
                bf16_to_f32(in.x[static_cast<std::size_t>(t) * k + c]);
        }
        for (std::int32_t r = 0; r < n; ++r) {
            if (!every_row && !std::binary_search(rows.begin(), rows.end(), r)) continue;
            const double projection = dot_fp64(weight.host, r, column);
            const double b          = bf16_to_f32(in.bias[static_cast<std::size_t>(r)]);
            expected.push_back(projection + b);
            actual.push_back(bf16_to_f32(got[static_cast<std::size_t>(t) * n + r]));
            const float first = bf16_to_f32(f32_to_bf16(static_cast<float>(projection)));
            rounded_first.push_back(bf16_to_f32(f32_to_bf16(first + static_cast<float>(b))));
        }
    }
    int failures = verify_reduction(label, actual, expected, kA16Tolerance);
    failures += out.verify_guards(label + " out guards");
    failures += weight.verify_preserved(label);
    if (generic_bits) {
        ops::detail::launch_bf16_generic_bias(x_tensor, weight.view(), bias_tensor, out_tensor,
                                              nullptr);
        cuda_synchronize();
        if (from_device<std::uint16_t>(out.data(), static_cast<std::size_t>(n) * tokens) != got) {
            std::cerr << label << ": the bits differ from the generic route's\n";
            ++failures;
        }
    }
    if (two_roundings) {
        const ReductionStats stats = compute_reduction_stats(
            rounded_first.data(), expected.data(), static_cast<std::int64_t>(expected.size()));
        if (reduction_passes(stats, static_cast<std::int64_t>(expected.size()), kA16Tolerance)) {
            std::cerr << label << ": rounding before the bias would pass this case\n";
            ++failures;
        }
    }
    return failures;
}

Case random_case(std::int32_t n, std::int32_t k, std::int32_t tokens, std::uint32_t seed) {
    return {random_bf16(static_cast<std::size_t>(k) * tokens, seed, 1.0F),
            random_bf16(static_cast<std::size_t>(n), seed + 1U, 1.0F)};
}

// Every column the same activation, bias = -BF16(projection) per row: the ideal output is the
// rounding remainder of each projection.
Case cancellation_case(const HostWeight& weight, std::int32_t tokens, std::uint32_t seed) {
    Case in;
    const auto first = random_bf16(static_cast<std::size_t>(weight.k), seed, 1.0F);
    for (std::int32_t t = 0; t < tokens; ++t) in.x.insert(in.x.end(), first.begin(), first.end());
    std::vector<float> column(first.size());
    for (std::size_t c = 0; c < first.size(); ++c) column[c] = bf16_to_f32(first[c]);
    for (std::int32_t r = 0; r < weight.n; ++r) {
        in.bias.push_back(f32_to_bf16(-static_cast<float>(dot_fp64(weight, r, column))));
    }
    return in;
}

int run_rejections() {
    DeviceBuffer data(64 * 64 * 4);
    Tensor x(data.p, DType::BF16, {64, 1});
    Tensor out(data.p, DType::BF16, {64, 1});
    Tensor bias(data.p, DType::BF16, {64});
    int failures = 0;
    for (const auto& [qtype, name] :
         {std::pair{QType::Q8_G32_FP16, "Q8_G32_FP16"}, std::pair{QType::NVFP4, "NVFP4"},
          std::pair{QType::FP8_E4M3FN_ROW_BF16, "FP8_E4M3FN_ROW_BF16"},
          std::pair{QType::Q4_G64_FP16, "Q4_G64_FP16"}}) {
        Weight w = make_patterned(64, 64, 1U).device_weight(data.p);
        w.qtype  = qtype;
        failures += expect_invalid_argument(std::string("bias with ") + name + " weights", name,
                                            [&] { ops::linear(x, w, bias, out, nullptr); });
    }
    const Weight w = make_patterned(64, 64, 1U).device_weight(data.p);
    failures += expect_invalid_argument("bias [N+1]", "bias", [&] {
        ops::linear(x, w, Tensor(data.p, DType::BF16, {65}), out, nullptr);
    });
    failures += expect_invalid_argument("FP32 bias", "bias", [&] {
        ops::linear(x, w, Tensor(data.p, DType::FP32, {64}), out, nullptr);
    });
    failures += expect_invalid_argument("bias overlapping x and out", "overlap",
                                        [&] { ops::linear(x, w, bias, out, nullptr); });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures       = 0;
    std::uint32_t seed = 11U;

    struct Shape {
        std::int32_t n, k;
    };

    for (const Shape shape :
         {Shape{3072, 1024}, Shape{1024, 1024}, Shape{4096, 1024}, Shape{1024, 4096}}) {
        DeviceWeight weight(make_patterned(shape.n, shape.k, seed));
        const std::string name =
            "[" + std::to_string(shape.n) + "," + std::to_string(shape.k) + "]";
        for (const std::int32_t tokens : {1, 16, 17, 145, 677, 2593}) {
            failures += run_case(name + " T=" + std::to_string(tokens), weight, tokens,
                                 random_case(shape.n, shape.k, tokens, seed += 7U));
        }
        if (shape.n == 3072) {
            for (const std::int32_t tokens : {1, 145}) {
                failures +=
                    run_case(name + " cancellation T=" + std::to_string(tokens), weight, tokens,
                             cancellation_case(weight.host, tokens, seed += 7U), true);
            }
        }
    }
    // Muse Glimmer's tower: q|k|v, the attention output, fc1 and fc2, at the widths of both tiles
    // with whole and partial token tiles; fc's widest pass is 1,024 columns.
    for (const Shape shape :
         {Shape{4608, 1536}, Shape{1536, 1536}, Shape{8960, 1536}, Shape{1536, 8960}}) {
        DeviceWeight weight(make_patterned(shape.n, shape.k, seed));
        const std::string name =
            "[" + std::to_string(shape.n) + "," + std::to_string(shape.k) + "]";
        for (const std::int32_t tokens : {4, 17, 128, 212, 512, 513, 1024}) {
            failures += run_case(name + " T=" + std::to_string(tokens), weight, tokens,
                                 random_case(shape.n, shape.k, tokens, seed += 7U), false, true);
        }
        failures += run_case(name + " cancellation T=600", weight, 600,
                             cancellation_case(weight.host, 600, seed += 7U), true, true);
    }
    // A BF16 problem registered without a bias: the bias form must not reach its tuned route.
    DeviceWeight registered(make_patterned(256, 5120, 5U));
    for (const std::int32_t tokens : {4, 145}) {
        failures += run_case("registered [256,5120] T=" + std::to_string(tokens), registered,
                             tokens, random_case(256, 5120, tokens, seed += 7U));
    }
    failures += run_rejections();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " linear bias\n";
    return failures == 0 ? 0 : 1;
}
