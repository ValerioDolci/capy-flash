// ops::rope_pixtral_2d against an FP64 oracle on Pixtral grids (Mistral 5 vision tower): positions
// in the tower payload order (2x2 merge blocks in raster order, inside a block (0,0),(0,1),(1,0),
// (1,1), 0-based), the q and k views of one q|k|v parent and separate padded tensors. The first
// patch (0,0) must stay bit-exact, and the outputs must fail the criterion against the oracle with
// rows and columns swapped and against the split-half pairing.
#include "ninfer/ops/rope.h"

#include "ops/op_tester.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kHeadDim = 128;
constexpr int kHeads   = 16;
constexpr int kPlane   = kHeadDim * kHeads;
constexpr float kTheta = 10'000.0F;
// The RoPE BF16 profile of the rope suite: each output is bounded by the FP64 norm of its input
// pair, since either member of a rotated pair can cancel.
constexpr double kRopePointwisePairRtol = 6.9e-3;

enum class Pairing { Axial, SwappedAxes, SplitHalf };

// I32 [T,2] axis-major: axis 0 the patch row, axis 1 the patch column, in merge-block order.
std::vector<int> grid_positions(int rows, int columns) {
    const int tokens = rows * columns;
    std::vector<int> positions(2 * static_cast<std::size_t>(tokens), 0);
    int token = 0;
    for (int block_row = 0; block_row < rows / 2; ++block_row) {
        for (int block_column = 0; block_column < columns / 2; ++block_column) {
            for (int inner = 0; inner < 4; ++inner) {
                positions[token]          = 2 * block_row + inner / 2;
                positions[tokens + token] = 2 * block_column + inner % 2;
                ++token;
            }
        }
    }
    return positions;
}

// Rotated values of one [64,16,T] plane (dense, token-major), from the represented BF16 inputs.
std::vector<double> oracle(const std::vector<float>& x, const std::vector<int>& positions,
                           int tokens, Pairing pairing) {
    std::vector<double> out(x.size());
    for (int t = 0; t < tokens; ++t) {
        for (int head = 0; head < kHeads; ++head) {
            const std::size_t base = (static_cast<std::size_t>(t) * kHeads + head) * kHeadDim;
            for (int j = 0; j < 64; ++j) {
                int axis = j < 32 ? 0 : 1;
                if (pairing == Pairing::SwappedAxes) axis = 1 - axis;
                const int i      = j < 32 ? 2 * j : 2 * (j - 32) + 1;
                const double phi = positions[static_cast<std::size_t>(axis) * tokens + t] *
                                   std::pow(static_cast<double>(kTheta), -2.0 * i / 128.0);
                const std::size_t lo = base + (pairing == Pairing::SplitHalf ? j : 2 * j);
                const std::size_t hi = base + (pairing == Pairing::SplitHalf ? j + 64 : 2 * j + 1);
                out[lo]              = x[lo] * std::cos(phi) - x[hi] * std::sin(phi);
                out[hi]              = x[hi] * std::cos(phi) + x[lo] * std::sin(phi);
            }
        }
    }
    return out;
}

// Values beyond kRopePointwisePairRtol times the norm of their (adjacent) input pair.
std::int64_t violations(const std::vector<double>& got, const std::vector<double>& expected,
                        const std::vector<float>& input, double* worst) {
    std::int64_t count = 0;
    *worst             = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const std::size_t lo = i & ~std::size_t{1};
        const double norm    = std::hypot(double(input[lo]), double(input[lo + 1]));
        const double error   = std::abs(got[i] - expected[i]);
        if (!std::isfinite(got[i]) || error > kRopePointwisePairRtol * norm) ++count;
        if (norm > 0.0) *worst = std::max(*worst, error / norm);
    }
    return count;
}

struct Plane {
    std::vector<float> values; // dense [64,16,T]
    std::vector<std::uint16_t> bits;
};

Plane random_plane(int tokens, std::uint32_t seed) {
    Plane plane;
    plane.values.resize(static_cast<std::size_t>(tokens) * kPlane);
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-4.0F, 4.0F);
    for (float& value : plane.values) value = bf16_to_f32(f32_to_bf16(distribution(generator)));
    plane.bits.resize(plane.values.size());
    for (std::size_t i = 0; i < plane.values.size(); ++i) {
        plane.bits[i] = f32_to_bf16(plane.values[i]);
    }
    return plane;
}

// q and k planes inside one token-major storage of `stride` elements per token, at the element
// offsets q_offset and k_offset; the rest of every token is filler that must stay unchanged.
int run_case(const std::string& label, int rows, int columns, int stride, int q_offset,
             int k_offset) {
    const auto positions = grid_positions(rows, columns);
    const int tokens     = rows * columns;
    const Plane q        = random_plane(tokens, 0x5101U + static_cast<std::uint32_t>(tokens));
    const Plane k        = random_plane(tokens, 0x7202U + static_cast<std::uint32_t>(tokens));
    std::vector<std::uint16_t> storage(static_cast<std::size_t>(tokens) * stride);
    std::mt19937 filler(0x33U);
    for (auto& bits : storage) bits = f32_to_bf16(static_cast<float>(filler() % 97) - 48.0F);
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < kPlane; ++e) {
            storage[static_cast<std::size_t>(t) * stride + q_offset + e] =
                q.bits[static_cast<std::size_t>(t) * kPlane + e];
            storage[static_cast<std::size_t>(t) * stride + k_offset + e] =
                k.bits[static_cast<std::size_t>(t) * kPlane + e];
        }
    }

    GuardedDeviceBuffer device(storage.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_positions(positions.size() * sizeof(int));
    device.copy_from_host(storage.data(), device.bytes());
    device_positions.copy_from_host(positions.data(), device_positions.bytes());
    auto* base = static_cast<std::uint16_t*>(device.data());
    Tensor position_tensor(device_positions.data(), DType::I32, {tokens, 2});
    Tensor q_tensor(base + q_offset, DType::BF16, {kHeadDim, kHeads, tokens});
    Tensor k_tensor(base + k_offset, DType::BF16, {kHeadDim, kHeads, tokens});
    q_tensor.nb[2] = k_tensor.nb[2] = static_cast<std::int64_t>(stride) * 2;
    ops::rope_pixtral_2d(position_tensor, kTheta, q_tensor, k_tensor, nullptr);
    cuda_synchronize();
    const auto got = from_device<std::uint16_t>(device.data(), storage.size());

    int failures = 0;
    for (const auto& [name, plane, offset] :
         {std::tuple{"q", &q, q_offset}, std::tuple{"k", &k, k_offset}}) {
        std::vector<double> values(plane->values.size());
        std::vector<std::uint16_t> class_row(kPlane);
        for (int t = 0; t < tokens; ++t) {
            for (int e = 0; e < kPlane; ++e) {
                const std::uint16_t bits = got[static_cast<std::size_t>(t) * stride + offset + e];
                values[static_cast<std::size_t>(t) * kPlane + e] = bf16_to_f32(bits);
                if (t == 0) class_row[static_cast<std::size_t>(e)] = bits;
            }
        }
        const std::string case_label = label + " " + name;
        double worst                 = 0.0;
        const std::int64_t bad =
            violations(values, oracle(plane->values, positions, tokens, Pairing::Axial),
                       plane->values, &worst);
        report_scaled_pointwise_stats(case_label, static_cast<std::int64_t>(values.size()), 0.0,
                                      worst, kRopePointwisePairRtol);
        if (bad != 0) {
            std::cerr << case_label << ": " << bad << " values exceed the RoPE profile (worst "
                      << worst << ")\n";
            ++failures;
        }
        failures += verify_exact(
            (case_label + " first patch identity").c_str(), class_row,
            std::vector<std::uint16_t>(plane->bits.begin(), plane->bits.begin() + kPlane));
        for (const Pairing wrong : {Pairing::SwappedAxes, Pairing::SplitHalf}) {
            if (violations(values, oracle(plane->values, positions, tokens, wrong), plane->values,
                           &worst) == 0) {
                std::cerr << case_label << ": a "
                          << (wrong == Pairing::SwappedAxes ? "width/height swap"
                                                            : "split-half pairing")
                          << " would pass this case\n";
                ++failures;
            }
        }
    }
    for (int t = 0; t < tokens; ++t) {
        for (int e = 0; e < stride; ++e) {
            const bool rotated = (e >= q_offset && e < q_offset + kPlane) ||
                                 (e >= k_offset && e < k_offset + kPlane);
            const std::size_t i = static_cast<std::size_t>(t) * stride + e;
            if (!rotated && got[i] != storage[i]) {
                std::cerr << label << ": storage outside q/k changed at token " << t << '\n';
                ++failures;
                t = tokens;
                break;
            }
        }
    }
    failures +=
        verify_exact((label + " positions").c_str(),
                     from_device<int>(device_positions.data(), positions.size()), positions);
    failures += device.verify_guards(label + " guards");
    failures += device_positions.verify_guards(label + " position guards");
    return failures;
}

int run_rejections() {
    DeviceBuffer data(static_cast<std::size_t>(3) * kPlane * 2 * 2 + 16);
    DeviceBuffer positions(3 * 3 * sizeof(int));
    auto* base      = static_cast<std::uint16_t*>(data.p);
    const auto call = [&](Tensor q, Tensor k, Tensor p, float theta) {
        ops::rope_pixtral_2d(p, theta, q, k, nullptr);
    };
    const Tensor q(base, DType::BF16, {kHeadDim, kHeads, 3});
    const Tensor k(base + 3 * kPlane, DType::BF16, {kHeadDim, kHeads, 3});
    const Tensor p(positions.p, DType::I32, {3, 2});
    int failures = 0;
    failures += expect_invalid_argument(
        "head_dim 64", [&] { call(Tensor(base, DType::BF16, {64, kHeads, 3}), k, p, kTheta); });
    failures += expect_invalid_argument("2 key heads", [&] {
        call(q, Tensor(base + 3 * kPlane, DType::BF16, {kHeadDim, 2, 3}), p, kTheta);
    });
    failures += expect_invalid_argument(
        "positions [T,3]", [&] { call(q, k, Tensor(positions.p, DType::I32, {3, 3}), kTheta); });
    failures += expect_invalid_argument("2-byte-aligned q", [&] {
        call(Tensor(base + 1, DType::BF16, {kHeadDim, kHeads, 3}), k, p, kTheta);
    });
    failures += expect_invalid_argument("theta 0", [&] { call(q, k, p, 0.0F); });
    failures += expect_invalid_argument(
        "positions inside q", [&] { call(q, k, Tensor(base, DType::I32, {3, 2}), kTheta); });
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // q and k each followed by two padding elements, 2x4 patches.
    failures += run_case("8 padded", 2, 4, 2 * kPlane + 4, 0, kPlane + 2);
    // The q|k|v parent [6144,T] of the tower: a small image and the 1540x1540 maximum.
    failures += run_case("1584 qkv", 36, 44, 3 * kPlane, 0, kPlane);
    failures += run_case("12100 qkv", 110, 110, 3 * kPlane, 0, kPlane);
    failures += run_rejections();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " rope_pixtral_2d\n";
    return failures == 0 ? 0 : 1;
}
