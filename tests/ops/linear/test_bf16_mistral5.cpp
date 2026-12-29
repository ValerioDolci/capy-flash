// Mistral 5 Nano BF16 shapes (src/ops/linear/bf16/shapes/mistral5.cu), and Muse Glimmer's image
// adapter that shares their routes: through ops::linear, every shape at decode, cutoff, tail and
// prefill widths against the FP64 product of the represented operands under the BF16 A16 criterion
// of the Linear suite (tests/ops/linear/test_bf16_a16.cpp), on sampled rows and columns; the
// registered route gives the generic route's bits at every T (same per-element arithmetic, see
// mistral5.cu), also replayed from a captured graph; at decode and verification widths (T <= 16)
// the bits are those of the GEMV's order of operations, recomputed here for the sampled rows.
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ops/direct_bf16_weight.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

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

std::vector<std::int32_t> sample(std::int32_t n, int ends, int inner) {
    std::vector<std::int32_t> v;
    for (std::int32_t i = 0; i < std::min(n, ends); ++i) v.push_back(i);
    for (std::int32_t i = std::max(0, n - ends); i < n; ++i) v.push_back(i);
    for (int s = 0; s < inner; ++s) {
        v.push_back(
            static_cast<std::int32_t>((static_cast<std::int64_t>(n) * (2 * s + 1)) / (2 * inner)));
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

// One output of the generic route at T <= 16 (bf16_generic.cu): the row's 8-value vectors are dealt
// to the lanes of 8 warps (1 from 4096 rows on), each lane chains FMAs in increasing K, a butterfly
// adds a warp's lanes, the warps' sums are added from 0 in order.
std::uint16_t gemv_bits(const HostWeight& weight, std::int32_t row, std::span<const float> x) {
    constexpr int kLanes = 32, kValues = 8;
    const int warps           = weight.n < 4096 ? 8 : 1;
    const int vectors         = weight.k / kValues;
    const std::uint16_t* bits = weight.bits.data() + static_cast<std::size_t>(row) * weight.k;
    float total               = 0.0F;
    for (int warp = 0; warp < warps; ++warp) {
        std::array<float, kLanes> sum{};
        for (int lane = 0; lane < kLanes; ++lane) {
            for (int v = warp * kLanes + lane; v < vectors; v += warps * kLanes) {
                for (int i = v * kValues; i < (v + 1) * kValues; ++i) {
                    sum[static_cast<std::size_t>(lane)] =
                        std::fma(bf16_to_f32(bits[i]), x[static_cast<std::size_t>(i)],
                                 sum[static_cast<std::size_t>(lane)]);
                }
            }
        }
        for (int offset = kLanes / 2; offset > 0; offset /= 2) {
            for (int lane = 0; lane < offset; ++lane) {
                sum[static_cast<std::size_t>(lane)] += sum[static_cast<std::size_t>(lane + offset)];
            }
        }
        total = warps > 1 ? total + sum[0] : sum[0];
    }
    return f32_to_bf16(total);
}

int run_case(const DeviceWeight& weight, std::int32_t t, bool graph, cudaStream_t stream) {
    const std::int32_t n = weight.host.n, k = weight.host.k;
    const std::string label = "BF16 mistral5 [" + std::to_string(n) + "," + std::to_string(k) +
                              "] T=" + std::to_string(t) + (graph ? " graph" : "");
    const std::vector<std::uint16_t> bits =
        make_activation(k, t, 1000U + static_cast<std::uint32_t>(n + t));
    DeviceBuffer input = to_device(bits);
    GuardedDeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    GuardedDeviceBuffer generic(static_cast<std::size_t>(n) * t * 2);
    DeviceArena scratch(256);
    Tensor x(input.p, DType::BF16, {k, t});
    Tensor tout(out.data(), DType::BF16, {n, t});
    Tensor tgeneric(generic.data(), DType::BF16, {n, t});
    const Weight w = weight.view();
    out.fill(0xff);
    generic.fill(0xff);
    const auto launch = [&] {
        ops::linear(x, w, tout, ops::LinearPolicy::A16Only, scratch, stream);
    };
    if (graph) {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, launch);
        executable.instantiate(definition);
        executable.launch(stream);
    } else {
        launch();
    }
    ops::detail::launch_bf16_generic(x, w, tgeneric, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");
    int failures   = out.verify_guards(label) + generic.verify_guards(label + " generic");
    const auto got = from_device<std::uint16_t>(out.data(), static_cast<std::size_t>(n) * t);
    const auto ref = from_device<std::uint16_t>(generic.data(), static_cast<std::size_t>(n) * t);
    std::size_t differ = 0;
    for (std::size_t i = 0; i < got.size(); ++i) differ += got[i] != ref[i];
    if (differ != 0) {
        std::cerr << label << ": " << differ << " outputs differ from the generic route\n";
        ++failures;
    }

    const std::vector<std::int32_t> rows   = sample(n, 16, 24);
    const std::vector<std::int32_t> tokens = t <= 256 ? sample(t, t, 0) : sample(t, 8, 48);
    std::vector<double> ideal, actual;
    std::vector<float> column(static_cast<std::size_t>(k));
    std::size_t reordered = 0;
    for (const std::int32_t token : tokens) {
        for (std::int32_t i = 0; i < k; ++i) {
            column[static_cast<std::size_t>(i)] =
                bf16_to_f32(bits[static_cast<std::size_t>(token) * k + i]);
        }
        for (const std::int32_t row : rows) {
            ideal.push_back(dot_fp64(weight.host, row, std::span<const float>(column)));
            const std::uint16_t value = got[static_cast<std::size_t>(token) * n + row];
            actual.push_back(bf16_to_f32(value));
            if (t <= 16) { reordered += value != gemv_bits(weight.host, row, column); }
        }
    }
    if (reordered != 0) {
        std::cerr << label << ": " << reordered << " outputs are not the GEMV's\n";
        ++failures;
    }
    failures += verify_reduction(label, actual, ideal, kA16Tolerance);
    std::cout << (failures ? "FAIL " : "ok   ") << label << " (generic bits "
              << (differ ? "differ" : "same") << ")\n";
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        struct Shape {
            std::int32_t n, k;
            std::uint32_t seed;
        };

        // The text projections, then the vision tower's (q|k|v, output, gate|up, down, merger,
        // adapter in and out), then Muse Glimmer's adapter (fc1, fc2) and projection.
        constexpr Shape kShapes[]{
            {18528, 3072, 501U}, {9264, 3072, 503U}, {3072, 1536, 505U}, {3072, 768, 507U},
            {768, 3072, 509U},   {132, 3072, 511U},  {6144, 2048, 513U}, {2048, 2048, 515U},
            {12288, 2048, 517U}, {2048, 6144, 519U}, {2048, 8192, 521U}, {3072, 2048, 523U},
            {3072, 3072, 525U},  {4096, 6144, 527U}, {4096, 4096, 529U}, {6656, 4096, 531U}};
        cudaStream_t stream;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        int failures = 0;
        for (const Shape& s : kShapes) {
            const DeviceWeight weight(make_patterned(s.n, s.k, s.seed));
            for (const std::int32_t t :
                 {1, 2, 3, 4, 5, 8, 11, 16, 17, 64, 65, 127, 128, 129, 200, 512, 513, 1031, 4096}) {
                failures += run_case(weight, t, false, stream);
            }
            for (const std::int32_t t : {4, 129}) failures += run_case(weight, t, true, stream);
            if (s.n == 9264 || s.n == 768) failures += run_case(weight, 8448, false, stream);
            // An image's patches in one call (58 x 92 patches).
            if (s.n == 6144 && s.k == 2048) failures += run_case(weight, 5336, false, stream);
            failures += weight.verify_preserved("BF16 mistral5 weight");
        }
        cuda_check(cudaStreamDestroy(stream), "stream");
        std::cout << (failures == 0 ? "OK" : "FAIL") << " BF16 Mistral 5 shapes\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "BF16 Mistral 5 shapes: " << error.what() << '\n';
        return 1;
    }
}
