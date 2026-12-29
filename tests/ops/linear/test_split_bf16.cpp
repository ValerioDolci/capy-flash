// ops::linear over the split planes of a BF16 matrix (QType::BF16_SPLIT12) against ops::linear over
// its words, bit for bit: the shapes of Mistral 5 Nano's GDP input parent, GDP output and latent
// MoE projections, every width of a verification round, the widths around the routes' cutoffs and a
// prompt chunk's, also replayed from a captured graph. The matrix has rows of every kind of word
// the planes do not hold. Every call leaves the word that deals the matrix's rows at 0, as the next
// one takes it.
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/split_bf16.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr std::int32_t kMaxInPlace = 384; // columns the Linear serves without a workspace

// A BF16 word of random sign and mantissa.
std::uint16_t word(std::mt19937& rng, unsigned field) {
    return static_cast<std::uint16_t>((rng() & 0x807FU) | field << 7);
}

// Rows of a trained matrix's spread, some of them made of the words the planes list apart: zeros,
// subnormals, weights far below the row's largest, infinities; up to a whole row of them.
HostWeight make_matrix(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    HostWeight out;
    out.n = n;
    out.k = k;
    out.bits.resize(static_cast<std::size_t>(n) * k);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 0.02F);
    for (auto& w : out.bits) { w = f32_to_bf16(normal(rng)); }
    const auto any = [&] { return static_cast<int>(rng() % static_cast<unsigned>(k)); };
    // `count` words 20 to 40 binades below one of 1.0, at random places.
    const auto listed = [&](std::uint16_t* row, int count) {
        for (int i = 0; i < k; ++i) { row[i] = word(rng, 120 + rng() % 4); }
        std::vector<int> order(static_cast<std::size_t>(k));
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (int i = 0; i < count; ++i) {
            row[order[static_cast<std::size_t>(i)]] = word(rng, 87 + rng() % 21);
        }
        row[order.back()] = 127U << 7;
    };
    for (std::int32_t v = 0; v < n; ++v) {
        std::uint16_t* row = out.bits.data() + static_cast<std::size_t>(v) * k;
        switch (v % 24) {
        case 1:
            for (const std::uint16_t w : {0x0000, 0x8000, 0x0001, 0x807F, 0x0040, 0x0080, 0x8100}) {
                row[any()] = w;
            }
            break;
        case 2:
            std::fill_n(row, k, std::uint16_t{0});
            break;
        case 3:
            std::fill_n(row, k, std::uint16_t{0x8000});
            break;
        case 4:
            for (int i = 0; i < k; ++i) { row[i] = word(rng, 0); }
            break;
        case 5: // the first and last exponents of the window and the one below it
            for (int i = 0; i < k; ++i) { row[i] = word(rng, i % 3 == 0 ? 123 : 109 - i % 2); }
            break;
        case 6:
            row[any()] = 0x7F80;
            break;
        case 7:
            row[any()] = 0x7FC1;
            row[any()] = 0xFF80;
            break;
        case 8:
            listed(row, 255);
            break;
        case 9:
            listed(row, 256);
            break;
        case 10:
            listed(row, k / 3);
            break;
        case 11:
            listed(row, k - 1);
            break;
        case 12: // the first and the last word
            row[0]     = 0x0001;
            row[k - 1] = 0x8000;
            break;
        default:
            break;
        }
    }
    return out;
}

// The planes of a matrix as the Linear takes them.
class SplitWeight {
public:
    explicit SplitWeight(const Weight& words)
        : rows_(static_cast<std::size_t>(words.n) * sizeof(ops::SplitBf16Row)) {
        auto* rows         = static_cast<ops::SplitBf16Row*>(rows_.p);
        exceptions         = ops::split_bf16_measure(words, rows);
        const auto bytes   = ops::split_bf16_bytes(words.n, words.k, exceptions);
        storage_           = DeviceBuffer(bytes);
        planes             = ops::split_bf16_pack(words, rows, storage_.p);
        view               = words;
        view.qtype         = QType::BF16_SPLIT12;
        view.layout        = QuantLayout::SplitPlanes;
        view.payload       = storage_.p;
        view.payload_bytes = bytes;
        view.qdata         = planes.high;
        view.qhigh         = planes.low;
        view.scales        = planes.rows;
        view.exceptions    = planes.exceptions;
    }

    Weight view;
    ops::SplitBf16 planes;
    std::int64_t exceptions = 0;

private:
    DeviceBuffer rows_, storage_;
};

DeviceBuffer make_activation(std::int32_t k, std::int32_t t, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(k) * t);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    for (std::int32_t token = 0; token < t; ++token) {
        const float magnitude = std::ldexp(1.0F, static_cast<int>(rng() % 7) - 3);
        for (std::int32_t i = 0; i < k; ++i) {
            bits[static_cast<std::size_t>(token) * k + i] = f32_to_bf16(normal(rng) * magnitude);
        }
    }
    return to_device(bits);
}

bool same(std::uint16_t a, std::uint16_t b) {
    const auto nan = [](std::uint16_t w) { return (w & 0x7FFFU) > 0x7F80U; };
    return a == b || (nan(a) && nan(b));
}

int run_case(const DeviceWeight& words, const SplitWeight& split, std::int32_t t, bool graph,
             cudaStream_t stream) {
    const std::int32_t n = words.host.n, k = words.host.k;
    const std::string label = "split BF16 [" + std::to_string(n) + "," + std::to_string(k) +
                              "] T=" + std::to_string(t) + (graph ? " graph" : "");
    const DeviceBuffer input = make_activation(k, t, 700U + static_cast<std::uint32_t>(t));
    const auto count         = static_cast<std::size_t>(n) * t;
    GuardedDeviceBuffer out(count * 2), expected(count * 2);
    const std::size_t needed = ops::linear_workspace_capacity_bytes(
        QType::BF16_SPLIT12, n, k, ops::LinearPolicy::A16Only, t, t);
    int failures = 0;
    if ((needed == 0) != (t <= kMaxInPlace)) {
        std::cerr << label << ": workspace of " << needed << " bytes\n";
        ++failures;
    }
    GuardedDeviceBuffer scratch(std::max<std::size_t>(needed, 256));
    DeviceArena workspace(DeviceSpan{scratch.data(), std::max<std::size_t>(needed, 1)});
    const Tensor x(input.p, DType::BF16, {k, t});
    Tensor tout(out.data(), DType::BF16, {n, t});
    Tensor texpected(expected.data(), DType::BF16, {n, t});
    out.fill(0xff);
    expected.fill(0xff);
    const auto launch = [&] {
        ops::linear(x, split.view, tout, ops::LinearPolicy::A16Only, workspace, stream);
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
    ops::linear(x, words.view(), texpected, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");
    failures += out.verify_guards(label) + expected.verify_guards(label + " BF16") +
                scratch.verify_guards(label + " workspace");
    const std::uint32_t dealt = from_device<std::uint32_t>(split.planes.exceptions - 1, 1).front();
    if (dealt != 0) {
        std::cerr << label << ": the word that deals the rows is left at " << dealt << '\n';
        ++failures;
    }
    const auto got   = from_device<std::uint16_t>(out.data(), count);
    const auto want  = from_device<std::uint16_t>(expected.data(), count);
    std::size_t bad  = 0;
    std::size_t what = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!same(got[i], want[i]) && bad++ == 0) { what = i; }
    }
    if (bad != 0) {
        std::cerr << label << ": " << bad << " outputs differ, first row " << what % n << " token "
                  << what / n << ": " << bf16_to_f32(got[what]) << " for "
                  << bf16_to_f32(want[what]) << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAIL " : "ok   ") << label << '\n';
    return failures;
}

template <class Call>
int rejects(Call&& call, const char* what) {
    try {
        call();
    } catch (const std::invalid_argument&) { return 0; }
    std::cerr << "accepted " << what << '\n';
    return 1;
}

int rejections(const SplitWeight& split, cudaStream_t stream) {
    constexpr std::int32_t kWide = kMaxInPlace + 1;
    const std::int32_t k         = split.view.k;
    const DeviceBuffer data(static_cast<std::size_t>(split.view.n) * kWide * 2);
    const DeviceBuffer input(static_cast<std::size_t>(k) * kWide * 2);
    const Tensor x(input.p, DType::BF16, {k, kWide});
    Tensor out(data.p, DType::BF16, {split.view.n, kWide});
    int failures = rejects([&] { ops::linear(x, split.view, out, stream); },
                           "more columns than the planes serve in place without a workspace");
    Weight other = split.view;
    other.n = other.shape[0] = other.padded_shape[0] = split.view.n - 128;
    const Tensor one(input.p, DType::BF16, {k, 1});
    Tensor column(data.p, DType::BF16, {other.n, 1});
    failures += rejects([&] { ops::linear(one, other, column, stream); }, "an unregistered shape");
    Weight incomplete     = split.view;
    incomplete.exceptions = nullptr;
    Tensor whole(data.p, DType::BF16, {split.view.n, 1});
    failures += rejects([&] { ops::linear(one, incomplete, whole, stream); }, "a missing plane");
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        cudaStream_t stream;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        int failures = 0;

        struct Shape {
            std::int32_t n, k;
        };

        for (const auto [n, k] : {Shape{9264, 3072}, Shape{18528, 3072}, Shape{768, 3072},
                                  Shape{3072, 1536}, Shape{3072, 768}}) {
            const DeviceWeight words(make_matrix(n, k, 41U + static_cast<std::uint32_t>(n + k)));
            const SplitWeight split(words.view());
            std::cout << "[" << n << "," << k << "]: " << split.exceptions << " exceptions, "
                      << split.view.payload_bytes << " bytes for " << words.device.bytes << '\n';
            for (std::int32_t t = 1; t <= 16; ++t) {
                failures += run_case(words, split, t, false, stream);
            }
            for (const std::int32_t t : {17,  31,  32,  33,  63,  64,  65,  96,   97,   127,
                                         128, 129, 192, 256, 384, 385, 513, 1024, 1031, 4096}) {
                failures += run_case(words, split, t, false, stream);
            }
            for (const std::int32_t t : {2, 12, 32, 128, 200}) {
                failures += run_case(words, split, t, true, stream);
            }
            failures += rejections(split, stream);
        }
        cuda_check(cudaStreamDestroy(stream), "stream");
        std::cout << (failures == 0 ? "OK" : "FAIL") << " split BF16 linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "split BF16 linear: " << error.what() << '\n';
        return 1;
    }
}
