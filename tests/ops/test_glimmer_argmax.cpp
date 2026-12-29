// glimmer_argmax_f32 against greedy_argmax_f32 without configs on the same FP32 logits: the same
// index for every column, on random logits, on many exact ties, with -inf padding rows, NaN and
// signed zeros, and on columns with no finite logit (out left unchanged by both). The two-rank form
// on the halves of the same columns gives the same index again.
#include "ninfer/ops/glimmer_argmax.h"
#include "ninfer/ops/m5_head.h"
#include "core/device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kRows   = 202240;
constexpr std::int32_t kDomain = 202048;
constexpr std::int32_t kHalf   = kRows / 2; // the rows of one rank

enum class Kind { Random, Ties, Special, Empty };

int run_case(Kind kind, std::int32_t columns, std::uint32_t seed) {
    const std::size_t n = std::size_t(kRows) * std::size_t(columns);
    std::vector<float> logits(n);
    fill_uniform(logits, seed, -30.0F, 30.0F);
    const float inf = std::numeric_limits<float>::infinity();
    for (std::int32_t c = 0; c < columns; ++c) {
        float* col = logits.data() + std::size_t(c) * kRows;
        for (std::int32_t v = kDomain; v < kRows; ++v) { col[v] = -inf; }
        if (kind == Kind::Ties) {
            for (std::int32_t v = 0; v < kDomain; ++v) { col[v] = std::floor(col[v] / 8.0F); }
        } else if (kind == Kind::Special) {
            for (std::int32_t v = 0; v < kDomain; v += 7) { col[v] = std::nanf(""); }
            for (std::int32_t v = 3; v < kDomain; v += 11) { col[v] = -inf; }
            for (std::int32_t v = 0; v < kDomain; ++v) {
                if (!std::isnan(col[v]) && col[v] > -inf) { col[v] = (v % 2) ? -0.0F : 0.0F; }
            }
            col[kDomain + 5] = 100.0F; // past the domain: never chosen
        } else if (kind == Kind::Empty) {
            for (std::int32_t v = 0; v < kDomain; ++v) { col[v] = (v % 3) ? -inf : std::nanf(""); }
        }
    }
    DeviceBuffer logits_d = to_device(logits);
    const std::vector<int> sentinel(std::size_t(columns), 12345);
    DeviceBuffer a = to_device(sentinel), b = to_device(sentinel);
    DeviceBuffer partials(ops::glimmer_argmax_partial_bytes(columns));
    const Tensor lt(logits_d.p, DType::FP32, {kRows, columns});
    Tensor at(a.p, DType::I32, {columns}), bt(b.p, DType::I32, {columns});
    Tensor pt(partials.p, DType::U8, {std::int32_t(ops::glimmer_argmax_partial_bytes(columns))});
    DeviceContext device;
    ops::greedy_argmax_f32(lt, nullptr, kDomain, at, device.stream);
    ops::glimmer_argmax_f32(lt, kDomain, pt, bt, device.stream);
    cuda_synchronize(device.stream);
    const std::string label =
        "glimmer_argmax_f32 kind=" + std::to_string(int(kind)) + " C=" + std::to_string(columns);
    const std::vector<int> expected = from_device<int>(a, columns);
    int failures = verify_exact(label.c_str(), from_device<int>(b, columns), expected);

    // Each rank's rows as its own [kHalf, C] columns, the pairs summed as the all-reduce does.
    std::vector<float> sum(std::size_t(columns) * 4, 0.0F);
    for (int rank = 0; rank < 2; ++rank) {
        std::vector<float> rows(std::size_t(kHalf) * std::size_t(columns));
        for (std::int32_t c = 0; c < columns; ++c) {
            const float* from = logits.data() + std::size_t(c) * kRows + std::size_t(rank) * kHalf;
            std::copy_n(from, kHalf, rows.data() + std::size_t(c) * kHalf);
        }
        DeviceBuffer rows_d = to_device(rows);
        GuardedDeviceBuffer pairs(sum.size() * sizeof(float));
        pairs.fill(0xff);
        Tensor pairs_t(pairs.data(), DType::FP32, {2, 2, columns});
        ops::glimmer_argmax_pack(Tensor(rows_d.p, DType::FP32, {kHalf, columns}),
                                 rank == 0 ? kHalf : kDomain - kHalf, rank, rank * kHalf, pt,
                                 pairs_t, device.stream);
        cuda_synchronize(device.stream);
        failures += pairs.verify_guards(label + " pairs");
        const std::vector<float> packed = from_device<float>(pairs.data(), sum.size());
        for (std::size_t i = 0; i < sum.size(); ++i) { sum[i] += packed[i]; }
    }
    DeviceBuffer sum_d = to_device(sum), c = to_device(sentinel);
    Tensor ct(c.p, DType::I32, {columns});
    ops::glimmer_argmax_select(Tensor(sum_d.p, DType::FP32, {2, 2, columns}), ct, device.stream);
    cuda_synchronize(device.stream);
    failures +=
        verify_exact((label + " of two ranks").c_str(), from_device<int>(c, columns), expected);
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (Kind kind : {Kind::Random, Kind::Ties, Kind::Special, Kind::Empty})
        for (std::int32_t columns : {1, 2, 16})
            failures += run_case(kind, columns, 4100U + std::uint32_t(columns));
    std::cout << (failures ? "FAIL" : "OK") << " glimmer_argmax\n";
    return failures ? 1 : 0;
}
