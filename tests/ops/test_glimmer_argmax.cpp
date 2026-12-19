// glimmer_argmax_f32 against greedy_argmax_f32 without configs on the same FP32 logits: the same
// index for every column, on random logits, on many exact ties, with -inf padding rows, NaN and
// signed zeros, and on columns with no finite logit (out left unchanged by both).
#include "ninfer/ops/glimmer_argmax.h"
#include "ninfer/ops/m5_head.h"
#include "core/device.h"
#include "ops/op_tester.h"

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
    return verify_exact(label.c_str(), from_device<int>(b, columns), from_device<int>(a, columns));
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
