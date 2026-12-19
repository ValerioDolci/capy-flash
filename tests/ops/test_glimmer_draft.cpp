// FP64 oracle of the wide-block sliding attention (ninfer/ops/glimmer_draft.h): 16 columns at 32/8
// and 16/4 heads of 128 with window 2048 (Muse Glimmer 1.5's drafter at tp 1 and tp 2), the
// column-group boundary (8 and 9 columns) and a small window. The last case checks that the wrapper
// rejects the geometry outside the domain. `--case N` runs case N alone; without arguments every
// case runs.
#include "ninfer/ops/glimmer_draft.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <stdexcept>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int D = 128;
// The criterion of the DSpark drafter's sliding block attention (tests/ops/test_dflash2_draft.cpp),
// the same arithmetic.
constexpr PointwiseCriterion kAttention{2e-3, 1.0 / 128.0};

struct Case {
    int nq, kv, B, P, window, capacity;
    std::uint32_t seed;
};

constexpr Case kCases[] = {
    {32, 8, 16, 0, 2048, 2048, 31},
    {32, 8, 16, 700, 2048, 2048, 32},
    {32, 8, 16, 2040, 2048, 2048, 33}, // the window starts inside the block
    {16, 4, 16, 2048, 2048, 2048, 34},
    {16, 4, 16, 13000, 2048, 2063, 35}, // ring wrapped, capacity past the window
    {16, 4, 9, 3000, 2048, 2048, 36},   // a second column group of one column
    {16, 4, 8, 500, 2048, 2048, 37},    // one column group
    {8, 2, 16, 100, 64, 64, 38},
};

std::vector<float> values(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

std::string label(const Case& c) {
    return "glimmer_sliding_block_attention " + std::to_string(c.nq) + "/" + std::to_string(c.kv) +
           " B=" + std::to_string(c.B) + " P=" + std::to_string(c.P) +
           " window=" + std::to_string(c.window) + " cap=" + std::to_string(c.capacity);
}

// The query of block column b at P + b sees the cached positions p with P + b - p < window and
// every block key.
int run(const Case& c) {
    const int rows          = (c.nq + 2 * c.kv) * D;
    auto qkv                = values(std::size_t(rows) * c.B, c.seed, -1, 1);
    const std::size_t plane = std::size_t(D) * c.kv * c.capacity;
    auto kc = values(plane, c.seed + 1, -1, 1), vc = values(plane, c.seed + 2, -1, 1);
    auto dq = to_device_bf16(qkv), dk = to_device_bf16(kc), dv = to_device_bf16(vc);
    auto df = to_device_i32({c.P});
    DeviceBuffer out(std::size_t(c.nq) * D * c.B * 2);
    WorkspaceArena work(ops::glimmer_sliding_block_attention_workspace_bytes(c.nq, c.B) + 4096);
    Tensor tq(dq.p, DType::BF16, {rows, c.B}), tf(df.p, DType::I32, {1}),
        to(out.p, DType::BF16, {c.nq * D, c.B});
    ops::DraftKVCacheView cache{Tensor(dk.p, DType::BF16, {D, c.kv, c.capacity}),
                                Tensor(dv.p, DType::BF16, {D, c.kv, c.capacity}), c.capacity};
    const float scale = 1.0F / std::sqrt(float(D));
    ops::glimmer_sliding_block_attention(tq, c.nq, c.kv, cache, tf, c.window, scale, work, to,
                                         nullptr);
    cuda_synchronize();
    std::vector<double> ref(std::size_t(c.nq) * D * c.B);
    const int G = c.nq / c.kv;
    for (int b = 0; b < c.B; ++b) {
        const int lo = std::max(0, c.P + b - c.window + 1);
        for (int h = 0; h < c.nq; ++h) {
            const int g    = h / G;
            const float* q = &qkv[std::size_t(b) * rows + std::size_t(h) * D];
            std::vector<double> score;
            std::vector<const float*> vals;
            const auto key = [&](const float* k, const float* v) {
                double dot = 0;
                for (int d = 0; d < D; ++d) dot += double(q[d]) * k[d];
                score.push_back(dot * scale);
                vals.push_back(v);
            };
            for (int p = lo; p < c.P; ++p) {
                const std::size_t o = (std::size_t(p % c.capacity) * c.kv + g) * D;
                key(&kc[o], &vc[o]);
            }
            for (int j = 0; j < c.B; ++j) {
                const std::size_t col = std::size_t(j) * rows;
                key(&qkv[col + std::size_t(c.nq + g) * D],
                    &qkv[col + std::size_t(c.nq + c.kv + g) * D]);
            }
            const double m = *std::max_element(score.begin(), score.end());
            double sum     = 0;
            for (auto& s : score) sum += s = std::exp(s - m);
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (std::size_t j = 0; j < score.size(); ++j) acc += score[j] * vals[j][d];
                ref[(std::size_t(b) * c.nq + h) * D + d] = acc / sum;
            }
        }
    }
    return verify_pointwise(label(c), from_device_bf16(out, ref.size()), ref, kAttention);
}

int run_reported(std::size_t index) {
    const Case& c = kCases[index];
    int failures  = 0;
    try {
        failures = run(c);
    } catch (const std::exception& error) {
        std::cout << "  " << error.what() << '\n';
        failures = 1;
    }
    std::cout << (failures ? "FAIL " : "OK ") << "case " << index << ": " << label(c) << '\n';
    return failures;
}

// The Op is registered for four query heads per KV head and at most 16 columns.
int run_rejects() {
    int failures = 0;
    for (const Case& c :
         {Case{16, 8, 16, 100, 2048, 2048, 0}, Case{16, 4, 17, 100, 2048, 2048, 0}}) {
        bool rejected = false;
        try {
            run(c);
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) {
            std::cout << "  accepted " << label(c) << '\n';
            ++failures;
        }
    }
    std::cout << (failures ? "FAIL " : "OK ") << "case " << std::size(kCases)
              << ": geometry outside the domain rejected\n";
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    constexpr std::size_t kCount = std::size(kCases) + 1;
    std::size_t only             = kCount;
    if (argc == 3 && std::string_view(argv[1]) == "--case") {
        only = std::size_t(std::strtoul(argv[2], nullptr, 10));
        if (only >= kCount) {
            std::cerr << "glimmer_draft: --case takes 0.." << kCount - 1 << '\n';
            return 2;
        }
    } else if (argc != 1) {
        std::cerr << "usage: " << argv[0] << " [--case N]\n";
        return 2;
    }
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (std::size_t i = 0; i < kCount; ++i) {
        if (only != kCount && only != i) { continue; }
        failures += i < std::size(kCases) ? run_reported(i) : run_rejects();
    }
    std::cout << (failures ? "FAIL" : "OK") << " glimmer_draft\n";
    return failures ? 1 : 0;
}
