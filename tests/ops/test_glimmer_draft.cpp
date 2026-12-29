// FP64 oracle of the wide-block sliding attention (ninfer/ops/glimmer_draft.h): 16 columns at 32/8
// and 16/4 heads of 128 with window 2048 (Muse Glimmer 1.5's drafter at tp 1 and tp 2), the blocks
// of its rounds (7 and 15 columns), blocks that fill the queries of every warp (8 columns) or not
// (9) and a small window. The `sought` cases aim every query at one key, until each key of the
// window and of the block has been some query's: one that the kernel loses, at an end of a chunk
// say, is then the whole answer of a query. Then the Ops of
// several rows, bit by bit: a row of the attention has the bits of a call of its own over its
// sequence's cache; the gathered columns are the sequences'; the stored context is
// context_kv_store's, one call per sequence, and nothing else changes. The last case checks that
// the wrappers reject what is outside the domain. `--case N` runs case N alone; without arguments
// every case runs.
#include "ninfer/ops/glimmer_draft.h"

#include "core/device.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
// The criterion of the DSpark drafter's sliding block attention (tests/ops/test_dflash2_draft.cpp).
// Here the softmax weights also enter the sums rounded to BF16.
constexpr PointwiseCriterion kAttention{2e-3, 1.0 / 128.0};

struct Case {
    int nq, kv, B, P, window, capacity;
    std::uint32_t seed;
    bool sought = false;
};

constexpr Case kCases[] = {
    {32, 8, 16, 0, 2048, 2048, 31},
    {32, 8, 16, 700, 2048, 2048, 32},
    {32, 8, 16, 2040, 2048, 2048, 33}, // the window starts inside the block
    {16, 4, 16, 2048, 2048, 2048, 34},
    {16, 4, 16, 13000, 2048, 2063, 35}, // ring wrapped, capacity past the window
    {16, 4, 9, 3000, 2048, 2048, 36},   // one column in the last warps
    {16, 4, 8, 500, 2048, 2048, 37},    // every warp full
    {8, 2, 16, 100, 64, 64, 38},
    {16, 4, 7, 2500, 2048, 2048, 39},
    {32, 8, 15, 2500, 2048, 2048, 40},
    {16, 4, 7, 5000, 2048, 2063, 41, true},
    {16, 4, 15, 5000, 2048, 2063, 42, true},
    {32, 8, 16, 2040, 2048, 2048, 43, true},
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
           " window=" + std::to_string(c.window) + " cap=" + std::to_string(c.capacity) +
           (c.sought ? ", one key per query" : "");
}

// The Op's answers to the queries of `qkv` (Q, K and V rows of the block's columns) over the cache
// (kc, vc), and the oracle's, after those already in `got` and `ref`. The query of block column b
// at P + b sees the cached positions p with P + b - p < window and every block key.
void attend(const Case& c, const std::vector<float>& qkv, const std::vector<float>& kc,
            const std::vector<float>& vc, std::vector<double>& got, std::vector<double>& ref) {
    const int rows = (c.nq + 2 * c.kv) * D;
    auto dq = to_device_bf16(qkv), dk = to_device_bf16(kc), dv = to_device_bf16(vc);
    auto df = to_device_i32({c.P});
    DeviceBuffer out(std::size_t(c.nq) * D * c.B * 2);
    WorkspaceArena work(ops::glimmer_sliding_block_attention_workspace_bytes(c.nq, c.B) + 4096);
    Tensor tq(dq.p, DType::BF16, {rows, c.B}), tf(df.p, DType::I32, {1}),
        to(out.p, DType::BF16, {c.nq * D, c.B});
    ops::DraftKVCacheView cache{Tensor(dk.p, DType::BF16, {D, c.kv, c.capacity}),
                                Tensor(dv.p, DType::BF16, {D, c.kv, c.capacity}), c.capacity};
    const float scale = 1.0F / std::sqrt(float(D));
    ops::glimmer_sliding_block_attention(tq, c.nq, c.kv, cache, nullptr, tf, c.window, scale, work,
                                         to, nullptr);
    cuda_synchronize();
    const auto answers = from_device_bf16(out, std::size_t(c.nq) * D * c.B);
    got.insert(got.end(), answers.begin(), answers.end());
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
                ref.push_back(acc / sum);
            }
        }
    }
}

int run(const Case& c) {
    const int rows          = (c.nq + 2 * c.kv) * D;
    auto qkv                = values(std::size_t(rows) * c.B, c.seed, -1, 1);
    const std::size_t plane = std::size_t(D) * c.kv * c.capacity;
    const auto kc = values(plane, c.seed + 1, -1, 1), vc = values(plane, c.seed + 2, -1, 1);
    std::vector<double> got, ref;
    if (!c.sought) {
        attend(c, qkv, kc, vc, got, ref);
        return verify_pointwise(label(c), got, ref, kAttention);
    }
    // Query i of a call has key i of its KV head, enlarged: that key's score stands 20 above the
    // others'. The next call goes on from there, over the keys that the first column sees and the
    // block's; a column whose key has left its window answers with the others.
    const int oldest = std::max(0, c.P - c.window + 1), keys = c.P - oldest + c.B;
    const int queries = c.nq * c.B;
    for (int first = 0; first < keys; first += queries) {
        for (int i = 0; i < queries; ++i) {
            const int h = i % c.nq, g = h * c.kv / c.nq, p = oldest + (first + i) % keys;
            const float* k = p < c.P
                                 ? &kc[(std::size_t(p % c.capacity) * c.kv + g) * D]
                                 : &qkv[std::size_t(p - c.P) * rows + std::size_t(c.nq + g) * D];
            float* q       = &qkv[std::size_t(i / c.nq) * rows + std::size_t(h) * D];
            for (int d = 0; d < D; ++d) q[d] = 6.0F * k[d];
        }
        round_to_bf16(qkv);
        attend(c, qkv, kc, vc, got, ref);
    }
    return verify_pointwise(label(c), got, ref, kAttention);
}

// The BF16 words of a buffer.
std::vector<std::uint16_t> words(const DeviceBuffer& buffer, std::size_t count) {
    std::vector<std::uint16_t> out(count);
    CUDA_CHECK(cudaMemcpy(out.data(), buffer.p, count * 2, cudaMemcpyDeviceToHost));
    return out;
}

int same_words(const std::string& what, const std::vector<std::uint16_t>& got,
               const std::vector<std::uint16_t>& expected) {
    const auto found = std::mismatch(got.begin(), got.end(), expected.begin(), expected.end());
    if (found.first == got.end() && found.second == expected.end()) { return 0; }
    std::cout << "  " << what << ": differs from word " << found.first - got.begin() << " of "
              << expected.size() << '\n';
    return 1;
}

constexpr int kSequences = 5;

// Rows of one shape over the caches of kSequences sequences, in an order that is not theirs.
struct Rows {
    int block;
    std::vector<int> lanes, frontiers;
};

const std::vector<Rows>& row_cases() {
    static const std::vector<Rows> cases{
        {8, {3, 1}, {2500, 700}},              // 2 rows of 7 drafts, one ring wrapped
        {5, {4, 0, 2}, {90, 5000, 2048}},      // 3 rows of 4
        {4, {2, 3, 0, 4}, {1, 2047, 9000, 0}}, // 4 rows of 3
        {16, {1}, {3000}},                     // one row of another sequence
        {9, {0, 4}, {2100, 40}},               // one column in a row's last warps
    };
    return cases;
}

int run_rows_attention() {
    constexpr int nq = 16, kv = 4, window = 2048, rows = (nq + 2 * kv) * D;
    const float scale       = 1.0F / std::sqrt(float(D));
    const std::size_t plane = std::size_t(D) * kv * window * kSequences;
    auto dk                 = to_device_bf16(values(plane, 51, -1, 1)),
         dv                 = to_device_bf16(values(plane, 52, -1, 1));
    const Tensor k(dk.p, DType::BF16, {D, kv, window, kSequences}),
        v(dv.p, DType::BF16, {D, kv, window, kSequences});
    int failures = 0;
    for (const Rows& c : row_cases()) {
        const int B = int(c.lanes.size()), W = c.block;
        auto dq = to_device_bf16(values(std::size_t(rows) * W * B, 53, -1, 1));
        auto dl = to_device_i32(c.lanes), df = to_device_i32(c.frontiers);
        const std::size_t row_words = std::size_t(nq) * D * W;
        DeviceBuffer together(row_words * B * 2), alone(row_words * B * 2);
        WorkspaceArena work(ops::glimmer_sliding_block_attention_workspace_bytes(nq, W, B) + 4096);
        const Tensor tq(dq.p, DType::BF16, {rows, W, B}), tl(dl.p, DType::I32, {B}),
            tf(df.p, DType::I32, {B});
        Tensor out(together.p, DType::BF16, {nq * D, W, B});
        ops::glimmer_sliding_block_attention(tq, nq, kv, {k, v, window}, &tl, tf, window, scale,
                                             work, out, nullptr);
        for (int b = 0; b < B; ++b) {
            const ops::DraftKVCacheView own{k.slice(3, c.lanes[b], 1), v.slice(3, c.lanes[b], 1),
                                            window};
            Tensor row(static_cast<std::byte*>(alone.p) + row_words * std::size_t(b) * 2,
                       DType::BF16, {nq * D, W});
            ops::glimmer_sliding_block_attention(tq.slice(2, b, 1), nq, kv, own, nullptr,
                                                 tf.slice(0, b, 1), window, scale, work, row,
                                                 nullptr);
        }
        cuda_synchronize();
        failures +=
            same_words("attention of " + std::to_string(B) + " rows of " + std::to_string(W),
                       words(together, row_words * B), words(alone, row_words * B));
    }
    return failures;
}

int run_gather() {
    constexpr int F = 5 * 48, columns = 11;
    const std::vector<float> stored = values(std::size_t(F) * columns * kSequences, 61, -4, 4);
    auto ds                         = to_device_bf16(stored);
    int failures                    = 0;
    for (const Rows& c : row_cases()) {
        const int B = int(c.lanes.size()), W = std::min(c.block, columns);
        std::vector<int> counts;
        for (int b = 0; b < B; ++b) { counts.push_back((W + b * 3) % (W + 1)); }
        std::vector<float> expected(std::size_t(F) * W * B, 0.0F);
        for (int b = 0; b < B; ++b) {
            const auto from = stored.begin() + std::ptrdiff_t(F) * columns * c.lanes[b];
            std::copy(from, from + std::ptrdiff_t(F) * counts[b],
                      expected.begin() + std::ptrdiff_t(F) * W * b);
        }
        auto dl = to_device_i32(c.lanes), dn = to_device_i32(counts), de = to_device_bf16(expected);
        DeviceBuffer got(expected.size() * 2);
        got.fill(0x5A);
        Tensor out(got.p, DType::BF16, {F, W, B});
        ops::glimmer_gather_columns(Tensor(ds.p, DType::BF16, {F, columns, kSequences}),
                                    Tensor(dl.p, DType::I32, {B}), Tensor(dn.p, DType::I32, {B}),
                                    out, nullptr);
        cuda_synchronize();
        failures += same_words("gather of " + std::to_string(B) + " rows",
                               words(got, expected.size()), words(de, expected.size()));
    }
    return failures;
}

int run_store() {
    constexpr int kv = 4, window = 128, layers = 3, raw_rows = 2 * kv * D;
    constexpr float theta = 5.0e6F, eps = 1.0e-5F;
    const std::size_t plane         = std::size_t(D) * kv * window * kSequences;
    const std::vector<float> before = values(plane, 71, -1, 1);
    int failures                    = 0;
    for (const Rows& c : row_cases()) {
        const int B = int(c.lanes.size()), W = c.block;
        std::vector<int> counts, positions;
        for (int b = 0; b < B; ++b) {
            counts.push_back((W + b * 5) % (W + 1));
            for (int j = 0; j < W; ++j) { positions.push_back(c.frontiers[b] + j); }
        }
        auto dl = to_device_i32(c.lanes), dn = to_device_i32(counts), dp = to_device_i32(positions);
        const Tensor tl(dl.p, DType::I32, {B}), tn(dn.p, DType::I32, {B}),
            tp(dp.p, DType::I32, {W * B});
        std::vector<DeviceBuffer> memory;
        std::array<Tensor, 8> raw, norm, prepared;
        std::array<const Tensor*, 8> raw_views{}, norm_views{}, prepared_views{};
        std::array<ops::DraftKVCacheView, 8> together{}, alone{};
        const auto cache = [&] {
            memory.push_back(to_device_bf16(before));
            const Tensor k(memory.back().p, DType::BF16, {D, kv, window, kSequences});
            memory.push_back(to_device_bf16(before));
            return ops::DraftKVCacheView{
                k, Tensor(memory.back().p, DType::BF16, {D, kv, window, kSequences}), window};
        };
        for (int l = 0; l < layers; ++l) {
            const auto i   = std::size_t(l);
            const auto one = values(std::size_t(raw_rows) * W * B, 72U + unsigned(l), -2, 2);
            memory.push_back(to_device_bf16(one));
            raw[i] = Tensor(memory.back().p, DType::BF16, {raw_rows, W * B});
            memory.push_back(to_device_bf16(one));
            prepared[i] = Tensor(memory.back().p, DType::BF16, {raw_rows, W * B});
            memory.push_back(to_device_bf16(values(D, 82U + unsigned(l), 0.5F, 1.5F)));
            norm[i] = Tensor(memory.back().p, DType::BF16, {D});
            ops::head_rmsnorm_rope(prepared[i], 0, kv, norm[i], norm[i], tp, theta, eps, nullptr);
            raw_views[i]      = &raw[i];
            norm_views[i]     = &norm[i];
            prepared_views[i] = &prepared[i];
            together[i]       = cache();
            alone[i]          = cache();
        }
        ops::glimmer_context_store(prepared_views, together, layers, tp, tl, tn, nullptr);
        for (int b = 0; b < B; ++b) {
            std::array<Tensor, 8> row;
            std::array<const Tensor*, 8> row_views{};
            std::array<ops::DraftKVCacheView, 8> own{};
            for (std::size_t i = 0; i < std::size_t(layers); ++i) {
                row[i]       = raw[i].slice(1, b * W, W);
                row_views[i] = &row[i];
                own[i] = {alone[i].k.slice(3, c.lanes[b], 1), alone[i].v.slice(3, c.lanes[b], 1),
                          window};
            }
            ops::context_kv_store(row_views, norm_views, own, layers, tp.slice(0, b * W, W),
                                  tn.slice(0, b, 1), theta, eps, nullptr);
        }
        cuda_synchronize();
        const auto stored = [&](const Tensor& t) {
            std::vector<std::uint16_t> out(plane);
            CUDA_CHECK(cudaMemcpy(out.data(), t.data, plane * 2, cudaMemcpyDeviceToHost));
            return out;
        };
        for (std::size_t i = 0; i < std::size_t(layers); ++i) {
            const std::string what =
                "store of " + std::to_string(B) + " rows, layer " + std::to_string(i);
            failures += same_words(what + ", K", stored(together[i].k), stored(alone[i].k));
            failures += same_words(what + ", V", stored(together[i].v), stored(alone[i].v));
        }
    }
    return failures;
}

struct RowsCase {
    const char* name;
    int (*run)();
};

constexpr RowsCase kRowsCases[] = {
    {"attention of several rows, each as alone", run_rows_attention},
    {"glimmer_gather_columns", run_gather},
    {"glimmer_context_store as context_kv_store", run_store},
};

int report(std::size_t index, const std::string& name, int (*body)()) {
    int failures = 0;
    try {
        failures = body();
    } catch (const std::exception& error) {
        std::cout << "  " << error.what() << '\n';
        failures = 1;
    }
    std::cout << (failures ? "FAIL " : "OK ") << "case " << index << ": " << name << '\n';
    return failures;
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
    // Several rows without their lanes.
    bool rejected = false;
    try {
        constexpr int kv = 4, nq = 16, rows = (nq + 2 * kv) * D;
        DeviceBuffer memory(std::size_t(rows) * 8 * 2 * 2);
        const Tensor k(memory.p, DType::BF16, {D, kv, 8});
        const Tensor frontiers(memory.p, DType::I32, {2});
        Tensor out(memory.p, DType::BF16, {nq * D, 4, 2});
        WorkspaceArena work(ops::glimmer_sliding_block_attention_workspace_bytes(nq, 4, 2) + 4096);
        ops::glimmer_sliding_block_attention(Tensor(memory.p, DType::BF16, {rows, 4, 2}), nq, kv,
                                             {k, k, 8}, nullptr, frontiers, 8, 1.0F, work, out,
                                             nullptr);
    } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) {
        std::cout << "  accepted several rows without lanes\n";
        ++failures;
    }
    std::cout << (failures ? "FAIL " : "OK ") << "case "
              << std::size(kCases) + std::size(kRowsCases)
              << ": calls outside the domain rejected\n";
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    constexpr std::size_t kRows  = std::size(kCases);
    constexpr std::size_t kCount = kRows + std::size(kRowsCases) + 1;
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
        failures += i < kRows ? run_reported(i)
                    : i + 1U < kCount
                        ? report(i, kRowsCases[i - kRows].name, kRowsCases[i - kRows].run)
                        : run_rejects();
    }
    std::cout << (failures ? "FAIL" : "OK") << " glimmer_draft\n";
    return failures ? 1 : 0;
}
