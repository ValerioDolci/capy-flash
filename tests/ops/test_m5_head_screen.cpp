// The Mistral 5 output head over split BF16 planes (ninfer/ops/m5_head.h) against its chain of
// operations on the host, bit for bit, and its exact screen (ninfer/ops/m5_head_screen.h) against
// the whole head: the scored rows, the leading ones of every column, the peer exchange and the
// `every` word, on inputs made to break a bound. The greedy choice (greedy_argmax_f32) over the
// scored rows.
#include "core/device.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/m5_head_screen.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::size_t kSampled = ops::kHeadScreenSampled;
constexpr std::int32_t kGap    = 512; // out's stride past the rows

std::uint16_t bf16(float f) {
    if (std::isnan(f)) { return 0x7FC0; }
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t rest = u & 0xFFFFU;
    std::uint32_t h          = u >> 16;
    h += (rest > 0x8000U || (rest == 0x8000U && (h & 1U) != 0U)) ? 1U : 0U;
    return static_cast<std::uint16_t>(h);
}

float value(std::uint16_t h) {
    const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// The head's chain: lane l takes 8 weights every 256, one FMA each; then the lanes in pairs.
float chain(const std::uint16_t* w, const std::uint16_t* x, int k) {
    std::array<float, 32> lanes{};
    for (int first = 0; first < k; first += 8) {
        float& sum = lanes[static_cast<std::size_t>(first / 8 % 32)];
        for (int j = first; j < first + 8; ++j) { sum = std::fma(value(w[j]), value(x[j]), sum); }
    }
    for (std::size_t offset = 16; offset > 0; offset /= 2) {
        for (std::size_t l = 0; l < offset; ++l) { lanes[l] += lanes[l + offset]; }
    }
    return lanes[0];
}

// The sampler's order: finite BF16 values descending, then the lower row.
std::vector<int> leading(const float* column, int rows) {
    std::vector<std::pair<float, int>> order;
    for (int v = 0; v < rows; ++v) {
        const float rounded = value(bf16(column[v]));
        if (std::isfinite(rounded)) { order.emplace_back(-rounded, v); }
    }
    const std::size_t n = std::min(order.size(), kSampled);
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(n), order.end());
    std::vector<int> out;
    for (std::size_t i = 0; i < n; ++i) { out.push_back(order[i].second); }
    return out;
}

// The greedy choice: the largest finite FP32 value, the lowest row among equals.
int argmax(const float* column, int rows) {
    int best = -1;
    for (int v = 0; v < rows; ++v) {
        if (std::isfinite(column[v]) && (best < 0 || column[v] > column[best])) { best = v; }
    }
    return best;
}

void* device(std::size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    return p;
}

int failures = 0;

void check(bool ok, const std::string& where, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s: %s\n", where.c_str(), what);
        ++failures;
    }
}

struct Case {
    std::string name;
    int rows = 0, k = 0;
    std::vector<std::uint16_t> w, x; // [rows][k], [columns][k]

    std::uint16_t* row(int v) { return w.data() + static_cast<std::size_t>(v) * k; }

    std::uint16_t* column(int c) { return x.data() + static_cast<std::size_t>(c) * k; }
};

Case drawn(std::string name, int rows, int k, int columns, unsigned seed) {
    Case c{std::move(name), rows, k, {}, {}};
    c.w.resize(static_cast<std::size_t>(rows) * k);
    c.x.resize(static_cast<std::size_t>(columns) * k);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    for (auto& w : c.w) { w = bf16(normal(rng) * 0.02F); }
    for (auto& v : c.x) { v = bf16(normal(rng)); }
    return c;
}

// Trained-looking rows, some of them aligned with every column so that the leaders are clear and
// close together, plus the rows and columns that a head can hold.
Case usual(int rows, int k, int columns) {
    Case c = drawn("usual", rows, k, columns, 7);
    for (int i = 0; i < 40; ++i) {
        const int v = 200 + i * (rows - 300) / 40;
        for (int j = 0; j < k; ++j) {
            float along = 0;
            for (int t = 0; t < columns; ++t) { along += value(c.column(t)[j]); }
            auto& w = c.row(v)[j];
            w       = bf16(value(w) + 0.004F * along);
        }
    }
    c.column(0)[5] = bf16(60.0F);
    // A copy of a leader (equal logits: the lower row first), a zero row, listed words.
    std::copy_n(c.row(200), k, c.row(901));
    std::fill_n(c.row(33), k, std::uint16_t{0});
    for (int v = 0; v < rows; v += 5) {
        c.row(v)[(v * 37) % k]      = 0x0001;
        c.row(v)[(v * 53 + 11) % k] = bf16(1e-12F);
        c.row(v)[(v * 71 + 29) % k] = 0x8000;
    }
    return c;
}

// Rows that differ in their last bits only: thousands of logits inside one BF16 step.
Case near_equal(int rows, int k, int columns) {
    Case c = drawn("near equal", rows, k, columns, 11);
    std::mt19937 rng(12);
    for (int v = 1; v < rows; ++v) {
        std::copy_n(c.row(0), k, c.row(v));
        for (int i = 0; i < 3; ++i) { c.row(v)[rng() % static_cast<unsigned>(k)] ^= 1U; }
    }
    return c;
}

// One row many times: every logit ties, and no row may be left out.
Case tied(int rows, int k, int columns) {
    Case c = drawn("tied", rows, k, columns, 14);
    for (int v = 1; v < rows; ++v) { std::copy_n(c.row(0), k, c.row(v)); }
    return c;
}

// Row norms over 12 orders of magnitude, and columns that a few huge values dominate.
Case unbalanced(int rows, int k, int columns) {
    Case c = drawn("unbalanced", rows, k, columns, 13);
    for (int v = 0; v < rows; ++v) {
        const float by = std::ldexp(1.0F, (v * 7) % 40 - 30);
        for (int j = 0; j < k; ++j) { c.row(v)[j] = bf16(value(c.row(v)[j]) * by); }
    }
    for (int t = 0; t < columns; ++t) {
        for (int i = 0; i <= t % 5; ++i) {
            c.column(t)[(t * 101 + i * 613) % k] = bf16(i % 2 == 0 ? 4000.0F : -2500.0F);
        }
    }
    return c;
}

// Every weight at the end of its high plane's step, on the side its column's sign pushes the logit
// to, and columns of +-1: in the rows of a column the bound is the logit itself plus its rounding
// margin.
Case tight(int rows, int k, int columns) {
    Case c = drawn("tight", rows, k, columns, 17);
    std::mt19937 rng(18);
    for (auto& v : c.x) { v = (v & 0x8000U) | bf16(1.0F); }
    for (int v = 0; v < rows; ++v) {
        const std::uint16_t* x = c.column(v % columns);
        for (int j = 0; j < k; ++j) {
            const unsigned upper = rng() % 32U == 0U ? rng() % 8U : 3U;
            c.row(v)[j] =
                static_cast<std::uint16_t>((x[j] & 0x8000U) | 119U << 7 | upper << 4 | 0xFU);
        }
    }
    return c;
}

// As `tight` with columns of one sign pattern, and 30 leaders a hundredth apart: the bound of each
// is below the logit of the one before.
Case ranked(int rows, int k, int columns) {
    Case c = tight(rows, k, columns);
    c.name = "ranked";
    for (int t = 1; t < columns; ++t) { std::copy_n(c.column(0), k, c.column(t)); }
    for (int v = 0; v < rows; ++v) {
        const int rank = (v * 13) % rows; // 0: the largest logit
        for (int j = 0; j < k; ++j) {
            const unsigned upper = j < 100 * (30 - rank) ? 7U : 3U;
            c.row(v)[j] = static_cast<std::uint16_t>((c.column(0)[j] & 0x8000U) | 119U << 7 |
                                                     upper << 4 | 0xFU);
        }
    }
    return c;
}

// Weights that are their own estimates: the bound is another order of the logit's own sum, and only
// its rounding margin keeps the leaders.
Case estimates(int rows, int k, int columns) {
    Case c = drawn("estimates", rows, k, columns, 29);
    std::mt19937 rng(30);
    for (auto& w : c.w) {
        const unsigned bits = rng();
        w = static_cast<std::uint16_t>((bits & 0x8000U) | (112U + bits % 8U) << 7 |
                                       (bits >> 4 & 0x70U) | 8U);
    }
    return c;
}

// Values that are no numbers, in rows and in columns, a row whose largest weight leaves every other
// one outside its exponent window, and columns of zeros and of tiny values.
Case unusual(int rows, int k, int columns) {
    Case c        = drawn("unusual", rows, k, columns, 19);
    c.row(17)[3]  = 0x7FC1;
    c.row(500)[9] = 0x7F80;
    c.row(501)[9] = 0xFF80;
    c.row(502)[0] = bf16(1e30F);
    if (columns > 1) { std::fill_n(c.column(1), k, std::uint16_t{0}); }
    if (columns > 2) {
        for (int j = 0; j < k; ++j) { c.column(2)[j] = bf16(value(c.column(2)[j]) * 1e-30F); }
    }
    if (columns > 3) { c.column(3)[7] = 0x7FC0; }
    if (columns > 4) { c.column(4)[7] = 0x7F80; }
    return c;
}

void run(Case c, const std::vector<int>& widths, cudaStream_t stream) {
    const std::size_t bytes = c.w.size() * 2;
    Weight weight{};
    weight.qtype   = QType::BF16;
    weight.layout  = QuantLayout::Contiguous;
    weight.payload = weight.qdata = device(bytes);
    weight.payload_bytes          = bytes;
    weight.ndim                   = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = c.rows;
    weight.k = weight.shape[1] = weight.padded_shape[1] = c.k;
    CUDA_CHECK(
        cudaMemcpy(const_cast<void*>(weight.payload), c.w.data(), bytes, cudaMemcpyHostToDevice));
    auto* records = static_cast<ops::SplitBf16Row*>(
        device(static_cast<std::size_t>(c.rows) * sizeof(ops::SplitBf16Row)));
    const std::int64_t listed    = ops::split_bf16_measure(weight, records);
    void* const planes           = device(ops::split_bf16_bytes(c.rows, c.k, listed));
    const ops::SplitBf16 split   = ops::split_bf16_pack(weight, records, planes);
    void* const storage          = device(ops::head_screen_bytes(c.rows));
    const ops::HeadScreen screen = ops::head_screen_build(split, storage);
    void* const dx               = device(c.x.size() * 2);
    CUDA_CHECK(cudaMemcpy(dx, c.x.data(), c.x.size() * 2, cudaMemcpyHostToDevice));

    const int most           = *std::max_element(widths.begin(), widths.end());
    const std::size_t stride = static_cast<std::size_t>(c.rows) + kGap;
    std::vector<float> whole(static_cast<std::size_t>(c.rows) * most);
    for (int t = 0; t < most; ++t) {
        for (int v = 0; v < c.rows; ++v) {
            whole[static_cast<std::size_t>(t) * c.rows + v] = chain(c.row(v), c.column(t), c.k);
        }
    }
    void* pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pinned, 256 + ops::head_screen_exchange_bytes(c.rows, most),
                             cudaHostAllocMapped | cudaHostAllocPortable));
    auto* every          = static_cast<std::int32_t*>(pinned);
    void* const exchange = static_cast<std::byte*>(pinned) + 256;
    auto* chosen         = static_cast<std::int32_t*>(device(static_cast<std::size_t>(most) * 4));
    auto* kept           = static_cast<float*>(device(stride * most * 4));
    auto* merged         = static_cast<float*>(device(stride * most * 4));
    void* workspace      = device(ops::head_screen_workspace_bytes(c.rows, most));
    const auto read      = [&](const float* from, std::size_t count) {
        std::vector<float> to(count);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(to.data(), from, count * 4, cudaMemcpyDeviceToHost));
        return to;
    };
    // NaN logits agree whatever their payload.
    const auto same = [](float a, float b) {
        return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b));
    };

    for (const int T : widths) {
        const std::string at = c.name + " K=" + std::to_string(c.k) + " T=" + std::to_string(T);
        const Tensor x(dx, DType::BF16, {c.k, T});
        Tensor logits(kept, DType::FP32, {c.rows, T});
        ops::head_f32(split, x, logits, stream);
        const std::size_t n        = static_cast<std::size_t>(c.rows) * T;
        const std::vector<float> f = read(kept, n);
        for (std::size_t i = 0; i < n; ++i) {
            if (same(f[i], whole[i])) { continue; }
            check(false, at + " row " + std::to_string(i % c.rows), "the whole head's bits");
            break;
        }

        for (const int mode : {0, 1, 2}) { // the argmax, the sampler's rows, every row
            *every             = mode == 2 ? 1 : 0;
            const auto leaders = mode == 0 ? ops::HeadLeading::Argmax : ops::HeadLeading::Sampled;
            const std::string call = at + (mode == 0   ? " argmax"
                                           : mode == 1 ? " sampled"
                                                       : " every");
            const Tensor selected(kept, DType::FP32, {c.rows, T});
            ops::head_f32_screened(screen, x, leaders, kept, c.rows, workspace, every, stream);
            ops::head_screen_publish(selected, workspace, exchange, stream);
            ops::head_screen_clear(merged, static_cast<std::int64_t>(stride), c.rows, T, stream);
            ops::head_screen_merge(exchange, merged, static_cast<std::int64_t>(stride), c.rows, T,
                                   stream);
            // A column without a finite logit keeps its -1.
            std::vector<std::int32_t> greedy(static_cast<std::size_t>(T), -1);
            CUDA_CHECK(cudaMemcpyAsync(chosen, greedy.data(), greedy.size() * 4,
                                       cudaMemcpyHostToDevice, stream));
            Tensor choice(chosen, DType::I32, {T});
            ops::greedy_argmax_f32(selected, nullptr, c.rows, choice, stream);
            const std::vector<float> s = read(kept, n), m = read(merged, stride * T);
            CUDA_CHECK(
                cudaMemcpy(greedy.data(), chosen, greedy.size() * 4, cudaMemcpyDeviceToHost));
            std::size_t scored = 0;
            bool bits = true, exchanged = true;
            for (int v = 0; v < c.rows; ++v) {
                bool in = mode == 2;
                for (int t = 0; t < T; ++t) {
                    in |= s[static_cast<std::size_t>(t) * c.rows + v] != -INFINITY;
                }
                scored += in ? 1U : 0U;
                for (int t = 0; t < T; ++t) {
                    const std::size_t i = static_cast<std::size_t>(t) * c.rows + v;
                    bits &= !in || same(s[i], whole[i]);
                    exchanged &= same(m[static_cast<std::size_t>(t) * stride + v], s[i]);
                }
            }
            check(bits, call, "a scored row's bits");
            check(exchanged, call, "the exchange");
            if (c.name == "usual" && mode < 2) {
                check(scored < static_cast<std::size_t>(c.rows) / 2, call, "nothing left out");
            }
            for (int t = 0; t < T; ++t) {
                const float* got  = &s[static_cast<std::size_t>(t) * c.rows];
                const float* want = &whole[static_cast<std::size_t>(t) * c.rows];
                check(argmax(got, c.rows) == argmax(want, c.rows), call, "the argmax");
                check(greedy[static_cast<std::size_t>(t)] == argmax(want, c.rows), call,
                      "the greedy choice");
                if (mode == 0) { continue; }
                check(leading(got, c.rows) == leading(want, c.rows), call, "the leading 20");
            }
            std::printf("%s: %zu of %d rows\n", call.c_str(), scored, c.rows);
        }
    }
    CUDA_CHECK(cudaFreeHost(pinned));
    for (void* p : {const_cast<void*>(weight.payload), static_cast<void*>(records), planes, storage,
                    dx, static_cast<void*>(chosen), static_cast<void*>(kept),
                    static_cast<void*>(merged), workspace}) {
        CUDA_CHECK(cudaFree(p));
    }
}

} // namespace

int main() {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    // More rows than the peer list holds: with `every`, or when all of them reach the cut, the
    // exchange passes them whole.
    run(usual(ops::kHeadScreenListRows + 512, 3072, 4), {1, 4}, stream);
    run(tied(ops::kHeadScreenListRows + 512, 3072, 4), {1, 4}, stream);
    run(usual(4096, 3072, 32), {1, 2, 3, 5, 6, 8, 9, 16, 32}, stream);
    run(near_equal(4096, 3072, 4), {1, 4}, stream);
    run(unbalanced(4096, 3072, 12), {1, 3, 12}, stream);
    run(tight(4096, 3072, 8), {1, 4, 8}, stream);
    run(ranked(4096, 3072, 2), {1, 2}, stream);
    run(estimates(4096, 3072, 32), {1, 4, 8, 16, 32}, stream);
    run(unusual(2048, 3072, 8), {1, 2, 3, 4, 8}, stream);
    // Fewer tiles than vote on a cut.
    run(drawn("small", 48, 3072, 3, 23), {1, 3}, stream);
    if (failures == 0) { std::printf("m5_head_screen: ok\n"); }
    return failures == 0 ? 0 : 1;
}
