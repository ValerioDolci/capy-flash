// The screened output head (ninfer/ops/m5_head_screen.h): the kept rows against head_f32 bit for
// bit, the leading rows and the argmax, the peer exchange (list and whole) and the `every` word.
#include "core/device.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/m5_head_screen.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace ninfer;

namespace {

// More rows than the peer list holds: with `every` the exchange passes them whole.
constexpr std::int32_t kRows    = ops::kHeadScreenListRows + ops::kHeadScreenTile;
constexpr std::int32_t kK       = 3072;
constexpr std::size_t kSampled  = 20; // the sampler's candidates of a column
constexpr std::int32_t kStrided = kRows + 512;

std::uint16_t bf16(float f) {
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

// The sampler's order: BF16 value descending, then the lower row.
std::vector<int> leading(const float* column) {
    std::vector<std::pair<float, int>> order;
    for (int v = 0; v < kRows; ++v) {
        if (std::isfinite(column[v])) { order.emplace_back(-value(bf16(column[v])), v); }
    }
    std::sort(order.begin(), order.end());
    std::vector<int> out;
    for (std::size_t i = 0; i < std::min(order.size(), kSampled); ++i) {
        out.push_back(order[i].second);
    }
    return out;
}

void* device(std::size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    return p;
}

int failures = 0;

void check(bool ok, const char* what, int columns, int every) {
    if (!ok) {
        std::fprintf(stderr, "FAIL T=%d every=%d: %s\n", columns, every, what);
        ++failures;
    }
}

} // namespace

int main() {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal;
    std::vector<std::uint16_t> weights(static_cast<std::size_t>(kRows) * kK), x(8ULL * kK);
    for (auto& w : weights) { w = bf16(normal(rng) * 0.02F); }
    for (auto& v : x) { v = bf16(normal(rng)); }
    // An outlier in x, a duplicated row (equal logits: the order falls to the lower row), a zero
    // row, and 30 rows close to every column, so that the leaders are clear and close together.
    x[5] = bf16(60.0F);
    for (int i = 0; i < 30; ++i) {
        for (int k = 0; k < kK; ++k) {
            float along = 0;
            for (std::size_t c = 0; c < 8; ++c) { along += value(x[c * kK + k]); }
            auto& w = weights[(200LL + 311LL * i) * kK + k];
            w       = bf16(value(w) + 0.004F * along);
        }
    }
    std::copy_n(weights.begin() + 200LL * kK, kK, weights.begin() + 4001LL * kK);
    std::fill_n(weights.begin() + 33LL * kK, kK, std::uint16_t{0});

    const std::size_t bytes = weights.size() * 2;
    Weight weight{};
    weight.qtype   = QType::BF16;
    weight.layout  = QuantLayout::Contiguous;
    weight.payload = weight.qdata = device(bytes);
    weight.payload_bytes          = bytes;
    weight.ndim                   = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = kRows;
    weight.k = weight.shape[1] = weight.padded_shape[1] = kK;
    CUDA_CHECK(cudaMemcpy(const_cast<void*>(weight.payload), weights.data(), bytes,
                          cudaMemcpyHostToDevice));
    const ops::HeadScreen screen =
        ops::head_screen_build(weight, device(ops::head_screen_bytes(kRows, kK)));

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    void* dx = device(x.size() * 2);
    CUDA_CHECK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    void* pinned = nullptr;
    CUDA_CHECK(cudaHostAlloc(&pinned, 256 + ops::head_screen_exchange_bytes(kRows),
                             cudaHostAllocMapped | cudaHostAllocPortable));
    auto* every    = static_cast<std::int32_t*>(pinned);
    void* exchange = static_cast<std::byte*>(pinned) + 256;

    for (std::int32_t T = 1; T <= ops::kHeadScreenColumns; ++T) {
        const std::size_t n = static_cast<std::size_t>(kRows) * T;
        const Tensor tx(dx, DType::BF16, {kK, T});
        Tensor full(device(n * 4), DType::FP32, {kRows, T});
        const Tensor kept(device(n * 4), DType::FP32, {kRows, T});
        const std::size_t strided = static_cast<std::size_t>(kStrided) * T;
        auto* merged              = static_cast<float*>(device(strided * 4));
        void* workspace           = device(ops::head_screen_workspace_bytes(kRows, kK, T));
        ops::head_f32(weight, tx, full, stream);
        const auto read = [&](const void* from, std::size_t count) {
            std::vector<float> to(count);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaMemcpy(to.data(), from, count * 4, cudaMemcpyDeviceToHost));
            return to;
        };
        const std::vector<float> f = read(full.data, n);
        for (const int mode : {0, 1}) {
            *every = mode;
            ops::head_f32_screened(screen, tx, static_cast<float*>(kept.data), kRows, workspace,
                                   every, stream);
            ops::head_screen_publish(kept, workspace, kK, exchange, stream);
            ops::head_screen_clear(merged, kStrided, kRows, T, stream);
            ops::head_screen_merge(exchange, merged, kStrided, kRows, T, stream);
            const std::vector<float> s = read(kept.data, n), m = read(merged, strided);
            std::size_t rows = 0;
            bool same = true, whole = true, exchanged = true;
            for (int v = 0; v < kRows; ++v) {
                const bool in = s[static_cast<std::size_t>(v)] != -INFINITY;
                rows += in ? 1U : 0U;
                for (std::int32_t c = 0; c < T; ++c) {
                    const std::size_t at = static_cast<std::size_t>(c) * kRows + v;
                    same                 = same && (!in || std::memcmp(&s[at], &f[at], 4) == 0);
                    whole                = whole && in == (s[at] != -INFINITY);
                    exchanged = exchanged && m[static_cast<std::size_t>(c) * kStrided + v] == s[at];
                }
            }
            check(same, "a kept row's bits", T, mode);
            check(whole, "a kept row in every column", T, mode);
            check(exchanged, "the exchange", T, mode);
            check(mode == 1 ? rows == kRows : rows >= ops::kHeadScreenTiles && rows < kRows / 2,
                  "the number of rows", T, mode);
            for (std::int32_t c = 0; c < T; ++c) {
                const std::size_t at = static_cast<std::size_t>(c) * kRows;
                check(leading(&s[at]) == leading(&f[at]), "the leading 20", T, mode);
                check(std::max_element(&s[at], &s[at] + kRows) - &s[at] ==
                          std::max_element(&f[at], &f[at] + kRows) - &f[at],
                      "the argmax", T, mode);
            }
        }
    }
    if (failures == 0) { std::printf("m5_head_screen: ok\n"); }
    return failures == 0 ? 0 : 1;
}
