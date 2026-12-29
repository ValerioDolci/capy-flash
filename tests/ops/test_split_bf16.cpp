// The split BF16 planes (ninfer/ops/split_bf16.h): measured rows against the definition, and every
// word back bit for bit after packing, listed words included.
#include "core/device.h"
#include "ninfer/ops/split_bf16.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace ninfer;

namespace {

constexpr std::size_t kGuard = 256;

std::uint16_t bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>(u >> 16);
}

// Rows of a trained matrix's spread, then a kind of trouble a row.
std::vector<std::uint16_t> words(int n, int k, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * k);
    for (auto& w : out) { w = bf16(normal(rng) * 0.02F); }
    const auto any = [&](int limit) { return static_cast<int>(rng() % limit); };
    for (int v = 0; v < n; ++v) {
        std::uint16_t* row = out.data() + static_cast<std::size_t>(v) * k;
        switch (v % 12) {
        case 0: // as drawn
            break;
        case 1: // a few of each listed kind
            for (const std::uint16_t w : {0x0000, 0x8000, 0x0001, 0x807F, 0x7F80, 0xFF80, 0x7FC1,
                                          0xFFFF, 0x0080, 0x7F00, 0x7F7F}) {
                row[any(k)] = w;
            }
            break;
        case 2:
            std::fill_n(row, k, std::uint16_t{0});
            break;
        case 3:
            std::fill_n(row, k, std::uint16_t{0x8000});
            break;
        case 4: // every bit pattern
            for (int i = 0; i < k; ++i) { row[i] = static_cast<std::uint16_t>(rng()); }
            break;
        case 5: // no normal word: scale 1
            for (int i = 0; i < k; ++i) { row[i] = static_cast<std::uint16_t>(rng() & 0x807FU); }
            break;
        case 6: // the smallest normal numbers
            for (int i = 0; i < k; ++i) {
                row[i] = static_cast<std::uint16_t>((rng() & 0x807FU) | (1U + rng() % 3U) << 7);
            }
            break;
        case 7: // one large word, all others at the window's edge or below it
            for (int i = 0; i < k; ++i) {
                row[i] = static_cast<std::uint16_t>((rng() & 0x807FU) | (185U + rng() % 3U) << 7);
            }
            row[any(k)] = 200U << 7;
            break;
        case 8: // infinities and NaN only
            for (int i = 0; i < k; ++i) {
                row[i] = static_cast<std::uint16_t>((rng() & 0x807FU) | 0x7F80U);
            }
            break;
        case 9: // the first and the last word listed
            row[0]     = 0x0001;
            row[k - 1] = 0x8000;
            break;
        case 10: // the largest fields
            for (int i = 0; i < k; ++i) {
                row[i] = static_cast<std::uint16_t>((rng() & 0x807FU) | (252U + rng() % 4U) << 7);
            }
            break;
        default: // zeros among the weights
            for (int i = 0; i < k; i += 3) { row[i] = 0; }
        }
    }
    return out;
}

// The definition of one row: its scale and how many words the list holds.
ops::SplitBf16Row described(const std::uint16_t* row, int k) {
    int top = 0;
    for (int i = 0; i < k; ++i) {
        const int field = row[i] >> 7 & 255;
        if (field <= 253) { top = std::max(top, field); }
    }
    if (top == 0) { top = 127; }
    std::uint32_t listed = 0;
    for (int i = 0; i < k; ++i) {
        const int field = row[i] >> 7 & 255;
        const bool code = field >= 1 && field >= top - 14 && field <= top;
        listed += !code && row[i] != 0 ? 1U : 0U;
    }
    return {std::ldexp(1.0F, top - 127), listed};
}

void* device(std::size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    CUDA_CHECK(cudaMemset(p, 0xA5, bytes));
    return p;
}

template <class T>
std::vector<T> read(const void* from, std::size_t count) {
    std::vector<T> out(count);
    CUDA_CHECK(cudaMemcpy(out.data(), from, count * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
}

bool untouched(const void* from) {
    const auto guard = read<std::uint8_t>(from, kGuard);
    return std::all_of(guard.begin(), guard.end(), [](std::uint8_t b) { return b == 0xA5; });
}

int failures = 0;

void check(bool ok, const char* what, int n, int k) {
    if (!ok) {
        std::fprintf(stderr, "FAIL N=%d K=%d: %s\n", n, k, what);
        ++failures;
    }
}

void round_trip(int n, int k, cudaStream_t stream) {
    const std::vector<std::uint16_t> source = words(n, k, static_cast<unsigned>(n * 131 + k));
    const std::size_t bytes                 = source.size() * 2;
    void* plane                             = device(bytes);
    CUDA_CHECK(cudaMemcpy(plane, source.data(), bytes, cudaMemcpyHostToDevice));
    Weight weight{};
    weight.qtype   = QType::BF16;
    weight.layout  = QuantLayout::Contiguous;
    weight.payload = weight.qdata = plane;
    weight.payload_bytes          = bytes;
    weight.ndim                   = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = n;
    weight.k = weight.shape[1] = weight.padded_shape[1] = k;

    const std::size_t rows_bytes = static_cast<std::size_t>(n) * sizeof(ops::SplitBf16Row);
    auto* rows                   = static_cast<ops::SplitBf16Row*>(device(rows_bytes + kGuard));
    const std::int64_t listed    = ops::split_bf16_measure(weight, rows);
    std::int64_t expected        = 0;
    bool described_well          = true;
    const auto measured          = read<ops::SplitBf16Row>(rows, static_cast<std::size_t>(n));
    for (int v = 0; v < n; ++v) {
        const auto row = described(source.data() + static_cast<std::size_t>(v) * k, k);
        const auto& m  = measured[static_cast<std::size_t>(v)];
        described_well = described_well && m.scale == row.scale && m.exceptions == expected;
        expected += row.exceptions;
    }
    check(described_well, "a row's scale or place in the list", n, k);
    check(listed == expected, "the number of exceptions", n, k);
    check(untouched(rows + n), "measure wrote past its rows", n, k);

    const std::size_t packed_bytes = ops::split_bf16_bytes(n, k, listed);
    auto* storage                  = static_cast<std::uint8_t*>(device(packed_bytes + kGuard));
    const ops::SplitBf16 packed    = ops::split_bf16_pack(weight, rows, storage);
    check(untouched(storage + packed_bytes), "pack wrote past its storage", n, k);
    // Nothing of the source is left to read.
    CUDA_CHECK(cudaMemset(plane, 0x5A, bytes));
    CUDA_CHECK(cudaMemset(rows, 0x5A, rows_bytes));

    auto* back = static_cast<std::uint8_t*>(device(bytes + kGuard));
    Tensor out(back, DType::BF16, {k, n});
    ops::split_bf16_unpack(packed, out, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto words_back = read<std::uint16_t>(back, source.size());
    std::size_t different = 0;
    for (std::size_t i = 0; i < source.size(); ++i) { different += words_back[i] != source[i]; }
    if (different != 0) { std::fprintf(stderr, "%zu of %zu words\n", different, source.size()); }
    check(different == 0, "a word's bits", n, k);
    check(untouched(back + bytes), "unpack wrote past its output", n, k);

    if (n > 2) {
        CUDA_CHECK(cudaMemset(back, 0xA5, bytes));
        Tensor some(back, DType::BF16, {k, n - 2});
        ops::split_bf16_unpack(packed.slice(1, n - 2), some, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto part = read<std::uint16_t>(back, static_cast<std::size_t>(n - 2) * k);
        check(std::equal(part.begin(), part.end(), source.begin() + k), "a slice's bits", n, k);
    }
    for (void* p :
         {plane, static_cast<void*>(rows), static_cast<void*>(storage), static_cast<void*>(back)}) {
        CUDA_CHECK(cudaFree(p));
    }
    std::printf("N=%d K=%d: %lld exceptions, %zu bytes for %zu\n", n, k,
                static_cast<long long>(listed), packed_bytes, bytes);
}

} // namespace

int main() {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    round_trip(9264, 3072, stream);
    round_trip(2309, 2304, stream);
    round_trip(37, 3072, stream);
    round_trip(25, 256, stream);
    round_trip(13, 8192, stream);
    round_trip(1, 512, stream);
    if (failures == 0) { std::printf("split_bf16: ok\n"); }
    return failures == 0 ? 0 : 1;
}
