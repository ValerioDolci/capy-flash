// execution::DraftShortlist (execution/draft_shortlist.h) over synthetic output heads at tp 1 and
// tp 2: the two row blocks hold, word for word, the head rows of the token IDs they map to. The
// other IDs lie in short runs on both sides of the halves' limits, with stretches of the head that
// hold none. With one GPU both ranks are on it.
#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/weight.h"
#include "models/mistral5/execution/draft_shortlist.h"
#include "ninfer/ops/m5_head_screen.h"
#include "ninfer/ops/split_bf16.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::mistral5;

constexpr std::int32_t kK    = 3072;
constexpr std::int32_t kHalf = 36864;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// The word (token, k) of the vocabulary: every row differs from every other one.
std::uint16_t word_of(std::int32_t token, std::int32_t k) {
    std::uint32_t h = static_cast<std::uint32_t>(token) * 0x9E3779B1U ^
                      static_cast<std::uint32_t>(k) * 0x85EBCA77U;
    h ^= h >> 15;
    h *= 0x2C1B3C6DU;
    h ^= h >> 13;
    // Sign and mantissa of the hash, exponents 116..123.
    return static_cast<std::uint16_t>((h & 0x807FU) | (116U + (h >> 24 & 7U)) << 7);
}

struct Half {
    DeviceBuffer planes, screen;
    ops::HeadScreen head;
};

// The head rows of tokens [first, first + kHalf) with their screen.
Half make(std::int32_t first, const DeviceContext& ctx) {
    const ScopedCurrentDevice device(ctx.device);
    std::vector<std::uint16_t> words(static_cast<std::size_t>(kHalf) * kK);
    for (std::int32_t v = 0; v < kHalf; ++v) {
        for (std::int32_t k = 0; k < kK; ++k) {
            words[static_cast<std::size_t>(v) * kK + k] = word_of(first + v, k);
        }
    }
    DeviceBuffer bf16(words.size() * 2);
    bf16.copy_from_host(words.data(), bf16.bytes);
    Weight weight{};
    weight.qtype   = QType::BF16;
    weight.layout  = QuantLayout::Contiguous;
    weight.payload = weight.qdata = bf16.p;
    weight.payload_bytes          = bf16.bytes;
    weight.ndim                   = 2;
    weight.n = weight.shape[0] = weight.padded_shape[0] = kHalf;
    weight.k = weight.shape[1] = weight.padded_shape[1] = kK;
    const DeviceBuffer records(static_cast<std::size_t>(kHalf) * sizeof(ops::SplitBf16Row));
    auto* rows        = static_cast<ops::SplitBf16Row*>(records.p);
    const auto listed = ops::split_bf16_measure(weight, rows);
    Half out;
    out.planes = DeviceBuffer(ops::split_bf16_bytes(kHalf, kK, listed));
    out.screen = DeviceBuffer(ops::head_screen_bytes(kHalf));
    out.head =
        ops::head_screen_build(ops::split_bf16_pack(weight, rows, out.planes.p), out.screen.p);
    return out;
}

// The rows of a block, unpacked on its device, are those of `tokens`.
void check_rows(const ops::HeadScreen& block, const std::int32_t* tokens, const DeviceContext& ctx,
                const std::string& what) {
    const ScopedCurrentDevice device(ctx.device);
    const std::int32_t rows = block.weight.n;
    const DeviceBuffer device_words(static_cast<std::size_t>(rows) * kK * 2);
    Tensor out(device_words.p, DType::BF16, {kK, rows});
    ops::split_bf16_unpack(block.weight, out, ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    std::vector<std::uint16_t> words(static_cast<std::size_t>(rows) * kK);
    device_words.copy_to_host(words.data(), device_words.bytes);
    std::int32_t wrong = 0, first = -1;
    for (std::int32_t i = 0; i < rows; ++i) {
        bool same = true;
        for (std::int32_t k = 0; k < kK; ++k) {
            same &= words[static_cast<std::size_t>(i) * kK + k] == word_of(tokens[i], k);
        }
        if (!same && wrong++ == 0) { first = i; }
    }
    check(wrong == 0, what + ": " + std::to_string(wrong) + " rows of " + std::to_string(rows) +
                          " are not their token's, the first is row " + std::to_string(first));
}

void run(int tp, int devices) {
    const std::string name = "tp " + std::to_string(tp);
    DeviceContext rank0(0);
    std::optional<DeviceContext> rank1;
    if (tp == 2) { rank1.emplace(devices > 1 ? 1 : 0); }
    const Half half0 = make(0, rank0);
    std::optional<Half> half1;
    if (tp == 2) { half1 = make(kHalf, *rank1); }

    const std::int32_t vocabulary = tp * kHalf;
    constexpr std::int32_t prefix = 4096;
    std::vector<std::int32_t> ids(prefix);
    for (std::int32_t i = 0; i < prefix; ++i) { ids[static_cast<std::size_t>(i)] = i; }
    for (std::int32_t rank = 0; rank < tp; ++rank) {
        const std::int32_t base = rank * kHalf;
        // Runs of 1..5 rows, none in [9000, 21000) of rank 0's half nor in [0, 17000) of rank 1's
        // but its first row; both halves' last rows.
        if (rank == 1) { ids.push_back(base); }
        for (std::int32_t row = rank == 0 ? prefix + 3 : 17000, i = 0; row < kHalf - 40;
             row += 9 + row % 23, ++i) {
            if (rank == 0 && row >= 9000 && row < 21000) { continue; }
            for (std::int32_t j = 0; j <= i % 5; ++j) { ids.push_back(base + row + j); }
        }
        ids.push_back(base + kHalf - 1);
    }
    // A multiple of 16 rows, so that none is added.
    for (std::int32_t row = kHalf - 30; ids.size() % 16 != 0; ++row) { ids.push_back(row); }
    std::sort(ids.begin(), ids.end());

    const auto path = std::filesystem::temp_directory_path() /
                      ("ninfer_draft_shortlist_" + std::to_string(getpid()) + ".txt");
    {
        std::FILE* file = std::fopen(path.c_str(), "w");
        if (file == nullptr) { throw std::runtime_error("cannot write " + path.string()); }
        for (const std::int32_t id : ids) { std::fprintf(file, "%d\n", id); }
        std::fclose(file);
    }
    std::optional<execution::DraftShortlist> list;
    try {
        list.emplace(path.c_str(), 0U, vocabulary, half0.head, rank0,
                     half1 ? &half1->head : nullptr, rank1 ? &*rank1 : nullptr);
    } catch (...) {
        std::filesystem::remove(path);
        throw;
    }
    std::filesystem::remove(path);

    const execution::DraftShortlistHead& head = list->head();
    check(head.first_rows == prefix, name + ": the prefix has another length");
    check(head.rows() == static_cast<std::int32_t>(ids.size()), name + ": IDs lost or added");
    if (failures != 0) { return; }
    std::vector<std::int32_t> map(ids.size());
    CUDA_CHECK(cudaMemcpy(map.data(), head.token_ids, map.size() * sizeof(std::int32_t),
                          cudaMemcpyDeviceToHost));
    check(map == ids, name + ": the row -> token ID map differs");
    check(head.first.weight.high == half0.head.weight.high, name + ": the prefix is a copy");
    check_rows(head.first, ids.data(), rank0, name + ", prefix");
    check_rows(head.second, ids.data() + prefix, tp == 2 ? *rank1 : rank0, name + ", other rows");
    std::printf("tp %d: %d + %d rows of %d\n", tp, head.first_rows, head.second_rows, vocabulary);
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    try {
        run(1, devices);
        run(2, devices);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf("%s draft shortlist\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
