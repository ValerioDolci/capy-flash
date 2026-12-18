#include "models/mistral5/execution/draft_shortlist.h"

#include "core/device_scope.h"
#include "models/qwen3_5/execution/qwen4_draft_head.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5::execution {

namespace {

constexpr std::int32_t kRowMultiple = 8;

void require_bf16_head(const Weight& head) {
    const void* plane = head.qdata != nullptr ? head.qdata : head.payload;
    if (head.qtype != QType::BF16 || plane == nullptr || head.n <= 0 || head.k <= 0 ||
        head.payload_bytes != 2ULL * static_cast<std::uint64_t>(head.n) * head.k) {
        throw std::invalid_argument("draft shortlist: the output head is not BF16 [rows, K]");
    }
}

const std::byte* rows_of(const Weight& head) {
    return static_cast<const std::byte*>(head.qdata != nullptr ? head.qdata : head.payload);
}

// `rows` rows of `head`'s geometry stored contiguously at `plane`.
Weight row_block(const Weight& head, const void* plane, std::int32_t rows) {
    Weight w          = head;
    w.qdata           = plane;
    w.payload         = plane;
    w.payload_bytes   = 2ULL * static_cast<std::uint64_t>(rows) * head.k;
    w.n               = rows;
    w.shape[0]        = rows;
    w.padded_shape[0] = rows;
    return w;
}

// Copies `head` rows `source[i]` to rows `first + i` of `plane` (runs of consecutive rows as
// one copy), on `stream`, possibly across devices.
void gather(const Weight& head, std::span<const std::int32_t> source, std::byte* plane,
            std::size_t first, cudaStream_t stream) {
    const auto row = 2ULL * static_cast<std::size_t>(head.k);
    std::size_t i  = 0;
    while (i < source.size()) {
        const std::int32_t from = source[i];
        if (from < 0 || from >= head.n) {
            throw std::invalid_argument("draft shortlist: row outside the output head");
        }
        std::size_t run = 1;
        while (i + run < source.size() &&
               source[i + run] == from + static_cast<std::int32_t>(run)) {
            ++run;
        }
        CUDA_CHECK(::ninfer::memcpy_device_async(
            plane + (first + i) * row, rows_of(head) + static_cast<std::size_t>(from) * row,
            run * row, stream));
        i += run;
    }
}

} // namespace

DraftShortlist::DraftShortlist(const char* path, std::uint32_t keep, std::int32_t vocabulary,
                               const Weight& head0, DeviceContext& rank0, const Weight* head1,
                               DeviceContext* rank1) {
    require_bf16_head(head0);
    const bool tp2 = head1 != nullptr;
    if (tp2) {
        require_bf16_head(*head1);
        if (rank1 == nullptr || head1->k != head0.k || head0.n + head1->n != vocabulary) {
            throw std::invalid_argument("draft shortlist: the two vocabulary halves do not match");
        }
    } else if (head0.n != vocabulary) {
        throw std::invalid_argument("draft shortlist: the output head is not the vocabulary");
    }
    const auto ids = qwen3_5::execution::read_draft_shortlist(path, keep);
    const auto split =
        qwen3_5::execution::split_draft_shortlist(ids, vocabulary, head0.n, kRowMultiple);
    const std::int32_t first = split.prefix;
    const auto second        = static_cast<std::int32_t>(split.extras.size());
    head_.first_rows         = first;
    head_.second_rows        = second;
    if (first == 0) {
        throw std::invalid_argument("draft shortlist: no token-ID prefix (IDs from 0 up)");
    }
    head_.first = row_block(head0, rows_of(head0), first);

    std::vector<std::int32_t> map(static_cast<std::size_t>(first + second));
    for (std::int32_t i = 0; i < first; ++i) { map[static_cast<std::size_t>(i)] = i; }
    std::copy(split.extras.begin(), split.extras.end(), map.begin() + first);
    {
        const ScopedCurrentDevice device(rank0.device);
        ids_ = DeviceBuffer(map.size() * sizeof(std::int32_t));
        ids_.copy_from_host(map.data(), ids_.bytes);
    }
    head_.token_ids = static_cast<const std::int32_t*>(ids_.p);
    if (second == 0) { return; }

    // The gathered rows: rank 0's half's on rank 0's stream, rank 1's on rank 1's.
    DeviceContext& owner = tp2 ? *rank1 : rank0;
    const auto row       = 2ULL * static_cast<std::size_t>(head0.k);
    {
        const ScopedCurrentDevice device(owner.device);
        rows_ = DeviceBuffer(static_cast<std::size_t>(second) * row);
    }
    auto* plane    = static_cast<std::byte*>(rows_.p);
    const auto cut = std::lower_bound(split.extras.begin(), split.extras.end(), head0.n);
    const std::vector<std::int32_t> own(split.extras.begin(), cut);
    std::vector<std::int32_t> upper(cut, split.extras.end());
    {
        const ScopedCurrentDevice device(rank0.device);
        gather(head0, own, plane, 0, rank0.stream);
        CUDA_CHECK(cudaStreamSynchronize(rank0.stream));
    }
    if (!upper.empty()) {
        if (!tp2) { throw std::logic_error("draft shortlist: ID past a tp 1 output head"); }
        for (auto& id : upper) { id -= head0.n; }
        const ScopedCurrentDevice device(rank1->device);
        gather(*head1, upper, plane, own.size(), rank1->stream);
        CUDA_CHECK(cudaStreamSynchronize(rank1->stream));
    }
    head_.second = row_block(head0, plane, second);
}

} // namespace ninfer::models::mistral5::execution
