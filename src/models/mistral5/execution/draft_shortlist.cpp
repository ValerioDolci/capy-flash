#include "models/mistral5/execution/draft_shortlist.h"

#include "core/device_scope.h"
#include "models/qwen3_5/execution/qwen4_draft_head.h"
#include "ninfer/ops/embedding.h"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninfer::models::mistral5::execution {

namespace {

constexpr std::int32_t kRowMultiple = ops::kHeadScreenTile;

Weight bf16_rows(const void* plane, std::int32_t rows, std::int32_t k) {
    Weight w{};
    w.qtype         = QType::BF16;
    w.layout        = QuantLayout::Contiguous;
    w.payload       = plane;
    w.qdata         = plane;
    w.payload_bytes = 2ULL * static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(k);
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = rows;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    return w;
}

// The BF16 words of `head` rows `source[i]` (ascending) into rows i of `plane`, both on the current
// device, synchronously. The rows are thousands of short runs, too many for a launch each: the head
// is unpacked a block at a time and its wanted rows looked up there.
void gather(const ops::SplitBf16& head, std::span<const std::int32_t> source, std::uint16_t* plane,
            cudaStream_t stream) {
    if (source.empty() || source.front() < 0 || source.back() >= head.n) {
        throw std::invalid_argument("draft shortlist: row outside the output head");
    }
    constexpr std::int32_t kBlock = 16384;
    const auto k                  = static_cast<std::size_t>(head.k);
    const DeviceBuffer words(2U * k * static_cast<std::size_t>(std::min(kBlock, head.n)));
    std::vector<std::int32_t> in_block(source.begin(), source.end());
    for (std::int32_t& row : in_block) { row %= kBlock; }
    DeviceBuffer rows(in_block.size() * sizeof(std::int32_t));
    rows.copy_from_host(in_block.data(), rows.bytes);
    for (std::size_t i = 0; i < source.size();) {
        const std::int32_t first = source[i] / kBlock * kBlock;
        const std::int32_t held  = std::min(kBlock, head.n - first);
        const auto end           = std::lower_bound(source.begin() + static_cast<std::ptrdiff_t>(i),
                                                    source.end(), first + held);
        const auto wanted =
            static_cast<std::int32_t>(end - source.begin()) - static_cast<std::int32_t>(i);
        Tensor block(words.p, DType::BF16, {head.k, held});
        ops::split_bf16_unpack(head.slice(first, held), block, stream);
        const Tensor at(static_cast<std::int32_t*>(rows.p) + i, DType::I32, {wanted});
        Tensor out(plane + i * k, DType::BF16, {head.k, wanted});
        ops::embedding(at, bf16_rows(words.p, held, head.k), out, stream);
        i += static_cast<std::size_t>(wanted);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

} // namespace

DraftShortlist::DraftShortlist(const char* path, std::uint32_t keep, std::int32_t vocabulary,
                               const ops::HeadScreen& head0, DeviceContext& rank0,
                               const ops::HeadScreen* head1, DeviceContext* rank1) {
    const bool tp2        = head1 != nullptr;
    const std::int32_t n0 = head0.weight.n, k = head0.weight.k;
    if (tp2) {
        if (rank1 == nullptr || head1->weight.k != k || n0 + head1->weight.n != vocabulary) {
            throw std::invalid_argument("draft shortlist: the two vocabulary halves do not match");
        }
    } else if (n0 != vocabulary) {
        throw std::invalid_argument("draft shortlist: the output head is not the vocabulary");
    }
    const auto ids   = qwen3_5::execution::read_draft_shortlist(path, keep);
    const auto split = qwen3_5::execution::split_draft_shortlist(ids, vocabulary, n0, kRowMultiple);
    const std::int32_t first = split.prefix;
    const auto second        = static_cast<std::int32_t>(split.extras.size());
    head_.first_rows         = first;
    head_.second_rows        = second;
    if (first == 0) {
        throw std::invalid_argument("draft shortlist: no token-ID prefix (IDs from 0 up)");
    }
    head_.first = head0.slice(0, first);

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

    // The gathered rows' words on their device: rank 0's half's unpacked on rank 0, rank 1's there.
    DeviceContext& owner = tp2 ? *rank1 : rank0;
    const auto row       = 2ULL * static_cast<std::size_t>(k);
    const auto cut       = std::lower_bound(split.extras.begin(), split.extras.end(), n0);
    const std::vector<std::int32_t> own(split.extras.begin(), cut);
    std::vector<std::int32_t> upper(cut, split.extras.end());
    if (!upper.empty() && !tp2) {
        throw std::logic_error("draft shortlist: ID past a tp 1 output head");
    }
    const ScopedCurrentDevice restore;
    ScopedCurrentDevice::select(owner.device);
    const DeviceBuffer words(static_cast<std::size_t>(second) * row);
    auto* plane = static_cast<std::uint16_t*>(words.p);
    if (!own.empty() && tp2) {
        ScopedCurrentDevice::select(rank0.device);
        const DeviceBuffer staging(own.size() * row);
        gather(head0.weight, own, static_cast<std::uint16_t*>(staging.p), rank0.stream);
        CUDA_CHECK(::ninfer::memcpy_device_async(plane, staging.p, staging.bytes, rank0.stream));
        CUDA_CHECK(cudaStreamSynchronize(rank0.stream));
    } else if (!own.empty()) {
        gather(head0.weight, own, plane, rank0.stream);
    }
    ScopedCurrentDevice::select(owner.device);
    if (!upper.empty()) {
        for (auto& id : upper) { id -= n0; }
        gather(head1->weight, upper, plane + own.size() * static_cast<std::size_t>(k),
               owner.stream);
    }

    const Weight gathered = bf16_rows(words.p, second, k);
    const DeviceBuffer records(static_cast<std::size_t>(second) * sizeof(ops::SplitBf16Row));
    auto* measured            = static_cast<ops::SplitBf16Row*>(records.p);
    const std::int64_t listed = ops::split_bf16_measure(gathered, measured);
    rows_                     = DeviceBuffer(ops::split_bf16_bytes(second, k, listed));
    screen_                   = DeviceBuffer(ops::head_screen_bytes(second));
    head_.second =
        ops::head_screen_build(ops::split_bf16_pack(gathered, measured, rows_.p), screen_.p);
}

} // namespace ninfer::models::mistral5::execution
