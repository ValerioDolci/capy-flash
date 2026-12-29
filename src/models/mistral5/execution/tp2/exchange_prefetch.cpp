#include "models/mistral5/execution/tp2/exchange_prefetch.h"

#include "core/device_scope.h"
#include "ninfer/ops/split_bf16.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>

namespace ninfer::models::mistral5::execution {

namespace {

struct RowGeometry {
    std::size_t code_stride  = 0; // bytes per row at qdata
    std::size_t scale_stride = 0; // bytes per row at scales (0: none prefetched)
    std::size_t high_stride  = 0; // bytes per row at qhigh

    [[nodiscard]] std::size_t bytes() const noexcept {
        return code_stride + scale_stride + high_stride;
    }
};

RowGeometry row_geometry(const Weight& w) noexcept {
    const auto k = static_cast<std::size_t>(w.k);
    if (w.qdata == nullptr || w.n <= 0 || w.k <= 0) { return {}; }
    if (w.qtype == QType::MXFP8_E4M3FN_G32_UE8M0 && w.layout == QuantLayout::BlockScaleK32) {
        return {k, w.scales != nullptr ? k / 32 : 0};
    }
    if (w.qtype == QType::BF16) { return {2 * k, 0}; }
    if (w.qtype == QType::BF16_SPLIT12) { return {k, sizeof(ops::SplitBf16Row), k / 2}; }
    return {};
}

// [data, data + bytes) clipped to the weight's payload when it records one.
void append_clipped(const Weight& w, const void* data, std::size_t bytes, ExchangePrefetch& out) {
    auto begin = reinterpret_cast<std::uintptr_t>(data);
    auto end   = begin + bytes;
    if (w.payload != nullptr && w.payload_bytes != 0) {
        const auto lo = reinterpret_cast<std::uintptr_t>(w.payload);
        const auto hi = lo + w.payload_bytes;
        begin         = std::max(begin, lo);
        end           = std::min(end, hi);
    }
    if (end > begin) { out.push_back({reinterpret_cast<const void*>(begin), end - begin}); }
}

} // namespace

std::size_t prefetch_row_bytes(const Weight& w) noexcept { return row_geometry(w).bytes(); }

std::size_t append_prefetch_prefix(const Weight& w, std::size_t bytes, ExchangePrefetch& out) {
    const RowGeometry g = row_geometry(w);
    if (g.code_stride == 0) { return 0; }
    const auto rows = std::min<std::int64_t>(w.n, static_cast<std::int64_t>(bytes / g.bytes()));
    if (rows <= 0) { return 0; }
    const auto n = static_cast<std::size_t>(rows);
    append_clipped(w, w.qdata, n * g.code_stride, out);
    if (g.high_stride != 0) { append_clipped(w, w.qhigh, n * g.high_stride, out); }
    if (g.scale_stride != 0) { append_clipped(w, w.scales, n * g.scale_stride, out); }
    return n * g.bytes();
}

std::size_t append_prefetch_codes(const Weight& w, std::size_t bytes, ExchangePrefetch& out) {
    if (w.qtype != QType::BF16_SPLIT12 || w.n <= 0 || w.k <= 0) { return 0; }
    const auto k    = static_cast<std::size_t>(w.k);
    const auto rows = std::min(static_cast<std::size_t>(w.n), bytes / k);
    if (rows != 0) { append_clipped(w, w.qdata, rows * k, out); }
    return rows * k;
}

std::size_t half_l2_bytes(int device) {
    static std::array<std::atomic<std::size_t>, 16> cached{};
    if (device < 0 || device >= static_cast<int>(cached.size())) { return 0; }
    std::size_t bytes = cached[static_cast<std::size_t>(device)].load(std::memory_order_relaxed);
    if (bytes == 0) {
        int l2 = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device));
        bytes = static_cast<std::size_t>(std::max(l2, 0)) / 2;
        cached[static_cast<std::size_t>(device)].store(bytes, std::memory_order_relaxed);
    }
    return bytes;
}

std::size_t exchange_prefetch_budget(const ops::PeerEvents& events,
                                     const ExecutionContext& execution,
                                     std::size_t exchange_bytes) {
    const ScopedCurrentDevice restore; // captured_mailbox_for() changes the current device
    const ops::PeerMailbox* mailbox =
        ops::detail::captured_mailbox_for(exchange_bytes, execution, events);
    return mailbox != nullptr ? mailbox->l2_prefetch_budget() : 0;
}

void stage_exchange_prefetch(const ops::PeerEvents& events, const ExecutionContext& execution,
                             std::size_t exchange_bytes,
                             const std::array<ExchangePrefetch, 2>& hint) {
    const ScopedCurrentDevice restore; // captured_mailbox_for() changes the current device
    ops::PeerMailbox* mailbox =
        ops::detail::captured_mailbox_for(exchange_bytes, execution, events);
    if (mailbox == nullptr || mailbox->l2_prefetch_budget() == 0) { return; }
    for (int rank = 0; rank < 2; ++rank) {
        const auto& ranges = hint[static_cast<std::size_t>(rank)];
        const std::size_t count =
            std::min<std::size_t>(ranges.size(), ops::PeerMailbox::kL2PrefetchRanges);
        mailbox->set_l2_prefetch(rank, {ranges.data(), count});
    }
}

} // namespace ninfer::models::mistral5::execution
