#include "models/mistral5/execution/head_screen.h"

#include "core/device_scope.h"
#include "ops/common/split_bf16_weight.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::mistral5::execution {

HeadScreen::HeadScreen(std::int32_t columns, const Weight& head0, DeviceContext& rank0,
                       const Weight* head1, DeviceContext* rank1) {
    const auto build = [&](std::size_t rank, const Weight& weight, const DeviceContext& owner) {
        if (weight.qtype != QType::BF16_SPLIT12) {
            // The loader leaves a matrix in BF16 when its planes would not be smaller.
            throw std::invalid_argument(
                "Mistral 5: too many output head weights lie outside their row's exponent window");
        }
        const ScopedCurrentDevice device(owner.device);
        storage_[rank] = DeviceBuffer(ops::head_screen_bytes(weight.n));
        view_.rank[rank] =
            ops::head_screen_build(ops::detail::split_bf16_planes(weight), storage_[rank].p);
    };
    build(0, head0, rank0);
    if (head1 != nullptr) { build(1, *head1, *rank1); }
    view_.columns = std::min(columns, ops::kHeadScreenColumns);

    constexpr std::size_t kLine = 256;
    void* pinned                = nullptr;
    CUDA_CHECK(cudaHostAlloc(
        &pinned,
        kLine + (head1 != nullptr ? ops::head_screen_exchange_bytes(head1->n, view_.columns) : 0),
        cudaHostAllocPortable | cudaHostAllocMapped));
    pinned_.reset(pinned);
    view_.every  = static_cast<std::int32_t*>(pinned);
    *view_.every = 0;
    if (head1 != nullptr) { view_.exchange = static_cast<std::byte*>(pinned) + kLine; }
}

} // namespace ninfer::models::mistral5::execution
