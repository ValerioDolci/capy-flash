#include "models/mistral5/execution/head_screen.h"

#include "core/device_scope.h"

namespace ninfer::models::mistral5::execution {

HeadScreen::HeadScreen(const Weight& head0, DeviceContext& rank0, const Weight* head1,
                       DeviceContext* rank1) {
    const auto build = [&](std::size_t rank, const Weight& weight, const DeviceContext& owner) {
        const ScopedCurrentDevice device(owner.device);
        storage_[rank]   = DeviceBuffer(ops::head_screen_bytes(weight.n, weight.k));
        view_.rank[rank] = ops::head_screen_build(weight, storage_[rank].p);
    };
    build(0, head0, rank0);
    if (head1 != nullptr) { build(1, *head1, *rank1); }

    constexpr std::size_t kLine = 256;
    void* pinned                = nullptr;
    CUDA_CHECK(cudaHostAlloc(
        &pinned, kLine + (head1 != nullptr ? ops::head_screen_exchange_bytes(head1->n) : 0),
        cudaHostAllocPortable | cudaHostAllocMapped));
    pinned_.reset(pinned);
    view_.every  = static_cast<std::int32_t*>(pinned);
    *view_.every = 0;
    if (head1 != nullptr) { view_.exchange = static_cast<std::byte*>(pinned) + kLine; }
}

} // namespace ninfer::models::mistral5::execution
