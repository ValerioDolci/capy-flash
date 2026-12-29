// Inject failures only in this executable. Small slabs use cudaHostAlloc instead of huge pages.
#include "ninfer/ops/peer_mailbox.h"

#include <cstdio>
#include <stdexcept>

namespace {

enum class Failure { None, Allocate, Zero, Synchronize };
Failure failure    = Failure::None;
int device_buffers = 0, slabs = 0, failures = 0;

bool inject(Failure point) {
    if (failure != point) return false;
    int device = -1;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device != 1) return false;
    failure = Failure::None;
    return true;
}

template <class Start>
void expect_rollback(const char* operation, Failure point, Start start) {
    const int before = device_buffers, pinned = slabs;
    failure     = point;
    bool caught = false;
    try {
        start();
    } catch (const std::runtime_error&) { caught = true; }
    int current = -1;
    CUDA_CHECK(cudaGetDevice(&current));
    if (!caught || failure != Failure::None || current != 0 || device_buffers != before ||
        slabs != pinned) {
        std::fprintf(
            stderr,
            "%s (failure %d): injected=%d caught=%d device=%d extra buffers=%d extra slabs=%d\n",
            operation, static_cast<int>(point), failure == Failure::None, caught, current,
            device_buffers - before, slabs - pinned);
        ++failures;
    }
}
} // namespace

extern "C" {
cudaError_t CUDARTAPI __real_cudaMalloc(void**, std::size_t);
cudaError_t CUDARTAPI __real_cudaFree(void*);
cudaError_t CUDARTAPI __real_cudaHostAlloc(void**, std::size_t, unsigned);
cudaError_t CUDARTAPI __real_cudaFreeHost(void*);
cudaError_t CUDARTAPI __real_cudaMemsetAsync(void*, int, std::size_t, cudaStream_t);
cudaError_t CUDARTAPI __real_cudaStreamSynchronize(cudaStream_t);

cudaError_t CUDARTAPI __wrap_cudaMalloc(void** p, std::size_t bytes) {
    if (inject(Failure::Allocate)) return cudaErrorMemoryAllocation;
    const auto status = __real_cudaMalloc(p, bytes);
    if (status == cudaSuccess) ++device_buffers;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaFree(void* p) {
    const auto status = __real_cudaFree(p);
    if (p && status == cudaSuccess) --device_buffers;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaHostAlloc(void** p, std::size_t bytes, unsigned flags) {
    const auto status = __real_cudaHostAlloc(p, bytes, flags);
    if (status == cudaSuccess) ++slabs;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaFreeHost(void* p) {
    const auto status = __real_cudaFreeHost(p);
    if (p && status == cudaSuccess) --slabs;
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaMemsetAsync(void* p, int value, std::size_t bytes,
                                             cudaStream_t s) {
    if (inject(Failure::Zero)) return cudaErrorInvalidValue;
    return __real_cudaMemsetAsync(p, value, bytes, s);
}

cudaError_t CUDARTAPI __wrap_cudaStreamSynchronize(cudaStream_t s) {
    if (inject(Failure::Synchronize)) return cudaErrorUnknown;
    return __real_cudaStreamSynchronize(s);
}
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::puts("SKIP: requires two CUDA devices");
        return 77;
    }
    const ninfer::ExecutionContext ec({0, 1});
    using ninfer::ops::PeerMailbox;
    for (auto point : {Failure::Allocate, Failure::Zero, Failure::Synchronize}) {
        expect_rollback("constructor", point, [&] { PeerMailbox mailbox(ec, 256); });
        PeerMailbox mailbox(ec, 256);
        expect_rollback("reserve_gather", point, [&] { mailbox.reserve_gather(4096); });
        if (mailbox.gather_bytes() != 0) return 1;
        mailbox.reserve_gather(4096);
        if (mailbox.gather_bytes() < 4096) return 1;
    }
    return failures == 0 && device_buffers == 0 && slabs == 0 ? 0 : 1;
}
