#pragma once

// A rank's routed stream R (execution/forward.h): the stream, its events
// (shortcut_ready M -> R, routed_ready and pass_ready R -> M) and its own workspace arena, created
// on the rank's device and destroyed there.

#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "models/mistral5/execution/forward.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace ninfer::models::mistral5::execution {

class RoutedLane {
public:
    RoutedLane(int device, std::size_t arena_bytes) : device_(device), work_(arena_bytes) {
        const ScopedCurrentDevice scope(device_);
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&stream_.shortcut_ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&stream_.routed_ready, cudaEventDisableTiming));
        for (cudaEvent_t& ready : stream_.pass_ready) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        }
    }

    ~RoutedLane() {
        const ScopedCurrentDevice scope(device_);
        (void)cudaStreamSynchronize(stream_.stream);
        for (const cudaEvent_t ready : stream_.pass_ready) { (void)cudaEventDestroy(ready); }
        (void)cudaEventDestroy(stream_.routed_ready);
        (void)cudaEventDestroy(stream_.shortcut_ready);
        (void)cudaStreamDestroy(stream_.stream);
    }

    RoutedLane(const RoutedLane&)            = delete;
    RoutedLane& operator=(const RoutedLane&) = delete;

    [[nodiscard]] RoutedStream stream() const noexcept { return stream_; }

    [[nodiscard]] WorkspaceArena& work() noexcept { return work_; }

private:
    int device_ = 0;
    RoutedStream stream_;
    WorkspaceArena work_;
};

// The lane of a plan that sized an R arena; none (the serial order) otherwise.
[[nodiscard]] inline std::unique_ptr<RoutedLane> make_routed_lane(int device,
                                                                  std::size_t arena_bytes) {
    return arena_bytes == 0 ? nullptr : std::make_unique<RoutedLane>(device, arena_bytes);
}

} // namespace ninfer::models::mistral5::execution
