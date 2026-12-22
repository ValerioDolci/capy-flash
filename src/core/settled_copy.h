#pragma once

#include "core/device.h"

#include <cstddef>

namespace ninfer {

// Host-to-device copy that has reached the current device when it returns. cudaMemcpy from pageable
// memory may return with the transfer still in flight on the default stream, which work launched
// next on a non-blocking stream does not wait for.
[[nodiscard]] inline cudaError_t try_copy_to_device(void* dst, const void* src, std::size_t bytes) {
    const cudaError_t copied = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
    return copied == cudaSuccess ? cudaStreamSynchronize(nullptr) : copied;
}

inline void copy_to_device(void* dst, const void* src, std::size_t bytes) {
    CUDA_CHECK(try_copy_to_device(dst, src, bytes));
}

} // namespace ninfer
