#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace ninfer::pdl {

// An SM keeps the split of its memory between shared memory and L1 for as long as it runs blocks,
// and a kernel that would by itself get more shared memory waits until the SM is empty, however few
// registers and threads are taken. The kernels of a round therefore ask for one split: those of two
// streams then share the SMs, and a programmatic dependent starts beside the kernel before it. In
// percent of the most shared memory an SM can have: 50 are 64 KiB of the RTX 50 series' 100, and
// 64 KiB of L1. A block above kOwnSplitBytes, of which 64 KiB hold fewer than three, keeps the
// split of its kernel, and so does a kernel that says so (LaunchConfig::own_split).
inline constexpr unsigned int kSharedMemoryShare = 50;
inline constexpr std::size_t kOwnSplitBytes      = 64 * 1024 / 3;

struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t dynamic_smem_bytes = 0;
    cudaStream_t stream            = nullptr;
    // For a kernel whose blocks are sized for all the shared memory that an SM can have.
    bool own_split = false;
};

namespace detail {

// The bytes of the __shared__ variables of a block, read once per kernel. An error is left to the
// launch, which meets it again.
template <class... KernelArgs>
[[nodiscard]] std::size_t static_smem_bytes(void (*kernel)(KernelArgs...)) {
    struct Known {
        void (*kernel)(KernelArgs...);
        std::size_t bytes;
    };

    thread_local std::vector<Known> all;
    for (const Known& known : all) {
        if (known.kernel == kernel) { return known.bytes; }
    }
    cudaFuncAttributes attributes{};
    if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess) { return 0; }
    all.push_back({kernel, attributes.sharedSizeBytes});
    return attributes.sharedSizeBytes;
}

template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t launch_kernel(const LaunchConfig& launch, bool dependent,
                                               void (*kernel)(KernelArgs...), CallArgs&&... args) {
    cudaLaunchAttribute attributes[2]{};
    unsigned int count = 0;
    if (dependent) {
        attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attributes[count].val.programmaticStreamSerializationAllowed = 1;
        ++count;
    }
    if (!launch.own_split &&
        static_smem_bytes(kernel) + launch.dynamic_smem_bytes <= kOwnSplitBytes) {
        attributes[count].id                    = cudaLaunchAttributePreferredSharedMemoryCarveout;
        attributes[count].val.sharedMemCarveout = kSharedMemoryShare;
        ++count;
    }

    cudaLaunchConfig_t config{};
    config.gridDim          = launch.grid;
    config.blockDim         = launch.block;
    config.dynamicSmemBytes = launch.dynamic_smem_bytes;
    config.stream           = launch.stream;
    config.attrs            = attributes;
    config.numAttrs         = count;

    return cudaLaunchKernelEx(&config, kernel, std::forward<CallArgs>(args)...);
}

} // namespace detail

// Launches a kernel of a round that waits for its stream's previous kernel to complete.
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t launch_ordered(const LaunchConfig& launch,
                                                void (*kernel)(KernelArgs...), CallArgs&&... args) {
    return detail::launch_kernel(launch, false, kernel, std::forward<CallArgs>(args)...);
}

// Launches a consumer kernel as a programmatic dependent of the immediately preceding producer
// kernel in the same stream. Every consumer control path that reads producer output must first call
// wait_for_dependencies().
template <class... KernelArgs, class... CallArgs>
[[nodiscard]] inline cudaError_t
launch_dependent(const LaunchConfig& launch, void (*kernel)(KernelArgs...), CallArgs&&... args) {
    return detail::launch_kernel(launch, true, kernel, std::forward<CallArgs>(args)...);
}

// Every producer CTA must call this at least once or exit. This enables dependent scheduling but
// does not make producer writes visible to the consumer.
__device__ __forceinline__ void trigger_dependents() { cudaTriggerProgrammaticLaunchCompletion(); }

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() { cudaGridDependencySynchronize(); }

} // namespace ninfer::pdl
