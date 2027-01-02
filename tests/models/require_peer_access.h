#pragma once

// Test drivers below the Engine construct their own ExecutionContext. A --require-p2p case runs
// the production peer-access entry point before loading the model; the ordinary cases keep the
// default host-staged fact. Returns 77 when the pair cannot establish direct peer access, and
// throws on unexpected driver failures so a broken enablement does not masquerade as a skip.

#include "core/device.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace ninfer::test {

inline int require_direct_peer_access(ExecutionContext& execution) {
    execution.peer_access     = ops::enable_peer_access(execution);
    const cudaError_t pending = cudaGetLastError();
    if (pending != cudaSuccess) {
        throw std::runtime_error(std::string("requiring peer access left CUDA error ") +
                                 cudaGetErrorName(pending) + ": " + cudaGetErrorString(pending));
    }
    if (execution.tp != 2) {
        throw std::logic_error("requiring peer access needs a tp 2 ExecutionContext");
    }
    if (!execution.peer_access) {
        std::cout << "SKIP: direct peer access unavailable\n";
        return 77;
    }
    return 0;
}

} // namespace ninfer::test
