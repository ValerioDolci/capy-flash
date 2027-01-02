// PeerLanes startup rollback: a failed stream/event creation must destroy every resource already
// created and propagate the CUDA error as an exception, leaving the caller's current device.
// Injection stays in this executable only. Skips (77) without two CUDA devices.
#include "core/device.h"
#include "ninfer/ops/allreduce.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool active      = false;
int creation     = 0;
int fail_at      = -1;
int streams_live = 0;
int events_live  = 0;
int failures     = 0;

bool inject() {
    if (!active) { return false; }
    if (creation++ == fail_at) {
        active  = false;
        fail_at = -1;
        return true;
    }
    return false;
}

void expect_failure(const ninfer::ExecutionContext& ec, int at, const char* label) {
    const int streams_before = streams_live;
    const int events_before  = events_live;
    active                   = true;
    creation                 = 0;
    fail_at                  = at;
    bool caught              = false;
    try {
        ninfer::ops::PeerLanes lanes(ec, false);
    } catch (const std::runtime_error& error) {
        caught = std::string(error.what()).find("PeerLanes:") != std::string::npos &&
                 std::string(error.what()).find("cudaErrorMemoryAllocation") != std::string::npos;
    }
    active     = false;
    fail_at    = -1;
    int device = -1;
    (void)cudaGetDevice(&device);
    if (!caught || streams_live != streams_before || events_live != events_before || device != 0) {
        std::fprintf(
            stderr, "%s (creation %d): caught=%d device=%d streams %d -> %d, events %d -> %d\n",
            label, at, caught, device, streams_before, streams_live, events_before, events_live);
        ++failures;
    }
    (void)cudaGetLastError();
}

} // namespace

extern "C" {
cudaError_t CUDARTAPI __real_cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
cudaError_t CUDARTAPI __real_cudaStreamDestroy(cudaStream_t);
cudaError_t CUDARTAPI __real_cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
cudaError_t CUDARTAPI __real_cudaEventDestroy(cudaEvent_t);

cudaError_t CUDARTAPI __wrap_cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags) {
    if (inject()) { return cudaErrorMemoryAllocation; }
    const cudaError_t status = __real_cudaStreamCreateWithFlags(stream, flags);
    if (status == cudaSuccess) { ++streams_live; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaStreamDestroy(cudaStream_t stream) {
    const cudaError_t status = __real_cudaStreamDestroy(stream);
    if (stream != nullptr && status == cudaSuccess) { --streams_live; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    if (inject()) { return cudaErrorMemoryAllocation; }
    const cudaError_t status = __real_cudaEventCreateWithFlags(event, flags);
    if (status == cudaSuccess) { ++events_live; }
    return status;
}

cudaError_t CUDARTAPI __wrap_cudaEventDestroy(cudaEvent_t event) {
    const cudaError_t status = __real_cudaEventDestroy(event);
    if (event != nullptr && status == cudaSuccess) { --events_live; }
    return status;
}
} // extern "C"

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::puts("SKIP: requires two CUDA devices");
        return 77;
    }
    (void)cudaSetDevice(0);
    const ninfer::ExecutionContext ec({0, 1});
    // The rank contexts own streams independently of the lane transport.
    const int streams_before = streams_live;
    const int events_before  = events_live;
    {
        ninfer::ops::PeerLanes lanes(ec, false);
        const int streams_created = streams_live - streams_before;
        const int events_created  = events_live - events_before;
        if (streams_created != 2 || events_created != 2 * 2 * ninfer::ops::PeerLanes::kSumLanes) {
            std::fprintf(stderr, "normal construction created %d streams, %d events\n",
                         streams_created, events_created);
            ++failures;
        }
    }
    if (streams_live != streams_before || events_live != events_before) {
        std::fprintf(stderr, "normal teardown left %d lane streams, %d lane events\n",
                     streams_live - streams_before, events_live - events_before);
        ++failures;
    }
    // Fail after one stream, after several events on rank 0, at rank 1's stream, at rank 1's first
    // event (rank 0 complete), and at the final event.
    for (const int at : {1, 5, 17, 18, 33}) { expect_failure(ec, at, "startup"); }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " peer_lanes_startup\n";
    return failures == 0 ? 0 : 1;
}
