// The Qwen family's Programs plan up to kMaximumConcurrency requests: an Engine asked for more is
// refused before its weights load (no WeightsMaterialize phase begins), and the message gives the
// range. Needs NINFER_TEST_QWEN4_ARTIFACT (any Qwen artifact: the refusal comes before its weights;
// the synthetic one of tools/capy_flash/make_test_artifact.sh is enough) and a CUDA device; skips
// (77) otherwise.

#include "ninfer/engine.h"

#include <cuda_runtime.h>

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

int main() {
    const char* artifact = std::getenv("NINFER_TEST_QWEN4_ARTIFACT");
    if (artifact == nullptr) {
        std::cout << "skip: NINFER_TEST_QWEN4_ARTIFACT is not set\n";
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::cout << "skip: a CUDA device is required\n";
        return 77;
    }
    ninfer::EngineOptions options;
    options.artifact_path             = artifact;
    options.max_context               = 4096;
    options.kv_capacity               = ninfer::KvCapacityPolicy::explicit_capacity(4096);
    options.max_concurrency           = ninfer::kMaximumConcurrency + 1;
    options.max_pending_requests      = 1;
    bool weights_began                = false;
    options.startup_observer.callback = [&](const ninfer::StartupEvent& event) {
        if (event.phase == ninfer::StartupPhase::WeightsMaterialize) { weights_began = true; }
    };
    std::string message;
    try {
        ninfer::Engine engine(options);
        std::cerr << "FAIL: an Engine of " << options.max_concurrency << " requests started\n";
        return 1;
    } catch (const std::exception& error) { message = error.what(); }
    std::cout << "refused: " << message << '\n';
    int failures = 0;
    if (message.find("[1,8]") == std::string::npos) {
        std::cerr << "FAIL: the refusal does not give the range [1,8]\n";
        ++failures;
    }
    if (weights_began) {
        std::cerr << "FAIL: refused only after the weights began loading\n";
        ++failures;
    }
    if (failures != 0) { return 1; }
    std::cout << "OK qwen concurrency ceiling, refused before the weights\n";
    return 0;
}
