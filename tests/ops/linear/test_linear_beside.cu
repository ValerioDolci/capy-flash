// ops::linear_beside: the bits of ops::linear at every width of a verification round and at two
// prompt widths, and the order of the stream around it. Its x comes from a kernel that writes late;
// the kernel right before it waits for that one, lets the projection launch and writes a word
// 300 us later. The kernel right behind the projection, a dependent launch, must find the word. The
// same calls from a captured graph, as the engine runs them: there the first rows of the projection
// must have been computed by the time the word is written. Launched one by one it may reach the GPU
// later than that, since the first call of a kernel also loads it.
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/split_bf16.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::direct_bf16_weight;

constexpr long long kLate         = 300'000; // ns
constexpr std::uint32_t kWord     = 0x5A5A1234U;
constexpr std::int32_t kInPlace   = 16; // columns up to which the projection runs beside
constexpr unsigned kCopyThreads   = 256;
constexpr std::uint32_t kNoOutput = 0xFFFFFFFFU;

__device__ void wait_until_late() {
    long long start, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now - start < kLate);
}

// x in place 300 us after the next kernel may launch.
__global__ void late_copy_kernel(const std::uint32_t* from, std::uint32_t* to, std::int64_t words) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    wait_until_late();
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
         i += gridDim.x * blockDim.x) {
        to[i] = from[i];
    }
}

// The word, 300 us after the next kernel may launch, and what the projection's first two output
// words are by then.
__global__ void late_word_kernel(std::uint32_t* word, const std::uint32_t* output,
                                 std::uint32_t* output_by_then) {
    pdl::wait_for_dependencies();
    pdl::trigger_dependents();
    wait_until_late();
    *output_by_then = __ldcv(output);
    *word           = kWord;
}

__global__ void read_word_kernel(const std::uint32_t* word, std::uint32_t* found) {
    pdl::wait_for_dependencies();
    *found = *word;
}

struct Case {
    std::int32_t n, k, t;
    bool graph;
};

int run_case(const Case& c, const Weight& words, const Weight& planes, cudaStream_t stream) {
    const std::string label = "linear_beside [" + std::to_string(c.n) + "," + std::to_string(c.k) +
                              "] T=" + std::to_string(c.t) + (c.graph ? " graph" : "");
    const auto inputs  = static_cast<std::size_t>(c.k) * static_cast<std::size_t>(c.t);
    const auto outputs = static_cast<std::size_t>(c.n) * static_cast<std::size_t>(c.t);
    std::vector<float> values(inputs);
    fill_uniform(values, 91U + static_cast<std::uint32_t>(c.t), -2.0F, 2.0F);
    const DeviceBuffer ready = to_device_bf16(values);
    const DeviceBuffer input(inputs * 2);
    GuardedDeviceBuffer out(outputs * 2), expected(outputs * 2);
    const DeviceBuffer marks = to_device(std::vector<std::uint32_t>{0U, 0U, 0U});
    auto* mark               = static_cast<std::uint32_t*>(marks.p);
    cuda_check(cudaMemset(input.p, 0, inputs * 2), "memset");
    out.fill(0xff);
    const std::size_t needed = ops::linear_workspace_capacity_bytes(
        QType::BF16_SPLIT12, c.n, c.k, ops::LinearPolicy::A16Only, c.t, c.t);
    const DeviceBuffer scratch(std::max<std::size_t>(needed, 256));
    DeviceArena workspace(DeviceSpan{scratch.p, std::max<std::size_t>(needed, 1)});
    const Tensor x(input.p, DType::BF16, {c.k, c.t});
    const Tensor x_ready(ready.p, DType::BF16, {c.k, c.t});
    Tensor result(out.data(), DType::BF16, {c.n, c.t});
    Tensor reference(expected.data(), DType::BF16, {c.n, c.t});
    const auto* first = static_cast<const std::uint32_t*>(out.data());

    const auto launch = [&] {
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{dim3(16), dim3(kCopyThreads), 0, stream}, late_copy_kernel,
            static_cast<const std::uint32_t*>(ready.p), static_cast<std::uint32_t*>(input.p),
            static_cast<std::int64_t>(inputs / 2)));
        CUDA_CHECK(pdl::launch_dependent(pdl::LaunchConfig{dim3(1), dim3(1), 0, stream},
                                         late_word_kernel, mark, first, mark + 1));
        ops::linear_beside(x, planes, result, ops::LinearPolicy::A16Only, workspace, stream);
        CUDA_CHECK(pdl::launch_dependent(pdl::LaunchConfig{dim3(1), dim3(1), 0, stream},
                                         read_word_kernel, mark, mark + 2));
    };
    if (c.graph) {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
        definition.capture(stream, launch);
        executable.instantiate(definition);
        executable.launch(stream);
        cuda_check(cudaStreamSynchronize(stream), "graph");
    } else {
        launch();
    }
    ops::linear(x_ready, words, reference, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");

    int failures     = out.verify_guards(label);
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << label << ": " << what << '\n';
            ++failures;
        }
    };
    const auto got     = from_device<std::uint16_t>(out.data(), outputs);
    const auto want    = from_device<std::uint16_t>(expected.data(), outputs);
    const auto found   = from_device<std::uint32_t>(marks, 3);
    std::uint32_t head = 0;
    std::memcpy(&head, want.data(), sizeof(head));
    check(got == want, "not the bits of linear");
    check(found[2] == kWord, "the next kernel ran before the previous one ended");
    if (c.n == 768 && c.t <= kInPlace) {
        check(!c.graph || found[1] == head, "computed behind the previous kernel, not beside it");
    } else {
        check(found[1] == kNoOutput, "computed beside the kernel that it follows");
    }
    std::cout << (failures ? "FAIL " : "ok   ") << label << '\n';
    return failures;
}

int run_shape(std::int32_t n, std::int32_t k, const std::vector<std::int32_t>& widths,
              cudaStream_t stream) {
    const DeviceWeight weight(make_patterned(n, k, 7U));
    const Weight words = weight.view();
    const DeviceBuffer rows(static_cast<std::size_t>(n) * sizeof(ops::SplitBf16Row));
    auto* row                     = static_cast<ops::SplitBf16Row*>(rows.p);
    const std::int64_t exceptions = ops::split_bf16_measure(words, row);
    const std::size_t bytes       = ops::split_bf16_bytes(n, k, exceptions);
    const DeviceBuffer storage(bytes);
    const ops::SplitBf16 split = ops::split_bf16_pack(words, row, storage.p);
    Weight planes              = words;
    planes.qtype               = QType::BF16_SPLIT12;
    planes.layout              = QuantLayout::SplitPlanes;
    planes.payload             = storage.p;
    planes.payload_bytes       = bytes;
    planes.qdata               = split.high;
    planes.qhigh               = split.low;
    planes.scales              = split.rows;
    planes.exceptions          = split.exceptions;
    int failures               = 0;
    for (const std::int32_t t : widths) {
        for (const bool graph : {false, true}) {
            failures += run_case({n, k, t, graph}, words, planes, stream);
        }
    }
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        cudaStream_t stream;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        int failures = run_shape(
            768, 3072, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 400}, stream);
        failures += run_shape(3072, 768, {1, 4}, stream);
        cuda_check(cudaStreamDestroy(stream), "stream");
        std::cout << (failures == 0 ? "OK" : "FAIL") << " linear beside the previous kernel\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "linear beside: " << error.what() << '\n';
        return 1;
    }
}
