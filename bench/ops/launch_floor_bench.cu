// The fixed cost of a launch for the Op budget rule t <= B / 684 GB/s + c: an empty kernel timed
// as the Op benchmarks time an Op (one CUDA Graph replay between two events, cold and warm L2),
// and the marginal cost of one more empty kernel in a captured chain, plain and as programmatic
// dependent launches (the form the decode Ops use inside a model graph).
#include "ninfer_bench_common.h"
#include "ops/common/pdl_launch.cuh"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

__global__ void empty_kernel() {}

__global__ void empty_dependent_kernel() { ops::detail::pdl_enter(); }

struct Shape {
    const char* name;
    unsigned blocks;
    unsigned threads;
};

void launch_chain(cudaStream_t stream, const Shape& shape, int kernels, bool dependent) {
    for (int i = 0; i < kernels; ++i) {
        if (dependent) {
            ops::detail::launch_maybe_dependent(true, dim3(shape.blocks), dim3(shape.threads), 0,
                                                stream, empty_dependent_kernel);
        } else {
            empty_kernel<<<shape.blocks, shape.threads, 0, stream>>>();
            CUDA_CHECK(cudaGetLastError());
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    int repeat = 2000;
    int warmup = 200;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string arg = argv[i];
        if (arg == "--repeat") { repeat = std::atoi(argv[i + 1]); }
        if (arg == "--warmup") { warmup = std::atoi(argv[i + 1]); }
    }
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    L2FlushBuffer flush(std::size_t{256} << 20);

    const std::vector<Shape> shapes{
        {"1x32", 1, 32},
        {"sms x256", static_cast<unsigned>(props.multiProcessorCount), 256},
    };
    std::printf("device %s, %d SMs, repeat %d, warmup %d\n", props.name, props.multiProcessorCount,
                repeat, warmup);
    std::printf("shape,launch,kernels,cache,median_us,min_us,p95_us\n");
    for (const Shape& shape : shapes) {
        for (const bool dependent : {false, true}) {
            for (const int kernels : {1, 2, 8, 32}) {
                TimedGraph graph;
                graph.capture(stream,
                              [&](cudaStream_t s) { launch_chain(s, shape, kernels, dependent); });
                for (const bool cold : {true, false}) {
                    if (!cold && kernels != 1) { continue; }
                    const ColdTiming timing =
                        cold ? measure_cold_graph(graph, flush, stream, warmup, repeat)
                             : measure_graph(graph, stream, warmup, repeat);
                    std::printf("%s,%s,%d,%s,%.3f,%.3f,%.3f\n", shape.name,
                                dependent ? "pdl" : "plain", kernels, cold ? "cold" : "warm",
                                timing.median_us, timing.min_us, timing.p95_us);
                }
            }
        }
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
