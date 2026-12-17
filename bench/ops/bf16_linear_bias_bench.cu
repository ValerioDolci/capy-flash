// BF16 Linear with a bias (ops::linear with its bias operand) at the Inkling 2 vision tower's four
// biased projections (q|k|v [3072,1024], output [1024,1024], fc1 [4096,1024], fc2 [1024,4096]) over
// its row counts T = 1 + P. Arm A = the bias-free generic BF16 route (launch_bf16_generic), arm B =
// the public Op with the bias; arms alternate A B B A per repetition, each sample one captured call
// after an L2 flush. Reports the median time per call and its math rate.
//   ./ninfer_bf16_linear_bias_bench [--tokens T]... [--shape LABEL]... [--repeats N]
#include "core/weight.h"
#include "direct_bf16_weight.cuh"
#include "ninfer/ops/linear.h"
#include "ninfer_bench_common.h"
#include "ops/linear/bf16/bf16_shapes.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

struct Shape {
    const char* label;
    std::int32_t n, k;
};

const Shape kShapes[]{
    {"qkv", 3072, 1024},
    {"output", 1024, 1024},
    {"fc1", 4096, 1024},
    {"fc2", 1024, 4096},
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void run(const Shape& shape, const std::vector<int>& token_counts, int repeats) {
    const DirectBf16Weight weight = make_direct_bf16_weight(shape.n, shape.k, 0x51U);
    const DeviceBuffer bias       = make_bf16(static_cast<std::size_t>(shape.n), 11U);
    const int max_t               = *std::max_element(token_counts.begin(), token_counts.end());
    DeviceBuffer x = make_bf16(static_cast<std::size_t>(shape.k) * max_t, 7U, -1.0F, 1.0F);
    DeviceBuffer out_a(static_cast<std::size_t>(shape.n) * max_t * 2);
    DeviceBuffer out_b(static_cast<std::size_t>(shape.n) * max_t * 2);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    L2FlushBuffer flush(std::size_t{128} << 20);
    const Tensor tbias(bias.p, DType::BF16, {shape.n});

    for (const int tokens : token_counts) {
        const Tensor tx(x.p, DType::BF16, {shape.k, tokens});
        Tensor ta(out_a.p, DType::BF16, {shape.n, tokens});
        Tensor tb(out_b.p, DType::BF16, {shape.n, tokens});
        TimedGraph generic, biased;
        generic.capture(stream, [&](cudaStream_t s) {
            ops::detail::launch_bf16_generic(tx, weight.weight, ta, s);
        });
        biased.capture(stream,
                       [&](cudaStream_t s) { ops::linear(tx, weight.weight, tbias, tb, s); });
        const auto time = [&](const TimedGraph& g) {
            return measure_cold_graph(g, flush, stream, 3, 20).median_us;
        };
        std::vector<double> a, b;
        for (int r = 0; r < repeats; ++r) {
            a.push_back(time(generic));
            b.push_back(time(biased));
            b.push_back(time(biased));
            a.push_back(time(generic));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const double ma = median(a), mb = median(b);
        const double flops = 2.0 * shape.n * shape.k * static_cast<double>(tokens);
        std::printf("%-6s [%4d,%4d] T=%-5d  generic %9.2f us  bias %9.2f us  x%.2f  "
                    "bias %6.1f TFLOP/s\n",
                    shape.label, shape.n, shape.k, tokens, ma, mb, ma / mb, flops / mb / 1.0e6);
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    std::vector<int> tokens;
    std::vector<std::string> only;
    int repeats = 3;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) {
            tokens.push_back(std::atoi(argv[++i]));
        } else if (!std::strcmp(argv[i], "--shape") && i + 1 < argc) {
            only.emplace_back(argv[++i]);
        } else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) {
            repeats = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--tokens T]... [--shape LABEL]... [--repeats N]\n",
                         argv[0]);
            return 2;
        }
    }
    // One image of 16, 1024 and 4096 patches.
    if (tokens.empty()) { tokens = {17, 1025, 4097}; }
    if (repeats <= 0 || std::any_of(tokens.begin(), tokens.end(), [](int t) { return t <= 0; })) {
        return 2;
    }
    for (const Shape& shape : kShapes) {
        if (!only.empty() && std::find(only.begin(), only.end(), shape.label) == only.end())
            continue;
        run(shape, tokens, repeats);
    }
    return 0;
}
