// Public-Op benchmark for scaled_residual_add (LayerScale residual update, in place) at the Inkling
// 2 vision tower's width D = 1024 over its row counts T = 1 + P (the class token and P patches).
// --control keeps the payload (gamma, update and x read, x written) with minimal bitwise work.
#include "ninfer/ops/scaled_residual_add.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

__global__ void scaled_residual_add_payload_control(const unsigned int* gamma, const uint4* update,
                                                    uint4* x, std::int64_t packs,
                                                    std::int32_t row_packs) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const unsigned int g = gamma[i % row_packs];
        const uint4 u        = update[i];
        uint4 value          = x[i];
        value.x ^= u.x ^ g;
        value.y ^= u.y ^ g;
        value.z ^= u.z ^ g;
        value.w ^= u.w ^ g;
        x[i] = value;
    }
}

std::vector<int> parse_tokens(const char* raw) {
    std::vector<int> result;
    const std::string text(raw);
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t end  = text.find(',', begin);
        const std::string item = text.substr(begin, end == std::string::npos ? end : end - begin);
        const int value        = std::stoi(item);
        if (value <= 0) { throw std::invalid_argument("tokens must be positive"); }
        result.push_back(value);
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    if (result.empty()) { throw std::invalid_argument("tokens must not be empty"); }
    return result;
}

void run(int d, int tokens, bool control) {
    const std::size_t n = static_cast<std::size_t>(d) * static_cast<std::size_t>(tokens);
    DeviceBuffer gamma  = make_bf16(static_cast<std::size_t>(d), 107U, 0.0F, 0.2F);
    DeviceBuffer update = make_bf16(n, 101U);
    DeviceBuffer x      = make_bf16(n, 103U);
    SavedBuffer initial(x);
    const auto restore = [&](cudaStream_t stream) { initial.restore(stream); };
    Tensor tg(gamma.p, DType::BF16, {d});
    Tensor tu(update.p, DType::BF16, {d, tokens});
    Tensor tx(x.p, DType::BF16, {d, tokens});

    const Result result = bench_loop_prepared(
        restore,
        [&](cudaStream_t stream) {
            if (control) {
                constexpr int block   = 256;
                constexpr int maxGrid = 4096;
                const auto packs      = static_cast<std::int64_t>(n / 8);
                const int grid        = static_cast<int>(std::min<std::int64_t>(
                    maxGrid, std::max<std::int64_t>(1, (packs + block - 1) / block)));
                scaled_residual_add_payload_control<<<grid, block, 0, stream>>>(
                    static_cast<const unsigned int*>(gamma.p), static_cast<const uint4*>(update.p),
                    static_cast<uint4*>(x.p), packs, d / 8);
            } else {
                ops::scaled_residual_add(tg, tu, tx, stream);
            }
        },
        static_cast<double>(n) * 6.0 + static_cast<double>(d) * 2.0);

    char tag[96];
    std::snprintf(tag, sizeof(tag), "%s [%d,%-5d]", control ? "control" : "scaled_residual_add", d,
                  tokens);
    print_result(tag, result);
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }

    int d = 1024;
    std::vector<int> tokens;
    bool control = false;
    try {
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--d") && i + 1 < argc) {
                d = std::atoi(argv[++i]);
            } else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) {
                tokens = parse_tokens(argv[++i]);
            } else if (!std::strcmp(argv[i], "--control")) {
                control = true;
            } else {
                std::fprintf(stderr, "usage: %s [--d D] [--tokens T[,T...]] [--control]\n",
                             argv[0]);
                return 2;
            }
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
    if (d <= 0 || (control && d % 8 != 0)) {
        std::fprintf(stderr, "D must be positive (a multiple of 8 with --control)\n");
        return 2;
    }
    // One image of 16, 1024, 4096 and 16384 patches (4, 256, 1024 and 4096 merged tokens).
    if (tokens.empty()) { tokens = {17, 1025, 4097, 16385}; }
    for (const int tokens_value : tokens) { run(d, tokens_value, control); }
    return 0;
}
