// Public-Op benchmark for rope_axial_2d (axial 2-D RoPE of the Inkling 2 vision tower, in place) on
// the q and k views of the tower's q|k|v parent [3072,T]: 16 heads of 64 features each, token
// stride 3072 elements, T = 1 + P rows (the class token at (0,0), then a square grid of P patches
// at their 1-based row and column).
//   ./ninfer_rope_axial_2d_bench [--patches P[,P...]]   (P a square: 16, 1024, 4096, 16384)
#include "ninfer/ops/rope.h"
#include "ninfer_bench_common.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::bench;

namespace {

constexpr std::int32_t kHeadDim = 64;
constexpr std::int32_t kHeads   = 16;
constexpr std::int32_t kPlane   = kHeadDim * kHeads; // one q, k or v row of a token
constexpr float kTheta          = 10'000.0F;

std::vector<int> parse_csv(const char* value) {
    std::vector<int> values;
    const std::string text(value);
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t end  = text.find(',', begin);
        const std::string part = text.substr(begin, end == std::string::npos ? end : end - begin);
        const int parsed       = std::stoi(part);
        if (parsed <= 0) { throw std::invalid_argument("patch counts must be positive"); }
        values.push_back(parsed);
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    if (values.empty()) { throw std::invalid_argument("empty patch list"); }
    return values;
}

// Axis-major [T,2]: positions[t] the row (height), positions[T + t] the column (width).
DeviceBuffer grid_positions(int side) {
    const int tokens = 1 + side * side;
    std::vector<std::int32_t> host(static_cast<std::size_t>(2) * tokens, 0);
    for (int patch = 0; patch < side * side; ++patch) {
        host[static_cast<std::size_t>(1 + patch)]          = 1 + patch / side;
        host[static_cast<std::size_t>(tokens + 1 + patch)] = 1 + patch % side;
    }
    DeviceBuffer device(host.size() * sizeof(std::int32_t));
    CUDA_CHECK(cudaMemcpy(device.p, host.data(), device.bytes, cudaMemcpyHostToDevice));
    return device;
}

void run(int patches) {
    const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(patches))));
    if (side * side != patches) { throw std::invalid_argument("P must be a square"); }
    const std::int32_t tokens = 1 + patches;
    DeviceBuffer positions    = grid_positions(side);
    DeviceBuffer qkv          = make_bf16(static_cast<std::size_t>(3) * kPlane * tokens, 103U);
    SavedBuffer initial(qkv);
    const auto restore = [&](cudaStream_t stream) { initial.restore(stream); };
    auto* base         = static_cast<std::uint16_t*>(qkv.p);
    Tensor tpos(positions.p, DType::I32, {tokens, 2});
    Tensor tq(base, DType::BF16, {kHeadDim, kHeads, tokens});
    Tensor tk(base + kPlane, DType::BF16, {kHeadDim, kHeads, tokens});
    tq.nb[2] = tk.nb[2] = static_cast<std::int64_t>(3) * kPlane * 2;
    // q and k read and written, positions read.
    const double bytes  = 2.0 * 2.0 * kPlane * 2.0 * tokens + 8.0 * tokens;
    const Result result = bench_loop_prepared(
        restore, [&](cudaStream_t stream) { ops::rope_axial_2d(tpos, kTheta, tq, tk, stream); },
        bytes);
    char tag[64];
    std::snprintf(tag, sizeof(tag), "rope_axial_2d T=%d", tokens);
    print_result(tag, result);
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    std::vector<int> patches;
    try {
        for (int i = 1; i < argc; ++i) {
            if (!std::strcmp(argv[i], "--patches") && i + 1 < argc) {
                patches = parse_csv(argv[++i]);
            } else {
                std::fprintf(stderr, "usage: %s [--patches P[,P...]]\n", argv[0]);
                return 2;
            }
        }
        if (patches.empty()) { patches = {16, 1024, 4096, 16384}; }
        for (const int p : patches) { run(p); }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "ninfer_rope_axial_2d_bench: %s\n", error.what());
        return 1;
    }
    return 0;
}
