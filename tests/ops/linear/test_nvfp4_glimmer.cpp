// NVFP4 problems at hidden 6656 (FFN 19968; 32/2 attention heads of 128): the two-device rank
// shapes and the one-device parents. Every registered route against the float64 Linear oracle at
// its boundaries and inside, with graph replay at a few widths, and the workspace envelopes
// (oracle). On the two-device shapes, column t of a call over T <= 16 columns has the bits of
// column t computed alone, under every policy (columns): decode, verification of up to 15 drafts,
// up to 16 batched lanes and prefill blocks of up to 16 tokens give a token the same bits.
// The decode widths run as programmatic dependents of the kernel before them (chain): a call that
// reads the output of the call before it, launched right after it on a stream and in a captured
// graph, has the bits of the same call made once the host has seen the first one finish. digest
// prints a hash of every output at the widths of every route under every policy, to compare two
// builds of the library.
//
// Usage: ninfer_linear_nvfp4_glimmer_test [oracle|columns|chain|digest] [NxK]
//        (oracle, columns and chain without arguments)
#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::test::linear;

struct GlimmerShape {
    std::int32_t n, k;
    std::uint32_t seed;
    bool allow_a4; // the FFN problems: AllowA4 projections
    bool two_device;
};

constexpr GlimmerShape kShapes[] = {
    // Two-device rank shapes.
    {4352, 6656, 801U, false, true},
    {6656, 2048, 803U, false, true},
    {19968, 6656, 805U, true, true},
    {6656, 9984, 807U, true, true},
    {2048, 6656, 809U, false, true},
    {1024, 6656, 811U, false, true},
    {6656, 33280, 813U, false, true},
    // One-device parents.
    {8704, 6656, 815U, false, false},
    {6656, 4096, 817U, false, false},
    {39936, 6656, 819U, false, false},
    {6656, 19968, 821U, false, false},
    {4096, 6656, 823U, false, false},
};

std::string shape_name(const GlimmerShape& shape) {
    return std::to_string(shape.n) + "x" + std::to_string(shape.k);
}

int run_oracle(const GlimmerShape& shape) {
    std::vector<Invocation> a16;
    for (int t : {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 128, 129, 300})
        a16.push_back({t});
    for (int t : {1, 16, 17, 65})
        a16.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    a16.push_back({1, CallForm::A16Convenience});
    a16.push_back({17, CallForm::Policy, ops::LinearPolicy::AllowA8});
    int failures = run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                             {shape.n, shape.k, shape.seed, Comparison::Sampled, true, a16});
    if (shape.allow_a4) {
        std::vector<Invocation> a4;
        for (int t : {1,   8,   16,  17,  18,  31,  32,  33,  64,  65,  128,
                      129, 255, 256, 257, 512, 640, 641, 768, 769, 1024})
            a4.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4});
        for (int t : {1, 16}) a4.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4Decode});
        for (int t : {16, 17, 257})
            a4.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4, true});
        failures += run_shape("NVFP4_A4", ActivationCompute::A4, make_nvfp4_weight,
                              {shape.n, shape.k, shape.seed, Comparison::Sampled, true, a4});
    }
    failures += verify_workspace_envelopes(QType::NVFP4, shape.n, shape.k);
    return failures;
}

std::uint16_t to_bf16(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

std::vector<std::uint16_t> download(const void* device, std::size_t count) {
    std::vector<std::uint16_t> host(count);
    if (cudaMemcpy(host.data(), device, count * 2, cudaMemcpyDeviceToHost) != cudaSuccess)
        throw std::runtime_error("columns: download failed");
    return host;
}

// The weight of a shape on the device, with a divisor that is not a power of two, as a checkpoint's
// fl32(1 / weight_scale_2) is: a route that applies 1 / d_w per group rounds differently from one
// that applies it to the sum.
struct DeviceWeight {
    DeviceBuffer payload;
    Weight weight;

    explicit DeviceWeight(const GlimmerShape& shape) {
        const auto packed = make_nvfp4_weight(shape.n, shape.k, shape.seed);
        payload           = DeviceBuffer(packed.payload.size());
        payload.copy_from_host(packed.payload.data(), packed.payload.size());
        weight                      = packed.device_weight(payload.p);
        weight.weight_scale_divisor = 1228.8F;
    }
};

std::vector<std::uint16_t> make_activations(const GlimmerShape& shape, std::int32_t columns) {
    const std::int32_t kMax = columns;
    std::vector<std::uint16_t> xh(static_cast<std::size_t>(shape.k) * kMax);
    // Magnitudes over twelve binades, so that the FP32 sums are inexact and a change of summation
    // order shows in the BF16 outputs (values of one binade sum exactly in many orders).
    std::uint32_t state = shape.seed * 2654435761U + 1U;
    for (auto& value : xh) {
        state                 = state * 1664525U + 1013904223U;
        const int exponent    = static_cast<int>((state >> 8) % 12U) - 10;
        const float mantissa  = 1.0F + static_cast<float>((state >> 16) & 127U) / 128.0F;
        const float magnitude = std::ldexp(mantissa, exponent);
        value                 = to_bf16((state & 1U) ? -magnitude : magnitude);
    }
    // The fixture's weights repeat every 128 columns (make_nvfp4_weight: codes and scales affine in
    // the coordinate, moduli 16 and 8), so a pair of large opposite values 128 * m columns apart
    // cancels exactly in real arithmetic for every row. In FP32 the running sum is large between
    // the two, and how much of the small terms it absorbs depends on the summation order: a change
    // of order then shows in most BF16 outputs instead of in a rare rounding tie.
    for (std::int32_t t = 0; t < kMax; ++t) {
        const std::uint16_t big    = to_bf16(4096.0F * (1.0F + static_cast<float>(t) / 64.0F));
        const std::int32_t periods = shape.k / 128;
        for (const auto [first, apart] :
             {std::pair{5 + 3 * t, periods / 2}, std::pair{shape.k / 4 + t, periods / 3},
              std::pair{shape.k / 2 - t, periods / 4}}) {
            const std::size_t column                     = static_cast<std::size_t>(t) * shape.k;
            const std::int32_t second                    = first + 128 * apart;
            xh[column + static_cast<std::size_t>(first)] = big;
            xh[column + static_cast<std::size_t>(second)] =
                static_cast<std::uint16_t>(big ^ 0x8000U);
        }
    }
    return xh;
}

int run_columns(const GlimmerShape& shape) {
    constexpr std::int32_t kMax = 16;
    const DeviceWeight device(shape);
    const Weight& weight = device.weight;
    const auto xh        = make_activations(shape, kMax);
    DeviceBuffer x(xh.size() * 2), out(static_cast<std::size_t>(shape.n) * kMax * 2);
    x.copy_from_host(xh.data(), xh.size() * 2);
    std::vector<ops::LinearPolicy> policies{ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8};
    if (shape.allow_a4) {
        policies.push_back(ops::LinearPolicy::AllowA4);
        policies.push_back(ops::LinearPolicy::AllowA4Decode);
    }
    DeviceArena workspace(std::max<std::size_t>(
        256, ops::linear_workspace_capacity_bytes(QType::NVFP4, shape.n, shape.k,
                                                  ops::LinearPolicy::AllowA4, 1, kMax)));
    const auto call = [&](std::int32_t first, std::int32_t tokens, ops::LinearPolicy policy) {
        Tensor tx(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(first) * shape.k,
                  DType::BF16, {shape.k, tokens});
        Tensor to(out.p, DType::BF16, {shape.n, tokens});
        ops::linear(tx, weight, to, policy, workspace, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess)
            throw std::runtime_error("columns: launch failed");
        return download(out.p, static_cast<std::size_t>(shape.n) * tokens);
    };
    // The reference: each column alone under A16Only.
    std::vector<std::vector<std::uint16_t>> alone;
    for (std::int32_t t = 0; t < kMax; ++t) alone.push_back(call(t, 1, ops::LinearPolicy::A16Only));
    int failures = 0;
    for (const auto policy : policies) {
        for (std::int32_t tokens = 1; tokens <= kMax; ++tokens) {
            const auto got = call(0, tokens, policy);
            for (std::int32_t t = 0; t < tokens; ++t) {
                if (!std::equal(alone[t].begin(), alone[t].end(),
                                got.begin() + static_cast<std::ptrdiff_t>(t) * shape.n)) {
                    std::cerr << "columns " << shape_name(shape) << " policy "
                              << static_cast<int>(policy) << " T=" << tokens << ": column " << t
                              << " differs from the same column alone\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    return failures;
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

std::uint64_t fnv1a(const std::vector<std::uint16_t>& values) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const std::uint16_t value : values) {
        for (const unsigned byte : {value & 0xffU, static_cast<unsigned>(value) >> 8U}) {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

// A consumer whose input is the output of the producer called right before it on the stream (a
// layer's projection into the next one at decode widths). The intermediate buffer holds large
// values before each run, so a consumer that read it before the producer finished would differ.
// Under: separate calls with the host waiting for each, the two calls on one stream, and the two
// calls captured into a graph and replayed.
int run_chain(const GlimmerShape& producer, const GlimmerShape& consumer) {
    if (producer.n != consumer.k) throw std::logic_error("chain: shapes do not compose");
    const DeviceWeight first(producer), second(consumer);
    const auto xh = make_activations(producer, 16);
    DeviceBuffer x(xh.size() * 2), mid(static_cast<std::size_t>(producer.n) * 16 * 2),
        out(static_cast<std::size_t>(consumer.n) * 16 * 2);
    x.copy_from_host(xh.data(), xh.size() * 2);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "chain: stream");
    DeviceArena workspace(256);
    int failures = 0;
    try {
        for (const std::int32_t tokens : {1, 2, 8, 9, 16}) {
            Tensor tx(x.p, DType::BF16, {producer.k, tokens});
            Tensor tm(mid.p, DType::BF16, {producer.n, tokens});
            Tensor to(out.p, DType::BF16, {consumer.n, tokens});
            const std::size_t mid_bytes = static_cast<std::size_t>(producer.n) * tokens * 2;
            const auto calls            = [&](bool host_wait) {
                check(cudaMemsetAsync(mid.p, 0x7f, mid_bytes, stream), "chain: memset");
                ops::linear(tx, first.weight, tm, ops::LinearPolicy::A16Only, workspace, stream);
                if (host_wait) check(cudaStreamSynchronize(stream), "chain: producer");
                ops::linear(tm, second.weight, to, ops::LinearPolicy::A16Only, workspace, stream);
            };
            const auto result = [&] {
                check(cudaStreamSynchronize(stream), "chain: consumer");
                return download(out.p, static_cast<std::size_t>(consumer.n) * tokens);
            };
            calls(true);
            const auto reference = result();
            calls(false);
            const auto streamed  = result();
            cudaGraph_t graph    = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                  "chain: capture");
            calls(false);
            check(cudaStreamEndCapture(stream, &graph), "chain: end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "chain: instantiate");
            std::vector<std::uint16_t> replayed;
            for (int replay = 0; replay < 3; ++replay) {
                check(cudaGraphLaunch(exec, stream), "chain: replay");
                replayed = result();
                if (replayed != reference) break;
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            for (const auto& [label, got] :
                 {std::pair<const char*, const std::vector<std::uint16_t>*>{"stream", &streamed},
                  std::pair<const char*, const std::vector<std::uint16_t>*>{"graph", &replayed}}) {
                if (*got != reference) {
                    std::cerr << "chain " << shape_name(producer) << " -> " << shape_name(consumer)
                              << " T=" << tokens << " (" << label
                              << "): differs from the calls with the host waiting in between\n";
                    ++failures;
                }
            }
        }
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }
    cudaStreamDestroy(stream);
    return failures;
}

// One line per output: shape, policy, width, FNV-1a of the BF16 output bits; the widths of every
// route (A16 GEMV, SIMT, sliced-K and MMA tiles, A4 MMA and TMA tiles).
void run_digest(const GlimmerShape& shape) {
    constexpr std::int32_t kWidths[] = {1,  2,  3,  4,  5,   6,   7,   8,   9,   10,
                                        11, 12, 13, 14, 15,  16,  17,  24,  32,  33,
                                        48, 64, 65, 96, 128, 129, 256, 300, 641, 769};
    constexpr std::int32_t kMax      = 769;
    const DeviceWeight device(shape);
    const auto xh = make_activations(shape, kMax);
    DeviceBuffer x(xh.size() * 2), out(static_cast<std::size_t>(shape.n) * kMax * 2);
    x.copy_from_host(xh.data(), xh.size() * 2);
    DeviceArena workspace(std::max<std::size_t>(
        256, ops::linear_workspace_capacity_bytes(QType::NVFP4, shape.n, shape.k,
                                                  ops::LinearPolicy::AllowA4, 1, kMax)));
    std::vector<ops::LinearPolicy> policies{ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8};
    if (shape.allow_a4) {
        policies.push_back(ops::LinearPolicy::AllowA4);
        policies.push_back(ops::LinearPolicy::AllowA4Decode);
    }
    for (const auto policy : policies) {
        for (const std::int32_t tokens : kWidths) {
            Tensor tx(x.p, DType::BF16, {shape.k, tokens});
            Tensor to(out.p, DType::BF16, {shape.n, tokens});
            ops::linear(tx, device.weight, to, policy, workspace, nullptr);
            check(cudaDeviceSynchronize(), "digest: launch");
            std::cout << "digest " << shape_name(shape) << " policy " << static_cast<int>(policy)
                      << " T=" << tokens << ' ' << std::hex
                      << fnv1a(download(out.p, static_cast<std::size_t>(shape.n) * tokens))
                      << std::dec << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (!cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::string mode, only;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "oracle" || arg == "columns" || arg == "chain" || arg == "digest")
            mode = arg;
        else
            only = arg;
    }
    try {
        int failures = 0, run = 0;
        for (const auto& shape : kShapes) {
            if (!only.empty() && only != shape_name(shape)) continue;
            ++run;
            if (mode.empty() || mode == "oracle") failures += run_oracle(shape);
            if ((mode.empty() || mode == "columns") && shape.two_device)
                failures += run_columns(shape);
            if (mode == "digest") run_digest(shape);
            // The shape as the producer of every two-device consumer of its output.
            if ((mode.empty() || mode == "chain") && shape.two_device) {
                for (const auto& consumer : kShapes) {
                    if (consumer.two_device && consumer.k == shape.n)
                        failures += run_chain(shape, consumer);
                }
            }
        }
        if (run == 0) {
            std::cerr << "unknown shape " << only << '\n';
            return 2;
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4 hidden-6656 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4 hidden-6656 Linear: " << error.what() << '\n';
        return 1;
    }
}
