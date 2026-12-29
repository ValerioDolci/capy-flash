// moe_sigmoid_route on the Mistral 5 Nano router (H 3072, E 512, k 10, scale 3.16) at prefill
// widths, where the wide route (src/ops/moe_sigmoid_route/wide.cu) runs.
//
// Bits: every column of a wide call equals the same column computed by calls of at most 100
// columns (the per-column routes), masked lane columns included, also in a captured graph and,
// with two devices, on device 1. Oracle (the criterion of tests/ops/test_moe_sigmoid_route.cpp):
// logits, scores and keys in FP64 from the represented inputs; ids distinct and in [0,E); every
// chosen key >= the FP64 k-th key - key_bound and keys non-increasing within key_bound, with
//   key_bound = 2 * H * 2^-24 * max_e sum_i |router[e,i] x[i]| / 4 + 8 * 2^-24 * (1 + max |key|);
// weights within scale * (key_bound / S + s_j k key_bound / S^2) + (k + 4) FP32 roundings of the
// FP64 weights over the Op's ids. The oracle runs on every column up to T = 512 and on every 16th
// column beyond. BF16 router: over the router rounded to BF16, both kinds of call give the bits of
// the wide call over its FP32 copy. NINFER_ROUTE_BENCH=1 adds the time of a T = 8192 call (median
// of 20) and of the same columns through calls of 127 columns, with either router.
#include "core/device.h"
#include "ninfer/ops/moe_sigmoid_route.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kHidden  = 3072;
constexpr int kExperts = 512;
constexpr int kTopK    = 10;
constexpr float kScale = 3.16F;

struct Inputs {
    std::vector<float> x;      // [T][H], BF16 values
    std::vector<float> router; // [E][H]
    std::vector<float> bias;   // [E]
};

Inputs make_inputs(int tokens, std::uint32_t seed) {
    Inputs in;
    in.x.resize(static_cast<std::size_t>(kHidden) * tokens);
    in.router.resize(static_cast<std::size_t>(kExperts) * kHidden);
    in.bias.resize(kExperts);
    fill_uniform(in.x, seed, -1.7F, 1.7F);
    round_to_bf16(in.x);
    const float a = 3.5F / std::sqrt(static_cast<float>(kHidden));
    fill_uniform(in.router, seed + 1, -a, a);
    fill_uniform(in.bias, seed + 2, -0.5F, 0.5F);
    // Exact FP32 key ties: identical rows and biases, one pair chosen whole (large bias), one pair
    // straddling the cut, so only its lower id may be chosen.
    const auto copy_row = [&](int from, int to) {
        std::copy_n(in.router.begin() + static_cast<std::ptrdiff_t>(from) * kHidden, kHidden,
                    in.router.begin() + static_cast<std::ptrdiff_t>(to) * kHidden);
    };
    copy_row(33, 300);
    in.bias[33] = in.bias[300] = 20.0F;
    copy_row(70, 470);
    in.bias[70] = in.bias[470] = 10.0F;
    for (int e = 100, above = 2; above < kTopK - 1; e += 37, ++above) { in.bias[e] = 15.0F; }
    return in;
}

struct Outputs {
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

struct Device {
    GuardedDeviceBuffer x, router, bias, ids, weights, valid;
    DType router_type;
    cudaStream_t stream = nullptr;

    // `router_type`: the type the router is stored in; BF16 rounds it.
    Device(const Inputs& in, int tokens, const std::vector<std::int32_t>& lanes,
           DType router_type = DType::FP32)
        : x(static_cast<std::size_t>(kHidden) * tokens * 2),
          router(in.router.size() * (router_type == DType::BF16 ? 2 : 4)), bias(in.bias.size() * 4),
          ids(static_cast<std::size_t>(kTopK) * tokens * 4),
          weights(static_cast<std::size_t>(kTopK) * tokens * 4),
          valid(std::max<std::size_t>(lanes.size(), 1) * 4), router_type(router_type) {
        std::vector<std::uint16_t> bits(in.x.size());
        for (std::size_t i = 0; i < bits.size(); ++i) { bits[i] = f32_to_bf16(in.x[i]); }
        x.copy_from_host(bits.data(), x.bytes());
        if (router_type == DType::BF16) {
            bits.resize(in.router.size());
            std::transform(in.router.begin(), in.router.end(), bits.begin(), f32_to_bf16);
            router.copy_from_host(bits.data(), router.bytes());
        } else {
            router.copy_from_host(in.router.data(), router.bytes());
        }
        bias.copy_from_host(in.bias.data(), bias.bytes());
        if (!lanes.empty()) { valid.copy_from_host(lanes.data(), lanes.size() * 4); }
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }

    ~Device() { cudaStreamDestroy(stream); }

    // Columns [first, first + count) of the call, as a call of `count` columns.
    void route(int first, int count, const std::vector<std::int32_t>& lanes) {
        Tensor tx(static_cast<std::uint16_t*>(x.data()) + static_cast<std::size_t>(first) * kHidden,
                  DType::BF16, {kHidden, count});
        Tensor trouter(router.data(), router_type, {kHidden, kExperts});
        Tensor tbias(bias.data(), DType::FP32, {kExperts});
        Tensor tids(static_cast<std::int32_t*>(ids.data()) +
                        static_cast<std::size_t>(first) * kTopK,
                    DType::I32, {kTopK, count});
        Tensor tweights(static_cast<float*>(weights.data()) +
                            static_cast<std::size_t>(first) * kTopK,
                        DType::FP32, {kTopK, count});
        Tensor tvalid(valid.data(), DType::I32,
                      {std::max<std::int32_t>(static_cast<std::int32_t>(lanes.size()), 1)});
        ops::moe_sigmoid_route(tx, trouter, tbias, kTopK, kScale, tids, tweights, stream,
                               lanes.empty() ? nullptr : &tvalid);
    }

    Outputs read(int tokens, const std::string& label) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Outputs out;
        out.ids = from_device<std::int32_t>(ids.data(), static_cast<std::size_t>(kTopK) * tokens);
        out.weights = from_device<float>(weights.data(), static_cast<std::size_t>(kTopK) * tokens);
        const int guards = x.verify_guards(label + " x") + router.verify_guards(label + " router") +
                           bias.verify_guards(label + " bias") + ids.verify_guards(label + " ids") +
                           weights.verify_guards(label + " weights") +
                           valid.verify_guards(label + " valid");
        if (guards != 0) { throw std::runtime_error(label + ": guard overwritten"); }
        return out;
    }

    void clear() {
        ids.fill(0x7f);
        weights.fill(0x7f);
    }
};

// The whole call at once, plainly or replayed from a captured graph.
Outputs run_wide(Device& d, int tokens, const std::vector<std::int32_t>& lanes, bool graph,
                 const std::string& label) {
    d.clear();
    if (graph) {
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeGlobal));
        d.route(0, tokens, lanes);
        CUDA_CHECK(cudaStreamEndCapture(d.stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, d.stream));
        CUDA_CHECK(cudaStreamSynchronize(d.stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
    } else {
        d.route(0, tokens, lanes);
    }
    return d.read(tokens, label);
}

// The same columns through calls of at most `width` columns (one lane's columns per call when
// masked, so that every call sees its lane's valid count at the same column offsets).
Outputs run_narrow(Device& d, int tokens, const std::vector<std::int32_t>& lanes, int width,
                   const std::string& label) {
    d.clear();
    if (lanes.empty()) {
        for (int first = 0; first < tokens; first += width) {
            d.route(first, std::min(width, tokens - first), {});
        }
        return d.read(tokens, label);
    }
    // Masked: column t of lane b is valid iff t % W < valid[b]; route the valid columns in chunks
    // without a mask and write the masked ones' expected -1 / 0 on the host.
    const int lane_width = tokens / static_cast<int>(lanes.size());
    for (std::size_t b = 0; b < lanes.size(); ++b) {
        const int first = static_cast<int>(b) * lane_width, count = std::min(lanes[b], lane_width);
        for (int f = 0; f < count; f += width) {
            d.route(first + f, std::min(width, count - f), {});
        }
    }
    Outputs out = d.read(tokens, label);
    for (int t = 0; t < tokens; ++t) {
        if (t % lane_width >= lanes[static_cast<std::size_t>(t / lane_width)]) {
            for (int j = 0; j < kTopK; ++j) {
                out.ids[static_cast<std::size_t>(t) * kTopK + j]     = -1;
                out.weights[static_cast<std::size_t>(t) * kTopK + j] = 0.0F;
            }
        }
    }
    return out;
}

int compare(const Outputs& a, const Outputs& b, int tokens, const std::string& label) {
    int columns = 0;
    for (int t = 0; t < tokens; ++t) {
        const std::size_t o = static_cast<std::size_t>(t) * kTopK;
        if (std::memcmp(a.ids.data() + o, b.ids.data() + o, kTopK * 4) != 0 ||
            std::memcmp(a.weights.data() + o, b.weights.data() + o, kTopK * 4) != 0) {
            if (columns++ < 3) { std::cerr << label << ": column " << t << " differs\n"; }
        }
    }
    if (columns != 0) { std::cerr << label << ": " << columns << " columns differ\n"; }
    return columns != 0 ? 1 : 0;
}

int check_oracle(const Inputs& in, const Outputs& out, int tokens,
                 const std::vector<std::int32_t>& lanes, const std::string& label) {
    const int width    = lanes.empty() ? tokens : tokens / static_cast<int>(lanes.size());
    const int stride   = tokens <= 512 ? 1 : 16;
    int failures       = 0;
    double worst_ratio = 0;
    for (int t = 0; t < tokens; t += stride) {
        const std::int32_t* ids = out.ids.data() + static_cast<std::size_t>(t) * kTopK;
        const float* w          = out.weights.data() + static_cast<std::size_t>(t) * kTopK;
        if (!lanes.empty() && t % width >= lanes[static_cast<std::size_t>(t / width)]) {
            for (int j = 0; j < kTopK; ++j) {
                if (ids[j] != -1 || w[j] != 0.0F) {
                    std::cerr << label << ": masked column " << t << " routes\n";
                    return failures + 1;
                }
            }
            continue;
        }
        std::vector<double> s(kExperts), key(kExperts);
        double max_abs = 0, max_key = 0;
        for (int e = 0; e < kExperts; ++e) {
            double l = 0, abs_sum = 0;
            for (int i = 0; i < kHidden; ++i) {
                const double p =
                    static_cast<double>(in.router[static_cast<std::size_t>(e) * kHidden + i]) *
                    in.x[static_cast<std::size_t>(t) * kHidden + i];
                l += p;
                abs_sum += std::fabs(p);
            }
            s[e]    = 1.0 / (1.0 + std::exp(-l));
            key[e]  = s[e] + in.bias[e];
            max_abs = std::max(max_abs, abs_sum);
            max_key = std::max(max_key, std::fabs(key[e]));
        }
        const double key_bound = 2.0 * kHidden * std::ldexp(1.0, -24) * max_abs / 4.0 +
                                 8.0 * std::ldexp(1.0, -24) * (1 + max_key);
        std::vector<int> order(kExperts);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] > key[b]; });
        const double kth = key[order[kTopK - 1]];
        std::vector<bool> seen(kExperts, false);
        for (int j = 0; j < kTopK; ++j) {
            const int e = ids[j];
            if (e < 0 || e >= kExperts || seen[e]) {
                std::cerr << label << ": column " << t << " invalid or repeated id " << e << '\n';
                return failures + 1;
            }
            seen[e] = true;
            if (key[e] < kth - key_bound) {
                std::cerr << label << ": column " << t << " chose " << e << " below the cut\n";
                ++failures;
            }
            if (j > 0 && key[e] > key[ids[j - 1]] + key_bound) {
                std::cerr << label << ": column " << t << " order violated at j=" << j << '\n';
                ++failures;
            }
            if (j > 0 && key[e] == key[ids[j - 1]] && e < ids[j - 1]) {
                std::cerr << label << ": column " << t << " exact tie not in id order\n";
                ++failures;
            }
        }
        if (!seen[33] || !seen[300] || !seen[70] || seen[470]) {
            std::cerr << label << ": column " << t << " exact ties not resolved to the lower id\n";
            ++failures;
        }
        double total = 0;
        for (int j = 0; j < kTopK; ++j) { total += s[ids[j]]; }
        for (int j = 0; j < kTopK; ++j) {
            const double expected = s[ids[j]] / (total + 1e-20) * kScale;
            const double limit =
                kScale * (key_bound / total + s[ids[j]] * kTopK * key_bound / (total * total)) +
                (kTopK + 4) * std::ldexp(1.0, -24) * std::fabs(expected) + 1e-30;
            worst_ratio = std::max(worst_ratio, std::fabs(w[j] - expected) / limit);
        }
    }
    if (worst_ratio > 1.0) {
        std::cerr << label << ": weight error above its limit (x" << worst_ratio << ")\n";
        ++failures;
    }
    std::cout << "  oracle every " << stride << " columns: weight error / limit " << worst_ratio
              << (failures ? " FAIL" : " ok") << '\n';
    return failures;
}

struct Case {
    int tokens;
    std::vector<std::int32_t> lanes; // empty: every column routes
    bool graph = false;
};

int check_case(const Case& c, int devices, std::uint32_t seed) {
    const std::string label = "H=3072 E=512 k=10 T=" + std::to_string(c.tokens) +
                              (c.lanes.empty() ? "" : " lanes=" + std::to_string(c.lanes.size())) +
                              (c.graph ? " graph" : "");
    const Inputs in = make_inputs(c.tokens, seed);
    int failures    = 0;
    Outputs wide, narrow;
    {
        Device d(in, c.tokens, c.lanes);
        wide   = run_wide(d, c.tokens, c.lanes, c.graph, label);
        narrow = run_narrow(d, c.tokens, c.lanes, 100, label + " narrow");
    }
    const int bits = compare(wide, narrow, c.tokens, label + " wide vs narrow");
    failures += bits;
    std::cout << "CASE " << label << ": wide = narrow (calls of <= 100 columns) "
              << (bits ? "FAIL" : "ok") << '\n';
    failures += check_oracle(in, wide, c.tokens, c.lanes, label);
    {
        Inputs rounded = in;
        round_to_bf16(rounded.router);
        Outputs copy, bf16_wide, bf16_narrow;
        {
            Device d(rounded, c.tokens, c.lanes);
            copy = run_wide(d, c.tokens, c.lanes, c.graph, label + " rounded router");
        }
        {
            Device d(rounded, c.tokens, c.lanes, DType::BF16);
            bf16_wide   = run_wide(d, c.tokens, c.lanes, c.graph, label + " BF16 router");
            bf16_narrow = run_narrow(d, c.tokens, c.lanes, 100, label + " BF16 router narrow");
        }
        const int differ = compare(copy, bf16_wide, c.tokens, label + " BF16 router, wide") +
                           compare(copy, bf16_narrow, c.tokens, label + " BF16 router, narrow");
        failures += differ;
        std::cout << "  BF16 router = its FP32 copy " << (differ ? "FAIL" : "ok") << '\n';
    }
    if (devices >= 2) {
        CUDA_CHECK(cudaSetDevice(1));
        Outputs other;
        {
            Device d(in, c.tokens, c.lanes);
            other = run_wide(d, c.tokens, c.lanes, c.graph, label + " device 1");
        }
        CUDA_CHECK(cudaSetDevice(0));
        const int differ = compare(wide, other, c.tokens, label + " device 1");
        failures += differ;
        std::cout << "  device 1 = device 0 " << (differ ? "FAIL" : "ok") << '\n';
    }
    return failures;
}

void bench(DType router_type) {
    constexpr int kTokens = 8192, kReps = 20;
    const Inputs in = make_inputs(kTokens, 900U);
    Device d(in, kTokens, {}, router_type);
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    const auto time = [&](const char* name, int width) {
        std::vector<float> ms;
        for (int r = 0; r < kReps + 2; ++r) {
            CUDA_CHECK(cudaEventRecord(a, d.stream));
            for (int first = 0; first < kTokens; first += width) {
                d.route(first, std::min(width, kTokens - first), {});
            }
            CUDA_CHECK(cudaEventRecord(b, d.stream));
            CUDA_CHECK(cudaEventSynchronize(b));
            float v = 0;
            CUDA_CHECK(cudaEventElapsedTime(&v, a, b));
            if (r >= 2) { ms.push_back(v); }
        }
        std::sort(ms.begin(), ms.end());
        std::cout << "BENCH T=8192 H=3072 E=512 k=10 "
                  << (router_type == DType::BF16 ? "BF16 " : "FP32 ") << name << ": median "
                  << ms[ms.size() / 2] << " ms (min " << ms.front() << ", max " << ms.back()
                  << ")\n";
    };
    time("one call", kTokens);
    time("calls of 127 columns", 127);
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    int failures = 0;
    try {
        const std::vector<Case> cases{
            {128},
            {129},
            {300},
            {512},
            {1000, {}, true},
            {8192},
            {256, {100, 128}},
            {8448, {3000, 0, 4096}},
        };
        std::uint32_t seed = 700U;
        for (const Case& c : cases) { failures += check_case(c, devices, seed += 11U); }
        if (const char* b = std::getenv("NINFER_ROUTE_BENCH"); b != nullptr && b[0] == '1') {
            bench(DType::FP32);
            bench(DType::BF16);
        }
    } catch (const std::exception& error) {
        std::cerr << "m5 wide route test error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << "m5 wide route: " << failures << " failures\n";
        return 1;
    }
    std::cout << "OK moe_sigmoid_route wide (Mistral 5 geometry)\n";
    return 0;
}
