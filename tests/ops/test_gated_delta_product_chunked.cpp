// The chunked prefill route of gated_delta_product (src/ops/gated_delta_product/chunked/):
// output and final state against the FP64 recurrence with the Op's criterion, the final state
// against the recurrent route, the public route rule, H = 24 against two calls of H = 12 and the
// stripe widths bit for bit, and a decode step from the published state.
#include "ninfer/ops/gated_delta_product.h"
#include "ops/gated_delta_product/chunked/launch.h"
#include "ops/gdn_criteria.h"
#include "ops/gdp_ref.h"
#include "ops/op_tester.h"

#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

namespace chunked = ops::detail::gated_delta_product::chunked;

constexpr std::int64_t kKey   = gdp_ref::kKeyDim;
constexpr std::int64_t kValue = gdp_ref::kValueDim;

enum Route { kRule = 0, kChunked = 1, kRecurrent = 2 };

std::size_t n(std::int64_t value) { return static_cast<std::size_t>(value); }

DeviceExecutionView execution(cudaStream_t stream) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    return {stream, props.multiProcessorCount};
}

std::vector<float> uniform(std::size_t count, std::uint32_t seed, float lo, float hi, bool bf16) {
    std::vector<float> v(count);
    fill_uniform(v, seed, lo, hi);
    if (bf16) { round_to_bf16(v); }
    return v;
}

// The fixture of test_gated_delta_product.cpp: q, k, v are SiLU outputs, decays from near one to
// strong (several chunks fully forget), betas over (0,1).
gdp_ref::Inputs make_inputs(std::int64_t heads, std::int64_t tokens, std::uint32_t seed,
                            bool zero_state) {
    gdp_ref::Inputs in;
    in.heads  = heads;
    in.tokens = tokens;
    auto silu = [&](std::size_t count, std::uint32_t s) {
        std::vector<float> v = uniform(count, s, -3.0F, 3.0F, false);
        for (float& x : v) { x = x / (1.0F + std::exp(-x)); }
        round_to_bf16(v);
        return v;
    };
    in.q       = silu(n(kKey * heads * tokens), seed);
    in.k       = silu(n(kKey * 3 * heads * tokens), seed + 1);
    in.v       = silu(n(kValue * 3 * heads * tokens), seed + 2);
    in.a       = uniform(n(heads * tokens), seed + 3, -6.0F, 3.0F, true);
    in.b       = uniform(n(3 * heads * tokens), seed + 4, -4.0F, 4.0F, true);
    in.a_log   = uniform(n(heads), seed + 5, -1.0F, 2.5F, false);
    in.dt_bias = uniform(n(heads), seed + 6, -3.0F, 1.0F, false);
    in.state   = zero_state ? std::vector<float>(n(kKey * kValue * heads), 0.0F)
                            : uniform(n(kKey * kValue * heads), seed + 7, -0.3F, 0.3F, false);
    return in;
}

// Heads [first, first + count) of every column.
gdp_ref::Inputs select_heads(const gdp_ref::Inputs& in, std::int64_t first, std::int64_t count) {
    const std::int64_t H = in.heads;
    gdp_ref::Inputs out;
    out.heads  = count;
    out.tokens = in.tokens;
    for (std::int64_t c = 0; c < in.tokens; ++c) {
        const std::int64_t token = c * H + first;
        out.q.insert(out.q.end(), in.q.begin() + n(token * kKey),
                     in.q.begin() + n((token + count) * kKey));
        out.k.insert(out.k.end(), in.k.begin() + n(token * 3 * kKey),
                     in.k.begin() + n((token + count) * 3 * kKey));
        out.v.insert(out.v.end(), in.v.begin() + n(token * 3 * kValue),
                     in.v.begin() + n((token + count) * 3 * kValue));
        out.a.insert(out.a.end(), in.a.begin() + n(token), in.a.begin() + n(token + count));
        out.b.insert(out.b.end(), in.b.begin() + n(token * 3),
                     in.b.begin() + n((token + count) * 3));
    }
    out.a_log.assign(in.a_log.begin() + n(first), in.a_log.begin() + n(first + count));
    out.dt_bias.assign(in.dt_bias.begin() + n(first), in.dt_bias.begin() + n(first + count));
    out.state.assign(in.state.begin() + n(first * kKey * kValue),
                     in.state.begin() + n((first + count) * kKey * kValue));
    return out;
}

struct OpResult {
    std::vector<std::uint16_t> out;
    std::vector<float> state;
};

// One public prefill call through `route` (stripe width `tile` and `pieces`, 0 = the launch rules).
OpResult run_prefill(const gdp_ref::Inputs& in, Route route, int tile, bool in_place,
                     cudaStream_t stream, int pieces = 0) {
    chunked::force_route_for_test(route);
    chunked::force_value_tile_for_test(tile);
    chunked::force_pieces_for_test(pieces);
    const auto H = static_cast<std::int32_t>(in.heads), T = static_cast<std::int32_t>(in.tokens);
    DeviceBuffer q = to_device_bf16(in.q), k = to_device_bf16(in.k), v = to_device_bf16(in.v);
    DeviceBuffer a = to_device_bf16(in.a), b = to_device_bf16(in.b);
    DeviceBuffer a_log = to_device_f32(in.a_log), dt_bias = to_device_f32(in.dt_bias);
    DeviceBuffer state_in = to_device_f32(in.state);
    DeviceBuffer state_out(in_place ? 0 : in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(n(kValue) * H * T * 2);
    out.fill(0xff);
    const std::size_t bytes = ops::gated_delta_product_workspace_bytes(H, T, T);
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    const Tensor tq(q.p, DType::BF16, {128, H, T}), tk(k.p, DType::BF16, {128, 3, H, T});
    const Tensor tv(v.p, DType::BF16, {64, 3, H, T}), ta(a.p, DType::BF16, {H, T});
    const Tensor tb(b.p, DType::BF16, {3, H, T});
    const Tensor tal(a_log.p, DType::FP32, {H}), tdt(dt_bias.p, DType::FP32, {H});
    const Tensor s_in(state_in.p, DType::FP32, {128, 64, H});
    Tensor s_out(in_place ? state_in.p : state_out.p, DType::FP32, {128, 64, H});
    Tensor t_out(out.data(), DType::BF16, {64, H, T});
    ops::gated_delta_product(tq, tk, tv, ta, tb, tal, tdt, workspace, s_in, s_out, t_out,
                             execution(stream));
    cuda_check(cudaStreamSynchronize(stream), "sync");
    chunked::force_route_for_test(kRule);
    chunked::force_value_tile_for_test(0);
    chunked::force_pieces_for_test(0);
    if (out.verify_guards("gated_delta_product out") != 0) { throw std::runtime_error("guard"); }
    OpResult result;
    result.out   = from_device<std::uint16_t>(out.data(), n(kValue) * H * T);
    result.state = from_device<float>(s_out.data, in.state.size());
    return result;
}

std::vector<double> widen(const std::vector<std::uint16_t>& bits) {
    std::vector<double> v(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { v[i] = bf16_to_f32(bits[i]); }
    return v;
}

std::vector<double> widen(const std::vector<float>& values) {
    return std::vector<double>(values.begin(), values.end());
}

const Criteria& criteria() {
    return kCriteria[static_cast<std::size_t>(PrecisionProfile::Recurrent)];
}

int check_prefill(std::int64_t heads, std::int64_t tokens, std::uint32_t seed, bool in_place,
                  bool zero_state, cudaStream_t stream) {
    const gdp_ref::Inputs in    = make_inputs(heads, tokens, seed, zero_state);
    const gdp_ref::Result ideal = gdp_ref::evaluate(in);
    const std::string id = "chunked H=" + std::to_string(heads) + " T=" + std::to_string(tokens) +
                           (in_place ? " in-place" : "") + (zero_state ? " zero state" : "") +
                           " [" + criteria().name + "]";
    const OpResult got = run_prefill(in, kChunked, 0, in_place, stream);
    int failures       = verify_reduction(id + " out", widen(got.out), ideal.out, criteria().out);
    failures +=
        verify_reduction(id + " state", widen(got.state), ideal.final_state, criteria().state);
    // The final state against the recurrent route, with the same criterion.
    const OpResult recurrent = run_prefill(in, kRecurrent, 0, false, stream);
    failures += verify_reduction(id + " state vs recurrent", widen(got.state),
                                 widen(recurrent.state), criteria().state);
    // The public rule picks one of the two routes: the same bits as that route.
    const OpResult rule = run_prefill(in, kRule, 0, false, stream);
    const OpResult& routed =
        chunked::takes_route(static_cast<std::int32_t>(tokens)) ? got : recurrent;
    failures += verify_exact((id + " rule out").c_str(), rule.out, routed.out);
    failures += verify_exact((id + " rule state").c_str(), rule.state, routed.state);
    // One piece or several (packets of a piece beside the previous recurrence): the same bits.
    for (const int pieces : {1, 3}) {
        const OpResult split    = run_prefill(in, kChunked, 0, in_place, stream, pieces);
        const std::string label = id + " pieces " + std::to_string(pieces);
        failures += verify_exact((label + " out").c_str(), split.out, got.out);
        failures += verify_exact((label + " state").c_str(), split.state, got.state);
    }
    // Both stripe widths give the same bits.
    for (const int tile : {2, 4}) {
        const OpResult striped  = run_prefill(in, kChunked, tile, false, stream);
        const std::string label = id + " stripe " + std::to_string(8 * tile);
        failures += verify_exact((label + " out").c_str(), striped.out, got.out);
        failures += verify_exact((label + " state").c_str(), striped.state, got.state);
    }
    if (heads == 24) {
        for (std::int64_t half = 0; half < 2; ++half) {
            const OpResult part =
                run_prefill(select_heads(in, 12 * half, 12), kChunked, 0, false, stream);
            std::vector<std::uint16_t> out_part;
            for (std::int64_t t = 0; t < tokens; ++t) {
                const auto first = got.out.begin() + (t * 24 + 12 * half) * kValue;
                out_part.insert(out_part.end(), first, first + 12 * kValue);
            }
            const auto s_first = got.state.begin() + 12 * half * kKey * kValue;
            failures += verify_exact((id + " H=12 half out").c_str(), part.out, out_part);
            failures += verify_exact((id + " H=12 half state").c_str(), part.state,
                                     std::vector<float>(s_first, s_first + 12 * kKey * kValue));
        }
    }
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

// A chunked prefill of T tokens, then one decode step from the published state, against the FP64
// recurrence over T + 1 tokens: the state is the pool layout the recurrent entries consume.
int check_continuation(std::int64_t heads, std::int64_t tokens, std::uint32_t seed,
                       cudaStream_t stream) {
    const gdp_ref::Inputs all   = make_inputs(heads, tokens + 1, seed, false);
    const gdp_ref::Result ideal = gdp_ref::evaluate(all);
    gdp_ref::Inputs head        = all;
    head.tokens                 = tokens;
    head.q.resize(n(kKey * heads * tokens));
    head.k.resize(n(3 * kKey * heads * tokens));
    head.v.resize(n(3 * kValue * heads * tokens));
    head.a.resize(n(heads * tokens));
    head.b.resize(n(3 * heads * tokens));
    const OpResult prefill = run_prefill(head, kChunked, 0, false, stream);

    const auto H      = static_cast<std::int32_t>(heads);
    const auto column = [&](const std::vector<float>& x, std::int64_t per_column) {
        return std::vector<float>(x.begin() + n(per_column * tokens),
                                  x.begin() + n(per_column * (tokens + 1)));
    };
    DeviceBuffer q     = to_device_bf16(column(all.q, kKey * heads));
    DeviceBuffer k     = to_device_bf16(column(all.k, 3 * kKey * heads));
    DeviceBuffer v     = to_device_bf16(column(all.v, 3 * kValue * heads));
    DeviceBuffer a     = to_device_bf16(column(all.a, heads));
    DeviceBuffer b     = to_device_bf16(column(all.b, 3 * heads));
    DeviceBuffer a_log = to_device_f32(all.a_log), dt_bias = to_device_f32(all.dt_bias);
    DeviceBuffer pool = to_device_f32(prefill.state);
    DeviceBuffer slot = to_device_i32({0});
    DeviceBuffer out(n(kValue) * H * 2);
    Tensor states(pool.p, DType::FP32, {128, 64, H, 1});
    Tensor t_out(out.p, DType::BF16, {64, H, 1});
    ops::gated_delta_product_batch_update(
        Tensor(q.p, DType::BF16, {128, H, 1}), Tensor(k.p, DType::BF16, {128, 3, H, 1}),
        Tensor(v.p, DType::BF16, {64, 3, H, 1}), Tensor(a.p, DType::BF16, {H, 1}),
        Tensor(b.p, DType::BF16, {3, H, 1}), Tensor(a_log.p, DType::FP32, {H}),
        Tensor(dt_bias.p, DType::FP32, {H}), states, Tensor(slot.p, DType::I32, {1}),
        Tensor(slot.p, DType::I32, {1}), t_out, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");
    const std::string id = "chunked H=" + std::to_string(heads) + " T=" + std::to_string(tokens) +
                           " then decode [" + criteria().name + "]";
    const std::vector<double> last(ideal.out.end() - n(kValue * heads), ideal.out.end());
    int failures = verify_reduction(id + " out", from_device_bf16(out, n(kValue * heads)), last,
                                    criteria().out);
    failures += verify_reduction(id + " state", from_device_f32(pool, all.state.size()),
                                 ideal.final_state, criteria().state);
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        cudaStream_t stream = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        // Chunk boundaries (16 tokens = 48 sub-steps) and the route boundary, both head counts.
        std::uint32_t seed = 100;
        for (const std::int64_t tokens : {1, 15, 16, 17, 47, 48, 49, 63, 64, 65}) {
            failures += check_prefill(24, tokens, seed++, tokens % 2 == 0, tokens == 17, stream);
        }
        for (const std::int64_t tokens : {1, 2, 31, 32, 33, 63, 64, 65}) {
            failures += check_prefill(12, tokens, seed++, tokens % 2 == 1, tokens == 32, stream);
        }
        failures += check_prefill(12, 4096, seed++, true, false, stream);
        failures += check_prefill(24, 4096, seed++, false, false, stream);
        failures += check_continuation(12, 65, seed++, stream);
        failures += check_continuation(24, 300, seed++, stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "gated_delta_product chunked: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " gated_delta_product chunked\n";
    return failures ? 1 : 0;
}
