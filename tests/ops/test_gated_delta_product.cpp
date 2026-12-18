#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_delta_product.h"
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
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int64_t kKey   = gdp_ref::kKeyDim;
constexpr std::int64_t kValue = gdp_ref::kValueDim;

DeviceExecutionView execution(cudaStream_t stream) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device));
    return {stream, props.multiProcessorCount};
}

std::vector<float> uniform(std::size_t n, std::uint32_t seed, float lo, float hi, bool bf16) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    if (bf16) { round_to_bf16(v); }
    return v;
}

// q, k, v are SiLU outputs of a convolution (as the model feeds them); the gates span decays from
// near 1 to strong, and betas the whole (0,1) range.
gdp_ref::Inputs make_inputs(std::int64_t heads, std::int64_t tokens, std::uint32_t seed,
                            bool zero_state) {
    gdp_ref::Inputs in;
    in.heads               = heads;
    in.tokens              = tokens;
    const auto silu_values = [&](std::size_t n, std::uint32_t s) {
        std::vector<float> v = uniform(n, s, -3.0F, 3.0F, false);
        for (float& x : v) { x = x / (1.0F + std::exp(-x)); }
        round_to_bf16(v);
        return v;
    };
    const auto n = [](std::int64_t value) { return static_cast<std::size_t>(value); };
    in.q         = silu_values(n(kKey * heads * tokens), seed);
    in.k         = silu_values(n(kKey * 3 * heads * tokens), seed + 1);
    in.v         = silu_values(n(kValue * 3 * heads * tokens), seed + 2);
    in.a         = uniform(n(heads * tokens), seed + 3, -6.0F, 3.0F, true);
    in.b         = uniform(n(3 * heads * tokens), seed + 4, -4.0F, 4.0F, true);
    in.a_log     = uniform(n(heads), seed + 5, -1.0F, 2.5F, false);
    in.dt_bias   = uniform(n(heads), seed + 6, -3.0F, 1.0F, false);
    in.state     = zero_state ? std::vector<float>(n(kKey * kValue * heads), 0.0F)
                              : uniform(n(kKey * kValue * heads), seed + 7, -0.3F, 0.3F, false);
    return in;
}

struct Outputs {
    std::vector<double> out;   // [64,H,T]
    std::vector<double> state; // [128,64,H]
};

// The model-level oracle: one Gated DeltaNet over 3T sub-steps per head (v padded to
// 128 with zeros, g only on the first sub-step, q only on the last).
Outputs run_composite(const gdp_ref::Inputs& in, cudaStream_t stream) {
    const std::int64_t H  = in.heads;
    const std::int64_t T  = in.tokens;
    const std::int64_t T3 = 3 * T;
    const auto n          = [](std::int64_t value) { return static_cast<std::size_t>(value); };
    std::vector<float> q(n(kKey * H * T3), 0.0F), k(q.size()), v(q.size(), 0.0F);
    std::vector<float> g(n(H * T3), 0.0F), beta(g.size());
    std::vector<float> state(n(kKey * kKey * H), 0.0F);
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            for (std::int64_t j = 0; j < 3; ++j) {
                const std::int64_t column = 3 * t + j;
                const std::int64_t base   = (column * H + h) * kKey;
                for (std::int64_t i = 0; i < kKey; ++i) {
                    k[n(base + i)] = in.k[n(((t * H + h) * 3 + j) * kKey + i)];
                    if (j == 2) { q[n(base + i)] = in.q[n((t * H + h) * kKey + i)]; }
                }
                for (std::int64_t d = 0; d < kValue; ++d) {
                    v[n(base + d)] = in.v[n(((t * H + h) * 3 + j) * kValue + d)];
                }
                if (j == 0) {
                    g[n(column * H + h)] = static_cast<float>(
                        gdp_ref::log_decay(in.a[n(t * H + h)], in.a_log[n(h)], in.dt_bias[n(h)]));
                }
                beta[n(column * H + h)] =
                    static_cast<float>(gdp_ref::sigmoid(in.b[n((t * H + h) * 3 + j)]));
            }
        }
    }
    for (std::int64_t h = 0; h < H; ++h) {
        for (std::int64_t d = 0; d < kValue; ++d) {
            for (std::int64_t i = 0; i < kKey; ++i) {
                state[n((h * kKey + d) * kKey + i)] = in.state[n((h * kValue + d) * kKey + i)];
            }
        }
    }
    DeviceBuffer d_q = to_device_bf16(q), d_k = to_device_bf16(k), d_v = to_device_bf16(v);
    DeviceBuffer d_g = to_device_f32(g), d_beta = to_device_f32(beta),
                 d_state = to_device_f32(state);
    DeviceBuffer d_out(q.size() * 2);
    const auto Hi = static_cast<std::int32_t>(H), Ti = static_cast<std::int32_t>(T3);
    const std::size_t bytes = ops::gated_delta_net_workspace_capacity_bytes(Hi, Hi, Ti, Ti);
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    const Tensor t_q(d_q.p, DType::BF16, {128, Hi, Ti});
    const Tensor t_k(d_k.p, DType::BF16, {128, Hi, Ti});
    const Tensor t_v(d_v.p, DType::BF16, {128, Hi, Ti});
    const Tensor t_g(d_g.p, DType::FP32, {Hi, Ti});
    const Tensor t_beta(d_beta.p, DType::FP32, {Hi, Ti});
    Tensor t_state(d_state.p, DType::FP32, {128, 128, Hi});
    Tensor t_out(d_out.p, DType::BF16, {128, Hi, Ti});
    ops::gated_delta_net(t_q, t_k, t_v, t_g, t_beta, 1.0F / std::sqrt(128.0F), true, workspace,
                         t_state, t_out, execution(stream));
    cuda_check(cudaStreamSynchronize(stream), "sync");
    const std::vector<double> out         = from_device_bf16(d_out, q.size());
    const std::vector<double> final_state = from_device_f32(d_state, state.size());
    Outputs result{std::vector<double>(n(kValue * H * T)), std::vector<double>(in.state.size())};
    for (std::int64_t t = 0; t < T; ++t) {
        for (std::int64_t h = 0; h < H; ++h) {
            for (std::int64_t d = 0; d < kValue; ++d) {
                result.out[n((t * H + h) * kValue + d)] = out[n(((3 * t + 2) * H + h) * kKey + d)];
            }
        }
    }
    for (std::int64_t h = 0; h < H; ++h) {
        for (std::int64_t d = 0; d < kValue; ++d) {
            for (std::int64_t i = 0; i < kKey; ++i) {
                result.state[n((h * kValue + d) * kKey + i)] =
                    final_state[n((h * kKey + d) * kKey + i)];
            }
        }
    }
    return result;
}

int check_composite(std::int64_t heads, std::int64_t tokens, std::uint32_t seed, bool zero_state,
                    cudaStream_t stream) {
    const gdp_ref::Inputs in    = make_inputs(heads, tokens, seed, zero_state);
    const gdp_ref::Result ideal = gdp_ref::evaluate(in);
    const Outputs composite     = run_composite(in, stream);
    const Criteria& criteria = gated_delta_net_prefill_criteria(static_cast<int>(3 * tokens), true);
    const std::string id = "composite H=" + std::to_string(heads) + " T=" + std::to_string(tokens) +
                           (zero_state ? " zero state" : "") + " [" + criteria.name + "]";
    int failures = verify_reduction(id + " out", composite.out, ideal.out, criteria.out);
    failures += verify_reduction(id + " state", composite.state, ideal.final_state, criteria.state);
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

// ---- the Op -------------------------------------------------------------------------------------

// Criteria of tests/ops/gdn_criteria.h for the route a prefill of `tokens` columns takes. Every
// GDP entry is currently the recurrent route.
const Criteria& gdp_criteria(std::int64_t /*tokens*/) {
    return kCriteria[static_cast<std::size_t>(PrecisionProfile::Recurrent)];
}

// The inputs of heads [first, first + count) at the listed columns.
gdp_ref::Inputs select(const gdp_ref::Inputs& in, std::int64_t first, std::int64_t count,
                       const std::vector<std::int64_t>& columns) {
    const auto n         = [](std::int64_t value) { return static_cast<std::size_t>(value); };
    const std::int64_t H = in.heads;
    gdp_ref::Inputs out;
    out.heads  = count;
    out.tokens = static_cast<std::int64_t>(columns.size());
    for (const std::int64_t c : columns) {
        for (std::int64_t h = first; h < first + count; ++h) {
            const std::int64_t token = c * H + h;
            out.q.insert(out.q.end(), in.q.begin() + n(token * kKey),
                         in.q.begin() + n((token + 1) * kKey));
            out.k.insert(out.k.end(), in.k.begin() + n(token * 3 * kKey),
                         in.k.begin() + n((token + 1) * 3 * kKey));
            out.v.insert(out.v.end(), in.v.begin() + n(token * 3 * kValue),
                         in.v.begin() + n((token + 1) * 3 * kValue));
            out.a.push_back(in.a[n(token)]);
            out.b.insert(out.b.end(), in.b.begin() + n(token * 3),
                         in.b.begin() + n((token + 1) * 3));
        }
    }
    out.a_log.assign(in.a_log.begin() + n(first), in.a_log.begin() + n(first + count));
    out.dt_bias.assign(in.dt_bias.begin() + n(first), in.dt_bias.begin() + n(first + count));
    out.state.assign(in.state.begin() + n(first * kKey * kValue),
                     in.state.begin() + n((first + count) * kKey * kValue));
    return out;
}

std::vector<std::int64_t> iota(std::int64_t count) {
    std::vector<std::int64_t> v(static_cast<std::size_t>(count));
    for (std::int64_t i = 0; i < count; ++i) { v[static_cast<std::size_t>(i)] = i; }
    return v;
}

struct Uploaded {
    DeviceBuffer q, k, v, a, b, a_log, dt_bias;

    explicit Uploaded(const gdp_ref::Inputs& in)
        : q(to_device_bf16(in.q)), k(to_device_bf16(in.k)), v(to_device_bf16(in.v)),
          a(to_device_bf16(in.a)), b(to_device_bf16(in.b)), a_log(to_device_f32(in.a_log)),
          dt_bias(to_device_f32(in.dt_bias)) {}
};

struct OpResult {
    std::vector<std::uint16_t> out;
    std::vector<float> state;
};

OpResult run_prefill(const gdp_ref::Inputs& in, bool in_place, cudaStream_t stream) {
    const auto H = static_cast<std::int32_t>(in.heads), T = static_cast<std::int32_t>(in.tokens);
    const Uploaded d(in);
    DeviceBuffer state_in = to_device_f32(in.state);
    DeviceBuffer state_out(in_place ? 0 : in.state.size() * sizeof(float));
    GuardedDeviceBuffer out(static_cast<std::size_t>(kValue) * H * T * 2);
    out.fill(0xff);
    const std::size_t bytes = ops::gated_delta_product_workspace_bytes(H, T, T);
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 256));
    WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
    const Tensor q(d.q.p, DType::BF16, {128, H, T}), k(d.k.p, DType::BF16, {128, 3, H, T});
    const Tensor v(d.v.p, DType::BF16, {64, 3, H, T}), a(d.a.p, DType::BF16, {H, T});
    const Tensor b(d.b.p, DType::BF16, {3, H, T});
    const Tensor a_log(d.a_log.p, DType::FP32, {H}), dt_bias(d.dt_bias.p, DType::FP32, {H});
    const Tensor s_in(state_in.p, DType::FP32, {128, 64, H});
    Tensor s_out(in_place ? state_in.p : state_out.p, DType::FP32, {128, 64, H});
    Tensor t_out(out.data(), DType::BF16, {64, H, T});
    ops::gated_delta_product(q, k, v, a, b, a_log, dt_bias, workspace, s_in, s_out, t_out,
                             execution(stream));
    cuda_check(cudaStreamSynchronize(stream), "sync");
    if (out.verify_guards("gated_delta_product out") != 0) { throw std::runtime_error("guard"); }
    OpResult result;
    result.out   = from_device<std::uint16_t>(out.data(), static_cast<std::size_t>(kValue) * H * T);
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

int check_prefill(std::int64_t heads, std::int64_t tokens, bool in_place, std::uint32_t seed,
                  cudaStream_t stream) {
    const gdp_ref::Inputs in    = make_inputs(heads, tokens, seed, false);
    const gdp_ref::Result ideal = gdp_ref::evaluate(in);
    const OpResult got          = run_prefill(in, in_place, stream);
    const Criteria& criteria    = gdp_criteria(tokens);
    const std::string id        = "gated_delta_product H=" + std::to_string(heads) +
                           " T=" + std::to_string(tokens) + (in_place ? " in-place" : "") + " [" +
                           criteria.name + "]";
    int failures = verify_reduction(id + " out", widen(got.out), ideal.out, criteria.out);
    failures +=
        verify_reduction(id + " state", widen(got.state), ideal.final_state, criteria.state);
    if (heads == 24) {
        // The same heads in two calls of H = 12 give the same bits as one call of H = 24.
        for (std::int64_t half = 0; half < 2; ++half) {
            const OpResult part =
                run_prefill(select(in, 12 * half, 12, iota(tokens)), false, stream);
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

// B rows of one token from a state pool, in place or into other slots; optionally captured.
OpResult run_batch(const gdp_ref::Inputs& in, DeviceBuffer& pool, std::int32_t slots,
                   const std::vector<int>& source, const std::vector<int>& destination, bool graph,
                   cudaStream_t stream) {
    const auto H = static_cast<std::int32_t>(in.heads), B = static_cast<std::int32_t>(in.tokens);
    const Uploaded d(in);
    DeviceBuffer d_source = to_device_i32(source), d_destination = to_device_i32(destination);
    GuardedDeviceBuffer out(static_cast<std::size_t>(kValue) * H * B * 2);
    out.fill(0xff);
    const Tensor q(d.q.p, DType::BF16, {128, H, B}), k(d.k.p, DType::BF16, {128, 3, H, B});
    const Tensor v(d.v.p, DType::BF16, {64, 3, H, B}), a(d.a.p, DType::BF16, {H, B});
    const Tensor b(d.b.p, DType::BF16, {3, H, B});
    const Tensor a_log(d.a_log.p, DType::FP32, {H}), dt_bias(d.dt_bias.p, DType::FP32, {H});
    Tensor states(pool.p, DType::FP32, {128, 64, H, slots});
    const Tensor src(d_source.p, DType::I32, {B}), dst(d_destination.p, DType::I32, {B});
    Tensor t_out(out.data(), DType::BF16, {64, H, B});
    const auto call = [&] {
        ops::gated_delta_product_batch_update(q, k, v, a, b, a_log, dt_bias, states, src, dst,
                                              t_out, stream);
    };
    if (graph) {
        cudaGraph_t captured = nullptr;
        cudaGraphExec_t exec = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        call();
        cuda_check(cudaStreamEndCapture(stream, &captured), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
        cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
        cuda_check(cudaStreamSynchronize(stream), "sync");
        cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
        cuda_check(cudaGraphDestroy(captured), "destroy graph");
    } else {
        call();
        cuda_check(cudaStreamSynchronize(stream), "sync");
    }
    if (out.verify_guards("batch_update out") != 0) { throw std::runtime_error("guard"); }
    OpResult result;
    result.out   = from_device<std::uint16_t>(out.data(), static_cast<std::size_t>(kValue) * H * B);
    result.state = from_device<float>(pool.p, static_cast<std::size_t>(kKey) * kValue * H * slots);
    return result;
}

int check_batch(std::int64_t heads, std::int32_t rows, bool in_place, bool graph,
                std::uint32_t seed, cudaStream_t stream) {
    const std::int32_t slots   = 2 * rows + 1;
    const std::size_t per_slot = static_cast<std::size_t>(kKey * kValue * heads);
    const gdp_ref::Inputs in   = make_inputs(heads, rows, seed, false);
    std::vector<float> initial = uniform(per_slot * slots, seed + 11, -0.3F, 0.3F, false);
    std::vector<int> source(static_cast<std::size_t>(rows)), destination(source.size());
    for (std::int32_t r = 0; r < rows; ++r) {
        source[r]      = 2 * (rows - 1 - r);
        destination[r] = in_place ? source[r] : source[r] + 1;
    }
    DeviceBuffer pool        = to_device_f32(initial);
    const OpResult got       = run_batch(in, pool, slots, source, destination, graph, stream);
    const Criteria& criteria = gdp_criteria(1);
    const std::string id     = "gated_delta_product_batch_update H=" + std::to_string(heads) +
                           " B=" + std::to_string(rows) + (in_place ? " in-place" : "") +
                           (graph ? " graph" : "");
    int failures                     = 0;
    std::vector<float> expected_pool = initial;
    for (std::int32_t r = 0; r < rows; ++r) {
        gdp_ref::Inputs row = select(in, 0, heads, {r});
        row.state.assign(initial.begin() + source[r] * per_slot,
                         initial.begin() + (source[r] + 1) * per_slot);
        const gdp_ref::Result ideal = gdp_ref::evaluate(row);
        const auto first            = got.out.begin() + r * heads * kValue;
        const std::vector<std::uint16_t> out_row(first, first + heads * kValue);
        failures += verify_reduction(id + " out row " + std::to_string(r), widen(out_row),
                                     ideal.out, criteria.out);
        const auto s_first = got.state.begin() + destination[r] * per_slot;
        failures += verify_reduction(id + " state row " + std::to_string(r),
                                     widen(std::vector<float>(s_first, s_first + per_slot)),
                                     ideal.final_state, criteria.state);
        std::copy(s_first, s_first + per_slot, expected_pool.begin() + destination[r] * per_slot);
    }
    // Every slot other than the destinations is unchanged.
    failures += verify_exact((id + " other slots").c_str(), got.state, expected_pool);
    std::cout << (failures ? "FAIL " : "OK ") << id << '\n';
    return failures;
}

int check_replay(std::int64_t heads, std::int32_t width, std::int32_t rows, bool partial,
                 std::uint32_t seed, cudaStream_t stream) {
    const auto H                     = static_cast<std::int32_t>(heads);
    const std::int32_t slots         = rows + 2;
    const std::size_t per_slot       = static_cast<std::size_t>(kKey * kValue * heads);
    const gdp_ref::Inputs in         = make_inputs(heads, std::int64_t{width} * rows, seed, false);
    const std::vector<float> initial = uniform(per_slot * slots, seed + 21, -0.3F, 0.3F, false);
    std::vector<int> initial_slots(static_cast<std::size_t>(rows)), valid(initial_slots.size());
    for (std::int32_t r = 0; r < rows; ++r) {
        initial_slots[r] = rows + 1 - r;
        valid[r]         = partial ? 1 + r % width : width;
    }
    const Uploaded d(in);
    DeviceBuffer pool = to_device_f32(initial), d_initial = to_device_i32(initial_slots);
    DeviceBuffer d_valid      = to_device_i32(valid);
    const std::size_t columns = static_cast<std::size_t>(width) * rows;
    GuardedDeviceBuffer out(kValue * heads * columns * 2), key(kKey * 3 * heads * columns * 2),
        value(kValue * 3 * heads * columns * 2), gate(2 * 3 * heads * columns * 4);
    for (GuardedDeviceBuffer* buffer : {&out, &key, &value, &gate}) { buffer->fill(0xff); }
    const Tensor q(d.q.p, DType::BF16, {128, H, width, rows});
    const Tensor k(d.k.p, DType::BF16, {384, H, width, rows});
    const Tensor v(d.v.p, DType::BF16, {192, H, width, rows});
    const Tensor a(d.a.p, DType::BF16, {H, width, rows});
    const Tensor b(d.b.p, DType::BF16, {3, H, width, rows});
    const Tensor a_log(d.a_log.p, DType::FP32, {H}), dt_bias(d.dt_bias.p, DType::FP32, {H});
    const Tensor states(pool.p, DType::FP32, {128, 64, H, slots});
    const Tensor t_valid = partial ? Tensor(d_valid.p, DType::I32, {rows}) : Tensor();
    const Tensor t_initial(d_initial.p, DType::I32, {rows});
    Tensor t_key(key.data(), DType::BF16, {128, 3 * H, width, rows});
    Tensor t_value(value.data(), DType::BF16, {64, 3 * H, width, rows});
    Tensor t_gate(gate.data(), DType::FP32, {2, 3 * H, width, rows});
    Tensor t_out(out.data(), DType::BF16, {64, H, width, rows});
    ops::gated_delta_product_replay_record(q, k, v, a, b, a_log, dt_bias, states, t_valid,
                                           t_initial, t_key, t_value, t_gate, t_out, stream);
    cuda_check(cudaStreamSynchronize(stream), "sync");

    const std::string id = "gated_delta_product_replay_record H=" + std::to_string(heads) +
                           " W=" + std::to_string(width) + " B=" + std::to_string(rows) +
                           (partial ? " partial" : "");
    int failures = 0;
    for (const GuardedDeviceBuffer* buffer : {&out, &key, &value, &gate}) {
        failures += buffer->verify_guards(id);
    }
    failures += verify_exact((id + " states untouched").c_str(),
                             from_device<float>(pool.p, initial.size()), initial);

    // Reference: batch_update column by column from the same slots, on a copy of the pool.
    DeviceBuffer chain = to_device_f32(initial);
    std::vector<std::uint16_t> expected_out(kValue * heads * columns, 0);
    std::vector<std::uint16_t> expected_key(kKey * 3 * heads * columns, 0xffff);
    std::vector<std::uint16_t> expected_value(kValue * 3 * heads * columns, 0xffff);
    for (std::int32_t w = 0; w < width; ++w) {
        std::vector<std::int64_t> picked;
        for (std::int32_t r = 0; r < rows; ++r) { picked.push_back(std::int64_t{r} * width + w); }
        const OpResult step = run_batch(select(in, 0, heads, picked), chain, slots, initial_slots,
                                        initial_slots, false, stream);
        for (std::int32_t r = 0; r < rows; ++r) {
            if (w >= valid[r]) { continue; }
            const std::size_t column = static_cast<std::size_t>(r) * width + w;
            std::copy(step.out.begin() + r * heads * kValue,
                      step.out.begin() + (r + 1) * heads * kValue,
                      expected_out.begin() + column * heads * kValue);
            for (std::size_t i = 0; i < static_cast<std::size_t>(kKey * 3 * heads); ++i) {
                expected_key[column * kKey * 3 * heads + i] =
                    f32_to_bf16(in.k[column * kKey * 3 * heads + i]);
            }
            for (std::size_t i = 0; i < static_cast<std::size_t>(kValue * 3 * heads); ++i) {
                expected_value[column * kValue * 3 * heads + i] =
                    f32_to_bf16(in.v[column * kValue * 3 * heads + i]);
            }
        }
    }
    failures +=
        verify_exact((id + " out").c_str(),
                     from_device<std::uint16_t>(out.data(), expected_out.size()), expected_out);
    failures +=
        verify_exact((id + " key record").c_str(),
                     from_device<std::uint16_t>(key.data(), expected_key.size()), expected_key);
    failures += verify_exact((id + " value record").c_str(),
                             from_device<std::uint16_t>(value.data(), expected_value.size()),
                             expected_value);
    // Gate records: g on the first update only, +0 on the others, betas; FP32 values within a few
    // units of the FP64 ones; invalid columns untouched.
    const std::vector<std::uint32_t> gate_bits =
        from_device<std::uint32_t>(gate.data(), 2 * 3 * heads * columns);
    double worst = 0.0;
    for (std::int32_t r = 0; r < rows; ++r) {
        for (std::int32_t w = 0; w < width; ++w) {
            const std::size_t column = static_cast<std::size_t>(r) * width + w;
            for (std::int64_t h = 0; h < heads; ++h) {
                const std::size_t token = column * heads + h;
                for (int j = 0; j < 3; ++j) {
                    const std::size_t at = (token * 3 + j) * 2;
                    if (w >= valid[r]) {
                        failures +=
                            gate_bits[at] != 0xffffffffU || gate_bits[at + 1] != 0xffffffffU;
                        continue;
                    }
                    float g_got = 0.0F, beta_got = 0.0F;
                    std::memcpy(&g_got, &gate_bits[at], 4);
                    std::memcpy(&beta_got, &gate_bits[at + 1], 4);
                    const double beta = gdp_ref::sigmoid(in.b[token * 3 + j]);
                    worst             = std::max(worst, std::abs(beta_got - beta) / beta);
                    if (j == 0) {
                        const double g =
                            gdp_ref::log_decay(in.a[token], in.a_log[h], in.dt_bias[h]);
                        worst = std::max(worst, std::abs(g_got - g) / std::abs(g));
                    } else {
                        failures += gate_bits[at] != 0U;
                    }
                }
            }
        }
    }
    if (!(worst <= 1.0e-5)) {
        std::cerr << id << ": gate record relative error " << worst << '\n';
        ++failures;
    }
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
        // The composite against FP64: 3T on both sides of the GDN prefill boundary (T >= 16).
        failures += check_composite(24, 1, 1, false, stream);
        failures += check_composite(12, 5, 2, false, stream);
        failures += check_composite(24, 6, 3, true, stream);
        failures += check_composite(12, 64, 4, false, stream);
        failures += check_composite(24, 512, 5, true, stream);
        // The Op against FP64 (prefill, decode) and against batch_update (replay records).
        failures += check_prefill(24, 1, false, 11, stream);
        failures += check_prefill(12, 2, true, 12, stream);
        failures += check_prefill(24, 7, true, 13, stream);
        failures += check_prefill(24, 64, false, 14, stream);
        failures += check_prefill(12, 300, true, 15, stream);
        failures += check_batch(24, 1, true, false, 21, stream);
        failures += check_batch(12, 1, false, true, 22, stream);
        failures += check_batch(24, 3, false, false, 23, stream);
        failures += check_batch(12, 8, true, false, 24, stream);
        failures += check_batch(24, 8, false, true, 25, stream);
        failures += check_replay(24, 4, 1, false, 31, stream);
        failures += check_replay(12, 4, 3, true, 32, stream);
        failures += check_replay(24, 2, 8, false, 33, stream);
        failures += check_replay(12, 8, 8, true, 34, stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "gated_delta_product: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " gated_delta_product\n";
    return failures ? 1 : 0;
}
