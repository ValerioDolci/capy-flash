#include "ninfer/ops/gated_delta_product.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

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

// Pointwise, per output element: |got - ideal| <= 2^-7 |ideal| + 2^-20 s, s = sum_j |w_j u_j|.
// 2^-7 is twice the BF16 unit roundoff of the output (u = 2^-8, 7 stored mantissa bits); 2^-20
// covers the FP32 four-term sum and SiLU (about 2^-22 s) with a factor of four.
constexpr double kRelative  = 0x1.0p-7;
constexpr double kTermScale = 0x1.0p-20;
constexpr int kHistory      = 3;

struct Case {
    std::int32_t heads;
    std::int32_t columns; // W
    std::int32_t rows;    // B
    bool commit;
    bool in_place;
    bool record;
    bool graph;
    std::uint32_t seed;
};

std::vector<float> bf16_values(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}

std::vector<std::uint16_t> to_bits(const std::vector<float>& v) {
    std::vector<std::uint16_t> bits(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) { bits[i] = f32_to_bf16(v[i]); }
    return bits;
}

template <class Call>
void run_on(cudaStream_t stream, bool graph, Call&& call) {
    if (!graph) {
        call();
        cuda_check(cudaStreamSynchronize(stream), "sync");
        return;
    }
    cudaGraph_t captured = nullptr;
    cudaGraphExec_t exec = nullptr;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    call();
    cuda_check(cudaStreamEndCapture(stream, &captured), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, captured, 0), "instantiate");
    cuda_check(cudaGraphLaunch(exec, stream), "graph launch");
    cuda_check(cudaStreamSynchronize(stream), "sync");
    cuda_check(cudaGraphExecDestroy(exec), "destroy exec");
    cuda_check(cudaGraphDestroy(captured), "destroy graph");
}

int run_case(const Case& c, cudaStream_t stream) {
    const std::int64_t C       = 704LL * c.heads;
    const std::int64_t W       = c.columns;
    const std::int64_t B       = c.rows;
    const std::int32_t slots   = 2 * c.rows + 1;
    const std::size_t nx       = static_cast<std::size_t>(C * W * B);
    const std::vector<float> x = bf16_values(nx, c.seed, -3.0F, 3.0F);
    const std::vector<float> weight =
        bf16_values(static_cast<std::size_t>(C * 4), c.seed + 1, -1.0F, 1.0F);
    const std::vector<float> states =
        bf16_values(static_cast<std::size_t>(C * kHistory * slots), c.seed + 2, -3.0F, 3.0F);
    std::vector<int> source(static_cast<std::size_t>(B)), destination(source.size());
    for (std::int64_t r = 0; r < B; ++r) {
        // Rows in reverse slot order so that row r does not read slot r.
        source[r]      = static_cast<int>(2 * (B - 1 - r));
        destination[r] = c.in_place ? source[r] : source[r] + 1;
    }

    DeviceBuffer d_x = to_device_bf16(x), d_w = to_device_bf16(weight);
    DeviceBuffer d_source = to_device_i32(source), d_destination = to_device_i32(destination);
    GuardedDeviceBuffer d_states(states.size() * 2);
    const std::vector<std::uint16_t> state_bits = to_bits(states);
    d_states.copy_from_host(state_bits.data(), state_bits.size() * 2);
    const std::int64_t rows_q = 128LL * c.heads, rows_k = 384LL * c.heads, rows_v = 192LL * c.heads;
    GuardedDeviceBuffer d_q(static_cast<std::size_t>(rows_q * W * B) * 2);
    GuardedDeviceBuffer d_k(static_cast<std::size_t>(rows_k * W * B) * 2);
    GuardedDeviceBuffer d_v(static_cast<std::size_t>(rows_v * W * B) * 2);
    GuardedDeviceBuffer d_record(nx * 2);
    for (GuardedDeviceBuffer* b : {&d_q, &d_k, &d_v, &d_record}) { b->fill(0xff); }

    const auto Ci = static_cast<std::int32_t>(C);
    const Tensor t_x(d_x.p, DType::BF16, {Ci, c.columns, c.rows});
    const Tensor t_w(d_w.p, DType::BF16, {Ci, 4});
    Tensor t_states(d_states.data(), DType::BF16, {Ci, kHistory, slots});
    const Tensor t_source(d_source.p, DType::I32, {c.rows});
    const Tensor t_destination(d_destination.p, DType::I32, {c.rows});
    Tensor t_record(d_record.data(), DType::BF16, {Ci, c.columns, c.rows});
    Tensor t_q(d_q.data(), DType::BF16, {static_cast<std::int32_t>(rows_q), c.columns, c.rows});
    Tensor t_k(d_k.data(), DType::BF16, {static_cast<std::int32_t>(rows_k), c.columns, c.rows});
    Tensor t_v(d_v.data(), DType::BF16, {static_cast<std::int32_t>(rows_v), c.columns, c.rows});
    run_on(stream, c.graph, [&] {
        ops::gdp_conv_silu(t_x, t_w, t_states, t_source, t_destination, c.commit,
                           c.record ? &t_record : nullptr, t_q, t_k, t_v, stream);
    });

    // FP64 oracle.
    std::vector<double> ideal(nx), term_scale(nx);
    std::vector<float> expected_states = states;
    for (std::int64_t r = 0; r < B; ++r) {
        const std::int64_t src = source[r];
        for (std::int64_t ch = 0; ch < C; ++ch) {
            // u[i] for i in [0, W + 3): history then x.
            std::vector<double> u(static_cast<std::size_t>(W + kHistory));
            for (int j = 0; j < kHistory; ++j) { u[j] = states[(src * kHistory + j) * C + ch]; }
            for (std::int64_t w = 0; w < W; ++w) { u[kHistory + w] = x[(r * W + w) * C + ch]; }
            for (std::int64_t w = 0; w < W; ++w) {
                double acc = 0.0, scale = 0.0;
                for (int j = 0; j < 4; ++j) {
                    const double term = double(weight[j * C + ch]) * u[w + j];
                    acc += term;
                    scale += std::abs(term);
                }
                const std::size_t i = static_cast<std::size_t>((r * W + w) * C + ch);
                ideal[i]            = acc / (1.0 + std::exp(-acc));
                term_scale[i]       = scale;
            }
            if (c.commit) {
                for (int j = 0; j < kHistory; ++j) {
                    expected_states[(destination[r] * kHistory + j) * C + ch] =
                        static_cast<float>(u[W + j]);
                }
            }
        }
    }

    const std::string id = "gdp_conv_silu H=" + std::to_string(c.heads) +
                           " W=" + std::to_string(c.columns) + " B=" + std::to_string(c.rows) +
                           (c.commit ? (c.in_place ? " commit in-place" : " commit") : "") +
                           (c.record ? " record" : "") + (c.graph ? " graph" : "");
    int failures                    = 0;
    double worst                    = 0.0;
    const std::vector<double> got_q = from_device_bf16(d_q.data(), rows_q * W * B);
    const std::vector<double> got_k = from_device_bf16(d_k.data(), rows_k * W * B);
    const std::vector<double> got_v = from_device_bf16(d_v.data(), rows_v * W * B);
    for (std::int64_t col = 0; col < W * B; ++col) {
        for (std::int64_t ch = 0; ch < C; ++ch) {
            double got = 0.0;
            if (ch < rows_q) {
                got = got_q[col * rows_q + ch];
            } else if (ch < rows_q + rows_k) {
                got = got_k[col * rows_k + ch - rows_q];
            } else {
                got = got_v[col * rows_v + ch - rows_q - rows_k];
            }
            const std::size_t i = static_cast<std::size_t>(col * C + ch);
            const double limit  = kRelative * std::abs(ideal[i]) + kTermScale * term_scale[i];
            const double error  = std::abs(got - ideal[i]);
            const double ratio  = limit > 0.0 ? error / limit : (error > 0.0 ? 1e300 : 0.0);
            if (!(ratio <= worst)) { worst = ratio; }
        }
    }
    if (!(worst <= 1.0)) {
        std::cerr << id << ": output error " << worst << " x the bound\n";
        ++failures;
    }
    for (const GuardedDeviceBuffer* b : {&d_q, &d_k, &d_v, &d_record, &d_states}) {
        failures += b->verify_guards(id);
    }
    std::vector<std::uint16_t> got_states(states.size());
    d_states.copy_to_host(got_states.data(), got_states.size() * 2);
    failures += verify_exact((id + " states").c_str(), got_states, to_bits(expected_states));
    const std::vector<std::uint16_t> got_record = from_device<std::uint16_t>(d_record.data(), nx);
    failures += verify_exact((id + " record").c_str(), got_record,
                             c.record ? to_bits(x) : std::vector<std::uint16_t>(nx, 0xffff));
    std::cout << (failures ? "FAIL " : "OK ") << id << " (max error / bound " << worst << ")\n";
    return failures;
}

int run_invalid(cudaStream_t stream) {
    constexpr std::int32_t H = 12, C = 704 * H;
    DeviceBuffer x(C * 2 * 2), w(C * 4 * 2), states(C * 3 * 2 * 2), sel(8 * 4), q(128 * H * 2 * 2),
        k(384 * H * 2 * 2), v(192 * H * 2 * 2);
    const Tensor t_x(x.p, DType::BF16, {C, 2, 1});
    const Tensor t_w(w.p, DType::BF16, {C, 4});
    Tensor t_states(states.p, DType::BF16, {C, 3, 2});
    const Tensor t_sel(sel.p, DType::I32, {1});
    Tensor t_q(q.p, DType::BF16, {128 * H, 2, 1});
    Tensor t_k(k.p, DType::BF16, {384 * H, 2, 1});
    Tensor t_v(v.p, DType::BF16, {192 * H, 2, 1});
    int failures = 0;
    failures += expect_invalid_argument("16 heads", [&] {
        const Tensor bad(x.p, DType::BF16, {704 * 8, 2, 1});
        ops::gdp_conv_silu(bad, t_w, t_states, t_sel, t_sel, true, nullptr, t_q, t_k, t_v, stream);
    });
    failures += expect_invalid_argument("swapped q/k", [&] {
        ops::gdp_conv_silu(t_x, t_w, t_states, t_sel, t_sel, true, nullptr, t_k, t_q, t_v, stream);
    });
    failures += expect_invalid_argument("record over x", [&] {
        Tensor record(x.p, DType::BF16, {C, 2, 1});
        ops::gdp_conv_silu(t_x, t_w, t_states, t_sel, t_sel, false, &record, t_q, t_k, t_v, stream);
    });
    failures += expect_invalid_argument("nine rows", [&] {
        const Tensor bad(x.p, DType::BF16, {C, 1, 9});
        ops::gdp_conv_silu(bad, t_w, t_states, t_sel, t_sel, true, nullptr, t_q, t_k, t_v, stream);
    });
    std::cout << (failures ? "FAIL" : "OK") << " gdp_conv_silu invalid arguments\n";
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
        // {heads, W, B, commit, in_place, record, graph, seed}
        failures += run_case({24, 1, 1, true, true, false, false, 1}, stream);   // decode
        failures += run_case({24, 1, 8, true, false, false, false, 2}, stream);  // decode lanes
        failures += run_case({12, 1, 8, true, true, false, true, 3}, stream);    // TP2, graph
        failures += run_case({24, 4, 8, false, false, true, false, 4}, stream);  // verification
        failures += run_case({12, 4, 3, false, false, true, true, 5}, stream);   // TP2 verification
        failures += run_case({24, 2, 2, true, false, true, false, 6}, stream);   // W < 3
        failures += run_case({12, 3, 1, true, true, false, false, 7}, stream);   // W = 3
        failures += run_case({24, 16, 1, true, true, false, false, 8}, stream);  // one full tile
        failures += run_case({24, 17, 1, true, true, false, false, 9}, stream);  // tile seam
        failures += run_case({12, 33, 2, true, false, true, false, 10}, stream); // three tiles
        failures += run_case({12, 1000, 1, false, false, false, false, 11}, stream);
        failures += run_case({24, 4096, 1, true, true, false, false, 12}, stream); // prefill
        failures += run_invalid(stream);
        cuda_check(cudaStreamDestroy(stream), "stream destroy");
    } catch (const std::exception& error) {
        std::cerr << "gdp_conv_silu: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "OK") << " gdp_conv_silu\n";
    return failures ? 1 : 0;
}
