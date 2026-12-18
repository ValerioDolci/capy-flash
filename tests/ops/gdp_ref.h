#pragma once

// FP64 Gated DeltaProduct recurrence of include/ninfer/ops/gated_delta_product.h, evaluated
// naively from the represented inputs: gating, normalization, decay once per token, three
// Householder updates, readout. Output and state per head; optional per-token state snapshots.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ninfer::test::gdp_ref {

inline constexpr std::int64_t kKeyDim      = 128;
inline constexpr std::int64_t kValueDim    = 64;
inline constexpr std::int64_t kHouseholder = 3;

struct Inputs {
    std::int64_t heads  = 0;
    std::int64_t tokens = 0;
    // Exact FP32 values of the public tensors (BF16 promoted), in their public layouts.
    std::vector<float> q;       // [128,H,T]
    std::vector<float> k;       // [128,3,H,T]
    std::vector<float> v;       // [64,3,H,T]
    std::vector<float> a;       // [H,T]
    std::vector<float> b;       // [3,H,T]
    std::vector<float> a_log;   // [H]
    std::vector<float> dt_bias; // [H]
    std::vector<float> state;   // [128,64,H]
};

struct Result {
    std::vector<double> out;         // [64,H,T]
    std::vector<double> final_state; // [128,64,H]
    std::vector<double> snapshots;   // [128,64,H,T] when requested
};

inline double softplus(double x) {
    return x > 0.0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x));
}

inline double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// g = -exp(A_log[h]) * softplus(a + dt_bias[h]).
inline double log_decay(double a, double a_log, double dt_bias) {
    return -std::exp(a_log) * softplus(a + dt_bias);
}

inline Result evaluate(const Inputs& in, bool record_snapshots = false) {
    const std::int64_t H = in.heads;
    const std::int64_t T = in.tokens;
    if (H <= 0 || T <= 0) { throw std::invalid_argument("gdp_ref: invalid geometry"); }
    const auto size = [](std::int64_t n) { return static_cast<std::size_t>(n); };
    if (in.q.size() != size(kKeyDim * H * T) || in.k.size() != size(kKeyDim * 3 * H * T) ||
        in.v.size() != size(kValueDim * 3 * H * T) || in.a.size() != size(H * T) ||
        in.b.size() != size(3 * H * T) || in.a_log.size() != size(H) ||
        in.dt_bias.size() != size(H) || in.state.size() != size(kKeyDim * kValueDim * H)) {
        throw std::invalid_argument("gdp_ref: input size does not match geometry");
    }
    const std::int64_t state_size = kKeyDim * kValueDim * H;
    Result result;
    result.out.resize(size(kValueDim * H * T));
    result.final_state.resize(size(state_size));
    if (record_snapshots) { result.snapshots.resize(size(state_size * T)); }

    std::vector<double> s(size(kKeyDim * kValueDim)); // s[v * 128 + i]
    double key[kHouseholder][kKeyDim];
    double query[kKeyDim];
    double delta[kValueDim];
    for (std::int64_t h = 0; h < H; ++h) {
        const std::int64_t state_base = h * kKeyDim * kValueDim;
        for (std::int64_t i = 0; i < kKeyDim * kValueDim; ++i) {
            s[size(i)] = in.state[size(state_base + i)];
        }
        for (std::int64_t t = 0; t < T; ++t) {
            const double g =
                log_decay(in.a[size(t * H + h)], in.a_log[size(h)], in.dt_bias[size(h)]);
            double q_squares = 0.0;
            for (std::int64_t i = 0; i < kKeyDim; ++i) {
                query[i] = in.q[size((t * H + h) * kKeyDim + i)];
                q_squares += query[i] * query[i];
            }
            const double q_scale = 1.0 / std::sqrt(q_squares + 1.0e-6) / std::sqrt(128.0);
            for (double& value : query) { value *= q_scale; }
            for (std::int64_t j = 0; j < kHouseholder; ++j) {
                double squares = 0.0;
                for (std::int64_t i = 0; i < kKeyDim; ++i) {
                    key[j][i] = in.k[size(((t * H + h) * kHouseholder + j) * kKeyDim + i)];
                    squares += key[j][i] * key[j][i];
                }
                const double inv = 1.0 / std::sqrt(squares + 1.0e-6);
                for (double& value : key[j]) { value *= inv; }
            }

            const double decay = std::exp(g);
            for (double& value : s) { value *= decay; }
            for (std::int64_t j = 0; j < kHouseholder; ++j) {
                const double beta = sigmoid(in.b[size((t * H + h) * kHouseholder + j)]);
                for (std::int64_t v = 0; v < kValueDim; ++v) {
                    double dot = 0.0;
                    for (std::int64_t i = 0; i < kKeyDim; ++i) {
                        dot += s[size(v * kKeyDim + i)] * key[j][i];
                    }
                    const double value =
                        in.v[size(((t * H + h) * kHouseholder + j) * kValueDim + v)];
                    delta[v] = beta * (value - dot);
                }
                for (std::int64_t v = 0; v < kValueDim; ++v) {
                    for (std::int64_t i = 0; i < kKeyDim; ++i) {
                        s[size(v * kKeyDim + i)] += delta[v] * key[j][i];
                    }
                }
            }
            for (std::int64_t v = 0; v < kValueDim; ++v) {
                double dot = 0.0;
                for (std::int64_t i = 0; i < kKeyDim; ++i) {
                    dot += s[size(v * kKeyDim + i)] * query[i];
                }
                result.out[size((t * H + h) * kValueDim + v)] = dot;
            }
            if (record_snapshots) {
                for (std::int64_t i = 0; i < kKeyDim * kValueDim; ++i) {
                    result.snapshots[size(t * state_size + state_base + i)] = s[size(i)];
                }
            }
        }
        for (std::int64_t i = 0; i < kKeyDim * kValueDim; ++i) {
            result.final_state[size(state_base + i)] = s[size(i)];
        }
    }
    return result;
}

} // namespace ninfer::test::gdp_ref
