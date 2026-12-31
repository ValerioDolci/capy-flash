#pragma once

// Shared fixture of the relu² routed-expert tests (test_moe_relu2.cu, test_host_relu2.cpp): experts
// at the geometry of kMoeM5Nano generated per global id, routings, and the FP64 oracle with the
// rigorous per-element criterion described in test_moe_relu2.cu.

#include "ninfer/ops/moe_relu2.h"
#include "ops/moe_relu2/neuron_major_rows.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace ninfer::test::relu2 {

constexpr double kU32 = 0x1p-24;
constexpr int H       = ops::kMoeM5Nano.hidden;
constexpr int I       = ops::kMoeM5Nano.intermediate;
constexpr int K       = ops::kMoeM5Nano.top_k;

inline std::uint64_t splitmix(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z               = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z               = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline double bf16_of(double v) {
    if (v == 0.0 || !std::isfinite(v)) { return v; }
    int exponent = 0;
    std::frexp(v, &exponent);
    const double ulp = std::ldexp(1.0, std::max(exponent - 8, -133));
    return std::nearbyint(v / ulp) * ulp;
}

// E2M1 (OCP MX): sign bit 3, magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
inline double e2m1(unsigned code) {
    constexpr double kMagnitude[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 8U) ? -kMagnitude[code & 7U] : kMagnitude[code & 7U];
}

// 2^(s - 127).
inline double pow2(int s) {
    static const auto table = [] {
        std::array<double, 256> out{};
        for (int i = 0; i < 256; ++i) {
            out[static_cast<std::size_t>(i)] = std::ldexp(1.0, i - 127);
        }
        return out;
    }();
    return table[static_cast<std::size_t>(s)];
}

// One expert's four planes, by rows as the artifact stores them.
struct HostExpert {
    std::vector<std::uint8_t> up_codes, up_scales, down_codes, down_scales;

    static double weight(const std::vector<std::uint8_t>& codes,
                         const std::vector<std::uint8_t>& scales, int columns, int row, int col) {
        const std::uint8_t byte = codes[static_cast<std::size_t>(row) * (columns / 2) + col / 2];
        const unsigned code     = (col % 2 == 0) ? (byte & 0xFU) : (byte >> 4);
        const int s             = scales[static_cast<std::size_t>(row) * (columns / 32) + col / 32];
        return e2m1(code) * pow2(s);
    }

    double up(int row, int col) const { return weight(up_codes, up_scales, H, row, col); }

    double down(int row, int col) const { return weight(down_codes, down_scales, I, row, col); }
};

// The expert's four planes as a bank or a slot holds them: W2 neuron-major (its rearrangement is
// checked against the definition by test_moe_relu2_stream.cu).
inline std::array<std::vector<std::uint8_t>, 4> stored_planes(const HostExpert& e) {
    std::array<std::vector<std::uint8_t>, 4> out{e.up_codes, e.up_scales, e.down_codes,
                                                 e.down_scales};
    const auto bytes = [](auto& v) { return reinterpret_cast<std::byte*>(v.data()); };
    ops::neuron_major::codes_from_rows(reinterpret_cast<const std::byte*>(e.down_codes.data()),
                                       bytes(out[2]));
    ops::neuron_major::scales_from_rows(reinterpret_cast<const std::byte*>(e.down_scales.data()),
                                        bytes(out[3]));
    return out;
}

inline std::vector<std::uint8_t> random_bytes(std::size_t count, std::uint64_t& state) {
    std::vector<std::uint8_t> out(count);
    for (std::size_t i = 0; i < count; i += 8) {
        const std::uint64_t r = splitmix(state);
        std::memcpy(out.data() + i, &r, std::min<std::size_t>(8, count - i));
    }
    return out;
}

inline std::vector<std::uint8_t> random_scales(std::size_t count, std::uint64_t& state) {
    std::vector<std::uint8_t> out(count);
    for (auto& s : out) {
        const std::uint64_t r = splitmix(state);
        s = static_cast<std::uint8_t>(r % 61 == 0 ? 64 : r % 67 == 1 ? 126 : 120 + (r >> 8) % 3);
    }
    return out;
}

// Experts by global id: expert() generates one on first use, install_expert() sets one (an expert
// read from a checkpoint).
inline std::map<int, std::unique_ptr<HostExpert>>& expert_cache() {
    static std::map<int, std::unique_ptr<HostExpert>> cache;
    return cache;
}

inline void install_expert(int id, HostExpert e) {
    expert_cache()[id] = std::make_unique<HostExpert>(std::move(e));
}

inline const HostExpert& expert(int id) {
    auto& slot = expert_cache()[id];
    if (!slot) {
        std::uint64_t state = 0x5eed0000ULL + static_cast<std::uint64_t>(id) * 7919;
        slot                = std::make_unique<HostExpert>();
        slot->up_codes      = random_bytes(static_cast<std::size_t>(I) * H / 2, state);
        slot->up_scales     = random_scales(static_cast<std::size_t>(I) * H / 32, state);
        slot->down_codes    = random_bytes(static_cast<std::size_t>(H) * I / 2, state);
        slot->down_scales   = random_scales(static_cast<std::size_t>(H) * I / 32, state);
    }
    return *slot;
}

struct Routing {
    std::vector<float> x; // [T][H], BF16 values
    std::vector<std::int32_t> ids;
    std::vector<float> weights;
};

// Distinct ids per token over [0, experts) from `present` and the others: token 0 only present
// experts, token 1 none of them, token 2 every other position -1, token 3 repeats its first
// expert at position 1.
inline Routing make_routing(const std::vector<int>& present, int experts, int tokens,
                            std::uint32_t seed) {
    Routing r;
    r.x.resize(static_cast<std::size_t>(tokens) * H);
    fill_uniform(r.x, seed, -1.7F, 1.7F);
    round_to_bf16(r.x);
    r.ids.resize(static_cast<std::size_t>(tokens) * K);
    r.weights.resize(r.ids.size());
    std::mt19937 rng(seed + 1);
    std::uniform_real_distribution<float> wdist(0.1F, 1.0F);
    std::vector<bool> is_present(static_cast<std::size_t>(experts), false);
    for (const int e : present) { is_present[static_cast<std::size_t>(e)] = true; }
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> pool;
        for (int e = 0; e < experts; ++e) {
            if (t == 0 && !is_present[static_cast<std::size_t>(e)]) { continue; }
            if (t == 1 && is_present[static_cast<std::size_t>(e)]) { continue; }
            pool.push_back(e);
        }
        std::shuffle(pool.begin(), pool.end(), rng);
        float total = 0;
        for (int j = 0; j < K; ++j) {
            int id = pool[static_cast<std::size_t>(j) % pool.size()];
            if (t == 2 && j % 2 == 1) { id = -1; }
            if (t == 3 && j == 1) { id = r.ids[static_cast<std::size_t>(t) * K]; }
            r.ids[static_cast<std::size_t>(t) * K + j]     = id;
            const float w                                  = wdist(rng);
            r.weights[static_cast<std::size_t>(t) * K + j] = w;
            total += w;
        }
        for (int j = 0; j < K; ++j) {
            r.weights[static_cast<std::size_t>(t) * K + j] *= 3.16F / total;
        }
    }
    return r;
}

inline double relu2(double a) {
    const double c = std::max(16.0 * std::tanh(a / 16.0), 0.0);
    return c * c;
}

struct Position {
    std::vector<double> o, dev; // [H]
};

// o64 and dev_o of one (token, expert).
inline Position oracle_position(const HostExpert& e, const float* x) {
    std::vector<double> h_ref(static_cast<std::size_t>(I)), h_dev(h_ref.size()),
        h_max(h_ref.size());
    for (int i = 0; i < I; ++i) {
        double a64 = 0, abs_a = 0;
        for (int c = 0; c < H; ++c) {
            const double p = e.up(i, c) * x[c];
            a64 += p;
            abs_a += std::fabs(p);
        }
        const double da                    = (2.0 * H + 8) * kU32 * abs_a;
        const double ref                   = bf16_of(relu2(a64));
        const double lo                    = bf16_of(relu2(a64 - da) * (1 - 0x1p-19));
        const double hi                    = bf16_of(relu2(a64 + da) * (1 + 0x1p-19));
        h_ref[static_cast<std::size_t>(i)] = ref;
        h_dev[static_cast<std::size_t>(i)] = std::max(std::fabs(lo - ref), std::fabs(hi - ref));
        h_max[static_cast<std::size_t>(i)] = std::max({std::fabs(lo), std::fabs(hi), ref});
    }
    Position out;
    out.o.resize(static_cast<std::size_t>(H));
    out.dev.resize(static_cast<std::size_t>(H));
    for (int row = 0; row < H; ++row) {
        double o64 = 0, spread = 0, abs_o = 0;
        for (int i = 0; i < I; ++i) {
            const double w = e.down(row, i);
            o64 += w * h_ref[static_cast<std::size_t>(i)];
            spread += std::fabs(w) * h_dev[static_cast<std::size_t>(i)];
            abs_o += std::fabs(w) * h_max[static_cast<std::size_t>(i)];
        }
        out.o[static_cast<std::size_t>(row)]   = o64;
        out.dev[static_cast<std::size_t>(row)] = spread + (2.0 * I + 8) * kU32 * abs_o;
    }
    return out;
}

struct OracleToken {
    std::vector<double> s, limit; // [H]
    bool any = false;
};

inline OracleToken oracle_token(const Routing& r, int t, const std::vector<bool>& present) {
    OracleToken out;
    out.s.assign(static_cast<std::size_t>(H), 0.0);
    out.limit.assign(static_cast<std::size_t>(H), 1e-30);
    std::vector<std::future<Position>> jobs(static_cast<std::size_t>(K));
    const float* x = r.x.data() + static_cast<std::size_t>(t) * H;
    for (int j = 0; j < K; ++j) {
        const int id = r.ids[static_cast<std::size_t>(t) * K + j];
        if (id < 0 || !present[static_cast<std::size_t>(id)]) { continue; }
        const HostExpert* e = &expert(id);
        jobs[static_cast<std::size_t>(j)] =
            std::async(std::launch::async, [e, x] { return oracle_position(*e, x); });
    }
    std::vector<double> abs_s(static_cast<std::size_t>(H), 0.0);
    for (int j = 0; j < K; ++j) {
        if (!jobs[static_cast<std::size_t>(j)].valid()) { continue; }
        out.any          = true;
        const Position p = jobs[static_cast<std::size_t>(j)].get();
        const double w   = r.weights[static_cast<std::size_t>(t) * K + j];
        for (int h = 0; h < H; ++h) {
            const auto i = static_cast<std::size_t>(h);
            out.s[i] += w * p.o[i];
            out.limit[i] += std::fabs(w) * p.dev[i];
            abs_s[i] += std::fabs(w) * (std::fabs(p.o[i]) + p.dev[i]);
        }
    }
    for (int h = 0; h < H; ++h) {
        out.limit[static_cast<std::size_t>(h)] +=
            (K + 2) * kU32 * abs_s[static_cast<std::size_t>(h)];
    }
    return out;
}

// Store result [T][H] against the oracle on the checked tokens.
inline int verify(const std::string& label, const Routing& r, const std::vector<float>& got,
                  int tokens, const std::vector<int>& checked, const std::vector<bool>& present) {
    int failures       = 0;
    double worst_ratio = 0, err2 = 0, ref2 = 0;
    for (const int t : checked) {
        const OracleToken o = oracle_token(r, t, present);
        for (int h = 0; h < H; ++h) {
            const double v     = got[static_cast<std::size_t>(t) * H + h];
            const double error = std::fabs(v - o.s[static_cast<std::size_t>(h)]);
            const double ratio = error / o.limit[static_cast<std::size_t>(h)];
            if (!o.any && (v != 0.0 || std::signbit(v))) { ++failures; }
            if (!(ratio <= 1.0)) {
                if (failures < 5) {
                    std::cerr << label << ": token " << t << " row " << h << " got " << v
                              << " want " << o.s[static_cast<std::size_t>(h)] << " limit "
                              << o.limit[static_cast<std::size_t>(h)] << '\n';
                }
                ++failures;
            }
            worst_ratio = std::max(worst_ratio, ratio);
            err2 += error * error;
            ref2 += o.s[static_cast<std::size_t>(h)] * o.s[static_cast<std::size_t>(h)];
        }
    }
    std::cout << "CASE " << label << " T=" << tokens << " checked=" << checked.size()
              << " max_err/limit=" << worst_ratio
              << " normwise=" << (ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0)
              << (failures ? " FAIL" : " ok") << '\n';
    return failures;
}

inline std::vector<int> checked_tokens(int tokens, int extra) {
    std::vector<int> out;
    for (int t = 0; t < std::min(tokens, 4); ++t) { out.push_back(t); }
    for (int i = 1; i <= extra && tokens > 5; ++i) {
        out.push_back(4 + (tokens - 5) * i / (extra + 1));
    }
    if (tokens > 4) { out.push_back(tokens - 1); }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

inline std::vector<bool> presence(const std::vector<int>& ids, int experts) {
    std::vector<bool> out(static_cast<std::size_t>(experts), false);
    for (const int e : ids) { out[static_cast<std::size_t>(e)] = true; }
    return out;
}


} // namespace ninfer::test::relu2
