// Qualification of include/ninfer/ops/glimmer_attention.h against independent FP64 oracles:
// glimmer_qk_prep, glimmer_local_attention (cyclic ring) and glimmer_global_attention (pages).
// Usage: ninfer_glimmer_attention_test [qk_prep|local|global|batch|columns|long_columns|graph]...
// (default: all).

#include "ninfer/ops/glimmer_attention.h"
#include "ninfer/ops/sigmoid_mul.h"

#include "core/device.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int D                   = 128;
constexpr int kPage               = 64;
constexpr int kWindow             = 2048;
constexpr int kCapacity           = 2063; // window + 15 draft positions
constexpr int kPadded             = 2176;
constexpr float kQScale           = 3.87f;
constexpr float kEps              = 1e-5f;
constexpr double kTheta           = 5e5;
constexpr std::uint16_t kSentinel = 0xffff;

// FNV-1a over the bits of every Op output in call order, printed per part: two builds that print
// the same digests produced the same output bits.
std::uint64_t g_digest = 0;

void digest(const std::vector<std::uint16_t>& bits) {
    for (const std::uint16_t x : bits)
        for (int i = 0; i < 2; ++i)
            g_digest = (g_digest ^ ((x >> (8 * i)) & 0xff)) * 1099511628211ULL;
}

// One arithmetic profile for every attention route: BF16 operands with FP32 accumulation, the
// probabilities as BF16 operands of the product with v. The BF16 output rounding alone gives about
// 2^-9 / sqrt(3) relative RMS and the BF16 probabilities about as much again; FP32 accumulation is
// far below. The pointwise cap bounds an isolated corruption beyond one BF16 step of the largest
// output.
constexpr ReductionCriterion kAttentionCriterion{
    /*relative_l2*/ 4.0e-3,
    /*gross_absolute*/ 2.0e-3,
    /*gross_relative_to_max_reference*/ 4.0e-3,
};

// Relative reach of the FP32 evaluation of a prepared element (a sum of depth 8, sqrt, division
// and two products): an exact value this close to a BF16 midpoint may round either way.
constexpr double kPrepMargin = 0x1p-19;

double bf16_round(double x) {
    if (x == 0.0 || !std::isfinite(x)) return x;
    int exponent = 0;
    (void)std::frexp(x, &exponent);
    return std::ldexp(std::nearbyint(std::ldexp(x, 8 - exponent)), exponent - 8);
}

double bf16_step(double x) {
    if (x == 0.0) return 0x1p-133;
    int exponent = 0;
    (void)std::frexp(x, &exponent);
    return std::ldexp(1.0, exponent - 8);
}

double midpoint_distance(double x) {
    const double a = std::abs(x);
    if (a == 0.0) return std::numeric_limits<double>::infinity();
    const double step = bf16_step(a);
    return std::abs(a - (std::floor(a / step) + 0.5) * step);
}

// Ordinal of a BF16 value on the line of representable values (adjacent values differ by one).
int bf16_ordinal(std::uint16_t bits) {
    const int magnitude = bits & 0x7fff;
    return (bits & 0x8000) ? -magnitude : magnitude;
}

int bf16_ordinal(double exact_bf16) {
    return bf16_ordinal(f32_to_bf16(static_cast<float>(exact_bf16)));
}

std::vector<std::uint16_t> random_bf16(std::size_t count, std::uint32_t seed, float lo, float hi) {
    std::vector<float> values(count);
    fill_uniform(values, seed, lo, hi);
    std::vector<std::uint16_t> bits(count);
    for (std::size_t i = 0; i < count; ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

void parallel_for(int count, const std::function<void(int)>& body) {
    const int workers = std::max(1, std::min<int>(count, std::thread::hardware_concurrency()));
    std::vector<std::thread> threads;
    for (int w = 0; w < workers; ++w)
        threads.emplace_back([&, w] {
            for (int i = w; i < count; i += workers) body(i);
        });
    for (auto& thread : threads) thread.join();
}

const std::vector<float>& bf16_table() {
    static const std::vector<float> table = [] {
        std::vector<float> t(65536);
        for (int i = 0; i < 65536; ++i) t[i] = bf16_to_f32(static_cast<std::uint16_t>(i));
        return t;
    }();
    return table;
}

std::vector<float> rope_inv_freq() {
    std::vector<float> inv(D / 2);
    for (int i = 0; i < D / 2; ++i) {
        const float power = static_cast<float>(std::pow(kTheta, (2.0 * i) / D));
        inv[i]            = 1.0f / power;
    }
    return inv;
}

Tensor strided_view(void* data, std::int32_t heads, std::int32_t T, std::int32_t B,
                    std::int64_t column_elements) {
    Tensor t(data, DType::BF16, {D, heads, T, B});
    t.nb[2] = column_elements * 2;
    t.nb[3] = column_elements * 2 * T;
    return t;
}

// ----------------------------------------------------------------------------------------------
// glimmer_qk_prep
// ----------------------------------------------------------------------------------------------

struct PrepStats {
    long elements = 0, one_ulp = 0, ambiguous = 0, literal = 0;
    int literal_max = 0;
};

// Reach of the FP32 rotation at the output point: cos and sin within 2 ulp, two products and the
// sum. Under cancellation (|out| far below the terms) it spans more than one BF16 step of out.
constexpr double kRotationReach = 0x1p-21;

struct Candidate {
    double value; // exact value at the output point
    double reach; // FP32 evaluation reach around it
};

// Checks one head vector of the output against the oracle: 0 or the number of failing elements.
// An element passes when it lies within one BF16 step of the rounding of some value within the
// FP32 reach of an exact candidate; `literal` counts the elements beyond one step of the plain
// rounding of the exact value.
int check_prep_head(const std::uint16_t* in, const std::uint16_t* got, double scale, bool rotate,
                    int position, const std::vector<float>& inv, PrepStats& stats) {
    double squares = 0.0;
    for (int d = 0; d < D; ++d) {
        const double x = bf16_to_f32(in[d]);
        squares += x * x;
    }
    const double factor = 1.0 / std::sqrt(squares / D + static_cast<double>(kEps));
    // Candidates of the first rounding point: the nearest BF16 value, and its other neighbor when
    // the exact value lies within the FP32 reach of a midpoint.
    std::vector<std::vector<double>> first(D);
    for (int d = 0; d < D; ++d) {
        const double y = static_cast<double>(bf16_to_f32(in[d])) * factor * scale;
        const double r = bf16_round(y);
        first[d].push_back(r);
        if (midpoint_distance(y) <= kPrepMargin * std::abs(y)) {
            first[d].push_back(r + (y > r ? 1.0 : -1.0) * bf16_step(y));
            ++stats.ambiguous;
        }
    }
    int failures      = 0;
    const auto accept = [&](int d, const std::vector<Candidate>& candidates) {
        const int g  = bf16_ordinal(got[d]);
        int literal  = std::numeric_limits<int>::max();
        bool covered = false;
        for (const Candidate& c : candidates) {
            literal      = std::min(literal, std::abs(g - bf16_ordinal(bf16_round(c.value))));
            const int lo = bf16_ordinal(bf16_round(c.value - c.reach)) - 1;
            const int hi = bf16_ordinal(bf16_round(c.value + c.reach)) + 1;
            covered      = covered || (g >= std::min(lo, hi) && g <= std::max(lo, hi));
        }
        ++stats.elements;
        stats.one_ulp += literal == 1;
        stats.literal += literal > 1;
        stats.literal_max = std::max(stats.literal_max, literal);
        if (!covered) {
            ++failures;
            std::cerr << "qk_prep element " << d << " got=" << bf16_to_f32(got[d])
                      << " exact=" << candidates.front().value
                      << " reach=" << candidates.front().reach << " ulps=" << literal << '\n';
        }
    };
    if (!rotate) {
        for (int d = 0; d < D; ++d) {
            std::vector<Candidate> c;
            for (const double v : first[d]) c.push_back({v, 0.0});
            accept(d, c);
        }
        return failures;
    }
    for (int i = 0; i < D / 2; ++i) {
        const float phi = static_cast<float>(position) * inv[i];
        const double c = std::cos(static_cast<double>(phi)), s = std::sin(static_cast<double>(phi));
        std::vector<Candidate> low, high;
        for (const double a : first[i])
            for (const double b : first[i + D / 2]) {
                const double reach = kRotationReach * (std::abs(a * c) + std::abs(b * s));
                low.push_back({a * c - b * s, reach});
                high.push_back(
                    {b * c + a * s, kRotationReach * (std::abs(b * c) + std::abs(a * s))});
            }
        accept(i, low);
        accept(i + D / 2, high);
    }
    return failures;
}

int run_prep_case(int Hq, int Hkv, int C, bool rotate, std::uint32_t seed) {
    const std::string id = "qk_prep " + std::to_string(Hq) + "/" + std::to_string(Hkv) +
                           " C=" + std::to_string(C) + (rotate ? " rope" : " nope");
    // Parent projection output [q | k | v | gate] per column; q_in and k_in are row views of it.
    const std::int64_t rows = static_cast<std::int64_t>(2 * Hq + 2 * Hkv) * D;
    auto parent             = random_bf16(static_cast<std::size_t>(rows) * C, seed, -1.0f, 1.0f);
    {
        // Head magnitudes from tiny (eps matters) to large.
        std::mt19937 generator(seed + 1);
        std::uniform_real_distribution<double> exponent(-12.0, 6.0);
        for (int c = 0; c < C; ++c)
            for (int h = 0; h < Hq + Hkv; ++h) {
                const float f = static_cast<float>(std::exp2(exponent(generator)));
                for (int d = 0; d < D; ++d) {
                    auto& x = parent[static_cast<std::size_t>(c) * rows + h * D + d];
                    x       = f32_to_bf16(bf16_to_f32(x) * f);
                }
            }
    }
    std::vector<int> positions(C);
    {
        std::mt19937 generator(seed + 2);
        std::uniform_int_distribution<int> any(0, 1048575);
        for (int c = 0; c < C; ++c) positions[c] = c % 3 == 0 ? any(generator) : c;
    }
    const auto inv = rope_inv_freq();
    auto d_parent  = to_device(parent);
    auto d_pos     = to_device(positions);
    auto d_inv     = to_device(inv);
    GuardedDeviceBuffer q_out(static_cast<std::size_t>(C) * Hq * D * 2),
        k_out(static_cast<std::size_t>(C) * Hkv * D * 2);
    q_out.fill(0xff);
    k_out.fill(0xff);
    DeviceContext device;
    const auto call = [&](int first, int count, void* qo, void* ko) {
        auto* base =
            static_cast<std::uint16_t*>(d_parent.p) + static_cast<std::size_t>(first) * rows;
        Tensor qi(base, DType::BF16, {D, Hq, count});
        qi.nb[2] = rows * 2;
        qi.nb[3] = rows * 2 * count;
        Tensor ki(base + static_cast<std::size_t>(Hq) * D, DType::BF16, {D, Hkv, count});
        ki.nb[2] = rows * 2;
        ki.nb[3] = rows * 2 * count;
        Tensor tp(static_cast<int*>(d_pos.p) + first, DType::I32, {count});
        Tensor ti = rotate ? Tensor(d_inv.p, DType::FP32, {D / 2}) : Tensor{};
        Tensor to(qo, DType::BF16, {D, Hq, count}), tk(ko, DType::BF16, {D, Hkv, count});
        ops::glimmer_qk_prep(qi, ki, tp, ti, kQScale, kEps, to, tk, device.stream);
        cuda_check_last_launch("glimmer_qk_prep");
    };
    call(0, C, q_out.data(), k_out.data());
    cuda_synchronize(device.stream);
    const auto gq = from_device<std::uint16_t>(q_out.data(), static_cast<std::size_t>(C) * Hq * D);
    const auto gk = from_device<std::uint16_t>(k_out.data(), static_cast<std::size_t>(C) * Hkv * D);
    digest(gq);
    digest(gk);
    PrepStats stats;
    int bad = 0;
    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < Hq; ++h)
            bad += check_prep_head(&parent[static_cast<std::size_t>(c) * rows + h * D],
                                   &gq[(static_cast<std::size_t>(c) * Hq + h) * D], kQScale, rotate,
                                   positions[c], inv, stats);
        for (int g = 0; g < Hkv; ++g)
            bad += check_prep_head(&parent[static_cast<std::size_t>(c) * rows + (Hq + g) * D],
                                   &gk[(static_cast<std::size_t>(c) * Hkv + g) * D], 1.0, rotate,
                                   positions[c], inv, stats);
    }
    int failures = bad != 0 ? 1 : 0;
    failures += q_out.verify_guards(id + " q_out") + k_out.verify_guards(id + " k_out");
    if (C > 1) {
        // Every column has the same bits whatever C.
        DeviceBuffer q1(static_cast<std::size_t>(C) * Hq * D * 2),
            k1(static_cast<std::size_t>(C) * Hkv * D * 2);
        for (int c = 0; c < C; ++c)
            call(c, 1, static_cast<std::uint16_t*>(q1.p) + static_cast<std::size_t>(c) * Hq * D,
                 static_cast<std::uint16_t*>(k1.p) + static_cast<std::size_t>(c) * Hkv * D);
        cuda_synchronize(device.stream);
        failures += verify_exact((id + " columnwise q").c_str(),
                                 from_device<std::uint16_t>(q1, gq.size()), gq);
        failures += verify_exact((id + " columnwise k").c_str(),
                                 from_device<std::uint16_t>(k1, gk.size()), gk);
    }
    std::cout << id << ": elements=" << stats.elements << " beyond_reach=" << bad
              << " at_1ulp=" << stats.one_ulp << " beyond_1ulp=" << stats.literal << " (max "
              << stats.literal_max << " ulp)"
              << " ambiguous_first_point=" << stats.ambiguous << (failures ? " FAIL" : " OK")
              << '\n';
    return failures;
}

int qualify_prep() {
    int failures = 0;
    for (const auto& [hq, hkv] : {std::pair{16, 1}, std::pair{32, 2}})
        for (const bool rotate : {true, false})
            for (const int C : {1, 2, 16, 17, 300}) {
                if (!rotate && C == 300) continue;
                failures += run_prep_case(hq, hkv, C, rotate, 100 + 7 * C + hq + (rotate ? 1 : 0));
            }
    {
        // Invalid arguments are rejected.
        DeviceBuffer a(D * 34 * 2 * 2), p(8), o(D * 34 * 2 * 2);
        Tensor q(a.p, DType::BF16, {D, 16, 1}), k(a.p, DType::BF16, {D, 1, 1}),
            pos(p.p, DType::I32, {1}), qo(o.p, DType::BF16, {D, 16, 1}),
            ko(o.p, DType::BF16, {D, 1, 1});
        Tensor bad_q(a.p, DType::BF16, {64, 16, 1});
        failures += expect_invalid_argument("qk_prep head_dim 64", [&] {
            ops::glimmer_qk_prep(bad_q, k, pos, Tensor{}, kQScale, kEps, qo, ko, nullptr);
        });
        failures += expect_invalid_argument("qk_prep eps 0", [&] {
            ops::glimmer_qk_prep(q, k, pos, Tensor{}, kQScale, 0.0f, qo, ko, nullptr);
        });
    }
    return failures;
}

// ----------------------------------------------------------------------------------------------
// Attention: shared FP64 oracle
// ----------------------------------------------------------------------------------------------

// o[h][d] of one query column over visible keys lo..p; key(s, g) and value(s, g) give BF16 rows.
template <class Key, class Value>
void attention_oracle(const std::uint16_t* q, int Hq, int Hkv, int lo, int p, double scale,
                      const Key& key, const Value& value, int h, double* out) {
    const auto& f = bf16_table();
    const int g   = h / (Hq / Hkv);
    const int n   = p - lo + 1;
    std::vector<double> logits(n), qd(D);
    for (int d = 0; d < D; ++d) qd[d] = f[q[static_cast<std::size_t>(h) * D + d]];
    double top = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        const std::uint16_t* k = key(lo + i, g);
        double dot             = 0.0;
        for (int d = 0; d < D; ++d) dot += qd[d] * f[k[d]];
        logits[i] = scale * dot;
        top       = std::max(top, logits[i]);
    }
    double sum = 0.0;
    std::vector<double> acc(D, 0.0);
    for (int i = 0; i < n; ++i) {
        const double w = std::exp(logits[i] - top);
        sum += w;
        const std::uint16_t* v = value(lo + i, g);
        for (int d = 0; d < D; ++d) acc[d] += w * f[v[d]];
    }
    for (int d = 0; d < D; ++d) out[d] = acc[d] / sum;
}

struct AttentionTotals {
    int cases         = 0;
    double max_rel_l2 = 0.0, max_abs = 0.0, max_ratio = 0.0;
};

int check_attention(const std::string& name, const std::vector<std::uint16_t>& got_bits,
                    const std::vector<double>& expected, AttentionTotals& totals) {
    std::vector<double> got(got_bits.size());
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(got_bits[i]);
    const ReductionStats stats =
        compute_reduction_stats(got.data(), expected.data(), static_cast<std::int64_t>(got.size()));
    const double limit = gross_error_limit(stats, kAttentionCriterion);
    const bool pass =
        reduction_passes(stats, static_cast<std::int64_t>(got.size()), kAttentionCriterion);
    std::cout << name << ": rel_l2=" << stats.relative_l2
              << " max_abs=" << stats.maximum_absolute_error << " limit=" << limit
              << " max_ref=" << stats.maximum_absolute_reference << (pass ? "" : " FAIL") << '\n';
    if (!pass)
        std::cerr << name << ": criterion failed at " << stats.maximum_error_index
                  << " actual=" << stats.actual_at_maximum
                  << " reference=" << stats.reference_at_maximum
                  << " non_finite=" << stats.first_non_finite << '\n';
    ++totals.cases;
    totals.max_rel_l2 = std::max(totals.max_rel_l2, stats.relative_l2);
    totals.max_abs    = std::max(totals.max_abs, stats.maximum_absolute_error);
    totals.max_ratio  = std::max(totals.max_ratio, stats.maximum_absolute_error / limit);
    return pass ? 0 : 1;
}

enum class Mode { Ring, Paged };

// Device K/V store of one layer: a ring of kCapacity slots or pages through a block table, with
// `lanes` lanes / table rows. Every byte starts as the sentinel.
class Store {
public:
    Store(Mode mode, int Hkv, int lanes, int max_length, std::uint32_t seed)
        : mode_(mode), Hkv_(Hkv), lanes_(lanes) {
        if (mode_ == Mode::Ring) {
            elems_ = static_cast<std::size_t>(D) * kPadded * Hkv_ * lanes_;
        } else {
            logical_pages_ = (max_length + kPage - 1) / kPage;
            frames_        = logical_pages_ * lanes_ + 3;
            elems_         = static_cast<std::size_t>(D) * kPage * Hkv_ * frames_;
            std::vector<int> order(frames_);
            std::iota(order.begin(), order.end(), 0);
            std::shuffle(order.begin(), order.end(), std::mt19937(seed));
            table_.assign(static_cast<std::size_t>(logical_pages_) * lanes_, -1);
            for (int r = 0; r < lanes_; ++r)
                for (int b = 0; b < logical_pages_; ++b)
                    table_[b + static_cast<std::size_t>(logical_pages_) * r] =
                        order[b + logical_pages_ * r];
            d_table_ = to_device(table_);
        }
        k_ = std::make_unique<GuardedDeviceBuffer>(elems_ * 2);
        v_ = std::make_unique<GuardedDeviceBuffer>(elems_ * 2);
        k_->fill(0xff);
        v_->fill(0xff);
        arrivals_.fill(0);
    }

    // Every call leaves the arrival words zero.
    int arrivals_clear(const std::string& id) const {
        cuda_synchronize();
        const auto words = from_device<std::int32_t>(arrivals_, kArrivalWords);
        const bool clear = std::all_of(words.begin(), words.end(), [](int x) { return x == 0; });
        if (!clear) std::cerr << id << ": arrival words not zero after the calls\n";
        return clear ? 0 : 1;
    }

    Tensor arrivals() const { return Tensor(arrivals_.p, DType::I32, {kArrivalWords}); }

    std::size_t index(int lane, int x, int g, int d) const {
        if (mode_ == Mode::Ring) {
            const int slot = x % kCapacity;
            return d + static_cast<std::size_t>(D) *
                           (slot + static_cast<std::size_t>(kPadded) *
                                       (g + static_cast<std::size_t>(Hkv_) * lane));
        }
        const int frame = table_[x / kPage + static_cast<std::size_t>(logical_pages_) * lane];
        return d + static_cast<std::size_t>(D) *
                       (x % kPage + static_cast<std::size_t>(kPage) *
                                        (g + static_cast<std::size_t>(Hkv_) * frame));
    }

    ops::GlimmerRingView ring(void* k, void* v) const {
        ops::GlimmerRingView view;
        view.k        = Tensor(k, DType::BF16, {D, kPadded, Hkv_, lanes_});
        view.v        = Tensor(v, DType::BF16, {D, kPadded, Hkv_, lanes_});
        view.capacity = kCapacity;
        view.arrivals = arrivals();
        return view;
    }

    ops::GlimmerPagedView pages(void* k, void* v) const {
        ops::GlimmerPagedView view;
        view.k_pages      = Tensor(k, DType::BF16, {D, kPage, Hkv_, frames_});
        view.v_pages      = Tensor(v, DType::BF16, {D, kPage, Hkv_, frames_});
        view.block_tables = Tensor(d_table_.p, DType::I32, {logical_pages_, lanes_});
        view.arrivals     = arrivals();
        return view;
    }

    std::unique_ptr<GuardedDeviceBuffer> copy(const GuardedDeviceBuffer& from) const {
        auto to = std::make_unique<GuardedDeviceBuffer>(elems_ * 2);
        cuda_check(cudaMemcpy(to->data(), from.data(), elems_ * 2, cudaMemcpyDeviceToDevice),
                   "copy store");
        cuda_synchronize();
        return to;
    }

    Mode mode_;
    int Hkv_, lanes_;
    int logical_pages_ = 0, frames_ = 0;
    std::size_t elems_ = 0;
    std::vector<int> table_;
    DeviceBuffer d_table_;
    std::unique_ptr<GuardedDeviceBuffer> k_, v_;
    // One word per (column, KV head) of the widest split-route call.
    static constexpr std::int32_t kArrivalWords = 8 * 16 * 2;
    DeviceBuffer arrivals_{kArrivalWords * sizeof(std::int32_t)};
};

// One call of either Op through the public entry; envelope = {L + T, L + T} for the pages.
void attention_call(Mode mode, const Store& store, int Hq, int Hkv, int T, int B, void* q, void* kv,
                    std::int64_t column_elements, const void* gate, void* positions, void* lanes,
                    void* cache_k, void* cache_v, ops::GlimmerAttentionEnvelope envelope,
                    void* scratch, std::size_t capacity, void* out, cudaStream_t stream,
                    std::size_t* peak = nullptr) {
    const ops::AttentionHeadGeometry geometry{D, Hq, Hkv};
    auto* parent = static_cast<std::uint16_t*>(kv);
    Tensor tq(q, DType::BF16, {D, Hq, T, B});
    Tensor tk = strided_view(parent + static_cast<std::size_t>(Hq) * D, Hkv, T, B, column_elements);
    Tensor tv =
        strided_view(parent + static_cast<std::size_t>(Hq + Hkv) * D, Hkv, T, B, column_elements);
    Tensor tg = strided_view(const_cast<void*>(gate), Hq, T, B, column_elements);
    Tensor tp(positions, DType::I32, {T, B}), tl(lanes, DType::I32, {B});
    Tensor to(out, DType::BF16, {D, Hq, T, B});
    // A zero capacity still needs a non-empty arena; the Op must not use it.
    DeviceArena workspace(DeviceSpan{scratch, std::max<std::size_t>(capacity, 1)});
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    if (mode == Mode::Ring)
        ops::glimmer_local_attention(tq, tk, tv, gate ? &tg : nullptr, tp, tl, geometry, scale,
                                     kWindow, store.ring(cache_k, cache_v), workspace, to, stream);
    else
        ops::glimmer_global_attention(tq, tk, tv, gate ? &tg : nullptr, tp, tl, geometry, scale,
                                      store.pages(cache_k, cache_v), envelope, workspace, to,
                                      stream);
    cuda_check_last_launch("glimmer attention");
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    cuda_check(cudaStreamIsCapturing(stream, &capture), "capture status");
    if (capture != cudaStreamCaptureStatusNone) return;
    cuda_synchronize(stream);
    digest(from_device<std::uint16_t>(out, static_cast<std::size_t>(D) * Hq * T * B));
    if (peak) *peak = workspace.peak_used() + (workspace.used() != 0 ? (1ull << 62) : 0);
}

std::size_t workspace_bytes(Mode mode, int Hq, int Hkv, int B, int T,
                            ops::GlimmerAttentionEnvelope envelope) {
    const ops::AttentionHeadGeometry geometry{D, Hq, Hkv};
    return mode == Mode::Ring
               ? ops::glimmer_local_attention_workspace_bytes(geometry, B, T, T)
               : ops::glimmer_global_attention_workspace_bytes(geometry, envelope, B, T, T);
}

// One batch row's sequence: synthetic history, then blocks checked against the oracle, against a
// gated call, and (T <= 16) against the same positions split into other blocks bit for bit.
class Sequence {
public:
    Sequence(std::string name, Mode mode, int Hq, int Hkv, int max_length, std::uint32_t seed,
             AttentionTotals& totals)
        : name_(std::move(name)), mode_(mode), Hq_(Hq), Hkv_(Hkv), max_length_(max_length),
          seed_(seed), totals_(totals), store_(mode, Hkv, 2, max_length, seed + 5) {
        K_.assign(static_cast<std::size_t>(max_length) * Hkv_ * D, kSentinel);
        V_.assign(K_.size(), kSentinel);
        d_lane_ = to_device(std::vector<int>{1});
    }

    // Synthetic committed history of `length` positions: rows still retained are written.
    void history(int length) {
        const std::size_t count = static_cast<std::size_t>(length) * Hkv_ * D;
        auto k                  = random_bf16(count, seed_ + 11 + length, -1.73f, 1.73f);
        auto v                  = random_bf16(count, seed_ + 12 + length, -2.0f, 2.0f);
        std::copy(k.begin(), k.end(), K_.begin());
        std::copy(v.begin(), v.end(), V_.begin());
        std::fill(K_.begin() + count, K_.end(), kSentinel);
        std::fill(V_.begin() + count, V_.end(), kSentinel);
        std::vector<std::uint16_t> hk(store_.elems_, kSentinel), hv(store_.elems_, kSentinel);
        const int first = retained_from(length);
        for (int x = first; x < length; ++x)
            for (int g = 0; g < Hkv_; ++g)
                for (int d = 0; d < D; ++d) {
                    const std::size_t at = store_.index(1, x, g, d);
                    hk[at]               = K_[row(x, g) + d];
                    hv[at]               = V_[row(x, g) + d];
                }
        store_.k_->copy_from_host(hk.data(), hk.size() * 2);
        store_.v_->copy_from_host(hv.data(), hv.size() * 2);
        length_ = length;
    }

    int block(int T, bool replay) {
        const int L = length_;
        if (L + T > max_length_) throw std::logic_error("sequence exceeds max_length");
        const std::uint32_t seed   = seed_ + 1000U * static_cast<std::uint32_t>(++blocks_);
        const std::int64_t columns = static_cast<std::int64_t>(2 * Hq_ + 2 * Hkv_) * D;
        auto q      = random_bf16(static_cast<std::size_t>(T) * Hq_ * D, seed + 1, -6.7f, 6.7f);
        auto parent = random_bf16(static_cast<std::size_t>(T) * columns, seed + 2, -1.73f, 1.73f);
        auto vparts = random_bf16(static_cast<std::size_t>(T) * columns, seed + 3, -2.0f, 2.0f);
        auto gparts = random_bf16(static_cast<std::size_t>(T) * columns, seed + 4, -6.0f, 6.0f);
        for (int t = 0; t < T; ++t) {
            const std::size_t c = static_cast<std::size_t>(t) * columns;
            // [unused | k | v | gate]
            std::copy_n(vparts.begin() + c + (Hq_ + Hkv_) * D, Hkv_ * D,
                        parent.begin() + c + (Hq_ + Hkv_) * D);
            std::copy_n(gparts.begin() + c + (Hq_ + 2 * Hkv_) * D, Hq_ * D,
                        parent.begin() + c + (Hq_ + 2 * Hkv_) * D);
            for (int g = 0; g < Hkv_; ++g)
                for (int d = 0; d < D; ++d) {
                    K_[row(L + t, g) + d] = parent[c + (Hq_ + g) * D + d];
                    V_[row(L + t, g) + d] = parent[c + (Hq_ + Hkv_ + g) * D + d];
                }
        }
        std::vector<int> positions(T);
        std::iota(positions.begin(), positions.end(), L);

        std::vector<double> expected(q.size());
        const double scale = static_cast<double>(static_cast<float>(1.0 / std::sqrt(double(D))));
        const auto key     = [&](int s, int g) { return &K_[row(s, g)]; };
        const auto value   = [&](int s, int g) { return &V_[row(s, g)]; };
        parallel_for(T * Hq_, [&](int item) {
            const int t = item / Hq_, h = item % Hq_, p = L + t;
            const int lo = mode_ == Mode::Ring ? std::max(0, p - kWindow + 1) : 0;
            attention_oracle(&q[static_cast<std::size_t>(t) * Hq_ * D], Hq_, Hkv_, lo, p, scale,
                             key, value, h, &expected[(static_cast<std::size_t>(t) * Hq_ + h) * D]);
        });

        auto d_q = to_device(q), d_parent = to_device(parent), d_pos = to_device(positions);
        GuardedDeviceBuffer out(q.size() * 2);
        out.fill(0xff);
        const ops::GlimmerAttentionEnvelope envelope{static_cast<std::uint32_t>(L + T),
                                                     static_cast<std::uint32_t>(L + T)};
        const std::size_t capacity = workspace_bytes(mode_, Hq_, Hkv_, 1, T, envelope);
        GuardedDeviceBuffer scratch(std::max<std::size_t>(capacity, 1));
        scratch.fill(0xa7);
        auto repeat_k = store_.copy(*store_.k_), repeat_v = store_.copy(*store_.v_);
        std::unique_ptr<GuardedDeviceBuffer> split_k[2], split_v[2];
        if (replay)
            for (int i = 0; i < 2; ++i) {
                split_k[i] = store_.copy(*store_.k_);
                split_v[i] = store_.copy(*store_.v_);
            }

        DeviceContext device;
        const std::string id = label(L, T);
        int failures         = 0;
        std::size_t peak     = 0;
        attention_call(mode_, store_, Hq_, Hkv_, T, 1, d_q.p, d_parent.p, columns, nullptr, d_pos.p,
                       d_lane_.p, store_.k_->data(), store_.v_->data(), envelope, scratch.data(),
                       capacity, out.data(), device.stream, &peak);
        if (peak != capacity) {
            std::cerr << id << ": workspace query " << capacity << " != peak " << peak << '\n';
            ++failures;
        }
        const auto got = from_device<std::uint16_t>(out.data(), q.size());
        failures += check_attention(id, got, expected, totals_);

        {
            // The same call with the gate: equal to the ungated out followed by sigmoid_mul.
            GuardedDeviceBuffer gated(q.size() * 2), reference(q.size() * 2);
            cuda_check(cudaMemcpyAsync(reference.data(), out.data(), q.size() * 2,
                                       cudaMemcpyDeviceToDevice, device.stream),
                       "copy out");
            // sigmoid_mul takes a contiguous gate: gather the gate rows of the parent.
            std::vector<std::uint16_t> gate(q.size());
            for (int t = 0; t < T; ++t)
                std::copy_n(parent.begin() + static_cast<std::size_t>(t) * columns +
                                (Hq_ + 2 * Hkv_) * D,
                            Hq_ * D, gate.begin() + static_cast<std::size_t>(t) * Hq_ * D);
            auto d_gate = to_device(gate);
            cuda_synchronize();
            Tensor tg(d_gate.p, DType::BF16, {static_cast<std::int32_t>(q.size())}),
                tr(reference.data(), DType::BF16, {static_cast<std::int32_t>(q.size())});
            ops::sigmoid_mul(tg, tr, device.stream);
            attention_call(mode_, store_, Hq_, Hkv_, T, 1, d_q.p, d_parent.p, columns,
                           static_cast<std::uint16_t*>(d_parent.p) + (Hq_ + 2 * Hkv_) * D, d_pos.p,
                           d_lane_.p, repeat_k->data(), repeat_v->data(), envelope, scratch.data(),
                           capacity, gated.data(), device.stream);
            cuda_synchronize(device.stream);
            failures += verify_exact((id + " gated == sigmoid_mul(ungated)").c_str(),
                                     from_device<std::uint16_t>(gated.data(), q.size()),
                                     from_device<std::uint16_t>(reference.data(), q.size()));
            failures += same_store(id + " repeated call", *repeat_k, *repeat_v);
        }
        failures += out.verify_guards(id + " out") + scratch.verify_guards(id + " scratch");
        failures += verify_exact((id + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(d_q, q.size()), q);
        failures += verify_exact((id + " k/v/gate unchanged").c_str(),
                                 from_device<std::uint16_t>(d_parent, parent.size()), parent);

        if (replay) {
            // The same positions in other blocks: one token per call, and two halves.
            const std::vector<std::vector<int>> partitions{std::vector<int>(T, 1),
                                                           {T / 2, T - T / 2}};
            for (int which = 0; which < 2; ++which) {
                if (which == 1 && T < 2) continue;
                GuardedDeviceBuffer split_out(q.size() * 2);
                int t0 = 0;
                for (const int n : partitions[which]) {
                    if (n == 0) continue;
                    const ops::GlimmerAttentionEnvelope e{static_cast<std::uint32_t>(L + t0 + n),
                                                          static_cast<std::uint32_t>(L + t0 + n)};
                    const std::size_t bytes = workspace_bytes(mode_, Hq_, Hkv_, 1, n, e);
                    DeviceBuffer s(std::max<std::size_t>(bytes, 1));
                    attention_call(mode_, store_, Hq_, Hkv_, n, 1,
                                   static_cast<std::uint16_t*>(d_q.p) +
                                       static_cast<std::size_t>(t0) * Hq_ * D,
                                   static_cast<std::uint16_t*>(d_parent.p) +
                                       static_cast<std::size_t>(t0) * columns,
                                   columns, nullptr, static_cast<int*>(d_pos.p) + t0, d_lane_.p,
                                   split_k[which]->data(), split_v[which]->data(), e, s.p, bytes,
                                   static_cast<std::uint16_t*>(split_out.data()) +
                                       static_cast<std::size_t>(t0) * Hq_ * D,
                                   device.stream);
                    cuda_synchronize(device.stream);
                    t0 += n;
                }
                const std::string what = id + (which == 0 ? " tokenwise" : " halves");
                const auto split_got   = from_device<std::uint16_t>(split_out.data(), q.size());
                if (query_bits(L + T, T) && query_bits(L + T / 2, T / 2))
                    failures += verify_exact((what + " out bits").c_str(), split_got, got);
                else
                    failures += check_attention(what, split_got, expected, totals_);
                failures += same_store(what, *split_k[which], *split_v[which]);
            }
        }
        length_ = L + T;
        return failures;
    }

    // Retained rows equal the oracle history bit for bit; every other byte is the sentinel.
    int verify_store() {
        const auto k = from_device<std::uint16_t>(store_.k_->data(), store_.elems_);
        const auto v = from_device<std::uint16_t>(store_.v_->data(), store_.elems_);
        std::vector<char> owned(store_.elems_, 0);
        long bad = 0;
        for (int x = retained_from(length_); x < length_; ++x)
            for (int g = 0; g < Hkv_; ++g)
                for (int d = 0; d < D; ++d) {
                    const std::size_t at = store_.index(1, x, g, d);
                    owned[at]            = 1;
                    bad += k[at] != K_[row(x, g) + d] || v[at] != V_[row(x, g) + d];
                }
        for (std::size_t i = 0; i < store_.elems_; ++i)
            bad += !owned[i] && (k[i] != kSentinel || v[i] != kSentinel);
        std::cout << name_ << ": store rows and untouched bytes, mismatches=" << bad << '\n';
        int failures = bad != 0 ? 1 : 0;
        failures += store_.arrivals_clear(name_);
        failures += store_.k_->verify_guards(name_ + " store K") +
                    store_.v_->verify_guards(name_ + " store V");
        return failures;
    }

private:
    // Whether a call of T tokens that ends at `visible` keys has per-query bits.
    bool query_bits(int visible, int T) const {
        return T <= 16 || (mode_ == Mode::Paged && T <= ops::glimmer_query_bits_tokens(
                                                            static_cast<std::uint32_t>(visible)));
    }

    int retained_from(int length) const {
        return mode_ == Mode::Ring ? std::max(0, length - kCapacity) : 0;
    }

    std::size_t row(int x, int g) const { return (static_cast<std::size_t>(x) * Hkv_ + g) * D; }

    std::string label(int L, int T) const {
        return name_ + " L=" + std::to_string(L) + " T=" + std::to_string(T);
    }

    int same_store(const std::string& what, const GuardedDeviceBuffer& k,
                   const GuardedDeviceBuffer& v) const {
        int failures = verify_exact((what + " store K").c_str(),
                                    from_device<std::uint16_t>(k.data(), store_.elems_),
                                    from_device<std::uint16_t>(store_.k_->data(), store_.elems_));
        failures += verify_exact((what + " store V").c_str(),
                                 from_device<std::uint16_t>(v.data(), store_.elems_),
                                 from_device<std::uint16_t>(store_.v_->data(), store_.elems_));
        return failures;
    }

    std::string name_;
    Mode mode_;
    int Hq_, Hkv_, max_length_;
    std::uint32_t seed_;
    AttentionTotals& totals_;
    Store store_;
    std::vector<std::uint16_t> K_, V_;
    DeviceBuffer d_lane_;
    int length_ = 0, blocks_ = 0;
};

// A decode-route call without its arrival words, or over a ring shorter than window + 15, is
// rejected.
int reject_local() {
    const int Hq = 16, Hkv = 1;
    const std::int64_t columns = static_cast<std::int64_t>(2 * Hq + 2 * Hkv) * D;
    Store store(Mode::Ring, Hkv, 1, 1, 51);
    DeviceBuffer q(Hq * D * 2), parent(columns * 2), out(Hq * D * 2), pos(4), lane(4),
        scratch(std::size_t{1} << 20);
    q.fill(0);
    parent.fill(0);
    pos.fill(0);
    lane.fill(0);
    auto* rows = static_cast<std::uint16_t*>(parent.p);
    const Tensor tq(q.p, DType::BF16, {D, Hq, 1, 1}), tp(pos.p, DType::I32, {1, 1}),
        tl(lane.p, DType::I32, {1});
    const Tensor tk = strided_view(rows + Hq * D, Hkv, 1, 1, columns);
    const Tensor tv = strided_view(rows + (Hq + Hkv) * D, Hkv, 1, 1, columns);
    Tensor to(out.p, DType::BF16, {D, Hq, 1, 1});
    const auto call = [&](const ops::GlimmerRingView& ring) {
        DeviceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        ops::glimmer_local_attention(tq, tk, tv, nullptr, tp, tl, {D, Hq, Hkv}, 0.088f, kWindow,
                                     ring, workspace, to, nullptr);
    };
    ops::GlimmerRingView no_words   = store.ring(store.k_->data(), store.v_->data());
    no_words.arrivals               = Tensor{};
    ops::GlimmerRingView short_ring = store.ring(store.k_->data(), store.v_->data());
    short_ring.capacity             = kWindow + 14;
    int failures =
        expect_invalid_argument("local without arrival words", "arrivals", [&] { call(no_words); });
    failures += expect_invalid_argument("local ring of window + 14", "ring capacity",
                                        [&] { call(short_ring); });
    return failures;
}

int qualify_local(AttentionTotals& totals) {
    int failures = reject_local();
    {
        // The window boundary: a first query at p = 2046 .. 2049 (the key at distance 2047 is
        // visible, the one at 2048 is not), then T = 2, 16, 17.
        Sequence s("local 16/1 window", Mode::Ring, 16, 1, 2400, 11, totals);
        s.history(2046);
        for (int i = 0; i < 4; ++i) failures += s.block(1, false);
        failures += s.block(2, true);
        failures += s.block(16, true);
        failures += s.block(17, true);
        failures += s.verify_store();
    }
    {
        // A wrapped ring, a T = 16 verification across the ring's physical edge (slot 0), decode.
        Sequence s("local 16/1 wrapped", Mode::Ring, 16, 1, 6600, 12, totals);
        s.history(3 * kCapacity - 8);
        failures += s.block(16, true);
        failures += s.block(1, true);
        failures += s.block(4, true);
        failures += s.block(300, false);
        failures += s.verify_store();
    }
    {
        // Prefill from empty longer than the ring, then decode.
        Sequence s("local 16/1 prefill", Mode::Ring, 16, 1, 2400, 13, totals);
        s.history(0);
        failures += s.block(2100, true);
        failures += s.block(1, true);
        failures += s.verify_store();
    }
    {
        Sequence s("local 32/2", Mode::Ring, 32, 2, 4800, 14, totals);
        s.history(2047);
        failures += s.block(1, true);
        failures += s.block(16, true);
        failures += s.block(17, false);
        failures += s.block(700, false);
        failures += s.verify_store();
    }
    return failures;
}

int qualify_global(AttentionTotals& totals) {
    int failures = 0;
    {
        // Page edges: 1, 63, 64, 65 visible keys, then 2, 16, 17 and a prefill block.
        Sequence s("global 16/1 pages", Mode::Paged, 16, 1, 1200, 21, totals);
        s.history(0);
        failures += s.block(1, true);
        s.history(62);
        for (int i = 0; i < 3; ++i) failures += s.block(1, true);
        failures += s.block(2, true);
        failures += s.block(16, true);
        failures += s.block(17, true);
        failures += s.block(600, false);
        failures += s.verify_store();
    }
    {
        // 8k keys, across the chunk-size step at 4096 visible keys within one call.
        Sequence s("global 16/1 8k", Mode::Paged, 16, 1, 8400, 22, totals);
        s.history(4090);
        failures += s.block(16, true);
        s.history(8190);
        failures += s.block(1, true);
        failures += s.block(1, true);
        failures += s.block(16, true);
        failures += s.block(17, false);
        failures += s.verify_store();
    }
    {
        Sequence s("global 16/1 128k", Mode::Paged, 16, 1, 131080, 23, totals);
        s.history(131071);
        failures += s.block(1, false);
        failures += s.block(2, true);
        failures += s.verify_store();
    }
    {
        Sequence s("global 32/2", Mode::Paged, 32, 2, 9000, 24, totals);
        s.history(8191);
        failures += s.block(1, true);
        failures += s.block(16, true);
        failures += s.block(300, false);
        failures += s.verify_store();
    }
    return failures;
}

// B rows in one call against one row per call, bit for bit (outputs and stores), and the B-row
// call against the oracle. Rows use lanes / table rows in another order than the batch.
int run_batch(Mode mode, int Hq, int Hkv, int B, int T, std::uint32_t seed,
              AttentionTotals& totals) {
    const int lanes = 16;
    const std::vector<int> lengths =
        mode == Mode::Ring ? std::vector<int>{1500, 37,   900, 2047, 130, 2063, 5,    4000,
                                              1,    2048, 64,  3001, 511, 2049, 1023, 256}
                           : std::vector<int>{1,   62, 63,   64,  200,  1000, 4090, 9000,
                                              128, 65, 2048, 511, 7001, 3,    1023, 640};
    const int max_length = 9100;
    Store store(mode, Hkv, lanes, max_length, seed);
    std::vector<int> row_lane(B), positions(static_cast<std::size_t>(T) * B);
    for (int b = 0; b < B; ++b) row_lane[b] = (3 * b + 5) % lanes;
    // History of every lane: random rows for all positions it retains.
    std::vector<std::vector<std::uint16_t>> K(lanes), V(lanes);
    std::vector<std::uint16_t> hk(store.elems_, kSentinel), hv(store.elems_, kSentinel);
    for (int b = 0; b < B; ++b) {
        const int lane = row_lane[b], L = lengths[b];
        K[lane] =
            random_bf16(static_cast<std::size_t>(L + T) * Hkv * D, seed + 10 + b, -1.73f, 1.73f);
        V[lane]         = random_bf16(K[lane].size(), seed + 20 + b, -2.0f, 2.0f);
        const int first = mode == Mode::Ring ? std::max(0, L - kCapacity) : 0;
        for (int x = first; x < L; ++x)
            for (int g = 0; g < Hkv; ++g)
                for (int d = 0; d < D; ++d) {
                    const std::size_t at = store.index(lane, x, g, d);
                    hk[at]               = K[lane][(static_cast<std::size_t>(x) * Hkv + g) * D + d];
                    hv[at]               = V[lane][(static_cast<std::size_t>(x) * Hkv + g) * D + d];
                }
        for (int t = 0; t < T; ++t) positions[t + static_cast<std::size_t>(T) * b] = L + t;
    }
    store.k_->copy_from_host(hk.data(), hk.size() * 2);
    store.v_->copy_from_host(hv.data(), hv.size() * 2);
    const std::int64_t columns = static_cast<std::int64_t>(2 * Hq + 2 * Hkv) * D;
    auto q      = random_bf16(static_cast<std::size_t>(T) * B * Hq * D, seed + 1, -6.7f, 6.7f);
    auto parent = random_bf16(static_cast<std::size_t>(T) * B * columns, seed + 2, -6.0f, 6.0f);
    for (int b = 0; b < B; ++b)
        for (int t = 0; t < T; ++t)
            for (int g = 0; g < Hkv; ++g)
                for (int d = 0; d < D; ++d) {
                    const std::size_t c = (static_cast<std::size_t>(b) * T + t) * columns;
                    const std::size_t x =
                        (static_cast<std::size_t>(lengths[b] + t) * Hkv + g) * D + d;
                    parent[c + (Hq + g) * D + d]       = K[row_lane[b]][x];
                    parent[c + (Hq + Hkv + g) * D + d] = V[row_lane[b]][x];
                }
    std::vector<double> expected(q.size());
    const double scale = static_cast<double>(static_cast<float>(1.0 / std::sqrt(double(D))));
    parallel_for(B * T * Hq, [&](int item) {
        const int col = item / Hq, h = item % Hq, b = col / T, t = col % T;
        const int lane = row_lane[b], p = lengths[b] + t;
        const auto key = [&](int s, int g) {
            return &K[lane][(static_cast<std::size_t>(s) * Hkv + g) * D];
        };
        const auto value = [&](int s, int g) {
            return &V[lane][(static_cast<std::size_t>(s) * Hkv + g) * D];
        };
        const int lo = mode == Mode::Ring ? std::max(0, p - kWindow + 1) : 0;
        attention_oracle(&q[static_cast<std::size_t>(col) * Hq * D], Hq, Hkv, lo, p, scale, key,
                         value, h, &expected[(static_cast<std::size_t>(col) * Hq + h) * D]);
    });
    auto d_q = to_device(q), d_parent = to_device(parent), d_pos = to_device(positions),
         d_lanes = to_device(row_lane);
    const std::uint32_t top =
        static_cast<std::uint32_t>(*std::max_element(lengths.begin(), lengths.begin() + B) + T);
    DeviceContext device;
    GuardedDeviceBuffer out(q.size() * 2), single(q.size() * 2), ungated(q.size() * 2);
    auto k1 = store.copy(*store.k_), v1 = store.copy(*store.v_);
    auto k2 = store.copy(*store.k_), v2 = store.copy(*store.v_);
    const std::string id = std::string(mode == Mode::Ring ? "local" : "global") + " " +
                           std::to_string(Hq) + "/" + std::to_string(Hkv) +
                           " batch B=" + std::to_string(B) + " T=" + std::to_string(T);
    const auto* gate = static_cast<std::uint16_t*>(d_parent.p) + (Hq + 2 * Hkv) * D;
    {
        const ops::GlimmerAttentionEnvelope e{1, top};
        const std::size_t bytes = workspace_bytes(mode, Hq, Hkv, B, T, e);
        DeviceBuffer s(std::max<std::size_t>(bytes, 1));
        attention_call(mode, store, Hq, Hkv, T, B, d_q.p, d_parent.p, columns, gate, d_pos.p,
                       d_lanes.p, store.k_->data(), store.v_->data(), e, s.p, bytes, out.data(),
                       device.stream);
        // The same rows ungated, for the oracle: the gate is qualified by its bit equality with
        // sigmoid_mul, whose second rounding the FP64 criterion does not cover.
        attention_call(mode, store, Hq, Hkv, T, B, d_q.p, d_parent.p, columns, nullptr, d_pos.p,
                       d_lanes.p, k2->data(), v2->data(), e, s.p, bytes, ungated.data(),
                       device.stream);
    }
    for (int b = 0; b < B; ++b) {
        const ops::GlimmerAttentionEnvelope e{static_cast<std::uint32_t>(lengths[b] + T),
                                              static_cast<std::uint32_t>(lengths[b] + T)};
        const std::size_t bytes = workspace_bytes(mode, Hq, Hkv, 1, T, e);
        DeviceBuffer s(std::max<std::size_t>(bytes, 1));
        const std::size_t col = static_cast<std::size_t>(b) * T;
        attention_call(mode, store, Hq, Hkv, T, 1,
                       static_cast<std::uint16_t*>(d_q.p) + col * Hq * D,
                       static_cast<std::uint16_t*>(d_parent.p) + col * columns, columns,
                       gate + col * columns, static_cast<int*>(d_pos.p) + col,
                       static_cast<int*>(d_lanes.p) + b, k1->data(), v1->data(), e, s.p, bytes,
                       static_cast<std::uint16_t*>(single.data()) + col * Hq * D, device.stream);
    }
    cuda_synchronize(device.stream);
    int failures = 0;
    failures +=
        check_attention(id, from_device<std::uint16_t>(ungated.data(), q.size()), expected, totals);
    failures += verify_exact((id + " ungated store K").c_str(),
                             from_device<std::uint16_t>(k2->data(), store.elems_),
                             from_device<std::uint16_t>(k1->data(), store.elems_));
    failures += verify_exact((id + " rows in one call == one row per call").c_str(),
                             from_device<std::uint16_t>(out.data(), q.size()),
                             from_device<std::uint16_t>(single.data(), q.size()));
    failures += verify_exact((id + " store K").c_str(),
                             from_device<std::uint16_t>(store.k_->data(), store.elems_),
                             from_device<std::uint16_t>(k1->data(), store.elems_));
    failures += verify_exact((id + " store V").c_str(),
                             from_device<std::uint16_t>(store.v_->data(), store.elems_),
                             from_device<std::uint16_t>(v1->data(), store.elems_));
    failures += store.arrivals_clear(id);
    std::cout << id << (failures ? " FAIL" : " OK") << '\n';
    return failures;
}

int qualify_batch(AttentionTotals& totals) {
    int failures = 0;
    for (const Mode mode : {Mode::Ring, Mode::Paged}) {
        failures += run_batch(mode, 16, 1, 8, 1, 31, totals);
        failures += run_batch(mode, 16, 1, 8, 16, 32, totals);
        failures += run_batch(mode, 32, 2, 3, 4, 33, totals);
        failures += run_batch(mode, 32, 2, 16, 1, 34, totals);
    }
    return failures;
}

// T columns of B rows in one global call against one column per call, or against pieces that carry
// the route of the one call, bit for bit (outputs and stores). Every call has the envelope of a
// long store, as the model's decode and verification graphs do, whatever its positions; the pages
// of a row are scattered over the store.
class ColumnsCase {
public:
    ColumnsCase(int Hq, int Hkv, int max_length, std::uint32_t seed)
        : Hq_(Hq), Hkv_(Hkv), max_length_(max_length), seed_(seed),
          store_(Mode::Paged, Hkv, 2, max_length, seed) {
        const auto k = random_bf16(store_.elems_, seed + 1, -1.73f, 1.73f);
        const auto v = random_bf16(store_.elems_, seed + 2, -2.0f, 2.0f);
        store_.k_->copy_from_host(k.data(), k.size() * 2);
        store_.v_->copy_from_host(v.data(), v.size() * 2);
    }

    // `lengths` holds the committed length of each row; row b uses table row 1 - b. `pieces`: the
    // tokens of each piece of the one row (empty: one column per call).
    int run(const std::vector<int>& lengths, int T, std::vector<int> pieces = {}) {
        const int B = static_cast<int>(lengths.size()), C = T * B;
        const std::int64_t columns = static_cast<std::int64_t>(2 * Hq_ + 2 * Hkv_) * D;
        const std::size_t outs     = static_cast<std::size_t>(C) * Hq_ * D;
        const std::uint32_t seed   = seed_ + 100U * static_cast<std::uint32_t>(++calls_);
        auto d_q                   = to_device(random_bf16(outs, seed + 3, -6.7f, 6.7f));
        auto d_parent =
            to_device(random_bf16(static_cast<std::size_t>(C) * columns, seed + 4, -2.0f, 2.0f));
        std::vector<int> positions(C), rows(B);
        std::string id = "global " + std::to_string(Hq_) + "/" + std::to_string(Hkv_) +
                         " columns T=" + std::to_string(T) + " L=";
        for (int b = 0; b < B; ++b) {
            rows[b] = 1 - b;
            std::iota(positions.begin() + b * T, positions.begin() + (b + 1) * T, lengths[b]);
            id += (b != 0 ? "," : "") + std::to_string(lengths[b]);
        }
        auto d_pos = to_device(positions), d_rows = to_device(rows);
        ops::GlimmerAttentionEnvelope wide{1, static_cast<std::uint32_t>(max_length_)};
        if (pieces.empty()) {
            pieces.assign(static_cast<std::size_t>(C), 1);
        } else {
            wide.route_tokens = static_cast<std::uint32_t>(T);
            id += " in " + std::to_string(pieces.size()) + " pieces";
        }
        const std::size_t bytes = workspace_bytes(Mode::Paged, Hq_, Hkv_, B, T, wide);
        DeviceBuffer scratch(std::max<std::size_t>(bytes, 1)), together(outs * 2), single(outs * 2);
        auto k1 = store_.copy(*store_.k_), v1 = store_.copy(*store_.v_);
        auto k2 = store_.copy(*store_.k_), v2 = store_.copy(*store_.v_);
        DeviceContext device;
        const auto call = [&](int first, int t, int b, GuardedDeviceBuffer& k,
                              GuardedDeviceBuffer& v, DeviceBuffer& out) {
            auto* parent         = static_cast<std::uint16_t*>(d_parent.p) + first * columns;
            const std::size_t at = static_cast<std::size_t>(first) * Hq_ * D;
            attention_call(
                Mode::Paged, store_, Hq_, Hkv_, t, b, static_cast<std::uint16_t*>(d_q.p) + at,
                parent, columns, parent + (Hq_ + 2 * Hkv_) * D, static_cast<int*>(d_pos.p) + first,
                static_cast<int*>(d_rows.p) + first / T, k.data(), v.data(), wide, scratch.p, bytes,
                static_cast<std::uint16_t*>(out.p) + at, device.stream);
        };
        call(0, T, B, *k1, *v1, together);
        for (int c = 0; const int t : pieces) {
            call(c, t, 1, *k2, *v2, single);
            c += t;
        }
        cuda_synchronize(device.stream);
        int bad = verify_exact((id + " out").c_str(), from_device<std::uint16_t>(together, outs),
                               from_device<std::uint16_t>(single, outs));
        bad += verify_exact((id + " store K").c_str(),
                            from_device<std::uint16_t>(k1->data(), store_.elems_),
                            from_device<std::uint16_t>(k2->data(), store_.elems_));
        bad += verify_exact((id + " store V").c_str(),
                            from_device<std::uint16_t>(v1->data(), store_.elems_),
                            from_device<std::uint16_t>(v2->data(), store_.elems_));
        bad += store_.arrivals_clear(id);
        std::cout << id << (bad ? " FAIL" : " OK") << '\n';
        return bad;
    }

private:
    int Hq_, Hkv_, max_length_;
    std::uint32_t seed_;
    Store store_;
    int calls_ = 0;
};

int qualify_columns() {
    int failures = 0;
    {
        // A round of 8 from an empty store, inside a page, across a page edge, and across the
        // steps of the chunk size (every 4096 visible keys) up to 128k.
        ColumnsCase c(16, 1, 131200, 61);
        for (const int L :
             {0,    3,    57,   60,   63,    64,    100,   2040,   4088,   4090,   4091,  4092,
              4095, 4096, 8187, 8188, 65531, 65532, 65536, 100000, 131067, 131068, 131072})
            failures += c.run({L}, 8);
        // Widths that leave the last group of columns short, and the widest call.
        for (const int T : {2, 3, 5, 7, 16})
            for (const int L : {60, 4090, 65530}) failures += c.run({L}, T);
        // Two rows of different lengths, each over its own pages.
        failures += c.run({4092, 100}, 8);
        failures += c.run({57, 131060}, 7);
    }
    {
        ColumnsCase c(32, 2, 66000, 62);
        for (const int L : {60, 4092, 65532}) failures += c.run({L}, 8);
        failures += c.run({65531, 4090}, 5);
    }
    return failures;
}

// Global calls of more than 16 tokens with per-query bits, up to the last one and past it: the
// launches they are made of, their first envelope and the one before it; and the pieces of longer
// calls.
int qualify_long_columns(AttentionTotals& totals) {
    constexpr int kFirst = 32768;
    const int most       = ops::glimmer_query_bits_tokens(kFirst);
    int failures         = 0;
    if (most <= 16 || ops::glimmer_query_bits_tokens(kFirst - 1) != 16) {
        std::cerr << "per-query bits do not begin at " << kFirst << " keys\n";
        ++failures;
    }
    {
        Sequence s("global 16/1 32k", Mode::Paged, 16, 1, kFirst + 1100, 25, totals);
        s.history(kFirst - 18);
        failures += s.block(17, true);
        s.history(kFirst - 17);
        for (const int T : {17, 16, 18, 31, 32, 33, 64, 65, most, most + 1})
            failures += s.block(T, true);
        failures += s.verify_store();
    }
    {
        Sequence s("global 32/2 32k", Mode::Paged, 32, 2, kFirst + 100, 26, totals);
        s.history(kFirst);
        failures += s.block(37, true);
        failures += s.verify_store();
    }
    {
        // Every step of the chunk size inside a call, and a page in every state of filling.
        ColumnsCase c(16, 1, 131400, 63);
        for (const int L : {0, 57, 4000, 65500, 130990})
            for (const int T : {17, 100, most}) failures += c.run({L}, T);
        failures += c.run({65500}, 2148, {2048, 100});
        failures += c.run({100}, most + 1, {17, most - 16});
    }
    {
        ColumnsCase c(32, 2, 66000, 64);
        failures += c.run({65500}, 100);
    }
    return failures;
}

// One call of T columns captured in a CUDA Graph and replayed at other positions equals the eager
// call at those positions bit for bit (outputs and stores). The pages are captured with a wide
// envelope. At T = 1 the decode route combines its chunks in the split kernel; at T = 8 its grid is
// too large to be resident at once and the finish kernel combines them.
int run_graph(Mode mode, std::uint32_t seed, int T) {
    const int Hq = 16, Hkv = 1, max_length = 9000;
    Store store(mode, Hkv, 2, max_length, seed);
    {
        auto hk = random_bf16(store.elems_, seed + 1, -1.73f, 1.73f);
        auto hv = random_bf16(store.elems_, seed + 2, -2.0f, 2.0f);
        store.k_->copy_from_host(hk.data(), hk.size() * 2);
        store.v_->copy_from_host(hv.data(), hv.size() * 2);
    }
    const std::int64_t columns = static_cast<std::int64_t>(2 * Hq + 2 * Hkv) * D;
    const std::size_t outs     = static_cast<std::size_t>(T) * Hq * D;
    auto d_q                   = to_device(random_bf16(outs, seed + 3, -6.7f, 6.7f));
    auto d_parent =
        to_device(random_bf16(static_cast<std::size_t>(T) * columns, seed + 4, -2.f, 2.f));
    auto d_lane = to_device(std::vector<int>{1});
    DeviceBuffer d_pos(static_cast<std::size_t>(T) * 4);
    // copy_from_host settles the default stream: a bare pageable cudaMemcpy may return before the
    // positions land, and the replay on the non-blocking stream would read the previous ones.
    const auto set_positions = [&](int p) {
        std::vector<int> positions(T);
        std::iota(positions.begin(), positions.end(), p);
        d_pos.copy_from_host(positions.data(), positions.size() * 4);
    };
    const ops::GlimmerAttentionEnvelope wide{1, static_cast<std::uint32_t>(max_length)};
    const std::size_t bytes = workspace_bytes(mode, Hq, Hkv, 1, T, wide);
    DeviceBuffer scratch(std::max<std::size_t>(bytes, 1)), graph_out(outs * 2), eager_out(outs * 2);
    auto eager_k = store.copy(*store.k_), eager_v = store.copy(*store.v_);
    DeviceContext device;
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    const void* gate     = static_cast<std::uint16_t*>(d_parent.p) + (Hq + 2 * Hkv) * D;
    {
        // One eager call first, so that first-use launch setup happens outside the capture.
        auto warm_k = store.copy(*store.k_), warm_v = store.copy(*store.v_);
        set_positions(0);
        attention_call(mode, store, Hq, Hkv, T, 1, d_q.p, d_parent.p, columns, gate, d_pos.p,
                       d_lane.p, warm_k->data(), warm_v->data(), wide, scratch.p, bytes,
                       graph_out.p, device.stream);
        cuda_synchronize(device.stream);
    }
    cuda_check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal), "capture");
    attention_call(mode, store, Hq, Hkv, T, 1, d_q.p, d_parent.p, columns, gate, d_pos.p, d_lane.p,
                   store.k_->data(), store.v_->data(), wide, scratch.p, bytes, graph_out.p,
                   device.stream);
    cuda_check(cudaStreamEndCapture(device.stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    int failures = 0;
    for (const int p : {100, 2047, 2048, 5000, 8191 - T + 1, 63}) {
        set_positions(p);
        cuda_check(cudaGraphLaunch(exec, device.stream), "replay");
        const ops::GlimmerAttentionEnvelope exact{static_cast<std::uint32_t>(p + T),
                                                  static_cast<std::uint32_t>(p + T)};
        const std::size_t eb = workspace_bytes(mode, Hq, Hkv, 1, T, exact);
        DeviceBuffer s(std::max<std::size_t>(eb, 1));
        attention_call(mode, store, Hq, Hkv, T, 1, d_q.p, d_parent.p, columns, gate, d_pos.p,
                       d_lane.p, eager_k->data(), eager_v->data(), exact, s.p, eb, eager_out.p,
                       device.stream);
        cuda_synchronize(device.stream);
        const std::string id = std::string(mode == Mode::Ring ? "local" : "global") +
                               " graph T=" + std::to_string(T) + " replay p=" + std::to_string(p);
        int bad = verify_exact((id + " out").c_str(), from_device<std::uint16_t>(graph_out, outs),
                               from_device<std::uint16_t>(eager_out, outs));
        bad += verify_exact((id + " store K").c_str(),
                            from_device<std::uint16_t>(store.k_->data(), store.elems_),
                            from_device<std::uint16_t>(eager_k->data(), store.elems_));
        bad += verify_exact((id + " store V").c_str(),
                            from_device<std::uint16_t>(store.v_->data(), store.elems_),
                            from_device<std::uint16_t>(eager_v->data(), store.elems_));
        std::cout << id << (bad ? " FAIL" : " OK") << '\n';
        failures += bad;
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return failures + store.arrivals_clear("graph");
}

int qualify_graph() {
    int failures = 0;
    for (const int T : {1, 8})
        failures += run_graph(Mode::Ring, 41, T) + run_graph(Mode::Paged, 42, T);
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    std::set<std::string> parts;
    for (int i = 1; i < argc; ++i) parts.insert(argv[i]);
    const auto wanted = [&](const char* part) { return parts.empty() || parts.count(part) != 0; };
    try {
        int failures = 0;
        AttentionTotals totals;
        const auto part = [&](const char* name, const std::function<int()>& body) {
            if (!wanted(name)) return;
            g_digest = 1469598103934665603ULL;
            failures += body();
            std::printf("digest %s %016llx\n", name, static_cast<unsigned long long>(g_digest));
        };
        part("qk_prep", [&] { return qualify_prep(); });
        part("local", [&] { return qualify_local(totals); });
        part("global", [&] { return qualify_global(totals); });
        part("batch", [&] { return qualify_batch(totals); });
        part("columns", [&] { return qualify_columns(); });
        part("long_columns", [&] { return qualify_long_columns(totals); });
        part("graph", [&] { return qualify_graph(); });
        std::cout << "attention cases=" << totals.cases << " max_rel_l2=" << totals.max_rel_l2
                  << " max_abs=" << totals.max_abs << " max_abs/limit=" << totals.max_ratio << '\n';
        std::cout << (failures == 0 ? "PASS" : "FAIL") << " glimmer_attention\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "glimmer_attention: " << error.what() << '\n';
        std::cout << "FAIL glimmer_attention\n";
        return 1;
    }
}
