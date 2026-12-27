// Qualification of include/ninfer/ops/glimmer_attention_k8v4.h: the page bytes against a host
// codec (for V one that searches the representable values), the attention against an FP64 oracle
// over the rows that codec decodes.
// Usage: ninfer_glimmer_attention_k8v4_test [sequence|batch|graph|reject]... (default: all).

#include "ninfer/ops/glimmer_attention_k8v4.h"
#include "ninfer/ops/sigmoid_mul.h"

#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

constexpr int D                  = 128;
constexpr int kPage              = 64;
constexpr int kKeyGroup          = 64;
constexpr int kGroup             = 16;   // of V
constexpr std::uint8_t kSentinel = 0xff; // as a scale it decodes to NaN

// Bytes of a row in the planes of K codes, K scales, V codes and V scales.
constexpr std::array<int, 4> kRowBytes{D, 2 * (D / kKeyGroup), D / 2, D / kGroup};

// Relative RMS error: 1.7e-3 from the rounding of the output to BF16, up to 4.4e-3 from the scores
// and values summed in FP16, for scores of 4 nat RMS as here.
constexpr ReductionCriterion kCriterion{
    /*relative_l2*/ 6.0e-3,
    /*gross_absolute*/ 2.0e-3,
    /*gross_relative_to_max_reference*/ 1.0e-2,
};

// ----------------------------------------------------------------------------------------------
// Host codec
// ----------------------------------------------------------------------------------------------

constexpr std::array<double, 8> kE2M1{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};

double e4m3(int code) {
    const int e = code >> 3, m = code & 7;
    return e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
}

// The code of the nearest of `count` ascending values, the even one of two equally near.
template <class Value>
int nearest(double x, int count, const Value& value) {
    int best = 0;
    for (int c = 1; c < count; ++c) {
        const double d = std::abs(x - value(c)), least = std::abs(x - value(best));
        if (d < least || (d == least && c % 2 == 0)) best = c;
    }
    return best;
}

enum class Side { Key, Value };

struct EncodedRow {
    std::vector<std::uint8_t> codes, scales;
    std::array<float, D> values{}; // decoded
};

EncodedRow encode_key(const std::uint16_t* row) {
    EncodedRow out{std::vector<std::uint8_t>(kRowBytes[0]),
                   std::vector<std::uint8_t>(kRowBytes[1])};
    for (int group = 0; group < D / kKeyGroup; ++group) {
        float top = 0.0F;
        for (int i = 0; i < kKeyGroup; ++i)
            top = std::max(top, std::abs(bf16_to_f32(row[group * kKeyGroup + i])));
        const std::uint16_t bits = quantized_weight::detail::f32_to_f16(top / 127.0F);
        const float scale        = quantized_weight::detail::f16_to_f32(bits),
                    inverse      = scale > 0.0F ? 1.0F / scale : 0.0F;
        std::memcpy(&out.scales[2 * group], &bits, 2);
        for (int i = 0; i < kKeyGroup; ++i) {
            const int d    = group * kKeyGroup + i;
            const int code = std::clamp(
                static_cast<int>(std::nearbyint(bf16_to_f32(row[d]) * inverse)), -127, 127);
            const int half = d % 2, lane = d % 8 / 2, eight = d % 16 / 8, sixteen = d / 16;
            out.codes[4 * (8 * lane + sixteen) + eight + 2 * half] =
                static_cast<std::uint8_t>(code + 128);
            out.values[d] = static_cast<float>(code) * scale;
        }
    }
    return out;
}

EncodedRow encode_value(const std::uint16_t* row) {
    EncodedRow out{std::vector<std::uint8_t>(kRowBytes[2]),
                   std::vector<std::uint8_t>(kRowBytes[3])};
    for (int group = 0; group < D / kGroup; ++group) {
        double top = 0.0;
        for (int i = 0; i < kGroup; ++i)
            top = std::max(top, std::abs(double(bf16_to_f32(row[group * kGroup + i]))));
        int scale = 0;
        if (top != 0.0)
            scale = nearest(std::clamp(top / 6.0, std::ldexp(1.0, -9), 448.0), 0x7f,
                            [](int c) { return e4m3(c); });
        out.scales[group] = static_cast<std::uint8_t>(scale);
        for (int i = 0; i < kGroup; ++i) {
            const int d    = group * kGroup + i;
            const double x = bf16_to_f32(row[d]);
            int code       = 0;
            if (scale != 0) {
                code = nearest(std::abs(x) / e4m3(scale), 8, [](int c) { return kE2M1[c]; });
                if (std::signbit(x)) code |= 8;
            }
            const int at = 8 * (2 * (d % 8) + d / 64) + d % 64 / 8; // in nibbles
            out.codes[at / 2] |= static_cast<std::uint8_t>(code << (4 * (at % 2)));
            const double value = kE2M1[code & 7] * e4m3(scale);
            out.values[d]      = static_cast<float>((code & 8) != 0 ? -value : value);
        }
    }
    return out;
}

EncodedRow encode(Side side, const std::uint16_t* row) {
    return side == Side::Key ? encode_key(row) : encode_value(row);
}

// ----------------------------------------------------------------------------------------------
// Helpers
// ----------------------------------------------------------------------------------------------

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

// One activation row of a KV head. Most have values within `reach`; every 8th row exercises the
// codec: groups of zeros, exact ties of the codes and of the scale, the smallest scales.
void fill_row(Side side, std::uint16_t* row, std::uint32_t seed) {
    const float reach = side == Side::Key ? 1.73F : 2.0F;
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> uniform(-reach, reach);
    for (int d = 0; d < D; ++d) row[d] = f32_to_bf16(uniform(generator));
    if (seed % 8 != 0) return;
    if (side == Side::Key) {
        // Zeros, or a scale that is subnormal in FP16 or rounds to zero; then ties of the codes
        // under the scale 2^-4.
        const float small =
            seed % 32 == 0 ? 0.0F : std::ldexp(1.0F / reach, seed % 16 == 0 ? -15 : -19);
        for (int i = 0; i < kKeyGroup; ++i) {
            row[i]             = f32_to_bf16(small * uniform(generator));
            row[kKeyGroup + i] = f32_to_bf16((i % 2 == 0 ? 0.5F + i : -0.5F - i) / 16.0F);
        }
        row[D - 1] = f32_to_bf16(127.0F / 16.0F);
        return;
    }
    const auto put = [&](int group, int i, float x) { row[group * kGroup + i] = f32_to_bf16(x); };
    for (int i = 0; i < kGroup; ++i) {
        put(0, i, 0.0F);
        const float tie[8] = {0.25F, 0.75F, 1.25F, 1.75F, 2.5F, 3.5F, 5.0F, 6.0F};
        put(1, i, i < 8 ? tie[i] : -tie[i - 8]);
        put(2, i, std::ldexp(uniform(generator) / reach, -8)); // around the scale 2^-9
        put(3, i, std::ldexp(uniform(generator) / reach, -13));
    }
    put(4, 3, 6.375F); // max / 6 lies halfway between two scales
    put(5, 7, -0.0F);
    put(6, 0, seed % 16 == 0 ? 6.0F : 5.8125F);
}

// The K/V of one layer: pages through a block table with `lanes` rows, and the host's image of
// every byte. Bytes never written hold the sentinel.
class Store {
public:
    Store(int kv_heads, int lanes, int max_length, std::uint32_t seed)
        : heads_(kv_heads), lanes_(lanes), logical_pages_((max_length + kPage - 1) / kPage),
          frames_(logical_pages_ * lanes + 3) {
        std::vector<int> order(frames_);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937(seed));
        table_.assign(order.begin(), order.begin() + logical_pages_ * lanes);
        d_table_ = to_device(table_);
        for (int plane = 0; plane < 4; ++plane) {
            host_[plane].assign(plane_bytes(plane), kSentinel);
            device_[plane] = std::make_unique<GuardedDeviceBuffer>(plane_bytes(plane));
        }
    }

    // Places the row of (lane, position, KV head) in the host image.
    void put(Side side, int lane, int x, int g, const EncodedRow& row) {
        const int first         = side == Side::Key ? 0 : 2;
        const std::size_t frame = table_[x / kPage + logical_pages_ * lane];
        const std::size_t at    = (frame * heads_ + g) * kPage + x % kPage;
        std::copy(row.codes.begin(), row.codes.end(), &host_[first][at * kRowBytes[first]]);
        std::copy(row.scales.begin(), row.scales.end(),
                  &host_[first + 1][at * kRowBytes[first + 1]]);
    }

    void upload() {
        for (int plane = 0; plane < 4; ++plane)
            device_[plane]->copy_from_host(host_[plane].data(), host_[plane].size());
    }

    // Another store with the same bytes on the device.
    Store copy() const {
        Store other(heads_, lanes_, logical_pages_ * kPage, 0);
        other.table_   = table_;
        other.d_table_ = to_device(table_);
        for (int plane = 0; plane < 4; ++plane)
            cuda_check(cudaMemcpy(other.device_[plane]->data(), device_[plane]->data(),
                                  plane_bytes(plane), cudaMemcpyDeviceToDevice),
                       "copy store");
        cuda_synchronize();
        return other;
    }

    ops::GlimmerK8v4PagedView view() const {
        ops::GlimmerK8v4PagedView view;
        const auto plane = [&](int i, DType dtype, int row) {
            return Tensor(device_[i]->data(), dtype, {row, kPage, heads_, frames_});
        };
        view.k_codes      = plane(0, DType::U8, kRowBytes[0]);
        view.k_scales     = plane(1, DType::FP16, kRowBytes[1] / 2);
        view.v_codes      = plane(2, DType::U8, kRowBytes[2]);
        view.v_scales     = plane(3, DType::U8, kRowBytes[3]);
        view.block_tables = Tensor(d_table_.p, DType::I32, {logical_pages_, lanes_});
        return view;
    }

    // Every byte on the device against a host image, written rows and sentinel alike.
    int check(const std::string& what, const Store& image) const {
        static constexpr const char* kNames[] = {"K codes", "K scales", "V codes", "V scales"};
        int failures                          = 0;
        for (int plane = 0; plane < 4; ++plane) {
            failures +=
                verify_exact((what + " " + kNames[plane]).c_str(),
                             from_device<std::uint8_t>(device_[plane]->data(), plane_bytes(plane)),
                             image.host_[plane]);
            failures += device_[plane]->verify_guards(what + " " + kNames[plane]);
        }
        return failures;
    }

private:
    std::size_t plane_bytes(int plane) const {
        return static_cast<std::size_t>(frames_) * heads_ * kPage * kRowBytes[plane];
    }

    int heads_, lanes_, logical_pages_, frames_;
    std::vector<int> table_;
    DeviceBuffer d_table_;
    std::array<std::vector<std::uint8_t>, 4> host_;
    std::array<std::unique_ptr<GuardedDeviceBuffer>, 4> device_;
};

struct Totals {
    int cases         = 0;
    double max_rel_l2 = 0.0, max_ratio = 0.0;
};

int check_attention(const std::string& name, const std::vector<std::uint16_t>& got_bits,
                    const std::vector<double>& expected, Totals& totals) {
    std::vector<double> got(got_bits.size());
    for (std::size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(got_bits[i]);
    const auto count           = static_cast<std::int64_t>(got.size());
    const ReductionStats stats = compute_reduction_stats(got.data(), expected.data(), count);
    const double limit         = gross_error_limit(stats, kCriterion);
    const bool pass            = reduction_passes(stats, count, kCriterion);
    std::cout << name << ": rel_l2=" << stats.relative_l2
              << " max_abs=" << stats.maximum_absolute_error << " limit=" << limit
              << (pass ? "" : " FAIL") << '\n';
    ++totals.cases;
    totals.max_rel_l2 = std::max(totals.max_rel_l2, stats.relative_l2);
    totals.max_ratio  = std::max(totals.max_ratio, stats.maximum_absolute_error / limit);
    return pass ? 0 : 1;
}

// The inputs of one call: q, and the k, v and gate rows as views of a parent [q | k | v | gate].
struct Inputs {
    int Hq, Hkv, T, B;
    std::vector<std::uint16_t> q, parent;
    std::vector<int> positions, rows;
    DeviceBuffer d_q, d_parent, d_positions, d_rows;

    Inputs(int query_heads, int kv_heads, int tokens, int batch, std::uint32_t seed)
        : Hq(query_heads), Hkv(kv_heads), T(tokens), B(batch),
          q(random_bf16(std::size_t(T) * B * Hq * D, seed + 1, -6.7F, 6.7F)),
          parent(random_bf16(std::size_t(T) * B * row_elements(), seed + 2, -6.0F, 6.0F)),
          positions(T * B), rows(B) {
        for (int c = 0; c < T * B; ++c)
            for (int g = 0; g < Hkv; ++g) {
                fill_row(Side::Key, &parent[k_at(c, g)], seed + 17U * c + 5U * g + 3);
                fill_row(Side::Value, &parent[v_at(c, g)], seed + 19U * c + 7U * g + 4);
            }
    }

    std::size_t row_elements() const { return std::size_t(2 * Hq + 2 * Hkv) * D; }

    std::size_t k_at(int c, int g) const { return c * row_elements() + (Hq + g) * D; }

    std::size_t v_at(int c, int g) const { return c * row_elements() + (Hq + Hkv + g) * D; }

    std::size_t outputs() const { return std::size_t(T) * B * Hq * D; }

    void upload() {
        d_q         = to_device(q);
        d_parent    = to_device(parent);
        d_positions = to_device(positions);
        d_rows      = to_device(rows);
    }
};

std::size_t workspace_bytes(const Inputs& in, int T, int B,
                            ops::GlimmerAttentionEnvelope envelope) {
    return ops::glimmer_global_attention_k8v4_workspace_bytes({D, in.Hq, in.Hkv}, envelope, B, T,
                                                              T);
}

// Columns [first, first + T B) of the inputs in one call through the public entry; `scratch` holds
// its workspace.
void launch(const Inputs& in, int first, int T, int B, bool gated, const Store& store,
            ops::GlimmerAttentionEnvelope envelope, GuardedDeviceBuffer& scratch, void* out,
            cudaStream_t stream) {
    const ops::AttentionHeadGeometry geometry{D, in.Hq, in.Hkv};
    auto* parent    = static_cast<std::uint16_t*>(in.d_parent.p) + first * in.row_elements();
    const auto view = [&](int row, int heads) {
        Tensor t(parent + std::size_t(row) * D, DType::BF16, {D, heads, T, B});
        t.nb[2] = in.row_elements() * 2;
        t.nb[3] = in.row_elements() * 2 * T;
        return t;
    };
    const std::size_t at = std::size_t(first) * in.Hq * D;
    const Tensor q(static_cast<std::uint16_t*>(in.d_q.p) + at, DType::BF16, {D, in.Hq, T, B});
    const Tensor k = view(in.Hq, in.Hkv), v = view(in.Hq + in.Hkv, in.Hkv),
                 gate = view(in.Hq + 2 * in.Hkv, in.Hq);
    const Tensor positions(static_cast<int*>(in.d_positions.p) + first, DType::I32, {T, B}),
        rows(static_cast<int*>(in.d_rows.p) + first / in.T, DType::I32, {B});
    Tensor o(static_cast<std::uint16_t*>(out) + at, DType::BF16, {D, in.Hq, T, B});
    DeviceArena workspace(DeviceSpan{scratch.data(), scratch.bytes()});
    ops::glimmer_global_attention_k8v4(q, k, v, gated ? &gate : nullptr, positions, rows, geometry,
                                       static_cast<float>(1.0 / std::sqrt(double(D))), store.view(),
                                       envelope, workspace, o, stream);
    cuda_check_last_launch("glimmer_global_attention_k8v4");
    const std::size_t used = workspace.peak_used(), most = workspace_bytes(in, T, B, envelope);
    if (envelope.route_tokens == 0 ? used != most : used > most)
        throw std::logic_error("workspace query != peak");
}

// launch over a scratch of exactly its workspace, and the end of its work.
void call(const Inputs& in, int first, int T, int B, bool gated, const Store& store,
          ops::GlimmerAttentionEnvelope envelope, void* out, cudaStream_t stream) {
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes(in, T, B, envelope), 1));
    scratch.fill(0xa7);
    launch(in, first, T, B, gated, store, envelope, scratch, out, stream);
    cuda_synchronize(stream);
    if (scratch.verify_guards("workspace") != 0) throw std::logic_error("workspace guard");
}

ops::GlimmerAttentionEnvelope exactly(int keys) {
    return {static_cast<std::uint32_t>(keys), static_cast<std::uint32_t>(keys)};
}

std::vector<std::uint16_t> host(const GuardedDeviceBuffer& out) {
    return from_device<std::uint16_t>(out.data(), out.bytes() / 2);
}

// The decoded rows of one batch row's sequence.
struct History {
    std::vector<float> k, v; // [D, Hkv, position]
};

void record(History& history, const EncodedRow& k, const EncodedRow& v, int x, int g, int Hkv) {
    const std::size_t at = (std::size_t(x) * Hkv + g) * D;
    std::copy(k.values.begin(), k.values.end(), history.k.begin() + at);
    std::copy(v.values.begin(), v.values.end(), history.v.begin() + at);
}

// `length` committed positions of a lane, encoded by the host.
History synthetic_history(Store& store, int lane, int Hkv, int length, int max_length,
                          std::uint32_t seed) {
    History history;
    history.k.assign(std::size_t(max_length) * Hkv * D, 0.0F);
    history.v.assign(history.k.size(), 0.0F);
    std::vector<EncodedRow> rows(std::size_t(length) * Hkv * 2);
    parallel_for(length * Hkv, [&](int i) {
        std::array<std::uint16_t, D> row;
        for (const Side side : {Side::Key, Side::Value}) {
            const int at = 2 * i + (side == Side::Value);
            fill_row(side, row.data(), seed + 3U * at);
            rows[at] = encode(side, row.data());
        }
    });
    for (int i = 0; i < length * Hkv; ++i) {
        store.put(Side::Key, lane, i / Hkv, i % Hkv, rows[2 * i]);
        store.put(Side::Value, lane, i / Hkv, i % Hkv, rows[2 * i + 1]);
        record(history, rows[2 * i], rows[2 * i + 1], i / Hkv, i % Hkv, Hkv);
    }
    return history;
}

// Rows of column c appended at its position by the host.
void append(const Inputs& in, int c, Store& store, History& history) {
    for (int g = 0; g < in.Hkv; ++g) {
        const EncodedRow k = encode(Side::Key, &in.parent[in.k_at(c, g)]);
        const EncodedRow v = encode(Side::Value, &in.parent[in.v_at(c, g)]);
        store.put(Side::Key, in.rows[c / in.T], in.positions[c], g, k);
        store.put(Side::Value, in.rows[c / in.T], in.positions[c], g, v);
        record(history, k, v, in.positions[c], g, in.Hkv);
    }
}

void oracle(const Inputs& in, int c, int h, const History& history, double* out) {
    const int g = h / (in.Hq / in.Hkv), n = in.positions[c] + 1;
    const double scale = static_cast<float>(1.0 / std::sqrt(double(D)));
    std::array<double, D> q, acc{};
    for (int d = 0; d < D; ++d) q[d] = bf16_to_f32(in.q[(std::size_t(c) * in.Hq + h) * D + d]);
    std::vector<double> logits(n);
    double top = -std::numeric_limits<double>::infinity(), sum = 0.0;
    for (int s = 0; s < n; ++s) {
        const float* k = &history.k[(std::size_t(s) * in.Hkv + g) * D];
        double dot     = 0.0;
        for (int d = 0; d < D; ++d) dot += q[d] * k[d];
        top = std::max(top, logits[s] = scale * dot);
    }
    for (int s = 0; s < n; ++s) {
        const float* v = &history.v[(std::size_t(s) * in.Hkv + g) * D];
        const double w = std::exp(logits[s] - top);
        sum += w;
        for (int d = 0; d < D; ++d) acc[d] += w * v[d];
    }
    for (int d = 0; d < D; ++d) out[d] = acc[d] / sum;
}

// ----------------------------------------------------------------------------------------------
// Parts
// ----------------------------------------------------------------------------------------------

// One sequence in table row 1 of 2: blocks against the oracle, the gate against sigmoid_mul, and
// bit for bit the same positions in several calls: one token per call and two halves for T <= 16,
// three parts that name the T of the block for a longer one.
class Sequence {
public:
    Sequence(int Hq, int Hkv, int max_length, std::uint32_t seed, Totals& totals)
        : Hq_(Hq), Hkv_(Hkv), max_length_(max_length), seed_(seed), totals_(totals),
          store_(Hkv, 2, max_length, seed) {}

    void history(int length) {
        store_   = Store(Hkv_, 2, max_length_, seed_ + length);
        history_ = synthetic_history(store_, 1, Hkv_, length, max_length_, seed_ + 11U * length);
        store_.upload();
        length_ = length;
    }

    int block(int T) {
        Inputs in(Hq_, Hkv_, T, 1, seed_ + 100003U * static_cast<std::uint32_t>(++blocks_));
        in.rows[0] = 1;
        std::iota(in.positions.begin(), in.positions.end(), length_);
        in.upload();
        const Store before = store_.copy();
        for (int c = 0; c < T; ++c) append(in, c, store_, history_);
        std::vector<double> expected(in.outputs());
        parallel_for(T * Hq_, [&](int i) {
            oracle(in, i / Hq_, i % Hq_, history_, &expected[std::size_t(i) * D]);
        });
        const std::string id = "global " + std::to_string(Hq_) + "/" + std::to_string(Hkv_) +
                               " L=" + std::to_string(length_) + " T=" + std::to_string(T);
        DeviceContext device;
        GuardedDeviceBuffer out(in.outputs() * 2), gated(in.outputs() * 2);
        call(in, 0, T, 1, false, store_, exactly(length_ + T), out.data(), device.stream);
        const auto got = host(out);
        int failures   = check_attention(id, got, expected, totals_);
        failures += store_.check(id, store_) + out.verify_guards(id + " out");
        {
            // The gate: ungated out followed by sigmoid_mul.
            const Store store = before.copy();
            call(in, 0, T, 1, true, store, exactly(length_ + T), gated.data(), device.stream);
            std::vector<std::uint16_t> gate(in.outputs());
            for (int c = 0; c < T; ++c)
                std::copy_n(&in.parent[c * in.row_elements() + (Hq_ + 2 * Hkv_) * D], Hq_ * D,
                            &gate[std::size_t(c) * Hq_ * D]);
            const auto d_gate = to_device(gate);
            Tensor g(d_gate.p, DType::BF16, {static_cast<int>(gate.size())}),
                o(out.data(), DType::BF16, {static_cast<int>(gate.size())});
            ops::sigmoid_mul(g, o, device.stream);
            cuda_synchronize(device.stream);
            failures += verify_exact((id + " gated").c_str(), host(gated), host(out));
            failures += store.check(id + " gated", store_);
        }
        if (T > 1 && T <= 16) {
            for (const bool halves : {false, true}) {
                const Store store = before.copy();
                GuardedDeviceBuffer split(in.outputs() * 2);
                for (int c = 0; c < T;) {
                    const int n = !halves ? 1 : c == 0 ? T / 2 : T - T / 2;
                    call(in, c, n, 1, false, store, exactly(length_ + c + n), split.data(),
                         device.stream);
                    c += n;
                }
                const std::string what = id + (halves ? " halves" : " tokenwise");
                failures += verify_exact(what.c_str(), host(split), got);
                failures += store.check(what, store_);
            }
        }
        if (T > 16) {
            const auto parts = [&](int route, const Store& store) {
                GuardedDeviceBuffer split(in.outputs() * 2);
                int c = 0;
                for (const int end : {T / 2, T - std::min(T / 4, 10), T}) {
                    auto envelope         = exactly(length_ + end);
                    envelope.route_tokens = static_cast<std::uint32_t>(route);
                    call(in, c, end - c, 1, false, store, envelope, split.data(), device.stream);
                    c = end;
                }
                return host(split);
            };
            const Store store = before.copy(), alone = before.copy();
            failures += verify_exact((id + " parts").c_str(), parts(T, store), got);
            failures += store.check(id + " parts", store_);
            const auto other   = parts(0, alone);
            std::size_t differ = 0;
            for (std::size_t i = 0; i < got.size(); ++i) differ += other[i] != got[i];
            std::cout << id << ": parts that do not carry T differ in " << differ << " of "
                      << got.size() << " values\n";
        }
        length_ += T;
        return failures;
    }

private:
    int Hq_, Hkv_, max_length_;
    std::uint32_t seed_;
    Totals& totals_;
    Store store_;
    History history_;
    int length_ = 0, blocks_ = 0;
};

int qualify_sequence(Totals& totals) {
    int failures = 0;
    {
        // Units of 16 keys and pages of 64: 1, 15, 16, 17, 63, 64, 65 visible keys.
        Sequence s(16, 1, 1200, 21, totals);
        s.history(0);
        failures += s.block(1);
        for (const int length : {14, 62}) {
            s.history(length);
            for (int i = 0; i < 3; ++i) failures += s.block(1);
        }
        for (const int T : {2, 8, 16, 17, 40, 600}) failures += s.block(T);
    }
    {
        // 8k keys, across the step of the chunk size at 4096 visible keys within one call.
        Sequence s(16, 1, 8400, 22, totals);
        s.history(4090);
        failures += s.block(16);
        s.history(8190);
        for (const int T : {1, 1, 8, 16, 17, 100}) failures += s.block(T);
    }
    {
        Sequence s(16, 1, 131100, 23, totals);
        s.history(131069);
        for (const int T : {1, 8, 2}) failures += s.block(T);
    }
    {
        Sequence s(32, 2, 9000, 24, totals);
        s.history(8191);
        for (const int T : {1, 16, 300}) failures += s.block(T);
    }
    return failures;
}

// B rows of different lengths in one call under a wide envelope: against the oracle, and against
// one row per call bit for bit. Rows use table rows in another order than the batch.
int run_batch(int Hq, int Hkv, int B, int T, std::uint32_t seed, Totals& totals) {
    constexpr int kLanes = 16, kMaxLength = 9100;
    const std::array<int, 16> lengths{1,   62, 63,   64,  200,  1000, 4090, 9000,
                                      128, 65, 2048, 511, 7001, 3,    1023, 640};
    Store store(Hkv, kLanes, kMaxLength, seed);
    Inputs in(Hq, Hkv, T, B, seed);
    std::vector<History> histories(B);
    for (int b = 0; b < B; ++b) {
        in.rows[b] = (3 * b + 5) % kLanes;
        std::iota(&in.positions[b * T], &in.positions[b * T] + T, lengths[b]);
        histories[b] =
            synthetic_history(store, in.rows[b], Hkv, lengths[b], lengths[b] + T, seed + 1000U * b);
    }
    in.upload();
    store.upload();
    const Store together = store.copy(), single = store.copy();
    for (int c = 0; c < T * B; ++c) append(in, c, store, histories[c / T]);
    std::vector<double> expected(in.outputs());
    parallel_for(T * B * Hq, [&](int i) {
        oracle(in, i / Hq, i % Hq, histories[i / Hq / T], &expected[std::size_t(i) * D]);
    });
    DeviceContext device;
    GuardedDeviceBuffer out(in.outputs() * 2), alone(in.outputs() * 2);
    call(in, 0, T, B, false, together, {1, kMaxLength}, out.data(), device.stream);
    for (int b = 0; b < B; ++b)
        call(in, b * T, T, 1, false, single, exactly(lengths[b] + T), alone.data(), device.stream);
    const std::string id = "global " + std::to_string(Hq) + "/" + std::to_string(Hkv) +
                           " B=" + std::to_string(B) + " T=" + std::to_string(T);
    return check_attention(id, host(out), expected, totals) +
           verify_exact((id + " one row per call").c_str(), host(alone), host(out)) +
           together.check(id, store) + single.check(id + " one row per call", store);
}

int qualify_batch(Totals& totals) {
    return run_batch(16, 1, 8, 1, 31, totals) + run_batch(16, 1, 8, 16, 32, totals) +
           run_batch(32, 2, 3, 4, 33, totals) + run_batch(32, 2, 16, 1, 34, totals);
}

// A call captured in a CUDA Graph with a wide envelope and replayed at other positions equals the
// eager call at those positions, bit for bit.
int run_graph(int T, std::uint32_t seed) {
    constexpr int kMaxLength = 9000;
    Store store(1, 1, kMaxLength, seed);
    (void)synthetic_history(store, 0, 1, kMaxLength, kMaxLength, seed);
    store.upload();
    const Store eager = store.copy();
    Inputs in(16, 1, T, 1, seed);
    in.upload();
    const auto place = [&](int p) {
        std::iota(in.positions.begin(), in.positions.end(), p);
        in.d_positions.copy_from_host(in.positions.data(), in.positions.size() * 4);
    };
    DeviceContext device;
    GuardedDeviceBuffer replayed(in.outputs() * 2), direct(in.outputs() * 2);
    const ops::GlimmerAttentionEnvelope wide{1, kMaxLength};
    place(0);
    {
        // One eager call first, so that first-use launch setup happens outside the capture.
        const Store warm = store.copy();
        call(in, 0, T, 1, true, warm, wide, direct.data(), device.stream);
    }
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    GuardedDeviceBuffer scratch(std::max<std::size_t>(workspace_bytes(in, T, 1, wide), 1));
    cuda_check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal), "capture");
    launch(in, 0, T, 1, true, store, wide, scratch, replayed.data(), device.stream);
    cuda_check(cudaStreamEndCapture(device.stream, &graph), "end capture");
    cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
    int failures = 0;
    for (const int p : {100, 2047, 2048, 5000, 8191 - T + 1, 63}) {
        place(p);
        cuda_check(cudaGraphLaunch(exec, device.stream), "replay");
        cuda_synchronize(device.stream);
        call(in, 0, T, 1, true, eager, exactly(p + T), direct.data(), device.stream);
        const std::string id = "graph T=" + std::to_string(T) + " replay p=" + std::to_string(p);
        failures += verify_exact(id.c_str(), host(replayed), host(direct));
    }
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return failures + scratch.verify_guards("graph workspace");
}

int qualify_graph() { return run_graph(1, 41) + run_graph(8, 42) + run_graph(100, 43); }

int qualify_reject() {
    Store store(1, 1, 64, 51);
    Inputs in(16, 1, 1, 1, 51);
    in.upload();
    GuardedDeviceBuffer out(in.outputs() * 2);
    const ops::AttentionHeadGeometry geometry{D, 16, 1};
    const auto with = [&](const std::function<void(ops::GlimmerK8v4PagedView&)>& change,
                          std::uint32_t route = 0) {
        ops::GlimmerK8v4PagedView view = store.view();
        change(view);
        auto* parent = static_cast<std::uint16_t*>(in.d_parent.p);
        const Tensor q(in.d_q.p, DType::BF16, {D, 16, 1, 1}),
            k(parent + 16 * D, DType::BF16, {D, 1, 1, 1}),
            v(parent + 17 * D, DType::BF16, {D, 1, 1, 1}),
            positions(in.d_positions.p, DType::I32, {1, 1}), rows(in.d_rows.p, DType::I32, {1});
        Tensor o(out.data(), DType::BF16, {D, 16, 1, 1});
        DeviceBuffer scratch(std::size_t{1} << 20);
        DeviceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
        auto envelope         = exactly(1);
        envelope.route_tokens = route;
        ops::glimmer_global_attention_k8v4(q, k, v, nullptr, positions, rows, geometry, 0.088F,
                                           view, envelope, workspace, o, nullptr);
    };
    return expect_invalid_argument("scales of another row size", "K scales",
                                   [&] { with([](auto& view) { view.k_scales.ne[0] = 4; }); }) +
           expect_invalid_argument("planes of different page counts", "V codes",
                                   [&] { with([](auto& view) { view.v_codes.ne[3] -= 1; }); }) +
           expect_invalid_argument("a route past any call", "extent",
                                   [&] { with([](auto&) {}, ~0U); }) +
           expect_invalid_argument("prefill of two rows", "extent", [&] {
               (void)ops::glimmer_global_attention_k8v4_workspace_bytes(geometry, exactly(64), 2,
                                                                        17, 17);
           });
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    std::set<std::string> parts(argv + 1, argv + argc);
    const auto wanted = [&](const char* part) { return parts.empty() || parts.count(part) != 0; };
    try {
        int failures = 0;
        Totals totals;
        if (wanted("sequence")) failures += qualify_sequence(totals);
        if (wanted("batch")) failures += qualify_batch(totals);
        if (wanted("graph")) failures += qualify_graph();
        if (wanted("reject")) failures += qualify_reject();
        std::cout << "attention cases=" << totals.cases << " max_rel_l2=" << totals.max_rel_l2
                  << " max_abs/limit=" << totals.max_ratio << '\n'
                  << (failures == 0 ? "PASS" : "FAIL") << " glimmer_attention_k8v4\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cout << "FAIL glimmer_attention_k8v4: " << error.what() << '\n';
        return 1;
    }
}
