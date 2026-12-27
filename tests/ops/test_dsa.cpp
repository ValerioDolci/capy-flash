// DeepSeek Sparse Attention Ops of Mistral 5 (dsa.h): the plane inventory, dsa_append in both KV
// profiles, dsa_select and dsa_attention, over permuted physical pages, several table rows and
// masked lanes; optionally the three Ops on reference vectors (test_reference).
//
// Oracles:
// - dsa_kv_planes: the inventory of the contract, entry by entry.
// - dsa_append: an independent host encoder of the FP8 group codec (nearest E4M3FN value by
//   search, ties to the even code) builds the expected image of every plane byte for byte,
//   starting from the sentinel the planes were filled with, so a row written to the wrong place or
//   an unrelated row written fails. The indexer key is the FP64 LayerNorm rounded to BF16; where
//   the FP64 value lies within kLayerNormBoundary of a BF16 rounding boundary (relative to the
//   magnitude of the terms entering it) the device may round to either neighbour, and such a row
//   is accepted if its bytes are the codec of one of those choices. These rows are counted.
// - dsa_select and dsa_attention: see their sections.
// - CUDA Graph: captured calls write the same bytes as eager ones.
#include "ninfer/ops/dsa.h"

#include "core/arena.h"
#include "ops/attention_criteria.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using ops::DsaKvProfile;

namespace {

constexpr int kHead              = ops::kDsaHeadDim;
constexpr int kIndex             = ops::kDsaIndexDim;
constexpr int kPage              = kPagedKVPageSize;
constexpr std::uint8_t kSentinel = 0x5A;

// A device LayerNorm element may round to the other BF16 neighbour only when the FP64 value is this
// close to the boundary, relative to |w| * (|t| + mean|x| / sigma) + |b| (t the normalized value):
// sixteen FP32 units, several times the error of an FP32 mean, variance and normalization.
constexpr double kLayerNormBoundary = 0x1p-20;

// ---------------------------------------------------------------------------------------------
// Deterministic inputs.

std::uint64_t splitmix(std::uint64_t key) {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ULL;
    key = (key ^ (key >> 27)) * 0x94d049bb133111ebULL;
    return key ^ (key >> 31);
}

double unit(std::uint64_t key) { return static_cast<double>(splitmix(key) >> 11) * 0x1.0p-53; }

float bf16(double x) { return bf16_to_f32(f32_to_bf16(static_cast<float>(x))); }

std::uint64_t mix(std::uint64_t a, std::uint64_t b, std::uint64_t c = 0, std::uint64_t d = 0) {
    return (((a * 1000003ULL + b) * 1000033ULL + c) * 1000037ULL) + d;
}

// BF16 value of one input element; each row has its own power-of-two magnitude so the group scales
// cover a wide range.
float input_value(int salt, int lane, int position, int d) {
    const int row_exponent = static_cast<int>(splitmix(mix(salt, lane, position, 7)) % 25) - 12;
    const int group_shift =
        d >= 128 ? static_cast<int>(splitmix(mix(salt, lane, position, 9)) % 5) : 0;
    const double x = (2.0 * unit(mix(salt, lane, position, d)) - 1.0) * 3.0;
    return bf16(std::ldexp(x, row_exponent - group_shift));
}

float index_value(int salt, int lane, int position, int d) {
    const double offset = 0.5 * (unit(mix(salt + 1, lane, position, 1000)) - 0.5);
    return bf16(offset + 2.0 * unit(mix(salt + 1, lane, position, d)) - 1.0);
}

// ---------------------------------------------------------------------------------------------
// Independent FP8 group codec.

double e4m3_value(std::uint8_t code) {
    const int e    = (code >> 3) & 0xF;
    const int m    = code & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (code & 0x80) != 0 ? -v : v;
}

// Values of all 256 codes (the two NaN codes read as zero; the codec never produces them).
const std::array<double, 256>& e4m3_table() {
    static const std::array<double, 256> table = [] {
        std::array<double, 256> t{};
        for (int c = 0; c < 256; ++c) {
            t[static_cast<std::size_t>(c)] =
                (c & 0x7F) == 0x7F ? 0.0 : e4m3_value(static_cast<std::uint8_t>(c));
        }
        return t;
    }();
    return table;
}

// Nearest finite E4M3FN code of v (|v| <= 448), ties to the even code, sign kept (also for zero).
// Positive codes 0..126 increase with their value: binary search for the code at or below |v|.
std::uint8_t e4m3_nearest(double v) {
    const auto& table      = e4m3_table();
    const double magnitude = std::fabs(v);
    int lo = 0, hi = 0x7E;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (table[static_cast<std::size_t>(mid)] <= magnitude) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    int best = lo;
    if (lo < 0x7E) {
        const double below = magnitude - table[static_cast<std::size_t>(lo)];
        const double above = table[static_cast<std::size_t>(lo) + 1] - magnitude;
        if (above < below || (above == below && (lo & 1) != 0)) { best = lo + 1; }
    }
    return static_cast<std::uint8_t>(best | (std::signbit(v) ? 0x80 : 0));
}

struct Group {
    std::vector<std::uint8_t> codes;
    float scale = 0.0F;
};

Group encode_group(const float* x, int n) {
    float amax = 0.0F;
    for (int i = 0; i < n; ++i) { amax = std::max(amax, std::fabs(x[i])); }
    const float raw = amax / 448.0F; // FP32 quotient, as the contract defines it
    std::uint32_t bits;
    std::memcpy(&bits, &raw, 4);
    bits = (bits + 0x007FFFFFU) & 0x7F800000U;
    Group g;
    std::memcpy(&g.scale, &bits, 4);
    const double inverse = g.scale == 0.0F ? 0.0 : 1.0 / static_cast<double>(g.scale);
    g.codes.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double scaled = std::clamp(static_cast<double>(x[i]) * inverse, -448.0, 448.0);
        g.codes[static_cast<std::size_t>(i)] = e4m3_nearest(scaled);
    }
    return g;
}

// ---------------------------------------------------------------------------------------------
// FP64 LayerNorm of the indexer key with its BF16 rounding and the ambiguous elements.

// Round a double to BF16 directly (ties to even), without an FP32 intermediate.
double bf16_rne(double y) {
    if (y == 0.0 || !std::isfinite(y)) { return y; }
    int exponent;
    std::frexp(y, &exponent);                         // |y| in [2^(exponent-1), 2^exponent)
    const int quantum = std::max(exponent - 8, -133); // 8 significant bits, BF16 subnormals
    return std::nearbyint(std::ldexp(y, -quantum)) * std::ldexp(1.0, quantum);
}

// The BF16 neighbour of r on the side of y (r = bf16_rne(y), r != y).
double bf16_neighbour(double r, double y) {
    if (r == 0.0) { return std::copysign(0x1p-133, y); }
    const std::uint16_t bits = f32_to_bf16(static_cast<float>(r));
    const bool away          = std::fabs(y) > std::fabs(r);
    return bf16_to_f32(static_cast<std::uint16_t>(away ? bits + 1 : bits - 1));
}

struct KeyOracle {
    std::vector<float> y;           // the BF16 rounding of the FP64 LayerNorm
    std::vector<int> ambiguous;     // elements near a BF16 rounding boundary
    std::vector<float> alternative; // their other neighbour, per element
};

KeyOracle layer_norm_key(const float* x, const std::vector<float>& w, const std::vector<float>& b) {
    double mean = 0.0, mean_abs = 0.0;
    for (int d = 0; d < kIndex; ++d) {
        mean += x[d];
        mean_abs += std::fabs(static_cast<double>(x[d]));
    }
    mean /= kIndex;
    mean_abs /= kIndex;
    double var = 0.0;
    for (int d = 0; d < kIndex; ++d) { var += (x[d] - mean) * (x[d] - mean); }
    var /= kIndex;
    const double sigma = std::sqrt(var + 1.0e-6);
    KeyOracle o;
    o.y.resize(kIndex);
    o.alternative.assign(kIndex, 0.0F);
    for (int d = 0; d < kIndex; ++d) {
        const double t = (x[d] - mean) / sigma;
        const double y = t * w[static_cast<std::size_t>(d)] + b[static_cast<std::size_t>(d)];
        const double r = bf16_rne(y);
        o.y[static_cast<std::size_t>(d)] = static_cast<float>(r);
        if (r == y) { continue; }
        const double other = bf16_neighbour(r, y);
        const double bound = kLayerNormBoundary * (std::fabs(w[static_cast<std::size_t>(d)]) *
                                                       (std::fabs(t) + mean_abs / sigma) +
                                                   std::fabs(b[static_cast<std::size_t>(d)]));
        if (std::fabs(y - 0.5 * (r + other)) <= bound) {
            o.ambiguous.push_back(d);
            o.alternative[static_cast<std::size_t>(d)] = static_cast<float>(other);
        }
    }
    return o;
}

// ---------------------------------------------------------------------------------------------
// A paged DSA layer of `lanes` sequences of `pages_per_lane` pages each, over permuted pages.

struct Plane {
    std::unique_ptr<GuardedDeviceBuffer> device;
    std::vector<std::uint8_t> expected;
    std::size_t row_bytes = 0;

    Plane() = default;

    Plane(std::size_t row, std::int32_t pages)
        : device(std::make_unique<GuardedDeviceBuffer>(row * kPage * pages)),
          expected(row * kPage * static_cast<std::size_t>(pages), kSentinel), row_bytes(row) {
        device->fill(kSentinel);
    }

    void write(std::size_t row, const void* bytes) {
        std::memcpy(expected.data() + row * row_bytes, bytes, row_bytes);
    }
};

struct Layer {
    DsaKvProfile profile;
    int lanes;
    int pages_per_lane;
    int pages;
    int table_stride;
    std::vector<int> table_row; // lane -> block-table row
    std::vector<int> tables;    // I32 [table_stride, lanes]
    DeviceBuffer d_tables, d_rows;
    Plane k, v, ks, vs, ic, is;
    ops::DsaKvLayerView view;

    Layer(DsaKvProfile p, int lanes_, int pages_per_lane_, std::uint32_t seed)
        : profile(p), lanes(lanes_), pages_per_lane(pages_per_lane_),
          pages(lanes_ * pages_per_lane_ + 3), table_stride(pages_per_lane_ + 1) {
        std::vector<int> physical(static_cast<std::size_t>(pages));
        std::iota(physical.begin(), physical.end(), 0);
        std::shuffle(physical.begin(), physical.end(), std::mt19937(seed));
        tables.assign(static_cast<std::size_t>(table_stride) * lanes, -1);
        for (int b = 0; b < lanes; ++b) {
            table_row.push_back(lanes - 1 - b);
            for (int i = 0; i < pages_per_lane; ++i) {
                tables[static_cast<std::size_t>(table_row.back()) * table_stride + i] =
                    physical[static_cast<std::size_t>(b * pages_per_lane + i)];
            }
        }
        d_tables                 = to_device_i32(tables);
        d_rows                   = to_device_i32(table_row);
        const bool fp8           = p == DsaKvProfile::Fp8E4M3G128;
        const std::size_t kv_row = fp8 ? kHead : 2 * kHead;
        k                        = Plane(kv_row, pages);
        v                        = Plane(kv_row, pages);
        ic                       = Plane(kIndex, pages);
        is                       = Plane(4, pages);
        const DType kv_dtype     = fp8 ? DType::U8 : DType::BF16;
        view.k_codes             = Tensor(k.device->data(), kv_dtype, {kHead, kPage, 1, pages});
        view.v_codes             = Tensor(v.device->data(), kv_dtype, {kHead, kPage, 1, pages});
        view.index_codes         = Tensor(ic.device->data(), DType::U8, {kIndex, kPage, 1, pages});
        view.index_scales        = Tensor(is.device->data(), DType::FP32, {1, kPage, 1, pages});
        if (fp8) {
            ks            = Plane(8, pages);
            vs            = Plane(8, pages);
            view.k_scales = Tensor(ks.device->data(), DType::FP32, {2, kPage, 1, pages});
            view.v_scales = Tensor(vs.device->data(), DType::FP32, {2, kPage, 1, pages});
        }
        view.block_tables = Tensor(d_tables.p, DType::I32, {table_stride, lanes});
        view.profile      = p;
    }

    Tensor rows() const { return Tensor(d_rows.p, DType::I32, {lanes}); }

    // Physical row (page * 64 + slot) of a lane's cache position.
    std::size_t row(int lane, int position) const {
        const int page =
            tables[static_cast<std::size_t>(table_row[static_cast<std::size_t>(lane)]) *
                       table_stride +
                   static_cast<std::size_t>(position / kPage)];
        return static_cast<std::size_t>(page) * kPage + static_cast<std::size_t>(position % kPage);
    }
};

// One call: W columns of B lanes, with their positions and per-lane valid columns.
struct Call {
    int width;
    std::vector<std::vector<int>> positions; // [lane][w]
    std::vector<int> valid;                  // empty: every column
    int salt;
    // Host inputs, column-major (c = w + W*b).
    std::vector<float> k, v, index;
};

Call make_call(int width, const std::vector<int>& first, std::vector<int> valid, int salt) {
    Call call{width, {}, std::move(valid), salt, {}, {}, {}};
    const int lanes           = static_cast<int>(first.size());
    const std::size_t columns = static_cast<std::size_t>(width) * lanes;
    call.k.resize(columns * kHead);
    call.v.resize(columns * kHead);
    call.index.resize(columns * kIndex);
    for (int b = 0; b < lanes; ++b) {
        call.positions.emplace_back();
        for (int w = 0; w < width; ++w) {
            const int t = first[static_cast<std::size_t>(b)] + w;
            call.positions.back().push_back(t);
            const std::size_t c = static_cast<std::size_t>(b) * width + w;
            for (int d = 0; d < kHead; ++d) {
                call.k[c * kHead + d] = input_value(salt, b, t, d);
                call.v[c * kHead + d] = input_value(salt + 50, b, t, d);
            }
            for (int d = 0; d < kIndex; ++d) {
                call.index[c * kIndex + d] = index_value(salt, b, t, d);
            }
        }
    }
    return call;
}

// Column 0 of lane 0: a signed-zero K group, a K group whose amax/448 is a power of two, V codec
// ties at normal and subnormal codes, a V group near the top of the FP32 range. Column 1 of lane
// 0: a constant indexer key (the LayerNorm output is the bias).
void craft(Call& call) {
    float* k = call.k.data();
    for (int d = 0; d < 128; ++d) { k[d] = (d & 1) != 0 ? -0.0F : 0.0F; }
    for (int d = 128; d < 256; ++d) { k[d] = bf16((2.0 * unit(mix(3, d)) - 1.0) * 14.0); }
    k[200]             = -14.0F; // 1.75 * 2^3: scale 2^-5 exactly, code of -448
    float* v           = call.v.data();
    const float ties[] = {448.0F,         1.0625F,         1.1875F, -1.0625F, 248.0F,
                          1.5F * 0x1p-9F, -2.5F * 0x1p-9F, 0.0F,    -0.0F,    3.0F * 0x1p-12F};
    for (int d = 0; d < 128; ++d) { v[d] = d < 10 ? ties[d] : bf16(2.0 * unit(mix(4, d)) - 1.0); }
    for (int d = 128; d < 256; ++d) { v[d] = bf16((2.0 * unit(mix(5, d)) - 1.0) * 1.0e30); }
    std::fill_n(call.index.data() + kIndex, kIndex, 0.75F);
}

struct AppendStats {
    long ambiguous_rows = 0;
    long accepted_rows  = 0;
};

void run_append(Layer& layer, const Call& call, cudaStream_t stream, const DeviceBuffer& w,
                const DeviceBuffer& b) {
    const int W = call.width, B = layer.lanes;
    std::vector<int> cache(static_cast<std::size_t>(W) * B);
    for (int lane = 0; lane < B; ++lane) {
        for (int c = 0; c < W; ++c) {
            cache[static_cast<std::size_t>(lane) * W + c] =
                call.positions[static_cast<std::size_t>(lane)][static_cast<std::size_t>(c)];
        }
    }
    DeviceBuffer dk = to_device_bf16(call.k), dv = to_device_bf16(call.v),
                 di = to_device_bf16(call.index), dc = to_device_i32(cache);
    DeviceBuffer dvalid;
    Tensor valid;
    if (!call.valid.empty()) {
        dvalid = to_device_i32(call.valid);
        valid  = Tensor(dvalid.p, DType::I32, {B});
    }
    ops::dsa_append(Tensor(dk.p, DType::BF16, {kHead, W, B}),
                    Tensor(dv.p, DType::BF16, {kHead, W, B}),
                    Tensor(di.p, DType::BF16, {kIndex, W, B}), Tensor(w.p, DType::BF16, {kIndex}),
                    Tensor(b.p, DType::BF16, {kIndex}), Tensor(dc.p, DType::I32, {W, B}), valid,
                    layer.rows(), layer.view, stream);
    cuda_synchronize(stream);
}

// Writes the expected bytes of every valid column of `call` into the layer's expected image.
// Indexer rows go to `keys` (row, oracle) for the tolerant comparison.
void expect_call(Layer& layer, const Call& call, const std::vector<float>& w,
                 const std::vector<float>& b,
                 std::vector<std::pair<std::size_t, KeyOracle>>& keys) {
    const bool fp8 = layer.profile == DsaKvProfile::Fp8E4M3G128;
    for (int lane = 0; lane < layer.lanes; ++lane) {
        const int valid =
            call.valid.empty() ? call.width : call.valid[static_cast<std::size_t>(lane)];
        for (int c = 0; c < std::min(valid, call.width); ++c) {
            const std::size_t col = static_cast<std::size_t>(lane) * call.width + c;
            const std::size_t row = layer.row(
                lane, call.positions[static_cast<std::size_t>(lane)][static_cast<std::size_t>(c)]);
            for (int part = 0; part < 2; ++part) {
                const float* x = (part == 0 ? call.k : call.v).data() + col * kHead;
                Plane& codes   = part == 0 ? layer.k : layer.v;
                if (!fp8) {
                    std::vector<std::uint16_t> words(kHead);
                    for (int d = 0; d < kHead; ++d) {
                        words[static_cast<std::size_t>(d)] = f32_to_bf16(x[d]);
                    }
                    codes.write(row, words.data());
                    continue;
                }
                std::vector<std::uint8_t> bytes(kHead);
                float scales[2];
                for (int g = 0; g < 2; ++g) {
                    const Group e = encode_group(x + 128 * g, 128);
                    std::copy(e.codes.begin(), e.codes.end(), bytes.begin() + 128 * g);
                    scales[g] = e.scale;
                }
                codes.write(row, bytes.data());
                (part == 0 ? layer.ks : layer.vs).write(row, scales);
            }
            keys.emplace_back(row, layer_norm_key(call.index.data() + col * kIndex, w, b));
        }
    }
}

int compare_plane(const char* label, const Plane& plane) {
    if (plane.device == nullptr) { return 0; }
    std::vector<std::uint8_t> got(plane.expected.size());
    plane.device->copy_to_host(got.data(), got.size());
    int failures = plane.device->verify_guards(label);
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != plane.expected[i]) {
            std::cerr << label << ": byte " << i << " (row " << i / plane.row_bytes << ") is "
                      << int(got[i]) << ", expected " << int(plane.expected[i]) << '\n';
            return failures + 1;
        }
    }
    return failures;
}

// Indexer planes: exact outside the written rows; a written row equals the codec of the BF16
// LayerNorm, or of one choice of the ambiguous elements' neighbours.
int compare_keys(const char* label, const Layer& layer,
                 const std::vector<std::pair<std::size_t, KeyOracle>>& keys, AppendStats& stats) {
    std::vector<std::uint8_t> codes(layer.ic.expected.size());
    std::vector<float> scales(layer.is.expected.size() / 4);
    layer.ic.device->copy_to_host(codes.data(), codes.size());
    layer.is.device->copy_to_host(scales.data(), layer.is.expected.size());
    int failures = layer.ic.device->verify_guards(label) + layer.is.device->verify_guards(label);
    std::vector<std::uint8_t> expected_codes  = layer.ic.expected;
    std::vector<std::uint8_t> expected_scales = layer.is.expected;
    for (const auto& [row, oracle] : keys) {
        if (!oracle.ambiguous.empty()) { ++stats.ambiguous_rows; }
        const auto matches = [&](const std::vector<float>& y) {
            const Group e = encode_group(y.data(), kIndex);
            return std::equal(e.codes.begin(), e.codes.end(), codes.begin() + row * kIndex) &&
                   std::memcmp(&e.scale, &scales[row], 4) == 0;
        };
        Group exact = encode_group(oracle.y.data(), kIndex);
        std::copy(exact.codes.begin(), exact.codes.end(), expected_codes.begin() + row * kIndex);
        std::memcpy(expected_scales.data() + row * 4, &exact.scale, 4);
        if (matches(oracle.y)) { continue; }
        const std::size_t m = oracle.ambiguous.size();
        bool accepted       = false;
        for (std::size_t mask = 1; m <= 12 && mask < (std::size_t{1} << m) && !accepted; ++mask) {
            std::vector<float> y = oracle.y;
            for (std::size_t i = 0; i < m; ++i) {
                if ((mask >> i) & 1U) {
                    const auto d = static_cast<std::size_t>(oracle.ambiguous[i]);
                    y[d]         = oracle.alternative[d];
                }
            }
            accepted = matches(y);
        }
        if (!accepted) {
            std::cerr << label << ": indexer row " << row
                      << " is not the codec of the BF16 LayerNorm (" << m
                      << " ambiguous elements)\n";
            return failures + 1;
        }
        ++stats.accepted_rows;
        std::copy(codes.begin() + row * kIndex, codes.begin() + (row + 1) * kIndex,
                  expected_codes.begin() + row * kIndex);
        std::memcpy(expected_scales.data() + row * 4, &scales[row], 4);
    }
    if (!std::equal(codes.begin(), codes.end(), expected_codes.begin())) {
        std::cerr << label << ": an indexer code outside the written rows changed\n";
        ++failures;
    }
    if (std::memcmp(scales.data(), expected_scales.data(), expected_scales.size()) != 0) {
        std::cerr << label << ": an indexer scale outside the written rows changed\n";
        ++failures;
    }
    return failures;
}

int verify_layer(const std::string& label, const Layer& layer,
                 const std::vector<std::pair<std::size_t, KeyOracle>>& keys, AppendStats& stats) {
    int failures = 0;
    failures += compare_plane((label + " K").c_str(), layer.k);
    failures += compare_plane((label + " V").c_str(), layer.v);
    failures += compare_plane((label + " K scales").c_str(), layer.ks);
    failures += compare_plane((label + " V scales").c_str(), layer.vs);
    failures += compare_keys((label + " indexer").c_str(), layer, keys, stats);
    return failures;
}

struct Norm {
    std::vector<float> w, b;
    DeviceBuffer dw, db;
};

Norm make_norm() {
    Norm n;
    for (int d = 0; d < kIndex; ++d) {
        n.w.push_back(bf16(0.5 + unit(mix(11, d))));
        n.b.push_back(bf16(0.4 * unit(mix(12, d)) - 0.2));
    }
    n.dw = to_device_bf16(n.w);
    n.db = to_device_bf16(n.b);
    return n;
}

const char* profile_name(DsaKvProfile p) {
    return p == DsaKvProfile::Fp8E4M3G128 ? "fp8g128" : "bf16";
}

// ---------------------------------------------------------------------------------------------

int test_kv_planes() {
    const auto fp8   = ops::dsa_kv_planes(DsaKvProfile::Fp8E4M3G128);
    const auto bf16_ = ops::dsa_kv_planes(DsaKvProfile::BFloat16);
    const auto same  = [](const KVPlaneGeometry& g, DType dtype, int leading) {
        return g.dtype == dtype && g.leading_extent == leading && g.head_extent == 1 && !g.host;
    };
    const bool ok = fp8.size() == 6 && same(fp8[0], DType::U8, 256) &&
                    same(fp8[1], DType::FP32, 2) && same(fp8[2], DType::U8, 256) &&
                    same(fp8[3], DType::FP32, 2) && same(fp8[4], DType::U8, 128) &&
                    same(fp8[5], DType::FP32, 1) && bf16_.size() == 4 &&
                    same(bf16_[0], DType::BF16, 256) && same(bf16_[1], DType::BF16, 256) &&
                    same(bf16_[2], DType::U8, 128) && same(bf16_[3], DType::FP32, 1);
    std::size_t bytes = 0;
    for (const auto& g : fp8) {
        bytes += dtype_size(g.dtype) * static_cast<std::size_t>(g.leading_extent);
    }
    if (!ok || bytes != 660) {
        std::cerr << "dsa_kv_planes: inventory differs from the contract\n";
        return 1;
    }
    return 0;
}

int test_append(DsaKvProfile profile) {
    const std::string name = std::string("dsa_append ") + profile_name(profile);
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const Norm norm = make_norm();
    AppendStats stats;
    int failures = 0;

    // Prefill: two lanes over several pages, lane 1 starting mid-page and masked to 101 columns,
    // then a second call that overwrites some rows of the first.
    {
        Layer layer(profile, 2, 4, 17);
        std::vector<std::pair<std::size_t, KeyOracle>> keys;
        Call first = make_call(150, {0, 37}, {150, 101}, 1);
        craft(first);
        run_append(layer, first, stream, norm.dw, norm.db);
        expect_call(layer, first, norm.w, norm.b, keys);
        Call second = make_call(40, {120, 100}, {}, 2);
        run_append(layer, second, stream, norm.dw, norm.db);
        std::vector<std::pair<std::size_t, KeyOracle>> overwritten;
        expect_call(layer, second, norm.w, norm.b, overwritten);
        // Keep only the last oracle of each indexer row.
        for (auto& entry : overwritten) {
            std::erase_if(keys, [&](const auto& k) { return k.first == entry.first; });
            keys.push_back(std::move(entry));
        }
        failures += verify_layer(name + " prefill", layer, keys, stats);
    }
    // Decode: one column of three lanes at page boundaries, eager, masked and captured.
    {
        Layer eager(profile, 3, 2, 29), masked(profile, 3, 2, 29), captured(profile, 3, 2, 29);
        Call call = make_call(1, {63, 64, 0}, {}, 3);
        std::vector<std::pair<std::size_t, KeyOracle>> keys, masked_keys;
        run_append(eager, call, stream, norm.dw, norm.db);
        expect_call(eager, call, norm.w, norm.b, keys);
        failures += verify_layer(name + " decode", eager, keys, stats);

        Call masked_call  = call;
        masked_call.valid = {1, 0, 1};
        run_append(masked, masked_call, stream, norm.dw, norm.db);
        expect_call(masked, masked_call, norm.w, norm.b, masked_keys);
        failures += verify_layer(name + " decode masked", masked, masked_keys, stats);

        std::vector<int> cache = {63, 64, 0};
        DeviceBuffer dk = to_device_bf16(call.k), dv = to_device_bf16(call.v),
                     di = to_device_bf16(call.index), dc = to_device_i32(cache);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        ops::dsa_append(
            Tensor(dk.p, DType::BF16, {kHead, 1, 3}), Tensor(dv.p, DType::BF16, {kHead, 1, 3}),
            Tensor(di.p, DType::BF16, {kIndex, 1, 3}), Tensor(norm.dw.p, DType::BF16, {kIndex}),
            Tensor(norm.db.p, DType::BF16, {kIndex}), Tensor(dc.p, DType::I32, {1, 3}), Tensor{},
            captured.rows(), captured.view, stream);
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cuda_check(cudaGraphLaunch(exec, stream), "launch");
        cuda_synchronize(stream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        const auto bytes = [](const Plane& p) {
            std::vector<std::uint8_t> out(p.expected.size());
            if (p.device != nullptr) { p.device->copy_to_host(out.data(), out.size()); }
            return out;
        };
        if (bytes(eager.k) != bytes(captured.k) || bytes(eager.v) != bytes(captured.v) ||
            bytes(eager.ks) != bytes(captured.ks) || bytes(eager.vs) != bytes(captured.vs) ||
            bytes(eager.ic) != bytes(captured.ic) || bytes(eager.is) != bytes(captured.is)) {
            std::cerr << name << ": the captured append differs from the eager one\n";
            ++failures;
        }
    }
    // Contract violations are rejected before any launch.
    {
        Layer layer(profile, 1, 1, 5);
        Call call       = make_call(1, {0}, {}, 4);
        DeviceBuffer dk = to_device_bf16(call.k), di = to_device_bf16(call.index),
                     dc = to_device_i32({0});
        const Tensor k(dk.p, DType::BF16, {kHead, 1, 1}), index(di.p, DType::BF16, {kIndex, 1, 1});
        const Tensor w(norm.dw.p, DType::BF16, {kIndex}), b(norm.db.p, DType::BF16, {kIndex});
        const Tensor cache(dc.p, DType::I32, {1, 1});
        ops::DsaKvLayerView wrong = layer.view;
        wrong.profile             = profile == DsaKvProfile::Fp8E4M3G128 ? DsaKvProfile::BFloat16
                                                                         : DsaKvProfile::Fp8E4M3G128;
        failures += expect_invalid_argument(name + " wrong profile", "dsa_append", [&] {
            ops::dsa_append(k, k, index, w, b, cache, Tensor{}, layer.rows(), wrong, stream);
        });
        failures += expect_invalid_argument(name + " short k", "k", [&] {
            ops::dsa_append(Tensor(dk.p, DType::BF16, {128, 1, 1}), k, index, w, b, cache, Tensor{},
                            layer.rows(), layer.view, stream);
        });
        failures += expect_invalid_argument(name + " index key", "index key", [&] {
            ops::dsa_append(k, k, k, w, b, cache, Tensor{}, layer.rows(), layer.view, stream);
        });
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    std::cout << (failures == 0 ? "OK " : "FAIL ") << name << ": indexer rows near a BF16 boundary "
              << stats.ambiguous_rows << ", accepted on a neighbour " << stats.accepted_rows
              << '\n';
    return failures;
}

// ---------------------------------------------------------------------------------------------
// dsa_select.
//
// Oracle: FP64 scores from the represented codes (the query codec of the contract, the stored key
// codes and scales). A device selection may differ from the oracle's only at near ties of the
// cut. With M_s = ks_s * sum_h |w'_h| * sum_d |q_hd * k_sd|, an FP32 evaluation of score_s (128
// products summed per head, the weight and four head terms, the weight product) errs by at most
// kSelectGamma * M_s; every key of the symmetric difference must lie within twice the largest
// such bound of the difference from the oracle's cut score. Exact ties are checked exactly.
constexpr double kSelectGamma = 136.0 * 0x1p-24;

// Indexer planes of `lanes` sequences of `capacity` keys over permuted pages, filled directly with
// codec output of synthetic key vectors.
struct IndexLayer {
    int lanes, capacity, pages_per_lane, pages, table_stride;
    std::vector<int> table_row, tables;
    std::vector<std::uint8_t> codes; // [pages * 64][128]
    std::vector<float> scales;       // [pages * 64]
    DeviceBuffer d_codes, d_scales, d_tables, d_rows;
    ops::DsaKvLayerView view;

    // The keys of an `identical` lane are all equal. Those of the others repeat after `period`, or
    // with a negative one all but every -period-th are equal (0: every key differs).
    IndexLayer(int lanes_, int capacity_, std::uint32_t seed, const std::vector<bool>& identical,
               int period = 0)
        : lanes(lanes_), capacity(capacity_), pages_per_lane((capacity_ + kPage - 1) / kPage),
          pages(lanes_ * pages_per_lane + 2), table_stride(pages_per_lane + 1) {
        std::vector<int> physical(static_cast<std::size_t>(pages));
        std::iota(physical.begin(), physical.end(), 0);
        std::shuffle(physical.begin(), physical.end(), std::mt19937(seed));
        tables.assign(static_cast<std::size_t>(table_stride) * lanes, -1);
        for (int b = 0; b < lanes; ++b) {
            table_row.push_back((b + 1) % lanes);
            for (int i = 0; i < pages_per_lane; ++i) {
                tables[static_cast<std::size_t>(table_row.back()) * table_stride + i] =
                    physical[static_cast<std::size_t>(b * pages_per_lane + i)];
            }
        }
        codes.assign(static_cast<std::size_t>(pages) * kPage * kIndex, 0);
        scales.assign(static_cast<std::size_t>(pages) * kPage, 0.0F);
        std::vector<float> x(kIndex);
        for (int b = 0; b < lanes; ++b) {
            Group e;
            int encoded = -1; // the key in `e`
            for (int s = 0; s < capacity; ++s) {
                const int key       = identical[static_cast<std::size_t>(b)] ? 0
                                      : period > 0                           ? s % period
                                      : period < 0 && s % -period != 0       ? 1
                                                                             : s;
                const std::size_t r = row(b, s);
                if (key == encoded) {
                    std::copy(e.codes.begin(), e.codes.end(), codes.begin() + r * kIndex);
                    scales[r] = e.scale;
                    continue;
                }
                encoded = key;
                // A LayerNorm-like key: unit-variance features, a few keys much larger.
                const double gain = (splitmix(mix(seed, b, key, 1)) % 61) == 0 ? 6.0 : 1.0;
                for (int d = 0; d < kIndex; ++d) {
                    const double u = unit(mix(seed, b, key, d + 7)) +
                                     unit(mix(seed, b, key, d + 300)) +
                                     unit(mix(seed, b, key, d + 600)) - 1.5;
                    x[static_cast<std::size_t>(d)] = bf16(2.0 * gain * u);
                }
                e = encode_group(x.data(), kIndex);
                std::copy(e.codes.begin(), e.codes.end(), codes.begin() + r * kIndex);
                scales[r] = e.scale;
            }
        }
        d_codes           = to_device(codes);
        d_scales          = to_device(scales);
        d_tables          = to_device_i32(tables);
        d_rows            = to_device_i32(table_row);
        view.index_codes  = Tensor(d_codes.p, DType::U8, {kIndex, kPage, 1, pages});
        view.index_scales = Tensor(d_scales.p, DType::FP32, {1, kPage, 1, pages});
        view.block_tables = Tensor(d_tables.p, DType::I32, {table_stride, lanes});
    }

    std::size_t row(int lane, int s) const {
        const int page =
            tables[static_cast<std::size_t>(table_row[static_cast<std::size_t>(lane)]) *
                       table_stride +
                   static_cast<std::size_t>(s / kPage)];
        return static_cast<std::size_t>(page) * kPage + static_cast<std::size_t>(s % kPage);
    }

    Tensor rows() const { return Tensor(d_rows.p, DType::I32, {lanes}); }
};

struct SelectCase {
    std::string label;
    int width;
    std::vector<int> first; // cache position of column 0, per lane
    std::vector<int> valid; // empty: every column
    int top_k;
    std::uint32_t envelope;
    std::vector<bool> identical; // lanes whose keys are all equal (exact ties)
    int period = 0;              // the equal keys of the other lanes, see IndexLayer
};

struct SelectRun {
    std::vector<int> selected, counts;
};

// `parts` > 1 selects with one call per equal range of the columns instead of a single call.
SelectRun run_select(const SelectCase& sc, const IndexLayer& layer, const std::vector<float>& query,
                     const std::vector<float>& weights, cudaStream_t stream, bool capture,
                     int parts = 1) {
    const int W = sc.width, B = layer.lanes;
    std::vector<int> cache(static_cast<std::size_t>(W) * B);
    for (int b = 0; b < B; ++b) {
        for (int w = 0; w < W; ++w) {
            cache[static_cast<std::size_t>(b) * W + w] = sc.first[static_cast<std::size_t>(b)] + w;
        }
    }
    DeviceBuffer dq = to_device_bf16(query), dw = to_device_bf16(weights),
                 dc = to_device_i32(cache);
    DeviceBuffer dvalid;
    Tensor valid;
    if (!sc.valid.empty()) {
        dvalid = to_device_i32(sc.valid);
        valid  = Tensor(dvalid.p, DType::I32, {B});
    }
    const std::size_t columns = static_cast<std::size_t>(W) * B;
    DeviceBuffer dsel(columns * sc.top_k * 4), dcount(columns * 4);
    dsel.fill(0xFF);
    dcount.fill(0xFF);
    WorkspaceArena arena(ops::dsa_select_workspace_bytes(sc.envelope, W, B, sc.top_k));
    Tensor selected(dsel.p, DType::I32, {sc.top_k, W, B}), counts(dcount.p, DType::I32, {W, B});
    const Tensor q(dq.p, DType::BF16, {kIndex, 4, W, B}), w(dw.p, DType::BF16, {4, W, B}),
        positions(dc.p, DType::I32, {W, B});
    const auto call = [&] {
        for (int part = 0; part < parts; ++part) {
            const int n = W / parts, first = part * n;
            Tensor part_selected = selected.slice(1, first, n),
                   part_counts   = counts.slice(0, first, n);
            ops::dsa_select(q.slice(2, first, n), w.slice(1, first, n),
                            positions.slice(0, first, n), valid, layer.rows(), layer.view, sc.top_k,
                            sc.envelope, arena, part_selected, part_counts, stream);
        }
    };
    if (capture) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        call();
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cuda_check(cudaGraphLaunch(exec, stream), "launch");
        cuda_check(cudaGraphLaunch(exec, stream), "relaunch");
        cuda_synchronize(stream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    } else {
        call();
        cuda_synchronize(stream);
    }
    return {from_device_i32(dsel, columns * sc.top_k), from_device_i32(dcount, columns)};
}

struct SelectStats {
    long columns = 0, near_tie_columns = 0, swapped = 0;
};

// Checks one column against the FP64 oracle.
int check_column(const std::string& label, const IndexLayer& layer, int lane, int n, int top_k,
                 const float* query, const float* weights, const int* selected, int count,
                 bool exact_ties, SelectStats& stats) {
    if (count != std::min(n, top_k)) {
        std::cerr << label << ": count " << count << ", expected " << std::min(n, top_k) << '\n';
        return 1;
    }
    if (n <= top_k) {
        for (int i = 0; i < n; ++i) {
            if (selected[i] != i) {
                std::cerr << label << ": n <= top_k must select [0,n) in order\n";
                return 1;
            }
        }
        return 0;
    }
    for (int i = 0; i < count; ++i) {
        if (selected[i] < 0 || selected[i] >= n || (i > 0 && selected[i] <= selected[i - 1])) {
            std::cerr << label << ": selection not strictly ascending within [0,n) at " << i
                      << '\n';
            return 1;
        }
    }
    const auto& table = e4m3_table();
    double qv[4][kIndex], wp[4];
    for (int h = 0; h < 4; ++h) {
        const Group e = encode_group(query + h * kIndex, kIndex);
        for (int d = 0; d < kIndex; ++d) { qv[h][d] = table[e.codes[static_cast<std::size_t>(d)]]; }
        wp[h] = static_cast<double>(weights[h]) * e.scale / std::sqrt(512.0);
    }
    std::vector<double> score(static_cast<std::size_t>(n)), bound(static_cast<std::size_t>(n));
    for (int s = 0; s < n; ++s) {
        const std::size_t r    = layer.row(lane, s);
        const std::uint8_t* kc = layer.codes.data() + r * kIndex;
        const double ks        = layer.scales[r];
        double total = 0.0, magnitude = 0.0;
        for (int h = 0; h < 4; ++h) {
            double dot = 0.0, abs_dot = 0.0;
            for (int d = 0; d < kIndex; ++d) {
                const double p = qv[h][d] * table[kc[d]];
                dot += p;
                abs_dot += std::fabs(p);
            }
            total += wp[h] * std::max(dot, 0.0);
            magnitude += std::fabs(wp[h]) * abs_dot;
        }
        score[static_cast<std::size_t>(s)] = total * ks;
        bound[static_cast<std::size_t>(s)] = kSelectGamma * magnitude * ks;
    }
    std::vector<int> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int x, int y) {
        const double sx = score[static_cast<std::size_t>(x)],
                     sy = score[static_cast<std::size_t>(y)];
        return sx > sy || (sx == sy && x < y);
    });
    std::vector<int> oracle(order.begin(), order.begin() + top_k);
    std::sort(oracle.begin(), oracle.end());
    const double cut = score[static_cast<std::size_t>(order[static_cast<std::size_t>(top_k) - 1])];
    std::vector<int> difference;
    std::set_symmetric_difference(oracle.begin(), oracle.end(), selected, selected + count,
                                  std::back_inserter(difference));
    ++stats.columns;
    if (difference.empty()) { return 0; }
    if (exact_ties) {
        std::cerr << label << ": exact ties must keep the lowest indices\n";
        return 1;
    }
    double tau = 0.0;
    for (const int s : difference) { tau = std::max(tau, bound[static_cast<std::size_t>(s)]); }
    for (const int s : difference) {
        if (std::fabs(score[static_cast<std::size_t>(s)] - cut) > 2.0 * tau) {
            std::cerr << label << ": key " << s << " (score " << score[static_cast<std::size_t>(s)]
                      << ", cut " << cut << ", bound " << 2.0 * tau << ") is not a near tie\n";
            return 1;
        }
    }
    ++stats.near_tie_columns;
    stats.swapped += static_cast<long>(difference.size() / 2);
    return 0;
}

int test_select(const SelectCase& sc, cudaStream_t stream, bool graph_too) {
    const int W = sc.width, B = static_cast<int>(sc.first.size());
    int capacity = 0;
    for (const int f : sc.first) { capacity = std::max(capacity, f + W); }
    std::vector<bool> identical = sc.identical;
    identical.resize(static_cast<std::size_t>(B), false);
    const IndexLayer layer(B, capacity, 41, identical, sc.period);
    std::vector<float> query(static_cast<std::size_t>(W) * B * 4 * kIndex),
        weights(static_cast<std::size_t>(W) * B * 4);
    for (std::size_t i = 0; i < query.size(); ++i) {
        query[i] = bf16((2.0 * unit(mix(77, i)) - 1.0) * (1.0 + 3.0 * unit(mix(78, i / kIndex))));
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        weights[i] = bf16(2.0 * unit(mix(79, i)) - 0.7);
    }
    const SelectRun run = run_select(sc, layer, query, weights, stream, false);
    SelectStats stats;
    int failures = 0;
    for (int b = 0; b < B; ++b) {
        for (int w = 0; w < W; ++w) {
            const std::size_t c = static_cast<std::size_t>(b) * W + w;
            const bool live     = sc.valid.empty() || w < sc.valid[static_cast<std::size_t>(b)];
            const int n         = live ? sc.first[static_cast<std::size_t>(b)] + w + 1 : 0;
            failures += check_column(sc.label + " lane " + std::to_string(b) + " column " +
                                         std::to_string(w),
                                     layer, b, n, sc.top_k, query.data() + c * 4 * kIndex,
                                     weights.data() + c * 4, run.selected.data() + c * sc.top_k,
                                     run.counts[c], identical[static_cast<std::size_t>(b)], stats);
            if (failures > 3) { return failures; }
        }
    }
    if (graph_too) {
        const SelectRun captured = run_select(sc, layer, query, weights, stream, true);
        for (std::size_t c = 0; c < run.counts.size(); ++c) {
            const auto first = run.selected.begin() + static_cast<std::ptrdiff_t>(c * sc.top_k);
            if (captured.counts[c] != run.counts[c] ||
                !std::equal(first, first + run.counts[c],
                            captured.selected.begin() +
                                static_cast<std::ptrdiff_t>(c * sc.top_k))) {
                std::cerr << sc.label << ": the captured selection differs from the eager one\n";
                ++failures;
                break;
            }
        }
    }
    // A column's selection does not depend on the other columns of its call.
    if (B == 1 && sc.valid.empty() && W % 2 == 0) {
        const SelectRun halves = run_select(sc, layer, query, weights, stream, false, 2);
        if (halves.selected != run.selected || halves.counts != run.counts) {
            std::cerr << sc.label << ": two calls of half the columns differ from the whole one\n";
            ++failures;
        }
    }
    std::cout << (failures == 0 ? "OK " : "FAIL ") << "dsa_select " << sc.label << ": columns "
              << stats.columns << " scored, near-tie columns " << stats.near_tie_columns
              << ", swapped keys " << stats.swapped << '\n';
    return failures;
}

int test_selects() {
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    const std::vector<SelectCase> cases = {
        {"decode", 1, {1499, 4999, 30000}, {}, 2048, 30001, {}},
        {"decode masked", 1, {1499, 4999, 30000}, {1, 0, 1}, 2048, 40000, {}},
        {"decode 262144", 1, {262143}, {}, 2048, 262144, {}},
        {"prefill staged", 40, {9000, 4000}, {40, 33}, 2048, 9040, {}},
        {"prefill unstaged", 70, {24000}, {}, 2048, 24070, {}},
        {"top_k 7", 5, {3000}, {}, 7, 4096, {}},
        {"exact ties", 2, {5000, 30000}, {}, 2048, 30002, {true, true}},
        {"prefill filtered", 40, {100000}, {}, 2048, 100040, {}},
        {"prefill filtered, short and long lanes", 24, {20470, 60000}, {24, 19}, 2048, 60024, {}},
        {"prefill filtered, 600k keys", 17, {600000}, {}, 2048, 600017, {}},
        {"prefill filtered, small top_k", 20, {40000}, {}, 7, 50000, {}},
        // Two calls of half the columns take the split radix selection: the same bytes, ties at the
        // cut included. With six of seven keys equal, their score is the cut of some columns, just
        // below it or far from it in others.
        {"prefill filtered, most keys equal", 30, {40000}, {}, 2048, 40030, {}, -7},
        {"prefill filtered, most keys equal, 100k", 30, {100000}, {}, 2048, 100030, {}, -17},
        {"prefill filtered, repeated keys", 20, {40000}, {}, 2048, 40020, {}, 5000},
        {"prefill filtered, exact ties", 20, {30000, 25000}, {}, 2048, 30020, {true, false}},
        {"envelope within top_k", 3, {100, 1000}, {}, 2048, 2048, {}},
    };
    int failures = 0;
    for (std::size_t i = 0; i < cases.size(); ++i) {
        failures += test_select(cases[i], stream, i == 0 || i == 3 || i == 8);
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    return failures;
}

// Constructed rows. Every key of a lane has the same codes and a scale of its own, an integer below
// 2^20, so a column's scores are one factor times the scales: the order of the keys, their ties and
// with them the selection are exact, whatever the rounding of the factor. The scales aim at the
// decisions of the filtered top-k: how many keys reach the threshold it samples, how many lie
// above it, and where the ties of the cut are.

// The keys dsa_filter_sample_kernel reads of a row of `n` and the rank of the threshold among them.
// A selection that samples otherwise meets the same rows, only without the aim.
struct RowSample {
    std::vector<int> keys;
    int rank = 0;
};

RowSample row_sample(int n, int top_k) {
    int shift = 0;
    while ((n >> shift) > 16384) { ++shift; }
    RowSample out;
    for (int i = 0; i < (n >> shift); ++i) {
        const std::uint32_t jitter = (static_cast<std::uint32_t>(i) * 0x9E3779B1U) >> 16;
        out.keys.push_back((i << shift) + static_cast<int>(jitter & ((1U << shift) - 1U)));
    }
    const auto samples = static_cast<int>(out.keys.size());
    const float rank =
        static_cast<float>(top_k) * static_cast<float>(samples) / static_cast<float>(n);
    out.rank = std::min(samples, static_cast<int>(rank + 4.0F * std::sqrt(rank)) + 4);
    return out;
}

constexpr int kRowScales = 1 << 20;

enum class Place { Random, First, Last }; // where the keys the sample does not read lie

// A row of `capacity` keys whose first `n` hold `above` keys over the sampled threshold and `equal`
// at it (-1: every other key), as far as the sample of `n` keys allows. The keys above differ from
// each other, or share `values` scales.
std::vector<int> threshold_row(int capacity, int n, int top_k, int above, int equal, Place place,
                               int values, std::uint32_t seed) {
    constexpr int kThreshold = kRowScales / 2;
    std::mt19937 random(seed);
    const RowSample sample = row_sample(n, top_k);
    std::vector<int> sampled(sample.keys);
    std::vector<char> read(static_cast<std::size_t>(n), 0);
    for (const int key : sampled) { read[static_cast<std::size_t>(key)] = 1; }
    std::vector<int> other;
    for (int key = 0; key < n; ++key) {
        if (read[static_cast<std::size_t>(key)] == 0) { other.push_back(key); }
    }
    std::shuffle(sampled.begin(), sampled.end(), random);
    if (place == Place::Random) { std::shuffle(other.begin(), other.end(), random); }
    if (place == Place::Last) { std::reverse(other.begin(), other.end()); }
    std::vector<int> row(static_cast<std::size_t>(capacity), equal < 0 ? kThreshold : 0);
    if (equal >= 0) {
        for (int& scale : row) { scale = 1 + static_cast<int>(random() % (kThreshold - 1)); }
    }
    std::size_t next_sampled = 0, next_other = 0;
    const auto take = [&](int count, int from_sample, auto&& scale) {
        for (int i = 0; i < count; ++i) {
            const int key = i < from_sample || next_other == other.size() ? sampled[next_sampled++]
                                                                          : other[next_other++];
            row[static_cast<std::size_t>(key)] = scale(i);
        }
    };
    // The sample holds rank - 1 keys above the threshold, and the threshold itself.
    const int sampled_above = std::min(above, sample.rank - 1);
    std::vector<int> scales(static_cast<std::size_t>(above));
    std::iota(scales.begin(), scales.end(), 0);
    std::shuffle(scales.begin(), scales.end(), random);
    take(above, sampled_above, [&](int i) {
        const int scale = scales[static_cast<std::size_t>(i)];
        return kThreshold + 1 + (values > 0 ? scale % values : scale);
    });
    if (equal >= 0) {
        take(equal, std::min(equal, sample.rank - sampled_above), [&](int) { return kThreshold; });
    }
    return row;
}

struct ConstructedCase {
    std::string label;
    int first; // cache position of column 0
    int top_k;
    std::vector<int> scales; // of every key up to the last column's
};

// The selections of `cases`, one lane each, in one call of `width` columns. Column w reads the
// scales as they are, reversed (a negative weight) or as equal keys (a zero weight).
int test_constructed_call(const std::string& label, const std::vector<ConstructedCase>& cases,
                          int width, std::uint32_t slack, cudaStream_t stream) {
    const auto lanes = static_cast<int>(cases.size());
    int capacity     = 0;
    SelectCase sc{label, width, {}, {}, cases[0].top_k, 0, {}};
    for (const ConstructedCase& c : cases) {
        sc.first.push_back(c.first);
        capacity = std::max(capacity, c.first + width);
    }
    sc.envelope = static_cast<std::uint32_t>(capacity) + slack;
    IndexLayer layer(lanes, capacity, 43, std::vector<bool>(static_cast<std::size_t>(lanes), true));
    const std::size_t columns = static_cast<std::size_t>(width) * lanes;
    std::vector<float> query(columns * 4 * kIndex, 0.0F), weights(columns * 4, 0.0F);
    const auto& table = e4m3_table();
    const auto sign   = [](int w) { return w % 8 == 5 ? 0 : (w % 8 == 6 ? -1 : 1); };
    for (int b = 0; b < lanes; ++b) {
        const std::vector<int>& scales = cases[static_cast<std::size_t>(b)].scales;
        for (int s = 0; s < cases[static_cast<std::size_t>(b)].first + width; ++s) {
            layer.scales[layer.row(b, s)] = static_cast<float>(scales[static_cast<std::size_t>(s)]);
        }
        const std::uint8_t* codes = layer.codes.data() + layer.row(b, 0) * kIndex;
        for (int w = 0; w < width; ++w) {
            // The first head's query is the keys' own vector: a positive product.
            const std::size_t c = static_cast<std::size_t>(b) * width + w;
            for (int d = 0; d < kIndex; ++d) {
                query[c * 4 * kIndex + static_cast<std::size_t>(d)] =
                    static_cast<float>(table[codes[d]]);
            }
            weights[c * 4] = static_cast<float>(sign(w));
        }
    }
    layer.d_scales          = to_device(layer.scales);
    layer.view.index_scales = Tensor(layer.d_scales.p, DType::FP32, {1, kPage, 1, layer.pages});
    const SelectRun run     = run_select(sc, layer, query, weights, stream, false);
    int failures            = 0;
    for (int b = 0; b < lanes; ++b) {
        const ConstructedCase& c = cases[static_cast<std::size_t>(b)];
        std::array<std::vector<int>, 3> order; // best key first, by sign + 1
        for (int way = -1; way <= 1; ++way) {
            std::vector<int>& keys = order[static_cast<std::size_t>(way + 1)];
            keys.resize(static_cast<std::size_t>(c.first + width));
            std::iota(keys.begin(), keys.end(), 0);
            std::stable_sort(keys.begin(), keys.end(), [&](int x, int y) {
                return way * c.scales[static_cast<std::size_t>(x)] >
                       way * c.scales[static_cast<std::size_t>(y)];
            });
        }
        for (int w = 0; w < width; ++w) {
            const int n = c.first + w + 1;
            std::vector<int> expected;
            for (const int key : order[static_cast<std::size_t>(sign(w) + 1)]) {
                if (key < n) { expected.push_back(key); }
                if (static_cast<int>(expected.size()) == c.top_k) { break; }
            }
            std::sort(expected.begin(), expected.end());
            const std::size_t column = static_cast<std::size_t>(b) * width + w;
            const auto got  = run.selected.begin() + static_cast<std::ptrdiff_t>(column * c.top_k);
            const int count = run.counts[column];
            if (count != static_cast<int>(expected.size()) ||
                !std::equal(expected.begin(), expected.end(), got)) {
                const auto at = std::mismatch(expected.begin(), expected.end(), got);
                std::cerr << label << ", " << c.label << ", column " << w << " of " << n
                          << " keys: count " << count << ", entry " << at.first - expected.begin()
                          << " is not the expected key\n";
                ++failures;
                break;
            }
        }
    }
    return failures;
}

int test_constructed_selects() {
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    constexpr int kWidth  = 40;
    constexpr int kPicked = 8192; // the keys the filter's pick holds
    int failures = 0, calls = 0;
    const auto rows_of = [&](int first, int top_k, bool every_place) {
        // Keys above the threshold, keys at it.
        const std::vector<std::pair<int, int>> counts = {
            {top_k - 2, 1},           // one too few reach it
            {top_k - 1, 1},           // just enough
            {top_k, 1},               // one more
            {kPicked - 1, 1},         // as many as the pick holds
            {kPicked, 1},             // one more: those above
            {kPicked + 1, 1},         // too many above too
            {top_k - 1, kPicked},     // the cut is the first tie
            {top_k, kPicked},         // the ties lie just below the cut
            {top_k + 1, kPicked},     // and a key further
            {0, kPicked},             // equal keys, as many as the pick holds
            {0, kPicked + 1},         // and one more
            {top_k / 2, kPicked},     // the cut amid the ties
            {top_k / 2, -1},          // every other key ties
            {0, -1},                  // every key ties
            {kPicked + 100, kPicked}, // too many above and too many ties
        };
        const int capacity = first + kWidth;
        std::vector<ConstructedCase> rows;
        const auto add = [&](const std::string& label, std::vector<int> scales) {
            rows.push_back(
                {label + " of " + std::to_string(first + 1), first, top_k, std::move(scales)});
        };
        for (const auto& [above, equal] : counts) {
            if (above < 0) { continue; }
            for (const Place place : {Place::Random, Place::First, Place::Last}) {
                if (!every_place && place != Place::Random) { continue; }
                for (const int values : {0, 3}) {
                    add(std::to_string(above) + " above, " + std::to_string(equal) + " equal, " +
                            std::to_string(values) + " values, place " +
                            std::to_string(static_cast<int>(place)),
                        threshold_row(capacity, first + 1, top_k, above, equal, place, values,
                                      static_cast<std::uint32_t>(rows.size()) + 5U));
                }
            }
        }
        std::mt19937 random(97);
        for (const int values : {2, 50, 5000, kRowScales - 1}) {
            std::vector<int> scales(static_cast<std::size_t>(capacity));
            for (int& scale : scales) { scale = 1 + static_cast<int>(random() % values); }
            add(std::to_string(values) + " random scales", std::move(scales));
        }
        std::vector<int> rising(static_cast<std::size_t>(capacity));
        std::iota(rising.begin(), rising.end(), 1);
        std::vector<int> falling(rising.rbegin(), rising.rend());
        // The keys the sample reads all above the others: far too few reach the threshold; all
        // below them: far too many.
        std::vector<int> sampled_high(rising), sampled_low(falling);
        for (const int key : row_sample(first + 1, top_k).keys) {
            sampled_high[static_cast<std::size_t>(key)] += capacity;
            sampled_low[static_cast<std::size_t>(key)] = 1 + key % 7;
        }
        for (const int key : {0, 31, 32, first}) {
            sampled_low[static_cast<std::size_t>(key)] = kRowScales - 1;
        }
        add("rising scales", std::move(rising));
        add("falling scales", std::move(falling));
        add("the sampled keys highest", std::move(sampled_high));
        add("the sampled keys lowest", std::move(sampled_low));
        return rows;
    };
    const auto run = [&](const std::string& label, const std::vector<ConstructedCase>& rows,
                         int width, std::uint32_t slack) {
        failures += test_constructed_call(label, rows, width, slack, stream);
        ++calls;
    };
    // 20,481 keys: the first row that is filtered (inside the call). 32,769 and 65,537: the sample
    // halves inside the call. 140,000: one tile a pass.
    const std::vector<std::pair<int, int>> shapes = {{40000, 2048}, {20465, 2048}, {32760, 2048},
                                                     {65530, 2047}, {40000, 1},    {50001, 100},
                                                     {140000, 2048}};
    for (const auto& [first, top_k] : shapes) {
        const std::vector<ConstructedCase> rows = rows_of(first, top_k, first == 40000);
        for (const ConstructedCase& row : rows) { run("one lane", {row}, kWidth, 0); }
        // Lanes of one call that take different ways.
        for (std::size_t i = 0; i + 3 < rows.size(); i += 5) {
            run("three lanes", {rows[i], rows[rows.size() - 1 - i], rows[i + 3]}, 16, 3000);
        }
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    std::cout << (failures == 0 ? "OK " : "FAIL ") << "dsa_select constructed rows: " << calls
              << " calls, " << failures << " wrong rows\n";
    return failures;
}

// ---------------------------------------------------------------------------------------------
// dsa_attention.
//
// Oracle: FP64 softmax attention of the BF16 query over exactly the selected keys, reading K/V as
// decoded from the planes (FP8 G128: code times group scale; BF16: the stored values), judged by
// the causal-attention BF16 criterion (relative L2 and gross caps, ops/attention_criteria.h) for
// both profiles: the oracle reads the stored representation, so only the kernel's own rounding
// (FP16 Q, widened K/V and P, FP32 accumulation, BF16 output) separates them. Captured equals
// eager, split_columns equals the wider call and an 8-head call equals its half of the 16-head
// call, all bit for bit; a column with count zero writes exact zeros.

// K/V planes of `lanes` sequences of `capacity` keys over permuted pages, filled with the codec of
// synthetic rows (FP8 G128) or the rows themselves (BF16), plus empty indexer planes.
struct KvLayer {
    DsaKvProfile profile;
    int lanes, capacity, pages_per_lane, pages, table_stride;
    std::vector<int> table_row, tables;
    std::vector<double> k_value, v_value; // decoded, [pages * 64][256]
    DeviceBuffer d_k, d_v, d_ks, d_vs, d_tables, d_rows;
    ops::DsaKvLayerView view;

    KvLayer(DsaKvProfile p, int lanes_, int capacity_, std::uint32_t seed)
        : profile(p), lanes(lanes_), capacity(capacity_),
          pages_per_lane((capacity_ + kPage - 1) / kPage), pages(lanes_ * pages_per_lane + 2),
          table_stride(pages_per_lane + 2) {
        std::vector<int> physical(static_cast<std::size_t>(pages));
        std::iota(physical.begin(), physical.end(), 0);
        std::shuffle(physical.begin(), physical.end(), std::mt19937(seed));
        tables.assign(static_cast<std::size_t>(table_stride) * lanes, -1);
        for (int b = 0; b < lanes; ++b) {
            table_row.push_back(lanes - 1 - b);
            for (int i = 0; i < pages_per_lane; ++i) {
                tables[static_cast<std::size_t>(table_row.back()) * table_stride + i] =
                    physical[static_cast<std::size_t>(b * pages_per_lane + i)];
            }
        }
        const std::size_t rows = static_cast<std::size_t>(pages) * kPage;
        const bool fp8         = p == DsaKvProfile::Fp8E4M3G128;
        k_value.assign(rows * kHead, 0.0);
        v_value.assign(rows * kHead, 0.0);
        std::vector<std::uint8_t> kc(rows * kHead), vc(rows * kHead);
        std::vector<std::uint16_t> kw(rows * kHead), vw(rows * kHead);
        std::vector<float> ks(rows * 2), vs(rows * 2);
        std::vector<float> x(kHead);
        for (int b = 0; b < lanes; ++b) {
            for (int s = 0; s < capacity; ++s) {
                const std::size_t r = row(b, s);
                for (int part = 0; part < 2; ++part) {
                    const double gain =
                        std::ldexp(1.0, static_cast<int>(splitmix(mix(seed, b, s, part)) % 5) - 2);
                    for (int d = 0; d < kHead; ++d) {
                        x[static_cast<std::size_t>(d)] =
                            bf16(gain * (2.0 * unit(mix(seed + 1 + part, b, s, d)) - 1.0) * 2.0);
                    }
                    std::vector<double>& value = part == 0 ? k_value : v_value;
                    if (fp8) {
                        for (int g = 0; g < 2; ++g) {
                            const Group e = encode_group(x.data() + 128 * g, 128);
                            for (int d = 0; d < 128; ++d) {
                                (part == 0 ? kc : vc)[r * kHead + 128 * g + d] =
                                    e.codes[static_cast<std::size_t>(d)];
                                value[r * kHead + 128 * g + d] =
                                    e4m3_value(e.codes[static_cast<std::size_t>(d)]) * e.scale;
                            }
                            (part == 0 ? ks : vs)[r * 2 + g] = e.scale;
                        }
                    } else {
                        for (int d = 0; d < kHead; ++d) {
                            (part == 0 ? kw : vw)[r * kHead + d] =
                                f32_to_bf16(x[static_cast<std::size_t>(d)]);
                            value[r * kHead + d] = x[static_cast<std::size_t>(d)];
                        }
                    }
                }
            }
        }
        if (fp8) {
            d_k           = to_device(kc);
            d_v           = to_device(vc);
            d_ks          = to_device(ks);
            d_vs          = to_device(vs);
            view.k_scales = Tensor(d_ks.p, DType::FP32, {2, kPage, 1, pages});
            view.v_scales = Tensor(d_vs.p, DType::FP32, {2, kPage, 1, pages});
        } else {
            d_k = to_device(kw);
            d_v = to_device(vw);
        }
        const DType dtype = fp8 ? DType::U8 : DType::BF16;
        view.k_codes      = Tensor(d_k.p, dtype, {kHead, kPage, 1, pages});
        view.v_codes      = Tensor(d_v.p, dtype, {kHead, kPage, 1, pages});
        d_tables          = to_device_i32(tables);
        d_rows            = to_device_i32(table_row);
        view.block_tables = Tensor(d_tables.p, DType::I32, {table_stride, lanes});
        view.profile      = p;
    }

    std::size_t row(int lane, int s) const {
        const int page =
            tables[static_cast<std::size_t>(table_row[static_cast<std::size_t>(lane)]) *
                       table_stride +
                   static_cast<std::size_t>(s / kPage)];
        return static_cast<std::size_t>(page) * kPage + static_cast<std::size_t>(s % kPage);
    }

    Tensor rows() const { return Tensor(d_rows.p, DType::I32, {lanes}); }
};

struct AttentionCall {
    int width, heads, top_k;
    std::vector<int> counts;   // [W * B]
    std::vector<int> selected; // [W * B][top_k]
    std::vector<float> q;      // [W * B][heads][256]
};

// Random ascending selections of each column's count among `visible` keys.
AttentionCall make_attention_call(const KvLayer& layer, int width, int heads, int top_k,
                                  const std::vector<int>& counts, std::uint32_t seed) {
    AttentionCall call{width, heads, top_k, counts, {}, {}};
    const std::size_t columns = static_cast<std::size_t>(width) * layer.lanes;
    call.selected.assign(columns * top_k, -1);
    std::mt19937 rng(seed);
    for (std::size_t c = 0; c < columns; ++c) {
        std::vector<int> keys(static_cast<std::size_t>(layer.capacity));
        std::iota(keys.begin(), keys.end(), 0);
        std::shuffle(keys.begin(), keys.end(), rng);
        keys.resize(static_cast<std::size_t>(counts[c]));
        std::sort(keys.begin(), keys.end());
        std::copy(keys.begin(), keys.end(),
                  call.selected.begin() + static_cast<std::ptrdiff_t>(c * top_k));
    }
    call.q.resize(columns * heads * kHead);
    for (std::size_t i = 0; i < call.q.size(); ++i) {
        call.q[i] =
            bf16((2.0 * unit(mix(seed, i)) - 1.0) * 1.7 * (1.0 + unit(mix(seed + 1, i / kHead))));
    }
    return call;
}

std::vector<double> attention_oracle(const KvLayer& layer, const AttentionCall& call,
                                     double scale) {
    const std::size_t columns = call.counts.size();
    std::vector<double> out(columns * call.heads * kHead, 0.0);
    for (std::size_t c = 0; c < columns; ++c) {
        const int lane = static_cast<int>(c / static_cast<std::size_t>(call.width));
        const int n    = call.counts[c];
        for (int h = 0; h < call.heads; ++h) {
            const float* q = call.q.data() + (c * call.heads + h) * kHead;
            std::vector<double> logit(static_cast<std::size_t>(n));
            double peak = -INFINITY;
            for (int i = 0; i < n; ++i) {
                const std::size_t r = layer.row(lane, call.selected[c * call.top_k + i]);
                double dot          = 0.0;
                for (int d = 0; d < kHead; ++d) { dot += q[d] * layer.k_value[r * kHead + d]; }
                logit[static_cast<std::size_t>(i)] = dot * scale;
                peak = std::max(peak, logit[static_cast<std::size_t>(i)]);
            }
            double total = 0.0;
            double* o    = out.data() + (c * call.heads + h) * kHead;
            for (int i = 0; i < n; ++i) {
                const double p      = std::exp(logit[static_cast<std::size_t>(i)] - peak);
                const std::size_t r = layer.row(lane, call.selected[c * call.top_k + i]);
                total += p;
                for (int d = 0; d < kHead; ++d) { o[d] += p * layer.v_value[r * kHead + d]; }
            }
            for (int d = 0; d < kHead && n > 0; ++d) { o[d] /= total; }
        }
    }
    return out;
}

// One dsa_attention call; `heads_begin` and `heads` pick a contiguous head range of call.q.
std::vector<std::uint16_t> run_attention(const KvLayer& layer, const AttentionCall& call,
                                         int heads_begin, int heads, int columns_used,
                                         int split_columns, cudaStream_t stream, bool capture) {
    const int W = call.width, B = layer.lanes;
    const std::size_t columns = static_cast<std::size_t>(W) * B;
    std::vector<std::uint16_t> q(columns * heads * kHead);
    for (std::size_t c = 0; c < columns; ++c) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < kHead; ++d) {
                q[(c * heads + h) * kHead + d] =
                    f32_to_bf16(call.q[(c * call.heads + heads_begin + h) * kHead + d]);
            }
        }
    }
    (void)columns_used;
    DeviceBuffer dq = to_device(q), ds = to_device_i32(call.selected),
                 dc = to_device_i32(call.counts);
    DeviceBuffer dout(q.size() * 2);
    dout.fill(0x7F);
    WorkspaceArena arena(
        ops::dsa_attention_workspace_bytes(heads, std::max<int>(split_columns, W * B), call.top_k));
    Tensor out(dout.p, DType::BF16, {kHead, heads, W, B});
    const auto launch = [&] {
        ops::dsa_attention(Tensor(dq.p, DType::BF16, {kHead, heads, W, B}),
                           Tensor(ds.p, DType::I32, {call.top_k, W, B}),
                           Tensor(dc.p, DType::I32, {W, B}), layer.rows(), layer.view, 1.0F / 16.0F,
                           arena, out, stream, split_columns);
    };
    if (capture) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        launch();
        cuda_check(cudaStreamEndCapture(stream, &graph), "end capture");
        cuda_check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        cuda_check(cudaGraphLaunch(exec, stream), "launch");
        cuda_synchronize(stream);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    } else {
        launch();
        cuda_synchronize(stream);
    }
    return from_device<std::uint16_t>(dout, q.size());
}

int test_attention(DsaKvProfile profile) {
    const std::string name = std::string("dsa_attention ") + profile_name(profile);
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int failures     = 0;
    const auto judge = [&](const std::string& label, const KvLayer& layer,
                           const AttentionCall& call, const std::vector<std::uint16_t>& got) {
        const std::vector<double> ref = attention_oracle(layer, call, 1.0 / 16.0);
        std::vector<double> device(got.size());
        for (std::size_t i = 0; i < got.size(); ++i) { device[i] = bf16_to_f32(got[i]); }
        int f = verify_reduction(label, device, ref, kAttentionBf16Criterion);
        for (std::size_t c = 0; c < call.counts.size(); ++c) {
            if (call.counts[c] != 0) { continue; }
            for (int i = 0; i < call.heads * kHead; ++i) {
                if (got[c * call.heads * kHead + i] != 0) {
                    std::cerr << label << ": a column with count zero must write exact zeros\n";
                    return f + 1;
                }
            }
        }
        return f;
    };
    // Decode: three lanes (full, partial, empty selections), 16 heads; graph; TP2 halves.
    {
        const KvLayer layer(profile, 3, 4096, 91);
        const AttentionCall call = make_attention_call(layer, 1, 16, 2048, {2048, 700, 0}, 5);
        const auto eager         = run_attention(layer, call, 0, 16, 3, 0, stream, false);
        failures += judge(name + " decode", layer, call, eager);
        if (run_attention(layer, call, 0, 16, 3, 0, stream, true) != eager) {
            std::cerr << name << ": the captured call differs from the eager one\n";
            ++failures;
        }
        for (int half = 0; half < 2; ++half) {
            const auto part = run_attention(layer, call, 8 * half, 8, 3, 0, stream, false);
            for (std::size_t c = 0; c < 3; ++c) {
                if (!std::equal(part.begin() + static_cast<std::ptrdiff_t>(c * 8 * kHead),
                                part.begin() + static_cast<std::ptrdiff_t>((c + 1) * 8 * kHead),
                                eager.begin() +
                                    static_cast<std::ptrdiff_t>((c * 16 + 8 * half) * kHead))) {
                    std::cerr << name << ": 8-head half " << half
                              << " differs from the 16-head call\n";
                    ++failures;
                    break;
                }
            }
        }
    }
    // Prefill-like: 48 columns of two lanes, counts across the tile and split boundaries.
    {
        const KvLayer layer(profile, 2, 3000, 93);
        std::vector<int> counts;
        const int pattern[] = {1, 2, 31, 32, 33, 64, 65, 100, 511, 1000, 1999, 2048};
        for (int c = 0; c < 96; ++c) { counts.push_back(pattern[c % 12]); }
        const AttentionCall call = make_attention_call(layer, 48, 16, 2048, counts, 6);
        failures += judge(name + " prefill", layer, call,
                          run_attention(layer, call, 0, 16, 96, 0, stream, false));
    }
    // split_columns: one narrow call is bit-identical to its column of the wider call.
    {
        const KvLayer layer(profile, 1, 2500, 95);
        const AttentionCall wide =
            make_attention_call(layer, 6, 16, 2048, {2048, 1500, 900, 2048, 64, 3}, 7);
        const auto all = run_attention(layer, wide, 0, 16, 6, 0, stream, false);
        failures += judge(name + " wide", layer, wide, all);
        AttentionCall narrow = wide;
        narrow.width         = 1;
        narrow.counts.resize(1);
        narrow.selected.resize(static_cast<std::size_t>(wide.top_k));
        narrow.q.resize(static_cast<std::size_t>(16) * kHead);
        const auto one = run_attention(layer, narrow, 0, 16, 1, 6, stream, false);
        if (!std::equal(one.begin(), one.end(), all.begin())) {
            std::cerr << name << ": split_columns 6 differs from the 6-column call\n";
            ++failures;
        }
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    std::cout << (failures == 0 ? "OK " : "FAIL ") << name << '\n';
    return failures;
}

// ---------------------------------------------------------------------------------------------
// Reference vectors (optional): the three Ops on one attention layer of the Mistral 5 synthetic
// checkpoint, from the reference's per-Op dump. NINFER_TEST_DSA_REF names the dump (safetensors:
// in.k, in.v, in.index_key, in.index_query, in.head_weights, in.q, out.selected, out.o, metadata
// weights_prefix) and NINFER_TEST_DSA_CHECKPOINT the checkpoint holding that layer's
// attention.indexer.k_norm.{weight,bias}. The Ops are judged by the criteria above (codec bytes,
// near ties of the FP64 selection, the attention criterion on decoded K/V); the distances to the
// dump's own outputs are reported, not judged: the dump is a different arithmetic.

class SafeTensors {
public:
    struct Entry {
        std::string dtype;
        std::vector<std::int64_t> shape;
        std::uint64_t begin = 0, end = 0;
    };

    explicit SafeTensors(const std::string& path) : path_(path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) { throw std::runtime_error("cannot open " + path); }
        std::uint64_t n = 0;
        in.read(reinterpret_cast<char*>(&n), 8);
        std::string header(n, '\0');
        in.read(header.data(), static_cast<std::streamsize>(n));
        base_ = 8 + n;
        parse(header);
    }

    const Entry& entry(const std::string& name) const {
        const auto it = entries_.find(name);
        if (it == entries_.end()) { throw std::runtime_error(path_ + ": no tensor " + name); }
        return it->second;
    }

    std::vector<std::uint8_t> bytes(const std::string& name) const {
        const Entry& e = entry(name);
        std::ifstream in(path_, std::ios::binary);
        in.seekg(static_cast<std::streamoff>(base_ + e.begin));
        std::vector<std::uint8_t> out(e.end - e.begin);
        in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
        return out;
    }

    template <typename T>
    std::vector<T> values(const std::string& name) const {
        const std::vector<std::uint8_t> raw = bytes(name);
        std::vector<T> out(raw.size() / sizeof(T));
        std::memcpy(out.data(), raw.data(), out.size() * sizeof(T));
        return out;
    }

    const std::string& metadata() const { return metadata_; }

private:
    // Top-level keys and their raw values; strings may hold braces and escaped quotes.
    void parse(const std::string& h) {
        std::size_t i = h.find('{') + 1;
        while (i < h.size()) {
            const std::size_t key_open = h.find('"', i);
            if (key_open == std::string::npos) { break; }
            const std::size_t key_close   = h.find('"', key_open + 1);
            const std::string key         = h.substr(key_open + 1, key_close - key_open - 1);
            std::size_t j                 = h.find(':', key_close) + 1;
            const std::size_t value_begin = j;
            int depth                     = 0;
            bool in_string                = false;
            for (; j < h.size(); ++j) {
                const char c = h[j];
                if (in_string) {
                    if (c == '\\') {
                        ++j;
                    } else if (c == '"') {
                        in_string = false;
                    }
                    continue;
                }
                if (c == '"') { in_string = true; }
                if (c == '{' || c == '[') { ++depth; }
                if (c == '}' || c == ']') {
                    if (depth == 0) { break; }
                    --depth;
                }
                if (c == ',' && depth == 0) { break; }
            }
            const std::string value = h.substr(value_begin, j - value_begin);
            if (key == "__metadata__") {
                metadata_ = value;
            } else {
                Entry e;
                const std::size_t d = value.find("\"dtype\"");
                const std::size_t q = value.find('"', value.find(':', d) + 1);
                e.dtype             = value.substr(q + 1, value.find('"', q + 1) - q - 1);
                const auto numbers  = [&](const char* field) {
                    std::vector<std::int64_t> out;
                    std::size_t p          = value.find('[', value.find(field));
                    const std::size_t stop = value.find(']', p);
                    while (++p < stop) {
                        if (std::isdigit(static_cast<unsigned char>(value[p])) != 0) {
                            std::size_t used = 0;
                            out.push_back(std::stoll(value.substr(p), &used));
                            p += used - 1;
                        }
                    }
                    return out;
                };
                e.shape            = numbers("\"shape\"");
                const auto offsets = numbers("\"data_offsets\"");
                e.begin            = static_cast<std::uint64_t>(offsets.at(0));
                e.end              = static_cast<std::uint64_t>(offsets.at(1));
                entries_[key]      = e;
            }
            i = j + 1;
        }
    }

    std::string path_;
    std::uint64_t base_ = 0;
    std::map<std::string, Entry> entries_;
    std::string metadata_;
};

std::vector<float> bf16_values(const std::vector<float>& x, long& inexact) {
    std::vector<float> out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = bf16(x[i]);
        inexact += out[i] != x[i];
    }
    return out;
}

double relative_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        num += (got[i] - ref[i]) * (got[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-300));
}

int test_reference(const std::string& dump_path, const std::string& checkpoint_path) {
    const SafeTensors dump(dump_path), checkpoint(checkpoint_path);
    const std::string& meta  = dump.metadata();
    const std::size_t at     = meta.find("weights_prefix");
    const std::size_t open   = meta.find("\\\"", meta.find(':', at)) + 2;
    const std::string prefix = meta.substr(open, meta.find("\\\"", open) - open);
    const int T              = static_cast<int>(dump.entry("in.k").shape.at(0));
    const int top_k          = static_cast<int>(dump.entry("out.selected").shape.at(1));
    std::cout << "reference " << dump_path << ": " << prefix << " T=" << T << " top_k=" << top_k
              << '\n';

    long inexact = 0;
    Call call{T,
              {{}},
              {},
              9,
              bf16_values(dump.values<float>("in.k"), inexact),
              bf16_values(dump.values<float>("in.v"), inexact),
              bf16_values(dump.values<float>("in.index_key"), inexact)};
    for (int t = 0; t < T; ++t) { call.positions[0].push_back(t); }
    const std::vector<float> index_query =
        bf16_values(dump.values<float>("in.index_query"), inexact);
    const std::vector<float> head_weights =
        bf16_values(dump.values<float>("in.head_weights"), inexact);
    const std::vector<float> q = bf16_values(dump.values<float>("in.q"), inexact);
    std::cout << "  inputs not on the BF16 grid (rounded): " << inexact << '\n';

    Norm norm;
    for (const char* part : {"weight", "bias"}) {
        const std::string name  = prefix + "attention.indexer.k_norm." + part;
        const auto words        = checkpoint.values<std::uint16_t>(name);
        std::vector<float>& dst = std::string(part) == "weight" ? norm.w : norm.b;
        for (const std::uint16_t w : words) { dst.push_back(bf16_to_f32(w)); }
    }
    norm.dw = to_device_bf16(norm.w);
    norm.db = to_device_bf16(norm.b);

    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    int failures = 0;

    // dsa_append: codec bytes against the independent encoder.
    Layer layer(DsaKvProfile::Fp8E4M3G128, 1, (T + kPage - 1) / kPage, 61);
    std::vector<std::pair<std::size_t, KeyOracle>> keys;
    run_append(layer, call, stream, norm.dw, norm.db);
    expect_call(layer, call, norm.w, norm.b, keys);
    AppendStats append_stats;
    failures += verify_layer("reference dsa_append", layer, keys, append_stats);
    {
        const auto normed = dump.values<float>("out.index_key_normed");
        std::vector<double> got, ref;
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < kIndex; ++d) {
                got.push_back(
                    keys[static_cast<std::size_t>(t)].second.y[static_cast<std::size_t>(d)]);
                ref.push_back(normed[static_cast<std::size_t>(t) * kIndex + d]);
            }
        }
        std::cout << "  dsa_append: indexer rows near a BF16 boundary "
                  << append_stats.ambiguous_rows << ", accepted on a neighbour "
                  << append_stats.accepted_rows
                  << "; BF16 LayerNorm vs dump out.index_key_normed rel L2 "
                  << relative_l2(got, ref) << '\n';
    }

    // dsa_select over the appended indexer planes, causal prefill.
    std::vector<int> cache(static_cast<std::size_t>(T));
    std::iota(cache.begin(), cache.end(), 0);
    DeviceBuffer dq = to_device_bf16(index_query), dw = to_device_bf16(head_weights),
                 dc = to_device_i32(cache), dsel(static_cast<std::size_t>(T) * top_k * 4),
                 dcount(static_cast<std::size_t>(T) * 4);
    {
        WorkspaceArena arena(
            ops::dsa_select_workspace_bytes(static_cast<std::uint32_t>(T), T, 1, top_k));
        Tensor selected(dsel.p, DType::I32, {top_k, T, 1}), counts(dcount.p, DType::I32, {T, 1});
        ops::dsa_select(Tensor(dq.p, DType::BF16, {kIndex, 4, T, 1}),
                        Tensor(dw.p, DType::BF16, {4, T, 1}), Tensor(dc.p, DType::I32, {T, 1}),
                        Tensor{}, layer.rows(), layer.view, top_k, static_cast<std::uint32_t>(T),
                        arena, selected, counts, stream);
        cuda_synchronize(stream);
    }
    const std::vector<int> sel = from_device_i32(dsel, static_cast<std::size_t>(T) * top_k);
    const std::vector<int> cnt = from_device_i32(dcount, static_cast<std::size_t>(T));
    {
        // The FP64 oracle reads the stored indexer planes.
        IndexLayer planes(1, 1, 0, {false});
        planes.pages_per_lane = layer.pages_per_lane;
        planes.table_stride   = layer.table_stride;
        planes.table_row      = layer.table_row;
        planes.tables         = layer.tables;
        planes.codes.resize(layer.ic.expected.size());
        layer.ic.device->copy_to_host(planes.codes.data(), planes.codes.size());
        planes.scales.resize(layer.is.expected.size() / 4);
        layer.is.device->copy_to_host(planes.scales.data(), layer.is.expected.size());
        SelectStats stats;
        const auto ref_sel = dump.values<std::int32_t>("out.selected");
        long same = 0, shared = 0, total = 0;
        for (int t = 0; t < T; ++t) {
            const std::size_t c = static_cast<std::size_t>(t);
            failures += check_column("reference dsa_select column " + std::to_string(t), planes, 0,
                                     t + 1, top_k, index_query.data() + c * 4 * kIndex,
                                     head_weights.data() + c * 4, sel.data() + c * top_k, cnt[c],
                                     false, stats);
            std::vector<int> ours(sel.begin() + static_cast<std::ptrdiff_t>(c * top_k),
                                  sel.begin() + static_cast<std::ptrdiff_t>(c * top_k + cnt[c]));
            std::vector<int> theirs;
            for (int i = 0; i < top_k; ++i) {
                const int s = ref_sel[c * top_k + i];
                if (s >= 0 && s <= t) { theirs.push_back(s); }
            }
            std::sort(theirs.begin(), theirs.end());
            theirs.erase(std::unique(theirs.begin(), theirs.end()), theirs.end());
            std::vector<int> both;
            std::set_intersection(ours.begin(), ours.end(), theirs.begin(), theirs.end(),
                                  std::back_inserter(both));
            same += ours == theirs;
            shared += static_cast<long>(both.size());
            total += static_cast<long>(theirs.size());
        }
        std::cout << "  dsa_select: near-tie columns " << stats.near_tie_columns
                  << " (swapped keys " << stats.swapped
                  << "); vs dump out.selected: identical sets " << same << "/" << T
                  << ", shared keys " << shared << "/" << total << '\n';
    }

    // dsa_attention: our selection judged against FP64 on the decoded K/V; the dump's selection
    // compared with out.o.
    {
        KvLayer kv(DsaKvProfile::Fp8E4M3G128, 1, 1, 0);
        kv.pages_per_lane      = layer.pages_per_lane;
        kv.table_stride        = layer.table_stride;
        kv.table_row           = layer.table_row;
        kv.tables              = layer.tables;
        kv.capacity            = T;
        const std::size_t rows = layer.k.expected.size() / kHead;
        std::vector<std::uint8_t> kc(rows * kHead), vc(rows * kHead);
        std::vector<float> ks(rows * 2), vs(rows * 2);
        layer.k.device->copy_to_host(kc.data(), kc.size());
        layer.v.device->copy_to_host(vc.data(), vc.size());
        layer.ks.device->copy_to_host(ks.data(), ks.size() * 4);
        layer.vs.device->copy_to_host(vs.data(), vs.size() * 4);
        kv.k_value.assign(rows * kHead, 0.0);
        kv.v_value.assign(rows * kHead, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            for (int d = 0; d < kHead; ++d) {
                kv.k_value[r * kHead + d] = e4m3_value(kc[r * kHead + d]) * ks[r * 2 + d / 128];
                kv.v_value[r * kHead + d] = e4m3_value(vc[r * kHead + d]) * vs[r * 2 + d / 128];
            }
        }
        kv.view   = layer.view;
        kv.d_rows = to_device_i32(kv.table_row);
        AttentionCall ours{T, 16, top_k, cnt, sel, q};
        const auto got = run_attention(kv, ours, 0, 16, T, 0, stream, false);
        std::vector<double> device(got.size());
        for (std::size_t i = 0; i < got.size(); ++i) { device[i] = bf16_to_f32(got[i]); }
        failures +=
            verify_reduction("reference dsa_attention", device,
                             attention_oracle(kv, ours, 1.0 / 16.0), kAttentionBf16Criterion);
        // The dump's own selection, against its output.
        const auto ref_sel = dump.values<std::int32_t>("out.selected");
        AttentionCall theirs{T,
                             16,
                             top_k,
                             std::vector<int>(static_cast<std::size_t>(T)),
                             std::vector<int>(static_cast<std::size_t>(T) * top_k, 0),
                             q};
        for (int t = 0; t < T; ++t) {
            std::vector<int> s;
            for (int i = 0; i < top_k; ++i) {
                const int v = ref_sel[static_cast<std::size_t>(t) * top_k + i];
                if (v >= 0 && v <= t) { s.push_back(v); }
            }
            std::sort(s.begin(), s.end());
            s.erase(std::unique(s.begin(), s.end()), s.end());
            theirs.counts[static_cast<std::size_t>(t)] = static_cast<int>(s.size());
            std::copy(s.begin(), s.end(),
                      theirs.selected.begin() + static_cast<std::ptrdiff_t>(t) * top_k);
        }
        const auto got_ref = run_attention(kv, theirs, 0, 16, T, 0, stream, false);
        const auto out_o   = dump.values<float>("out.o");
        std::vector<double> mine(got_ref.size()), ref(out_o.begin(), out_o.end());
        for (std::size_t i = 0; i < got_ref.size(); ++i) { mine[i] = bf16_to_f32(got_ref[i]); }
        std::cout << "  dsa_attention on the dump's selection vs dump out.o: rel L2 "
                  << relative_l2(mine, ref) << "; our selection vs out.o: rel L2 "
                  << relative_l2(device, ref) << '\n';
    }
    cuda_check(cudaStreamDestroy(stream), "stream destroy");
    std::cout << (failures == 0 ? "OK" : "FAIL") << " dsa reference " << prefix << '\n';
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        if (argc == 4 && std::strcmp(argv[1], "--reference") == 0) {
            return test_reference(argv[2], argv[3]) == 0 ? 0 : 1;
        }
        int failures = test_kv_planes();
        failures += test_append(DsaKvProfile::Fp8E4M3G128);
        failures += test_append(DsaKvProfile::BFloat16);
        failures += test_selects();
        failures += test_constructed_selects();
        failures += test_attention(DsaKvProfile::Fp8E4M3G128);
        failures += test_attention(DsaKvProfile::BFloat16);
        const char* dump       = std::getenv("NINFER_TEST_DSA_REF");
        const char* checkpoint = std::getenv("NINFER_TEST_DSA_CHECKPOINT");
        if (dump != nullptr && checkpoint != nullptr) {
            failures += test_reference(dump, checkpoint);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dsa\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dsa: " << error.what() << '\n';
        return 1;
    }
}
