// mxfp4_e2m1_g32_ue8m0 in block_scale_k32_v1: geometry and expert row blocks of the layer banks,
// byte-exact row and column slices, and the A16 decode against the format definition. Parents and
// expected shards are written from logical coordinates, as in test_slices.cpp: a misplaced plane,
// nibble pair or scale group shows up as a byte mismatch.

#include "artifact/formats.h"
#include "artifact/schema.h"
#include "artifact/slices.h"
#include "ops/moe_relu2/mxfp4.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::artifact;

using Bytes = std::vector<std::uint8_t>;
using Map   = std::function<std::uint64_t(std::uint64_t)>;

constexpr auto kMx4 = QType::MXFP4_E2M1_G32_UE8M0;
constexpr auto kK32 = QuantLayout::BlockScaleK32;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

std::uint8_t pattern(std::uint64_t row, std::uint64_t column, std::uint64_t byte) {
    return static_cast<std::uint8_t>((row * 131 + column * 17 + byte * 7 + 11) & 0xFF);
}

// An admitted scale word for every (row, group): [2, 252].
std::uint8_t scale_pattern(std::uint64_t row, std::uint64_t group) {
    return static_cast<std::uint8_t>(2 + (row * 37 + group * 11) % 251);
}

// The format definition, independent of weight_geometry: N rows of K/2 code bytes (byte j holds
// columns 2j and 2j+1), then at the next multiple of 256 bytes N rows of K/32 scale words. Element
// (n, k) carries the pattern of parent element (row_of(n), column_of(k)).
Bytes build(std::uint64_t rows, std::uint64_t columns, const Map& row_of, const Map& column_of) {
    const auto code_plane  = rows * columns / 2;
    const auto scale_plane = (code_plane + 255) / 256 * 256;
    Bytes out(static_cast<std::size_t>(scale_plane + rows * columns / 32), 0);
    for (std::uint64_t n = 0; n < rows; ++n) {
        const auto row = row_of(n);
        for (std::uint64_t j = 0; j < columns / 2; ++j) {
            out[n * columns / 2 + j] = pattern(row, column_of(2 * j), 0);
        }
        for (std::uint64_t group = 0; group < columns / 32; ++group) {
            out[scale_plane + n * (columns / 32) + group] =
                scale_pattern(row, column_of(group * 32) / 32);
        }
    }
    return out;
}

Bytes apply(const Bytes& parent, const TensorSlice& slice) {
    Bytes out(static_cast<std::size_t>(slice.geometry.bytes), 0);
    for (const auto& copy : slice.copies) {
        if (copy.source_offset + copy.bytes > parent.size() ||
            copy.dest_offset + copy.bytes > out.size()) {
            check(false, "slice copy escapes its parent or shard");
            return out;
        }
        std::copy_n(parent.begin() + static_cast<std::ptrdiff_t>(copy.source_offset), copy.bytes,
                    out.begin() + static_cast<std::ptrdiff_t>(copy.dest_offset));
    }
    return out;
}

Map identity() {
    return [](std::uint64_t value) { return value; };
}

Map through(std::vector<SliceRange> ranges) {
    return [ranges = std::move(ranges)](std::uint64_t value) {
        for (const auto& range : ranges) {
            if (value < range.count) { return range.begin + value; }
            value -= range.count;
        }
        throw std::out_of_range("coordinate outside the selected ranges");
    };
}

std::uint64_t total(const std::vector<SliceRange>& ranges) {
    std::uint64_t out = 0;
    for (const auto& range : ranges) { out += range.count; }
    return out;
}

// The exact value of an E2M1 code (OCP MX): sign bit 3, magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
double e2m1_value(unsigned code) {
    constexpr double kMagnitude[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 8U) ? -kMagnitude[code & 7U] : kMagnitude[code & 7U];
}

double bf16_value(std::uint16_t bits) {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16));
}

// W[n, c] of a payload at geometry g, decoded through the production decode.
double decoded(const Bytes& payload, const WeightGeometry& g, std::uint64_t n, std::uint64_t c) {
    const auto* row   = payload.data() + n * g.code_bytes_per_row;
    const auto scale  = payload[static_cast<std::size_t>(weight_scale_offset(g, n, c / 32))];
    const auto code   = ops::mxfp4::code_at(row, c);
    const double same = bf16_value(ops::mxfp4::bf16_bits(code, scale));
    check(same == std::ldexp(e2m1_value(code), static_cast<int>(scale) - 127),
          "decode of a payload element");
    return same;
}

void expect_rows(const std::vector<std::uint64_t>& shape, const std::vector<SliceRange>& rows,
                 const std::string& label) {
    const auto parent_geometry = weight_geometry(kMx4, kK32, shape);
    const auto parent          = build(shape[0], shape[1], identity(), identity());
    const auto slice           = tensor_row_slice(parent_geometry, rows);
    const std::vector<std::uint64_t> shard_shape{total(rows), shape[1]};
    check(slice.geometry.shape == shard_shape && slice.geometry.format == kMx4 &&
              slice.geometry.bytes == weight_geometry(kMx4, kK32, shard_shape).bytes,
          label + ": shard geometry");
    const auto shard = apply(parent, slice);
    check(shard == build(shard_shape[0], shard_shape[1], through(rows), identity()),
          label + ": shard bytes");
    const auto parent_row = through(rows);
    for (std::uint64_t n = 0; n < shard_shape[0]; n += 3) {
        for (std::uint64_t c = 0; c < shard_shape[1]; c += 7) {
            check(decoded(shard, slice.geometry, n, c) ==
                      decoded(parent, parent_geometry, parent_row(n), c),
                  label + ": shard element decodes as its parent element");
        }
    }
}

void expect_columns(const std::vector<std::uint64_t>& shape, const std::vector<SliceRange>& columns,
                    const std::string& label) {
    const auto parent_geometry = weight_geometry(kMx4, kK32, shape);
    const auto parent          = build(shape[0], shape[1], identity(), identity());
    const auto slice           = tensor_column_slice(parent_geometry, columns);
    const std::vector<std::uint64_t> shard_shape{shape[0], total(columns)};
    check(slice.geometry.shape == shard_shape &&
              slice.geometry.bytes == weight_geometry(kMx4, kK32, shard_shape).bytes,
          label + ": shard geometry");
    const auto shard = apply(parent, slice);
    check(shard == build(shard_shape[0], shard_shape[1], identity(), through(columns)),
          label + ": shard bytes");
    const auto parent_column = through(columns);
    for (std::uint64_t n = 0; n < shard_shape[0]; ++n) {
        for (std::uint64_t c = 0; c < shard_shape[1]; c += 5) {
            check(decoded(shard, slice.geometry, n, c) ==
                      decoded(parent, parent_geometry, n, parent_column(c)),
                  label + ": shard element decodes as its parent element");
        }
    }
}

template <class Fn>
void expect_rejected(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const ArtifactError&) { return; }
    check(false, label + ": accepted");
}

template <class Fn>
void expect_invalid(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const std::invalid_argument&) { return; }
    check(false, label + ": accepted");
}

void registry() {
    check(parse_format("mxfp4_e2m1_g32_ue8m0") == kMx4, "mxfp4 name parses");
    check(format_name(kMx4) == "mxfp4_e2m1_g32_ue8m0", "mxfp4 name round trip");
    check(format_name(QType::MXFP8_E4M3FN_G32_UE8M0) == "mxfp8_e4m3fn_g32_ue8m0",
          "mxfp8 name unchanged");
}

// One expert of kMoeM5Nano: up [4096, 768] and down [768, 4096], 1 671 168 bytes each; the layer
// banks stack 512 of them, and expert e is two contiguous byte ranges of each bank.
void geometry() {
    for (const auto& shape :
         {std::vector<std::uint64_t>{4096, 768}, std::vector<std::uint64_t>{768, 4096}}) {
        const auto g = weight_geometry(kMx4, kK32, shape);
        check(g.group_size == 32 && g.code_bytes_per_row == shape[1] / 2 &&
                  g.scale_bytes_per_row == shape[1] / 32 && g.code_bytes == 1'572'864 &&
                  g.scale_offset == 1'572'864 && g.scale_bytes == 98'304 && g.bytes == 1'671'168 &&
                  g.divisor_offset == 0 && g.padded_columns == shape[1],
              "mxfp4 expert geometry");
    }
    const auto small = weight_geometry(kMx4, kK32, std::vector<std::uint64_t>{3, 32});
    check(small.code_bytes == 48 && small.scale_offset == 256 && small.bytes == 259,
          "mxfp4 scale plane alignment");
    check(weight_scale_offset(small, 2, 0) == 258, "mxfp4 scale coordinate");
    const auto mx8 =
        weight_geometry(QType::MXFP8_E4M3FN_G32_UE8M0, kK32, std::vector<std::uint64_t>{4096, 768});
    check(mx8.code_bytes == 4096 * 768 && mx8.code_bytes_per_row == 768,
          "mxfp8 geometry unchanged");

    constexpr std::uint64_t kExperts = 512;
    const auto up   = weight_geometry(kMx4, kK32, std::vector<std::uint64_t>{kExperts * 4096, 768});
    const auto down = weight_geometry(kMx4, kK32, std::vector<std::uint64_t>{kExperts * 768, 4096});
    for (const std::uint64_t e : std::initializer_list<std::uint64_t>{0, 1, 300, kExperts - 1}) {
        const auto up_spans   = weight_row_block_spans(up, e * 4096, 4096);
        const auto down_spans = weight_row_block_spans(down, e * 768, 768);
        check(up_spans.size() == 2 && up_spans[0] == ByteSpan{e * 1'572'864, 1'572'864} &&
                  up_spans[1] == ByteSpan{up.scale_offset + e * 98'304, 98'304},
              "up bank row block of expert " + std::to_string(e));
        check(down_spans.size() == 2 && down_spans[0] == ByteSpan{e * 1'572'864, 1'572'864} &&
                  down_spans[1] == ByteSpan{down.scale_offset + e * 98'304, 98'304},
              "down bank row block of expert " + std::to_string(e));
        check(up_spans[0].bytes + up_spans[1].bytes + down_spans[0].bytes + down_spans[1].bytes ==
                  3'342'336,
              "bytes of one expert");
    }
    check(up.scale_offset == kExperts * 1'572'864 && up.bytes == kExperts * 1'671'168,
          "up bank planes");

    expect_invalid([&] { (void)weight_geometry(kMx4, kK32, std::vector<std::uint64_t>{4, 48}); },
                   "mxfp4 K not a multiple of 32");
    expect_invalid(
        [&] {
            (void)weight_geometry(kMx4, QuantLayout::RowScale, std::vector<std::uint64_t>{4, 64});
        },
        "mxfp4 in RowScale");
    expect_invalid(
        [&] {
            (void)weight_geometry(kMx4, QuantLayout::BlockScaleK16M128x4,
                                  std::vector<std::uint64_t>{128, 64});
        },
        "mxfp4 in BlockScaleK16M128x4");
}

// Both TP2 halves of either axis, several row ranges, the middle column group; column ranges off
// the 32-column groups and several column ranges are refused, as for MXFP8.
void slices() {
    expect_rows({96, 256}, {{0, 48}}, "mxfp4 rows, first TP2 half");
    expect_rows({96, 256}, {{48, 48}}, "mxfp4 rows, second TP2 half");
    expect_rows({96, 256}, {{1, 7}, {40, 13}}, "mxfp4 multi-range rows");
    expect_rows({3, 32}, {{2, 1}}, "mxfp4 last row of a narrow matrix");
    expect_columns({6, 256}, {{0, 128}}, "mxfp4 columns, first TP2 half");
    expect_columns({6, 256}, {{128, 128}}, "mxfp4 columns, second TP2 half");
    expect_columns({5, 96}, {{32, 32}}, "mxfp4 middle column group");
    const auto g = weight_geometry(kMx4, kK32, std::vector<std::uint64_t>{96, 256});
    expect_rejected([&] { (void)tensor_column_slice(g, std::vector<SliceRange>{{16, 32}}); },
                    "mxfp4 columns off the 32-column group");
    expect_rejected(
        [&] { (void)tensor_column_slice(g, std::vector<SliceRange>{{0, 32}, {64, 32}}); },
        "mxfp4 multi-range columns");
}

// Every code at every admitted scale against the exact value, the two ends of the domain written
// out, and the refused scale words.
void decode() {
    namespace mx = ops::mxfp4;
    for (unsigned s = 0; s < 256; ++s) {
        const bool admitted = s >= 2 && s <= 252;
        check(mx::scale_valid(s) == admitted, "scale word " + std::to_string(s) + " admission");
        if (!admitted) { continue; }
        for (unsigned code = 0; code < 16; ++code) {
            const auto bits     = mx::bf16_bits(code, s);
            const auto exponent = (bits >> 7) & 0xFFU;
            const std::string at =
                "code " + std::to_string(code) + " at scale " + std::to_string(s);
            check(bf16_value(bits) == std::ldexp(e2m1_value(code), static_cast<int>(s) - 127),
                  at + ": exact value");
            check((bits >> 15) == (code >> 3), at + ": sign");
            check((code & 7U) == 0 ? (bits & 0x7FFFU) == 0 : exponent >= 1 && exponent <= 254,
                  at + ": signed zero or normal");
        }
    }
    for (const unsigned s : {0U, 1U, 253U, 254U, 255U}) {
        check(!mx::scale_valid(s), "scale word " + std::to_string(s) + " refused");
    }
    check(mx::bf16_bits(0x1, 2) == 0x0080 && mx::bf16_bits(0x9, 2) == 0x8080,
          "smallest weights: +-2^-126");
    check(mx::bf16_bits(0x7, 252) == 0x7F40 && mx::bf16_bits(0xF, 252) == 0xFF40,
          "largest weights: +-1.5 * 2^127");
    check(mx::bf16_bits(0x0, 252) == 0x0000 && mx::bf16_bits(0x8, 2) == 0x8000,
          "zeros keep their sign");
    const std::uint8_t row[2] = {0x72, 0xF0};
    check(mx::code_at(row, 0) == 0x2 && mx::code_at(row, 1) == 0x7 && mx::code_at(row, 2) == 0x0 &&
              mx::code_at(row, 3) == 0xF,
          "element 2j in the low nibble of byte j");
}

} // namespace

int main() {
    try {
        registry();
        geometry();
        slices();
        decode();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    if (failures) {
        std::cerr << failures << " mxfp4 check(s) failed\n";
        return 1;
    }
    std::cout << "mxfp4 format checks passed\n";
    return 0;
}
