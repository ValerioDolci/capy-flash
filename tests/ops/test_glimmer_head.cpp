// glimmer_embedding_nvfp4 and glimmer_head against independent FP64 oracles, and
// glimmer_head_screen_top16 against glimmer_head.
//
// Embedding: rows of a [202048, 3744 B] row-interleaved NVFP4 table, in device memory and in mapped
// page-locked host memory, normalized (within one BF16 ulp of the FP64 value) and not (bit for bit
// bf16(e2m1 * e4m3 * G)), at C = 1, 2, 8, 16, 17, 64, 4096, with graph replay and an unaligned
// output; the host-mapped table gives the device table's bits.
// Head: [101120, 6656] and [202240, 6656] NVFP4, CappedF32 and RawBf16, sampled rows against the
// FP64 contraction and epilogue at C = 1, 2, 8, 15, 16, 17, 64, 65, 300; rows from valid_rows on
// are -inf at every column; every column of a call with C <= 16 has the bits of the same column
// computed alone; graph replay gives the eager bits.
// Screen: the 16 best rows of states aligned with a few rows of the head, padded ones among them,
// are glimmer_head's (RawBf16) with its logits; when they stand out little more than the screen
// errs, nearly all of them are found; a column has the same bits at every width, replayed too; the
// other rank's slot is zero; states of zeros and of NaN give rows of the head.
//
// Usage: ninfer_glimmer_head_test [embedding|head|columns|screen]   (all without an argument)
#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/glimmer_head_screen.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/weight.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr std::int32_t kHidden   = 6656;
constexpr std::int32_t kRowBytes = kHidden / 2 + kHidden / 16;
constexpr std::int32_t kVocab    = 202048;

constexpr double kE2m1[16] = {0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
                              -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};

// E4M3FN as docs/maintainer/tensor-formats.md defines it (stored scales are sign-zero finite).
double e4m3(std::uint8_t word) {
    const int e = (word >> 3) & 15, m = word & 7;
    const double magnitude =
        e == 0 ? m * std::ldexp(1.0, -9) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (word & 0x80U) ? -magnitude : magnitude;
}

std::uint32_t mix(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return value;
}

float float_from_bits(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, 4);
    return value;
}

std::uint32_t bits_of(float value) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    return bits;
}

// ---------------------------------------------------------------------------------------------
// Embedding

// Distance to the FP64 value in BF16 ulps of that value (a zero value must be met exactly).
double bf16_ulps(double got, double ideal) {
    if (ideal == 0.0) return got == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    int exponent = 0;
    std::frexp(std::fabs(ideal), &exponent); // |ideal| in [2^(e-1), 2^e)
    return std::fabs(got - ideal) / std::ldexp(1.0, exponent - 1 - 7);
}

class EmbeddingTable {
public:
    static constexpr std::size_t kBytes = static_cast<std::size_t>(kVocab) * kRowBytes;

    EmbeddingTable() : device_(kBytes) {
        device_.fill(0);
        cuda_check(cudaHostAlloc(&host_, kBytes, cudaHostAllocMapped | cudaHostAllocPortable),
                   "cudaHostAlloc mapped table");
        std::memset(host_, 0, kBytes);
        cuda_check(cudaHostGetDevicePointer(&host_device_, host_, 0), "cudaHostGetDevicePointer");
        for (const std::int32_t row : {0, 1, 2, 3, 5, 7, 17, 4095, 100000, 151515, 200000, 202047})
            add_row(row);
    }

    ~EmbeddingTable() { cudaFreeHost(host_); }

    EmbeddingTable(const EmbeddingTable&)            = delete;
    EmbeddingTable& operator=(const EmbeddingTable&) = delete;

    const std::vector<std::int32_t>& rows() const { return ids_; }

    Tensor device_table() { return Tensor(device_.data(), DType::U8, {kRowBytes, kVocab}); }

    Tensor host_table() { return Tensor(host_device_, DType::U8, {kRowBytes, kVocab}); }

    // e2m1 * e4m3 of element d of row r (exact in FP32 and FP64).
    double product(std::int32_t row, std::int32_t d) const {
        const std::uint8_t* record = record_of(row);
        const std::uint8_t pair    = record[d / 2];
        const int code             = (d & 1) ? (pair >> 4) : (pair & 15);
        return kE2m1[code] * e4m3(record[kHidden / 2 + d / 16]);
    }

    std::vector<double> normalized(std::int32_t row, float global_scale, float eps) const {
        std::vector<double> e(kHidden);
        double sum = 0.0;
        for (std::int32_t d = 0; d < kHidden; ++d) {
            e[d] = product(row, d) * static_cast<double>(global_scale);
            sum += e[d] * e[d];
        }
        const double inverse = 1.0 / std::sqrt(sum / kHidden + static_cast<double>(eps));
        for (double& value : e) value *= inverse;
        return e;
    }

    std::vector<std::uint16_t> unnormalized_bits(std::int32_t row, float global_scale) const {
        std::vector<std::uint16_t> bits(kHidden);
        for (std::int32_t d = 0; d < kHidden; ++d) {
            const float exact = static_cast<float>(product(row, d));
            bits[d]           = f32_to_bf16(exact * global_scale);
        }
        return bits;
    }

    int verify_unchanged(const char* label) const {
        int failures = device_.verify_guards(label);
        for (std::size_t i = 0; i < ids_.size(); ++i) {
            std::vector<std::uint8_t> got(kRowBytes);
            device_.copy_to_host(got.data(), got.size(),
                                 static_cast<std::size_t>(ids_[i]) * kRowBytes);
            failures += verify_exact(label, got, records_[i]);
            const auto* host = host_ + static_cast<std::size_t>(ids_[i]) * kRowBytes;
            failures +=
                verify_exact(label, std::vector<std::uint8_t>(host, host + kRowBytes), records_[i]);
        }
        return failures;
    }

private:
    const std::uint8_t* record_of(std::int32_t row) const {
        const auto it = std::find(ids_.begin(), ids_.end(), row);
        if (it == ids_.end()) throw std::out_of_range("embedding oracle row was not materialized");
        return records_[static_cast<std::size_t>(it - ids_.begin())].data();
    }

    void add_row(std::int32_t row) {
        std::vector<std::uint8_t> record(kRowBytes);
        for (std::int32_t byte = 0; byte < kHidden / 2; ++byte) {
            const std::uint32_t h = mix(static_cast<std::uint32_t>(row) * 7919U + byte);
            // Row 3 is all zero codes (positive and negative zero words): its norm is sqrt(eps).
            record[byte] = row == 3 ? static_cast<std::uint8_t>((h & 1U) ? 0x08 : 0x80)
                                    : static_cast<std::uint8_t>(h & 0xffU);
        }
        for (std::int32_t group = 0; group < kHidden / 16; ++group) {
            const std::uint32_t h = mix(static_cast<std::uint32_t>(row) * 104729U + group + 77U);
            std::uint8_t scale    = static_cast<std::uint8_t>(0x20 + h % 0x28); // 2^-4 .. 2^1
            if (row == 5) scale = static_cast<std::uint8_t>(h % 0x7f); // zero, subnormal, to 448
            if (group == 0 && row == 7) scale = 0x7e;                  // 448
            if (group == 1 && row == 7) scale = 0x01;                  // 2^-9
            if (group == 2 && row == 7) scale = 0x00;
            record[kHidden / 2 + group] = scale;
        }
        device_.copy_from_host(record.data(), record.size(),
                               static_cast<std::size_t>(row) * kRowBytes);
        std::memcpy(host_ + static_cast<std::size_t>(row) * kRowBytes, record.data(), kRowBytes);
        ids_.push_back(row);
        records_.push_back(std::move(record));
    }

    GuardedDeviceBuffer device_;
    std::uint8_t* host_ = nullptr;
    void* host_device_  = nullptr;
    std::vector<std::int32_t> ids_;
    std::vector<std::vector<std::uint8_t>> records_;
};

std::vector<std::int32_t> embedding_ids(const EmbeddingTable& table, std::int32_t columns,
                                        std::uint32_t phase) {
    std::vector<std::int32_t> ids(static_cast<std::size_t>(columns));
    const auto& rows = table.rows();
    for (std::int32_t c = 0; c < columns; ++c)
        ids[c] = rows[(mix(static_cast<std::uint32_t>(c) + phase * 1000003U)) % rows.size()];
    return ids;
}

constexpr float kEmbeddingScale = 0.0071718F;
constexpr float kEmbeddingEps   = 1.0e-5F;

int check_embedding(const char* label, const EmbeddingTable& table,
                    const std::vector<std::int32_t>& ids, bool normalize,
                    const std::vector<std::uint16_t>& got) {
    int failures = 0;
    double worst = 0.0;
    for (std::size_t c = 0; c < ids.size(); ++c) {
        const std::uint16_t* column = got.data() + c * kHidden;
        if (normalize) {
            const auto ideal = table.normalized(ids[c], kEmbeddingScale, kEmbeddingEps);
            for (std::int32_t d = 0; d < kHidden; ++d)
                worst = std::max(worst, bf16_ulps(bf16_to_f32(column[d]), ideal[d]));
        } else {
            const auto expected = table.unnormalized_bits(ids[c], kEmbeddingScale);
            if (!std::equal(expected.begin(), expected.end(), column)) {
                std::cerr << label << ": column " << c << " (row " << ids[c]
                          << ") differs from bf16(e2m1 * e4m3 * G)\n";
                ++failures;
            }
        }
    }
    if (normalize && !(worst <= 1.0)) {
        std::cerr << label << ": " << worst << " BF16 ulps from the FP64 normalized value\n";
        ++failures;
    }
    return failures;
}

int run_embedding_case(EmbeddingTable& table, bool host, bool normalize, std::int32_t columns,
                       bool replay, std::size_t output_offset = 0) {
    const std::string label = std::string("embedding ") + (host ? "host-mapped" : "device") +
                              (normalize ? " normalized" : " raw") +
                              " C=" + std::to_string(columns) + (replay ? " graph" : "") +
                              (output_offset ? " unaligned" : "");
    const std::size_t out_bytes = static_cast<std::size_t>(kHidden) * columns * 2;
    GuardedDeviceBuffer device_ids(static_cast<std::size_t>(columns) * 4);
    GuardedDeviceBuffer output(out_bytes + output_offset);
    Tensor ids_tensor(device_ids.data(), DType::I32, {columns});
    Tensor out(static_cast<std::uint8_t*>(output.data()) + output_offset, DType::BF16,
               {kHidden, columns});
    Tensor source = host ? table.host_table() : table.device_table();
    DeviceContext device;
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    const auto launch = [&] {
        ops::glimmer_embedding_nvfp4(ids_tensor, source, kEmbeddingScale, normalize, kEmbeddingEps,
                                     out, device.stream);
    };
    int failures = 0;
    for (std::uint32_t phase = 0; phase < (replay ? 2U : 1U); ++phase) {
        const auto ids = embedding_ids(table, columns, phase);
        device_ids.copy_from_host(ids.data(), ids.size() * 4);
        output.fill(0x7d);
        if (replay && phase == 0) {
            definition.capture(device.stream, launch);
            graph.instantiate(definition);
        }
        if (replay)
            graph.launch(device.stream);
        else
            launch();
        cuda_synchronize(device.stream);
        std::vector<std::uint16_t> got(static_cast<std::size_t>(kHidden) * columns);
        output.copy_to_host(got.data(), out_bytes, output_offset);
        failures += check_embedding(label.c_str(), table, ids, normalize, got);
        std::vector<std::int32_t> ids_after(ids.size());
        device_ids.copy_to_host(ids_after.data(), ids_after.size() * 4);
        failures += verify_exact(label.c_str(), ids_after, ids);
        failures += output.verify_guards(label.c_str()) + device_ids.verify_guards(label.c_str());
        if (output_offset) {
            std::vector<std::uint8_t> prefix(output_offset);
            output.copy_to_host(prefix.data(), prefix.size());
            failures +=
                verify_exact(label.c_str(), prefix, std::vector<std::uint8_t>(output_offset, 0x7d));
        }
    }
    return failures;
}

// The host-mapped table is the same bytes at another address: the same bits at every width.
int compare_placements(EmbeddingTable& table, std::int32_t columns) {
    const auto ids = embedding_ids(table, columns, 7U);
    DeviceBuffer device_ids(ids.size() * 4);
    device_ids.copy_from_host(ids.data(), ids.size() * 4);
    DeviceBuffer a(static_cast<std::size_t>(kHidden) * columns * 2);
    DeviceBuffer b(static_cast<std::size_t>(kHidden) * columns * 2);
    Tensor ids_tensor(device_ids.p, DType::I32, {columns});
    Tensor out_a(a.p, DType::BF16, {kHidden, columns}), out_b(b.p, DType::BF16, {kHidden, columns});
    ops::glimmer_embedding_nvfp4(ids_tensor, table.device_table(), kEmbeddingScale, true,
                                 kEmbeddingEps, out_a, nullptr);
    ops::glimmer_embedding_nvfp4(ids_tensor, table.host_table(), kEmbeddingScale, true,
                                 kEmbeddingEps, out_b, nullptr);
    cuda_synchronize();
    const auto got_a = from_device<std::uint16_t>(a, static_cast<std::size_t>(kHidden) * columns);
    const auto got_b = from_device<std::uint16_t>(b, static_cast<std::size_t>(kHidden) * columns);
    return verify_exact(("embedding host-mapped vs device C=" + std::to_string(columns)).c_str(),
                        got_b, got_a);
}

int embedding_rejections(EmbeddingTable& table) {
    DeviceBuffer ids_buffer(16 * 4), out_buffer(static_cast<std::size_t>(kHidden) * 16 * 2);
    Tensor ids(ids_buffer.p, DType::I32, {4});
    Tensor out(out_buffer.p, DType::BF16, {kHidden, 4});
    Tensor narrow(out_buffer.p, DType::BF16, {kHidden - 16, 4});
    Tensor wrong_ids(ids_buffer.p, DType::FP32, {4});
    Tensor table_tensor = table.device_table();
    Tensor short_row(table_tensor.data, DType::U8, {kRowBytes - 2, kVocab});
    int failures = 0;
    failures += expect_invalid_argument("embedding K", [&] {
        ops::glimmer_embedding_nvfp4(ids, table_tensor, 1.0F, true, 1e-5F, narrow, nullptr);
    });
    failures += expect_invalid_argument("embedding row", [&] {
        ops::glimmer_embedding_nvfp4(ids, short_row, 1.0F, true, 1e-5F, out, nullptr);
    });
    failures += expect_invalid_argument("embedding ids dtype", [&] {
        ops::glimmer_embedding_nvfp4(wrong_ids, table_tensor, 1.0F, true, 1e-5F, out, nullptr);
    });
    failures += expect_invalid_argument("embedding eps", [&] {
        ops::glimmer_embedding_nvfp4(ids, table_tensor, 1.0F, true, 0.0F, out, nullptr);
    });
    failures += expect_invalid_argument("embedding scale", [&] {
        ops::glimmer_embedding_nvfp4(ids, table_tensor, std::numeric_limits<float>::infinity(),
                                     false, 0.0F, out, nullptr);
    });
    Tensor aliased(ids_buffer.p, DType::BF16, {kHidden, 4});
    failures += expect_invalid_argument("embedding overlap", [&] {
        ops::glimmer_embedding_nvfp4(ids, table_tensor, 1.0F, false, 0.0F, aliased, nullptr);
    });
    return failures;
}

int test_embedding() {
    EmbeddingTable table;
    int failures = 0;
    for (const bool normalize : {true, false}) {
        for (const std::int32_t columns : {1, 2, 8, 16, 17, 64, 4096})
            failures += run_embedding_case(table, false, normalize, columns, false);
        for (const std::int32_t columns : {1, 16, 17, 4096})
            failures += run_embedding_case(table, true, normalize, columns, false);
        for (const std::int32_t columns : {1, 17})
            failures += run_embedding_case(table, false, normalize, columns, true);
        failures += run_embedding_case(table, true, normalize, 16, true);
        failures += run_embedding_case(table, false, normalize, 3, false, 2);
    }
    for (const std::int32_t columns : {1, 16, 4096}) failures += compare_placements(table, columns);
    failures += embedding_rejections(table);
    failures += table.verify_unchanged("embedding table");
    return failures;
}

// ---------------------------------------------------------------------------------------------
// Head

constexpr float kTargetMultiplier = 0.19611613513818404F;
constexpr float kTargetSoftcap    = 20.0F;
// Not a power of two, as a checkpoint's fl32(1 / weight_scale_2) is.
constexpr float kHeadDivisor = 1.7F;

// FP32 contraction over K = 6656 plus the FP32 tanh: the normwise allowance and the gross cap.
constexpr ReductionCriterion kHeadCappedF32{/*relative_l2=*/0x1p-18 + 0x1p-23,
                                            /*gross_absolute=*/0.0,
                                            /*gross_relative_to_max_reference=*/0x1p-16};
// One BF16 rounding of the FP32 result (the Linear A16 criterion).
constexpr ReductionCriterion kHeadRawBf16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

// A [rows, 6656] NVFP4 head with hashed codes and scales in block_scale_k16_m128x4; rows at and
// beyond `valid` carry nonzero bytes too, so -inf there cannot come from the weights.
class HeadWeight {
public:
    explicit HeadWeight(std::int32_t rows) : rows_(rows) {
        const std::size_t elements    = static_cast<std::size_t>(rows) * kHidden;
        code_bytes_                   = elements / 2;
        scale_offset_                 = (code_bytes_ + 255) / 256 * 256;
        const std::size_t scale_bytes = elements / 16;
        payload_.assign(scale_offset_ + scale_bytes + 4, 0);
        for (std::size_t byte = 0; byte < code_bytes_; ++byte)
            payload_[byte] = static_cast<std::uint8_t>(mix(static_cast<std::uint32_t>(byte)));
        for (std::int32_t row = 0; row < rows; ++row) {
            for (std::int32_t group = 0; group < kHidden / 16; ++group) {
                const std::uint32_t h =
                    mix(static_cast<std::uint32_t>(row) * 0x9e3779b9U + group * 31U + 5U);
                const std::uint8_t scale =
                    (h & 63U) == 0 ? 0x00 : static_cast<std::uint8_t>(0x28 + h % 0x18);
                payload_[scale_offset_ + scale_offset(row, group)] = scale;
            }
        }
        const std::uint32_t divisor = bits_of(kHeadDivisor);
        std::memcpy(payload_.data() + scale_offset_ + scale_bytes, &divisor, 4);
        device_ = DeviceBuffer(payload_.size());
        device_.copy_from_host(payload_.data(), payload_.size());
    }

    Weight weight() const {
        Weight w{};
        w.qtype       = QType::NVFP4;
        w.layout      = QuantLayout::BlockScaleK16M128x4;
        w.scale_dtype = DType::FP8_E4M3FN;
        w.group_size  = 16;
        w.group       = 16;
        w.ndim        = 2;
        w.shape[0] = w.padded_shape[0] = w.n = rows_;
        w.shape[1] = w.padded_shape[1] = w.k = kHidden;
        w.shape[2] = w.shape[3] = w.padded_shape[2] = w.padded_shape[3] = 1;
        w.payload                                                       = device_.p;
        w.payload_bytes                                                 = payload_.size();
        w.qdata                                                         = device_.p;
        w.scales               = static_cast<std::uint8_t*>(device_.p) + scale_offset_;
        w.weight_scale_divisor = kHeadDivisor;
        w.input_scale_divisor  = 1.0F;
        return w;
    }

    std::int32_t rows() const { return rows_; }

    // W[row, k] = e2m1 * e4m3 / d_w, decoded from the stored bytes.
    double value(std::int32_t row, std::int32_t k) const {
        const std::uint8_t pair = payload_[static_cast<std::size_t>(row) * (kHidden / 2) +
                                           static_cast<std::size_t>(k / 2)];
        const int code          = (k & 1) ? (pair >> 4) : (pair & 15);
        return kE2m1[code] * e4m3(payload_[scale_offset_ + scale_offset(row, k / 16)]) /
               static_cast<double>(float_from_bits(bits_of(kHeadDivisor)));
    }

private:
    static std::size_t scale_offset(std::int32_t row, std::int32_t group) {
        const std::size_t tile   = static_cast<std::size_t>(row / 128) * (kHidden / 64) + group / 4;
        const std::int32_t inner = row % 128;
        return tile * 512 + static_cast<std::size_t>(inner % 32) * 16 +
               static_cast<std::size_t>(inner / 32) * 4 + static_cast<std::size_t>(group % 4);
    }

    std::int32_t rows_;
    std::size_t code_bytes_   = 0;
    std::size_t scale_offset_ = 0;
    std::vector<std::uint8_t> payload_;
    DeviceBuffer device_;
};

// Magnitudes over twelve binades: the FP32 contraction is then inexact, so a change of summation
// order changes output bits (values of one binade sum exactly in many orders).
std::vector<std::uint16_t> head_activation(std::int32_t columns, std::uint32_t seed) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kHidden) * columns);
    for (std::size_t i = 0; i < x.size(); ++i) {
        const std::uint32_t h = mix(static_cast<std::uint32_t>(i) * 2654435761U + seed);
        const int exponent    = static_cast<int>((h >> 8) % 12U) - 10;
        const float magnitude =
            std::ldexp(1.0F + static_cast<float>((h >> 16) & 127U) / 128.0F, exponent);
        x[i] = f32_to_bf16((h & 1U) ? -magnitude : magnitude);
    }
    return x;
}

struct HeadCase {
    std::int32_t rows;
    std::int32_t valid;
    ops::GlimmerHeadParams params;
};

ops::GlimmerHeadParams capped(std::int32_t valid) {
    return {kTargetMultiplier, kTargetSoftcap, valid, ops::GlimmerHeadEpilogue::CappedF32};
}

ops::GlimmerHeadParams raw(std::int32_t valid) {
    return {1.0F, 0.0F, valid, ops::GlimmerHeadEpilogue::RawBf16};
}

std::string head_label(const HeadCase& c, std::int32_t columns) {
    const bool f32 = c.params.epilogue == ops::GlimmerHeadEpilogue::CappedF32;
    return std::string("head [") + std::to_string(c.rows) + ",6656] valid " +
           std::to_string(c.valid) +
           (f32 ? (c.params.softcap > 0 ? " CappedF32" : " F32") : " RawBf16") +
           " C=" + std::to_string(columns);
}

// Runs the head over `x` and returns every output value as FP64 (BF16 or FP32 decoded).
class HeadRunner {
public:
    HeadRunner(const HeadWeight& weight, std::int32_t max_columns)
        : weight_(weight), device_(0), w_(weight.weight()),
          x_(static_cast<std::size_t>(kHidden) * max_columns * 2),
          out_(static_cast<std::size_t>(weight.rows()) * max_columns * 4), workspace_(256) {}

    std::vector<std::uint32_t> run(const ops::GlimmerHeadParams& params,
                                   const std::vector<std::uint16_t>& x, std::int32_t columns,
                                   bool replay = false) {
        x_.copy_from_host(x.data(), x.size() * 2);
        const bool f32 = params.epilogue == ops::GlimmerHeadEpilogue::CappedF32;
        Tensor tx(x_.data(), DType::BF16, {kHidden, columns});
        Tensor out(out_.data(), f32 ? DType::FP32 : DType::BF16, {weight_.rows(), columns});
        out_.fill(0x7d);
        const auto launch = [&] {
            ops::glimmer_head(tx, w_, params, workspace_, out, device_.stream);
        };
        if (replay) {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable graph;
            definition.capture(device_.stream, launch);
            graph.instantiate(definition);
            graph.launch(device_.stream);
        } else {
            launch();
        }
        cuda_synchronize(device_.stream);
        const std::size_t count = static_cast<std::size_t>(weight_.rows()) * columns;
        std::vector<std::uint32_t> words(count);
        if (f32) {
            out_.copy_to_host(words.data(), count * 4);
        } else {
            std::vector<std::uint16_t> half(count);
            out_.copy_to_host(half.data(), count * 2);
            for (std::size_t i = 0; i < count; ++i) words[i] = half[i];
        }
        guards_ += out_.verify_guards("head output") + x_.verify_guards("head input");
        std::vector<std::uint16_t> x_after(x.size());
        x_.copy_to_host(x_after.data(), x_after.size() * 2);
        guards_ += verify_exact("head input preserved", x_after, x);
        return words;
    }

    int guard_failures() const { return guards_; }

private:
    const HeadWeight& weight_;
    DeviceContext device_;
    Weight w_;
    GuardedDeviceBuffer x_;
    GuardedDeviceBuffer out_;
    WorkspaceArena workspace_;
    int guards_ = 0;
};

double decode_word(std::uint32_t word, bool f32) {
    return f32 ? static_cast<double>(float_from_bits(word))
               : static_cast<double>(bf16_to_f32(static_cast<std::uint16_t>(word)));
}

std::vector<std::int32_t> sampled_rows(std::int32_t valid) {
    std::vector<std::int32_t> rows{0, 1, 31, 32, 127, 128, 129, valid - 129, valid - 2, valid - 1};
    for (std::int32_t i = 0; i < 86; ++i)
        rows.push_back(static_cast<std::int32_t>(mix(static_cast<std::uint32_t>(i) + 99U) % valid));
    return rows;
}

int check_head(const HeadCase& c, const HeadWeight& weight, const std::vector<std::uint16_t>& x,
               std::int32_t columns, const std::vector<std::uint32_t>& got) {
    const std::string label       = head_label(c, columns);
    const bool f32                = c.params.epilogue == ops::GlimmerHeadEpilogue::CappedF32;
    const std::uint32_t minus_inf = f32 ? 0xff800000U : 0xff80U;
    int failures                  = 0;
    for (std::int32_t col = 0; col < columns; ++col) {
        for (std::int32_t row = 0; row < weight.rows(); ++row) {
            const std::uint32_t word =
                got[static_cast<std::size_t>(col) * weight.rows() + static_cast<std::size_t>(row)];
            const bool ok =
                row >= c.valid ? word == minus_inf : std::isfinite(decode_word(word, f32));
            if (!ok) {
                std::cerr << label << ": row " << row << " column " << col
                          << (row >= c.valid ? " is not -inf" : " is not finite") << '\n';
                return failures + 1;
            }
        }
    }
    std::vector<double> actual, reference;
    const double multiplier = static_cast<double>(c.params.multiplier);
    const double softcap    = static_cast<double>(c.params.softcap);
    for (const std::int32_t row : sampled_rows(c.valid)) {
        std::vector<double> w(kHidden);
        for (std::int32_t k = 0; k < kHidden; ++k) w[k] = weight.value(row, k);
        for (std::int32_t col = 0; col < columns; ++col) {
            double a = 0.0;
            for (std::int32_t k = 0; k < kHidden; ++k)
                a += w[k] * static_cast<double>(
                                bf16_to_f32(x[static_cast<std::size_t>(col) * kHidden + k]));
            const double scaled = a * multiplier;
            reference.push_back(softcap > 0.0 ? softcap * std::tanh(scaled / softcap) : scaled);
            actual.push_back(decode_word(
                got[static_cast<std::size_t>(col) * weight.rows() + static_cast<std::size_t>(row)],
                f32));
        }
    }
    failures += verify_reduction(label, actual, reference, f32 ? kHeadCappedF32 : kHeadRawBf16);
    return failures;
}

int head_rejections(const HeadWeight& weight) {
    DeviceBuffer x_buffer(static_cast<std::size_t>(kHidden) * 4 * 2);
    DeviceBuffer out_buffer(static_cast<std::size_t>(weight.rows()) * 4 * 4);
    WorkspaceArena workspace(256);
    const Weight w = weight.weight();
    Tensor x(x_buffer.p, DType::BF16, {kHidden, 4});
    Tensor f32(out_buffer.p, DType::FP32, {weight.rows(), 4});
    Tensor bf16(out_buffer.p, DType::BF16, {weight.rows(), 4});
    int failures = 0;
    failures += expect_invalid_argument("head RawBf16 softcap", [&] {
        ops::glimmer_head(x, w, {1.0F, 20.0F, weight.rows(), ops::GlimmerHeadEpilogue::RawBf16},
                          workspace, bf16, nullptr);
    });
    failures += expect_invalid_argument("head output dtype", [&] {
        ops::glimmer_head(x, w, capped(weight.rows()), workspace, bf16, nullptr);
    });
    failures += expect_invalid_argument("head valid rows", [&] {
        ops::glimmer_head(x, w, capped(weight.rows() + 1), workspace, f32, nullptr);
    });
    failures += expect_invalid_argument("head valid rows zero", [&] {
        ops::glimmer_head(x, w, capped(0), workspace, f32, nullptr);
    });
    failures += expect_invalid_argument("head softcap", [&] {
        ops::glimmer_head(x, w, {1.0F, -1.0F, weight.rows(), ops::GlimmerHeadEpilogue::CappedF32},
                          workspace, f32, nullptr);
    });
    Weight narrow = w;
    narrow.n = narrow.shape[0] = narrow.padded_shape[0] = 128;
    Tensor narrow_out(out_buffer.p, DType::FP32, {128, 4});
    failures += expect_invalid_argument("head rows", [&] {
        ops::glimmer_head(x, narrow, capped(128), workspace, narrow_out, nullptr);
    });
    failures += expect_invalid_argument(
        "head workspace rows", [&] { (void)ops::glimmer_head_workspace_bytes(128, 1, 1); });
    failures += expect_invalid_argument("head workspace interval", [&] {
        (void)ops::glimmer_head_workspace_bytes(weight.rows(), 2, 1);
    });
    return failures;
}

std::vector<HeadCase> head_cases(std::int32_t rows) {
    // Rank 1 of two holds 100928 real rows; one device holds 202048.
    const std::int32_t valid = rows == 101120 ? 100928 : 202048;
    return {{rows, valid, capped(valid)},
            {rows, valid, raw(valid)},
            {rows, rows, capped(rows)},
            {rows, valid, {kTargetMultiplier, 0.0F, valid, ops::GlimmerHeadEpilogue::CappedF32}}};
}

int test_head() {
    int failures = 0;
    for (const std::int32_t rows : {101120, 202240}) {
        const HeadWeight weight(rows);
        HeadRunner runner(weight, 300);
        const auto cases = head_cases(rows);
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const auto& c = cases[i];
            const std::vector<std::int32_t> widths =
                i == 0 ? std::vector<std::int32_t>{1, 2, 8, 15, 16, 17, 64, 65, 300}
                       : std::vector<std::int32_t>{1, 16, 17, 64};
            for (const std::int32_t columns : widths) {
                const auto x =
                    head_activation(columns, static_cast<std::uint32_t>(columns) * 3U + 1U);
                failures += check_head(c, weight, x, columns, runner.run(c.params, x, columns));
            }
            for (const std::int32_t columns : {1, 16, 17}) {
                const auto x     = head_activation(columns, 4242U);
                const auto eager = runner.run(c.params, x, columns);
                if (runner.run(c.params, x, columns, true) != eager) {
                    std::cerr << head_label(c, columns) << ": graph replay bits differ\n";
                    ++failures;
                }
            }
        }
        failures += head_rejections(weight);
        if (ops::glimmer_head_workspace_bytes(rows, 1, 4096) != 0) {
            std::cerr << "head workspace: expected no scratch\n";
            ++failures;
        }
        failures += runner.guard_failures();
    }
    return failures;
}

// Column c of a call over C <= 16 columns has the bits of column c computed alone.
int test_columns() {
    int failures = 0;
    for (const std::int32_t rows : {101120, 202240}) {
        const HeadWeight weight(rows);
        HeadRunner runner(weight, 16);
        const std::int32_t valid = rows == 101120 ? 100928 : 202048;
        for (const HeadCase& c :
             {HeadCase{rows, valid, capped(valid)}, HeadCase{rows, valid, raw(valid)}}) {
            const auto x = head_activation(16, 777U);
            std::vector<std::vector<std::uint32_t>> alone;
            for (std::int32_t col = 0; col < 16; ++col) {
                const std::vector<std::uint16_t> column(
                    x.begin() + static_cast<std::ptrdiff_t>(col) * kHidden,
                    x.begin() + static_cast<std::ptrdiff_t>(col + 1) * kHidden);
                alone.push_back(runner.run(c.params, column, 1));
            }
            for (std::int32_t columns = 2; columns <= 16; ++columns) {
                const std::vector<std::uint16_t> prefix(
                    x.begin(), x.begin() + static_cast<std::ptrdiff_t>(columns) * kHidden);
                const auto got = runner.run(c.params, prefix, columns);
                for (std::int32_t col = 0; col < columns; ++col) {
                    if (!std::equal(alone[col].begin(), alone[col].end(),
                                    got.begin() + static_cast<std::ptrdiff_t>(col) * rows)) {
                        std::cerr << head_label(c, columns) << ": column " << col
                                  << " differs from the same column alone\n";
                        ++failures;
                        break;
                    }
                }
            }
        }
        failures += runner.guard_failures();
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------
// Screen

constexpr std::int32_t kTop = 16;

// Column c leans on kTop + 8 real rows, the first kTop clearly the most, and most of all on a
// padded one, over noise of norm 47. With `strength` 400 the rows are most of the state.
std::vector<std::uint16_t> screen_states(const HeadWeight& weight, std::int32_t valid,
                                         std::int32_t columns, double strength = 400.0) {
    std::vector<std::uint16_t> x(static_cast<std::size_t>(kHidden) * columns);
    for (std::int32_t col = 0; col < columns; ++col) {
        std::vector<double> state(kHidden);
        const auto seed = static_cast<std::uint32_t>(col) * 97U;
        for (std::int32_t k = 0; k < kHidden; ++k)
            state[k] =
                1e-3 *
                (static_cast<double>(mix(static_cast<std::uint32_t>(k) + seed) % 2001) - 1000);
        const auto lean = [&](std::int32_t row, double weight_of_row) {
            std::vector<double> w(kHidden);
            double norm = 0.0;
            for (std::int32_t k = 0; k < kHidden; ++k) {
                w[k] = weight.value(row, k);
                norm += w[k] * w[k];
            }
            for (std::int32_t k = 0; k < kHidden; ++k)
                state[k] += strength * weight_of_row * w[k] / std::sqrt(norm);
        };
        for (std::int32_t j = 0; j < kTop + 8; ++j)
            lean(static_cast<std::int32_t>(mix(static_cast<std::uint32_t>(j) + seed + 7U) % valid),
                 j < kTop ? 1.0 - 0.02 * j : 0.3);
        lean(valid + 1 + col, 1.5);
        for (std::int32_t k = 0; k < kHidden; ++k)
            x[static_cast<std::size_t>(col) * kHidden + k] =
                f32_to_bf16(static_cast<float>(state[k]));
    }
    return x;
}

// A rank's screen; run() returns the pairs, (value, id) of the 16 best rows by column and slot.
class ScreenRunner {
public:
    ScreenRunner(const HeadWeight& weight, std::int32_t valid, std::int32_t slot,
                 std::int32_t slots)
        : slot_(slot), slots_(slots), first_(slot * weight.rows()),
          storage_(ops::glimmer_head_screen_bytes(weight.rows())),
          screen_(ops::glimmer_head_screen_build(weight.weight(), valid, storage_.data())),
          x_(static_cast<std::size_t>(kHidden) * 16 * 2),
          pairs_(static_cast<std::size_t>(2 * kTop * 16 * slots) * 4),
          workspace_(ops::glimmer_head_screen_workspace_bytes(weight.rows(), 16) + 256) {}

    std::vector<float> run(const std::vector<std::uint16_t>& x, std::int32_t columns,
                           bool replay = false) {
        x_.copy_from_host(x.data(), static_cast<std::size_t>(kHidden) * columns * 2);
        pairs_.fill(0x7d);
        const Tensor states(x_.data(), DType::BF16, {kHidden, columns});
        Tensor pairs(pairs_.data(), DType::FP32, {2, kTop, columns, slots_});
        const auto launch = [&] {
            const auto scope = workspace_.scope();
            ops::glimmer_head_screen_top16(screen_, states, first_, slot_, pairs, workspace_,
                                           device_.stream);
        };
        if (replay) {
            DecodeGraphDefinition definition;
            DecodeGraphExecutable graph;
            definition.capture(device_.stream, launch);
            graph.instantiate(definition);
            graph.launch(device_.stream);
        } else {
            launch();
        }
        cuda_synchronize(device_.stream);
        std::vector<float> out(static_cast<std::size_t>(2 * kTop * columns * slots_));
        pairs_.copy_to_host(out.data(), out.size() * 4);
        guards_ += storage_.verify_guards("screen storage") + x_.verify_guards("screen input") +
                   pairs_.verify_guards("screen pairs");
        return out;
    }

    // The pairs of one column in this rank's slot.
    std::vector<float> column(const std::vector<float>& pairs, std::int32_t columns,
                              std::int32_t col) const {
        const auto at =
            pairs.begin() + static_cast<std::ptrdiff_t>(slot_ * columns + col) * 2 * kTop;
        return {at, at + 2 * kTop};
    }

    std::int32_t first() const { return first_; }

    int guard_failures() const { return guards_; }

private:
    std::int32_t slot_, slots_, first_;
    DeviceContext device_{0};
    GuardedDeviceBuffer storage_;
    ops::GlimmerHeadScreen screen_;
    GuardedDeviceBuffer x_;
    GuardedDeviceBuffer pairs_;
    WorkspaceArena workspace_;
    int guards_ = 0;
};

// The 16 best rows of one column of the whole head, best first, ties to the lower row.
std::vector<std::pair<std::uint16_t, std::int32_t>>
best_rows(const std::vector<std::uint32_t>& logits, std::int32_t rows, std::int32_t col) {
    std::vector<std::pair<std::uint16_t, std::int32_t>> all;
    for (std::int32_t row = 0; row < rows; ++row)
        all.emplace_back(
            static_cast<std::uint16_t>(logits[static_cast<std::size_t>(col) * rows + row]), row);
    std::partial_sort(all.begin(), all.begin() + kTop, all.end(), [](const auto& a, const auto& b) {
        const float x = bf16_to_f32(a.first), y = bf16_to_f32(b.first);
        return x > y || (x == y && a.second < b.second);
    });
    all.resize(kTop);
    return all;
}

// How many of the rows `want` are among the ones the screen gives.
std::int32_t rows_found(const std::vector<float>& got, std::int32_t first,
                        const std::vector<std::pair<std::uint16_t, std::int32_t>>& want) {
    std::int32_t found = 0;
    for (std::int32_t i = 0; i < kTop; ++i) {
        const auto row = static_cast<std::int32_t>(got[2 * i + 1]) - first;
        found += std::any_of(want.begin(), want.end(),
                             [&](const auto& entry) { return entry.second == row; });
    }
    return found;
}

// The same rows with the same logits, up to one BF16 ulp (another summation order), in order.
bool same_rows(const std::vector<float>& got, std::int32_t first,
               const std::vector<std::pair<std::uint16_t, std::int32_t>>& want) {
    for (std::int32_t i = 0; i < kTop; ++i) {
        const float value = got[2 * i];
        const auto row    = static_cast<std::int32_t>(got[2 * i + 1]) - first;
        const auto found  = std::find_if(want.begin(), want.end(),
                                         [&](const auto& entry) { return entry.second == row; });
        if (found == want.end() || std::abs(int(f32_to_bf16(value)) - int(found->first)) > 1) {
            return false;
        }
        if (i > 0 && (value > got[2 * i - 2] ||
                      (value == got[2 * i - 2] && got[2 * i + 1] <= got[2 * i - 1]))) {
            return false;
        }
    }
    return true;
}

int test_screen() {
    int failures      = 0;
    const auto expect = [&](bool good, std::int32_t rows, const std::string& what) {
        if (!good) {
            std::cerr << "screen [" << rows << ",6656]: " << what << '\n';
            ++failures;
        }
    };
    for (const std::int32_t rows : {101120, 202240}) {
        const HeadWeight weight(rows);
        const std::int32_t valid = rows == 101120 ? 100928 : 202048;
        const std::int32_t slots = rows == 101120 ? 2 : 1; // rank 1 of two, or the only one
        HeadRunner head(weight, 16);
        ScreenRunner screen(weight, valid, slots - 1, slots);

        const auto x      = screen_states(weight, valid, 16);
        const auto logits = head.run(raw(valid), x, 16);
        const auto pairs  = screen.run(x, 16);
        for (std::int32_t col = 0; col < 16; ++col) {
            expect(same_rows(screen.column(pairs, 16, col), screen.first(),
                             best_rows(logits, rows, col)),
                   rows, "column " + std::to_string(col) + " has not the head's 16 best rows");
        }
        // The best rows at 0.10 to 0.15 of the state's norm, where a cut at 0.055 and an error of
        // 0.014 (these weights' screen) leave out one in a hundred or fewer.
        const auto faint        = screen_states(weight, valid, 16, 7.4);
        const auto faint_logits = head.run(raw(valid), faint, 16);
        const auto faint_pairs  = screen.run(faint, 16);
        std::int32_t found      = 0;
        for (std::int32_t col = 0; col < 16; ++col) {
            found += rows_found(screen.column(faint_pairs, 16, col), screen.first(),
                                best_rows(faint_logits, rows, col));
        }
        std::cout << "screen [" << rows << ",6656]: " << found << " of " << 16 * kTop
                  << " faint rows found\n";
        expect(found >= 16 * kTop * 97 / 100, rows, "too few of the head's faint best rows");
        if (slots == 2) {
            expect(std::all_of(pairs.begin(), pairs.begin() + 2 * kTop * 16,
                               [](float v) { return bits_of(v) == 0; }),
                   rows, "the other rank's slot is not zero");
        }
        expect(screen.run(x, 16, true) == pairs, rows, "graph replay bits differ");
        for (const std::int32_t columns : {1, 7, 8, 9, 15}) {
            const auto narrow = screen.run(x, columns);
            for (std::int32_t col = 0; col < columns; ++col) {
                expect(screen.column(narrow, columns, col) == screen.column(pairs, 16, col), rows,
                       "column " + std::to_string(col) + " of " + std::to_string(columns) +
                           " differs from the same column of 16");
            }
        }

        // Every logit equal: the first rows. No finite logit: rows of the head all the same.
        const std::vector<std::uint16_t> zeros(static_cast<std::size_t>(kHidden), 0);
        const auto first_rows = screen.column(screen.run(zeros, 1), 1, 0);
        for (std::int32_t i = 0; i < kTop; ++i) {
            expect(first_rows[2 * i] == 0.0F &&
                       first_rows[2 * i + 1] == static_cast<float>(screen.first() + i),
                   rows, "a state of zeros does not give the first rows");
        }
        for (const std::uint16_t word : {std::uint16_t(0x7fc0), std::uint16_t(0x7f80)}) {
            const std::vector<std::uint16_t> broken(static_cast<std::size_t>(kHidden), word);
            const auto any = screen.column(screen.run(broken, 1), 1, 0);
            for (std::int32_t i = 0; i < kTop; ++i) {
                expect(any[2 * i + 1] >= static_cast<float>(screen.first()) &&
                           any[2 * i + 1] < static_cast<float>(screen.first() + valid),
                       rows, "a state without finite logits gives no row of the head");
            }
        }
        failures += head.guard_failures() + screen.guard_failures();
    }

    failures +=
        expect_invalid_argument("screen rows", [&] { (void)ops::glimmer_head_screen_bytes(128); });
    failures += expect_invalid_argument(
        "screen columns", [&] { (void)ops::glimmer_head_screen_workspace_bytes(101120, 17); });
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const std::string only = argc > 1 ? argv[1] : "";
    if (!only.empty() && only != "embedding" && only != "head" && only != "columns" &&
        only != "screen") {
        std::cerr << "usage: ninfer_glimmer_head_test [embedding|head|columns|screen]\n";
        return 2;
    }
    int failures = 0;
    try {
        if (only.empty() || only == "embedding") failures += test_embedding();
        if (only.empty() || only == "head") failures += test_head();
        if (only.empty() || only == "columns") failures += test_columns();
        if (only.empty() || only == "screen") failures += test_screen();
    } catch (const std::exception& error) {
        std::cerr << "glimmer head test exception: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " glimmer embedding and head\n";
    return failures == 0 ? 0 : 1;
}
