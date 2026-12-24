#include "ninfer/ops/softmax_attention.h"

#include "ops/op_tester.h"
#include "ops/softmax_attention/oracle.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kHeads = 16;

// The registered head dimensions and scales.
struct Profile {
    int dim;
    float scale;
};

constexpr Profile kD72{72, 0.11785113019775792073F};
constexpr Profile kD64{64, 0.125F};
constexpr Profile kD96{96, 0.10206207261596575409F};
constexpr Profile kD128{128, 0.08838834764831844055F};

constexpr ReductionCriterion kPackedAttentionBf16Criterion{
    .relative_l2                     = 2.5e-3,
    .gross_absolute                  = 1e-3,
    .gross_relative_to_max_reference = 2.8e-3,
};

std::size_t index_of(int dim, int token, int head, int d) {
    return (static_cast<std::size_t>(token) * kHeads + static_cast<std::size_t>(head)) * dim +
           static_cast<std::size_t>(d);
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) bits[i] = f32_to_bf16(values[i]);
    return bits;
}

// Rows of `rows` (all rows when empty), every head and feature, in that order.
std::vector<double> packed_attention_oracle(int dim, const std::vector<float>& q,
                                            const std::vector<float>& k,
                                            const std::vector<float>& v,
                                            const std::vector<int>& cu_seqlens,
                                            const std::vector<int>& rows) {
    const ops::AttentionHeadGeometry geometry{dim, kHeads, kHeads};
    const double scale = 1.0 / std::sqrt(static_cast<double>(dim));
    std::vector<double> out;
    for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
        const int begin = cu_seqlens[segment];
        const int end   = cu_seqlens[segment + 1];
        for (int row = begin; row < end; ++row) {
            if (!rows.empty() && std::find(rows.begin(), rows.end(), row) == rows.end()) continue;
            const std::size_t first = out.size();
            out.resize(first + static_cast<std::size_t>(kHeads) * dim);
            naive_dense_softmax_attention(
                geometry, 1, end - begin, scale,
                [&](int d, int head, int) {
                    return static_cast<double>(q[index_of(dim, row, head, d)]);
                },
                [&](int d, int head, int token) {
                    return static_cast<double>(k[index_of(dim, begin + token, head, d)]);
                },
                [&](int d, int head, int token) {
                    return static_cast<double>(v[index_of(dim, begin + token, head, d)]);
                },
                [](int, int) { return true; },
                [&](int d, int head, int, double value) {
                    out[first + static_cast<std::size_t>(head) * dim + d] = value;
                });
        }
    }
    return out;
}

enum class StorageProfile {
    Contiguous,
    InterleavedQkv,
};

enum class InputProfile {
    Random,
    SegmentIsolation,
};

const char* storage_name(StorageProfile profile) {
    return profile == StorageProfile::Contiguous ? "contiguous" : "interleaved-qkv";
}

// `rows` (sorted) samples the compared query rows of long segments; empty compares every row.
int run_case(const Profile& profile, const std::vector<int>& cu_seqlens, std::uint32_t seed,
             StorageProfile storage_profile, InputProfile input_profile = InputProfile::Random,
             const std::vector<int>& rows = {}) {
    const int dim                 = profile.dim;
    const int tokens              = cu_seqlens.back();
    const std::size_t token_plane = static_cast<std::size_t>(kHeads) * dim;
    const std::size_t value_count = static_cast<std::size_t>(tokens) * token_plane;
    std::vector<float> q(value_count);
    std::vector<float> k(value_count);
    std::vector<float> v(value_count);
    fill_uniform(q, seed, -1.0f, 1.0f);
    fill_uniform(k, seed + 1, -1.0f, 1.0f);
    fill_uniform(v, seed + 2, -2.0f, 2.0f);
    if (input_profile == InputProfile::SegmentIsolation) {
        std::fill(q.begin(), q.end(), 0.0f);
        std::fill(k.begin(), k.end(), 0.0f);
        for (std::size_t segment = 0; segment + 1 < cu_seqlens.size(); ++segment) {
            const float segment_value = (segment & 1u) == 0 ? 4.0f : -3.0f;
            for (int token = cu_seqlens[segment]; token < cu_seqlens[segment + 1]; ++token) {
                std::fill_n(v.data() + static_cast<std::size_t>(token) * token_plane, token_plane,
                            segment_value);
            }
        }
    }
    round_to_bf16(q);
    round_to_bf16(k);
    round_to_bf16(v);

    const std::vector<double> reference = packed_attention_oracle(dim, q, k, v, cu_seqlens, rows);

    const auto q_expected = bf16_bits(q);
    const auto k_expected = bf16_bits(k);
    const auto v_expected = bf16_bits(v);

    DeviceBuffer q_storage;
    DeviceBuffer k_storage;
    DeviceBuffer v_storage;
    DeviceBuffer interleaved_storage;
    Tensor q_tensor;
    Tensor k_tensor;
    Tensor v_tensor;
    std::vector<std::uint16_t> interleaved_expected;

    if (storage_profile == StorageProfile::Contiguous) {
        q_storage = to_device(q_expected);
        k_storage = to_device(k_expected);
        v_storage = to_device(v_expected);
        q_tensor  = Tensor(q_storage.p, DType::BF16, {dim, kHeads, tokens});
        k_tensor  = Tensor(k_storage.p, DType::BF16, {dim, kHeads, tokens});
        v_tensor  = Tensor(v_storage.p, DType::BF16, {dim, kHeads, tokens});
    } else {
        interleaved_expected.resize(value_count * 3);
        for (int token = 0; token < tokens; ++token) {
            const std::size_t source = static_cast<std::size_t>(token) * token_plane;
            const std::size_t target = static_cast<std::size_t>(token) * token_plane * 3;
            std::copy_n(q_expected.data() + source, token_plane,
                        interleaved_expected.data() + target);
            std::copy_n(k_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane);
            std::copy_n(v_expected.data() + source, token_plane,
                        interleaved_expected.data() + target + token_plane * 2);
        }
        interleaved_storage = to_device(interleaved_expected);
        q_tensor            = Tensor(interleaved_storage.p, DType::BF16, {dim, kHeads, tokens});
        q_tensor.nb[2]      = static_cast<std::int64_t>(token_plane * 3 * sizeof(std::uint16_t));
        k_tensor            = q_tensor;
        v_tensor            = q_tensor;
        k_tensor.data =
            static_cast<std::uint8_t*>(interleaved_storage.p) + token_plane * sizeof(std::uint16_t);
        v_tensor.data = static_cast<std::uint8_t*>(interleaved_storage.p) +
                        token_plane * 2 * sizeof(std::uint16_t);
    }

    GuardedDeviceBuffer d_out(value_count * sizeof(std::uint16_t));
    d_out.fill(0x7f);
    Tensor out_tensor(d_out.data(), DType::BF16, {dim, kHeads, tokens});

    const int segment_length = cu_seqlens[1] - cu_seqlens[0];
    for (std::size_t segment = 1; segment + 1 < cu_seqlens.size(); ++segment) {
        if (cu_seqlens[segment + 1] - cu_seqlens[segment] != segment_length) {
            throw std::logic_error("case requires equal segments");
        }
    }
    ops::packed_softmax_attention(q_tensor, k_tensor, v_tensor, {dim, kHeads, kHeads},
                                  profile.scale, segment_length, out_tensor, nullptr);
    cuda_synchronize();

    std::vector<double> got = from_device_bf16(d_out.data(), value_count);
    if (!rows.empty()) {
        std::vector<double> sampled;
        for (const int row : rows) {
            const auto first = got.begin() + static_cast<std::ptrdiff_t>(row * token_plane);
            sampled.insert(sampled.end(), first, first + static_cast<std::ptrdiff_t>(token_plane));
        }
        got = std::move(sampled);
    }
    const std::string label =
        "packed_softmax_attention D=" + std::to_string(dim) + " T=" + std::to_string(tokens) +
        " S=" + std::to_string(cu_seqlens.size() - 1) + " " + storage_name(storage_profile);
    const std::string qualified_label =
        input_profile == InputProfile::SegmentIsolation ? label + " segment-isolation" : label;
    int failures =
        verify_reduction(qualified_label.c_str(), got, reference, kPackedAttentionBf16Criterion);
    failures += d_out.verify_guards((qualified_label + " output guards").c_str());
    if (storage_profile == StorageProfile::Contiguous) {
        failures += verify_exact((qualified_label + " q unchanged").c_str(),
                                 from_device<std::uint16_t>(q_storage, value_count), q_expected);
        failures += verify_exact((qualified_label + " k unchanged").c_str(),
                                 from_device<std::uint16_t>(k_storage, value_count), k_expected);
        failures += verify_exact((qualified_label + " v unchanged").c_str(),
                                 from_device<std::uint16_t>(v_storage, value_count), v_expected);
    } else {
        failures += verify_exact(
            (qualified_label + " qkv storage unchanged").c_str(),
            from_device<std::uint16_t>(interleaved_storage, interleaved_expected.size()),
            interleaved_expected);
    }
    return failures;
}

} // namespace

int run_softmax_attention_packed_tests() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }

    int failures = 0;
    failures += run_case(kD72, {0, 4}, 11u, StorageProfile::Contiguous);
    failures += run_case(kD72, {0, 5, 10}, 7u, StorageProfile::InterleavedQkv,
                         InputProfile::SegmentIsolation);
    failures += run_case(kD72, {0, 65, 130, 195}, 31u, StorageProfile::InterleavedQkv);
    failures += run_case(kD72, {0, 68, 136}, 101u, StorageProfile::InterleavedQkv);
    failures += run_case(kD72, {0, 256}, 2026u, StorageProfile::InterleavedQkv);

    // D=64 at the Vision segment lengths 1 + 4*tiles: several segments per launch for the short
    // ones, sampled query rows (tile edges, ends and a stride) for the long ones.
    failures += run_case(kD64, {0, 5, 10, 15, 20}, 41u, StorageProfile::InterleavedQkv);
    failures +=
        run_case(kD64, {0, 5, 10}, 43u, StorageProfile::Contiguous, InputProfile::SegmentIsolation);
    failures += run_case(kD64, {0, 145, 290, 435}, 47u, StorageProfile::InterleavedQkv);
    for (const int length : {2593, 16385}) {
        std::vector<int> rows{0,  1,  15,          16,          31,         32,        63,
                              64, 65, length - 65, length - 64, length - 2, length - 1};
        for (int row = 97; row < length; row += length / 24) rows.push_back(row);
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        failures += run_case(kD64, {0, length}, 53u + static_cast<std::uint32_t>(length),
                             StorageProfile::InterleavedQkv, InputProfile::Random, rows);
    }

    // D=128 (Mistral 5 Pixtral tower, one image per segment of rows*cols patches): short segments,
    // segment isolation, and sampled rows of a mid-size and the 1540x1540 (110x110) image.
    failures += run_case(kD128, {0, 4}, 61u, StorageProfile::Contiguous);
    failures += run_case(kD128, {0, 8, 16, 24}, 67u, StorageProfile::InterleavedQkv,
                         InputProfile::SegmentIsolation);
    failures += run_case(kD128, {0, 198, 396}, 71u, StorageProfile::InterleavedQkv);
    for (const int length : {1584, 12100}) {
        std::vector<int> rows{0,  1,  15,          16,          31,         32,        63,
                              64, 65, length - 65, length - 64, length - 2, length - 1};
        for (int row = 97; row < length; row += length / 24) rows.push_back(row);
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        failures += run_case(kD128, {0, length}, 73u + static_cast<std::uint32_t>(length),
                             StorageProfile::InterleavedQkv, InputProfile::Random, rows);
    }

    // D=96 (Muse Glimmer's image tower): windows of up to 32x32 patches, several per launch, and
    // sampled rows of a whole image up to 128x128 patches.
    failures += run_case(kD96, {0, 4}, 81u, StorageProfile::Contiguous);
    failures += run_case(kD96, {0, 12, 24, 36}, 83u, StorageProfile::InterleavedQkv,
                         InputProfile::SegmentIsolation);
    failures += run_case(kD96, {0, 320, 640}, 87u, StorageProfile::InterleavedQkv);
    failures += run_case(kD96, {0, 1024, 2048}, 89u, StorageProfile::InterleavedQkv);
    for (const int length : {2516, 16384}) {
        std::vector<int> rows{0,  1,  15,          16,          31,         32,        63,
                              64, 65, length - 65, length - 64, length - 2, length - 1};
        for (int row = 97; row < length; row += length / 24) rows.push_back(row);
        std::sort(rows.begin(), rows.end());
        rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
        failures += run_case(kD96, {0, length}, 97u + static_cast<std::uint32_t>(length),
                             StorageProfile::InterleavedQkv, InputProfile::Random, rows);
    }

    if (failures != 0) {
        std::cerr << "packed_softmax_attention failures=" << failures << '\n';
        return 1;
    }
    std::cout << "packed_softmax_attention: PASS\n";
    return 0;
}
