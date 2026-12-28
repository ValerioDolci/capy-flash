#include "ops/host_relu2/host_relu2_executor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace ninfer::ops::host {

// host_relu2_avx512.cpp, host_relu2_avx2.cpp.
const HostRelu2Executor::Kernels& host_relu2_avx512_kernels();
const HostRelu2Executor::Kernels& host_relu2_avx2_kernels();

namespace {

constexpr std::int32_t kUpRows   = 32; // W1 rows of a phase 1 item
constexpr std::int32_t kDownRows = 16; // W2 rows of a phase 2 item

std::uint16_t bf16_rne(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

// h = BF16(relu(16 tanh(a / 16))^2) in FP32 (a / 16 and the factor 16 are exact).
std::uint16_t relu2_bf16(float a) {
    const float capped = std::max(16.0F * std::tanh(a * 0.0625F), 0.0F);
    return bf16_rne(capped * capped);
}

const HostRelu2Executor::Kernels& kernels_of(HostRelu2Isa isa) {
    if (!host_relu2_isa_supported(isa)) {
        throw std::runtime_error(std::string("HostRelu2Executor: the CPU does not run ") +
                                 host_relu2_isa_name(isa));
    }
    return isa == HostRelu2Isa::Avx512Bf16 ? host_relu2_avx512_kernels()
                                           : host_relu2_avx2_kernels();
}

float widen_bf16(std::uint16_t v) {
    const std::uint32_t u = std::uint32_t{v} << 16;
    float f               = 0.0F;
    std::memcpy(&f, &u, 4);
    return f;
}

// A BF16 value as an operand of Kernels::row_dots or row_dots_f32.
template <class T>
T operand(std::uint16_t v) {
    if constexpr (std::is_same_v<T, float>) {
        return widen_bf16(v);
    } else {
        return v;
    }
}

} // namespace

bool host_relu2_isa_supported(HostRelu2Isa isa) noexcept {
    const bool avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    switch (isa) {
    case HostRelu2Isa::Avx2:
        return avx2;
    case HostRelu2Isa::Avx512Bf16:
        return avx2 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512bf16");
    }
    return false;
}

HostRelu2Isa host_relu2_isa() {
    if (host_relu2_isa_supported(HostRelu2Isa::Avx512Bf16)) { return HostRelu2Isa::Avx512Bf16; }
    if (host_relu2_isa_supported(HostRelu2Isa::Avx2)) { return HostRelu2Isa::Avx2; }
    throw std::runtime_error("HostRelu2Executor: the CPU runs neither AVX-512 BF16 nor AVX2");
}

const char* host_relu2_isa_name(HostRelu2Isa isa) noexcept {
    return isa == HostRelu2Isa::Avx512Bf16 ? "avx512bf16" : "avx2";
}

HostRelu2Executor::HostRelu2Executor(HostCpuPool& pool, std::int32_t max_tokens,
                                     std::int32_t max_top_k, Options options)
    : pool_(pool), max_tokens_(max_tokens), max_top_k_(max_top_k),
      isa_(options.isa ? *options.isa : host_relu2_isa()), kernels_(kernels_of(isa_)) {
    if (max_tokens < 1 || max_top_k < 1 || max_top_k > 64) {
        throw std::invalid_argument("HostRelu2Executor: max_tokens >= 1 and max_top_k in [1, 64]");
    }
    const auto pairs = static_cast<std::size_t>(max_tokens) * static_cast<std::size_t>(max_top_k);
    unique_.reserve(pairs);
    pair_begin_.reserve(pairs + 1);
    pair_token_.resize(pairs);
    pair_weight_.resize(pairs);
    hidden_.resize(pairs * kIntermediate);
    if (kernels_.row_dots_f32 != nullptr) {
        const auto columns = static_cast<std::size_t>(std::min(max_tokens, kNarrowTokens));
        x_f32_.resize(columns * kHidden);
        hidden_f32_.resize(columns * static_cast<std::size_t>(max_top_k) * kIntermediate);
    }
    member_row_.resize(static_cast<std::size_t>(pool.size()));
    member_acc_.resize(static_cast<std::size_t>(pool.size()));
    for (auto& row : member_row_) { row.resize(kIntermediate); }
    for (auto& acc : member_acc_) { acc.resize(static_cast<std::size_t>(max_tokens) * kDownRows); }
}

HostRelu2Executor::~HostRelu2Executor() = default;

HostMoeCallStats HostRelu2Executor::run(const HostRelu2Layer& layer, const HostMoeJob& job) {
    const auto start = std::chrono::steady_clock::now();
    if (job.tokens < 0 || job.tokens > max_tokens_ || job.top_k < 1 || job.top_k > max_top_k_) {
        throw std::invalid_argument("HostRelu2Executor::run: tokens or top_k outside the bounds");
    }

    // Pairs grouped by expert (ascending id), then by position in the token-major order.
    struct Pair {
        std::int32_t expert, index;
    };

    std::vector<Pair> pairs;
    pairs.reserve(static_cast<std::size_t>(job.tokens) * job.top_k);
    for (std::int32_t i = 0; i < job.tokens * job.top_k; ++i) {
        const std::int32_t e = job.ids[i];
        if (e >= 0) {
            if (e >= layer.experts) {
                throw std::invalid_argument("HostRelu2Executor::run: expert id outside the layer");
            }
            pairs.push_back({e, i});
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const Pair& a, const Pair& b) { return a.expert < b.expert; });
    unique_.clear();
    pair_begin_.clear();
    for (std::size_t p = 0; p < pairs.size(); ++p) {
        if (p == 0 || pairs[p].expert != pairs[p - 1].expert) {
            unique_.push_back(pairs[p].expert);
            pair_begin_.push_back(static_cast<std::int32_t>(p));
        }
        pair_token_[p]  = pairs[p].index / job.top_k;
        pair_weight_[p] = job.alpha[pairs[p].index];
    }
    pair_begin_.push_back(static_cast<std::int32_t>(pairs.size()));
    narrow_ = job.tokens <= kNarrowTokens;
    if (narrow_ && kernels_.row_dots_f32 != nullptr) {
        for (std::size_t i = 0; i < static_cast<std::size_t>(job.tokens) * kHidden; ++i) {
            x_f32_[i] = widen_bf16(job.x[i]);
        }
    }
    layer_ = &layer;
    job_   = &job;
    next_up_.store(0, std::memory_order_relaxed);
    next_down_.store(0, std::memory_order_relaxed);
    pool_.run(&HostRelu2Executor::body, this);
    layer_ = nullptr;
    job_   = nullptr;
    HostMoeCallStats stats;
    stats.experts = static_cast<std::int32_t>(unique_.size());
    stats.pairs   = static_cast<std::int32_t>(pairs.size());
    stats.end_ns  = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    return stats;
}

void HostRelu2Executor::body(void* self, std::int32_t member) {
    static_cast<HostRelu2Executor*>(self)->member(member);
}

void HostRelu2Executor::member(std::int32_t member) {
    std::uint16_t* row  = member_row_[static_cast<std::size_t>(member)].data();
    float* acc          = member_acc_[static_cast<std::size_t>(member)].data();
    const auto up_items = static_cast<std::int32_t>(unique_.size()) * (kIntermediate / kUpRows);
    for (std::int32_t item = next_up_.fetch_add(1, std::memory_order_relaxed); item < up_items;
         item              = next_up_.fetch_add(1, std::memory_order_relaxed)) {
        up_item(item, row);
    }
    pool_.barrier(1);
    constexpr std::int32_t kDownItems = kHidden / kDownRows;
    for (std::int32_t item = next_down_.fetch_add(1, std::memory_order_relaxed); item < kDownItems;
         item              = next_down_.fetch_add(1, std::memory_order_relaxed)) {
        down_item(item, row, acc);
    }
}

template <class T>
void HostRelu2Executor::up_rows(RowDots<T> row_dots, const T* x, T* hidden, std::size_t u,
                                std::int32_t r0) {
    const std::int64_t e       = unique_[u];
    const std::uint8_t* codes  = layer_->up_codes + e * layer_->up_codes_stride;
    const std::uint8_t* scales = layer_->up_scales + e * layer_->up_scales_stride;
    const auto end             = static_cast<std::size_t>(pair_begin_[u + 1]);
    std::array<const T*, kRowDotsPairs> inputs{};
    std::array<float, kRowDotsPairs> a{};
    for (auto p0 = static_cast<std::size_t>(pair_begin_[u]); p0 < end; p0 += kRowDotsPairs) {
        const std::size_t n = std::min(kRowDotsPairs, end - p0);
        for (std::size_t j = 0; j < n; ++j) {
            inputs[j] = x + static_cast<std::size_t>(pair_token_[p0 + j]) * kHidden;
        }
        for (std::int64_t r = r0; r < r0 + kUpRows; ++r) {
            row_dots(codes + r * (kHidden / 2), scales + r * (kHidden / 32), kHidden, inputs.data(),
                     static_cast<std::int32_t>(n), a.data());
            for (std::size_t j = 0; j < n; ++j) {
                hidden[(p0 + j) * kIntermediate + static_cast<std::size_t>(r)] =
                    operand<T>(relu2_bf16(a[j]));
            }
        }
    }
}

template <class T>
void HostRelu2Executor::down_rows(RowDots<T> row_dots, const T* hidden, std::size_t u,
                                  std::int32_t r0, float* acc) {
    const std::int64_t e       = unique_[u];
    const std::uint8_t* codes  = layer_->down_codes + e * layer_->down_codes_stride;
    const std::uint8_t* scales = layer_->down_scales + e * layer_->down_scales_stride;
    const auto end             = static_cast<std::size_t>(pair_begin_[u + 1]);
    std::array<const T*, kRowDotsPairs> inputs{};
    std::array<float, kRowDotsPairs> o{};
    for (auto p0 = static_cast<std::size_t>(pair_begin_[u]); p0 < end; p0 += kRowDotsPairs) {
        const std::size_t n = std::min(kRowDotsPairs, end - p0);
        for (std::size_t j = 0; j < n; ++j) { inputs[j] = hidden + (p0 + j) * kIntermediate; }
        for (std::int64_t r = 0; r < kDownRows; ++r) {
            row_dots(codes + (r0 + r) * (kIntermediate / 2),
                     scales + (r0 + r) * (kIntermediate / 32), kIntermediate, inputs.data(),
                     static_cast<std::int32_t>(n), o.data());
            for (std::size_t j = 0; j < n; ++j) {
                const float product = pair_weight_[p0 + j] * o[j];
                float& slot = acc[static_cast<std::size_t>(pair_token_[p0 + j]) * kDownRows +
                                  static_cast<std::size_t>(r)];
                slot        = slot + product;
            }
        }
    }
}

void HostRelu2Executor::up_item(std::int32_t item, std::uint16_t* row) {
    constexpr std::int32_t kSlices = kIntermediate / kUpRows;
    const std::int32_t u = item / kSlices, r0 = item % kSlices * kUpRows;
    if (narrow_) {
        if (kernels_.row_dots != nullptr) {
            up_rows(kernels_.row_dots, job_->x, hidden_.data(), static_cast<std::size_t>(u), r0);
        } else {
            up_rows(kernels_.row_dots_f32, std::as_const(x_f32_).data(), hidden_f32_.data(),
                    static_cast<std::size_t>(u), r0);
        }
        return;
    }
    const std::int64_t e       = unique_[static_cast<std::size_t>(u)];
    const std::uint8_t* codes  = layer_->up_codes + e * layer_->up_codes_stride;
    const std::uint8_t* scales = layer_->up_scales + e * layer_->up_scales_stride;
    const std::int32_t p0      = pair_begin_[static_cast<std::size_t>(u)];
    const std::int32_t p1      = pair_begin_[static_cast<std::size_t>(u) + 1];
    for (std::int32_t r = r0; r < r0 + kUpRows; ++r) {
        kernels_.decode_row(codes + static_cast<std::int64_t>(r) * (kHidden / 2),
                            scales + static_cast<std::int64_t>(r) * (kHidden / 32), kHidden, row);
        for (std::int32_t p = p0; p < p1; ++p) {
            const std::uint16_t* x =
                job_->x +
                static_cast<std::int64_t>(pair_token_[static_cast<std::size_t>(p)]) * kHidden;
            hidden_[static_cast<std::size_t>(p) * kIntermediate + static_cast<std::size_t>(r)] =
                relu2_bf16(kernels_.dot(row, x, kHidden));
        }
    }
}

void HostRelu2Executor::down_item(std::int32_t item, std::uint16_t* row, float* acc) {
    const std::int32_t r0 = item * kDownRows, tokens = job_->tokens;
    std::fill(acc, acc + static_cast<std::size_t>(tokens) * kDownRows, 0.0F);
    for (std::size_t u = 0; u < unique_.size(); ++u) {
        if (narrow_) {
            if (kernels_.row_dots != nullptr) {
                down_rows(kernels_.row_dots, std::as_const(hidden_).data(), u, r0, acc);
            } else {
                down_rows(kernels_.row_dots_f32, std::as_const(hidden_f32_).data(), u, r0, acc);
            }
            continue;
        }
        const std::int64_t e       = unique_[u];
        const std::uint8_t* codes  = layer_->down_codes + e * layer_->down_codes_stride;
        const std::uint8_t* scales = layer_->down_scales + e * layer_->down_scales_stride;
        const std::int32_t p0 = pair_begin_[u], p1 = pair_begin_[u + 1];
        for (std::int32_t r = 0; r < kDownRows; ++r) {
            kernels_.decode_row(codes + static_cast<std::int64_t>(r0 + r) * (kIntermediate / 2),
                                scales + static_cast<std::int64_t>(r0 + r) * (kIntermediate / 32),
                                kIntermediate, row);
            for (std::int32_t p = p0; p < p1; ++p) {
                const float o =
                    kernels_.dot(row, hidden_.data() + static_cast<std::size_t>(p) * kIntermediate,
                                 kIntermediate);
                const float product = pair_weight_[static_cast<std::size_t>(p)] * o;
                float& slot =
                    acc[static_cast<std::size_t>(pair_token_[static_cast<std::size_t>(p)]) *
                            kDownRows +
                        static_cast<std::size_t>(r)];
                slot = slot + product;
            }
        }
    }
    for (std::int32_t t = 0; t < tokens; ++t) {
        std::memcpy(job_->out + static_cast<std::int64_t>(t) * kHidden + r0,
                    acc + static_cast<std::size_t>(t) * kDownRows, kDownRows * sizeof(float));
    }
}

} // namespace ninfer::ops::host
