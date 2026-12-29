#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/neuron_major.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace ninfer::ops::host {

// host_relu2_avx512.cpp, host_relu2_avx2.cpp.
const HostRelu2Executor::Kernels& host_relu2_avx512_kernels();
const HostRelu2Executor::Kernels& host_relu2_avx2_kernels();

namespace {

constexpr std::int32_t kGroup      = neuron_major::kGroup;
constexpr std::int64_t kGroupCodes = kGroup * neuron_major::kNeuronBytes; // W2 bytes of a group
constexpr std::int64_t kRowCodes   = HostRelu2Executor::kHidden / 2;      // W1 bytes of a neuron
constexpr std::int64_t kRowWords   = HostRelu2Executor::kHidden / 32;     // and its scale words
constexpr std::int64_t kLine       = 64;

static_assert(HostRelu2Executor::kHidden == neuron_major::kOutputs &&
              HostRelu2Executor::kIntermediate == neuron_major::kNeurons);

std::uint16_t bf16_rne(float v) {
    std::uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

float widen_bf16(std::uint16_t v) {
    const std::uint32_t u = std::uint32_t{v} << 16;
    float f               = 0.0F;
    std::memcpy(&f, &u, 4);
    return f;
}

// h = BF16(relu(16 tanh(a / 16))^2) in FP32 (a / 16 and the factor 16 are exact).
std::uint16_t relu2_bf16(float a) {
    if (!(a > 0.0F)) { return 0; }
    const float capped = 16.0F * std::tanh(a * 0.0625F);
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

// The activations of one group of neurons: bit i of `active` is set when neuron i has an h other
// than zero in some column.
template <std::int32_t Columns>
struct GroupActivations {
    std::uint32_t active = 0;
    std::uint16_t h[Columns][kGroup];
};

// The weights of a group's active neurons, line by line across the neurons, and its scale words.
void prefetch_group(const std::uint8_t* codes, const std::uint8_t* scales, std::uint32_t active) {
    if (active == 0) { return; }
    for (std::int64_t line = 0; line < neuron_major::kNeuronBytes; line += kLine) {
        for (std::uint32_t m = active; m != 0; m &= m - 1) {
            __builtin_prefetch(codes + std::countr_zero(m) * neuron_major::kNeuronBytes + line);
        }
    }
    for (std::int64_t line = 0; line < neuron_major::kGroupWords; line += kLine) {
        __builtin_prefetch(scales + line);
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
    constexpr std::size_t kPartialBytes =
        std::size_t{kBatchPairs} * kSlices * kHidden * sizeof(float);
    partial_.reset(static_cast<float*>(std::aligned_alloc(kLine, kPartialBytes)));
    if (partial_ == nullptr) { throw std::bad_alloc(); }
}

HostRelu2Executor::~HostRelu2Executor() = default;

float* HostRelu2Executor::partial(std::int32_t row, std::int32_t slice) const noexcept {
    return partial_.get() + (static_cast<std::size_t>(row) * kSlices + slice) * kHidden;
}

// The call's pairs in ascending expert id, then position in the token-major order; its units, and
// the batches of whole units.
void HostRelu2Executor::plan(const HostRelu2Layer& layer, const HostMoeJob& job) {
    struct Pair {
        std::int32_t expert, index;
    };

    std::vector<Pair> pairs;
    pairs.reserve(static_cast<std::size_t>(job.tokens) * job.top_k);
    for (std::int32_t i = 0; i < job.tokens * job.top_k; ++i) {
        const std::int32_t e = job.ids[i];
        if (e < 0) { continue; }
        if (e >= layer.experts) {
            throw std::invalid_argument("HostRelu2Executor::run: expert id outside the layer");
        }
        pairs.push_back({e, i});
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const Pair& a, const Pair& b) { return a.expert < b.expert; });
    pair_token_.clear();
    pair_weight_.clear();
    units_.clear();
    batches_.assign(1, {}); // without a pair its ranges write the zeros
    for (std::size_t p = 0; p < pairs.size(); ++p) {
        const Pair& pair = pairs[p];
        pair_token_.push_back(pair.index / job.top_k);
        pair_weight_.push_back(job.alpha[pair.index]);
        if (batches_.back().pairs == kBatchPairs) {
            batches_.push_back({.units_end = batches_.back().units_end,
                                .pair      = static_cast<std::int32_t>(p),
                                .pairs     = 0});
        }
        Batch& batch = batches_.back();
        if (batch.pairs == 0 || units_.back().expert != pair.expert ||
            units_.back().pairs == kUnitPairs) {
            units_.push_back({.expert = pair.expert,
                              .pair   = static_cast<std::int32_t>(p),
                              .pairs  = 0,
                              .row    = batch.pairs});
            ++batch.units_end;
        }
        ++units_.back().pairs;
        ++batch.pairs;
    }
}

HostMoeCallStats HostRelu2Executor::run(const HostRelu2Layer& layer, const HostMoeJob& job) {
    const auto start = std::chrono::steady_clock::now();
    if (job.tokens < 0 || job.tokens > max_tokens_ || job.top_k < 1 || job.top_k > max_top_k_) {
        throw std::invalid_argument("HostRelu2Executor::run: tokens or top_k outside the bounds");
    }
    plan(layer, job);
    layer_ = &layer;
    job_   = &job;
    for (std::atomic<std::int32_t>* n :
         {&next_slice_, &next_range_, &done_slices_, &done_ranges_}) {
        n->store(0, std::memory_order_relaxed);
    }
    pool_.run_claimed(&HostRelu2Executor::body, this);
    layer_ = nullptr;
    job_   = nullptr;
    HostMoeCallStats stats;
    for (std::size_t u = 0; u < units_.size(); ++u) {
        stats.experts += u == 0 || units_[u].expert != units_[u - 1].expert;
    }
    stats.pairs  = static_cast<std::int32_t>(pair_token_.size());
    stats.end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    return stats;
}

void HostRelu2Executor::body(void* self, std::int32_t) {
    static_cast<HostRelu2Executor*>(self)->member();
}

// An item claimed past the end of a batch is the member's first of the next one. Members wait for
// items, not for one another: one that starts late finds the work of the others done.
void HostRelu2Executor::member() {
    const auto claim = [](std::atomic<std::int32_t>& next) {
        return next.fetch_add(1, std::memory_order_relaxed);
    };
    const auto wait = [](const std::atomic<std::int32_t>& done, std::int32_t items) {
        while (done.load(std::memory_order_acquire) < items) { _mm_pause(); }
    };
    const auto batches = static_cast<std::int32_t>(batches_.size());
    std::int32_t slice = claim(next_slice_), range = claim(next_range_);
    for (std::int32_t b = 0; b < batches; ++b) {
        const Batch& batch        = batches_[static_cast<std::size_t>(b)];
        const std::int32_t slices = batch.units_end * kSlices, ranges = (b + 1) * kRanges;
        std::int32_t done = 0;
        for (; slice < slices; slice = claim(next_slice_), ++done) {
            slice_item(units_[static_cast<std::size_t>(slice / kSlices)], slice % kSlices);
        }
        if (done != 0) { done_slices_.fetch_add(done, std::memory_order_release); }
        wait(done_slices_, slices);
        for (done = 0; range < ranges; range = claim(next_range_), ++done) {
            range_item(batch, range % kRanges, b == 0);
        }
        if (b + 1 == batches) { break; }
        // The next batch reuses the partial sums.
        if (done != 0) { done_ranges_.fetch_add(done, std::memory_order_release); }
        wait(done_ranges_, ranges);
    }
}

void HostRelu2Executor::slice_item(const Unit& unit, std::int32_t slice) {
    std::array<const std::uint16_t*, kUnitPairs> x{};
    for (std::int32_t p = 0; p < unit.pairs; ++p) {
        const std::int64_t token       = pair_token_[static_cast<std::size_t>(unit.pair + p)];
        x[static_cast<std::size_t>(p)] = job_->x + token * kHidden;
    }
    if (kernels_.row_dots != nullptr) {
        run_slice(kernels_.row_dots, x.data(), unit, slice);
        return;
    }
    std::array<std::array<float, kHidden>, kUnitPairs> wide;
    std::array<const float*, kUnitPairs> columns{};
    for (std::size_t p = 0; p < static_cast<std::size_t>(unit.pairs); ++p) {
        std::transform(x[p], x[p] + kHidden, wide[p].begin(), widen_bf16);
        columns[p] = wide[p].data();
    }
    run_slice(kernels_.row_dots_f32, columns.data(), unit, slice);
}

template <class T>
void HostRelu2Executor::run_slice(RowDots<T> row_dots, const T* const* x, const Unit& unit,
                                  std::int32_t slice) {
    const std::int64_t e = unit.expert, first = std::int64_t{slice} * kSliceNeurons;
    const std::uint8_t* up_codes =
        layer_->up_codes + e * layer_->up_codes_stride + first * kRowCodes;
    const std::uint8_t* up_scales =
        layer_->up_scales + e * layer_->up_scales_stride + first * kRowWords;
    const std::uint8_t* down_codes =
        layer_->down_codes + e * layer_->down_codes_stride + first * neuron_major::kNeuronBytes;
    const std::uint8_t* down_scales = layer_->down_scales + e * layer_->down_scales_stride +
                                      first / kGroup * neuron_major::kGroupWords;
    std::array<float*, kUnitPairs> out{};
    for (std::int32_t p = 0; p < unit.pairs; ++p) {
        out[static_cast<std::size_t>(p)] = partial(unit.row + p, slice);
        std::fill_n(out[static_cast<std::size_t>(p)], kHidden, 0.0F);
    }

    constexpr std::int32_t kGroups = kSliceNeurons / kGroup;
    std::array<GroupActivations<kUnitPairs>, 2> activations;
    const auto outputs = [&](std::int32_t g) {
        const auto& group = activations[static_cast<std::size_t>(g % 2)];
        if (group.active == 0) { return; }
        kernels_.group_outputs(down_codes + g * kGroupCodes,
                               down_scales + g * neuron_major::kGroupWords, group.active, group.h,
                               unit.pairs, out.data());
    };
    for (std::int32_t g = 0; g < kGroups; ++g) {
        auto& group  = activations[static_cast<std::size_t>(g % 2)];
        group.active = 0;
        for (std::int32_t i = 0; i < kGroup; ++i) {
            const std::int64_t row = std::int64_t{g} * kGroup + i;
            std::array<float, kUnitPairs> a{};
            row_dots(up_codes + row * kRowCodes, up_scales + row * kRowWords, kHidden, x,
                     unit.pairs, a.data());
            for (std::int32_t p = 0; p < unit.pairs; ++p) {
                const std::uint16_t h = relu2_bf16(a[static_cast<std::size_t>(p)]);
                group.h[p][i]         = h;
                group.active |= std::uint32_t{h != 0} << i;
            }
        }
        prefetch_group(down_codes + g * kGroupCodes, down_scales + g * neuron_major::kGroupWords,
                       group.active);
        if (g > 0) { outputs(g - 1); }
    }
    outputs(kGroups - 1);
}

void HostRelu2Executor::range_item(const Batch& batch, std::int32_t range, bool first) {
    const std::int32_t begin = range * kRangeOutputs;
    if (first) {
        for (std::int64_t t = 0; t < job_->tokens; ++t) {
            std::fill_n(job_->out + t * kHidden + begin, kRangeOutputs, 0.0F);
        }
    }
    for (std::int32_t p = 0; p < batch.pairs; ++p) {
        std::array<float, kRangeOutputs> sum;
        std::copy_n(partial(p, 0) + begin, kRangeOutputs, sum.begin());
        for (std::int32_t s = 1; s < kSlices; ++s) {
            const float* slice = partial(p, s) + begin;
            for (std::size_t i = 0; i < sum.size(); ++i) { sum[i] += slice[i]; }
        }
        const auto pair    = static_cast<std::size_t>(batch.pair + p);
        const float weight = pair_weight_[pair];
        float* out         = job_->out + std::int64_t{pair_token_[pair]} * kHidden + begin;
        for (std::int32_t i = 0; i < kRangeOutputs; ++i) {
            const std::int32_t word = neuron_major::scale_word(begin + i) - begin;
            const float product     = weight * sum[static_cast<std::size_t>(word)];
            out[i]                  = out[i] + product;
        }
    }
}

} // namespace ninfer::ops::host
