#pragma once

// Host executor of the relu² routed experts a layer could not find on the GPU
// (include/ninfer/ops/moe_relu2.h). One call computes, for T <= max_tokens tokens,
//   out[t] = sum over the host pairs (t, j) of alpha[t][j] * W2_e . h(t, e)
//   h(t, e) = BF16(relu(16 tanh(W1_e . x_t / 16))^2)
// with the mxfp4 weights read in place from the host banks: W1 by rows, W2 by neurons
// (ops/moe_relu2/neuron_major.h). relu² leaves few of the 4096 neurons active (10-20 % of them in
// the released model), a zero h adds nothing to any output, and host memory bandwidth bounds the
// call: the executor reads W1, the scale words of W2 and the codes of the active neurons alone.
//
// The math and the roundings are the GPU's (ops/moe_relu2/mxfp4.h: exact weights, A16 activations,
// FP32 sums), with the FP32 sums in another order. W1's dots add by lanes. W2_e . h adds, per
// output, the products of a group of 32 neurons without their common scale, neurons ascending; the
// groups of a slice of neurons, each times its scale, ascending; the kSlices slices, ascending. A
// token's pairs add fl32(alpha * o) in ascending expert id, then position; a token without a host
// pair gets +0.
//
// Work is cut into items that the members of the pinned pool claim from shared counters:
//   slice   one slice of up to kUnitPairs pairs of one expert, both matrices: a group's rows of W1
//           give the activations, which name the neurons whose weights are prefetched; their
//           outputs run one group later, into the slice's row of partial sums of each pair
//   range   64 outputs of every pair: its slices added up, then into its token's row
// A batch of at most kBatchPairs pairs runs its slices, then its ranges. Members wait for items,
// not for one another (HostCpuPool::run_claimed): one whose cpu runs another process when the call
// starts does not hold it. The sums above depend on neither the member that runs an item nor the
// other pairs of the call: the output has the same bits for every number of members, and a token's
// row the same bits in every call that routes it to the same host experts.
//
// Kernels: AVX-512 BF16 (vdpbf16ps; denormal products flush to zero) or AVX2 FP32 FMA.

#include "ops/host_moe/host_moe_executor.h" // HostCpuPool, HostMoeJob, HostMoeCallStats

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::ops::host {

// Instruction set of the relu² host kernels.
enum class HostRelu2Isa : std::uint8_t {
    Avx2,       // AVX2 + FMA: FP32 dots of the widened BF16 operands
    Avx512Bf16, // AVX-512 F/BW/VL/BF16: vdpbf16ps
};

[[nodiscard]] bool host_relu2_isa_supported(HostRelu2Isa isa) noexcept;
// The widest the CPU runs (Options::isa selects another). Throws std::runtime_error when the
// CPU runs neither.
[[nodiscard]] HostRelu2Isa host_relu2_isa();
[[nodiscard]] const char* host_relu2_isa_name(HostRelu2Isa isa) noexcept;

// One layer's experts in host memory. Expert e's up codes start at up_codes + e * up_codes_stride
// (row r at r * H/2) and its up scales at up_scales + e * up_scales_stride (row r at r * H/32); its
// down codes and scales at down_codes + e * down_codes_stride and down_scales + e *
// down_scales_stride, in the neuron-major layout of ops/moe_relu2/neuron_major.h. H = 768 latent
// inputs and outputs, I = 4096 neurons.
struct HostRelu2Layer {
    const std::uint8_t* up_codes    = nullptr;
    const std::uint8_t* up_scales   = nullptr;
    const std::uint8_t* down_codes  = nullptr;
    const std::uint8_t* down_scales = nullptr;
    std::int64_t up_codes_stride    = 0;
    std::int64_t up_scales_stride   = 0;
    std::int64_t down_codes_stride  = 0;
    std::int64_t down_scales_stride = 0;
    std::int32_t experts            = 0;
};

class HostRelu2Executor {
public:
    static constexpr std::int32_t kHidden       = 768;
    static constexpr std::int32_t kIntermediate = 4096;

    struct Options {
        std::optional<HostRelu2Isa> isa; // empty: host_relu2_isa()
    };

    // `max_tokens` >= 1 and `max_top_k` in [1, 64] bound the tokens and positions of one call.
    HostRelu2Executor(HostCpuPool& pool, std::int32_t max_tokens, std::int32_t max_top_k,
                      Options options = {});
    ~HostRelu2Executor();
    HostRelu2Executor(const HostRelu2Executor&)            = delete;
    HostRelu2Executor& operator=(const HostRelu2Executor&) = delete;

    // Called by pool member 0 only. Fills experts, pairs and end_ns of the stats.
    HostMoeCallStats run(const HostRelu2Layer& layer, const HostMoeJob& job);

    [[nodiscard]] HostRelu2Isa isa() const noexcept { return isa_; }

    // FP32 dots of one mxfp4 row of k weights (k / 2 code bytes, k / 32 scale words; k a multiple
    // of 128) with `n` operands, out[n], each in one fixed order whatever n is.
    template <class T>
    using RowDots = void (*)(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                             const T* const* inputs, std::int32_t n, float* out);

    // The kernels of one ISA (host_relu2_avx512.cpp, host_relu2_avx2.cpp).
    struct Kernels {
        // Each ISA has one of the two forms: the operands as BF16, or widened to FP32.
        RowDots<std::uint16_t> row_dots = nullptr;
        RowDots<float> row_dots_f32     = nullptr;
        // One group of 32 neurons for `n` columns: `codes` its first neuron's, `scales` its scale
        // words, h[c][i] the activation of neuron i for column c (BF16), `active` the neurons with
        // an h other than +0 in some column. Adds 2^(s - 127) * (sum of code * h over the active
        // neurons, ascending) to out[c][scale_word(r)] for every output r, in FP32.
        void (*group_outputs)(const std::uint8_t* codes, const std::uint8_t* scales,
                              std::uint32_t active, const std::uint16_t (*h)[32], std::int32_t n,
                              float* const* out) = nullptr;
    };

private:
    static constexpr std::int32_t kSlices       = 16;
    static constexpr std::int32_t kSliceNeurons = kIntermediate / kSlices;
    static constexpr std::int32_t kUnitPairs    = 8;
    static constexpr std::int32_t kBatchPairs   = 128;
    static constexpr std::int32_t kRangeOutputs = 64;
    static constexpr std::int32_t kRanges       = kHidden / kRangeOutputs;

    // Pairs [pair, pair + pairs) of the call, all of one expert; their partial sums are the rows
    // from `row` on.
    struct Unit {
        std::int32_t expert = 0;
        std::int32_t pair   = 0;
        std::int32_t pairs  = 0;
        std::int32_t row    = 0;
    };

    // Units up to units_end (from the previous batch's), pairs [pair, pair + pairs).
    struct Batch {
        std::int32_t units_end = 0;
        std::int32_t pair      = 0;
        std::int32_t pairs     = 0;
    };

    struct Free {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    void plan(const HostRelu2Layer& layer, const HostMoeJob& job);
    static void body(void* self, std::int32_t member);
    void member();
    void slice_item(const Unit& unit, std::int32_t slice);
    template <class T>
    void run_slice(RowDots<T> row_dots, const T* const* x, const Unit& unit, std::int32_t slice);
    void range_item(const Batch& batch, std::int32_t range, bool first);
    [[nodiscard]] float* partial(std::int32_t row, std::int32_t slice) const noexcept;

    HostCpuPool& pool_;
    std::int32_t max_tokens_, max_top_k_;
    HostRelu2Isa isa_;
    const Kernels& kernels_;

    // Current call: pairs grouped by expert, experts ascending, positions ascending within one.
    const HostRelu2Layer* layer_ = nullptr;
    const HostMoeJob* job_       = nullptr;
    std::vector<std::int32_t> pair_token_; // [P]
    std::vector<float> pair_weight_;       // [P]
    std::vector<Unit> units_;
    std::vector<Batch> batches_;
    std::unique_ptr<float[], Free> partial_; // [kBatchPairs][kSlices][H], outputs by scale_word()

    // Of each kind of item, numbered through all the batches of the call: the next one to claim,
    // and how many are done (of the ranges, up to the last batch, which nothing waits for).
    alignas(64) std::atomic<std::int32_t> next_slice_{0};
    alignas(64) std::atomic<std::int32_t> next_range_{0};
    alignas(64) std::atomic<std::int32_t> done_slices_{0};
    alignas(64) std::atomic<std::int32_t> done_ranges_{0};
};

} // namespace ninfer::ops::host
