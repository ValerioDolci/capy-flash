#pragma once

// Weight-major host executor of the relu² routed experts a layer could not find on the GPU
// (include/ninfer/ops/moe_relu2.h). One call computes, for T <= max_tokens tokens,
//   out[t] = sum over the host pairs (t, j) of alpha[t][j] * W2_e . h(t, e)
//   h(t, e) = BF16(relu(16 tanh(W1_e . x_t / 16))^2)
// with the mxfp4 weights read in place from the pinned host banks and decoded exactly as on the
// GPU (ops/moe_relu2/mxfp4.h: E2M1 to BF16 by table, then s - 127 added to the exponent of the
// nonzero codes), A16 activations and FP32 dots: the GPU's math and roundings, with the FP32 sums
// in another order (dot lanes; a token's pairs in ascending expert id, then position). Each expert
// is read once per call (weight-major):
//   phase 1  items of 32 rows of one expert's W1: a and h of every token routed to it
//   phase 2  items of 16 rows of W2: for each host expert in ascending id order the o rows of its
//            tokens, added as fl32(w * o) into the tokens' rows, written for all T tokens (+0 where
//            the token has no host pair)
// Items are claimed from shared counters by the members of the pinned pool. The output does not
// depend on the number of members or on which member runs an item.
//
// Kernels: AVX-512 BF16 (vdpbf16ps; denormal products flush to zero) or AVX2 FP32 FMA.

#include "ops/host_moe/host_moe_executor.h" // HostCpuPool, HostMoeJob, HostMoeCallStats

#include <atomic>
#include <cstddef>
#include <cstdint>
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

// One layer's experts in host memory, as moe_relu2's bank rows or slot planes: expert e's up
// codes at up_codes + e * up_codes_stride (row r at r * H/2), its up scales at up_scales + e *
// up_scales_stride (row r at r * H/32), and the same for down with I. H = 768, I = 4096.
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

    template <class T>
    using RowDots = void (*)(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                             const T* const* inputs, std::int32_t n, float* out);

    // The kernels of one ISA (host_relu2_avx512.cpp, host_relu2_avx2.cpp).
    struct Kernels {
        // The K exact BF16 weights of one mxfp4 row (K / 2 code bytes, K / 32 scale words).
        void (*decode_row)(const std::uint8_t* codes, const std::uint8_t* scales, std::int32_t k,
                           std::uint16_t* out);
        // FP32 dot of two BF16 vectors of length k (a multiple of 32), in one fixed order.
        float (*dot)(const std::uint16_t* a, const std::uint16_t* b, std::int32_t k);
        // decode_row and dot of one stored row against `n` operands in one pass over the codes,
        // out[n], with the bits of the two calls. Each ISA has one of the two forms: the operands
        // as BF16, or widened to FP32.
        RowDots<std::uint16_t> row_dots = nullptr;
        RowDots<float> row_dots_f32     = nullptr;
    };

private:
    static void body(void* self, std::int32_t member);
    void member(std::int32_t member);
    void up_item(std::int32_t item, std::uint16_t* row);
    void down_item(std::int32_t item, std::uint16_t* row, float* acc);
    // The items of a narrow call: the rows from r0 on of the call's expert `u` for all its pairs,
    // kRowDotsPairs at a time, on the operands of `row_dots`.
    template <class T>
    void up_rows(RowDots<T> row_dots, const T* x, T* hidden, std::size_t u, std::int32_t r0);
    template <class T>
    void down_rows(RowDots<T> row_dots, const T* hidden, std::size_t u, std::int32_t r0,
                   float* acc);

    HostCpuPool& pool_;
    std::int32_t max_tokens_, max_top_k_;
    HostRelu2Isa isa_;
    const Kernels& kernels_;

    // Current call: pairs grouped by expert, experts ascending, positions ascending within one.
    const HostRelu2Layer* layer_ = nullptr;
    const HostMoeJob* job_       = nullptr;
    std::vector<std::int32_t> unique_;     // [U] expert id
    std::vector<std::int32_t> pair_begin_; // [U + 1]
    std::vector<std::int32_t> pair_token_; // [P]
    std::vector<float> pair_weight_;       // [P]
    std::vector<std::uint16_t> hidden_;    // [P][I] h of each pair
    // A narrow call: at most kNarrowTokens columns (a decode window, a short prompt). It runs
    // Kernels::row_dots, or row_dots_f32 on x and h widened to FP32.
    static constexpr std::int32_t kNarrowTokens = 256;
    static constexpr std::size_t kRowDotsPairs  = 8;
    bool narrow_                                = false;
    std::vector<float> x_f32_, hidden_f32_;
    std::vector<std::vector<std::uint16_t>> member_row_; // per member: one decoded row [I]
    std::vector<std::vector<float>> member_acc_;         // per member: [max_tokens][16]

    alignas(64) std::atomic<std::int32_t> next_up_{0};
    alignas(64) std::atomic<std::int32_t> next_down_{0};
};

} // namespace ninfer::ops::host
