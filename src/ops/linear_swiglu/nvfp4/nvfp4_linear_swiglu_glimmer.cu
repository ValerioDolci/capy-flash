#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_glimmer.h"

#include "core/layout.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/common/math.cuh"
#include "ops/linear/nvfp4/nvfp4_gate_up_6656.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_epilogue.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {

// The pair as the Linear stores it (each sum times 1 / d_w, rounded to BF16), then silu_mul's
// arithmetic on the two stored values (silu_and_mul.cuh): FP32 silu(gate) * up, rounded to BF16.
struct GlimmerSwiGluEpilogue {
    template <class Output>
    __device__ __forceinline__ void apply_pair(Output output, int row, int token, float gate,
                                               float up) const {
        const float stored_gate = __bfloat162float(__float2bfloat16_rn(gate));
        const float stored_up   = __bfloat162float(__float2bfloat16_rn(up));
        output.store(row, token, silu(stored_gate) * stored_up);
    }
};

// A 16-row MMA tile holds 8 gate rows over their 8 up rows (Nvfp4SwiGluRows<8>): a CTA reduces
// the same rows over K as the Linear's, in the same order, and finishes each gate/up pair in one
// thread.
void launch_fused(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    nvfp4_gate_up_6656::with_schedule(x.ne[1], [&]<class Schedule>() {
        launch_nvfp4_a16_sliced_k_mma<
            Nvfp4ScheduleInstance<Schedule, kNvfp4GlimmerGateUpInputRows>>(
            nvfp4_a16_operands(x, weight),
            LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n / 2},
            GlimmerSwiGluEpilogue{}, stream, Nvfp4SwiGluRows<8>{});
    });
}

template <class Allocator>
Tensor allocate_gate_up(Allocator& allocator, std::int32_t tokens) {
    return allocator.alloc(DType::BF16, {kNvfp4GlimmerGateUpRows, tokens});
}

} // namespace

std::size_t nvfp4_glimmer_linear_swiglu_workspace_capacity_bytes(LinearPolicy policy,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("nvfp4 linear_swiglu workspace: invalid token interval");
    }
    if (max_tokens <= nvfp4_gate_up_6656::kColumnStableTokens) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)allocate_gate_up(layout, max_tokens);
    const std::size_t linear = ::ninfer::ops::linear_workspace_capacity_bytes(
        QType::NVFP4, kNvfp4GlimmerGateUpRows, kNvfp4GlimmerGateUpInputRows, policy,
        std::max(min_tokens, nvfp4_gate_up_6656::kColumnStableTokens + 1), max_tokens);
    if (linear > 0) { (void)layout.alloc_bytes(linear); }
    return layout.peak_bytes(1);
}

void nvfp4_glimmer_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                                          LinearPolicy policy, WorkspaceArena* workspace,
                                          cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    if (tokens <= nvfp4_gate_up_6656::kColumnStableTokens) {
        launch_fused(x, weight, out, stream);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("nvfp4 linear_swiglu: T above 16 requires caller workspace");
    }
    auto scope     = workspace->scope();
    Tensor gate_up = allocate_gate_up(*workspace, tokens);
    ::ninfer::ops::linear(x, weight, gate_up, policy, *workspace, stream);
    const std::int32_t m = weight.n / 2;
    ::ninfer::ops::silu_mul(gate_up.slice(0, 0, m), gate_up.slice(0, m, m), out, stream);
}

} // namespace ninfer::ops::detail
