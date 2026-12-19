#include "ninfer/ops/swiglu_linear.h"

#include "core/layout.h"
#include "ninfer/ops/silu_mul.h"
#include "ops/common/validate.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// One two-device rank's down projection at hidden 6656, FFN 19968.
constexpr std::int32_t kOutputRows = 6656;
constexpr std::int32_t kInputRows  = 9984;

bool a4_route(LinearPolicy policy, std::int32_t tokens) {
    return detail::nvfp4_linear_route(kOutputRows, kInputRows, policy, tokens) ==
           detail::Nvfp4LinearRoute::A4;
}

// The storage of one call: the A4 activations, or u and the Linear's own.
template <class Allocator>
void allocate(Allocator& allocator, LinearPolicy policy, std::int32_t tokens) {
    if (a4_route(policy, tokens)) {
        (void)detail::allocate_nvfp4_a4_workspace(allocator, tokens, kInputRows);
        return;
    }
    (void)allocator.alloc(DType::BF16, {kInputRows, tokens});
    const std::size_t linear = linear_workspace_capacity_bytes(QType::NVFP4, kOutputRows,
                                                               kInputRows, policy, tokens, tokens);
    if (linear > 0) { (void)allocator.alloc_bytes(linear); }
}

std::size_t call_bytes(LinearPolicy policy, std::int32_t tokens) {
    WorkspaceLayoutBuilder layout;
    allocate(layout, policy, tokens);
    return layout.peak_bytes(1);
}

void validate(const Tensor& gate_up, const Weight& weight, const Tensor& out, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("swiglu_linear: invalid compute policy");
    }
    if (!swiglu_linear_registered(weight.qtype, weight.n, weight.k)) {
        throw std::invalid_argument("swiglu_linear: unsupported weight");
    }
    (void)detail::validate_nvfp4_weight(weight, "swiglu_linear");
    if (gate_up.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("swiglu_linear: gate_up/out must be BF16");
    }
    const std::int32_t t = gate_up.ne[1];
    if (t <= 0 || gate_up.ne[0] != 2 * weight.k || gate_up.ne[2] != 1 || gate_up.ne[3] != 1 ||
        out.ne[0] != weight.n || out.ne[1] != t || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("swiglu_linear: invalid tensor shape");
    }
    if (!gate_up.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("swiglu_linear: gate_up/out must be contiguous");
    }
    if (!detail::aligned_to(gate_up.data, 16) || !detail::aligned_to(out.data, 16)) {
        throw std::invalid_argument(
            "swiglu_linear: gate_up/out must be non-null and 16-byte aligned");
    }
}

} // namespace

bool swiglu_linear_registered(QType qtype, std::int32_t output_rows, std::int32_t input_rows) {
    return qtype == QType::NVFP4 && output_rows == kOutputRows && input_rows == kInputRows;
}

std::size_t swiglu_linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("swiglu_linear workspace: invalid compute policy");
    }
    if (!swiglu_linear_registered(qtype, output_rows, input_rows)) {
        throw std::invalid_argument("swiglu_linear workspace: unsupported profile");
    }
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("swiglu_linear workspace: invalid token interval");
    }
    // Each route's storage grows with T and the A4 route holds from its first width on: the
    // widest call of each route bounds it.
    std::size_t bytes = call_bytes(policy, max_tokens);
    if (a4_route(policy, max_tokens)) {
        std::int32_t widest_a16 = max_tokens;
        while (widest_a16 >= min_tokens && a4_route(policy, widest_a16)) { --widest_a16; }
        if (widest_a16 >= min_tokens) { bytes = std::max(bytes, call_bytes(policy, widest_a16)); }
    }
    return bytes;
}

void swiglu_linear(const Tensor& gate_up, const Weight& weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream) {
    validate(gate_up, weight, out, policy);
    const std::int32_t tokens = gate_up.ne[1];
    const std::int32_t k      = weight.k;
    auto scope                = ws.scope();
    const auto selection      = detail::nvfp4_linear_selection(weight.n, weight.k, policy, tokens);
    if (selection.route == detail::Nvfp4LinearRoute::A4) {
        const auto scratch = detail::allocate_nvfp4_a4_workspace(ws, tokens, k);
        detail::launch_nvfp4_a4_swiglu_quantize(gate_up, weight, scratch, selection.a4.scales,
                                                stream);
        selection.a4.launch(weight, out, scratch, tokens, stream);
        return;
    }
    Tensor u = ws.alloc(DType::BF16, {k, tokens});
    silu_mul(gate_up.slice(0, 0, k), gate_up.slice(0, k, k), u, stream);
    linear(u, weight, out, policy, ws, stream);
}

} // namespace ninfer::ops
