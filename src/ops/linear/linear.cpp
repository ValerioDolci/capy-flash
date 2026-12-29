#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/fp8/fp8_dispatch.h"
#include "ops/linear/mxfp8/mxfp8_dispatch.h"
#include "ops/linear/nvfp4/nvfp4_dispatch.h"
#include "ops/linear/q3/q3_arena.h"
#include "ops/linear/q3/q3_linear.h"
#include "ops/linear/q8/q8_a8.h"
#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/rowsplit/rowsplit_dispatch.h"
#include "ops/linear/split_bf16/split_linear.h"
#include "ninfer/ops/tp2/linear.h"
#include "ops/common/split_launch.h"
#include "ops/linear/linear_dispatch.h"
#include "ops/common/validate.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t checked_numel(const Tensor& tensor, const char* label) {
    std::int64_t total = 1;
    for (const std::int32_t extent : tensor.ne) {
        if (extent <= 0) {
            throw std::invalid_argument(std::string("linear: ") + label +
                                        " dimensions must be positive");
        }
        if (total > std::numeric_limits<std::int64_t>::max() / extent) {
            throw std::overflow_error("linear: tensor size overflows int64");
        }
        total *= extent;
    }
    return total;
}

using detail::aligned_to;

void validate_linear_policy(LinearPolicy policy) {
    if (!valid_linear_policy(policy)) {
        throw std::invalid_argument("linear: invalid compute policy");
    }
}

// The name of a weight format, for the bias form's rejection message.
const char* qtype_name(QType qtype) {
    switch (qtype) {
    case QType::Q4_G64_FP16:
        return "Q4_G64_FP16";
    case QType::Q5_G64_FP16:
        return "Q5_G64_FP16";
    case QType::Q6_G64_FP16:
        return "Q6_G64_FP16";
    case QType::Q8_G32_FP16:
        return "Q8_G32_FP16";
    case QType::BF16:
        return "BF16";
    case QType::FP32:
        return "FP32";
    case QType::INT32:
        return "INT32";
    case QType::NVFP4:
        return "NVFP4";
    case QType::FP8_E4M3FN_ROW_BF16:
        return "FP8_E4M3FN_ROW_BF16";
    case QType::MXFP8_E4M3FN_G32_UE8M0:
        return "MXFP8_E4M3FN_G32_UE8M0";
    case QType::NVFP4_ROW_E4M3_G16:
        return "NVFP4_ROW_E4M3_G16";
    case QType::GGUF_IQ3_XXS:
        return "GGUF_IQ3_XXS";
    case QType::GGUF_IQ4_NL:
        return "GGUF_IQ4_NL";
    case QType::GGUF_IQ3_S:
        return "GGUF_IQ3_S";
    case QType::GGUF_IQ2_S:
        return "GGUF_IQ2_S";
    case QType::GGUF_IQ4_XS:
        return "GGUF_IQ4_XS";
    case QType::GGUF_Q2_0:
        return "GGUF_Q2_0";
    case QType::Q3_G128_FP16:
        return "Q3_G128_FP16";
    case QType::BF16_SPLIT12:
        return "BF16_SPLIT12";
    }
    return "an unknown format";
}

} // namespace

namespace detail {

void validate_linear_semantics(const Tensor& x, const Weight& w, const Tensor& out,
                               LinearPolicy policy) {
    // Q8 and MXFP8 weights may also write FP32 out (TP2 partials exchanged before the BF16
    // rounding).
    const bool fp32_out = out.dtype == DType::FP32 && (w.qtype == QType::Q8_G32_FP16 ||
                                                       w.qtype == QType::MXFP8_E4M3FN_G32_UE8M0);
    if (x.dtype != DType::BF16 || (out.dtype != DType::BF16 && !fp32_out)) {
        throw std::invalid_argument("linear: x/out must be BF16");
    }
    (void)checked_numel(x, "x");
    (void)checked_numel(out, "out");
    if (x.ne[2] != 1 || x.ne[3] != 1) {
        throw std::invalid_argument("linear: x must have shape [K,T]");
    }
    if (out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("linear: out must have shape [N,T]");
    }
    if (w.n <= 0 || w.k <= 0) {
        throw std::invalid_argument("linear: weight n/k must be positive");
    }
    if (x.ne[0] != w.k || out.ne[0] != w.n || out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear: expected [K,T] x [N,K] -> [N,T]");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear: x/out must be non-null and 16-byte aligned");
    }
    validate_linear_policy(policy);
}

void dispatch_linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                     WorkspaceArena* workspace, cudaStream_t stream) {
    switch (w.qtype) {
    case QType::Q3_G128_FP16: {
        // A16 for T < 64; prefill widths take the A8 route when it is enabled (NINFER_Q3_A8),
        // with its activation scratch from the caller workspace.
        const detail::Q3ArenaWorkspace q3ws(workspace, w.k, x.ne[1]);
        detail::q3_linear_dispatch(x, w, out, stream, q3ws.get());
        return;
    }
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        detail::rowsplit_dispatch(x, w, out, policy, stream);
        return;
    case QType::Q8_G32_FP16:
        // Prefill widths of the admitted shapes on int8 tensor cores when NINFER_Q8_A8 is set
        // and the workspace has room (ops/linear/q8/q8_a8.h); otherwise the A16 tiles.
        if (detail::q8_a8_try_dispatch(x, w, out, workspace, stream)) return;
        detail::q8_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16:
        detail::bf16_dispatch(x, w, out, policy, stream);
        return;
    case QType::BF16_SPLIT12:
        detail::split_linear_dispatch(x, w, out, workspace, stream);
        return;
    case QType::NVFP4:
        detail::nvfp4_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::FP8_E4M3FN_ROW_BF16:
        detail::fp8_dispatch(x, w, out, policy, workspace, stream);
        return;
    case QType::MXFP8_E4M3FN_G32_UE8M0:
        detail::mxfp8_dispatch(x, w, out, policy, stream);
        return;
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear: unsupported weight qtype");
}

} // namespace detail

std::size_t linear_optional_workspace_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, std::int32_t max_tokens) {
    if (qtype != QType::Q8_G32_FP16 || max_tokens < detail::kQ8A8MinTokens ||
        !detail::q8_a8_admitted(output_rows, input_rows)) {
        return 0;
    }
    const detail::Q8A8Mode mode = detail::q8_a8_mode();
    if (mode == detail::Q8A8Mode::Off) return 0;
    return detail::q8_a8_workspace_bytes(input_rows, max_tokens, mode) + 256; // + the alignment pad
}

std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                            std::int32_t input_rows, LinearPolicy policy,
                                            std::int32_t min_tokens, std::int32_t max_tokens) {
    validate_linear_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("linear workspace: invalid token interval");
    }

    switch (qtype) {
    case QType::Q3_G128_FP16:
        if (input_rows % 128 != 0) {
            throw std::invalid_argument("linear workspace: Q3 needs K a multiple of 128");
        }
        return detail::q3_workspace_bytes(input_rows, max_tokens);
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        (void)detail::select_rowsplit_launch(qtype, output_rows, input_rows, min_tokens, policy);
        (void)detail::select_rowsplit_launch(qtype, output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::Q8_G32_FP16:
        (void)detail::select_q8_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_q8_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::BF16:
        (void)detail::select_bf16_launch(output_rows, input_rows, min_tokens, policy);
        (void)detail::select_bf16_launch(output_rows, input_rows, max_tokens, policy);
        return 0;
    case QType::BF16_SPLIT12:
        return detail::split_linear_workspace_bytes(output_rows, input_rows, max_tokens);
    case QType::NVFP4:
        return detail::nvfp4_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP8_E4M3FN_ROW_BF16:
        return detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                           min_tokens, max_tokens);
    case QType::MXFP8_E4M3FN_G32_UE8M0:
        return detail::mxfp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy,
                                                             min_tokens, max_tokens);
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear workspace: unsupported weight qtype");
}

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, cudaStream_t stream) {
    detail::validate_linear_semantics(x, w, out, policy);
    detail::dispatch_linear(x, w, out, policy, &workspace, stream);
}

void linear_beside(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& workspace, cudaStream_t stream) {
    detail::validate_linear_semantics(x, w, out, policy);
    if (w.qtype == QType::BF16_SPLIT12) {
        detail::split_linear_dispatch(x, w, out, &workspace, stream, true);
        return;
    }
    detail::dispatch_linear(x, w, out, policy, &workspace, stream);
}

void linear(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    detail::validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    detail::dispatch_linear(x, w, out, LinearPolicy::A16Only, nullptr, stream);
}

void linear(const Tensor& x, const Weight& w, const Tensor& bias, Tensor& out,
            cudaStream_t stream) {
    detail::validate_linear_semantics(x, w, out, LinearPolicy::A16Only);
    if (w.qtype != QType::BF16) {
        throw std::invalid_argument(
            std::string("linear: the bias operand takes BF16 weights only, not ") +
            qtype_name(w.qtype));
    }
    if (w.layout != QuantLayout::Contiguous) {
        throw std::invalid_argument("linear: the bias operand needs contiguous BF16 weights");
    }
    if (bias.dtype != DType::BF16 || bias.ne[0] != w.n || bias.ne[1] != 1 || bias.ne[2] != 1 ||
        bias.ne[3] != 1 || !bias.is_contiguous() || bias.data == nullptr) {
        throw std::invalid_argument("linear: bias must be non-null contiguous BF16 [N]");
    }
    if (detail::overlaps(bias, x) || detail::overlaps(bias, out)) {
        throw std::invalid_argument("linear: bias must not overlap x or out");
    }
    detail::bf16_bias_dispatch(x, w, bias, out, stream);
}

// Two-device (tp 2) column- and row-parallel linear, declared in ninfer/ops/tp2/linear.h.

namespace {

// Validates both ranks before either is issued, so a rejected pair enqueues nothing, and returns
// the mutable output views the dispatch takes. Only the pair can check the cross-rank agreement;
// the split axis itself may be uneven.
std::array<Tensor, 2> validate_split(const std::array<Tensor, 2>& x, const std::array<Weight, 2>& w,
                                     const std::array<Tensor, 2>& out, LinearPolicy policy,
                                     const std::array<WorkspaceArena*, 2>& workspace,
                                     const ExecutionContext& ec, detail::SplitAxis axis) {
    const char* op =
        axis == detail::SplitAxis::Output ? "linear column-parallel" : "linear row-parallel";
    detail::require_split_pair(ec, x, w, axis, op);
    std::array<Tensor, 2> destination{out[0], out[1]};
    std::array<std::size_t, 2> required{};
    for (std::size_t rank = 0; rank < 2; ++rank) {
        detail::validate_linear_semantics(x[rank], w[rank], destination[rank], policy);
        detail::require_rank_residency(ec, static_cast<int>(rank), x[rank].data, w[rank].payload,
                                       out[rank].data,
                                       "linear split: rank arguments must reside on its device");
        // A draft-head row block is admitted by its layout, which the shape registry cannot see.
        required[rank] =
            detail::fp8_draft_row_block(w[rank])
                ? detail::fp8_draft_row_block_workspace_bytes(x[rank].ne[1])
                : linear_workspace_capacity_bytes(w[rank].qtype, w[rank].n, w[rank].k, policy,
                                                  x[rank].ne[1], x[rank].ne[1]);
    }
    detail::require_split_workspace(workspace, required, op);
    return destination;
}

void issue_ranks(const std::array<Tensor, 2>& x, const std::array<Weight, 2>& w,
                 std::array<Tensor, 2>& out, LinearPolicy policy,
                 const std::array<WorkspaceArena*, 2>& workspace, const ExecutionContext& ec) {
    detail::for_each_rank(ec, [&](int rank) {
        const auto slot = static_cast<std::size_t>(rank);
        detail::dispatch_linear(x[slot], w[slot], out[slot], policy, workspace[slot],
                                ec.dev[slot]->stream);
    });
}

} // namespace

void linear_column_parallel(const std::array<Tensor, 2>& x, const std::array<Weight, 2>& w,
                            const std::array<Tensor, 2>& out, LinearPolicy policy,
                            const std::array<WorkspaceArena*, 2>& workspace,
                            const ExecutionContext& ec) {
    std::array<Tensor, 2> destination =
        validate_split(x, w, out, policy, workspace, ec, detail::SplitAxis::Output);
    issue_ranks(x, w, destination, policy, workspace, ec);
}

void linear_column_parallel(const std::array<Tensor, 2>& x, const std::array<Weight, 2>& w,
                            const std::array<Tensor, 2>& out, const ExecutionContext& ec) {
    linear_column_parallel(x, w, out, LinearPolicy::A16Only, {nullptr, nullptr}, ec);
}

void linear_row_parallel(const std::array<Tensor, 2>& x, const std::array<Weight, 2>& w,
                         const std::array<Tensor, 2>& out, const std::array<Tensor, 2>& staging,
                         LinearPolicy policy, const std::array<WorkspaceArena*, 2>& workspace,
                         const ExecutionContext& ec, const PeerEvents& events) {
    std::array<Tensor, 2> destination =
        validate_split(x, w, out, policy, workspace, ec, detail::SplitAxis::Input);
    if (!events.live()) { throw std::invalid_argument("linear row-parallel: events must be live"); }
    detail::require_allreduce_sum_arguments(out, staging, ec, events);
    // Each partial lands in out[r] on rank r's stream; allreduce_sum records its inputs_ready event
    // on that same stream, which orders the peer's read after the partial.
    issue_ranks(x, w, destination, policy, workspace, ec);
    allreduce_sum(out, staging, ec, events);
}

void linear_row_parallel(const std::array<Tensor, 2>& x, const std::array<Weight, 2>& w,
                         const std::array<Tensor, 2>& out, const std::array<Tensor, 2>& staging,
                         const ExecutionContext& ec, const PeerEvents& events) {
    linear_row_parallel(x, w, out, staging, LinearPolicy::A16Only, {nullptr, nullptr}, ec, events);
}

} // namespace ninfer::ops
