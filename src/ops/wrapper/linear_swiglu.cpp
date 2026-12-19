#include "core/weight.h"
#include "ninfer/ops/linear_swiglu.h"

#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/fp8/fp8_geometry.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear/nvfp4/nvfp4_geometry.h"
#include "ops/linear/q3/q3_arena.h"
#include "ops/linear/q3/q3_linear.h"
#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_glimmer.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "ops/linear_swiglu/q8/q8_linear_swiglu_plan.h"
#include "ops/linear_swiglu/tp2/linear_swiglu_half.h"
#include "ninfer/ops/tp2/linear_swiglu.h"
#include "ops/common/split_launch.h"
#include "ops/common/validate.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using detail::aligned_to;

void validate_policy(LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("linear_swiglu: invalid compute policy");
}

// The gate|up problems with K = 5120: the single-device [34816,5120] and its two-device
// output-row half [17408,5120], and the dense FFN-14336 gate|up [28672,5120] and its half
// [14336,5120]; with K = 6656, one two-device rank's half [19968,6656] of a FFN-19968 gate|up.
constexpr std::int32_t kGateUpRows              = detail::Nvfp4N34816K5120::kOutputRows;
constexpr std::int32_t kShardGateUpRows         = detail::Nvfp4N17408K5120::kOutputRows;
constexpr std::int32_t kFfn14336GateUpRows      = detail::Nvfp4N28672K5120::kOutputRows;
constexpr std::int32_t kFfn14336ShardGateUpRows = detail::Nvfp4N14336K5120::kOutputRows;
constexpr std::int32_t kGateUpInputRows         = detail::Nvfp4N34816K5120::kInputRows;
static_assert(detail::Fp8N34816K5120::kOutputRows == kGateUpRows &&
              detail::Fp8N17408K5120::kOutputRows == kShardGateUpRows &&
              detail::Fp8N34816K5120::kInputRows == kGateUpInputRows &&
              detail::Fp8N17408K5120::kInputRows == kGateUpInputRows &&
              detail::Nvfp4N17408K5120::kInputRows == kGateUpInputRows &&
              detail::Nvfp4N28672K5120::kInputRows == kGateUpInputRows &&
              detail::Nvfp4N14336K5120::kInputRows == kGateUpInputRows);

// The registry, read by registration, workspace sizing and validation: which format runs which
// gate|up problem. NVFP4 runs every K = 5120 one on its one plan (nvfp4/nvfp4_linear_swiglu_plan.h,
// the launchers read the output rows from the weight) and [19968,6656] on its own
// (nvfp4/nvfp4_linear_swiglu_glimmer.h); FP8 and Q3 the [34816,5120] pair; Q4 and Q8 the
// single-device problem.
struct GateUpProblem {
    QType qtype;
    std::int32_t gate_up_rows;
    std::int32_t input_rows = kGateUpInputRows;
};

constexpr std::array kGateUpProblems{
    GateUpProblem{QType::Q4_G64_FP16, kGateUpRows},
    GateUpProblem{QType::Q8_G32_FP16, kGateUpRows},
    GateUpProblem{QType::NVFP4, kGateUpRows},
    GateUpProblem{QType::NVFP4, kShardGateUpRows},
    GateUpProblem{QType::NVFP4, kFfn14336GateUpRows},
    GateUpProblem{QType::NVFP4, kFfn14336ShardGateUpRows},
    GateUpProblem{QType::FP8_E4M3FN_ROW_BF16, kGateUpRows},
    GateUpProblem{QType::FP8_E4M3FN_ROW_BF16, kShardGateUpRows},
    GateUpProblem{QType::Q3_G128_FP16, kGateUpRows},
    GateUpProblem{QType::Q3_G128_FP16, kShardGateUpRows},
    GateUpProblem{QType::NVFP4, detail::kNvfp4GlimmerGateUpRows,
                  detail::kNvfp4GlimmerGateUpInputRows},
};

bool gate_up_problem(std::int32_t gate_up_rows, std::int32_t input_rows) {
    return std::any_of(kGateUpProblems.begin(), kGateUpProblems.end(), [&](const GateUpProblem& p) {
        return p.gate_up_rows == gate_up_rows && p.input_rows == input_rows;
    });
}

bool glimmer_gate_up(QType qtype, std::int32_t input_rows) {
    return qtype == QType::NVFP4 && input_rows == detail::kNvfp4GlimmerGateUpInputRows;
}

} // namespace

bool linear_swiglu_registered(QType qtype, std::int32_t gate_up_rows, std::int32_t input_rows) {
    return std::any_of(kGateUpProblems.begin(), kGateUpProblems.end(), [&](const GateUpProblem& p) {
        return p.qtype == qtype && p.gate_up_rows == gate_up_rows && p.input_rows == input_rows;
    });
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, LinearPolicy policy,
                                                   std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    validate_policy(policy);
    if (min_tokens <= 0 || max_tokens < min_tokens || (gate_up_rows % 2) != 0) {
        throw std::invalid_argument("linear_swiglu workspace: invalid profile or token interval");
    }
    if (qtype == QType::Q8_G32_FP16) {
        (void)detail::q8_linear_swiglu_resolve_plan(
            {gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens});
        (void)detail::q8_linear_swiglu_resolve_plan(
            {gate_up_rows, gate_up_rows / 2, input_rows, input_rows, max_tokens});
        return 0;
    }
    if (qtype == QType::Q3_G128_FP16) {
        if (input_rows % 128 != 0) {
            throw std::invalid_argument("linear_swiglu workspace: Q3 needs K a multiple of 128");
        }
        return detail::q3_workspace_bytes(input_rows, max_tokens);
    }
    if (qtype == QType::Q4_G64_FP16) {
        return detail::q4_linear_swiglu_capacity_workspace_bytes(
            gate_up_rows, gate_up_rows / 2, input_rows, input_rows, min_tokens, max_tokens);
    }
    if (glimmer_gate_up(qtype, input_rows) &&
        linear_swiglu_registered(qtype, gate_up_rows, input_rows)) {
        return detail::nvfp4_glimmer_linear_swiglu_workspace_capacity_bytes(policy, min_tokens,
                                                                            max_tokens);
    }
    if (qtype == QType::NVFP4 && linear_swiglu_registered(qtype, gate_up_rows, input_rows)) {
        return detail::nvfp4_linear_swiglu_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        linear_swiglu_registered(qtype, gate_up_rows, input_rows)) {
        return detail::fp8_linear_swiglu_workspace_capacity_bytes(policy, min_tokens, max_tokens);
    }
    throw std::invalid_argument("linear_swiglu workspace: unsupported weight format");
}

std::size_t linear_swiglu_workspace_capacity_bytes(QType qtype, std::int32_t gate_up_rows,
                                                   std::int32_t input_rows, std::int32_t min_tokens,
                                                   std::int32_t max_tokens) {
    return linear_swiglu_workspace_capacity_bytes(qtype, gate_up_rows, input_rows,
                                                  LinearPolicy::A16Only, min_tokens, max_tokens);
}

namespace {

bool matches_problem(const Tensor& x, const Weight& w, const Tensor& out, std::int32_t gate_up_rows,
                     std::int32_t input_rows) {
    return x.ne[0] == input_rows && out.ne[0] == gate_up_rows / 2 && w.n == gate_up_rows &&
           w.k == input_rows && w.padded_shape[0] == gate_up_rows &&
           w.padded_shape[1] == input_rows;
}

// Every check linear_swiglu() makes, so that a split form can reject a rank pair before either
// rank issues work.
void validate_linear_swiglu(const Tensor& x, const Weight& gate_up_weight, const Tensor& out,
                            LinearPolicy policy) {
    validate_policy(policy);
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument("linear_swiglu: x/out must be BF16");
    }
    const std::int32_t t = x.ne[1];
    const bool shape     = gate_up_problem(gate_up_weight.n, gate_up_weight.k) &&
                       matches_problem(x, gate_up_weight, out, gate_up_weight.n, gate_up_weight.k);
    if (t <= 0 || x.ne[2] != 1 || x.ne[3] != 1 || out.ne[1] != t || out.ne[2] != 1 ||
        out.ne[3] != 1 || !shape) {
        throw std::invalid_argument("linear_swiglu: invalid tensor shape");
    }
    if (!x.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("linear_swiglu: x/out must be contiguous");
    }
    if (!aligned_to(x.data, 16) || !aligned_to(out.data, 16)) {
        throw std::invalid_argument("linear_swiglu: x/out must be non-null and 16-byte aligned");
    }

    const bool common_row_split =
        gate_up_weight.layout == QuantLayout::RowSplit &&
        gate_up_weight.scale_dtype == DType::FP16 && gate_up_weight.ndim == 2 &&
        gate_up_weight.shape[0] == gate_up_weight.n &&
        gate_up_weight.shape[1] == gate_up_weight.k && gate_up_weight.qdata != nullptr &&
        gate_up_weight.scales != nullptr;
    // The weight's format registers this problem (kGateUpProblems).
    const bool registered =
        linear_swiglu_registered(gate_up_weight.qtype, gate_up_weight.n, gate_up_weight.k);
    const bool q4_weight = registered && gate_up_weight.qtype == QType::Q4_G64_FP16 &&
                           gate_up_weight.group_size == 64 && gate_up_weight.group == 64 &&
                           common_row_split;
    const bool q8_weight = registered && gate_up_weight.qtype == QType::Q8_G32_FP16 &&
                           gate_up_weight.group_size == 32 && gate_up_weight.group == 32 &&
                           gate_up_weight.qhigh == nullptr &&
                           gate_up_weight.high_plane_bytes == 0 && common_row_split;
    const bool nvfp4_weight = registered && gate_up_weight.qtype == QType::NVFP4;
    const bool fp8_weight   = registered && gate_up_weight.qtype == QType::FP8_E4M3FN_ROW_BF16;
    // The GSQ-3 gate|up parent [34816,5120] (and its [17408,5120] half).
    const bool q3_weight = registered && gate_up_weight.qtype == QType::Q3_G128_FP16;
    if (q3_weight) {
        detail::validate_q3_weight(gate_up_weight, "linear_swiglu");
        return;
    }
    if (!q4_weight && !q8_weight && !nvfp4_weight && !fp8_weight) {
        throw std::invalid_argument("linear_swiglu: unsupported weight");
    }

    if (fp8_weight) {
        (void)detail::validate_fp8_weight(gate_up_weight, "fp8 linear_swiglu");
        return;
    }

    if (nvfp4_weight) {
        (void)detail::validate_nvfp4_weight(gate_up_weight, "nvfp4 linear_swiglu");
        return;
    }

    if (!aligned_to(gate_up_weight.qdata, 16) ||
        !aligned_to(gate_up_weight.scales, q8_weight ? 16 : 4)) {
        throw std::invalid_argument("linear_swiglu: required code/scale alignment is missing");
    }
}

// Issues a validated call. `ws` may be null when the resolved route needs no workspace.
void dispatch_linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out,
                            LinearPolicy policy, WorkspaceArena* ws, cudaStream_t stream) {
    switch (gate_up_weight.qtype) {
    case QType::Q3_G128_FP16: {
        const detail::Q3ArenaWorkspace q3ws(ws, gate_up_weight.k, x.ne[1]);
        detail::q3_linear_swiglu_dispatch(x, gate_up_weight, out, stream, q3ws.get());
        return;
    }
    case QType::FP8_E4M3FN_ROW_BF16:
        detail::fp8_linear_swiglu_dispatch(x, gate_up_weight, out, policy,
                                           gate_up_weight.n == kShardGateUpRows
                                               ? detail::kFp8LinearSwiGluHalfA16Launchers
                                               : detail::kFp8LinearSwiGluA16Launchers,
                                           ws, stream);
        return;
    case QType::NVFP4:
        // Every NVFP4 problem of kGateUpProblems (validated above).
        if (glimmer_gate_up(gate_up_weight.qtype, gate_up_weight.k)) {
            detail::nvfp4_glimmer_linear_swiglu_dispatch(x, gate_up_weight, out, policy, ws,
                                                         stream);
            return;
        }
        detail::nvfp4_linear_swiglu_dispatch(x, gate_up_weight, out, policy, ws, stream);
        return;
    case QType::Q8_G32_FP16:
        detail::q8_linear_swiglu_dispatch(x, gate_up_weight, out, stream);
        return;
    case QType::Q4_G64_FP16:
        if (ws == nullptr) {
            throw std::invalid_argument("linear_swiglu: Q4 requires caller workspace");
        }
        detail::q4_linear_swiglu_dispatch(x, gate_up_weight, out, *ws, stream);
        return;
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
    case QType::BF16:
    case QType::FP32:
    case QType::INT32:
        break;
    }
    throw std::invalid_argument("linear_swiglu: unsupported weight");
}

} // namespace

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, LinearPolicy policy,
                   WorkspaceArena& ws, cudaStream_t stream) {
    validate_linear_swiglu(x, gate_up_weight, out, policy);
    dispatch_linear_swiglu(x, gate_up_weight, out, policy, &ws, stream);
}

void linear_swiglu(const Tensor& x, const Weight& gate_up_weight, Tensor& out, WorkspaceArena& ws,
                   cudaStream_t stream) {
    linear_swiglu(x, gate_up_weight, out, LinearPolicy::A16Only, ws, stream);
}

// Two-device (tp 2) column-parallel form of linear_swiglu, declared in
// ninfer/ops/tp2/linear_swiglu.h.

void linear_swiglu_column_parallel(const std::array<Tensor, 2>& x,
                                   const std::array<Weight, 2>& gate_up_weight,
                                   const std::array<Tensor, 2>& out, LinearPolicy policy,
                                   const std::array<WorkspaceArena*, 2>& workspace,
                                   const ExecutionContext& ec) {
    constexpr const char* kOp = "linear_swiglu column-parallel";
    detail::require_split_pair(ec, x, gate_up_weight, detail::SplitAxis::Output, kOp);
    // Both ranks are validated before either issues work, so a rejected pair enqueues nothing.
    std::array<Tensor, 2> destination{out[0], out[1]};
    std::array<std::size_t, 2> required{};
    for (std::size_t rank = 0; rank < 2; ++rank) {
        validate_linear_swiglu(x[rank], gate_up_weight[rank], destination[rank], policy);
        detail::require_rank_residency(
            ec, static_cast<int>(rank), x[rank].data, gate_up_weight[rank].payload, out[rank].data,
            "linear_swiglu column-parallel: rank arguments must reside on its device");
        required[rank] = linear_swiglu_workspace_capacity_bytes(
            gate_up_weight[rank].qtype, gate_up_weight[rank].n, gate_up_weight[rank].k, policy,
            x[rank].ne[1], x[rank].ne[1]);
    }
    detail::require_split_workspace(workspace, required, kOp);
    detail::for_each_rank(ec, [&](int rank) {
        const auto slot = static_cast<std::size_t>(rank);
        dispatch_linear_swiglu(x[slot], gate_up_weight[slot], destination[slot], policy,
                               workspace[slot], ec.dev[slot]->stream);
    });
}

void linear_swiglu_column_parallel(const std::array<Tensor, 2>& x,
                                   const std::array<Weight, 2>& gate_up_weight,
                                   const std::array<Tensor, 2>& out, const ExecutionContext& ec) {
    linear_swiglu_column_parallel(x, gate_up_weight, out, LinearPolicy::A16Only, {nullptr, nullptr},
                                  ec);
}

} // namespace ninfer::ops
