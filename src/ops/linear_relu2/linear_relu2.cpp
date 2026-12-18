// ninfer::ops - linear_relu2 wrapper: validates the public contract, then launches.
#include "ninfer/ops/linear_relu2.h"

#include "ops/common/validate.h"
#include "ops/linear/mxfp8/mxfp8_operands.h"
#include "ops/linear_relu2/launch.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr const char* kOp = "linear_relu2";

struct Problem {
    std::int32_t n;
    std::int32_t k;
};

// Mistral 5 Nano: shared expert up (one rank at TP1 | TP2), dense FFN up (TP1 | TP2).
constexpr std::array kProblems{Problem{4096, 3072}, Problem{2048, 3072}, Problem{12288, 3072},
                               Problem{6144, 3072}};

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(kOp) + ": " + message); }
}

void require_problem(std::int32_t n, std::int32_t k) {
    for (const Problem& problem : kProblems) {
        if (problem.n == n && problem.k == k) { return; }
    }
    throw std::invalid_argument(std::string(kOp) + ": unsupported shape");
}

void require_weight(const Weight& w) {
    require(w.qtype == QType::MXFP8_E4M3FN_G32_UE8M0 && w.layout == QuantLayout::BlockScaleK32 &&
                w.scale_dtype == DType::U8 && w.group_size == 32 && w.qhigh == nullptr,
            "weight must be MXFP8_E4M3FN_G32_UE8M0 in BlockScaleK32 with UE8M0 (U8) scales");
    require(w.k % 32 == 0 && w.padded_shape[1] == w.k && (w.k / 32) % 4 == 0,
            "K must be a multiple of 128 without padding");
    require(detail::aligned_to(w.qdata, 16) && detail::aligned_to(w.scales, 4),
            "code plane must be 16-byte and scale plane 4-byte aligned");
}

} // namespace

std::size_t linear_relu2_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t min_tokens,
                                         std::int32_t max_tokens) {
    require(min_tokens >= 1 && max_tokens >= min_tokens, "invalid token interval");
    require_problem(n, k);
    return 0;
}

void linear_relu2(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& workspace,
                  cudaStream_t stream) {
    (void)workspace;
    require_problem(w.n, w.k);
    require_weight(w);
    const std::int32_t tokens = x.ne[1];
    require(tokens >= 1, "T must be positive");
    require(x.dtype == DType::BF16 && x.data != nullptr && x.is_contiguous() && x.ne[0] == w.k &&
                x.ne[2] == 1 && x.ne[3] == 1 && detail::aligned_to(x.data, 16),
            "x must be contiguous 16-byte aligned BF16 [K,T]");
    require(out.dtype == DType::BF16 && out.data != nullptr && out.is_contiguous() &&
                out.ne[0] == w.n && out.ne[1] == tokens && out.ne[2] == 1 && out.ne[3] == 1 &&
                detail::aligned_to(out.data, 16),
            "out must be contiguous 16-byte aligned BF16 [N,T]");
    require(!detail::overlaps(out, x), "out must not overlap x");
    const std::size_t codes  = static_cast<std::size_t>(w.n) * w.k;
    const std::size_t scales = static_cast<std::size_t>(w.n) * (w.k / 32);
    require(!detail::overlaps(out.data, out.bytes(), w.qdata, codes) &&
                !detail::overlaps(out.data, out.bytes(), w.scales, scales),
            "out must not overlap the weight planes");
    detail::linear_relu2_mxfp8_launch(detail::mxfp8_linear_operands(x, w), out, stream);
}

} // namespace ninfer::ops
