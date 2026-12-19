#include "ninfer/ops/glimmer_head.h"

#include "ops/common/validate.h"
#include "ops/glimmer/head/launch.h"
#include "ops/linear/nvfp4/nvfp4_format.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

using detail::aligned_to;
using detail::kGlimmerEmbeddingRow;
using detail::kGlimmerHeadRowsTp1;
using detail::kGlimmerHeadRowsTp2;
using detail::kGlimmerHidden;
using detail::overlaps;

[[noreturn]] void reject(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

bool matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t columns) {
    return t.data != nullptr && t.dtype == dtype && t.ne[0] == rows && t.ne[1] == columns &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous();
}

bool registered_head_rows(std::int32_t rows) {
    return rows == kGlimmerHeadRowsTp2 || rows == kGlimmerHeadRowsTp1;
}

} // namespace

void glimmer_embedding_nvfp4(const Tensor& ids, const Tensor& table, float global_scale,
                             bool normalize, float eps, Tensor& out, cudaStream_t stream) {
    constexpr const char* kOp  = "glimmer_embedding_nvfp4";
    const std::int32_t columns = ids.ne[0];
    if (columns < 1 || !matrix(ids, DType::I32, columns, 1))
        reject(kOp, "ids must be contiguous I32 [C] with C >= 1");
    if (table.data == nullptr || table.dtype != DType::U8 || table.ne[0] != kGlimmerEmbeddingRow ||
        table.ne[1] < 1 || table.ne[2] != 1 || table.ne[3] != 1 || !table.is_contiguous() ||
        !aligned_to(table.data, 16))
        reject(kOp, "table must be 16-byte aligned contiguous U8 [3744, V] (K = 6656)");
    if (!matrix(out, DType::BF16, kGlimmerHidden, columns))
        reject(kOp, "out must be contiguous BF16 [6656, C]");
    if (!std::isfinite(global_scale)) reject(kOp, "global_scale must be finite");
    if (normalize && !(std::isfinite(eps) && eps > 0.0F))
        reject(kOp, "eps must be finite and positive");
    if (overlaps(out, ids) || overlaps(out, table)) reject(kOp, "out overlaps an input");
    detail::launch_glimmer_embedding_nvfp4(
        static_cast<const std::int32_t*>(ids.data), static_cast<const std::uint8_t*>(table.data),
        global_scale, normalize, eps, static_cast<__nv_bfloat16*>(out.data), columns, stream);
}

void glimmer_head(const Tensor& x, const Weight& head, const GlimmerHeadParams& params,
                  WorkspaceArena&, Tensor& out, cudaStream_t stream) {
    constexpr const char* kOp = "glimmer_head";
    const auto planes         = detail::validate_nvfp4_weight(head, kOp);
    if (!registered_head_rows(head.n) || head.k != kGlimmerHidden)
        reject(kOp, "head must be [101120 or 202240, 6656]");
    const std::int32_t columns = x.ne[1];
    if (columns < 1 || !matrix(x, DType::BF16, kGlimmerHidden, columns) || !aligned_to(x.data, 16))
        reject(kOp, "x must be 16-byte aligned contiguous BF16 [6656, C] with C >= 1");
    const bool capped = params.epilogue == GlimmerHeadEpilogue::CappedF32;
    if (!capped && params.epilogue != GlimmerHeadEpilogue::RawBf16) reject(kOp, "unknown epilogue");
    if (!matrix(out, capped ? DType::FP32 : DType::BF16, head.n, columns))
        reject(kOp, capped ? "out must be contiguous FP32 [Vr, C]"
                           : "out must be contiguous BF16 [Vr, C]");
    if (params.valid_rows < 1 || params.valid_rows > head.n)
        reject(kOp, "valid_rows must be in [1, Vr]");
    if (!std::isfinite(params.multiplier)) reject(kOp, "multiplier must be finite");
    if (!std::isfinite(params.softcap) || params.softcap < 0.0F)
        reject(kOp, "softcap must be finite and nonnegative");
    if (!capped && params.softcap != 0.0F) reject(kOp, "RawBf16 takes no soft cap");
    if (overlaps(out, x) || overlaps(out.data, out.bytes(), head.qdata, planes.code_plane_bytes) ||
        overlaps(out.data, out.bytes(), head.scales, planes.scale_plane_bytes))
        reject(kOp, "out overlaps an input");
    detail::launch_glimmer_head(x, head, params, out, stream);
}

std::size_t glimmer_head_workspace_bytes(std::int32_t rows, std::int32_t min_tokens,
                                         std::int32_t max_tokens) {
    if (!registered_head_rows(rows))
        throw std::invalid_argument("glimmer_head workspace: rows must be 101120 or 202240");
    if (min_tokens < 1 || max_tokens < min_tokens)
        throw std::invalid_argument("glimmer_head workspace: invalid token interval");
    return 0;
}

} // namespace ninfer::ops
