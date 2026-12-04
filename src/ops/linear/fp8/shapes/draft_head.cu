#include "ops/linear/fp8/fp8_shape_families.cuh"

namespace ninfer::ops::detail {
// Draft proposal heads at hidden 5120: row blocks of the [248320, 5120] output head (or its tp 2
// half) at T = 1, on the T = 1 GEMV schedule of the attention q|k|gate|v family (two rows per
// warp, 16 rows per CTA; K is the schedule's static 5120, the row count a run-time value).
void launch_fp8_draft_head_rows(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream) {
    fp8_linear_a16_gemv<Fp8N7168K5120, fp8_attn_qkgv::Gemv>(x, weight, out, stream);
}
} // namespace ninfer::ops::detail
