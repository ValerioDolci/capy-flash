#include "ops/linear/q8/q8_shapes.h"

namespace ninfer::ops::detail {

// Qwen4Exp dense Q8 problems at decode widths that keep the SIMT summation order (one warp per row,
// or the a|b shard's two warps per row) but take the register-resident warp-row pipeline at
// T <= 4 (q8_a16_warp_row.cuh): outputs are bit-identical to the SIMT routes they replace. The
// one-warp-per-row problems keep that pipeline up to T = 8 (the verification widths of MTP K = 4
// to 7), a token column keeping its bits; wider T takes the generic routes.

// K = 2560 row projections: GDN q|k|v|z (TP1 and the TP2 shard), shared-expert gate|up, the PLE
// key/value parent and the MTP stem.
Q8Launch select_q8_qwen4_rows_k2560(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_warp_row_r4_p10;
    if (tokens <= 8) return launch_q8_a16_warp_row_r4_p10_t8;
    return select_q8_generic(tokens);
}

// Shared-expert down [2560, 640].
Q8Launch select_q8_qwen4_n2560_k640(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_warp_row_r4_p3;
    if (tokens <= 8) return launch_q8_a16_warp_row_r4_p3_t8;
    return select_q8_generic(tokens);
}

// GDN a|b TP2 shard [48, 2560]: two warps per row, as the low-rank SIMT route. At T = 5..16 that
// SIMT route itself (4 token columns per CTA, the warp-row bits), so a token column gets the bits
// of T = 4 at every decoding and verification width from 1 to 16.
Q8Launch select_q8_qwen4_n48_k2560(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_warp_row_r2_w2_p5;
    if (tokens <= 16) return launch_q8_a16_simt_r4_t4_w2_g16_s2;
    return select_q8_few_rows_wide_k(tokens);
}

// Hidden 2048 (Qwen4-35B-A3B), on the schedules of the K = 2560 rows and of the Flash-Next shared
// expert's down [2560, 640] up to T = 8. From T = 9 to 32 (rounds of several requests) the sliced-K
// MMA routes, nearly flat in T, outrun both the warp-row pipeline and the generic routes; a token
// column there has the MMA bits, not those of T <= 8. K = 2048 row projections: the shared-expert
// gate|up [1024, 2048], the tp 2 row half of the attention and GDN output and the MTP stem
// [2048, 2048], and the tp 2 shard of the GDN q|k|v|z [6144, 2048].
Q8Launch select_q8_qwen4_rows_k2048(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_warp_row_r4_p8;
    if (tokens <= 8) return launch_q8_a16_warp_row_r4_p8_t8;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s2;
    return select_q8_generic(tokens);
}

// Shared-expert down [2048, 512].
Q8Launch select_q8_qwen4_n2048_k512(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_warp_row_r4_p2;
    if (tokens <= 8) return launch_q8_a16_warp_row_r4_p2_t8;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s2;
    return select_q8_generic(tokens);
}

} // namespace ninfer::ops::detail
