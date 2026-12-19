#include "ops/linear/q8/q8_shapes.h"

namespace ninfer::ops::detail {

// Mistral 5 (NemoChonk Nano) GDP input projection re-encoded as Q8 at load (--m5-gdp-q8):
// q|k|v|gate|decay|beta [9264, 3072] (one tp 2 rank) and [18528, 3072] (tp 1). Decode and MTP
// verification widths on the register-resident warp-row pipeline (one warp per row, every load of
// the row ahead of the first use); wider T on the sliced-K MMA and generic routes, as hidden 2048.
Q8Launch select_q8_m5_rows_k3072(std::int32_t tokens) {
    if (tokens <= 4) return launch_q8_a16_warp_row_r4_p12;
    if (tokens <= 8) return launch_q8_a16_warp_row_r4_p12_t8;
    if (tokens <= 16) return launch_q8_a16_sliced_r16_t16_w8_s2;
    if (tokens <= 32) return launch_q8_a16_sliced_r16_t32_w4_s2;
    return select_q8_generic(tokens);
}

} // namespace ninfer::ops::detail
