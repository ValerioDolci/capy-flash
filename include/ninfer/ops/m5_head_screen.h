#pragma once

// The leading logits of the Mistral 5 output head, for rounds whose sampler reads no others.
//
// Beside the BF16 head W [rows, K] stands a screen: every weight in 2 bits,
//   proxy[v,k] = step[v,k/64] * (code[v,k] - 1.5),  code in 0..3 = sign and |W| >= max|W| / 2,
// in tiles of 16 rows in the order of the tensor cores' fragments. head_f32_screened reads the
// screen (an eighth of W) for an approximate logit of every row, and W for the rows that can lead.
//
// The logits it returns are those of head_f32, bit for bit: a kept row is computed from W in
// head_f32's order of operations. Which rows are kept is a statistical choice. The screen's error
// on a row is a sum over K rounding errors, near normal with the deviation
// ||W[v] - proxy[v]|| * ||x|| / sqrt(K). Every group's step makes them orthogonal to its weights
// (step = sum W^2 / sum W (code - 1.5)): the rows that lead are aligned with x, and another step
// would shift their estimates by a part of their logit. An x dominated by a few values can still
// shift them. A row is kept when it comes within 4 of its own deviations of the value that the
// maxima of kHeadScreenTiles tiles reach.

#include "core/tensor.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops {

inline constexpr std::int32_t kHeadScreenColumns  = 8;     // most columns of one call
inline constexpr std::int32_t kHeadScreenTile     = 16;    // rows of a tile
inline constexpr std::int32_t kHeadScreenTiles    = 64;    // tile maxima at or above the cut
inline constexpr std::int32_t kHeadScreenListRows = 32768; // rows the peer list holds

struct HeadScreen {
    const void* weight  = nullptr; // BF16 [rows, K], the caller's
    const void* codes   = nullptr; // [rows / 16, K / 128, 32, 4] words of 2-bit codes
    const void* steps   = nullptr; // FP16 [rows, K / 64]
    const float* margin = nullptr; // FP32 [rows]: 4 deviations of the error at ||x|| = 1
    std::int32_t rows   = 0;
    std::int32_t k      = 0;
};

// Device bytes of the screen of a [rows, k] head (14.1 % of its BF16 bytes).
[[nodiscard]] std::size_t head_screen_bytes(std::int32_t rows, std::int32_t k);

// Builds the screen of `weight` (contiguous BF16 [rows, 3072] on the current device, rows a
// multiple of 16 and at least 1024) in `storage` (16-byte aligned, head_screen_bytes). Load time
// only: synchronous. The weight stays as it is and must outlive the screen.
[[nodiscard]] HeadScreen head_screen_build(const Weight& weight, void* storage);

// Transient device bytes of one call with `columns` columns.
[[nodiscard]] std::size_t head_screen_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                      std::int32_t columns);

// x BF16 [K, T], T <= kHeadScreenColumns. out[v + t * stride] (FP32) is head_f32's logit for all T
// columns of every row that can lead in one of them, and -inf for the other rows. `every` (a
// device-readable word, or null) nonzero at run time: every row. The rows stay in the workspace as
// a list for head_screen_publish.
void head_f32_screened(const HeadScreen& screen, const Tensor& x, float* out, std::int64_t stride,
                       void* workspace, const std::int32_t* every, cudaStream_t stream);

// Bytes of the host-pinned buffer that hands a peer's rows over.
[[nodiscard]] std::size_t head_screen_exchange_bytes(std::int32_t rows);

// The peer's side: `selected` FP32 [rows, T] = head_f32_screened's out with stride rows, and its
// workspace, into `exchange`; as a list, or whole when there are more than kHeadScreenListRows.
void head_screen_publish(const Tensor& selected, const void* workspace, std::int32_t k,
                         void* exchange, cudaStream_t stream);

// The receiver's side: out[v + t * stride] of the peer's rows, -inf for those it did not keep.
// `clear` first, which may run before the publish has completed; then `merge`.
void head_screen_clear(float* out, std::int64_t stride, std::int32_t rows, std::int32_t columns,
                       cudaStream_t stream);
void head_screen_merge(const void* exchange, float* out, std::int64_t stride, std::int32_t rows,
                       std::int32_t columns, cudaStream_t stream);

} // namespace ninfer::ops
