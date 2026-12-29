#pragma once

// The leading logits of the Mistral 5 output head, exactly, for callers that read no others.
//
// Beside the split head (ops/split_bf16.h) stands a screen of 72 bytes a row. head_f32_screened
// reads the head's high plane, 8 of its 12 bits a weight, for a bound no logit can exceed, and both
// planes only for the rows whose bound reaches the cut. With W = weight / scale of a row, E its
// high plane alone, and the row's positions in 64 groups g:
//
//   logit[v,t] <= scale[v] * (sum_k E[v,k] x[k,t] + sum_g norm[v,g] ||x_g||)       (Cauchy-Schwarz)
//   norm[v,g]  >= ||W_g - E_g|| + 2^-13 (||W_g|| + ||E_g||)
//
// The second term of the norm covers the rounding of both sums: head_f32's chains round a term at
// most 101 times by 2^-24; the tensor cores at most 17 times a product of 16 terms, 32 products one
// after the other, taken as 2^-23 each: 2^-13 = 2048 * 2^-24 exceeds 1088 + 101 + the last sums.
//
// The cut of a column comes from the exact logits of the rows with the largest bounds, one in each
// of kHeadScreenTiles tiles: their n-th best is no larger than the head's n-th best.

#include "core/tensor.h"
#include "ninfer/ops/split_bf16.h"

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace ninfer::ops {

inline constexpr std::int32_t kHeadScreenColumns  = 32;    // most columns of one call
inline constexpr std::int32_t kHeadScreenTile     = 16;    // rows of a tile
inline constexpr std::int32_t kHeadScreenTiles    = 64;    // tiles that vote on a column's cut
inline constexpr std::int32_t kHeadScreenSampled  = 20;    // the most candidates sample() keeps
inline constexpr std::int32_t kHeadScreenListRows = 32768; // most rows the peer list holds

struct HeadScreen {
    SplitBf16 weight;                    // the caller's
    const std::uint8_t* norms = nullptr; // [rows, 64]: norm[v,g] / step[v], rounded up
    const float2* scales      = nullptr; // [rows]: scale, scale * step

    // Rows [first, first + count), first a multiple of kHeadScreenTile.
    [[nodiscard]] HeadScreen slice(std::int32_t first, std::int32_t count) const {
        return {weight.slice(first, count), norms + std::ptrdiff_t{64} * first, scales + first};
    }
};

// What the caller reads of a column.
enum class HeadLeading : std::int32_t {
    Argmax, // the largest finite logit, the lowest row among equals (greedy_argmax_f32)
    Sampled // that, and the first kHeadScreenSampled rows as sample() orders the BF16 logits
};

// Device bytes of the screen of a [rows, K] head.
[[nodiscard]] std::size_t head_screen_bytes(std::int32_t rows);

// Builds the screen of `weight` ([rows, 3072], rows a multiple of kHeadScreenTile) in `storage`
// (256-byte aligned, head_screen_bytes). Load time only: synchronous on the current
// device. The planes must outlive the screen.
[[nodiscard]] HeadScreen head_screen_build(const SplitBf16& weight, void* storage);

// Transient device bytes of one call with `columns` columns over `rows` rows.
[[nodiscard]] std::size_t head_screen_workspace_bytes(std::int32_t rows, std::int32_t columns);

/**
 * Op: the leading logits of the output head
 *
 * Math / indexing (v < V = screen.weight.n, t < T = x.ne[1]):
 *   out[v + t * stride] = head_f32's logit, bit for bit, for every t, of each row v that `leading`
 *   may read in some column; -inf for the other rows.
 *
 * Supported domain:
 *   x contiguous BF16 [3072,T], 16-byte aligned, T <= kHeadScreenColumns, any values; out FP32 with
 *   stride >= V. `every`: a device-readable word, or null; nonzero at run time, every row is
 *   scored.
 *
 * Numeric:
 *   Exact: the rows left out cannot be read. How many more than the leading ones are scored
 *   depends on x and is not part of the contract.
 *
 * Effects:
 *   Writes rows [0, V) of each column of out. The scored rows stay listed in `workspace`
 *   (head_screen_workspace_bytes, 256-byte aligned) for head_screen_publish.
 *
 * Execution:
 *   Stream ordered on `stream`, CUDA Graph capturable.
 */
void head_f32_screened(const HeadScreen& screen, const Tensor& x, HeadLeading leading, float* out,
                       std::int64_t stride, void* workspace, const std::int32_t* every,
                       cudaStream_t stream);

// Bytes of the host-pinned buffer that hands a peer's scored rows over.
[[nodiscard]] std::size_t head_screen_exchange_bytes(std::int32_t rows, std::int32_t columns);

// The peer's side: `selected` FP32 [rows, T] = head_f32_screened's out with stride rows, and its
// workspace, into `exchange`; as a list, or whole when the list would not be shorter.
void head_screen_publish(const Tensor& selected, const void* workspace, void* exchange,
                         cudaStream_t stream);

// The receiver's side: out[v + t * stride] of the peer's rows, -inf for those it did not score.
// `clear` first, which may run before the publish has completed; then `merge`.
void head_screen_clear(float* out, std::int64_t stride, std::int32_t rows, std::int32_t columns,
                       cudaStream_t stream);
void head_screen_merge(const void* exchange, float* out, std::int64_t stride, std::int32_t rows,
                       std::int32_t columns, cudaStream_t stream);

} // namespace ninfer::ops
