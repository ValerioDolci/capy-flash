#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/linear.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <span>

namespace ninfer::ops::detail {

// The plain Linear of the row-split K-quants (Q4, Q5, Q6): each format's source registers its
// shapes, and a shape is a table of the kernel instance behind every width.

using RowSplitLaunch = void (*)(const Tensor& x, const Weight& weight, Tensor& out,
                                cudaStream_t stream);

// The instance for the widths past the previous route's, `tokens` included.
struct RowSplitRoute {
    std::int32_t tokens;
    RowSplitLaunch launch;
};

inline constexpr std::int32_t kRowSplitAnyTokens = std::numeric_limits<std::int32_t>::max();

struct RowSplitShape {
    std::int32_t n = 0;
    std::int32_t k = 0;
    std::span<const RowSplitRoute> routes; // ascending; a width past the last one is refused
    std::int32_t token_step = 1;           // T is a multiple of this
    bool fewer_rows         = false;       // every row count below n, not n itself
};

[[nodiscard]] std::span<const RowSplitShape> q4_linear_shapes();
[[nodiscard]] std::span<const RowSplitShape> q5_linear_shapes();
[[nodiscard]] std::span<const RowSplitShape> q6_linear_shapes();

// The instance of a call; std::invalid_argument for a shape, width or policy without one.
[[nodiscard]] RowSplitLaunch select_rowsplit_launch(QType qtype, std::int32_t n, std::int32_t k,
                                                    std::int32_t tokens, LinearPolicy policy);

void rowsplit_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                       cudaStream_t stream);

} // namespace ninfer::ops::detail
