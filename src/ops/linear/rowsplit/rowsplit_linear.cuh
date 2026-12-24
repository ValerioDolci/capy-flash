#pragma once

// The entries of a RowSplitRoute table: a schedule as a plain Linear, BF16 columns out.

#include "ops/linear/rowsplit/rowsplit_dispatch.h"
#include "ops/linear/rowsplit/rowsplit_mma_launch.cuh"
#include "ops/linear/rowsplit/rowsplit_simt_launch.cuh"
#include "ops/linear/rowsplit/rowsplit_sliced_k_launch.cuh"

namespace ninfer::ops::detail::rowsplit_linear {

inline LinearBf16Output output(Tensor& out) {
    return {static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
}

template <class Schedule>
void simt(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_rowsplit_a16_simt<Schedule>(
        rowsplit_linear_operands<typename Schedule::Format>(x, weight), output(out),
        LinearIdentityEpilogue{}, stream);
}

template <class Schedule>
void mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_rowsplit_a16_mma<Schedule>(
        rowsplit_linear_operands<typename Schedule::Format>(x, weight), output(out),
        LinearIdentityEpilogue{}, stream);
}

// Complete and partial column tiles favor different warp mappings.
template <class Complete, class Partial>
void mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    static_assert(Complete::kBlockTokens == Partial::kBlockTokens);
    if (x.ne[1] % Complete::kBlockTokens == 0) {
        mma<Complete>(x, weight, out, stream);
    } else {
        mma<Partial>(x, weight, out, stream);
    }
}

template <class Schedule>
void sliced_k(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_rowsplit_a16_sliced_k_mma<Schedule>(
        rowsplit_linear_operands<typename Schedule::Format>(x, weight), output(out),
        LinearIdentityEpilogue{}, stream);
}

} // namespace ninfer::ops::detail::rowsplit_linear
