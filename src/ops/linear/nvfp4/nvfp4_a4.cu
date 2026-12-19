#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

// The quantizer of `x` [K, T], or with SwiGlu that of u = silu_mul(x[0, K), x[K, 2K)) from x
// [2K, T] (nvfp4_a4_swiglu_quantize_kernel).
template <class ActivationGeometry, bool SwiGlu = false>
void launch_quantize_exact(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                           Nvfp4ScaleLayout layout, cudaStream_t stream) {
    const std::int32_t tokens = x.ne[1];
    constexpr int kThreads    = 256;
    const auto* input         = static_cast<const __nv_bfloat16*>(x.data);
    // The tiled plane is allocated and addressed over whole tiles, so its launch has to reach the
    // padding of the last one; the row-major plane stops at the real token count.
    const std::int32_t written_tokens =
        layout != Nvfp4ScaleLayout::RowMajor ? nvfp4_a4_padded_tokens(tokens, layout) : tokens;
    const std::int32_t tasks = written_tokens * ActivationGeometry::kGroupsPerRow;
    const int blocks         = (tasks + kThreads - 1) / kThreads;
    const auto launch        = [&]<Nvfp4ScaleLayout Layout>() {
        if constexpr (SwiGlu) {
            nvfp4_a4_swiglu_quantize_kernel<ActivationGeometry, kThreads, Layout>
                <<<blocks, kThreads, 0, stream>>>(input, workspace.codes, workspace.scales, tokens,
                                                         written_tokens, weight.input_scale_divisor);
        } else {
            nvfp4_a4_quantize_kernel<ActivationGeometry, kThreads, Layout>
                <<<blocks, kThreads, 0, stream>>>(input, workspace.codes, workspace.scales, tokens,
                                                         written_tokens, weight.input_scale_divisor);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    // The tiled plane exists only for a K whose group count divides into whole tiles. Registered
    // Ks all do; gating the instantiation keeps a future K that does not out of a hard compile
    // error and into a runtime message.
    if constexpr (ActivationGeometry::kGroupsPerRow % kNvfp4ScaleTileGroups == 0) {
        if (layout != Nvfp4ScaleLayout::RowMajor) {
            if (layout == Nvfp4ScaleLayout::Tiled128) {
                launch.template operator()<Nvfp4ScaleLayout::Tiled128>();
            } else {
                launch.template operator()<Nvfp4ScaleLayout::Tiled256>();
            }
            return;
        }
    } else if (layout != Nvfp4ScaleLayout::RowMajor) {
        throw std::invalid_argument("nvfp4 A4 tiled scales need K groups in whole tiles");
    }
    launch.template operator()<Nvfp4ScaleLayout::RowMajor>();
}

// The tiled layout writes the padding of the last tile, so it needs a plane allocated over the
// padded token count. Checked here, where the layout is acted on, rather than trusted to each
// caller.
void require_quantize_workspace(std::int32_t tokens, const Weight& weight,
                                Nvfp4A4Workspace workspace, Nvfp4ScaleLayout layout) {
    if (workspace.codes == nullptr || workspace.scales == nullptr) {
        throw std::invalid_argument("nvfp4 A4 requires caller workspace");
    }
    if (layout != Nvfp4ScaleLayout::RowMajor) {
        const std::size_t needed =
            static_cast<std::size_t>(nvfp4_a4_padded_tokens(tokens, layout)) *
            (static_cast<std::size_t>(weight.k) / 16);
        if (workspace.scale_bytes < needed) {
            throw std::invalid_argument(
                "nvfp4 A4 tiled scales need a plane allocated over whole token tiles");
        }
    }
}

} // namespace

void launch_nvfp4_a4_quantize(const Tensor& x, const Weight& weight, Nvfp4A4Workspace workspace,
                              Nvfp4ScaleLayout layout, cudaStream_t stream) {
    require_quantize_workspace(x.ne[1], weight, workspace, layout);
    switch (weight.k) {
    case Nvfp4Activation5120Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation5120Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation6144Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation6144Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation17408Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation17408Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation8704Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation8704Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation3072Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation3072Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation14336Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation14336Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation7168Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation7168Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation6656Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation6656Geometry>(x, weight, workspace, layout, stream);
        return;
    case Nvfp4Activation9984Geometry::kInputRows:
        launch_quantize_exact<Nvfp4Activation9984Geometry>(x, weight, workspace, layout, stream);
        return;
    default:
        throw std::invalid_argument("nvfp4 A4 quantize: unsupported K");
    }
}

void launch_nvfp4_a4_swiglu_quantize(const Tensor& gate_up, const Weight& weight,
                                     Nvfp4A4Workspace workspace, Nvfp4ScaleLayout layout,
                                     cudaStream_t stream) {
    require_quantize_workspace(gate_up.ne[1], weight, workspace, layout);
    if (weight.k != Nvfp4Activation9984Geometry::kInputRows ||
        gate_up.ne[0] != 2 * Nvfp4Activation9984Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 A4 SwiGLU quantize: unsupported K");
    }
    launch_quantize_exact<Nvfp4Activation9984Geometry, true>(gate_up, weight, workspace, layout,
                                                             stream);
}

} // namespace ninfer::ops::detail
