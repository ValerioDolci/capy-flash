#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "ninfer/ops/glimmer_head.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail {

// The registered problems: the embedding row width and the head's K and per-device row counts.
inline constexpr std::int32_t kGlimmerHidden       = 6656;
inline constexpr std::int32_t kGlimmerEmbeddingRow = kGlimmerHidden / 2 + kGlimmerHidden / 16;
inline constexpr std::int32_t kGlimmerHeadRowsTp2  = 101120;
inline constexpr std::int32_t kGlimmerHeadRowsTp1  = 202240;

void launch_glimmer_embedding_nvfp4(const std::int32_t* ids, const std::uint8_t* table,
                                    float global_scale, bool normalize, float eps,
                                    __nv_bfloat16* out, std::int32_t columns, cudaStream_t stream);

void launch_glimmer_head(const Tensor& x, const Weight& head, const GlimmerHeadParams& params,
                         Tensor& out, cudaStream_t stream);

} // namespace ninfer::ops::detail
