#pragma once

// The Inkling 2 vision tower (component `vision`, VisionConfig, VisionParameters): one image's
// patch rows to its merged embeddings, on the rank that holds the tower. With P patches, Hv the
// tower's width, m the merge and BF16 rounding at every Op's output:
//
//   x[:, 0]  = class_embedding + cls_position_embedding
//   x[:, 1:] = patch_embedding · patches + posemb      (posemb: the position table resampled to the
//                                                     image's grid, added in FP32, one rounding)
//   x        = layer_norm(x, pre_norm)
//   per block:
//     h = layer_norm(x, norm1); q|k|v = qkv · h + qkv_bias
//     rope_axial_2d(q, k); a = attention of every row over the image's 1 + P rows
//     x = x + bf16(layer_scale1 ⊙ (output · a + output_bias))
//     h = layer_norm(x, norm2); u = gelu(fc1 · h + fc1_bias)
//     x = x + bf16(layer_scale2 ⊙ (fc2 · u + fc2_bias))
//   merged   = merger_fc2 · gelu(merger_fc1 · x[:, 1:] as [m² Hv, P / m²])        BF16 [H, P / m²]
//
// Every bias is added in the projection's FP32 accumulator before its one rounding. The
// LayerNorms take VisionConfig::layer_norm_eps and both GELUs are exact (erf), as the checkpoint's
// configuration states.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/inkling2/config.h"
#include "models/inkling2/execution/parameters.h"
#include "models/inkling2/program/vision_control.h"
#include "models/vision/prefill_session.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace ninfer::models::inkling2::execution {

// Validation taps of an executing tower (a driver's dumps): the rows BF16 [Hv, 1 + P] after the
// embeddings ("embed", the class token in column 0), after pre_norm ("pre_norm") and after each
// block ("block", `block` its index from 0), and the merged embeddings BF16 [H, P / m²]
// ("merged"). capture() runs once the stage's Ops are enqueued on `stream`, the tower's device
// current.
class VisionTap {
public:
    virtual ~VisionTap()                      = default;
    virtual void capture(std::string_view stage, std::int32_t block, const Tensor& value,
                         cudaStream_t stream) = 0;
};

// The encoding rank's Vision regions for images of up to `max_merged_tokens` merged tokens in a
// workspace whose first `general_capacity_bytes` the forward uses: the item's handoff past that
// prefix and past the merger's input, which the last projection reads while it writes the
// handoff; the encode itself overlays the prefix and may run past the handoff, which it writes
// last.
[[nodiscard]] vision::WorkspacePlan plan_vision_workspace(const VisionConfig& config,
                                                          std::uint32_t max_merged_tokens,
                                                          std::size_t general_capacity_bytes);

// Encodes one image: `patches` are its BF16 rows [P, 3 patch²] in the order of `control`, `output`
// is the item's handoff BF16 [H, P / m²] in `workspace` planned by `plan`; on `stream`, with the
// tower's device current. The tables of `control` and the patch rows, pageable host memory, are
// copied when it returns.
void encode_image(const VisionConfig& config, const VisionParameters& parameters,
                  const VisionItemControl& control, std::span<const std::uint16_t> patches,
                  Tensor& output, DeviceSpan workspace, const vision::WorkspacePlan& plan,
                  cudaStream_t stream, VisionTap* tap = nullptr);

} // namespace ninfer::models::inkling2::execution
