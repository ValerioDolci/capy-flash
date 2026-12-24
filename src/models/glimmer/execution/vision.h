#pragma once

// Muse Glimmer's image tower (component `vision`, VisionConfig): one image's patch rows to its
// merged embeddings, on the rank that encodes. The weights stream from page-locked host memory
// (vision/weight_stream.h). The stages: the patch embedding; per block its attention, its fc1 and
// its fc2; the adapter's fc1, its fc2 and the projection. The blocks are encoder_block.h's.
//
// With P patches in the tower's order (vision_layout.h), Hv the tower width and BF16 rounding at
// every Op's output:
//
//   x = layer_norm(patch_embedding · patches + posemb, pre_norm)              BF16 [Hv, P]
//   per block:
//     h = layer_norm(x, norm1); q|k|v = qkv · h + qkv_bias
//     rope(q, k) at (column, row); a = attention of every patch over its window, or in the global
//     layers (VisionConfig::global) over the image's P patches
//     x = x + (output · a + output_bias)
//     h = layer_norm(x, norm2); x = x + (fc2 · gelu(fc1 · h + fc1_bias) + fc2_bias)
//   m = layer_norm(x, post_norm) viewed [4 Hv, P / 4], its blocks put in raster order
//   embeddings = rms_norm(projection · gelu(adapter_fc2 · gelu(adapter_fc1 · m)))  BF16 [H, P / 4]
//
// Every bias is added in the projection's FP32 accumulator before its one rounding; posemb is
// added in FP32 to the patch embedding's BF16 output. The GELUs are exact (erf). The last norm has
// no weight and takes the Text norms' epsilon: the embeddings take the place of the Text
// component's normalized token embeddings.

#include "core/arena.h"
#include "core/tensor.h"
#include "models/glimmer/vision_config.h"
#include "models/glimmer/vision_layout.h"
#include "models/vision/prefill_session.h"
#include "models/vision/weight_stream.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer::execution {

// BF16 words in page-locked host memory: a LayerNorm's [Hv] weight and bias, a projection and
// its bias.
struct VisionHostPair {
    const void* weight = nullptr;
    const void* bias   = nullptr;
};

struct VisionHostLayer {
    VisionHostPair norm1;
    VisionHostPair qkv;    // [3 Hv, Hv], q|k|v rows
    VisionHostPair output; // [Hv, Hv]
    VisionHostPair norm2;
    VisionHostPair fc1; // [F, Hv]
    VisionHostPair fc2; // [Hv, F]
};

// The tower's words (weights.h).
struct VisionHostWeights {
    const void* patch_embedding    = nullptr;
    const void* position_embedding = nullptr;
    VisionHostPair pre_norm;
    std::vector<VisionHostLayer> layers;
    VisionHostPair post_norm;
    const void* adapter_fc1 = nullptr;
    const void* adapter_fc2 = nullptr;
    const void* projection  = nullptr;
};

// Validation taps (a driver's dumps), columns in the tower's order: "patch_embed" BF16 [Hv, P]
// with the position embedding, "pre_norm" [Hv, P], "block" [Hv, P] after each block (`block` its
// index); in raster order "merged" [4 Hv, P / 4] after post_norm and "output" [H, P / 4].
// capture() runs once the stage's Ops are enqueued on `stream`.
class VisionTap {
public:
    virtual ~VisionTap()                      = default;
    virtual void capture(std::string_view stage, std::int32_t block, const Tensor& value,
                         cudaStream_t stream) = 0;
};

// The encoding rank's regions for images of up to `max_merged_tokens` merged tokens in a workspace
// whose first `general_capacity_bytes` the forward uses: the encode overlays that prefix and may
// run past the handoff, which it writes last.
[[nodiscard]] vision::WorkspacePlan plan_vision_workspace(const VisionConfig& config,
                                                          std::uint32_t max_merged_tokens,
                                                          std::size_t general_capacity_bytes);

// The encoder of one device. Not thread-safe; one image at a time.
class VisionEncoder {
public:
    explicit VisionEncoder(int device) : weights_(device) {}

    // Encodes one image: `patches` its BF16 rows [P, 2 * 3 p²] in the tower's order (host memory
    // the caller keeps until the stream passes the encode), `output` the item's handoff BF16
    // [H, P / 4] in `workspace` planned by `plan`, `text_norm_eps` the last norm's epsilon; on
    // `stream`, the device current. `layout` may go when it returns.
    void encode_image(const VisionConfig& config, const VisionHostWeights& weights,
                      const VisionLayout& layout, std::span<const std::uint16_t> patches,
                      float text_norm_eps, Tensor& output, DeviceSpan workspace,
                      const vision::WorkspacePlan& plan, cudaStream_t stream,
                      VisionTap* tap = nullptr);

private:
    vision::WeightStream weights_;
};

} // namespace ninfer::models::glimmer::execution
