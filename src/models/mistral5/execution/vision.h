#pragma once

// Mistral 5's vision tower (Pixtral; component `vision`, VisionConfig): one image's patch rows to
// its merged embeddings, on the rank that encodes. The weights stay in page-locked host memory and
// stream through two slots of the encode workspace, one stage (the patch embedding; per block its
// attention, its gate|up and its down; the merger; the adapter) at a time: a copy stream fills the
// next stage's slot while the tower's stream computes the current one, so the tower holds no VRAM
// between images.
//
// With P patches (rows r, columns c of the image's patch grid, in merge-block order: the 2x2 blocks
// in raster order, inside a block (0,0),(0,1),(1,0),(1,1)), Hv the tower width, BF16 rounding at
// every Op's output:
//
//   x = rmsnorm(patch_conv · patches, ln_pre)                                  BF16 [Hv, P]
//   per block:
//     h = rmsnorm(x, attention_norm); q|k|v = qkv · h
//     rope_pixtral_2d(q, k); a = attention of every patch over the image's P patches
//     x = x + output · a
//     h = rmsnorm(x, ffn_norm); x = x + down · (silu(gate · h) ⊙ (up · h))
//   m = merger · rmsnorm(x, pre_norm) viewed [4 Hv, P / 4]     (the merger's columns are stored in
//                                                              that block-row order, see weights.h)
//   embeddings = adapter_out · gelu_tanh(adapter_in · m)                     BF16 [H, P / 4]
//
// The norms take VisionConfig::norm_eps; the adapter's GELU is the tanh approximation
// (params.json projector_gelu_tanh_approximate).

#include "core/arena.h"
#include "core/tensor.h"
#include "models/mistral5/vision_config.h"
#include "models/vision/prefill_session.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5::execution {

// One block's BF16 words in page-locked host memory: attention_norm [Hv], qkv [3 Hv, Hv] (q|k|v
// rows), output [Hv, Hv], ffn_norm [Hv], gate_up [2 F, Hv] (gate rows, then up rows), down [Hv, F].
struct VisionHostLayer {
    const void* attention_norm = nullptr;
    const void* qkv            = nullptr;
    const void* output         = nullptr;
    const void* ffn_norm       = nullptr;
    const void* gate_up        = nullptr;
    const void* down           = nullptr;
};

// The tower's BF16 words in page-locked host memory: patch_conv [Hv, 3 p²] (the convolution's
// [Hv, 3, p, p]), ln_pre [Hv], the blocks, pre_norm [Hv], merger [Hv, 4 Hv] (block-row order),
// adapter_in [H, Hv], adapter_out [H, H].
struct VisionHostWeights {
    const void* patch_conv = nullptr;
    const void* ln_pre     = nullptr;
    std::vector<VisionHostLayer> layers;
    const void* pre_norm    = nullptr;
    const void* merger      = nullptr;
    const void* adapter_in  = nullptr;
    const void* adapter_out = nullptr;
};

// Validation taps (a driver's dumps): "patch_embed" BF16 [Hv, P] before ln_pre, "ln_pre" [Hv, P],
// "block" [Hv, P] after each block (`block` its index), "merged" [Hv, P/4] after the merger and
// "output" [H, P/4]. capture() runs once the stage's Ops are enqueued on `stream`.
class VisionTap {
public:
    virtual ~VisionTap()                      = default;
    virtual void capture(std::string_view stage, std::int32_t block, const Tensor& value,
                         cudaStream_t stream) = 0;
};

// The (row, column) of every patch in merge-block order, axis-major I32 [P, 2]: entry t is the
// row, entry P + t the column. `rows` and `columns` are even.
[[nodiscard]] std::vector<std::int32_t> vision_patch_positions(std::int32_t rows,
                                                               std::int32_t columns);

// The encoding rank's regions for images of up to `max_merged_tokens` merged tokens in a workspace
// whose first `general_capacity_bytes` the forward uses (see Inkling 2's plan_vision_workspace).
// `handoff_tokens` > 0: a multi-item handoff of that many merged tokens past the encode region
// (vision::reserve_multi_item_handoff), for several images per prefill chunk.
[[nodiscard]] vision::WorkspacePlan plan_vision_workspace(const VisionConfig& config,
                                                          std::uint32_t max_merged_tokens,
                                                          std::size_t general_capacity_bytes,
                                                          std::uint32_t handoff_tokens = 0);

// The encoder of one device: its copy stream and the slots' events. Not thread-safe; one image at
// a time.
class VisionEncoder {
public:
    explicit VisionEncoder(int device);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&)            = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    // Encodes one image of `rows` x `columns` patches: `patches` its BF16 rows [P, 3 p²] in
    // merge-block order (host memory the caller keeps until the stream passes the encode), `output`
    // the item's handoff BF16 [H, P / 4] in `workspace` planned by `plan`; on `stream`, the device
    // current.
    void encode_image(const VisionConfig& config, const VisionHostWeights& weights,
                      std::int32_t rows, std::int32_t columns,
                      std::span<const std::uint16_t> patches, Tensor& output, DeviceSpan workspace,
                      const vision::WorkspacePlan& plan, cudaStream_t stream,
                      VisionTap* tap = nullptr);

private:
    int device_               = 0;
    cudaStream_t copy_stream_ = nullptr;
    cudaEvent_t copied_[2]    = {nullptr, nullptr};
    cudaEvent_t released_[2]  = {nullptr, nullptr};
};

} // namespace ninfer::models::mistral5::execution
