#include "models/inkling2/execution/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "ninfer/ops/add_bias.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/scaled_residual_add.h"
#include "ninfer/ops/softmax_attention.h"
#include "ninfer/ops/vision_pos_embed.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2::execution {
namespace {

// The tower's workspace for P patches (R = 1 + P rows), all of it tensors: the projections take
// no scratch. The residual and the RoPE positions live through the whole encode; the embeddings
// and their inputs, then each block's norm/branch and its wide region (q|k|v, then the attention's
// projection, then the MLP's hidden), then the merger's hidden reuse the space above them.
struct TowerLayout {
    TensorRegion x, positions;
    TensorRegion embedded, patches, taps, weights;
    TensorRegion branch, wide;
    TensorRegion hidden;
    // The end of the merger's hidden, which the last projection reads while it writes the handoff.
    std::size_t floor_bytes = 0;
    std::size_t bytes       = 0;
};

std::int32_t dimension(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Inkling 2 vision ") + label +
                                    " must be a positive int32");
    }
    return static_cast<std::int32_t>(value);
}

std::uint64_t merge_area(const VisionConfig& config) {
    return std::uint64_t(config.merge_size) * config.merge_size;
}

TowerLayout tower_layout(const VisionConfig& config, std::uint64_t patches) {
    if (patches == 0 || patches % merge_area(config) != 0) {
        throw std::invalid_argument("Inkling 2 vision: an image has a positive whole number of "
                                    "merged tokens");
    }
    const std::int32_t P      = dimension(patches, "patch count");
    const std::int32_t R      = dimension(patches + 1, "row count");
    const std::int32_t Hv     = dimension(config.hidden_size, "width");
    const std::int32_t merged = dimension(patches / merge_area(config), "merged token count");
    LayoutBuilder builder;
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, vision::kWorkspaceAlignment, label);
    };
    TowerLayout out;
    out.x         = add(DType::BF16, {Hv, R}, "vision residual");
    out.positions = add(DType::I32, {R, 2}, "vision RoPE positions");
    {
        const auto scope = builder.scope();
        out.embedded     = add(DType::BF16, {Hv, R}, "vision embeddings");
        out.patches = add(DType::BF16, {dimension(config.patch_features(), "patch features"), P},
                          "vision patches");
        out.taps    = add(DType::I32, {4, P}, "vision position taps");
        out.weights = add(DType::FP32, {4, P}, "vision position weights");
    }
    {
        const auto scope = builder.scope();
        out.branch       = add(DType::BF16, {Hv, R}, "vision block norm and branch");
        out.wide         = add(
            DType::BF16,
            {dimension(std::max<std::uint64_t>(3ULL * config.hidden_size, config.intermediate_size),
                               "wide rows"),
                     R},
            "vision q|k|v, projection and MLP hidden");
    }
    {
        const auto scope = builder.scope();
        out.hidden = add(DType::BF16, {dimension(config.projection_hidden, "merger width"), merged},
                         "vision merger hidden");
        out.floor_bytes = out.hidden.region.offset + out.hidden.region.bytes;
    }
    out.bytes = builder.finish(1, "vision encode");
    return out;
}

void upload(const void* source, const Tensor& destination, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(destination.data, source, destination.bytes(),
                               cudaMemcpyHostToDevice, stream));
}

// `wide`'s storage as a contiguous BF16 [rows, columns].
Tensor rows_of(const Tensor& wide, std::int32_t rows, std::int32_t columns) {
    return Tensor(wide.data, DType::BF16, {rows, columns});
}

} // namespace

vision::WorkspacePlan plan_vision_workspace(const VisionConfig& config,
                                            std::uint32_t max_merged_tokens,
                                            std::size_t general_capacity_bytes) {
    const TowerLayout layout  = tower_layout(config, max_merged_tokens * merge_area(config));
    vision::WorkspacePlan out = vision::plan_encoder_workspace(
        dimension(config.output_hidden, "output width"), max_merged_tokens, general_capacity_bytes,
        layout.floor_bytes);
    vision::complete_encoder_workspace(out, layout.bytes);
    return out;
}

void encode_image(const VisionConfig& config, const VisionParameters& parameters,
                  const VisionItemControl& control, std::span<const std::uint16_t> patches,
                  Tensor& output, DeviceSpan workspace, const vision::WorkspacePlan& plan,
                  cudaStream_t stream, VisionTap* tap) {
    const auto P = static_cast<std::uint64_t>(control.patches);
    nvtx::ScopedRange encode_range(nvtx::Name::VisionEncode, nvtx::Category::Vision, P);
    const TowerLayout layout = tower_layout(config, P);
    const std::int32_t R     = dimension(P + 1, "row count");
    const std::int32_t Hv    = dimension(config.hidden_size, "width");
    const std::int32_t D     = dimension(config.head_dim(), "head width");
    const std::int32_t heads = dimension(config.num_heads, "head count");
    const auto merged        = static_cast<std::size_t>(P / merge_area(config));
    if (parameters.layers.size() != config.depth || patches.size() != P * config.patch_features() ||
        control.positions.size() != 2 * static_cast<std::size_t>(R) ||
        control.taps.size() != 4 * P || control.weights.size() != 4 * P) {
        throw std::invalid_argument("Inkling 2 vision: the image's patches, tables or the tower's "
                                    "blocks do not match its grid and config");
    }
    const Tensor planned = vision::bind_handoff(workspace, plan, merged);
    if (output.dtype != DType::BF16 || output.data != planned.data ||
        output.ne[0] != planned.ne[0] || output.ne[1] != planned.ne[1] || output.ne[2] != 1 ||
        output.ne[3] != 1 || !output.is_contiguous() || layout.bytes > plan.encode_peak_bytes ||
        layout.floor_bytes > plan.handoff_offset_bytes) {
        throw std::invalid_argument("Inkling 2 vision: the output is not the item's planned "
                                    "handoff, or the image exceeds the workspace plan");
    }
    const auto captured = [&](std::string_view stage, std::int32_t block, const Tensor& value) {
        if (tap != nullptr) { tap->capture(stage, block, value, stream); }
    };
    const float eps = config.layer_norm_eps;
    Tensor x        = layout.x.bind(workspace);
    Tensor position = layout.positions.bind(workspace);
    upload(control.positions.data(), position, stream);
    {
        nvtx::ScopedRange patch_range(nvtx::Name::VisionPatchEmbedding, nvtx::Category::Vision, P);
        Tensor embedded = layout.embedded.bind(workspace);
        Tensor rows     = layout.patches.bind(workspace);
        Tensor taps     = layout.taps.bind(workspace);
        Tensor weights  = layout.weights.bind(workspace);
        upload(patches.data(), rows, stream);
        upload(control.taps.data(), taps, stream);
        upload(control.weights.data(), weights, stream);
        Tensor cls = embedded.slice(1, 0, 1);
        CUDA_CHECK(::ninfer::memcpy_device_async(cls.data, parameters.class_embedding.data,
                                                 cls.bytes(), stream));
        ops::add_bias(parameters.cls_position_embedding, cls, stream);
        Tensor patch_rows = embedded.slice(1, 1, control.patches);
        ops::linear(rows, parameters.patch_embedding.weight, patch_rows, stream);
        ops::vision_pos_embed_add(parameters.position_embedding, taps, weights, patch_rows, stream);
        captured("embed", 0, embedded);
        ops::layer_norm(embedded, parameters.pre_norm_weight, parameters.pre_norm_bias, eps, x,
                        stream);
        captured("pre_norm", 0, x);
    }
    Tensor branch            = layout.branch.bind(workspace);
    const Tensor wide        = layout.wide.bind(workspace);
    const float scale        = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    const std::size_t stride = static_cast<std::size_t>(Hv) * 2;
    for (std::size_t index = 0; index < parameters.layers.size(); ++index) {
        nvtx::ScopedRange layer_range(nvtx::Name::VisionLayer, nvtx::Category::Vision, index);
        const VisionLayerParameters& block = parameters.layers[index];
        {
            nvtx::ScopedRange attention_range(nvtx::Name::VisionAttention,
                                              nvtx::Category::Attention, index);
            ops::layer_norm(x, block.norm1_weight, block.norm1_bias, eps, branch, stream);
            Tensor qkv = rows_of(wide, 3 * Hv, R);
            ops::linear(branch, block.qkv.weight, block.qkv_bias, qkv, stream);
            // q, k and v: the three [D, heads] blocks of every q|k|v column.
            auto* base = static_cast<unsigned char*>(qkv.data);
            Tensor q(base, DType::BF16, {D, heads, R});
            Tensor k(base + stride, DType::BF16, {D, heads, R});
            Tensor v(base + 2 * stride, DType::BF16, {D, heads, R});
            q.nb[2] = k.nb[2] = v.nb[2] = qkv.nb[1];
            ops::rope_axial_2d(position, config.rope_theta, q, k, stream);
            Tensor attended = branch.view({D, heads, R});
            ops::packed_softmax_attention(q, k, v, {D, heads, heads}, scale, R, attended, stream);
            Tensor projected = rows_of(wide, Hv, R);
            ops::linear(branch, block.output.weight, block.output_bias, projected, stream);
            ops::scaled_residual_add(block.layer_scale1, projected, x, stream);
        }
        {
            nvtx::ScopedRange mlp_range(nvtx::Name::VisionMlp, nvtx::Category::PostMixer, index);
            ops::layer_norm(x, block.norm2_weight, block.norm2_bias, eps, branch, stream);
            Tensor up = rows_of(wide, dimension(config.intermediate_size, "MLP width"), R);
            ops::linear(branch, block.fc1.weight, block.fc1_bias, up, stream);
            ops::gelu(up, ops::GeluMode::Exact, stream);
            ops::linear(up, block.fc2.weight, block.fc2_bias, branch, stream);
            ops::scaled_residual_add(block.layer_scale2, branch, x, stream);
        }
        captured("block", static_cast<std::int32_t>(index), x);
    }
    {
        nvtx::ScopedRange merge_range(nvtx::Name::VisionMerge, nvtx::Category::Vision, merged);
        const Tensor input = x.slice(1, 1, control.patches)
                                 .view({dimension(config.merged_features(), "merger input"),
                                        static_cast<std::int32_t>(merged)});
        Tensor hidden = layout.hidden.bind(workspace);
        ops::linear(input, parameters.merger_fc1.weight, hidden, stream);
        ops::gelu(hidden, ops::GeluMode::Exact, stream);
        ops::linear(hidden, parameters.merger_fc2.weight, output, stream);
        captured("merged", 0, output);
    }
}

} // namespace ninfer::models::inkling2::execution
