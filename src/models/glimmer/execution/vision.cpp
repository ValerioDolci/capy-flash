#include "models/glimmer/execution/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "models/vision/encoder_block.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/scatter.h"
#include "ninfer/ops/vision_pos_embed.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::execution {
namespace {

constexpr std::size_t kAlign = vision::kWorkspaceAlignment;

constexpr vision::EncoderBlockSpec kBlock{
    .norm       = vision::EncoderNorm::Layer,
    .projection = vision::EncoderProjection::Biased,
    .rope       = vision::EncoderRope::RotateHalf,
    .activation = vision::EncoderActivation::GeluExact,
    .residual   = vision::EncoderResidual::Plain,
    // fc1's output of a pass stays within the q|k|v region of larger images.
    .mlp_columns = 1024,
};

std::int32_t dimension(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Glimmer vision ") + label +
                                    " must be a positive int32");
    }
    return static_cast<std::int32_t>(value);
}

struct PiecePair {
    vision::StagedPiece weight, bias;
};

// The tower's stages and their pieces; a block's pieces have the same place in every block.
struct TowerStages {
    vision::WeightStages stages;
    vision::StagedPiece patch_embedding, position_embedding; // head
    PiecePair pre_norm;
    PiecePair norm1, qkv, output;                             // a block's attention
    PiecePair norm2, fc1;                                     // a block's fc1
    PiecePair fc2;                                            // a block's fc2
    PiecePair post_norm;                                      // the adapter's fc1
    vision::StagedPiece adapter_fc1, adapter_fc2, projection; // a stage each
};

TowerStages tower_stages(const VisionConfig& c, const VisionHostWeights& weights) {
    const std::int32_t Hv = dimension(c.hidden_size, "width");
    const std::int32_t F  = dimension(c.intermediate_size, "MLP width");
    const std::int32_t A  = dimension(c.projector_hidden_size, "adapter width");
    TowerStages out;
    vision::WeightStages& stages = out.stages;
    const auto norm              = [&](const VisionHostPair& source) {
        return PiecePair{stages.add(source.weight, Hv), stages.add(source.bias, Hv)};
    };
    const auto linear = [&](const VisionHostPair& source, std::int32_t n, std::int32_t k) {
        return PiecePair{stages.add(source.weight, n, k), stages.add(source.bias, n)};
    };
    out.patch_embedding =
        stages.add(weights.patch_embedding, Hv, dimension(c.patch_features(), "patch features"));
    out.position_embedding = stages.add(
        weights.position_embedding,
        dimension(std::uint64_t(c.position_grid) * c.position_grid, "position table"), Hv);
    out.pre_norm = norm(weights.pre_norm);
    stages.close();
    for (const VisionHostLayer& layer : weights.layers) {
        out.norm1  = norm(layer.norm1);
        out.qkv    = linear(layer.qkv, 3 * Hv, Hv);
        out.output = linear(layer.output, Hv, Hv);
        stages.close();
        out.norm2 = norm(layer.norm2);
        out.fc1   = linear(layer.fc1, F, Hv);
        stages.close();
        out.fc2 = linear(layer.fc2, Hv, F);
        stages.close();
    }
    out.post_norm = norm(weights.post_norm);
    out.adapter_fc1 =
        stages.add(weights.adapter_fc1, A, dimension(c.merged_features(), "merged width"));
    stages.close();
    out.adapter_fc2 = stages.add(weights.adapter_fc2, A, A);
    stages.close();
    out.projection =
        stages.add(weights.projection, dimension(c.text_hidden_size, "output width"), A);
    stages.close();
    return out;
}

// A slot's bytes: the widest stage of a tower of one block.
std::size_t slot_bytes(const VisionConfig& c) {
    VisionHostWeights sizes;
    sizes.layers.resize(1);
    return tower_stages(c, sizes).stages.slot_bytes();
}

struct TowerLayout {
    LayoutRegion slots[2];
    TensorRegion zeros; // BF16 [H]: the last norm's gain - 1
    TensorRegion x;
    TensorRegion branch, positions;
    TensorRegion patches, taps, weights; // scope: the patch embedding
    LayoutRegion wide;                   // scope: q|k|v, then the projection, then MLP passes
    TensorRegion raster;                 // scope: the blocks' raster indices
    TensorRegion projected;              // over branch and after: the projection's output
    std::size_t floor_bytes = 0;         // what the encode still reads while it writes the handoff
    std::size_t bytes       = 0;
};

TowerLayout tower_layout(const VisionConfig& c, std::uint64_t patches) {
    if (patches == 0 || patches % c.merge_area() != 0) {
        throw std::invalid_argument("Glimmer vision: an image has a positive whole number of "
                                    "merged tokens");
    }
    const std::int32_t P      = dimension(patches, "patch count");
    const std::int32_t Hv     = dimension(c.hidden_size, "width");
    const std::int32_t H      = dimension(c.text_hidden_size, "output width");
    const std::int32_t merged = dimension(patches / c.merge_area(), "merged token count");
    const std::size_t slot    = slot_bytes(c);
    LayoutBuilder builder;
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, kAlign, label);
    };
    TowerLayout out;
    out.slots[0] = builder.add(slot, kAlign, "vision weight slot 0");
    out.slots[1] = builder.add(slot, kAlign, "vision weight slot 1");
    out.zeros    = add(DType::BF16, {H}, "vision output norm gain");
    out.x        = add(DType::BF16, {Hv, P}, "vision residual");
    {
        const auto encode = builder.scope();
        out.branch        = add(DType::BF16, {Hv, P}, "vision norm and branch");
        out.positions     = add(DType::I32, {P, 2}, "vision RoPE positions");
        {
            const auto scope = builder.scope();
            out.patches = add(DType::BF16, {dimension(c.patch_features(), "patch features"), P},
                              "vision patches");
            out.taps    = add(DType::I32, {4, P}, "vision position taps");
            out.weights = add(DType::FP32, {4, P}, "vision position weights");
        }
        {
            const auto scope         = builder.scope();
            const std::uint64_t mlp  = std::min<std::uint64_t>(patches, kBlock.mlp_columns);
            const std::uint64_t wide = std::max<std::uint64_t>(3ULL * c.hidden_size * patches,
                                                               1ULL * c.intermediate_size * mlp);
            out.wide = builder.add(wide * 2, kAlign, "vision q|k|v, projection and MLP passes");
        }
        {
            const auto scope = builder.scope();
            out.raster       = add(DType::I32, {merged}, "vision block order");
        }
    }
    {
        const auto scope = builder.scope();
        out.projected    = add(DType::BF16, {H, merged}, "vision projection");
        out.floor_bytes  = out.projected.region.offset + out.projected.region.bytes;
    }
    out.bytes = builder.finish(1, "Glimmer vision encode");
    return out;
}

} // namespace

vision::WorkspacePlan plan_vision_workspace(const VisionConfig& config,
                                            std::uint32_t max_merged_tokens,
                                            std::size_t general_capacity_bytes) {
    const TowerLayout layout =
        tower_layout(config, static_cast<std::uint64_t>(max_merged_tokens) * config.merge_area());
    vision::WorkspacePlan out = vision::plan_encoder_workspace(
        dimension(config.text_hidden_size, "output width"), max_merged_tokens,
        general_capacity_bytes, layout.floor_bytes);
    vision::complete_encoder_workspace(out, layout.bytes);
    return out;
}

void VisionEncoder::encode_image(const VisionConfig& config, const VisionHostWeights& weights,
                                 const VisionLayout& control,
                                 std::span<const std::uint16_t> patches, float text_norm_eps,
                                 Tensor& output, DeviceSpan workspace,
                                 const vision::WorkspacePlan& plan, cudaStream_t stream,
                                 VisionTap* tap) {
    const auto P = static_cast<std::uint64_t>(control.patches);
    nvtx::ScopedRange encode_range(nvtx::Name::VisionEncode, nvtx::Category::Vision, P);
    const TowerLayout layout  = tower_layout(config, P);
    const std::int32_t T      = dimension(P, "patch count");
    const std::int32_t Hv     = dimension(config.hidden_size, "width");
    const std::int32_t A      = dimension(config.projector_hidden_size, "adapter width");
    const std::int32_t M      = dimension(P / config.merge_area(), "merged token count");
    const std::int32_t packed = dimension(config.merged_features(), "merged width");
    std::int32_t windowed     = 0;
    for (const WindowRun& run : control.windows) { windowed += run.count; }
    if (weights.layers.size() != config.num_layers || windowed != T ||
        patches.size() != P * config.patch_features() || control.positions.size() != 2 * P ||
        control.taps.size() != 4 * P || control.weights.size() != 4 * P ||
        control.merged_raster.size() != static_cast<std::size_t>(M)) {
        throw std::invalid_argument("Glimmer vision: the image's patches or the tower's blocks do "
                                    "not match its layout and config");
    }
    const Tensor planned = vision::bind_handoff(workspace, plan, static_cast<std::size_t>(M));
    if (output.dtype != DType::BF16 || output.data != planned.data ||
        output.ne[0] != planned.ne[0] || output.ne[1] != planned.ne[1] || output.ne[2] != 1 ||
        output.ne[3] != 1 || !output.is_contiguous() || layout.bytes > plan.encode_peak_bytes ||
        layout.floor_bytes > plan.handoff_offset_bytes) {
        throw std::invalid_argument("Glimmer vision: the output is not the item's planned handoff, "
                                    "or the image exceeds the workspace plan");
    }
    const auto captured = [&](std::string_view stage, std::int32_t block, const Tensor& value) {
        if (tap != nullptr) { tap->capture(stage, block, value, stream); }
    };
    const TowerStages tower = tower_stages(config, weights);
    const std::size_t L     = weights.layers.size();
    const std::size_t tail  = 1 + 3 * L;
    const vision::EncoderBlockGeometry geometry{
        .width      = Hv,
        .heads      = dimension(config.num_heads, "head count"),
        .mlp_width  = dimension(config.intermediate_size, "MLP width"),
        .norm_eps   = config.norm_eps,
        .rope_theta = config.rope_theta,
    };
    const auto upload = [&](const Tensor& target, const void* source) {
        CUDA_CHECK(
            cudaMemcpyAsync(target.data, source, target.bytes(), cudaMemcpyHostToDevice, stream));
    };
    const auto norm = [](const std::byte* w, const PiecePair& piece) {
        return vision::EncoderNormOperands{vision::staged_vector(w, piece.weight),
                                           vision::staged_vector(w, piece.bias)};
    };
    const auto linear = [](const std::byte* w, const PiecePair& piece) {
        return vision::EncoderLinearOperands{.weight = vision::staged_weight(w, piece.weight),
                                             .bias   = vision::staged_vector(w, piece.bias)};
    };
    vision::WeightStream::Pass stream_in(
        weights_, tower.stages,
        {static_cast<std::byte*>(layout.slots[0].bind(workspace).data),
         static_cast<std::byte*>(layout.slots[1].bind(workspace).data)},
        stream);

    Tensor x        = layout.x.bind(workspace);
    Tensor branch   = layout.branch.bind(workspace);
    Tensor position = layout.positions.bind(workspace);
    upload(position, control.positions.data());
    {
        nvtx::ScopedRange patch_range(nvtx::Name::VisionPatchEmbedding, nvtx::Category::Vision, P);
        const std::byte* w  = stream_in.begin(0);
        const Tensor input  = layout.patches.bind(workspace);
        const Tensor taps   = layout.taps.bind(workspace);
        const Tensor shares = layout.weights.bind(workspace);
        upload(input, patches.data());
        upload(taps, control.taps.data());
        upload(shares, control.weights.data());
        ops::linear(input, vision::staged_weight(w, tower.patch_embedding), branch, stream);
        const vision::StagedPiece& table = tower.position_embedding;
        ops::vision_pos_embed_add(
            Tensor(const_cast<std::byte*>(w + table.offset), DType::BF16, {table.k, table.n}), taps,
            shares, branch, stream);
        captured("patch_embed", 0, branch);
        vision::encoder_norm<kBlock>(branch, norm(w, tower.pre_norm), config.norm_eps, x, stream);
        captured("pre_norm", 0, x);
        stream_in.end(0);
    }
    const DeviceSpan wide = layout.wide.bind(workspace);
    const vision::AttentionRun whole{0, T, T};
    for (std::size_t index = 0; index < L; ++index) {
        nvtx::ScopedRange layer_range(nvtx::Name::VisionLayer, nvtx::Category::Vision, index);
        const std::size_t s = 1 + 3 * index;
        {
            const std::byte* w = stream_in.begin(s);
            const bool global  = config.global(static_cast<std::uint32_t>(index));
            vision::encoder_attention<kBlock>(
                geometry,
                {.norm   = norm(w, tower.norm1),
                 .qkv    = linear(w, tower.qkv),
                 .output = linear(w, tower.output)},
                position,
                global ? std::span(&whole, 1)
                       : std::span<const vision::AttentionRun>(control.windows),
                x, branch, wide.data, index, stream);
            stream_in.end(s);
        }
        // A block's MLP holds its fc1 and fc2 stages, the two slots, at once.
        const std::byte* w1 = stream_in.begin(s + 1);
        const std::byte* w2 = stream_in.begin(s + 2);
        vision::encoder_mlp<kBlock>(geometry,
                                    {.norm = norm(w1, tower.norm2),
                                     .up   = linear(w1, tower.fc1),
                                     .down = linear(w2, tower.fc2)},
                                    x, branch, wide.data, index, stream);
        captured("block", static_cast<std::int32_t>(index), x);
        stream_in.end(s + 1);
        stream_in.end(s + 2);
    }
    {
        nvtx::ScopedRange merge_range(nvtx::Name::VisionMerge, nvtx::Category::Vision,
                                      static_cast<std::uint64_t>(M));
        const std::byte* w = stream_in.begin(tail);
        vision::encoder_norm<kBlock>(x, norm(w, tower.post_norm), config.norm_eps, branch, stream);
        const Tensor raster = layout.raster.bind(workspace);
        upload(raster, control.merged_raster.data());
        Tensor merged = x.view({packed, M});
        ops::scatter(branch.view({packed, M}), raster, merged, stream);
        captured("merged", 0, merged);
        // x and branch hold 4 Hv >= A values per merged token: the adapter alternates them.
        Tensor first(branch.data, DType::BF16, {A, M});
        ops::linear(merged, vision::staged_weight(w, tower.adapter_fc1), first, stream);
        ops::gelu(first, ops::GeluMode::Exact, stream);
        stream_in.end(tail);
        w = stream_in.begin(tail + 1);
        Tensor second(x.data, DType::BF16, {A, M});
        ops::linear(first, vision::staged_weight(w, tower.adapter_fc2), second, stream);
        ops::gelu(second, ops::GeluMode::Exact, stream);
        stream_in.end(tail + 1);
        w                = stream_in.begin(tail + 2);
        Tensor projected = layout.projected.bind(workspace);
        ops::linear(second, vision::staged_weight(w, tower.projection), projected, stream);
        const Tensor zeros = layout.zeros.bind(workspace);
        CUDA_CHECK(cudaMemsetAsync(zeros.data, 0, zeros.bytes(), stream));
        ops::rmsnorm(projected, zeros, text_norm_eps, true, output, stream);
        captured("output", 0, output);
        stream_in.end(tail + 2);
    }
}

} // namespace ninfer::models::glimmer::execution
