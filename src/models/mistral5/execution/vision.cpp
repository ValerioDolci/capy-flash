#include "models/mistral5/execution/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "models/vision/encoder_block.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/linear.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {
namespace {

constexpr std::size_t kAlign = vision::kWorkspaceAlignment;

constexpr vision::EncoderBlockSpec kBlock{
    .norm       = vision::EncoderNorm::Rms,
    .projection = vision::EncoderProjection::Plain,
    .rope       = vision::EncoderRope::Pixtral,
    .activation = vision::EncoderActivation::SiluGate,
    .residual   = vision::EncoderResidual::Plain,
    // The gate|up and SiLU product of a pass stay within the q|k|v region of larger images.
    .mlp_columns = 1024,
};

std::int32_t dimension(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Mistral 5 vision ") + label +
                                    " must be a positive int32");
    }
    return static_cast<std::int32_t>(value);
}

// The tower's stages and their pieces; a block's pieces have the same place in every block.
struct TowerStages {
    vision::WeightStages stages;
    vision::StagedPiece patch_conv, ln_pre;          // head
    vision::StagedPiece attention_norm, qkv, output; // a block's attention
    vision::StagedPiece ffn_norm, gate_up;           // a block's gate|up
    vision::StagedPiece down;                        // a block's down
    vision::StagedPiece pre_norm, merger;            // the merger
    vision::StagedPiece adapter_in, adapter_out;     // the adapter
};

TowerStages tower_stages(const VisionConfig& c, const VisionHostWeights& weights) {
    const std::int32_t Hv = dimension(c.hidden_size, "width");
    const std::int32_t F  = dimension(c.intermediate_size, "MLP width");
    const std::int32_t H  = dimension(c.text_hidden_size, "output width");
    TowerStages out;
    vision::WeightStages& stages = out.stages;
    out.patch_conv =
        stages.add(weights.patch_conv, Hv, dimension(c.patch_features(), "patch features"));
    out.ln_pre = stages.add(weights.ln_pre, Hv);
    stages.close();
    for (const VisionHostLayer& layer : weights.layers) {
        out.attention_norm = stages.add(layer.attention_norm, Hv);
        out.qkv            = stages.add(layer.qkv, 3 * Hv, Hv);
        out.output         = stages.add(layer.output, Hv, Hv);
        stages.close();
        out.ffn_norm = stages.add(layer.ffn_norm, Hv);
        out.gate_up  = stages.add(layer.gate_up, 2 * F, Hv);
        stages.close();
        out.down = stages.add(layer.down, Hv, F);
        stages.close();
    }
    out.pre_norm = stages.add(weights.pre_norm, Hv);
    out.merger   = stages.add(weights.merger, Hv, 4 * Hv);
    stages.close();
    out.adapter_in  = stages.add(weights.adapter_in, H, Hv);
    out.adapter_out = stages.add(weights.adapter_out, H, H);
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
    TensorRegion x, branch, positions;
    TensorRegion patches;        // scope: the patch embedding
    LayoutRegion wide;           // scope: q|k|v, then the projection, then MLP passes
    TensorRegion merged, hidden; // scope: the merger and adapter
    std::size_t floor_bytes = 0;
    std::size_t bytes       = 0;
};

TowerLayout tower_layout(const VisionConfig& c, std::uint64_t patches) {
    if (patches == 0 || patches % c.merge_area() != 0) {
        throw std::invalid_argument("Mistral 5 vision: an image has a positive whole number of "
                                    "merged tokens");
    }
    const std::int32_t P      = dimension(patches, "patch count");
    const std::int32_t Hv     = dimension(c.hidden_size, "width");
    const std::int32_t merged = dimension(patches / c.merge_area(), "merged token count");
    const std::size_t slot    = slot_bytes(c);
    LayoutBuilder builder;
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, kAlign, label);
    };
    TowerLayout out;
    out.slots[0]  = builder.add(slot, kAlign, "vision weight slot 0");
    out.slots[1]  = builder.add(slot, kAlign, "vision weight slot 1");
    out.x         = add(DType::BF16, {Hv, P}, "vision residual");
    out.branch    = add(DType::BF16, {Hv, P}, "vision norm and branch");
    out.positions = add(DType::I32, {P, 2}, "vision RoPE positions");
    {
        const auto scope = builder.scope();
        out.patches      = add(DType::BF16, {dimension(c.patch_features(), "patch features"), P},
                               "vision patches");
    }
    {
        const auto scope         = builder.scope();
        const std::uint64_t mlp  = std::min<std::uint64_t>(patches, kBlock.mlp_columns);
        const std::uint64_t wide = std::max<std::uint64_t>(3ULL * c.hidden_size * patches,
                                                           3ULL * c.intermediate_size * mlp);
        out.wide = builder.add(wide * 2, kAlign, "vision q|k|v, projection and MLP passes");
    }
    {
        const auto scope = builder.scope();
        out.merged       = add(DType::BF16, {Hv, merged}, "vision merged");
        out.hidden       = add(DType::BF16, {dimension(c.text_hidden_size, "output width"), merged},
                               "vision adapter hidden");
        out.floor_bytes  = out.hidden.region.offset + out.hidden.region.bytes;
    }
    out.bytes = builder.finish(1, "Mistral 5 vision encode");
    return out;
}

} // namespace

std::vector<std::int32_t> vision_patch_positions(std::int32_t rows, std::int32_t columns) {
    if (rows <= 0 || columns <= 0 || rows % 2 != 0 || columns % 2 != 0) {
        throw std::invalid_argument("Mistral 5 vision: the patch grid must be positive and even");
    }
    const std::size_t P = static_cast<std::size_t>(rows) * columns;
    std::vector<std::int32_t> out(2 * P);
    std::size_t t = 0;
    for (std::int32_t block_row = 0; block_row < rows / 2; ++block_row) {
        for (std::int32_t block_column = 0; block_column < columns / 2; ++block_column) {
            for (std::int32_t inner = 0; inner < 4; ++inner) {
                out[t]     = 2 * block_row + inner / 2;
                out[P + t] = 2 * block_column + inner % 2;
                ++t;
            }
        }
    }
    return out;
}

vision::WorkspacePlan plan_vision_workspace(const VisionConfig& config,
                                            std::uint32_t max_merged_tokens,
                                            std::size_t general_capacity_bytes,
                                            std::uint32_t handoff_tokens) {
    const TowerLayout layout =
        tower_layout(config, static_cast<std::uint64_t>(max_merged_tokens) * config.merge_area());
    vision::WorkspacePlan out = vision::plan_encoder_workspace(
        dimension(config.text_hidden_size, "output width"), max_merged_tokens,
        general_capacity_bytes, layout.floor_bytes);
    vision::complete_encoder_workspace(out, layout.bytes);
    if (handoff_tokens != 0) { vision::reserve_multi_item_handoff(out, handoff_tokens); }
    return out;
}

void VisionEncoder::encode_image(const VisionConfig& config, const VisionHostWeights& weights,
                                 std::int32_t rows, std::int32_t columns,
                                 std::span<const std::uint16_t> patches, Tensor& output,
                                 DeviceSpan workspace, const vision::WorkspacePlan& plan,
                                 cudaStream_t stream, VisionTap* tap) {
    const auto P = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(columns);
    nvtx::ScopedRange encode_range(nvtx::Name::VisionEncode, nvtx::Category::Vision, P);
    const TowerLayout layout = tower_layout(config, P);
    const std::int32_t T     = dimension(P, "patch count");
    const std::int32_t Hv    = dimension(config.hidden_size, "width");
    const auto merged        = static_cast<std::size_t>(P / config.merge_area());
    if (weights.layers.size() != config.num_layers ||
        patches.size() != P * config.patch_features()) {
        throw std::invalid_argument("Mistral 5 vision: the image's patches or the tower's blocks "
                                    "do not match its grid and config");
    }
    // The output is one item's place in the handoff: its start (the encode may overlay the rest of
    // a one-item handoff), or any place of a multi-item handoff past the encode region.
    const Tensor planned      = vision::bind_handoff(workspace, plan, merged);
    const auto* handoff_begin = static_cast<const std::byte*>(planned.data);
    const auto* out_begin     = static_cast<const std::byte*>(output.data);
    const bool placed =
        out_begin == handoff_begin ||
        (plan.handoff_tokens != 0 && out_begin > handoff_begin &&
         out_begin + output.bytes() <= handoff_begin + plan.handoff_capacity_bytes &&
         layout.bytes <= plan.handoff_offset_bytes);
    if (output.dtype != DType::BF16 || !placed || output.ne[0] != planned.ne[0] ||
        output.ne[1] != planned.ne[1] || output.ne[2] != 1 || output.ne[3] != 1 ||
        !output.is_contiguous() || layout.bytes > plan.encode_peak_bytes ||
        layout.floor_bytes > plan.handoff_offset_bytes) {
        throw std::invalid_argument("Mistral 5 vision: the output is not the item's planned "
                                    "handoff, or the image exceeds the workspace plan");
    }
    const auto captured = [&](std::string_view stage, std::int32_t block, const Tensor& value) {
        if (tap != nullptr) { tap->capture(stage, block, value, stream); }
    };
    const TowerStages tower  = tower_stages(config, weights);
    const std::size_t L      = weights.layers.size();
    const std::size_t merger = 1 + 3 * L;
    const vision::EncoderBlockGeometry geometry{
        .width      = Hv,
        .heads      = dimension(config.num_heads, "head count"),
        .mlp_width  = dimension(config.intermediate_size, "MLP width"),
        .norm_eps   = config.norm_eps,
        .rope_theta = config.rope_theta,
    };
    const auto norm = [](const std::byte* w, const vision::StagedPiece& piece) {
        return vision::EncoderNormOperands{.weight = vision::staged_vector(w, piece)};
    };
    const auto linear = [](const std::byte* w, const vision::StagedPiece& piece) {
        return vision::EncoderLinearOperands{.weight = vision::staged_weight(w, piece)};
    };
    vision::WeightStream::Pass stream_in(
        weights_, tower.stages,
        {static_cast<std::byte*>(layout.slots[0].bind(workspace).data),
         static_cast<std::byte*>(layout.slots[1].bind(workspace).data)},
        stream);

    Tensor x             = layout.x.bind(workspace);
    Tensor branch        = layout.branch.bind(workspace);
    Tensor position      = layout.positions.bind(workspace);
    const auto positions = vision_patch_positions(rows, columns);
    CUDA_CHECK(cudaMemcpyAsync(position.data, positions.data(), position.bytes(),
                               cudaMemcpyHostToDevice, stream));
    {
        nvtx::ScopedRange patch_range(nvtx::Name::VisionPatchEmbedding, nvtx::Category::Vision, P);
        const std::byte* w = stream_in.begin(0);
        Tensor input       = layout.patches.bind(workspace);
        CUDA_CHECK(cudaMemcpyAsync(input.data, patches.data(), input.bytes(),
                                   cudaMemcpyHostToDevice, stream));
        ops::linear(input, vision::staged_weight(w, tower.patch_conv), branch, stream);
        captured("patch_embed", 0, branch);
        vision::encoder_norm<kBlock>(branch, norm(w, tower.ln_pre), config.norm_eps, x, stream);
        captured("ln_pre", 0, x);
        stream_in.end(0);
    }
    const DeviceSpan wide = layout.wide.bind(workspace);
    const vision::AttentionRun whole{0, T, T};
    for (std::size_t index = 0; index < L; ++index) {
        nvtx::ScopedRange layer_range(nvtx::Name::VisionLayer, nvtx::Category::Vision, index);
        const std::size_t s = 1 + 3 * index;
        const std::byte* w  = stream_in.begin(s);
        vision::encoder_attention<kBlock>(geometry,
                                          {.norm   = norm(w, tower.attention_norm),
                                           .qkv    = linear(w, tower.qkv),
                                           .output = linear(w, tower.output)},
                                          position, {&whole, 1}, x, branch, wide.data, index,
                                          stream);
        stream_in.end(s);
        // A block's MLP holds its gate|up and down stages, the two slots, at once.
        const std::byte* w1 = stream_in.begin(s + 1);
        const std::byte* w2 = stream_in.begin(s + 2);
        vision::encoder_mlp<kBlock>(geometry,
                                    {.norm = norm(w1, tower.ffn_norm),
                                     .up   = linear(w1, tower.gate_up),
                                     .down = linear(w2, tower.down)},
                                    x, branch, wide.data, index, stream);
        captured("block", static_cast<std::int32_t>(index), x);
        stream_in.end(s + 1);
        stream_in.end(s + 2);
    }
    {
        nvtx::ScopedRange merge_range(nvtx::Name::VisionMerge, nvtx::Category::Vision, merged);
        const std::byte* w = stream_in.begin(merger);
        vision::encoder_norm<kBlock>(x, norm(w, tower.pre_norm), config.norm_eps, branch, stream);
        const Tensor input = branch.view({dimension(config.merged_features(), "merger input"),
                                          static_cast<std::int32_t>(merged)});
        Tensor m           = layout.merged.bind(workspace);
        Tensor hidden      = layout.hidden.bind(workspace);
        ops::linear(input, vision::staged_weight(w, tower.merger), m, stream);
        captured("merged", 0, m);
        stream_in.end(merger);
        w = stream_in.begin(merger + 1);
        ops::linear(m, vision::staged_weight(w, tower.adapter_in), hidden, stream);
        ops::gelu(hidden, config.projector_gelu_tanh ? ops::GeluMode::Tanh : ops::GeluMode::Exact,
                  stream);
        ops::linear(hidden, vision::staged_weight(w, tower.adapter_out), output, stream);
        captured("output", 0, output);
        stream_in.end(merger + 1);
    }
}

} // namespace ninfer::models::mistral5::execution
