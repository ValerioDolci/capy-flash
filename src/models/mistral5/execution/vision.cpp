#include "models/mistral5/execution/vision.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "core/weight.h"
#include "ninfer/ops/gelu.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/softmax_attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {
namespace {

constexpr std::size_t kAlign = vision::kWorkspaceAlignment;
// MLP columns per pass: the gate|up and SiLU product of a pass stay within the q|k|v region of
// larger images.
constexpr std::int32_t kMlpColumns = 1024;

std::int32_t dimension(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Mistral 5 vision ") + label +
                                    " must be a positive int32");
    }
    return static_cast<std::int32_t>(value);
}

// Makes `device` current for its scope.
class CurrentDevice {
public:
    explicit CurrentDevice(int device) {
        CUDA_CHECK(cudaGetDevice(&saved_));
        CUDA_CHECK(cudaSetDevice(device));
    }

    ~CurrentDevice() { cudaSetDevice(saved_); }

    CurrentDevice(const CurrentDevice&)            = delete;
    CurrentDevice& operator=(const CurrentDevice&) = delete;

private:
    int saved_ = 0;
};

std::size_t aligned(std::size_t bytes) { return (bytes + kAlign - 1) / kAlign * kAlign; }

std::size_t words(std::uint64_t rows, std::uint64_t columns) { return rows * columns * 2; }

// One staged BF16 matrix or vector: its offset in a slot and its bytes.
struct Piece {
    std::size_t offset = 0;
    std::size_t bytes  = 0;
};

// The three kinds of stage and their pieces inside a slot.
struct SlotLayout {
    Piece patch_conv, ln_pre;                                   // head
    Piece attention_norm, qkv, output, ffn_norm, gate_up, down; // block
    Piece pre_norm, merger, adapter_in, adapter_out;            // tail
    std::size_t bytes = 0;
};

// The stages: 0 the patch embedding; per block 1 + 3l its attention (norm, q|k|v, output),
// 2 + 3l its gate|up (with the FFN norm), 3 + 3l its down; then the merger (with the pre-projector
// norm) and the adapter. Each stage's pieces start at the beginning of its slot.
SlotLayout slot_layout(const VisionConfig& c) {
    const std::uint64_t Hv = c.hidden_size, F = c.intermediate_size, H = c.text_hidden_size;
    SlotLayout out;
    std::size_t cursor = 0;
    std::size_t widest = 0;
    const auto stage   = [&] {
        widest = std::max(widest, cursor);
        cursor = 0;
    };
    const auto put = [&](std::size_t bytes) {
        const Piece piece{cursor, bytes};
        cursor = aligned(cursor + bytes);
        return piece;
    };
    out.patch_conv = put(words(Hv, c.patch_features()));
    out.ln_pre     = put(words(Hv, 1));
    stage();
    out.attention_norm = put(words(Hv, 1));
    out.qkv            = put(words(3 * Hv, Hv));
    out.output         = put(words(Hv, Hv));
    stage();
    out.ffn_norm = put(words(Hv, 1));
    out.gate_up  = put(words(2 * F, Hv));
    stage();
    out.down = put(words(Hv, F));
    stage();
    out.pre_norm = put(words(Hv, 1));
    out.merger   = put(words(Hv, 4 * Hv));
    stage();
    out.adapter_in  = put(words(H, Hv));
    out.adapter_out = put(words(H, H));
    stage();
    out.bytes = widest;
    return out;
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
    const SlotLayout slot     = slot_layout(c);
    LayoutBuilder builder;
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, kAlign, label);
    };
    TowerLayout out;
    out.slots[0]  = builder.add(slot.bytes, kAlign, "vision weight slot 0");
    out.slots[1]  = builder.add(slot.bytes, kAlign, "vision weight slot 1");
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
        const std::uint64_t mlp  = std::min<std::uint64_t>(patches, kMlpColumns);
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

Weight staged(const std::byte* slot, const Piece& piece, std::int32_t n, std::int32_t k) {
    Weight w;
    w.payload       = slot + piece.offset;
    w.payload_bytes = piece.bytes;
    w.qtype         = QType::BF16;
    w.layout        = QuantLayout::Contiguous;
    w.ndim          = 2;
    w.n = w.shape[0] = w.padded_shape[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.qdata                              = w.payload;
    return w;
}

Tensor vector_of(const std::byte* slot, const Piece& piece, std::int32_t n) {
    return Tensor(const_cast<std::byte*>(slot + piece.offset), DType::BF16, {n});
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

VisionEncoder::VisionEncoder(int device) : device_(device) {
    const CurrentDevice guard(device_);
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&copied_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&released_[i], cudaEventDisableTiming));
    }
}

VisionEncoder::~VisionEncoder() {
    // Unchecked calls: a destructor must not throw.
    int saved = 0;
    const bool restore =
        cudaGetDevice(&saved) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess;
    for (int i = 0; i < 2; ++i) {
        if (copied_[i] != nullptr) { cudaEventDestroy(copied_[i]); }
        if (released_[i] != nullptr) { cudaEventDestroy(released_[i]); }
    }
    if (copy_stream_ != nullptr) { cudaStreamDestroy(copy_stream_); }
    if (restore) { cudaSetDevice(saved); }
}

void VisionEncoder::encode_image(const VisionConfig& config, const VisionHostWeights& weights,
                                 std::int32_t rows, std::int32_t columns,
                                 std::span<const std::uint16_t> patches, Tensor& output,
                                 DeviceSpan workspace, const vision::WorkspacePlan& plan,
                                 cudaStream_t stream, VisionTap* tap) {
    const auto P = static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(columns);
    nvtx::ScopedRange encode_range(nvtx::Name::VisionEncode, nvtx::Category::Vision, P);
    const TowerLayout layout = tower_layout(config, P);
    const SlotLayout slot    = slot_layout(config);
    const std::int32_t T     = dimension(P, "patch count");
    const std::int32_t Hv    = dimension(config.hidden_size, "width");
    const std::int32_t F     = dimension(config.intermediate_size, "MLP width");
    const std::int32_t H     = dimension(config.text_hidden_size, "output width");
    const std::int32_t D     = dimension(config.head_dim(), "head width");
    const std::int32_t heads = dimension(config.num_heads, "head count");
    const std::int32_t K     = dimension(config.patch_features(), "patch features");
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
    std::byte* slots[2] = {static_cast<std::byte*>(layout.slots[0].bind(workspace).data),
                           static_cast<std::byte*>(layout.slots[1].bind(workspace).data)};

    // Stage s (slot_layout) uses slot s % 2. Its copy waits until the stage two before released
    // the slot; its compute waits for the copy. A block's MLP holds its gate|up and down stages,
    // the two slots, at once.
    const std::size_t L      = weights.layers.size();
    const std::size_t merger = 1 + 3 * L;
    const std::size_t stages = merger + 2;
    const auto copy_stage    = [&](std::size_t s) {
        const int i     = static_cast<int>(s % 2);
        std::byte* base = slots[i];
        if (s >= 2) { CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, released_[i], 0)); }
        const auto put = [&](const Piece& piece, const void* source) {
            CUDA_CHECK(cudaMemcpyAsync(base + piece.offset, source, piece.bytes,
                                          cudaMemcpyHostToDevice, copy_stream_));
        };
        if (s == 0) {
            put(slot.patch_conv, weights.patch_conv);
            put(slot.ln_pre, weights.ln_pre);
        } else if (s < merger) {
            const VisionHostLayer& layer = weights.layers[(s - 1) / 3];
            switch ((s - 1) % 3) {
            case 0:
                put(slot.attention_norm, layer.attention_norm);
                put(slot.qkv, layer.qkv);
                put(slot.output, layer.output);
                break;
            case 1:
                put(slot.ffn_norm, layer.ffn_norm);
                put(slot.gate_up, layer.gate_up);
                break;
            default:
                put(slot.down, layer.down);
                break;
            }
        } else if (s == merger) {
            put(slot.pre_norm, weights.pre_norm);
            put(slot.merger, weights.merger);
        } else {
            put(slot.adapter_in, weights.adapter_in);
            put(slot.adapter_out, weights.adapter_out);
        }
        CUDA_CHECK(cudaEventRecord(copied_[i], copy_stream_));
    };
    const auto begin_stage = [&](std::size_t s) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, copied_[s % 2], 0));
        return static_cast<const std::byte*>(slots[s % 2]);
    };
    const auto end_stage = [&](std::size_t s) {
        CUDA_CHECK(cudaEventRecord(released_[s % 2], stream));
        if (s + 2 < stages) { copy_stage(s + 2); }
    };
    // The copy stream starts after everything already on `stream` (the workspace's last user).
    CUDA_CHECK(cudaEventRecord(released_[0], stream));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, released_[0], 0));
    try {
        copy_stage(0);
        copy_stage(1);

        Tensor x             = layout.x.bind(workspace);
        Tensor branch        = layout.branch.bind(workspace);
        Tensor position      = layout.positions.bind(workspace);
        const auto positions = vision_patch_positions(rows, columns);
        CUDA_CHECK(cudaMemcpyAsync(position.data, positions.data(), position.bytes(),
                                   cudaMemcpyHostToDevice, stream));
        {
            nvtx::ScopedRange patch_range(nvtx::Name::VisionPatchEmbedding, nvtx::Category::Vision,
                                          P);
            const std::byte* w = begin_stage(0);
            Tensor input       = layout.patches.bind(workspace);
            CUDA_CHECK(cudaMemcpyAsync(input.data, patches.data(), input.bytes(),
                                       cudaMemcpyHostToDevice, stream));
            ops::linear(input, staged(w, slot.patch_conv, Hv, K), branch, stream);
            captured("patch_embed", 0, branch);
            ops::rmsnorm(branch, vector_of(w, slot.ln_pre, Hv), config.norm_eps, false, x, stream);
            captured("ln_pre", 0, x);
            end_stage(0);
        }
        const DeviceSpan wide    = layout.wide.bind(workspace);
        const float scale        = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
        const std::size_t stride = static_cast<std::size_t>(Hv) * 2;
        for (std::size_t index = 0; index < L; ++index) {
            nvtx::ScopedRange layer_range(nvtx::Name::VisionLayer, nvtx::Category::Vision, index);
            const std::size_t s = 1 + 3 * index;
            {
                const std::byte* w = begin_stage(s);
                nvtx::ScopedRange attention_range(nvtx::Name::VisionAttention,
                                                  nvtx::Category::Attention, index);
                ops::rmsnorm(x, vector_of(w, slot.attention_norm, Hv), config.norm_eps, false,
                             branch, stream);
                Tensor qkv(wide.data, DType::BF16, {3 * Hv, T});
                ops::linear(branch, staged(w, slot.qkv, 3 * Hv, Hv), qkv, stream);
                auto* base = static_cast<unsigned char*>(qkv.data);
                Tensor q(base, DType::BF16, {D, heads, T});
                Tensor k(base + stride, DType::BF16, {D, heads, T});
                Tensor v(base + 2 * stride, DType::BF16, {D, heads, T});
                q.nb[2] = k.nb[2] = v.nb[2] = qkv.nb[1];
                ops::rope_pixtral_2d(position, config.rope_theta, q, k, stream);
                Tensor attended = branch.view({D, heads, T});
                ops::packed_softmax_attention(q, k, v, {D, heads, heads}, scale, T, attended,
                                              stream);
                Tensor projected(wide.data, DType::BF16, {Hv, T});
                ops::linear(branch, staged(w, slot.output, Hv, Hv), projected, stream);
                ops::residual_add(projected, x, stream);
                end_stage(s);
            }
            {
                const std::byte* w  = begin_stage(s + 1);
                const std::byte* wd = begin_stage(s + 2);
                nvtx::ScopedRange mlp_range(nvtx::Name::VisionMlp, nvtx::Category::PostMixer,
                                            index);
                const Weight gate_up = staged(w, slot.gate_up, 2 * F, Hv);
                const Weight down    = staged(wd, slot.down, Hv, F);
                const Tensor norm    = vector_of(w, slot.ffn_norm, Hv);
                for (std::int32_t c0 = 0; c0 < T; c0 += kMlpColumns) {
                    const std::int32_t n = std::min(kMlpColumns, T - c0);
                    Tensor xc            = x.slice(1, c0, n);
                    Tensor hc            = branch.slice(1, c0, n);
                    ops::rmsnorm(xc, norm, config.norm_eps, false, hc, stream);
                    Tensor gu(wide.data, DType::BF16, {2 * F, n});
                    ops::linear(hc, gate_up, gu, stream);
                    Tensor product(static_cast<unsigned char*>(wide.data) + gu.bytes(), DType::BF16,
                                   {F, n});
                    ops::silu_mul(gu.slice(0, 0, F), gu.slice(0, F, F), product, stream);
                    ops::linear(product, down, hc, stream);
                    ops::residual_add(hc, xc, stream);
                }
            }
            captured("block", static_cast<std::int32_t>(index), x);
            end_stage(s + 1);
            end_stage(s + 2);
        }
        {
            nvtx::ScopedRange merge_range(nvtx::Name::VisionMerge, nvtx::Category::Vision, merged);
            const std::size_t s = merger;
            const std::byte* w  = begin_stage(s);
            ops::rmsnorm(x, vector_of(w, slot.pre_norm, Hv), config.norm_eps, false, branch,
                         stream);
            const Tensor input = branch.view({dimension(config.merged_features(), "merger input"),
                                              static_cast<std::int32_t>(merged)});
            Tensor m           = layout.merged.bind(workspace);
            Tensor hidden      = layout.hidden.bind(workspace);
            ops::linear(input, staged(w, slot.merger, Hv, 4 * Hv), m, stream);
            captured("merged", 0, m);
            end_stage(s);
            w = begin_stage(s + 1);
            ops::linear(m, staged(w, slot.adapter_in, H, Hv), hidden, stream);
            ops::gelu(hidden,
                      config.projector_gelu_tanh ? ops::GeluMode::Tanh : ops::GeluMode::Exact,
                      stream);
            ops::linear(hidden, staged(w, slot.adapter_out, H, H), output, stream);
            captured("output", 0, output);
            end_stage(s + 1);
        }
    } catch (...) {
        // Copies already queued would still write the slots; the workspace's next user must not
        // run before them.
        cudaStreamSynchronize(copy_stream_);
        throw;
    }
}

} // namespace ninfer::models::mistral5::execution
