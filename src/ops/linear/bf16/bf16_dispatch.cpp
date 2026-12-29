#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/bf16/bf16_shapes.h"
#include <array>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::detail {
namespace {
struct ShapeEntry {
    std::int32_t n, k;
    Bf16Launch (*select)(std::int32_t);
};

constexpr std::array kShapes{
    ShapeEntry{14336, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 6144, select_bf16_n5120_k6144},
    ShapeEntry{256, 5120, select_bf16_n256_k5120},
    // The tp 2 output-row half of [14336,5120] reuses its selection (the instances depend only on
    // K; every row tile divides 7168), not re-measured at this shape.
    ShapeEntry{7168, 5120, select_bf16_n14336_k5120},
    ShapeEntry{5120, 3072, select_bf16_n5120_k3072},
    // Qwen3.8-Flash-Next (FP4-Local keeps these BF16): hyper-connection Down(+inject) and Up,
    // then the MTP dense layer (tp 1 and the tp 2 shards) and the PLE key|value parent.
    ShapeEntry{324, 10240, select_bf16_qwen4_hc_down},
    ShapeEntry{320, 10240, select_bf16_qwen4_hc_down},
    ShapeEntry{10240, 320, select_bf16_qwen4_hc_up},
    ShapeEntry{13312, 2560, select_bf16_qwen4_dense<13312, 2560>},
    ShapeEntry{6656, 2560, select_bf16_qwen4_dense<6656, 2560>},
    ShapeEntry{640, 2560, select_bf16_qwen4_dense<640, 2560>},
    ShapeEntry{2560, 6144, select_bf16_qwen4_dense<2560, 6144>},
    ShapeEntry{2560, 3072, select_bf16_qwen4_dense<2560, 3072>},
    ShapeEntry{1280, 2560, select_bf16_qwen4_dense<1280, 2560>},
    ShapeEntry{2560, 640, select_bf16_qwen4_dense<2560, 640>},
    ShapeEntry{2560, 2560, select_bf16_qwen4_dense<2560, 2560>},
    ShapeEntry{12800, 2560, select_bf16_qwen4_dense<12800, 2560>},
    // Inkling 2 Mini at tp 2: attention queries, all, keys/values, key/value and output shards.
    ShapeEntry{3276, 2304, select_bf16_inkling2<3276, 2304>},
    ShapeEntry{4300, 2304, select_bf16_inkling2<4300, 2304>},
    ShapeEntry{528, 2304, select_bf16_inkling2<528, 2304>},
    ShapeEntry{512, 2304, select_bf16_inkling2<512, 2304>},
    ShapeEntry{2304, 1536, select_bf16_inkling2<2304, 1536>},
    // Mistral 5 Nano: the GDP input parent at tp 1 and tp 2, the GDP output at tp 1 and tp 2 (the
    // latter also the latent MoE up), the latent MoE down and the indexer key|weights.
    ShapeEntry{18528, 3072, select_bf16_mistral5<18528, 3072>},
    ShapeEntry{9264, 3072, select_bf16_mistral5<9264, 3072>},
    ShapeEntry{3072, 1536, select_bf16_mistral5<3072, 1536>},
    ShapeEntry{3072, 768, select_bf16_mistral5<3072, 768>},
    ShapeEntry{768, 3072, select_bf16_mistral5<768, 3072>},
    ShapeEntry{132, 3072, select_bf16_mistral5<132, 3072>},
    // Mistral 5 vision tower.
    ShapeEntry{6144, 2048, select_bf16_mistral5_vision<6144, 2048>},
    ShapeEntry{2048, 2048, select_bf16_mistral5_vision<2048, 2048>},
    ShapeEntry{12288, 2048, select_bf16_mistral5_vision<12288, 2048>},
    ShapeEntry{2048, 6144, select_bf16_mistral5_vision<2048, 6144>},
    ShapeEntry{2048, 8192, select_bf16_mistral5_vision<2048, 8192>},
    ShapeEntry{3072, 2048, select_bf16_mistral5_vision<3072, 2048>},
    ShapeEntry{3072, 3072, select_bf16_mistral5_vision<3072, 3072>},
    // Muse Glimmer's image adapter and projection (4096 x 4096 is also Inkling 2's merger/fc1), at
    // an image's merged-token widths: the Pixtral tower's selection (its instances do not depend on
    // the shape; every row tile divides these).
    ShapeEntry{4096, 6144, select_bf16_mistral5_vision<3072, 3072>},
    ShapeEntry{4096, 4096, select_bf16_mistral5_vision<3072, 3072>},
    ShapeEntry{6656, 4096, select_bf16_mistral5_vision<3072, 3072>},
    // The convolution coefficients of Muse Glimmer's drafter.
    ShapeEntry{1664, 6656, select_bf16_glimmer_draft_conv},
};

struct BiasShapeEntry {
    std::int32_t n, k;
    Bf16BiasLaunch (*select)(std::int32_t);
};

constexpr std::array kBiasShapes{
    BiasShapeEntry{4608, 1536, select_bf16_glimmer_vision_bias},
    BiasShapeEntry{1536, 1536, select_bf16_glimmer_vision_bias},
    BiasShapeEntry{8960, 1536, select_bf16_glimmer_vision_bias},
    BiasShapeEntry{1536, 8960, select_bf16_glimmer_vision_bias},
};

bool aligned16(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }
} // namespace

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t) {
    if (t <= 0) throw std::invalid_argument("bf16 linear: T must be positive");
    for (const auto& entry : kShapes) {
        if (entry.n == n && entry.k == k) return entry.select(t);
    }
    // Any other shape takes the generic route (correct for every N/K/T, untuned), e.g.
    // Qwen3.8-Flash-Next's GDN projections kept in BF16 by the nvfp4 *bf16 recipes.
    if (n > 0 && k > 0) return launch_bf16_generic;
    throw std::invalid_argument("bf16 linear: unsupported shape");
}

Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("bf16 linear: unsupported policy");
    return select_bf16_a16_launch(n, k, t);
}

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream) {
    select_bf16_launch(weight.n, weight.k, x.ne[1], policy)(x, weight, out, stream);
}

void bf16_bias_dispatch(const Tensor& x, const Weight& weight, const Tensor& bias, Tensor& out,
                        cudaStream_t stream) {
    // The registered routes read 16-byte vectors; the generic one takes any operand.
    if (aligned16(x.data) && aligned16(weight.qdata)) {
        for (const auto& entry : kBiasShapes) {
            if (entry.n == weight.n && entry.k == weight.k) {
                entry.select(x.ne[1])(x, weight, bias, out, stream);
                return;
            }
        }
    }
    launch_bf16_generic_bias(x, weight, bias, out, stream);
}
} // namespace ninfer::ops::detail
