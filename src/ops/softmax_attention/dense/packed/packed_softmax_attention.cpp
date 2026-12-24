#include "ninfer/ops/softmax_attention.h"

#include "ops/softmax_attention/dense/packed/launch.h"
#include "ops/softmax_attention/dense/packed/profile.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

void require_profile(AttentionHeadGeometry geometry, float scale, const char* op) {
    float expected = 0.0F;
    if (!valid_attention_head_geometry(geometry) || geometry.query_heads != kPackedAttentionHeads ||
        geometry.kv_heads != kPackedAttentionHeads ||
        !dispatch_packed_attention_head(
            geometry.head_dim, [&]<int D>() { expected = PackedAttentionHead<D>::kScale; })) {
        throw std::invalid_argument(std::string(op) + ": unsupported head geometry");
    }
    if (!std::isfinite(scale) || std::abs(scale - expected) > 1.0e-7f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(head_dim)");
    }
}

void require_qkv(const Tensor& tensor, std::int32_t head_dim, std::int32_t tokens, const char* op,
                 const char* name) {
    if (tensor.dtype != DType::BF16 || tensor.ne[0] != head_dim ||
        tensor.ne[1] != kPackedAttentionHeads || tensor.ne[2] != tokens || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name + " shape");
    }
    constexpr std::int64_t elem = 2;
    if (tensor.nb[0] != elem || tensor.nb[1] != elem * head_dim ||
        tensor.nb[2] < elem * head_dim * kPackedAttentionHeads || (tensor.nb[2] % elem) != 0) {
        throw std::invalid_argument(std::string(op) + ": invalid " + name + " strides");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

std::int32_t validate_qkv(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& out,
                          AttentionHeadGeometry geometry, float scale, const char* op) {
    require_profile(geometry, scale, op);
    const std::int32_t tokens = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_qkv(q, geometry.head_dim, tokens, op, "q");
    require_qkv(k, geometry.head_dim, tokens, op, "k");
    require_qkv(v, geometry.head_dim, tokens, op, "v");
    require_qkv(out, geometry.head_dim, tokens, op, "out");
    if (!out.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": out must be contiguous");
    }
    return tokens;
}

} // namespace

void packed_softmax_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              AttentionHeadGeometry geometry, float scale,
                              std::int32_t segment_length, Tensor& out, cudaStream_t stream) {
    const std::int32_t tokens =
        validate_qkv(q, k, v, out, geometry, scale, "packed_softmax_attention");
    if (segment_length <= 0 || tokens % segment_length != 0) {
        throw std::invalid_argument("packed_softmax_attention: invalid uniform segment length");
    }
    detail::packed_attention_uniform_launch(q, k, v, segment_length, out, stream);
}

} // namespace ninfer::ops
