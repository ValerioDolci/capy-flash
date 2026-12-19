// ninfer::ops - wide-block drafter Op wrappers: validate the public contract, then launch.
#include "ninfer/ops/glimmer_draft.h"

#include "ops/common/validate.h"
#include "ops/glimmer/draft/launch.h"

#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace launch = detail::glimmer_draft;

constexpr std::int32_t kHeadDim = 128;
constexpr const char* kOp       = "glimmer_sliding_block_attention";

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(kOp) + ": " + message); }
}

void require_dense(const Tensor& t, DType dtype, const char* label) {
    require(t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.numel() > 0,
            std::string(label) + " must be a contiguous non-empty tensor of the expected dtype");
}

} // namespace

std::size_t glimmer_sliding_block_attention_workspace_bytes(std::int32_t query_heads,
                                                            std::int32_t block) {
    if (query_heads <= 0 || query_heads % launch::kGroup != 0 || block <= 0 ||
        block > launch::kMaxBlock) {
        throw std::invalid_argument(std::string(kOp) + "_workspace_bytes: invalid geometry");
    }
    // Partials of every column group, KV head, chunk and query row of the group:
    // (max, sum, 128 values).
    const std::size_t groups =
        std::size_t(block + launch::kGroupColumns - 1) / launch::kGroupColumns;
    return groups * std::size_t(launch::kChunks) * std::size_t(query_heads) *
           launch::kGroupColumns * (kHeadDim + 2) * sizeof(float);
}

void glimmer_sliding_block_attention(const Tensor& qkv, std::int32_t query_heads,
                                     std::int32_t kv_heads, const DraftKVCacheView& cache,
                                     const Tensor& frontier, std::int32_t window, float scale,
                                     WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    require_dense(qkv, DType::BF16, "qkv");
    const std::int32_t B = qkv.ne[1];
    require(kv_heads > 0 && query_heads == launch::kGroup * kv_heads && B >= 1 &&
                B <= launch::kMaxBlock && qkv.ne[2] == 1 && qkv.ne[3] == 1 &&
                qkv.ne[0] >= (query_heads + 2 * kv_heads) * kHeadDim,
            "qkv must be [rows, B <= 16] with Hq = 4 Hkv");
    require(window >= 2, "window must be at least 2");
    require_dense(cache.k, DType::BF16, "cache k");
    require_dense(cache.v, DType::BF16, "cache v");
    require(cache.k.ne[0] == kHeadDim && cache.k.ne[1] == kv_heads &&
                cache.k.ne[2] >= cache.capacity && cache.capacity >= window &&
                cache.v.ne[0] == kHeadDim && cache.v.ne[1] == kv_heads &&
                cache.v.ne[2] >= cache.capacity,
            "cache must be [128, Hkv, capacity] and hold the window");
    require_dense(frontier, DType::I32, "frontier");
    require(frontier.numel() == 1, "frontier must be I32 [1]");
    require_dense(out, DType::BF16, "out");
    require(out.ne[0] == query_heads * kHeadDim && out.ne[1] == B && out.ne[2] == 1 &&
                out.ne[3] == 1,
            "out must be [Hq 128, B]");
    require(!detail::overlaps(qkv, out), "out must not overlap qkv");
    auto scope    = workspace.scope();
    auto* partial = static_cast<float*>(
        workspace.alloc_bytes(glimmer_sliding_block_attention_workspace_bytes(query_heads, B))
            .data);
    launch::sliding_block_attention_launch(
        qkv.data, qkv.ne[0], query_heads, kv_heads, B, cache.k.data, cache.v.data, cache.capacity,
        static_cast<const int*>(frontier.data), window, scale, partial, out.data, stream);
}

} // namespace ninfer::ops
