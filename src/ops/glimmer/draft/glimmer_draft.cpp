// ninfer::ops - wide-block drafter Op wrappers: validate the public contract, then launch.
#include "ninfer/ops/glimmer_draft.h"

#include "ops/common/validate.h"
#include "ops/glimmer/draft/launch.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace launch = detail::glimmer_draft;

constexpr std::int32_t kHeadDim  = 128;
constexpr const char* kAttention = "glimmer_sliding_block_attention";
constexpr const char* kGather    = "glimmer_gather_columns";
constexpr const char* kStore     = "glimmer_context_store";

void require(const char* op, bool condition, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

void require_dense(const char* op, const Tensor& t, DType dtype, const char* label) {
    require(op, t.data != nullptr && t.dtype == dtype && t.is_contiguous() && t.numel() > 0,
            std::string(label) + " must be a contiguous non-empty tensor of the expected dtype");
}

void require_row_words(const char* op, const Tensor& t, std::int32_t rows, const char* label) {
    require_dense(op, t, DType::I32, label);
    require(op, t.ne[0] == rows && t.numel() == rows, std::string(label) + " must be I32 [rows]");
}

bool aligned(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

bool same_shape(const Tensor& a, const Tensor& b) {
    return std::equal(std::begin(a.ne), std::end(a.ne), std::begin(b.ne));
}

// The caches of every sequence: [128, Hkv, >= capacity, sequences].
void require_rings(const char* op, const DraftKVCacheView& cache, std::int32_t kv_heads) {
    require_dense(op, cache.k, DType::BF16, "cache k");
    require_dense(op, cache.v, DType::BF16, "cache v");
    require(op,
            cache.capacity > 0 && cache.k.ne[0] == kHeadDim && cache.k.ne[1] == kv_heads &&
                cache.k.ne[2] >= cache.capacity && same_shape(cache.k, cache.v),
            "cache K and V must be [128, Hkv, capacity, sequences]");
}

} // namespace

std::size_t glimmer_sliding_block_attention_workspace_bytes(std::int32_t query_heads,
                                                            std::int32_t block, std::int32_t rows) {
    if (query_heads <= 0 || query_heads % launch::kGroup != 0 || block <= 0 ||
        block > launch::kMaxBlock || rows <= 0 || rows > launch::kMaxRows) {
        throw std::invalid_argument(std::string(kAttention) + "_workspace_bytes: invalid geometry");
    }
    // Partials of every row's column groups, KV head, chunk and query row of the group:
    // (max, sum, 128 values).
    const std::size_t groups = std::size_t(rows) * std::size_t((block + launch::kGroupColumns - 1) /
                                                               launch::kGroupColumns);
    return groups * std::size_t(launch::kChunks) * std::size_t(query_heads) *
           launch::kGroupColumns * (kHeadDim + 2) * sizeof(float);
}

void glimmer_sliding_block_attention(const Tensor& qkv, std::int32_t query_heads,
                                     std::int32_t kv_heads, const DraftKVCacheView& cache,
                                     const Tensor* lanes, const Tensor& frontiers,
                                     std::int32_t window, float scale, WorkspaceArena& workspace,
                                     Tensor& out, cudaStream_t stream) {
    require_dense(kAttention, qkv, DType::BF16, "qkv");
    const std::int32_t W = qkv.ne[1], B = qkv.ne[2];
    require(kAttention,
            kv_heads > 0 && query_heads == launch::kGroup * kv_heads && W >= 1 &&
                W <= launch::kMaxBlock && B >= 1 && B <= launch::kMaxRows && qkv.ne[3] == 1 &&
                qkv.ne[0] >= (query_heads + 2 * kv_heads) * kHeadDim,
            "qkv must be [rows, W <= 16, B <= 8] with Hq = 4 Hkv");
    require(kAttention, window >= 2, "window must be at least 2");
    require_rings(kAttention, cache, kv_heads);
    require(kAttention, cache.capacity >= window, "cache must hold the window");
    require(kAttention, lanes != nullptr || B == 1, "several rows need their lanes");
    if (lanes != nullptr) { require_row_words(kAttention, *lanes, B, "lanes"); }
    require_row_words(kAttention, frontiers, B, "frontiers");
    require_dense(kAttention, out, DType::BF16, "out");
    require(kAttention,
            out.ne[0] == query_heads * kHeadDim && out.ne[1] == W && out.ne[2] == B &&
                out.ne[3] == 1,
            "out must be [Hq 128, W, B]");
    require(kAttention, !detail::overlaps(qkv, out), "out must not overlap qkv");
    auto scope    = workspace.scope();
    auto* partial = static_cast<float*>(
        workspace.alloc_bytes(glimmer_sliding_block_attention_workspace_bytes(query_heads, W, B))
            .data);
    launch::sliding_block_attention_launch(
        qkv.data, qkv.ne[0], query_heads, kv_heads, W, B,
        {cache.k.data, cache.v.data, cache.capacity, cache.k.ne[2]},
        lanes != nullptr ? static_cast<const int*>(lanes->data) : nullptr,
        static_cast<const int*>(frontiers.data), window, scale, partial, out.data, stream);
}

void glimmer_gather_columns(const Tensor& source, const Tensor& lanes, const Tensor& counts,
                            Tensor& out, cudaStream_t stream) {
    require_dense(kGather, source, DType::BF16, "source");
    require_dense(kGather, out, DType::BF16, "out");
    const std::int32_t D = out.ne[0], W = out.ne[1], B = out.ne[2];
    require(kGather,
            D % 8 == 0 && out.ne[3] == 1 && source.ne[0] == D && source.ne[1] >= W &&
                source.ne[3] == 1,
            "source must be [D, >= W, sequences] and out [D, W, B], D a multiple of 8");
    require(kGather, aligned(source.data) && aligned(out.data),
            "addresses must be 16-byte aligned");
    require_row_words(kGather, lanes, B, "lanes");
    require_row_words(kGather, counts, B, "counts");
    require(kGather,
            !detail::overlaps(source, out) && !detail::overlaps(lanes, out) &&
                !detail::overlaps(counts, out),
            "out must not overlap an input");
    const int vectors = D / 8;
    launch::gather_columns_launch(source.data, static_cast<const int*>(lanes.data),
                                  static_cast<const int*>(counts.data), out.data, vectors, W, B,
                                  std::size_t(source.ne[1]) * std::size_t(vectors), stream);
}

void glimmer_context_store(const std::array<const Tensor*, 8>& projected,
                           const std::array<DraftKVCacheView, 8>& caches, std::int32_t layers,
                           const Tensor& positions, const Tensor& lanes, const Tensor& counts,
                           cudaStream_t stream) {
    require(kStore, layers >= 1 && layers <= std::int32_t(projected.size()), "1 to 8 layers");
    require_dense(kStore, lanes, DType::I32, "lanes");
    const std::int32_t B = lanes.ne[0];
    require_row_words(kStore, lanes, B, "lanes");
    require_row_words(kStore, counts, B, "counts");
    require_dense(kStore, positions, DType::I32, "positions");
    const DraftKVCacheView& first = caches[0];
    const std::int32_t kv_heads   = first.k.ne[1];
    require(kStore, positions.numel() % B == 0, "positions must be [W B]");
    const auto columns   = std::int32_t(positions.numel());
    const std::int32_t W = columns / B;
    require(kStore, W <= first.capacity, "a row must fit the cache");
    launch::ContextStoreLayers table{};
    for (std::int32_t l = 0; l < layers; ++l) {
        require_rings(kStore, caches[l], kv_heads);
        require(kStore, caches[l].capacity == first.capacity && same_shape(caches[l].k, first.k),
                "every layer must have one cache geometry");
        require(kStore, projected[l] != nullptr, "a projected tensor is missing");
        require_dense(kStore, *projected[l], DType::BF16, "projected");
        require(kStore,
                projected[l]->ne[0] == 2 * kv_heads * kHeadDim &&
                    projected[l]->numel() == std::int64_t(projected[l]->ne[0]) * columns,
                "projected must be [2 Hkv 128, W B]");
        require(kStore,
                aligned(projected[l]->data) && aligned(caches[l].k.data) &&
                    aligned(caches[l].v.data),
                "addresses must be 16-byte aligned");
        table.l[l] = {projected[l]->data, caches[l].k.data, caches[l].v.data};
    }
    launch::context_store_launch(table, layers, kv_heads, first.capacity, first.k.ne[2], W, B,
                                 static_cast<const int*>(positions.data),
                                 static_cast<const int*>(lanes.data),
                                 static_cast<const int*>(counts.data), stream);
}

} // namespace ninfer::ops
