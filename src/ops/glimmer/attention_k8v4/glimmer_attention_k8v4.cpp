#include "ninfer/ops/glimmer_attention_k8v4.h"

#include "core/layout.h"
#include "ops/glimmer/attention_k8v4/launch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t D            = detail::kGlimmerHeadDim;
constexpr std::int32_t kPage        = 64;
constexpr std::int32_t kMaxBatch    = 16;
constexpr std::uint32_t kMaxVisible = 1048576;

[[noreturn]] void reject(const std::string& what) {
    throw std::invalid_argument("glimmer_global_attention_k8v4: " + what);
}

bool aligned(const void* data) { return reinterpret_cast<std::uintptr_t>(data) % 16 == 0; }

void require_geometry(AttentionHeadGeometry geometry, GlimmerAttentionEnvelope envelope,
                      std::int32_t batch, std::int32_t min_tokens, std::int32_t max_tokens) {
    if (geometry.head_dim != D || geometry.kv_heads < 1 || geometry.kv_heads > 2 ||
        geometry.query_heads != detail::kGlimmerGroup * geometry.kv_heads)
        reject("unsupported head geometry");
    if (envelope.min_visible_keys < 1 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kMaxVisible)
        reject("invalid envelope");
    if (batch < 1 || batch > kMaxBatch || min_tokens < 1 || min_tokens > max_tokens ||
        (batch > 1 && max_tokens > detail::kGlimmerSplitMaxTokens))
        reject("unsupported extent");
}

void require_contiguous(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1,
                        std::int32_t n2, std::int32_t n3, const char* name) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 ||
        t.ne[3] != n3 || !t.is_contiguous())
        reject(std::string("invalid ") + name);
}

// BF16 [D, heads, T, B]: contiguous heads, 16-byte aligned base and outer strides (in elements).
void require_rows(const Tensor& t, std::int32_t heads, std::int32_t T, std::int32_t B,
                  const char* name, std::int64_t (&stride)[2]) {
    bool valid = t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == D && t.ne[1] == heads &&
                 t.ne[2] == T && t.ne[3] == B && t.nb[0] == 2 && (heads == 1 || t.nb[1] == 2 * D) &&
                 aligned(t.data);
    for (int axis = 2; axis < 4 && valid; ++axis)
        valid = t.ne[axis] == 1 || (t.nb[axis] >= 2 * D * heads && t.nb[axis] % 16 == 0);
    if (!valid) reject(std::string("invalid ") + name);
    stride[0] = t.nb[2] / 2;
    stride[1] = t.nb[3] / 2;
}

void* plane(const Tensor& t, DType dtype, std::int32_t row, std::int32_t kv_heads,
            std::int32_t pages, const char* name) {
    require_contiguous(t, dtype, row, kPage, kv_heads, pages, name);
    if (!aligned(t.data)) reject(std::string("unaligned ") + name);
    return t.data;
}

struct Partials {
    Tensor o, m, z;
};

template <class Allocator>
Partials allocate_partials(Allocator& allocator, std::int32_t rows) {
    Partials partials;
    partials.o = allocator.alloc(DType::FP32, {D, rows});
    partials.m = allocator.alloc(DType::FP32, {rows});
    partials.z = allocator.alloc(DType::FP32, {rows});
    return partials;
}

} // namespace

void glimmer_global_attention_k8v4(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor* gate, const Tensor& positions,
                                   const Tensor& kv_table_rows, AttentionHeadGeometry geometry,
                                   float scale, const GlimmerK8v4PagedView& cache,
                                   GlimmerAttentionEnvelope envelope, WorkspaceArena& workspace,
                                   Tensor& out, cudaStream_t stream) {
    const std::int32_t Hq = geometry.query_heads, Hkv = geometry.kv_heads;
    const std::int32_t T = q.ne[2], B = q.ne[3];
    const std::int32_t route =
        envelope.route_tokens == 0 ? T : static_cast<std::int32_t>(envelope.route_tokens);
    require_geometry(geometry, envelope, B, T, route);
    require_contiguous(q, DType::BF16, D, Hq, T, B, "q");
    require_contiguous(out, DType::BF16, D, Hq, T, B, "out");
    require_contiguous(positions, DType::I32, T, B, 1, 1, "positions");
    require_contiguous(kv_table_rows, DType::I32, B, 1, 1, 1, "table rows");
    if (!std::isfinite(scale) || scale <= 0.0F) reject("scale must be finite and positive");
    detail::GlimmerAttentionOperands operands;
    require_rows(k, Hkv, T, B, "k", operands.k_stride);
    require_rows(v, Hkv, T, B, "v", operands.v_stride);
    if (gate != nullptr) {
        require_rows(*gate, Hq, T, B, "gate", operands.g_stride);
        if (gate->data == out.data) reject("gate and out must not overlap");
    }
    if (out.data == q.data || out.data == k.data || out.data == v.data)
        reject("out must not overlap the inputs");
    const std::int32_t pages = cache.k_codes.ne[3];
    const Tensor& table      = cache.block_tables;
    if (table.data == nullptr || table.dtype != DType::I32 || table.ne[0] < 1 || table.ne[1] < 1 ||
        table.ne[2] != 1 || table.ne[3] != 1 || table.nb[0] != 4 || table.nb[1] % 4 != 0)
        reject("invalid block tables");
    const auto rows = [&](const Tensor& t, DType dtype, std::int32_t row, const char* name) {
        return plane(t, dtype, row, Hkv, pages, name);
    };
    const detail::GlimmerK8v4Pages store{
        .k_codes = static_cast<std::uint8_t*>(
            rows(cache.k_codes, DType::U8, detail::kGlimmerK8v4KeyBytes, "K codes")),
        .k_scales = static_cast<__half*>(
            rows(cache.k_scales, DType::FP16, detail::kGlimmerK8v4KeyScales, "K scales")),
        .v_codes = static_cast<std::uint8_t*>(
            rows(cache.v_codes, DType::U8, detail::kGlimmerK8v4ValueBytes, "V codes")),
        .v_scales = static_cast<std::uint8_t*>(
            rows(cache.v_scales, DType::U8, detail::kGlimmerK8v4ValueScales, "V scales")),
        .block_table  = static_cast<const std::int32_t*>(table.data),
        .table_stride = table.nb[1] / 4,
    };
    operands.q         = static_cast<const __nv_bfloat16*>(q.data);
    operands.k         = static_cast<const __nv_bfloat16*>(k.data);
    operands.v         = static_cast<const __nv_bfloat16*>(v.data);
    operands.gate      = gate != nullptr ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr;
    operands.positions = static_cast<const std::int32_t*>(positions.data);
    operands.rows      = static_cast<const std::int32_t*>(kv_table_rows.data);
    operands.out       = static_cast<__nv_bfloat16*>(out.data);
    operands.query_heads = Hq;
    operands.kv_heads    = Hkv;
    operands.tokens      = T;
    operands.batch       = B;
    operands.scale       = scale;
    auto scope           = workspace.scope();
    const int most       = detail::glimmer_k8v4_max_chunks(route);
    if (most > 1) {
        operands.slots =
            detail::glimmer_k8v4_chunk_bound(static_cast<int>(envelope.max_visible_keys), most);
        const auto partials = allocate_partials(workspace, operands.slots * Hq * T * B);
        operands.partial_o  = static_cast<float*>(partials.o.data);
        operands.partial_m  = static_cast<float*>(partials.m.data);
        operands.partial_z  = static_cast<float*>(partials.z.data);
    }
    detail::glimmer_attention_k8v4_launch(operands, store, most, stream);
}

std::size_t glimmer_global_attention_k8v4_workspace_bytes(AttentionHeadGeometry geometry,
                                                          GlimmerAttentionEnvelope envelope,
                                                          std::int32_t batch,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens) {
    require_geometry(geometry, envelope, batch, min_tokens, max_tokens);
    std::int32_t rows = 0; // of partials, the most of any T
    for (std::int32_t T = min_tokens; T <= max_tokens; ++T) {
        const int most = detail::glimmer_k8v4_max_chunks(T);
        if (most == 1) break;
        const int slots =
            detail::glimmer_k8v4_chunk_bound(static_cast<int>(envelope.max_visible_keys), most);
        rows = std::max(rows, slots * geometry.query_heads * T * batch);
    }
    if (rows == 0) return 0;
    WorkspaceLayoutBuilder layout;
    (void)allocate_partials(layout, rows);
    return layout.peak_bytes(1);
}

} // namespace ninfer::ops
