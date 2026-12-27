#include "ninfer/ops/glimmer_attention.h"

#include "core/layout.h"
#include "ops/glimmer/attention/launch.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t D            = detail::kGlimmerHeadDim;
constexpr std::int32_t kWindow      = 2048;
constexpr std::int32_t kDraftMargin = 15; // positions a verification round writes past the frontier
constexpr std::int32_t kMaxBatch    = 16;
constexpr std::int32_t kPage        = 64;
constexpr std::uint32_t kMaxVisible = 1048576;
constexpr const char* kPrep         = "glimmer_qk_prep";
constexpr const char* kLocal        = "glimmer_local_attention";
constexpr const char* kGlobal       = "glimmer_global_attention";

[[noreturn]] void reject(const char* op, const std::string& what) {
    throw std::invalid_argument(std::string(op) + ": " + what);
}

bool registered(std::int32_t query_heads, std::int32_t kv_heads) {
    return (query_heads == 16 && kv_heads == 1) || (query_heads == 32 && kv_heads == 2);
}

void require_geometry(const char* op, AttentionHeadGeometry geometry) {
    if (geometry.head_dim != D || !registered(geometry.query_heads, geometry.kv_heads))
        reject(op, "unsupported head geometry");
}

bool aligned(const void* data) { return reinterpret_cast<std::uintptr_t>(data) % 16 == 0; }

bool finite_positive(float x) { return std::isfinite(x) && x > 0.0f; }

void require_contiguous(const char* op, const Tensor& t, DType dtype, std::int32_t n0,
                        std::int32_t n1, std::int32_t n2, std::int32_t n3, const char* name) {
    if (t.data == nullptr || t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 ||
        t.ne[3] != n3 || !t.is_contiguous())
        reject(op, std::string("invalid ") + name);
}

// BF16 [D, heads, n2, n3] whose head vectors and heads are contiguous, with 16-byte aligned base
// and outer strides; the outer strides in elements.
void require_rows(const char* op, const Tensor& t, std::int32_t heads, std::int32_t n2,
                  std::int32_t n3, const char* name, std::int64_t (&stride)[2]) {
    bool valid = t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == D && t.ne[1] == heads &&
                 t.ne[2] == n2 && t.ne[3] == n3 && t.nb[0] == 2 &&
                 (heads == 1 || t.nb[1] == 2 * D) && aligned(t.data);
    for (int axis = 2; axis < 4 && valid; ++axis)
        valid = t.ne[axis] == 1 || (t.nb[axis] >= 2 * D * heads && t.nb[axis] % 16 == 0);
    if (!valid) reject(op, std::string("invalid ") + name);
    stride[0] = t.nb[2] / 2;
    stride[1] = t.nb[3] / 2;
}

// K or V plane of the store: BF16 [D, n1, Hkv, n3 >= 1] with contiguous head vectors and
// 16-byte aligned rows; the strides of axes 1..3 in elements.
void require_plane(const char* op, const Tensor& t, std::int32_t n1, std::int32_t kv_heads,
                   const char* name, std::int64_t (&stride)[3]) {
    bool valid = t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == D && t.ne[1] == n1 &&
                 t.ne[2] == kv_heads && t.ne[3] >= 1 && t.nb[0] == 2 && aligned(t.data);
    for (int axis = 1; axis < 4 && valid; ++axis) valid = t.nb[axis] > 0 && t.nb[axis] % 16 == 0;
    if (!valid) reject(op, std::string("invalid ") + name);
    for (int axis = 1; axis < 4; ++axis) stride[axis - 1] = t.nb[axis] / 2;
}

void require_extent(const char* op, std::int32_t tokens, std::int32_t batch) {
    if (tokens < 1 || batch < 1 || batch > kMaxBatch ||
        (batch > 1 && tokens > detail::kGlimmerSplitMaxTokens))
        reject(op, "unsupported token or batch extent");
}

void require_interval(const char* op, std::int32_t batch, std::int32_t min_tokens,
                      std::int32_t max_tokens) {
    if (min_tokens < 1 || max_tokens < min_tokens) reject(op, "invalid token interval");
    require_extent(op, max_tokens, batch);
}

// Arrival words of a split-route call: one word per (column, KV head).
std::int32_t* require_arrivals(const char* op, const Tensor& arrivals, std::int32_t columns,
                               std::int32_t kv_heads) {
    if (arrivals.data == nullptr || arrivals.dtype != DType::I32 || !arrivals.is_contiguous() ||
        arrivals.numel() < static_cast<std::int64_t>(columns) * kv_heads)
        reject(op, "invalid arrivals");
    return static_cast<std::int32_t*>(arrivals.data);
}

void require_envelope(const char* op, GlimmerAttentionEnvelope envelope) {
    if (envelope.min_visible_keys < 1 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kMaxVisible)
        reject(op, "invalid envelope");
}

struct Partials {
    Tensor o, m, z;
};

// Partials of the split route: one (max, normalizer, value sum) per chunk slot, head and column.
template <class Allocator>
Partials allocate_partials(Allocator& allocator, std::int32_t query_heads, std::int32_t columns,
                           std::int32_t slots) {
    const std::int32_t rows = slots * query_heads * columns;
    Partials partials;
    partials.o = allocator.alloc(DType::FP32, {D, rows});
    partials.m = allocator.alloc(DType::FP32, {rows});
    partials.z = allocator.alloc(DType::FP32, {rows});
    return partials;
}

// The most tokens per row of a global call that takes the split route: a piece of a longer call
// takes that one's.
std::int32_t split_tokens(GlimmerAttentionEnvelope envelope) {
    const std::int32_t most = glimmer_query_bits_tokens(envelope.max_visible_keys);
    return envelope.route_tokens > static_cast<std::uint32_t>(most) ? detail::kGlimmerSplitMaxTokens
                                                                    : most;
}

// Capacity for every T in [min_tokens, max_tokens]: the split route's partials grow with T up to
// one launch's columns; calls of more than `split` tokens need none.
std::size_t partials_capacity(AttentionHeadGeometry geometry, std::int32_t batch,
                              std::int32_t min_tokens, std::int32_t max_tokens, int max_visible,
                              std::int32_t split) {
    if (min_tokens > split) return 0;
    const std::int32_t tokens = std::min(max_tokens, detail::kGlimmerSplitMaxTokens);
    WorkspaceLayoutBuilder layout;
    (void)allocate_partials(layout, geometry.query_heads, tokens * batch,
                            detail::glimmer_chunk_bound(max_visible));
    return layout.peak_bytes(1);
}

// Validation shared by both attention entries; fills the operands except the workspace.
detail::GlimmerAttentionOperands
attention_operands(const char* op, const Tensor& q, const Tensor& k, const Tensor& v,
                   const Tensor* gate, const Tensor& positions, const Tensor& rows,
                   AttentionHeadGeometry geometry, float scale, const Tensor& out) {
    require_geometry(op, geometry);
    const std::int32_t Hq = geometry.query_heads, Hkv = geometry.kv_heads;
    const std::int32_t T = q.ne[2], B = q.ne[3];
    require_extent(op, T, B);
    require_contiguous(op, q, DType::BF16, D, Hq, T, B, "q");
    require_contiguous(op, out, DType::BF16, D, Hq, T, B, "out");
    require_contiguous(op, positions, DType::I32, T, B, 1, 1, "positions");
    require_contiguous(op, rows, DType::I32, B, 1, 1, 1, "lanes or table rows");
    if (!finite_positive(scale)) reject(op, "scale must be finite and positive");
    detail::GlimmerAttentionOperands operands;
    require_rows(op, k, Hkv, T, B, "k", operands.k_stride);
    require_rows(op, v, Hkv, T, B, "v", operands.v_stride);
    if (gate != nullptr) {
        require_rows(op, *gate, Hq, T, B, "gate", operands.g_stride);
        if (gate->data == out.data) reject(op, "gate and out must not overlap");
    }
    if (out.data == q.data || out.data == k.data || out.data == v.data)
        reject(op, "out must not overlap the inputs");
    operands.q         = static_cast<const __nv_bfloat16*>(q.data);
    operands.k         = static_cast<const __nv_bfloat16*>(k.data);
    operands.v         = static_cast<const __nv_bfloat16*>(v.data);
    operands.gate      = gate != nullptr ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr;
    operands.positions = static_cast<const std::int32_t*>(positions.data);
    operands.rows      = static_cast<const std::int32_t*>(rows.data);
    operands.out       = static_cast<__nv_bfloat16*>(out.data);
    operands.query_heads = Hq;
    operands.kv_heads    = Hkv;
    operands.tokens      = T;
    operands.batch       = B;
    operands.scale       = scale;
    return operands;
}

// Calls of up to `split` tokens per row take the split route. One row of more than its launch holds
// goes in consecutive launches, each reading the K/V rows the ones before it appended, with the
// same partials.
template <class Store>
void execute(const char* op, detail::GlimmerAttentionOperands operands, const Store& store,
             int max_visible, std::int32_t split, const Tensor& arrivals, WorkspaceArena& workspace,
             cudaStream_t stream) {
    auto scope           = workspace.scope();
    const std::int32_t T = operands.tokens;
    if (T > split) {
        detail::glimmer_attention_launch(operands, store, max_visible, stream);
        return;
    }
    const std::int32_t widest  = std::min(T, detail::kGlimmerSplitMaxTokens);
    const std::int32_t columns = widest * operands.batch;
    operands.arrivals          = require_arrivals(op, arrivals, columns, operands.kv_heads);
    operands.slots             = detail::glimmer_chunk_bound(max_visible);
    const auto partials =
        allocate_partials(workspace, operands.query_heads, columns, operands.slots);
    operands.partial_o = static_cast<float*>(partials.o.data);
    operands.partial_m = static_cast<float*>(partials.m.data);
    operands.partial_z = static_cast<float*>(partials.z.data);
    for (std::int32_t first = 0; first < T; first += widest) {
        operands.tokens = std::min(widest, T - first);
        detail::glimmer_attention_launch(operands, store, max_visible, stream);
        const std::int64_t rows = static_cast<std::int64_t>(widest) * operands.query_heads * D;
        operands.q += rows;
        operands.out += rows;
        operands.k += widest * operands.k_stride[0];
        operands.v += widest * operands.v_stride[0];
        if (operands.gate != nullptr) operands.gate += widest * operands.g_stride[0];
        operands.positions += widest;
    }
}

} // namespace

void glimmer_qk_prep(const Tensor& q_in, const Tensor& k_in, const Tensor& positions,
                     const Tensor& inv_freq, float q_scale, float eps, Tensor& q_out, Tensor& k_out,
                     cudaStream_t stream) {
    const std::int32_t Hq = q_in.ne[1], Hkv = k_in.ne[1], C = q_in.ne[2];
    if (!registered(Hq, Hkv)) reject(kPrep, "unsupported head geometry");
    if (C < 1) reject(kPrep, "invalid column count");
    std::int64_t q_stride[2] = {}, k_stride[2] = {};
    require_rows(kPrep, q_in, Hq, C, 1, "q_in", q_stride);
    require_rows(kPrep, k_in, Hkv, C, 1, "k_in", k_stride);
    require_contiguous(kPrep, positions, DType::I32, C, 1, 1, 1, "positions");
    require_contiguous(kPrep, q_out, DType::BF16, D, Hq, C, 1, "q_out");
    require_contiguous(kPrep, k_out, DType::BF16, D, Hkv, C, 1, "k_out");
    if (inv_freq.data != nullptr)
        require_contiguous(kPrep, inv_freq, DType::FP32, D / 2, 1, 1, 1, "inv_freq");
    if (!finite_positive(q_scale) || !finite_positive(eps))
        reject(kPrep, "q_scale and eps must be finite and positive");
    if (q_out.data == k_out.data || q_out.data == q_in.data || q_out.data == k_in.data ||
        k_out.data == q_in.data || k_out.data == k_in.data)
        reject(kPrep, "outputs must not overlap the inputs or each other");
    detail::GlimmerQkPrepOperands operands;
    operands.q_in        = static_cast<const __nv_bfloat16*>(q_in.data);
    operands.k_in        = static_cast<const __nv_bfloat16*>(k_in.data);
    operands.q_column    = q_stride[0];
    operands.k_column    = k_stride[0];
    operands.positions   = static_cast<const std::int32_t*>(positions.data);
    operands.inv_freq    = static_cast<const float*>(inv_freq.data);
    operands.q_out       = static_cast<__nv_bfloat16*>(q_out.data);
    operands.k_out       = static_cast<__nv_bfloat16*>(k_out.data);
    operands.q_scale     = q_scale;
    operands.eps         = eps;
    operands.query_heads = Hq;
    operands.kv_heads    = Hkv;
    operands.columns     = C;
    detail::glimmer_qk_prep_launch(operands, stream);
}

void glimmer_local_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* gate,
                             const Tensor& positions, const Tensor& lanes,
                             AttentionHeadGeometry geometry, float scale, std::int32_t window,
                             const GlimmerRingView& ring, WorkspaceArena& workspace, Tensor& out,
                             cudaStream_t stream) {
    auto operands =
        attention_operands(kLocal, q, k, v, gate, positions, lanes, geometry, scale, out);
    if (window != kWindow) reject(kLocal, "unsupported window");
    const std::int32_t padded = ring.k.ne[1];
    if (ring.capacity < static_cast<std::uint32_t>(window + kDraftMargin) ||
        ring.capacity > static_cast<std::uint32_t>(std::max(padded, 0)))
        reject(kLocal, "invalid ring capacity");
    detail::GlimmerRing store;
    require_plane(kLocal, ring.k, padded, geometry.kv_heads, "ring K", store.k_stride);
    require_plane(kLocal, ring.v, padded, geometry.kv_heads, "ring V", store.v_stride);
    if (ring.v.ne[3] != ring.k.ne[3]) reject(kLocal, "ring K and V lanes differ");
    store.k        = static_cast<__nv_bfloat16*>(ring.k.data);
    store.v        = static_cast<__nv_bfloat16*>(ring.v.data);
    store.capacity = static_cast<std::int32_t>(ring.capacity);
    store.window   = window;
    store.lanes    = ring.k.ne[3];
    execute(kLocal, operands, store, window, detail::kGlimmerSplitMaxTokens, ring.arrivals,
            workspace, stream);
}

std::size_t glimmer_local_attention_workspace_bytes(AttentionHeadGeometry geometry,
                                                    std::int32_t batch, std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    require_geometry(kLocal, geometry);
    require_interval(kLocal, batch, min_tokens, max_tokens);
    return partials_capacity(geometry, batch, min_tokens, max_tokens, kWindow,
                             detail::kGlimmerSplitMaxTokens);
}

void glimmer_global_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor* gate,
                              const Tensor& positions, const Tensor& kv_table_rows,
                              AttentionHeadGeometry geometry, float scale,
                              const GlimmerPagedView& cache, GlimmerAttentionEnvelope envelope,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    auto operands =
        attention_operands(kGlobal, q, k, v, gate, positions, kv_table_rows, geometry, scale, out);
    require_envelope(kGlobal, envelope);
    detail::GlimmerPages store;
    require_plane(kGlobal, cache.k_pages, kPage, geometry.kv_heads, "K pages", store.k_stride);
    require_plane(kGlobal, cache.v_pages, kPage, geometry.kv_heads, "V pages", store.v_stride);
    const Tensor& table = cache.block_tables;
    if (table.data == nullptr || table.dtype != DType::I32 || table.ne[0] < 1 || table.ne[1] < 1 ||
        table.ne[2] != 1 || table.ne[3] != 1 || table.nb[0] != 4 || table.nb[1] % 4 != 0)
        reject(kGlobal, "invalid block tables");
    store.k               = static_cast<__nv_bfloat16*>(cache.k_pages.data);
    store.v               = static_cast<__nv_bfloat16*>(cache.v_pages.data);
    store.block_table     = static_cast<const std::int32_t*>(table.data);
    store.table_stride[0] = 1;
    store.table_stride[1] = table.nb[1] / 4;
    store.logical_pages   = table.ne[0];
    store.rows            = table.ne[1];
    store.pages           = std::min(cache.k_pages.ne[3], cache.v_pages.ne[3]);
    execute(kGlobal, operands, store, static_cast<int>(envelope.max_visible_keys),
            split_tokens(envelope), cache.arrivals, workspace, stream);
}

std::size_t glimmer_global_attention_workspace_bytes(AttentionHeadGeometry geometry,
                                                     GlimmerAttentionEnvelope envelope,
                                                     std::int32_t batch, std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    require_geometry(kGlobal, geometry);
    require_envelope(kGlobal, envelope);
    require_interval(kGlobal, batch, min_tokens, max_tokens);
    return partials_capacity(geometry, batch, min_tokens, max_tokens,
                             static_cast<int>(envelope.max_visible_keys), split_tokens(envelope));
}

} // namespace ninfer::ops
