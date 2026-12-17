#pragma once

#include "ninfer/ops/context_kv_materialize.h"

namespace ninfer::ops::detail {

enum class ContextKVMaterializeRoute : std::uint8_t {
    KSplit16,
    KSplit24,
    Mma32,
    Mma80,
    Mma96,
    Fused64,
    Mma64,
};

// Columns count the envelope's live prefix capacity across requests, not physical padding.
constexpr ContextKVMaterializeRoute context_kv_materialize_route(std::int32_t columns) {
    using Route = ContextKVMaterializeRoute;
    if (columns <= 16) return Route::KSplit16;
    if (columns <= 24) return Route::KSplit24;
    if (columns <= 32) return Route::KSplit16;
    if (columns <= 64) return Route::Mma32;
    if (columns <= 80) return Route::Mma80;
    if (columns <= 96) return Route::Mma96;
    if (columns <= 256) return Route::Fused64;
    return Route::Mma64;
}

constexpr bool context_kv_materialize_uses_scratch(ContextKVMaterializeRoute route) {
    return route != ContextKVMaterializeRoute::Fused64;
}

void context_kv_materialize_launch(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    ContextKVMaterializeExecutionEnvelope envelope, ContextKVMaterializeRoute route,
    const Tensor& key_scratch, cudaStream_t stream);

// The same kernels compiled for four KV heads (tp2/materialize_shard_h4.cu).
void context_kv_materialize_h4_launch(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    ContextKVMaterializeExecutionEnvelope envelope, ContextKVMaterializeRoute route,
    const Tensor& key_scratch, cudaStream_t stream);

// The KV heads one call materializes: all eight of the layer (context_kv_materialize) or a tp 2
// rank's block of four (context_kv_materialize_head_block), with the Op's name for errors and the
// launch of the kernels built for that head count.
struct ContextKVMaterializeHeads {
    std::int32_t kv_heads;
    const char* op;
    decltype(&context_kv_materialize_launch) launch;
};

// The Op's checks with the shapes of `heads`, its workspace and its launch
// (context_kv_materialize.cpp).
[[nodiscard]] std::size_t
context_kv_materialize_workspace_bytes(const ContextKVMaterializeHeads& heads,
                                       std::int32_t batch_size, std::int32_t min_width,
                                       std::int32_t max_width);

void context_kv_materialize_heads(
    const ContextKVMaterializeHeads& heads, const Tensor& context, const Tensor& positions,
    const Tensor& counts, const Tensor& state_slots,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    ContextKVMaterializeExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninfer::ops::detail
