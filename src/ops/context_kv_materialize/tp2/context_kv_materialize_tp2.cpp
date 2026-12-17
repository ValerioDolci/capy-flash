// Implements: include/ninfer/ops/tp2/context_kv_materialize.h.
// The four-KV-head block of context_kv_materialize: the parent's checks with the block's shapes,
// the parent's routes (ops/context_kv_materialize/launch.h) and the parent's kernels compiled for
// four heads (materialize_shard_h4.cu).
#include "ninfer/ops/tp2/context_kv_materialize.h"

#include "ops/context_kv_materialize/launch.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {
namespace {

constexpr detail::ContextKVMaterializeHeads kBlockHeads{kContextKVMaterializeBlockKVHeads,
                                                        "context_kv_materialize_head_block",
                                                        detail::context_kv_materialize_h4_launch};

} // namespace

std::size_t context_kv_materialize_head_block_workspace_capacity_bytes(std::int32_t batch_size,
                                                                       std::int32_t min_width,
                                                                       std::int32_t max_width) {
    return detail::context_kv_materialize_workspace_bytes(kBlockHeads, batch_size, min_width,
                                                          max_width);
}

void context_kv_materialize_head_block(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    ContextKVMaterializeExecutionEnvelope envelope, WorkspaceArena& workspace,
    cudaStream_t stream) {
    detail::context_kv_materialize_heads(kBlockHeads, context, positions, counts, state_slots,
                                         layers, envelope, workspace, stream);
}

} // namespace ninfer::ops
