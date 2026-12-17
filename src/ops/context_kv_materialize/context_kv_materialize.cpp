#include "core/weight.h"
#include "ninfer/ops/context_kv_materialize.h"

#include "core/layout.h"
#include "ops/context_kv_materialize/launch.h"
#include "ops/common/validate.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kHidden     = 5120;
constexpr std::int32_t kHeadDim    = 128;
constexpr std::int32_t kKVHeads    = 8;
constexpr std::int32_t kCapacity   = 2048;
constexpr std::int32_t kBlockWidth = 16;
constexpr const char* kOp          = "context_kv_materialize";

using detail::aligned_to;
using detail::ContextKVMaterializeHeads;

void require_tensor(const ContextKVMaterializeHeads& heads, const Tensor& tensor, DType dtype,
                    std::int32_t n0, std::int32_t n1, std::int32_t n2, std::int32_t n3,
                    std::size_t alignment, const char* name) {
    if (tensor.dtype != dtype || tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 ||
        tensor.ne[3] != n3 || !tensor.is_contiguous() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string(heads.op) + ": invalid " + name);
    }
}

void require_weight(const ContextKVMaterializeHeads& heads, const Weight& weight,
                    const char* name) {
    const std::int32_t kv_size = heads.kv_heads * kHeadDim;
    const std::uint64_t code_bytes =
        static_cast<std::uint64_t>(kv_size) * static_cast<std::uint64_t>(kHidden);
    const std::uint64_t scale_bytes =
        static_cast<std::uint64_t>(kv_size) * static_cast<std::uint64_t>(kHidden / 32) * 2U;
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit ||
        weight.scale_dtype != DType::FP16 || weight.group != 32 || weight.group_size != 32 ||
        weight.ndim != 2 || weight.n != kv_size || weight.k != kHidden ||
        weight.shape[0] != kv_size || weight.shape[1] != kHidden ||
        weight.padded_shape[0] != kv_size || weight.padded_shape[1] != kHidden ||
        weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.payload_bytes < code_bytes + scale_bytes || !aligned_to(weight.qdata, 16) ||
        !aligned_to(weight.scales, 4)) {
        throw std::invalid_argument(std::string(heads.op) + ": invalid " + name);
    }
}

void require_profile(const ContextKVMaterializeHeads& heads, std::int32_t width,
                     std::int32_t batch) {
    if (batch < 1 || batch > 8 || width < 1) {
        throw std::invalid_argument(std::string(heads.op) + ": invalid W/B");
    }
    if (width <= kBlockWidth) return;
    if (batch == 1 && width <= kCapacity) return;
    throw std::invalid_argument(std::string(heads.op) + ": unsupported W/B profile");
}

void require_interval(const ContextKVMaterializeHeads& heads, std::int32_t batch,
                      std::int32_t min_width, std::int32_t max_width) {
    if (batch < 1 || batch > 8 || min_width < 1 || max_width < min_width) {
        throw std::invalid_argument(std::string(heads.op) + " workspace: invalid interval");
    }
    if (batch == 1) {
        if (max_width > kCapacity) {
            throw std::invalid_argument(std::string(heads.op) + " workspace: W exceeds 2048");
        }
        return;
    }
    if (max_width > kBlockWidth) {
        throw std::invalid_argument(std::string(heads.op) + " workspace: batched W exceeds 16");
    }
}

template <class Allocator>
Tensor allocate_key_scratch(const ContextKVMaterializeHeads& heads, Allocator& allocator,
                            std::int32_t columns) {
    return allocator.alloc(DType::FP32, {heads.kv_heads * kHeadDim, columns,
                                         static_cast<std::int32_t>(kContextKVMaterializeLayers)});
}

void validate_cache(const ContextKVMaterializeHeads& heads, const CyclicKVCacheLayerView& cache,
                    std::int32_t padded, std::int32_t lane_capacity) {
    if (cache.capacity != kCapacity ||
        cache.padded_capacity != static_cast<std::uint32_t>(padded) ||
        cache.num_kv_heads != heads.kv_heads || cache.head_dim != kHeadDim ||
        cache.lane_capacity != lane_capacity || padded < kCapacity || lane_capacity <= 0) {
        throw std::invalid_argument(std::string(heads.op) + ": invalid cyclic cache geometry");
    }
    require_tensor(heads, cache.k, DType::BF16, kHeadDim, padded, heads.kv_heads, lane_capacity, 16,
                   "cache K");
    require_tensor(heads, cache.v, DType::FP16, kHeadDim, padded, heads.kv_heads, lane_capacity, 16,
                   "cache V");
}

constexpr ContextKVMaterializeHeads kAllHeads{kKVHeads, kOp, detail::context_kv_materialize_launch};

} // namespace

namespace detail {

std::size_t context_kv_materialize_workspace_bytes(const ContextKVMaterializeHeads& heads,
                                                   std::int32_t batch_size, std::int32_t min_width,
                                                   std::int32_t max_width) {
    require_interval(heads, batch_size, min_width, max_width);
    std::size_t capacity = 0;
    // Every W admits max_count=0..W. Thus max_width includes the envelopes of all smaller W,
    // including scratch-requiring routes below the fully fused interval.
    for (int count = 1; count <= max_width; ++count) {
        const int columns = count * batch_size;
        if (context_kv_materialize_uses_scratch(context_kv_materialize_route(columns))) {
            WorkspaceLayoutBuilder layout;
            (void)allocate_key_scratch(heads, layout, columns);
            capacity = std::max(capacity, layout.peak_bytes(1));
        }
    }
    return capacity;
}

void context_kv_materialize_heads(
    const ContextKVMaterializeHeads& heads, const Tensor& context, const Tensor& positions,
    const Tensor& counts, const Tensor& state_slots,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    ContextKVMaterializeExecutionEnvelope envelope, WorkspaceArena& workspace,
    cudaStream_t stream) {
    const std::int32_t width = context.ne[1];
    const std::int32_t batch = context.ne[2];
    require_profile(heads, width, batch);
    require_tensor(heads, context, DType::BF16, kHidden, width, batch, 1, 16, "context");
    require_tensor(heads, positions, DType::I32, width, batch, 1, 1, alignof(std::int32_t),
                   "positions");
    require_tensor(heads, counts, DType::I32, batch, 1, 1, 1, alignof(std::int32_t), "counts");
    require_tensor(heads, state_slots, DType::I32, batch, 1, 1, 1, alignof(std::int32_t),
                   "state slots");
    if (envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<std::uint32_t>(width) ||
        envelope.max_count > static_cast<std::uint32_t>(kCapacity)) {
        throw std::invalid_argument(std::string(heads.op) + ": invalid execution envelope");
    }

    if (layers.front().cache.padded_capacity >
        static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(std::string(heads.op) + ": padded capacity exceeds int32");
    }
    const std::int32_t padded = static_cast<std::int32_t>(layers.front().cache.padded_capacity);
    const std::int32_t lane_capacity = layers.front().cache.lane_capacity;
    for (const ContextKVMaterializeLayerView& layer : layers) {
        require_weight(heads, layer.key_weight, "key weight");
        require_weight(heads, layer.value_weight, "value weight");
        require_tensor(heads, layer.key_norm_weight, DType::BF16, kHeadDim, 1, 1, 1, 4,
                       "key norm weight");
        validate_cache(heads, layer.cache, padded, lane_capacity);
    }

    if (envelope.max_count == 0) return;
    const int columns = envelope.max_count * batch;
    const auto route  = context_kv_materialize_route(columns);
    auto scope        = workspace.scope();
    Tensor key_scratch;
    if (context_kv_materialize_uses_scratch(route))
        key_scratch = allocate_key_scratch(heads, workspace, columns);
    heads.launch(context, positions, counts, state_slots, layers, envelope, route, key_scratch,
                 stream);
}

} // namespace detail

std::size_t context_kv_materialize_workspace_capacity_bytes(std::int32_t batch_size,
                                                            std::int32_t min_width,
                                                            std::int32_t max_width) {
    return detail::context_kv_materialize_workspace_bytes(kAllHeads, batch_size, min_width,
                                                          max_width);
}

void context_kv_materialize(
    const Tensor& context, const Tensor& positions, const Tensor& counts, const Tensor& state_slots,
    const std::array<ContextKVMaterializeLayerView, kContextKVMaterializeLayers>& layers,
    ContextKVMaterializeExecutionEnvelope envelope, WorkspaceArena& workspace,
    cudaStream_t stream) {
    detail::context_kv_materialize_heads(kAllHeads, context, positions, counts, state_slots, layers,
                                         envelope, workspace, stream);
}

} // namespace ninfer::ops
