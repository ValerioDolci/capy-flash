// ninfer::ops - GdpReplayFoldPlan: validates the bound record and state geometry once, the rows at
// every execute, then launches. Range and disjointness helpers as in
// src/ops/linear_attention/gated_delta_net/replay.cpp.
#include "ninfer/ops/gated_delta_product.h"

#include "ops/common/validate.h"
#include "ops/gated_delta_product/launch.h"

#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

namespace gdp                 = detail::gated_delta_product;
constexpr const char* kOp     = "gdp_replay_fold";
constexpr std::int32_t kKey   = 128;
constexpr std::int32_t kValue = 64;

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    const char* label) {
    const Tensor expected(nullptr, dtype, shape);
    bool ok = tensor.data != nullptr && tensor.dtype == dtype && tensor.is_contiguous() &&
              tensor.bytes() == expected.bytes() && detail::aligned_to(tensor.data, 256);
    for (int dim = 0; dim < 4; ++dim) { ok = ok && tensor.ne[dim] == expected.ne[dim]; }
    if (!ok) { throw std::invalid_argument(std::string(kOp) + ": invalid " + label); }
}

struct MemoryRange {
    std::uintptr_t begin;
    std::uintptr_t end;
};

MemoryRange make_range(const void* pointer, std::size_t bytes, const char* label) {
    if (pointer == nullptr || bytes == 0) {
        throw std::invalid_argument(std::string(label) + " has an empty memory range");
    }
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error(std::string(label) + " address range overflows");
    }
    return {begin, begin + bytes};
}

MemoryRange tensor_range(const Tensor& tensor, const char* label) {
    return make_range(tensor.data, tensor.bytes(), label);
}

MemoryRange layer_range(const Tensor& layer0, std::int64_t stride_bytes, std::int32_t layer,
                        const char* label) {
    const auto base    = reinterpret_cast<std::uintptr_t>(layer0.data);
    const auto stride  = static_cast<std::uint64_t>(stride_bytes);
    const auto layer_u = static_cast<std::uint64_t>(layer);
    if (layer_u != 0 && stride > std::numeric_limits<std::uintptr_t>::max() / layer_u) {
        throw std::overflow_error(std::string(label) + " layer offset overflows");
    }
    const auto offset = static_cast<std::uintptr_t>(stride * layer_u);
    if (offset > std::numeric_limits<std::uintptr_t>::max() - base) {
        throw std::overflow_error(std::string(label) + " layer address overflows");
    }
    return make_range(reinterpret_cast<const void*>(base + offset), layer0.bytes(), label);
}

bool overlaps(MemoryRange lhs, MemoryRange rhs) {
    return lhs.begin < rhs.end && rhs.begin < lhs.end;
}

std::int32_t validate_records(const GdnReplayRecords& records) {
    const GdnReplayRecordSpec& spec = records.spec;
    const std::int32_t heads        = spec.value_heads / gdp::kHouseholderUpdates;
    if (spec.value_heads % gdp::kHouseholderUpdates != 0 || !gdp::is_supported_heads(heads) ||
        spec.qk_heads != spec.value_heads || spec.key_dim != kKey || spec.value_dim != kValue ||
        spec.conv_channels != gdp::kConvRowsPerHead * heads || spec.layers <= 0 ||
        spec.record_capacity <= 0 || spec.record_capacity > gdp::kMaxRows || spec.width < 2 ||
        spec.width > gdp::kMaxRecordColumns) {
        throw std::invalid_argument(std::string(kOp) + ": unsupported record geometry");
    }
    if (spec.layers > std::numeric_limits<std::int32_t>::max() / spec.record_capacity) {
        throw std::overflow_error(std::string(kOp) + ": record outer extent overflows");
    }
    const std::int32_t outer = spec.layers * spec.record_capacity;
    require_tensor(records.conv, DType::BF16, {spec.conv_channels, spec.width, outer},
                   "conv records");
    require_tensor(records.key, DType::BF16, {kKey, spec.qk_heads, spec.width, outer},
                   "key records");
    require_tensor(records.value, DType::BF16, {kValue, spec.value_heads, spec.width, outer},
                   "value records");
    require_tensor(records.gate, DType::FP32, {2, spec.value_heads, spec.width, outer},
                   "gate records");
    const std::array<MemoryRange, 4> ranges{
        tensor_range(records.conv, kOp), tensor_range(records.key, kOp),
        tensor_range(records.value, kOp), tensor_range(records.gate, kOp)};
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        for (std::size_t j = i + 1; j < ranges.size(); ++j) {
            if (overlaps(ranges[i], ranges[j])) {
                throw std::invalid_argument(std::string(kOp) + ": record planes overlap");
            }
        }
    }
    return heads;
}

void validate_states(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::int32_t heads) {
    const GdnReplayRecordSpec& record         = records.spec;
    const LinearAttentionStatePoolSpec& state = states.spec;
    if (state.layers != static_cast<std::uint32_t>(record.layers) ||
        state.conv_channels != record.conv_channels || state.conv_width != gdp::kConvHistory ||
        state.value_heads != heads || state.value_head_dim != kValue ||
        state.key_head_dim != kKey || state.slot_count <= 0 || state.conv_dtype != DType::BF16) {
        throw std::invalid_argument(std::string(kOp) + ": state geometry does not match records");
    }
    require_tensor(states.conv_layer0, DType::BF16,
                   {record.conv_channels, gdp::kConvHistory, state.slot_count},
                   "conv state layer 0");
    require_tensor(states.recurrent_layer0, DType::FP32, {kKey, kValue, heads, state.slot_count},
                   "recurrent state layer 0");
    // One layer needs no stride (the pool may report zero); more need strides that step past a
    // whole layer and keep 16-byte alignment.
    const bool strided =
        record.layers == 1 ||
        (states.conv_layer_stride_bytes > 0 && states.recurrent_layer_stride_bytes > 0 &&
         static_cast<std::uint64_t>(states.conv_layer_stride_bytes) >= states.conv_layer0.bytes() &&
         static_cast<std::uint64_t>(states.recurrent_layer_stride_bytes) >=
             states.recurrent_layer0.bytes());
    if (!strided || states.conv_layer_stride_bytes % 16 != 0 ||
        states.recurrent_layer_stride_bytes % 16 != 0) {
        throw std::invalid_argument(std::string(kOp) + ": invalid state layer stride");
    }
    const std::array<MemoryRange, 4> record_ranges{
        tensor_range(records.conv, kOp), tensor_range(records.key, kOp),
        tensor_range(records.value, kOp), tensor_range(records.gate, kOp)};
    for (std::int32_t layer = 0; layer < record.layers; ++layer) {
        const MemoryRange conv =
            layer_range(states.conv_layer0, states.conv_layer_stride_bytes, layer, kOp);
        const MemoryRange recurrent =
            layer_range(states.recurrent_layer0, states.recurrent_layer_stride_bytes, layer, kOp);
        for (const MemoryRange range : record_ranges) {
            if (overlaps(range, conv) || overlaps(range, recurrent)) {
                throw std::invalid_argument(std::string(kOp) + ": records overlap state storage");
            }
        }
        for (std::int32_t other = 0; other < record.layers; ++other) {
            const MemoryRange other_recurrent = layer_range(
                states.recurrent_layer0, states.recurrent_layer_stride_bytes, other, kOp);
            if (overlaps(conv, other_recurrent)) {
                throw std::invalid_argument(std::string(kOp) + ": state layer regions overlap");
            }
        }
    }
}

} // namespace

GdpReplayFoldPlan::GdpReplayFoldPlan(const GdnReplayRecords& records,
                                     LinearAttentionStateAllLayersView states)
    : records_(records), states_(states) {
    validate_states(records_, states_, validate_records(records_));
}

void GdpReplayFoldPlan::execute(std::span<const GdnReplayFoldRow> rows, cudaStream_t stream) const {
    if (rows.empty() || rows.size() > static_cast<std::size_t>(records_.spec.record_capacity)) {
        throw std::invalid_argument(std::string(kOp) + ": active row count is out of range");
    }
    gdp::FoldArgs args;
    bool any = false;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const GdnReplayFoldRow& row = rows[r];
        if (row.source_state_slot < 0 || row.source_state_slot >= states_.spec.slot_count ||
            row.destination_state_slot < 0 ||
            row.destination_state_slot >= states_.spec.slot_count) {
            throw std::invalid_argument(std::string(kOp) + ": linear state slot is out of range");
        }
        if (row.commit_columns < 0 || row.commit_columns > records_.spec.width) {
            throw std::invalid_argument(std::string(kOp) + ": commit extent is out of range");
        }
        for (std::size_t previous = 0; previous < r; ++previous) {
            if (rows[previous].destination_state_slot == row.destination_state_slot ||
                rows[previous].destination_state_slot == row.source_state_slot ||
                row.destination_state_slot == rows[previous].source_state_slot) {
                throw std::invalid_argument(std::string(kOp) +
                                            ": active state source/destination bindings overlap");
            }
        }
        args.row[r] = {row.source_state_slot, row.destination_state_slot, row.commit_columns, 0};
        any         = any || row.commit_columns > 0;
    }
    if (!any) { return; }
    args.conv_record            = static_cast<const __nv_bfloat16*>(records_.conv.data);
    args.key_record             = static_cast<const __nv_bfloat16*>(records_.key.data);
    args.value_record           = static_cast<const __nv_bfloat16*>(records_.value.data);
    args.gate_record            = static_cast<const float*>(records_.gate.data);
    args.conv_state             = static_cast<__nv_bfloat16*>(states_.conv_layer0.data);
    args.recurrent_state        = static_cast<float*>(states_.recurrent_layer0.data);
    args.conv_layer_stride      = states_.conv_layer_stride_bytes / 2;
    args.recurrent_layer_stride = states_.recurrent_layer_stride_bytes / 4;
    args.heads                  = states_.spec.value_heads;
    args.width                  = records_.spec.width;
    args.capacity               = records_.spec.record_capacity;
    args.layers                 = records_.spec.layers;
    args.rows                   = static_cast<std::int32_t>(rows.size());
    gdp::fold_launch(args, stream);
}

} // namespace ninfer::ops
