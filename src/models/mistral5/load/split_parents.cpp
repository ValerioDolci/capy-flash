#include "models/mistral5/load/split_parents.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/split_bf16.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace ninfer::models::mistral5::loading {
namespace {

Weight matrix(const WeightParent& parent) {
    return native_weight(
        {parent.geometry.shape, {WeightRegion{&parent, 0, parent.geometry.elements}}});
}

// The geometry of `bytes` bytes of planes, read off their addresses.
WeightGeometry split_geometry(const WeightGeometry& words, const ops::SplitBf16& planes,
                              std::uint64_t bytes) {
    const auto offset = [&](const void* plane) {
        return static_cast<std::uint64_t>(static_cast<const std::uint8_t*>(plane) - planes.high);
    };
    const std::uint64_t n = words.shape.at(0), k = words.shape.at(1);
    WeightGeometry out;
    out.format              = QType::BF16_SPLIT12;
    out.layout              = QuantLayout::SplitPlanes;
    out.shape               = words.shape;
    out.elements            = words.elements;
    out.bytes               = bytes;
    out.padded_columns      = k;
    out.code_bytes_per_row  = k;
    out.high_bytes_per_row  = k / 2;
    out.scale_bytes_per_row = sizeof(ops::SplitBf16Row);
    out.code_bytes          = n * out.code_bytes_per_row;
    out.high_offset         = offset(planes.low);
    out.high_bytes          = n * out.high_bytes_per_row;
    out.scale_offset        = offset(planes.rows);
    out.scale_bytes         = n * out.scale_bytes_per_row;
    out.exception_offset    = offset(planes.exceptions);
    return out;
}

// The BF16 words of an FP32 matrix, none when a value is not a BF16 one.
std::vector<std::uint16_t> narrowed(const WeightParent& parent) {
    std::vector<std::uint32_t> values(static_cast<std::size_t>(parent.geometry.elements));
    CUDA_CHECK(cudaMemcpy(values.data(), parent.data, values.size() * sizeof(std::uint32_t),
                          cudaMemcpyDeviceToHost));
    std::vector<std::uint16_t> words(values.size());
    std::uint32_t seen = 0;
    for (std::size_t i = 0; i < values.size(); ++i) {
        seen |= values[i];
        words[i] = static_cast<std::uint16_t>(values[i] >> 16);
    }
    if ((seen & 0xFFFFU) != 0) { words.clear(); }
    return words;
}

} // namespace

SplitParents split_parents(std::span<const WeightParent> matrices) {
    SplitParents out;
    if (matrices.empty()) { return out; }
    std::size_t rows = 0;
    for (const auto& parent : matrices) {
        rows += static_cast<std::size_t>(parent.geometry.shape.at(0));
    }
    const DeviceBuffer records(rows * sizeof(ops::SplitBf16Row));

    struct Item {
        Weight words;                      // a BF16 matrix
        ops::SplitBf16Row* rows = nullptr; // its split planes' rows; null when it stays as it is
        std::vector<std::uint16_t> narrow; // the words of an FP32 matrix of BF16 values
        std::size_t bytes = 0;
    };

    std::vector<Item> items;
    items.reserve(matrices.size());
    constexpr std::size_t kAlignment = 256;
    std::size_t capacity             = 0;
    auto* next                       = static_cast<ops::SplitBf16Row*>(records.p);
    for (const auto& parent : matrices) {
        Item item;
        item.bytes = static_cast<std::size_t>(parent.geometry.bytes);
        if (parent.geometry.format == QType::FP32) {
            item.narrow = narrowed(parent);
            if (!item.narrow.empty()) { item.bytes = item.narrow.size() * sizeof(std::uint16_t); }
        } else {
            item.words                = matrix(parent);
            const std::int64_t listed = ops::split_bf16_measure(item.words, next);
            const std::size_t planes  = ops::split_bf16_bytes(item.words.n, item.words.k, listed);
            if (planes < item.bytes) {
                item.rows  = next;
                item.bytes = planes;
            }
            next += item.words.n;
        }
        capacity += (item.bytes + kAlignment - 1) / kAlignment * kAlignment;
        items.push_back(std::move(item));
    }
    out.storage = std::make_unique<DeviceArena>(capacity);
    out.parents.reserve(matrices.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        const Item& item   = items[i];
        void* const data   = out.storage->alloc_bytes(item.bytes, kAlignment).data;
        WeightParent split = matrices[i];
        split.data         = static_cast<const std::byte*>(data);
        if (item.rows != nullptr) {
            split.geometry = split_geometry(
                split.geometry, ops::split_bf16_pack(item.words, item.rows, data), item.bytes);
        } else if (!item.narrow.empty()) {
            split.geometry =
                weight_geometry(QType::BF16, QuantLayout::Contiguous, split.geometry.shape);
            CUDA_CHECK(cudaMemcpy(data, item.narrow.data(), item.bytes, cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(data, matrices[i].data, item.bytes, cudaMemcpyDeviceToDevice));
        }
        out.parents.push_back(std::move(split));
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return out;
}

void split_staged_parents(artifact::MaterializedArtifact& materialized, int rank, int device) {
    const ScopedCurrentDevice scope(device);
    std::vector<WeightParent> staged;
    for (const auto handle : materialized.staged_parents(rank)) {
        staged.push_back(materialized.device_parent(handle, rank));
    }
    SplitParents split = split_parents(staged);
    materialized.replace_staged_parents(rank, std::move(split.storage), split.parents);
}

} // namespace ninfer::models::mistral5::loading
