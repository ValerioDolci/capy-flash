#pragma once

// Row blocks of a projection that computes several operands at once.

#include "core/tensor.h"
#include "ninfer/ops/copy_rows.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <stdexcept>

#include <cuda_runtime.h>

namespace ninfer::models::mistral5::execution {

// The leading consecutive row blocks of a contiguous [R,T] matrix as contiguous [rows,T] tensors:
// views for one column, else copies into `parts`. A round's few columns take one launch; a prompt
// chunk takes one per part, each with the widest word its own part allows.
inline constexpr std::int64_t kOneLaunchColumns = 8;

inline void split_row_blocks(const Tensor& source, std::span<Tensor> parts, cudaStream_t stream) {
    const std::size_t element  = dtype_size(source.dtype);
    const std::int64_t columns = source.numel() / source.ne[0];
    std::array<ops::RowPart, ops::kMaxRowParts> blocks{};
    if (parts.size() > blocks.size()) {
        throw std::logic_error("Mistral 5: too many row blocks in one split");
    }
    std::size_t row0 = 0;
    for (std::size_t p = 0; p < parts.size(); ++p) {
        const auto rows = static_cast<std::size_t>(parts[p].ne[0]);
        if (columns == 1) { parts[p].data = static_cast<std::byte*>(source.data) + row0 * element; }
        blocks[p] = {parts[p].data, rows * element};
        row0 += rows;
    }
    if (columns == 1) { return; }
    const std::size_t pitch = static_cast<std::size_t>(source.ne[0]) * element;
    if (columns <= kOneLaunchColumns) {
        ops::split_rows(std::span(blocks).first(parts.size()), source.data, pitch,
                        static_cast<std::size_t>(columns), stream);
        return;
    }
    const auto* from = static_cast<const std::byte*>(source.data);
    for (std::size_t p = 0; p < parts.size(); ++p) {
        ops::copy_rows(blocks[p].destination, from, pitch, blocks[p].row_bytes,
                       static_cast<std::size_t>(columns), stream);
        from += blocks[p].row_bytes;
    }
}

// Rows from row0 of a contiguous [R, W B] matrix as [inner..., W, B], in place: the columns keep
// the matrix's stride. For Ops that take strided columns.
inline Tensor row_block_view(const Tensor& source, std::int32_t row0,
                             std::initializer_list<std::int32_t> shape) {
    Tensor part(static_cast<std::byte*>(source.data) + row0 * source.nb[0], source.dtype, shape);
    const std::size_t column = shape.size() - 2;
    part.nb[column]          = source.nb[1];
    part.nb[column + 1]      = source.nb[1] * part.ne[column];
    return part;
}

} // namespace ninfer::models::mistral5::execution
