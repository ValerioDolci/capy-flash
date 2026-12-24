#include "ninfer/ops/copy_rows.h"

#include "core/device.h"
#include "ops/common/pdl_launch.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

template <class Word>
__global__ void copy_rows_kernel(Word* __restrict__ destination, const Word* __restrict__ source,
                                 std::size_t source_pitch_words, std::size_t row_words,
                                 std::size_t columns) {
    detail::pdl_enter();
    const std::size_t total  = row_words * columns;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += stride) {
        const std::size_t column = i / row_words;
        const std::size_t word   = i - column * row_words;
        destination[i]           = source[column * source_pitch_words + word];
    }
}

template <class Word>
void launch(void* destination, const void* source, std::size_t source_pitch, std::size_t row_bytes,
            std::size_t columns, cudaStream_t stream) {
    const std::size_t w     = sizeof(Word);
    const std::size_t total = row_bytes / w * columns;
    const std::size_t want  = (total + 255) / 256;
    const int blocks        = static_cast<int>(want < 1 ? 1 : (want > 1024 ? 1024 : want));
    detail::launch_maybe_dependent(
        columns <= detail::kDependentLaunchMaxTokens, dim3(blocks), dim3(256), 0, stream,
        copy_rows_kernel<Word>, static_cast<Word*>(destination), static_cast<const Word*>(source),
        source_pitch / w, row_bytes / w, columns);
}

// The parts of split_rows() in words of their common alignment.
template <class Word>
struct RowParts {
    Word* destination[kMaxRowParts];
    std::uint32_t begin[kMaxRowParts + 1]; // word offsets in a column; unused parts are empty
};

template <class Word>
__global__ void split_rows_kernel(RowParts<Word> parts, const Word* __restrict__ source,
                                  std::uint32_t source_pitch_words, std::uint32_t columns) {
    detail::pdl_enter();
    const std::uint32_t row_words = parts.begin[kMaxRowParts];
    const std::uint32_t total     = row_words * columns;
    const std::uint32_t stride    = gridDim.x * blockDim.x;
    for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const std::uint32_t column = i / row_words;
        const std::uint32_t word   = i - column * row_words;
        int part                   = 0;
        while (word >= parts.begin[part + 1]) { ++part; }
        const std::uint32_t width = parts.begin[part + 1] - parts.begin[part];
        parts.destination[part][column * width + word - parts.begin[part]] =
            source[column * source_pitch_words + word];
    }
}

template <class Word>
void launch_split(std::span<const RowPart> parts, const void* source, std::size_t source_pitch,
                  std::size_t columns, cudaStream_t stream) {
    constexpr std::size_t w = sizeof(Word);
    RowParts<Word> packed{};
    std::size_t words = 0;
    for (std::size_t p = 0; p < kMaxRowParts; ++p) {
        packed.begin[p] = static_cast<std::uint32_t>(words);
        if (p < parts.size()) {
            packed.destination[p] = static_cast<Word*>(parts[p].destination);
            words += parts[p].row_bytes / w;
        }
    }
    packed.begin[kMaxRowParts] = static_cast<std::uint32_t>(words);
    const std::size_t blocks =
        std::clamp<std::size_t>((words * columns + 255) / 256, 1, std::size_t{1024});
    detail::launch_maybe_dependent(
        columns <= detail::kDependentLaunchMaxTokens, dim3(static_cast<unsigned>(blocks)),
        dim3(256), 0, stream, split_rows_kernel<Word>, packed, static_cast<const Word*>(source),
        static_cast<std::uint32_t>(source_pitch / w), static_cast<std::uint32_t>(columns));
}

} // namespace

void copy_rows(void* destination, const void* source, std::size_t source_pitch,
               std::size_t row_bytes, std::size_t columns, cudaStream_t stream) {
    if (row_bytes == 0 || columns == 0) { return; }
    const auto aligned = [&](std::size_t a) {
        return ((reinterpret_cast<std::uintptr_t>(destination) |
                 reinterpret_cast<std::uintptr_t>(source) | source_pitch | row_bytes) %
                a) == 0;
    };
    if (aligned(16)) {
        launch<uint4>(destination, source, source_pitch, row_bytes, columns, stream);
    } else if (aligned(4)) {
        launch<std::uint32_t>(destination, source, source_pitch, row_bytes, columns, stream);
    } else {
        launch<std::uint8_t>(destination, source, source_pitch, row_bytes, columns, stream);
    }
}

void split_rows(std::span<const RowPart> parts, const void* source, std::size_t source_pitch,
                std::size_t columns, cudaStream_t stream) {
    if (parts.empty() || parts.size() > kMaxRowParts) {
        throw std::invalid_argument("split_rows: between 1 and 4 parts");
    }
    std::uintptr_t bits   = reinterpret_cast<std::uintptr_t>(source) | source_pitch;
    std::size_t row_bytes = 0;
    for (const RowPart& part : parts) {
        if (part.destination == nullptr || part.row_bytes == 0) {
            throw std::invalid_argument("split_rows: empty part");
        }
        bits |= reinterpret_cast<std::uintptr_t>(part.destination) | part.row_bytes;
        row_bytes += part.row_bytes;
    }
    if (row_bytes > source_pitch || row_bytes * columns > UINT32_MAX) {
        throw std::invalid_argument("split_rows: the parts exceed the source");
    }
    if (columns == 0) { return; }
    if (bits % 16 == 0) {
        launch_split<uint4>(parts, source, source_pitch, columns, stream);
    } else if (bits % 4 == 0) {
        launch_split<std::uint32_t>(parts, source, source_pitch, columns, stream);
    } else {
        launch_split<std::uint8_t>(parts, source, source_pitch, columns, stream);
    }
}

} // namespace ninfer::ops
