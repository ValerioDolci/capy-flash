#pragma once

// The media items of a prepared prompt, shared by the model families with a Vision tower.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::vision {

// The values are the token types of the prompt rows an item fills (text rows are 0).
enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

// An item's extent in the tower's native patches: temporal groups, rows and columns.
struct Grid {
    std::int32_t temporal = 0;
    std::int32_t height   = 0;
    std::int32_t width    = 0;
};

// Prompt tokens [begin, begin + count).
struct TokenSpan {
    std::size_t begin = 0;
    std::size_t count = 0;
};

struct Item {
    Modality modality = Modality::Image;
    Grid grid;
    // The item's rows among the patch rows of all items of the prompt, in item order.
    std::size_t patch_begin = 0;
    std::size_t patch_count = 0;
    // SHA-256 of the owned encoded media bytes. Grid/modality/span identity is carried
    // separately so this digest binds the content without retaining the request payload.
    std::array<std::uint8_t, 32> content_digest{};
    // A video's time of each temporal group, in seconds.
    std::vector<double> timestamps;
    // The prompt rows that take the item's merged embeddings, in their order (a video has one
    // span per temporal group).
    std::vector<TokenSpan> token_spans;
};

// The BF16 bits of a finite `value`, rounded to nearest with ties to even.
[[nodiscard]] constexpr std::uint16_t bf16_bits(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

// One item's patch rows.
struct Payload {
    // Exact row-major BF16 input consumed by the Vision patch projection.
    std::unique_ptr<std::uint16_t[]> patches;
    std::size_t patch_elements = 0;

    [[nodiscard]] std::span<std::uint16_t> mutable_span() noexcept {
        return {patches.get(), patch_elements};
    }

    [[nodiscard]] std::span<const std::uint16_t> span() const noexcept {
        return {patches.get(), patch_elements};
    }
};

} // namespace ninfer::models::vision
