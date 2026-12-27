#pragma once

#include "models/glimmer/config.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::glimmer::loading {

// A LoRA adapter on the host, sharded for the ranks (docs/maintainer/glimmer-lora.md). B holds
// S * scaling, multiplied in once by load_lora(); execution applies y += B (A x) and no factor.
struct LoraMatrix {
    std::uint32_t rows = 0, columns = 0;
    std::vector<std::uint16_t> values; // BF16, row-major
};

// The adapter of one Linear operand of a rank, a [R, K] and b [N, R]: the sites of the operand
// stacked in its row order (a: the sites' A, b: block-diagonal), R padded with zeros to a multiple
// of 8. Empty when the adapter has none of the operand's sites.
struct LoraGroup {
    LoraMatrix a, b;

    [[nodiscard]] bool present() const noexcept { return a.rows != 0; }
};

// One layer's operands: attention_input, attention_output, ffn_input, ffn_down
// (execution::LayerParameters).
using LoraLayer = std::array<LoraGroup, 4>;

struct Lora {
    std::string name;
    float scale            = 1.0F; // S (--lora-scale), already inside every b
    std::size_t sites      = 0;
    std::uint32_t max_rank = 0;
    std::array<std::vector<LoraLayer>, 2> ranks; // per tensor-parallel rank, per layer

    // Device bytes of a matrix, with its alignment, and of everything a rank uploads.
    [[nodiscard]] static std::size_t device_bytes(const LoraMatrix& matrix) noexcept {
        return (matrix.values.size() * sizeof(std::uint16_t) + 255) / 256 * 256;
    }

    [[nodiscard]] std::size_t rank_bytes(std::size_t rank) const noexcept;
};

// Reads and checks the whole adapter against the model and shards it for `tp` ranks. Throws
// std::invalid_argument "--lora: <file>: ..." for anything the engine would not apply exactly.
[[nodiscard]] Lora load_lora(const LoraOptions& options, const TextConfig& config, int tp);

} // namespace ninfer::models::glimmer::loading
