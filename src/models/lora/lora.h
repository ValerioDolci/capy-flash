#pragma once

#include "artifact/schema.h"
#include "artifact/shard_projection.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::lora {

// A LoRA adapter on the host, sharded for the ranks (docs/maintainer/glimmer-lora.md,
// qwen4-lora.md). B holds S * scaling, multiplied in once by load_lora(); execution applies
// y += B (A x) and no factor.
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

// One layer's operands, in the order of Spec::layers.
using LoraLayer = std::vector<LoraGroup>;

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

struct Leaf {
    std::string_view name;
    std::uint64_t n, k; // the base projection [n, k]
};

// Consecutive rows of an operand: the rows `rows` of B of leaf `leaf`, which are the base parameter
// `name` of the layer and take its shard.
struct Part {
    std::size_t leaf = 0;
    std::string_view name;
    std::vector<artifact::SliceRange> rows;
};

// One Linear operand of a layer: the sites that share its input and, in the row order of the rank's
// parent, its rows. Without parts every leaf is one base parameter, whole, in the order of leaves.
struct Operand {
    std::vector<Leaf> leaves;
    std::vector<Part> parts = {};
};

// What a model family gives the loader.
struct Spec {
    std::vector<std::vector<Operand>> layers;
    // Checks the members of the file's text config besides kind, format_version and sites.
    std::function<void(const artifact::Json& config)> check_config;
    // The family's logical_shard() for the ranks of load_lora().
    std::function<artifact::LogicalShard(std::string_view name, const artifact::Shape& shape)>
        shard;
};

// Throws unless the member `key` of `config` is `wanted`.
void expect(const artifact::Json& config, const char* key, const artifact::Json& wanted);

// Reads and checks the whole adapter against the model and shards it for `tp` ranks. Throws
// std::invalid_argument "--lora: <file>: ..." for anything the engine would not apply exactly.
[[nodiscard]] Lora load_lora(const LoraOptions& options, const Spec& spec, int tp);

} // namespace ninfer::models::lora
