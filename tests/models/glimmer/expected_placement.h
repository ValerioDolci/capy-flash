#pragma once

// The tensor-parallel placement the Glimmer tests expect for each logical parameter at tp 2,
// written from the parameter names alone (independent of load/sharding.cpp).

#include "artifact/slices.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::test::glimmer {

struct Expectation {
    artifact::ShardAxis axis = artifact::ShardAxis::Replicated;
    std::string kind; // inventory class
};

inline bool ends_with(const std::string& name, const std::string& suffix) {
    return name.size() >= suffix.size() &&
           name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline Expectation expected_placement(const std::string& name) {
    using artifact::ShardAxis;
    if (name == "text/output_head") { return {ShardAxis::Rows, "output head"}; }
    if (name == "text/token_embedding" || name == "text/token_embedding_global_scale") {
        return {ShardAxis::Replicated, "embedding"};
    }
    // Heads (query, gate, key, value) by rows; the output projection over its head columns.
    if (name.find("/attention/") != std::string::npos) {
        return {ends_with(name, "/output") ? ShardAxis::Columns : ShardAxis::Rows, "attention"};
    }
    // The FFN width halved: gate and up by rows, down by columns.
    if (name.find("/ffn/") != std::string::npos) {
        return {ends_with(name, "/down") ? ShardAxis::Columns : ShardAxis::Rows, "ffn"};
    }
    return {ShardAxis::Replicated, "norms"};
}

// The rank-local logical shape of a split parameter.
inline std::vector<std::uint64_t> rank_shape(std::vector<std::uint64_t> shape,
                                             artifact::ShardAxis axis) {
    if (axis == artifact::ShardAxis::Rows) { shape.front() /= 2; }
    if (axis == artifact::ShardAxis::Columns) { shape.back() /= 2; }
    return shape;
}

} // namespace ninfer::test::glimmer
