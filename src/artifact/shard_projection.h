#pragma once

#include "artifact/binder.h"
#include "artifact/slices.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::artifact {

// Tensor-parallel placement of one logical parameter, in the parameter's own coordinates:
// `ranges[d]` are the rows (Rows) or columns (Columns) device d computes with. The artifact
// objects stay opaque to the family rules that produce it; ParentPlacements maps these ranges
// through each Binding part onto the parent objects.
struct LogicalShard {
    ShardAxis axis = ShardAxis::Replicated;
    int device     = 0; // Holder under SingleDevice.
    std::array<std::vector<SliceRange>, kMaximumDevices> ranges;
};

// The vocabulary of a family's placement rules. Every rejection is std::invalid_argument
// "<name>: tensor parallelism <reason>".
namespace shard_rules {

[[noreturn]] void reject(std::string_view name, const std::string& reason);

// The complete parameter under `axis` (held by `device` under SingleDevice).
[[nodiscard]] LogicalShard whole(ShardAxis axis, int device = 0);

// Splits `total` into `tp` equal contiguous blocks aligned to `units` (heads, groups or rows).
[[nodiscard]] LogicalShard even(std::string_view name, ShardAxis axis, std::uint64_t total,
                                std::uint64_t units, int tp);

// The first axis of a shaped parameter, and the second axis of a matrix.
[[nodiscard]] std::uint64_t leading(std::string_view name, const Shape& shape);
[[nodiscard]] std::uint64_t trailing(std::string_view name, const Shape& shape);

} // namespace shard_rules

using GeometryLookup = std::function<const WeightGeometry&(ObjectHandle)>;

// Combines the logical placements of every parameter bound to one parent. Row ranges map
// through the Binding parts to whole parent rows and must partition the parent; column ranges
// must agree across parameters and partition its columns; complete-parent kinds must agree.
// Parameters that share a parent's rows may demand the same range twice: an exact duplicate is
// one range. Every violation is std::invalid_argument.
class ParentPlacements {
public:
    ParentPlacements(std::size_t object_count, GeometryLookup geometry);

    // `source_objects[i]` names the object of Binding part i in diagnostics; without it the
    // parameter's name does.
    void add(const ParameterReference& parameter, std::span<const std::string> source_objects,
             const LogicalShard& shard);

    // Checks and hands over the combined placements for `tp` devices, indexed by object; parents
    // that no parameter demands stay empty.
    [[nodiscard]] std::vector<std::optional<ShardPlacement>> finish(int tp);

private:
    struct Parent {
        std::optional<ShardPlacement> placement;
        std::string id;    // The object, for diagnostics.
        std::string first; // First logical parameter, for diagnostics.
    };

    GeometryLookup geometry_;
    std::vector<Parent> parents_;
};

// The family's parent placements over the reader's objects (ParentPlacements::finish).
using PlacementCombiner = std::function<std::vector<std::optional<ShardPlacement>>(
    std::size_t object_count, const GeometryLookup& geometry)>;

// Installs the placements `combine` computes as the shard resolver of a Binder planned for `tp`
// devices. Binding a device parent without a placement is an ArtifactError.
void install_shard_resolver(Binder& binder, int tp, const PlacementCombiner& combine);

} // namespace ninfer::artifact
