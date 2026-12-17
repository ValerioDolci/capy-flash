#include "artifact/shard_projection.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ninfer::artifact {
namespace shard_rules {

void reject(std::string_view name, const std::string& reason) {
    throw std::invalid_argument(std::string(name) + ": tensor parallelism " + reason);
}

LogicalShard whole(ShardAxis axis, int device) { return {.axis = axis, .device = device}; }

LogicalShard even(std::string_view name, ShardAxis axis, std::uint64_t total, std::uint64_t units,
                  int tp) {
    const auto parts = static_cast<std::uint64_t>(tp);
    if (!units || total % units || units % parts) {
        reject(name, "requires " + std::to_string(units) + " units of " + std::to_string(total) +
                         " to divide by " + std::to_string(tp));
    }
    LogicalShard out{.axis = axis};
    const auto count = total / parts;
    for (int device = 0; device < tp; ++device) {
        out.ranges[static_cast<std::size_t>(device)].push_back(
            {static_cast<std::uint64_t>(device) * count, count});
    }
    return out;
}

std::uint64_t leading(std::string_view name, const Shape& shape) {
    if (shape.empty()) { reject(name, "requires a shaped parameter"); }
    return shape.front();
}

std::uint64_t trailing(std::string_view name, const Shape& shape) {
    if (shape.size() != 2) { reject(name, "splits the second axis of a matrix only"); }
    return shape.back();
}

} // namespace shard_rules

namespace {

std::uint64_t row_elements(const Shape& shape) {
    return shape.size() > 1 ? weight_element_count(std::span(shape).subspan(1)) : 1;
}

// Sorts, rejects overlaps and joins adjacent ranges; an exact duplicate is one range.
void normalize(std::vector<SliceRange>& ranges, const std::string& id) {
    std::sort(ranges.begin(), ranges.end(), [](const SliceRange& a, const SliceRange& b) {
        return a.begin != b.begin ? a.begin < b.begin : a.count < b.count;
    });
    ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
    std::vector<SliceRange> out;
    for (const auto& range : ranges) {
        if (!out.empty() && out.back().begin + out.back().count > range.begin) {
            throw std::invalid_argument(id + ": tensor-parallel ranges overlap");
        }
        if (!out.empty() && out.back().begin + out.back().count == range.begin) {
            out.back().count += range.count;
        } else {
            out.push_back(range);
        }
    }
    ranges = std::move(out);
}

// Every index of [0, extent) belongs to exactly one device.
void require_partition(const ShardPlacement& placement, int tp, std::uint64_t extent,
                       const std::string& id) {
    std::vector<SliceRange> all;
    for (int device = 0; device < tp; ++device) {
        const auto& ranges = placement.device_ranges[static_cast<std::size_t>(device)];
        if (ranges.empty()) {
            throw std::invalid_argument(id + ": tensor-parallel placement leaves device " +
                                        std::to_string(device) + " empty");
        }
        all.insert(all.end(), ranges.begin(), ranges.end());
    }
    normalize(all, id);
    if (all.size() != 1 || all.front().begin != 0 || all.front().count != extent) {
        throw std::invalid_argument(id + ": tensor-parallel ranges do not cover the parent");
    }
}

} // namespace

ParentPlacements::ParentPlacements(std::size_t object_count, GeometryLookup geometry)
    : geometry_(std::move(geometry)), parents_(object_count) {}

void ParentPlacements::add(const ParameterReference& parameter,
                           std::span<const std::string> source_objects, const LogicalShard& shard) {
    const auto& name      = parameter.name;
    const auto row        = row_elements(parameter.shape);
    std::uint64_t logical = 0; // Logical element offset of the current part.
    for (std::size_t i = 0; i < parameter.binding.parts.size(); ++i) {
        const auto& part   = parameter.binding.parts[i];
        const auto& parent = geometry_(part.object);
        auto& state        = parents_.at(part.object.index);
        auto& id           = state.id;
        if (id.empty()) { id = i < source_objects.size() ? source_objects[i] : name; }
        if (!state.placement) {
            state.placement = ShardPlacement{.axis = shard.axis, .device = shard.device};
            state.first     = name;
        } else if (state.placement->axis != shard.axis || state.placement->device != shard.device) {
            throw std::invalid_argument(
                id + ": " + state.first + " and " + name +
                " share a parent with different tensor-parallel placements");
        }
        if (shard.axis == ShardAxis::Rows) {
            // Logical row ranges intersect this part's element range as whole parent rows.
            const auto parent_row = row_elements(parent.shape);
            const auto length     = part.end - part.begin;
            for (std::size_t device = 0; device < shard.ranges.size(); ++device) {
                for (const auto& range : shard.ranges[device]) {
                    const auto first = std::max(range.begin * row, logical);
                    const auto last = std::min((range.begin + range.count) * row, logical + length);
                    if (first >= last) { continue; }
                    const auto begin = part.begin + (first - logical);
                    const auto end   = part.begin + (last - logical);
                    if (begin % parent_row || end % parent_row) {
                        throw std::invalid_argument(
                            name + ": a row split does not fall on rows of parent " + id);
                    }
                    state.placement->device_ranges[device].push_back(
                        {begin / parent_row, (end - begin) / parent_row});
                }
            }
        } else if (shard.axis == ShardAxis::Columns) {
            // A column split narrows every parent row: the parent must have the logical row
            // width and this parameter must bind whole parent rows.
            const auto columns = parameter.shape.back();
            if (parent.shape.size() != 2 || parent.shape[1] != columns || part.begin % columns ||
                part.end % columns) {
                throw std::invalid_argument(name + ": a column split requires whole rows of " + id);
            }
            auto& ranges = state.placement->device_ranges;
            if (std::all_of(ranges.begin(), ranges.end(),
                            [](const auto& list) { return list.empty(); })) {
                ranges = shard.ranges;
            } else if (ranges != shard.ranges) {
                throw std::invalid_argument(id + ": " + state.first + " and " + name +
                                            " split the columns of one parent differently");
            }
        }
        logical += part.end - part.begin;
    }
}

std::vector<std::optional<ShardPlacement>> ParentPlacements::finish(int tp) {
    std::vector<std::optional<ShardPlacement>> out(parents_.size());
    for (std::size_t object = 0; object < parents_.size(); ++object) {
        auto& placement = parents_[object].placement;
        const auto& id  = parents_[object].id;
        if (!placement) { continue; }
        if (is_sharded(placement->axis)) {
            const auto& parent = geometry_(ObjectHandle{object});
            for (auto& ranges : placement->device_ranges) { normalize(ranges, id); }
            const auto extent = placement->axis == ShardAxis::Rows
                                    ? parent.elements / row_elements(parent.shape)
                                    : parent.shape.at(1);
            require_partition(*placement, tp, extent, id);
        }
        out[object] = std::move(placement);
    }
    return out;
}

void install_shard_resolver(Binder& binder, int tp, const PlacementCombiner& combine) {
    if (binder.device_count() != tp) {
        throw std::logic_error("Binder device count differs from tensor parallelism");
    }
    const auto& reader = binder.reader();
    auto placements    = combine(
        reader.directory().objects.size(),
        [&](ObjectHandle object) -> const WeightGeometry& { return reader.geometry(object); });
    binder.set_shard_resolver(
        [placements = std::move(placements), &reader](ObjectHandle object, const WeightGeometry&) {
            const auto& placement = placements.at(object.index);
            if (!placement) {
                throw ArtifactError(object_id(reader.directory().object(object)) +
                                    ": device parent has no logical tensor-parallel placement");
            }
            return *placement;
        });
}

} // namespace ninfer::artifact
