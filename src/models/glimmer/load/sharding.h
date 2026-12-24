#pragma once

#include "artifact/binder.h"
#include "artifact/shard_projection.h"
#include "models/glimmer/config.h"
#include "models/glimmer/load/bindings.h"

#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer::loading {

// Tensor-parallel placement of one logical parameter (artifact::LogicalShard). At tp 1 every
// parameter is whole on device 0. At tp 2, heads split into contiguous per-rank blocks (32/2 ->
// 16/1 for the released model), so a rank's query heads keep their KV head:
//
//   Rows        attention/{query,gate} by query heads; attention/{key,value} by KV heads (the
//               rank's attention input parent is query_r | key_r | value_r | gate_r);
//               ffn/{gate,up} by halves of F (the rank's parent is gate_r | up_r);
//               text/output_head by halves of the padded vocabulary.
//   Columns     attention/output over its query-head input; ffn/down over its half of F.
//   Replicated  the token embedding and its global scale, the four norms of every layer and the
//               final norm.
//   HostMapped  with options.embedding_host, at tp 1 too: text/token_embedding and its global
//               scale, one copy in mapped page-locked host memory that every rank reads in place;
//               the vision tower, always: it streams from that copy (execution/vision.h).
//
// Every per-rank slice is a complete parent with the artifact's one NVFP4 divisor
// (artifact/slices.h). Throws std::invalid_argument unless options.tp is 1 or 2, for a parameter
// without a rule, and for a head count or width that does not divide by options.tp.
[[nodiscard]] artifact::LogicalShard logical_shard(std::string_view name,
                                                   const artifact::Shape& shape,
                                                   const TextConfig& config,
                                                   const LoadOptions& options);

// The parent placements (artifact::ParentPlacements) of every parameter. Indexed by object;
// parents that no parameter demands stay empty.
[[nodiscard]] std::vector<std::optional<artifact::ShardPlacement>>
parent_placements(std::span<const PendingWeight> weights, std::size_t object_count,
                  const artifact::GeometryLookup& geometry, const TextConfig& config,
                  const LoadOptions& options);

// Installs the combined placements on a Binder planned for options.tp devices; no-op at tp 1
// unless options.embedding_host or options.vision, whose HostMapped parents need the resolver
// there too.
void install_shard_resolver(artifact::Binder& binder, std::span<const PendingWeight> weights,
                            const TextConfig& config, const LoadOptions& options);

} // namespace ninfer::models::glimmer::loading
