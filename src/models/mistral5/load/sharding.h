#pragma once

#include "artifact/binder.h"
#include "artifact/shard_projection.h"
#include "models/mistral5/config.h"
#include "models/mistral5/load/bindings.h"

#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5::loading {

// Tensor-parallel placement of one logical parameter (artifact::LogicalShard). At tp 2:
//
//   Rows     gdp/{query,key,value,gate,decay,beta,A_log,dt_bias,output_norm} by GDP heads (12 of
//            24 per rank, contiguous); attention/query by query heads (8 of 16); moe/shared/up and
//            ffn/up by intermediate rows; text/output_head by vocabulary.
//   Columns  gdp/conv [4, C] by the heads of its q, k and v sections (three ranges per rank);
//            gdp/output, attention/output by heads; moe/shared/down, ffn/down by intermediate.
//   Replicated  connections, norms, readout, attention/{key,value} (one parent: the single K/V
//            head), indexer/*,
//            moe/{shortcut_read,shortcut_norm,router,router_bias,down,latent_norm,up}, the MTP
//            norms and stem, text/token_embedding (HostMapped with options.embedding_host).
//   HostMapped  routed experts ({text,mtp}/layers/<b>/moe/experts/*), at every tp: each layer's
//            up and down banks are one mapped host copy, page-locked but for the layers that live
//            on the GPUs alone (device_expert_layers).
//
// Throws std::invalid_argument for a parameter without a rule or a width tp does not divide.
[[nodiscard]] artifact::LogicalShard logical_shard(std::string_view name,
                                                   const artifact::Shape& shape,
                                                   const Config& config,
                                                   const LoadOptions& options);

// Throws std::invalid_argument unless options.tp is 1 or 2.
void validate_tensor_parallel_ranks(const LoadOptions& options);

// The parent placements of every parameter, indexed by object.
[[nodiscard]] std::vector<std::optional<artifact::ShardPlacement>>
parent_placements(std::span<const PendingWeight> weights, std::size_t object_count,
                  const artifact::GeometryLookup& geometry, const Config& config,
                  const LoadOptions& options);

// Installs the combined placements on a Binder planned for options.tp devices (always: the
// expert banks are HostMapped at tp 1 too).
void install_shard_resolver(artifact::Binder& binder, std::span<const PendingWeight> weights,
                            const Config& config, const LoadOptions& options);

} // namespace ninfer::models::mistral5::loading
