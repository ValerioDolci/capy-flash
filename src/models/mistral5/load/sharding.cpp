#include "models/mistral5/load/sharding.h"

#include <array>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::loading {
namespace {

using artifact::LogicalShard;
using artifact::ShardAxis;
using namespace artifact::shard_rules;

// The leaf after "text/layers/<b>/" or "mtp/layers/<b>/", or empty outside a block.
std::string_view block_leaf(std::string_view name) {
    for (const std::string_view prefix : {"text/layers/", "mtp/layers/"}) {
        if (!name.starts_with(prefix)) { continue; }
        const auto slash = name.find('/', prefix.size());
        return slash == std::string_view::npos ? std::string_view{} : name.substr(slash + 1);
    }
    return {};
}

bool replicated_leaf(std::string_view leaf) {
    return leaf.starts_with("attn_conn/") || leaf.starts_with("ffn_conn/") || leaf == "attn_norm" ||
           leaf == "ffn_norm" || leaf == "attention/key" || leaf == "attention/value" ||
           leaf.starts_with("indexer/") || leaf == "moe/shortcut_read" ||
           leaf == "moe/shortcut_norm" || leaf == "moe/router" || leaf == "moe/router_bias" ||
           leaf == "moe/down" || leaf == "moe/latent_norm" || leaf == "moe/up";
}

// The q|k|v channels of the GDP convolution [4, C] (columns): each rank keeps the channels of its
// own heads in every section, in that order.
LogicalShard gdp_conv_shard(std::string_view name, const artifact::Shape& shape,
                            const TextConfig& c, int tp) {
    if (trailing(name, shape) != c.gdp_conv_channels()) {
        reject(name, "requires q|k|v convolution channels");
    }
    LogicalShard out{.axis = ShardAxis::Columns};
    const std::array<std::array<std::uint64_t, 2>, 3> sections{
        {{0, c.gdp_query_rows()},
         {c.gdp_query_rows(), c.gdp_key_rows()},
         {c.gdp_query_rows() + c.gdp_key_rows(), c.gdp_value_rows()}}};
    for (const auto& [begin, width] : sections) {
        const auto split = even(name, ShardAxis::Columns, width, c.gdp_heads, tp);
        for (std::size_t device = 0; device < split.ranges.size(); ++device) {
            for (const auto& range : split.ranges[device]) {
                out.ranges[device].push_back({begin + range.begin, range.count});
            }
        }
    }
    return out;
}

LogicalShard block_shard(std::string_view name, std::string_view leaf, const artifact::Shape& shape,
                         const TextConfig& c, int tp) {
    if (replicated_leaf(leaf)) { return whole(ShardAxis::Replicated); }
    if (leaf == "gdp/conv") { return gdp_conv_shard(name, shape, c, tp); }
    if (leaf == "gdp/output") {
        return even(name, ShardAxis::Columns, trailing(name, shape), c.gdp_heads, tp);
    }
    if (leaf == "attention/query") {
        return even(name, ShardAxis::Rows, leading(name, shape), c.num_attention_heads, tp);
    }
    if (leaf.starts_with("gdp/")) {
        return even(name, ShardAxis::Rows, leading(name, shape), c.gdp_heads, tp);
    }
    if (leaf == "attention/output") {
        return even(name, ShardAxis::Columns, trailing(name, shape), c.num_attention_heads, tp);
    }
    if (leaf == "moe/shared/up" || leaf == "ffn/up") {
        const auto rows = leading(name, shape);
        return even(name, ShardAxis::Rows, rows, rows, tp);
    }
    if (leaf == "moe/shared/down" || leaf == "ffn/down") {
        const auto columns = trailing(name, shape);
        return even(name, ShardAxis::Columns, columns, columns, tp);
    }
    reject(name, "has no placement for this parameter");
}

bool routed_expert(std::string_view name) {
    return !block_leaf(name).empty() && name.find("/moe/experts/") != std::string_view::npos;
}

LogicalShard shard_rule(std::string_view name, const artifact::Shape& shape, const Config& config,
                        const LoadOptions& options) {
    const int tp = options.tp;
    if (options.embedding_host && name == "text/token_embedding") {
        return whole(ShardAxis::HostMapped);
    }
    if (routed_expert(name)) { return whole(ShardAxis::HostMapped); }
    // The vision tower streams from its one page-locked host copy (execution/vision.h).
    if (name.starts_with("vision/")) { return whole(ShardAxis::HostMapped); }
    if (tp == 1) { return {}; }
    if (name == "text/token_embedding" || name == "text/final_norm" || name == "text/readout" ||
        name == "mtp/embedding_norm" || name == "mtp/hidden_norm" || name == "mtp/final_norm" ||
        name == "mtp/stem") {
        return whole(ShardAxis::Replicated);
    }
    if (name == "text/output_head") {
        const auto rows = leading(name, shape);
        return even(name, ShardAxis::Rows, rows, rows, tp);
    }
    if (const auto leaf = block_leaf(name); !leaf.empty()) {
        return block_shard(name, leaf, shape, config.text, tp);
    }
    reject(name, "has no placement for this parameter");
}

} // namespace

void validate_tensor_parallel_ranks(const LoadOptions& options) {
    if (options.tp < 1 || options.tp > static_cast<int>(artifact::kMaximumDevices)) {
        throw std::invalid_argument("tensor parallelism must be 1 or 2");
    }
    if (options.vision_rank < 0 || options.vision_rank >= options.tp ||
        (!options.vision && options.vision_rank != 0)) {
        throw std::invalid_argument("Mistral 5 vision rank must be one of the devices");
    }
}

LogicalShard logical_shard(std::string_view name, const artifact::Shape& shape,
                           const Config& config, const LoadOptions& options) {
    validate_tensor_parallel_ranks(options);
    return shard_rule(name, shape, config, options);
}

std::vector<std::optional<artifact::ShardPlacement>>
parent_placements(std::span<const PendingWeight> weights, std::size_t object_count,
                  const artifact::GeometryLookup& geometry, const Config& config,
                  const LoadOptions& options) {
    validate_tensor_parallel_ranks(options);
    artifact::ParentPlacements placements(object_count, geometry);
    for (const auto& weight : weights) {
        const auto& reference = weight.reference;
        placements.add(reference, weight.source_objects,
                       shard_rule(reference.name, reference.shape, config, options));
    }
    return placements.finish(options.tp);
}

void install_shard_resolver(artifact::Binder& binder, std::span<const PendingWeight> weights,
                            const Config& config, const LoadOptions& options) {
    artifact::install_shard_resolver(
        binder, options.tp,
        [&](std::size_t object_count, const artifact::GeometryLookup& geometry) {
            return parent_placements(weights, object_count, geometry, config, options);
        });
}

} // namespace ninfer::models::mistral5::loading
