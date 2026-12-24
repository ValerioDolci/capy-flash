#include "models/glimmer/load/sharding.h"

#include <charconv>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::loading {
namespace {

using artifact::LogicalShard;
using artifact::ShardAxis;
using namespace artifact::shard_rules;

std::uint32_t number(std::string_view name, std::string_view digits) {
    std::uint32_t value     = 0;
    const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (error != std::errc{} || end != digits.data() + digits.size()) {
        reject(name, "has a malformed index");
    }
    return value;
}

LogicalShard layer_shard(std::string_view name, std::string_view leaf, const artifact::Shape& shape,
                         const TextConfig& c, int tp) {
    if (leaf == "attention/query" || leaf == "attention/gate") {
        return even(name, ShardAxis::Rows, leading(name, shape), c.num_attention_heads, tp);
    }
    if (leaf == "attention/key" || leaf == "attention/value") {
        return even(name, ShardAxis::Rows, leading(name, shape), c.num_key_value_heads, tp);
    }
    if (leaf == "attention/output") {
        return even(name, ShardAxis::Columns, trailing(name, shape), c.num_attention_heads, tp);
    }
    if (leaf == "ffn/gate" || leaf == "ffn/up") {
        const auto rows = leading(name, shape);
        return even(name, ShardAxis::Rows, rows, rows, tp);
    }
    if (leaf == "ffn/down") {
        const auto columns = trailing(name, shape);
        return even(name, ShardAxis::Columns, columns, columns, tp);
    }
    if (leaf == "input_norm" || leaf == "post_attention_norm" || leaf == "pre_ffn_norm" ||
        leaf == "post_ffn_norm") {
        return whole(ShardAxis::Replicated);
    }
    reject(name, "has no placement for this parameter");
}

// The heads of `extent` rows or columns of D = kHeadDim (the drafter's heads have the Text's D).
std::uint64_t heads(std::string_view name, std::uint64_t extent) {
    if (extent == 0 || extent % kHeadDim != 0) { reject(name, "is not a whole number of heads"); }
    return extent / kHeadDim;
}

// The DFlash2 drafter at tp 2: like the Text layers, query heads (and their output columns), KV
// heads and halves of the MLP per rank; the rank's key|value parent is key_r | value_r.
// Everything else is replicated.
LogicalShard dflash2_shard(std::string_view name, const artifact::Shape& shape, int tp) {
    constexpr std::string_view layers = "dflash2/layers/";
    if (name.starts_with(layers)) {
        const auto slash = name.find('/', layers.size());
        if (slash == std::string_view::npos) { reject(name, "names no drafter layer"); }
        (void)number(name, name.substr(layers.size(), slash - layers.size()));
        const auto leaf = name.substr(slash + 1);
        if (leaf == "attention/query" || leaf == "attention/key" || leaf == "attention/value") {
            const auto rows = leading(name, shape);
            return even(name, ShardAxis::Rows, rows, heads(name, rows), tp);
        }
        if (leaf == "attention/output") {
            const auto columns = trailing(name, shape);
            return even(name, ShardAxis::Columns, columns, heads(name, columns), tp);
        }
        if (leaf == "mlp/gate" || leaf == "mlp/up") {
            const auto rows = leading(name, shape);
            return even(name, ShardAxis::Rows, rows, rows, tp);
        }
        if (leaf == "mlp/down") {
            const auto columns = trailing(name, shape);
            return even(name, ShardAxis::Columns, columns, columns, tp);
        }
        if (leaf == "input_norm" || leaf == "post_attention_norm" ||
            leaf == "attention/query_norm" || leaf == "attention/key_norm" ||
            leaf == "attention_conv/base_kernel" || leaf == "attention_conv/kernel_projection" ||
            leaf == "mlp_conv/base_kernel" || leaf == "mlp_conv/kernel_projection") {
            return whole(ShardAxis::Replicated);
        }
        reject(name, "has no placement for this parameter");
    }
    if (name == "dflash2/feature_projection" || name == "dflash2/context_norm" ||
        name == "dflash2/final_norm" || name == "dflash2/candidate_selector/hidden_projection" ||
        name == "dflash2/candidate_selector/predecessor_codebook" ||
        name == "dflash2/candidate_selector/successor_codebook") {
        return whole(ShardAxis::Replicated);
    }
    reject(name, "has no placement for this parameter");
}

LogicalShard shard_rule(std::string_view name, const artifact::Shape& shape, const TextConfig& c,
                        const LoadOptions& options) {
    const bool embedding =
        name == "text/token_embedding" || name == "text/token_embedding_global_scale";
    const bool codebook = name == "dflash2/candidate_selector/predecessor_codebook" ||
                          name == "dflash2/candidate_selector/successor_codebook";
    if (options.embedding_host && (embedding || codebook)) { return whole(ShardAxis::HostMapped); }
    if (name.starts_with("vision/")) { return whole(ShardAxis::HostMapped); }
    const int tp = options.tp;
    if (tp == 1) { return {}; }
    if (name.starts_with("dflash2/")) { return dflash2_shard(name, shape, tp); }
    if (embedding || name == "text/final_norm") { return whole(ShardAxis::Replicated); }
    if (name == "text/output_head") {
        const auto rows = leading(name, shape);
        return even(name, ShardAxis::Rows, rows, rows, tp);
    }
    constexpr std::string_view layers = "text/layers/";
    if (name.starts_with(layers)) {
        const auto slash = name.find('/', layers.size());
        if (slash != std::string_view::npos) {
            const auto layer = number(name, name.substr(layers.size(), slash - layers.size()));
            if (layer >= c.num_hidden_layers) { reject(name, "names no layer"); }
            return layer_shard(name, name.substr(slash + 1), shape, c, tp);
        }
    }
    reject(name, "has no placement for this parameter");
}

void validate_tp(const LoadOptions& options) {
    if (options.tp < 1 || options.tp > static_cast<int>(artifact::kMaximumDevices)) {
        throw std::invalid_argument("tensor parallelism must be 1 or 2");
    }
    if (options.vision_rank < 0 || options.vision_rank >= options.tp ||
        (!options.vision && options.vision_rank != 0)) {
        throw std::invalid_argument("Glimmer vision rank must be one of the devices");
    }
}

} // namespace

LogicalShard logical_shard(std::string_view name, const artifact::Shape& shape,
                           const TextConfig& config, const LoadOptions& options) {
    validate_tp(options);
    return shard_rule(name, shape, config, options);
}

std::vector<std::optional<artifact::ShardPlacement>>
parent_placements(std::span<const PendingWeight> weights, std::size_t object_count,
                  const artifact::GeometryLookup& geometry, const TextConfig& config,
                  const LoadOptions& options) {
    validate_tp(options);
    artifact::ParentPlacements placements(object_count, geometry);
    for (const auto& weight : weights) {
        const auto& reference = weight.reference;
        placements.add(reference, weight.source_objects,
                       shard_rule(reference.name, reference.shape, config, options));
    }
    return placements.finish(options.tp);
}

void install_shard_resolver(artifact::Binder& binder, std::span<const PendingWeight> weights,
                            const TextConfig& config, const LoadOptions& options) {
    if (options.tp == 1 && !options.embedding_host && !options.vision) { return; }
    artifact::install_shard_resolver(
        binder, options.tp,
        [&](std::size_t object_count, const artifact::GeometryLookup& geometry) {
            return parent_placements(weights, object_count, geometry, config, options);
        });
}

} // namespace ninfer::models::glimmer::loading
