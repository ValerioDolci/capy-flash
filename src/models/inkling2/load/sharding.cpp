#include "models/inkling2/load/sharding.h"

#include <charconv>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2::loading {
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

// An expert's channels of the intermediate width F, halved: rank r computes channels
// [r F/tp, (r+1) F/tp), i.e. those gate and up rows and those down columns (load/expert_banks.h
// cuts them from the artifact's banks).
LogicalShard expert_shard(std::string_view name, std::string_view leaf,
                          const artifact::Shape& shape, const TextConfig& c, int tp) {
    const auto rest  = leaf.substr(std::string_view("moe/experts/").size());
    const auto slash = rest.find('/');
    if (slash == std::string_view::npos) { reject(name, "has a malformed expert name"); }
    if (number(name, rest.substr(0, slash)) >= c.num_experts) { reject(name, "names no expert"); }
    const std::uint64_t f = c.expert_intermediate, part = f / static_cast<std::uint64_t>(tp);
    if (f % (static_cast<std::uint64_t>(tp) * 64)) {
        reject(name, "requires the expert width to divide into 64-column parts per rank");
    }
    const auto role = rest.substr(slash + 1);
    LogicalShard out;
    if (role == "gate_up" && shape.size() == 2 && shape.front() == 2 * f) {
        out.axis = ShardAxis::Rows;
        for (int device = 0; device < tp; ++device) {
            const auto begin = static_cast<std::uint64_t>(device) * part;
            out.ranges[static_cast<std::size_t>(device)] = {{begin, part}, {f + begin, part}};
        }
        return out;
    }
    if (role == "down" && shape.size() == 2 && shape.back() == f) {
        out.axis = ShardAxis::Columns;
        for (int device = 0; device < tp; ++device) {
            out.ranges[static_cast<std::size_t>(device)] = {
                {static_cast<std::uint64_t>(device) * part, part}};
        }
        return out;
    }
    reject(name, "is not an expert gate_up [2F,H] or down [H,F]");
}

LogicalShard layer_shard(std::string_view name, std::string_view leaf, const artifact::Shape& shape,
                         const TextConfig& c, int tp) {
    if (leaf.starts_with("moe/experts/")) { return expert_shard(name, leaf, shape, c, tp); }
    if (leaf == "attention/query" || leaf == "attention/gate" || leaf == "attention/relative" ||
        leaf == "attention/sink" || leaf == "attention/query_scale" ||
        leaf == "attention/relative_scale") {
        return even(name, ShardAxis::Rows, leading(name, shape), c.num_attention_heads, tp);
    }
    if (leaf == "attention/key" || leaf == "attention/value" || leaf == "attention/key_conv" ||
        leaf == "attention/value_conv" || leaf == "attention/key_conv_projection" ||
        leaf == "attention/value_conv_projection") {
        return even(name, ShardAxis::Rows, leading(name, shape), c.num_key_value_heads, tp);
    }
    if (leaf == "attention/output") {
        return even(name, ShardAxis::Columns, trailing(name, shape), c.num_attention_heads, tp);
    }
    if (leaf == "attention/key_conv_static" || leaf == "attention/value_conv_static") {
        return even(name, ShardAxis::Columns, trailing(name, shape), c.num_key_value_heads, tp);
    }
    if (leaf == "attention_queries" || leaf == "input_norm" || leaf == "query_input_norm" ||
        leaf == "key_input_norm" || leaf == "value_input_norm" ||
        leaf == "attention/relative_profile" || leaf == "post_attention_conv" ||
        leaf == "ffn_queries" || leaf == "ffn_norm" || leaf == "moe/router" ||
        leaf == "moe/router_bias" || leaf == "post_ffn_conv" || leaf == "message_queries" ||
        leaf.starts_with("message_gate/")) {
        return whole(ShardAxis::Replicated);
    }
    reject(name, "has no placement for this parameter");
}

LogicalShard draft_shard(std::string_view name, const artifact::Shape& shape,
                         const draft::DraftConfig* d, int tp) {
    if (d == nullptr) { reject(name, "names a drafter parameter without the drafter's config"); }
    constexpr std::string_view layers = "mtp/layers/";
    if (name.starts_with(layers)) {
        const auto slash = name.find('/', layers.size());
        if (slash == std::string_view::npos ||
            number(name, name.substr(layers.size(), slash - layers.size())) >= d->num_layers) {
            reject(name, "names no drafter layer");
        }
        const auto leaf = name.substr(slash + 1);
        if (leaf == "attention/query") {
            return even(name, ShardAxis::Rows, leading(name, shape), d->num_attention_heads, tp);
        }
        if (leaf == "attention/key" || leaf == "attention/value" ||
            leaf == "attention/context_key" || leaf == "attention/context_value") {
            return even(name, ShardAxis::Rows, leading(name, shape), d->num_key_value_heads, tp);
        }
        if (leaf == "attention/output") {
            return even(name, ShardAxis::Columns, trailing(name, shape), d->num_attention_heads,
                        tp);
        }
        if (leaf == "mlp/gate" || leaf == "mlp/up") {
            const auto rows = leading(name, shape);
            return even(name, ShardAxis::Rows, rows, rows, tp);
        }
        if (leaf == "mlp/down") {
            const auto columns = trailing(name, shape);
            return even(name, ShardAxis::Columns, columns, columns, tp);
        }
        if (leaf == "context_norm" || leaf == "input_norm" || leaf == "post_attention_norm" ||
            leaf == "attention/query_norm" || leaf == "attention/key_norm" ||
            leaf == "attention/context_key_norm") {
            return whole(ShardAxis::Replicated);
        }
        reject(name, "has no placement for this parameter");
    }
    if (name == "mtp/markov/folded_output" || name == "mtp/markov/folded_bias") {
        const auto rows = leading(name, shape);
        return even(name, ShardAxis::Rows, rows, rows, tp);
    }
    if (name == "mtp/fuse_weight" || name == "mtp/mask_embedding" || name == "mtp/final_norm" ||
        name == "mtp/markov/context_norm" || name == "mtp/markov/token_embedding" ||
        name == "mtp/markov/recurrence" || name == "mtp/markov/recurrence_bias") {
        return whole(ShardAxis::Replicated);
    }
    reject(name, "has no placement for this parameter");
}

LogicalShard dflash2_shard(std::string_view name, const artifact::Shape& shape,
                           const draft::DFlash2Config* d, int tp) {
    if (d == nullptr) { reject(name, "names a DFlash2 parameter without the drafter's config"); }
    constexpr std::string_view layers = "dflash2/layers/";
    if (name.starts_with(layers)) {
        const auto slash = name.find('/', layers.size());
        if (slash == std::string_view::npos ||
            number(name, name.substr(layers.size(), slash - layers.size())) >= d->num_layers) {
            reject(name, "names no drafter layer");
        }
        const auto leaf = name.substr(slash + 1);
        if (leaf == "attention/query") {
            return even(name, ShardAxis::Rows, leading(name, shape), d->num_attention_heads, tp);
        }
        if (leaf == "attention/key" || leaf == "attention/value") {
            return even(name, ShardAxis::Rows, leading(name, shape), d->num_key_value_heads, tp);
        }
        if (leaf == "attention/output") {
            return even(name, ShardAxis::Columns, trailing(name, shape), d->num_attention_heads,
                        tp);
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
            leaf.starts_with("attention_conv/") || leaf.starts_with("mlp_conv/")) {
            return whole(ShardAxis::Replicated);
        }
        reject(name, "has no placement for this parameter");
    }
    if (name == "dflash2/feature_projection" || name == "dflash2/context_norm" ||
        name == "dflash2/final_norm" || name.starts_with("dflash2/candidate_selector/")) {
        return whole(ShardAxis::Replicated);
    }
    reject(name, "has no placement for this parameter");
}

LogicalShard shard_rule(std::string_view name, const artifact::Shape& shape, const TextConfig& c,
                        const LoadOptions& options, const draft::DraftConfig* draft,
                        const draft::DFlash2Config* dflash2) {
    if (options.embedding_host && (name == "text/token_embedding" ||
                                   name == "dflash2/candidate_selector/predecessor_codebook" ||
                                   name == "dflash2/candidate_selector/successor_codebook")) {
        return whole(ShardAxis::HostMapped);
    }
    const int tp = options.tp;
    if (tp == 1) { return {}; }
    if (name.starts_with("mtp/")) { return draft_shard(name, shape, draft, tp); }
    if (name.starts_with("dflash2/")) { return dflash2_shard(name, shape, dflash2, tp); }
    if (name.starts_with("vision/")) {
        if (options.vision_rank < 0 || options.vision_rank >= tp) {
            reject(name, "places the vision tower on no rank (vision_rank)");
        }
        return whole(ShardAxis::SingleDevice, options.vision_rank);
    }
    if (name == "text/token_embedding" || name == "text/embedding_norm" ||
        name == "text/final_queries" || name == "text/final_norm") {
        return whole(ShardAxis::Replicated);
    }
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
}

} // namespace

LogicalShard logical_shard(std::string_view name, const artifact::Shape& shape,
                           const TextConfig& config, const LoadOptions& options,
                           const draft::DraftConfig* draft, const draft::DFlash2Config* dflash2) {
    validate_tp(options);
    return shard_rule(name, shape, config, options, draft, dflash2);
}

std::vector<std::optional<artifact::ShardPlacement>>
parent_placements(std::span<const PendingWeight> weights, std::size_t object_count,
                  const artifact::GeometryLookup& geometry, const TextConfig& config,
                  const LoadOptions& options, const draft::DraftConfig* draft,
                  const draft::DFlash2Config* dflash2) {
    validate_tp(options);
    artifact::ParentPlacements placements(object_count, geometry);
    for (const auto& weight : weights) {
        const auto& reference = weight.reference;
        // The routed experts are mapped from the file and cut by the model (expert_banks.h).
        if (reference.residency == artifact::Residency::HostFile) { continue; }
        placements.add(
            reference, weight.source_objects,
            shard_rule(reference.name, reference.shape, config, options, draft, dflash2));
    }
    return placements.finish(options.tp);
}

void install_shard_resolver(artifact::Binder& binder, std::span<const PendingWeight> weights,
                            const TextConfig& config, const LoadOptions& options,
                            const draft::DraftConfig* draft, const draft::DFlash2Config* dflash2) {
    if (options.tp == 1 && !options.embedding_host) { return; }
    artifact::install_shard_resolver(
        binder, options.tp,
        [&](std::size_t object_count, const artifact::GeometryLookup& geometry) {
            return parent_placements(weights, object_count, geometry, config, options, draft,
                                     dflash2);
        });
}

} // namespace ninfer::models::inkling2::loading
