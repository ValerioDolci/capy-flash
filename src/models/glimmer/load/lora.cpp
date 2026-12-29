#include "models/glimmer/load/lora.h"

#include "models/glimmer/load/sharding.h"

#include <string_view>
#include <vector>

namespace ninfer::models::glimmer::loading {
namespace {

using lora::expect;
using lora::Leaf;

constexpr std::string_view kBaseModel = "muse-glimmer-1.5-30b";

// The sites of each operand, in the row order of the rank's parent, as LoraLayer.
std::vector<std::vector<Leaf>> operands(const TextConfig& c) {
    const std::uint64_t h = c.hidden_size, f = c.intermediate_size;
    return {{{"attention/query", c.query_width(), h},
             {"attention/key", c.key_width(), h},
             {"attention/value", c.key_width(), h},
             {"attention/gate", c.query_width(), h}},
            {{"attention/output", h, c.query_width()}},
            {{"ffn/gate", f, h}, {"ffn/up", f, h}},
            {{"ffn/down", h, f}}};
}

void check_config(const artifact::Json& config, const TextConfig& c) {
    artifact::require_members(config,
                              {"kind", "format_version", "architecture", "base_model", "name",
                               "hidden_size", "intermediate_size", "num_hidden_layers",
                               "num_attention_heads", "num_key_value_heads", "head_dim", "sites"},
                              {}, "components.text.config");
    expect(config, "architecture", kTextArchitecture);
    expect(config, "base_model", kBaseModel);
    expect(config, "hidden_size", c.hidden_size);
    expect(config, "intermediate_size", c.intermediate_size);
    expect(config, "num_hidden_layers", c.num_hidden_layers);
    expect(config, "num_attention_heads", c.num_attention_heads);
    expect(config, "num_key_value_heads", c.num_key_value_heads);
    expect(config, "head_dim", c.head_dim);
}

} // namespace

Lora load_lora(const LoraOptions& options, const TextConfig& config, int tp) {
    LoadOptions width;
    width.tp = tp;
    return lora::load_lora(
        options,
        {.layers       = config.num_hidden_layers,
         .operands     = operands(config),
         .check_config = [&](const artifact::Json& file) { check_config(file, config); },
         .shard =
             [&](std::string_view name, const artifact::Shape& shape) {
                 return logical_shard(name, shape, config, width);
             }},
        tp);
}

} // namespace ninfer::models::glimmer::loading
