#include "models/qwen3_5/load/lora.h"

#include "models/qwen3_5/load/sharding.h"

#include <stdexcept>

namespace ninfer::models::qwen3_5::loading {
namespace {

using artifact::SliceRange;
using lora::expect;

std::vector<lora::Operand> layer_operands(const TextConfig& c, MixerKind mixer) {
    const std::uint64_t h = c.hidden_size;
    std::vector<lora::Operand> out(kLoraOperands);
    if (mixer == MixerKind::FullAttention) {
        const std::uint64_t d = c.attention->head_dim;
        const std::uint64_t q = c.attention->query_width(), kv = c.attention->key_width();
        // q_proj holds, head by head, the head's query rows and then its gate rows.
        std::vector<SliceRange> query, gate;
        for (std::uint64_t head = 0; head < c.attention->num_attention_heads; ++head) {
            query.push_back({2 * head * d, d});
            gate.push_back({2 * head * d + d, d});
        }
        out[kLoraMixerInput]  = {{{"attention/query_gate", 2 * q, h},
                                  {"attention/key", kv, h},
                                  {"attention/value", kv, h}},
                                 {{0, "attention/query", query},
                                  {1, "attention/key", {{0, kv}}},
                                  {0, "attention/gate", gate},
                                  {2, "attention/value", {{0, kv}}}}};
        out[kLoraMixerOutput] = {{{"attention/output", h, q}}};
    } else {
        const std::uint64_t k = c.gdn->key_width(), v = c.gdn->value_width();
        const std::uint64_t heads = c.gdn->linear_num_value_heads;
        out[kLoraMixerInput]      = {{{"gdn/qkv", 2 * k + v, h}, {"gdn/z", v, h}},
                                     {{0, "gdn/query", {{0, k}}},
                                      {0, "gdn/key", {{k, k}}},
                                      {0, "gdn/value", {{2 * k, v}}},
                                      {1, "gdn/z", {{0, v}}}}};
        out[kLoraMixerOutput]     = {{{"gdn/output", h, v}}};
        out[kLoraGdnControl] = {{{"gdn/a_projection", heads, h}, {"gdn/b_projection", heads, h}}};
    }
    const std::uint64_t f  = std::get<MoeConfig>(c.ffn).shared_expert_intermediate_size;
    out[kLoraSharedGateUp] = {{{"moe/shared/gate", f, h}, {"moe/shared/up", f, h}}};
    out[kLoraSharedDown]   = {{{"moe/shared/down", h, f}}};
    return out;
}

void check_config(const artifact::Json& config, const TextConfig& c) {
    artifact::require_members(
        config,
        {"kind", "format_version", "architecture", "base_model", "name", "hidden_size",
         "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
         "linear_num_key_heads", "linear_key_head_dim", "linear_num_value_heads",
         "linear_value_head_dim", "shared_expert_intermediate_size", "layer_types", "sites"},
        {}, "components.text.config");
    expect(config, "architecture", "Qwen4ExpForCausalLM");
    expect(config, "base_model", "qwen4-35b-a3b");
    expect(config, "hidden_size", c.hidden_size);
    expect(config, "num_hidden_layers", c.num_hidden_layers);
    expect(config, "num_attention_heads", c.attention->num_attention_heads);
    expect(config, "num_key_value_heads", c.attention->num_key_value_heads);
    expect(config, "head_dim", c.attention->head_dim);
    expect(config, "linear_num_key_heads", c.gdn->linear_num_key_heads);
    expect(config, "linear_key_head_dim", c.gdn->linear_key_head_dim);
    expect(config, "linear_num_value_heads", c.gdn->linear_num_value_heads);
    expect(config, "linear_value_head_dim", c.gdn->linear_value_head_dim);
    expect(config, "shared_expert_intermediate_size",
           std::get<MoeConfig>(c.ffn).shared_expert_intermediate_size);
    artifact::Json types = artifact::Json::array();
    for (const MixerKind mixer : c.layer_types) {
        types.push_back(mixer == MixerKind::FullAttention ? "full_attention" : "linear_attention");
    }
    if (config.at("layer_types") != types) {
        throw std::invalid_argument("layer_types is not this model's");
    }
}

} // namespace

lora::Lora load_lora(const LoraOptions& options, const Config& config, int tp) {
    const TextConfig& c = config.text;
    if (!c.qwen4_routed_experts() || !c.hyper_connection || !c.sparse_attention || !c.attention ||
        !c.gdn) {
        throw std::invalid_argument(
            "--lora is not supported on " +
            std::string(c.registered != nullptr ? c.registered->text : "this model") +
            (c.qwen4() ? " with a dense FFN" : "") +
            ": only on Muse Glimmer 1.5 and Qwen4 35B-A3B");
    }
    lora::Spec spec;
    for (const MixerKind mixer : c.layer_types) { spec.layers.push_back(layer_operands(c, mixer)); }
    spec.check_config = [&](const artifact::Json& file) { check_config(file, c); };
    LoadOptions width;
    width.tp   = tp;
    spec.shard = [&](std::string_view name, const artifact::Shape& shape) {
        return logical_shard(name, shape, config, width);
    };
    return lora::load_lora(options, spec, tp);
}

void validate_lora_options(const EngineOptions& options) {
    if (options.routed_experts.backend != RoutedExpertBackend::Resident) {
        throw std::invalid_argument("--lora on Qwen4 needs --experts resident");
    }
    if (options.routed_experts.host_layers > 0) {
        throw std::invalid_argument("--lora on Qwen4 cannot be used with --expert-host-layers: "
                                    "every expert must be on the GPUs");
    }
    if (!options.context_cache.disk_directory.empty()) {
        throw std::invalid_argument("--lora cannot be used with the disk cache (--disk-cache-dir): "
                                    "its key does not name the adapter");
    }
}

} // namespace ninfer::models::qwen3_5::loading
