#include "models/mistral5/measurement.h"

#include "models/vision/sha256.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <vector>

namespace ninfer::models::mistral5 {

std::string prefill_signature(const Model& model) {
    using Json         = nlohmann::json;
    const auto& config = model.config();
    const auto& t      = config.text;
    Json facts{
        {"implementation", "mistral5-prefill-1"},
        {"hidden_size", t.hidden_size},
        {"vocab_size", t.vocab_size},
        {"rms_norm_eps", t.rms_norm_eps},
        {"attention", {t.num_attention_heads, t.num_key_value_heads, t.head_dim}},
        {"dsa", {t.dsa.top_k, t.dsa.heads, t.dsa.head_dim, t.dsa.fp8_kv_cache}},
        {"gdp",
         {t.gdp_heads, t.gdp_key_dim, t.gdp_value_dim, t.gdp_conv_kernel, t.gdp_householder}},
        {"ffn", {t.dense_intermediate, t.relu2_cap}},
        {"moe",
         {t.num_experts, t.experts_per_token, t.expert_intermediate, t.expert_latent,
          t.shared_intermediate, t.route_scale}},
        {"residual_streams", t.residual_streams}};
    auto& blocks = facts["blocks"] = Json::array();
    for (const Block& block : t.blocks) {
        blocks.push_back({static_cast<int>(block.mixer), static_cast<int>(block.ffn)});
    }
    std::vector<const BoundWeight*> weights;
    // PrefillWork prices the Text prefill. The coefficients were measured for that work; the MTP
    // calls do not change the baseline's applicability.
    for (const auto& weight : model.weight_data()) {
        if (weight.name.starts_with("text/")) { weights.push_back(&weight); }
    }
    std::sort(weights.begin(), weights.end(),
              [](const auto* a, const auto* b) { return a->name < b->name; });
    std::map<const WeightParent*, std::size_t> parents;
    auto& inventory = facts["weights"] = Json::array();
    for (const auto* weight : weights) {
        Json item{{"role", weight->name},
                  {"shape", weight->view.shape},
                  {"parts", Json::array()},
                  {"uses", Json::array()}};
        for (const auto& part : weight->view.parts) {
            const auto [it, inserted] = parents.emplace(part.parent, parents.size());
            const auto& geometry      = part.parent->geometry;
            item["parts"].push_back({it->second, part.begin, part.end, geometry.format,
                                     geometry.layout, geometry.shape, geometry.padded_columns,
                                     geometry.group_size});
        }
        for (const auto& use : weight->uses) {
            if (!use.input.starts_with("text/")) { continue; }
            item["uses"].push_back(artifact::Json::array({use.input, use.policy}));
        }
        inventory.push_back(std::move(item));
    }
    return vision::sha256_hex(vision::sha256(facts.dump()));
}

} // namespace ninfer::models::mistral5
