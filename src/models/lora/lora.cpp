#include "models/lora/lora.h"

#include "artifact/reader.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <utility>

namespace ninfer::models::lora {
namespace {

using artifact::Json;

constexpr std::uint64_t kMaximumRank  = 64;
constexpr std::uint32_t kRankMultiple = 8; // the BF16 Linear reads K in vectors of 8

[[noreturn]] void fail(const std::string& reason) { throw std::invalid_argument(reason); }

std::string site_id(std::uint32_t layer, std::string_view leaf) {
    return "text/layers/" + std::to_string(layer) + "/" + std::string(leaf);
}

std::string text(const artifact::Shape& shape) { return Json(shape).dump(); }

void check_config(const artifact::Directory& directory, const Spec& spec) {
    const auto& component = directory.component("text");
    const Json& config    = component.config;
    if (directory.components.size() != 1 || !directory.bindings.empty() ||
        !directory.uses.empty() || !directory.metadata.empty() || component.target ||
        component.proposal || !component.resources.empty()) {
        fail("not a LoRA adapter file (one component with only a config, no bindings or uses)");
    }
    expect(config, "kind", "lora");
    expect(config, "format_version", 1);
    spec.check_config(config);
    if (!config.at("sites").is_object() || config.at("sites").empty()) {
        fail("sites must be a nonempty object");
    }
}

// Every site is a projection of this model, and every object one of a site's two.
void check_names(const artifact::Directory& directory, const Json& sites, const Spec& spec) {
    std::set<std::string> known;
    for (std::uint32_t layer = 0; layer < spec.layers.size(); ++layer) {
        for (const Operand& operand : spec.layers[layer]) {
            for (const Leaf& leaf : operand.leaves) { known.insert(site_id(layer, leaf.name)); }
        }
    }
    for (const auto& [id, unused] : sites.items()) {
        if (!known.contains(id)) { fail("site " + id + " is not a projection LoRA supports here"); }
    }
    for (const auto& [id, unused] : directory.object_index) {
        const auto slash = id.rfind('/');
        const auto leaf  = slash == std::string::npos ? std::string() : id.substr(slash + 1);
        if ((leaf != "lora_a" && leaf != "lora_b") || !sites.contains(id.substr(0, slash))) {
            fail("object " + id + " belongs to no listed site");
        }
    }
}

float bf16_value(std::uint16_t word) { return std::bit_cast<float>(std::uint32_t(word) << 16); }

// Round to nearest even; an overflow becomes infinite.
std::uint16_t bf16_word(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return std::uint16_t((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
}

struct Site {
    std::uint32_t rank = 0; // 0: the adapter leaves this projection alone
    std::vector<std::uint16_t> a, b;
};

std::vector<std::uint16_t> read_matrix(const artifact::Reader& reader, const std::string& id,
                                       const artifact::Shape& shape) {
    if (!reader.directory().object_index.contains(id)) { fail(id + " is missing"); }
    const auto handle  = reader.find(id);
    const auto& tensor = reader.directory().tensor(handle);
    if (tensor.format != "bf16" || tensor.layout != "contiguous_le_v1") {
        fail(id + " is " + tensor.format + "/" + tensor.layout +
             ", expected bf16/contiguous_le_v1");
    }
    if (tensor.shape != shape) {
        fail(id + " has shape " + text(tensor.shape) + ", expected " + text(shape));
    }
    const auto bytes = reader.read_object(handle);
    std::vector<std::uint16_t> out(bytes.size() / 2);
    std::memcpy(out.data(), bytes.data(), out.size() * 2);
    for (const std::uint16_t word : out) {
        if (!std::isfinite(bf16_value(word))) { fail(id + " has a NaN or infinite value"); }
    }
    return out;
}

Site read_site(const artifact::Reader& reader, const Json& sites, const std::string& id,
               const Leaf& leaf, float scale) {
    Site out;
    if (!sites.contains(id)) { return out; }
    const Json& entry = sites.at(id);
    artifact::require_members(entry, {"rank", "scaling"}, {}, id);
    const auto rank = artifact::require_u64(entry.at("rank"), id + " rank");
    if (rank < 1 || rank > kMaximumRank) {
        fail(id + " has rank " + std::to_string(rank) + ", expected 1.." +
             std::to_string(kMaximumRank));
    }
    if (!entry.at("scaling").is_number()) { fail(id + " scaling is not a number"); }
    // The one place the adapter's strength enters (glimmer-lora.md, qwen4-lora.md).
    const float factor = static_cast<float>(double(scale) * entry.at("scaling").get<double>());
    if (!std::isfinite(factor)) { fail(id + " scaling is not finite"); }
    out.rank = static_cast<std::uint32_t>(rank);
    out.a    = read_matrix(reader, id + "/lora_a", {rank, leaf.k});
    out.b    = read_matrix(reader, id + "/lora_b", {leaf.n, rank});
    for (std::uint16_t& word : out.b) {
        word = bf16_word(factor * bf16_value(word));
        if (!std::isfinite(bf16_value(word))) { fail(id + "/lora_b overflows BF16 once scaled"); }
    }
    return out;
}

// Rank `rank`'s operand from its sites: the base parameters' own rows and columns.
LoraGroup shard_group(const Operand& operand, const std::vector<Site>& sites, const Spec& spec,
                      std::uint32_t layer, int tp, std::size_t rank) {
    using artifact::ShardAxis;
    using artifact::SliceRange;
    const auto& leaves = operand.leaves;
    LoraGroup out;
    std::vector<std::size_t> columns; // the first column of each site's block of b
    std::size_t total = 0;
    for (const Site& site : sites) {
        columns.push_back(total);
        total += site.rank;
    }
    if (total == 0) { return out; }
    std::vector<Part> parts = operand.parts;
    for (std::size_t i = 0; operand.parts.empty() && i < leaves.size(); ++i) {
        parts.push_back({i, leaves[i].name, {{0, leaves[i].n}}});
    }
    SliceRange inputs{0, leaves.front().k};
    std::vector<std::pair<std::size_t, std::uint64_t>> rows; // each own row: its site and B row
    for (const Part& part : parts) {
        std::vector<std::uint64_t> source;
        for (const SliceRange& range : part.rows) {
            for (std::uint64_t i = 0; i < range.count; ++i) { source.push_back(range.begin + i); }
        }
        SliceRange own{0, source.size()};
        if (tp > 1) {
            const auto shard =
                spec.shard(site_id(layer, part.name), {source.size(), leaves[part.leaf].k});
            if (shard.axis == ShardAxis::SingleDevice && shard.device != int(rank)) { return out; }
            if (shard.axis == ShardAxis::Rows) { own = shard.ranges[rank].front(); }
            if (shard.axis == ShardAxis::Columns) { inputs = shard.ranges[rank].front(); }
        }
        for (std::uint64_t i = 0; i < own.count; ++i) {
            rows.emplace_back(part.leaf, source[own.begin + i]);
        }
    }
    const std::size_t R = (total + kRankMultiple - 1) / kRankMultiple * kRankMultiple;
    out.a = {static_cast<std::uint32_t>(R), static_cast<std::uint32_t>(inputs.count), {}};
    out.b = {static_cast<std::uint32_t>(rows.size()), static_cast<std::uint32_t>(R), {}};
    out.a.values.resize(R * inputs.count);
    out.b.values.resize(rows.size() * R);
    for (std::size_t s = 0; s < sites.size(); ++s) {
        for (std::size_t j = 0; j < sites[s].rank; ++j) {
            std::copy_n(sites[s].a.begin() + j * leaves[s].k + inputs.begin, inputs.count,
                        out.a.values.begin() + (columns[s] + j) * inputs.count);
        }
    }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto [s, source] = rows[row];
        const std::size_t r    = sites[s].rank;
        std::copy_n(sites[s].b.begin() + source * r, r,
                    out.b.values.begin() + row * R + columns[s]);
    }
    return out;
}

} // namespace

void expect(const Json& config, const char* key, const Json& wanted) {
    const Json found = config.contains(key) ? config.at(key) : Json();
    if (found != wanted) {
        fail(std::string(key) + " is " + found.dump() + ", expected " + wanted.dump());
    }
}

std::size_t Lora::rank_bytes(std::size_t rank) const noexcept {
    std::size_t bytes = 0;
    for (const LoraLayer& layer : ranks[rank]) {
        for (const auto& group : layer) { bytes += device_bytes(group.a) + device_bytes(group.b); }
    }
    return bytes;
}

Lora load_lora(const LoraOptions& options, const Spec& spec, int tp) {
    try {
        const artifact::Reader reader(options.path);
        check_config(reader.directory(), spec);
        const Json& root  = reader.directory().component("text").config;
        const Json& sites = root.at("sites");
        check_names(reader.directory(), sites, spec);
        Lora out;
        out.name  = artifact::require_id(root.at("name"), "name");
        out.scale = options.scale;
        out.sites = sites.size();
        for (std::uint32_t layer = 0; layer < spec.layers.size(); ++layer) {
            for (int rank = 0; rank < tp; ++rank) { out.ranks[std::size_t(rank)].emplace_back(); }
            for (const Operand& operand : spec.layers[layer]) {
                std::vector<Site> loaded;
                for (const Leaf& leaf : operand.leaves) {
                    loaded.push_back(
                        read_site(reader, sites, site_id(layer, leaf.name), leaf, options.scale));
                    out.max_rank = std::max(out.max_rank, loaded.back().rank);
                }
                for (std::size_t rank = 0; rank < std::size_t(tp); ++rank) {
                    out.ranks[rank][layer].push_back(
                        shard_group(operand, loaded, spec, layer, tp, rank));
                }
            }
        }
        return out;
    } catch (const std::bad_alloc&) { throw; } catch (const std::exception& error) {
        throw std::invalid_argument("--lora: " + options.path.string() + ": " + error.what());
    }
}

} // namespace ninfer::models::lora
