#include "models/glimmer/load/lora.h"

#include "artifact/reader.h"
#include "models/glimmer/load/sharding.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninfer::models::glimmer::loading {
namespace {

using artifact::Json;

constexpr std::string_view kBaseModel = "muse-glimmer-1.5-30b";
constexpr std::uint64_t kMaximumRank  = 64;
constexpr std::uint32_t kRankMultiple = 8; // the BF16 Linear reads K in vectors of 8

[[noreturn]] void fail(const std::string& reason) { throw std::invalid_argument(reason); }

struct Leaf {
    std::string_view name;
    std::uint64_t n, k; // the base projection [n, k]
};

// The sites of each operand, in the row order of the rank's parent, as LoraLayer.
std::array<std::vector<Leaf>, 4> operands(const TextConfig& c) {
    const std::uint64_t h = c.hidden_size, f = c.intermediate_size;
    return {{{{"attention/query", c.query_width(), h},
              {"attention/key", c.key_width(), h},
              {"attention/value", c.key_width(), h},
              {"attention/gate", c.query_width(), h}},
             {{"attention/output", h, c.query_width()}},
             {{"ffn/gate", f, h}, {"ffn/up", f, h}},
             {{"ffn/down", h, f}}}};
}

std::string site_id(std::uint32_t layer, std::string_view leaf) {
    return "text/layers/" + std::to_string(layer) + "/" + std::string(leaf);
}

std::string text(const artifact::Shape& shape) { return Json(shape).dump(); }

void check_config(const artifact::Directory& directory, const TextConfig& c) {
    const auto& component = directory.component("text");
    const Json& config    = component.config;
    if (directory.components.size() != 1 || !directory.bindings.empty() ||
        !directory.uses.empty() || !directory.metadata.empty() || component.target ||
        component.proposal || !component.resources.empty()) {
        fail("not a LoRA adapter file (one component with only a config, no bindings or uses)");
    }
    const auto expect = [&](const char* key, const Json& wanted) {
        const Json found = config.contains(key) ? config.at(key) : Json();
        if (found != wanted) {
            fail(std::string(key) + " is " + found.dump() + ", expected " + wanted.dump());
        }
    };
    expect("kind", "lora");
    expect("format_version", 1);
    artifact::require_members(config,
                              {"kind", "format_version", "architecture", "base_model", "name",
                               "hidden_size", "intermediate_size", "num_hidden_layers",
                               "num_attention_heads", "num_key_value_heads", "head_dim", "sites"},
                              {}, "components.text.config");
    expect("architecture", kTextArchitecture);
    expect("base_model", kBaseModel);
    expect("hidden_size", c.hidden_size);
    expect("intermediate_size", c.intermediate_size);
    expect("num_hidden_layers", c.num_hidden_layers);
    expect("num_attention_heads", c.num_attention_heads);
    expect("num_key_value_heads", c.num_key_value_heads);
    expect("head_dim", c.head_dim);
    if (!config.at("sites").is_object() || config.at("sites").empty()) {
        fail("sites must be a nonempty object");
    }
}

// Every site is a projection of this model, and every object one of a site's two.
void check_names(const artifact::Directory& directory, const Json& sites, const TextConfig& c) {
    std::set<std::string> known;
    for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
        for (const auto& leaves : operands(c)) {
            for (const Leaf& leaf : leaves) { known.insert(site_id(layer, leaf.name)); }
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
    // The one place the adapter's strength enters (glimmer-lora.md).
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

// Rank `rank`'s operand from its sites: the base projections' own rows and columns.
LoraGroup shard_group(const std::vector<Leaf>& leaves, const std::vector<Site>& sites,
                      const TextConfig& config, int tp, std::size_t rank) {
    using artifact::ShardAxis;
    using artifact::SliceRange;
    std::vector<std::pair<SliceRange, SliceRange>> ranges; // each site's rows and columns
    std::uint64_t total = 0, rows = 0;
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const Leaf& leaf = leaves[i];
        LoadOptions width;
        width.tp         = tp;
        const auto shard = logical_shard(site_id(0, leaf.name), {leaf.n, leaf.k}, config, width);
        const auto range = [&](ShardAxis axis, std::uint64_t extent) {
            return tp > 1 && shard.axis == axis ? shard.ranges[rank].front()
                                                : SliceRange{0, extent};
        };
        ranges.emplace_back(range(ShardAxis::Rows, leaf.n), range(ShardAxis::Columns, leaf.k));
        total += sites[i].rank;
        rows += ranges.back().first.count;
    }
    LoraGroup out;
    if (total == 0) { return out; }
    const auto R =
        static_cast<std::uint32_t>((total + kRankMultiple - 1) / kRankMultiple * kRankMultiple);
    out.a = {R, static_cast<std::uint32_t>(ranges.front().second.count), {}};
    out.b = {static_cast<std::uint32_t>(rows), R, {}};
    out.a.values.resize(std::size_t(R) * out.a.columns);
    out.b.values.resize(std::size_t(rows) * R);
    std::size_t row = 0, column = 0; // the site's block of b
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        const auto& [own_rows, own_columns] = ranges[i];
        const std::size_t r                 = sites[i].rank;
        for (std::size_t j = 0; j < r; ++j) {
            std::copy_n(sites[i].a.begin() + j * leaves[i].k + own_columns.begin, own_columns.count,
                        out.a.values.begin() + (column + j) * out.a.columns);
        }
        for (std::size_t j = 0; r != 0 && j < own_rows.count; ++j) {
            std::copy_n(sites[i].b.begin() + (own_rows.begin + j) * r, r,
                        out.b.values.begin() + (row + j) * R + column);
        }
        row += own_rows.count;
        column += r;
    }
    return out;
}

} // namespace

std::size_t Lora::rank_bytes(std::size_t rank) const noexcept {
    std::size_t bytes = 0;
    for (const LoraLayer& layer : ranks[rank]) {
        for (const auto& group : layer) { bytes += device_bytes(group.a) + device_bytes(group.b); }
    }
    return bytes;
}

Lora load_lora(const LoraOptions& options, const TextConfig& config, int tp) {
    try {
        const artifact::Reader reader(options.path);
        check_config(reader.directory(), config);
        const Json& root  = reader.directory().component("text").config;
        const Json& sites = root.at("sites");
        check_names(reader.directory(), sites, config);
        Lora out;
        out.name          = artifact::require_id(root.at("name"), "name");
        out.scale         = options.scale;
        out.sites         = sites.size();
        const auto groups = operands(config);
        for (int rank = 0; rank < tp; ++rank) {
            out.ranks[std::size_t(rank)].resize(config.num_hidden_layers);
        }
        for (std::uint32_t layer = 0; layer < config.num_hidden_layers; ++layer) {
            for (std::size_t g = 0; g < groups.size(); ++g) {
                std::vector<Site> loaded;
                for (const Leaf& leaf : groups[g]) {
                    loaded.push_back(
                        read_site(reader, sites, site_id(layer, leaf.name), leaf, options.scale));
                    out.max_rank = std::max(out.max_rank, loaded.back().rank);
                }
                for (std::size_t rank = 0; rank < std::size_t(tp); ++rank) {
                    out.ranks[rank][layer][g] = shard_group(groups[g], loaded, config, tp, rank);
                }
            }
        }
        return out;
    } catch (const std::bad_alloc&) { throw; } catch (const std::exception& error) {
        throw std::invalid_argument("--lora: " + options.path.string() + ": " + error.what());
    }
}

} // namespace ninfer::models::glimmer::loading
