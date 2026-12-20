// Mistral 5 tensor-parallel placement (models/mistral5/load/sharding.h), host only.
//
// 1. Every logical parameter of the released geometry with MTP (the converter's name list, written
//    out here from the config) at tp 2: axis and per-rank ranges against a table written from the
//    placement rules, the GDP convolution with one range per q, k and v
//    section of the [4, C] matrix, the attention query by head (its key|value parent replicated).
// 2. At tp 1 every parameter is whole except the routed experts (HostMapped at every tp); with
//    embedding_host the token embedding is HostMapped too.
// 3. Rejections: a parameter without a rule, tensor parallelism 3, a vision rank outside the
//    devices or without --vision; the vision tower is HostMapped.

#include "artifact/fixture.h"
#include "models/mistral5/config.h"
#include "models/mistral5/load/sharding.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace loading = ninfer::models::mistral5::loading;
using artifact::Json;
using artifact::ShardAxis;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;
using Named = std::vector<std::pair<std::string, artifact::Shape>>;

mistral5::Config config() {
    std::ifstream stream(std::string(NINFER_SOURCE_DIR "/tests/models/mistral5/params_real.json"));
    auto text             = Json::parse(stream);
    text["architectures"] = Json::array({"Mistral5ForCausalLM"});
    text["model_type"]    = "mistral5";
    return {mistral5::parse_text_config(text), true};
}

// tools/convert/mistral5.py's logical parameters with their shapes.
Named parameters(const mistral5::TextConfig& c) {
    const std::uint64_t h = c.hidden_size, v = c.vocab_size, g = c.gdp_heads;
    Named out{{"text/token_embedding", {v, h}},
              {"text/output_head", {v, h}},
              {"text/final_norm", {h}},
              {"text/readout", {3}}};
    const auto attention = [&](const std::string& p) {
        out.push_back({p + "attention/query", {4096, h}});
        out.push_back({p + "attention/key", {256, h}});
        out.push_back({p + "attention/value", {256, h}});
        out.push_back({p + "attention/output", {h, 4096}});
        out.push_back({p + "indexer/query_norm/weight", {h}});
        out.push_back({p + "indexer/query_norm/bias", {h}});
        out.push_back({p + "indexer/query", {512, h}});
        out.push_back({p + "indexer/key", {128, h}});
        out.push_back({p + "indexer/head_weights", {4, h}});
        out.push_back({p + "indexer/key_norm/weight", {128}});
        out.push_back({p + "indexer/key_norm/bias", {128}});
    };
    const auto moe = [&](const std::string& p, bool read) {
        if (read) { out.push_back({p + "moe/shortcut_read", {3}}); }
        out.push_back({p + "moe/shortcut_norm", {h}});
        out.push_back({p + "moe/router", {512, h}});
        out.push_back({p + "moe/router_bias", {512}});
        out.push_back({p + "moe/down", {768, h}});
        out.push_back({p + "moe/latent_norm", {768}});
        out.push_back({p + "moe/up", {h, 768}});
        out.push_back({p + "moe/shared/up", {4096, h}});
        out.push_back({p + "moe/shared/down", {h, 4096}});
        for (int e = 0; e < 512; e += 73) {
            out.push_back({p + "moe/experts/" + std::to_string(e) + "/up", {4096, 768}});
            out.push_back({p + "moe/experts/" + std::to_string(e) + "/down", {768, 4096}});
        }
    };
    for (std::uint32_t b = 0; b < c.num_blocks(); ++b) {
        const auto& block = c.blocks[b];
        const auto p      = "text/layers/" + std::to_string(b) + "/";
        for (const auto* role : {"read", "write", "retain"}) {
            out.push_back({p + "attn_conn/" + role, {3}});
        }
        out.push_back({p + "attn_norm", {h}});
        if (block.mixer == mistral5::Mixer::Gdp) {
            out.push_back({p + "gdp/query", {g * 128, h}});
            out.push_back({p + "gdp/key", {g * 384, h}});
            out.push_back({p + "gdp/value", {g * 192, h}});
            out.push_back({p + "gdp/gate", {g * 64, h}});
            out.push_back({p + "gdp/decay", {g, h}});
            out.push_back({p + "gdp/beta", {g * 3, h}});
            out.push_back({p + "gdp/conv", {4, g * 704}});
            out.push_back({p + "gdp/A_log", {g}});
            out.push_back({p + "gdp/dt_bias", {g}});
            out.push_back({p + "gdp/output_norm", {g * 64}});
            out.push_back({p + "gdp/output", {h, g * 64}});
        } else {
            attention(p);
        }
        if (block.ffn == mistral5::Ffn::None) { continue; }
        for (const auto* role : {"read", "write", "retain"}) {
            out.push_back({p + "ffn_conn/" + role, {3}});
        }
        out.push_back({p + "ffn_norm", {h}});
        if (block.ffn == mistral5::Ffn::Moe) {
            moe(p, true);
        } else {
            out.push_back({p + "ffn/up", {12288, h}});
            out.push_back({p + "ffn/down", {h, 12288}});
        }
    }
    for (const auto* norm : {"embedding_norm", "hidden_norm", "final_norm"}) {
        out.push_back({std::string("mtp/") + norm, {h}});
    }
    out.push_back({"mtp/stem", {h, 2 * h}});
    out.push_back({"mtp/layers/0/attn_norm", {h}});
    out.push_back({"mtp/layers/0/ffn_norm", {h}});
    attention("mtp/layers/0/");
    moe("mtp/layers/0/", false);
    return out;
}

bool ends(const std::string& name, const std::string& leaf) {
    return name.size() > leaf.size() && name.ends_with("/" + leaf);
}

struct Expected {
    ShardAxis axis = ShardAxis::Replicated;
    // Per rank: {begin, count} ranges on the split axis.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> rank0, rank1;
};

Expected halves(ShardAxis axis, std::uint64_t extent) {
    return {axis, {{0, extent / 2}}, {{extent / 2, extent / 2}}};
}

// The placement table, written independently of the rules under test.
Expected expected(const std::string& name, const artifact::Shape& shape) {
    if (name.find("/moe/experts/") != std::string::npos) { return {ShardAxis::HostMapped, {}, {}}; }
    if (ends(name, "gdp/conv")) {
        return {ShardAxis::Columns,
                {{0, 1536}, {3072, 4608}, {12288, 2304}},
                {{1536, 1536}, {7680, 4608}, {14592, 2304}}};
    }
    for (const auto* leaf : {"gdp/output", "attention/output", "moe/shared/down", "ffn/down"}) {
        if (ends(name, leaf)) { return halves(ShardAxis::Columns, shape[1]); }
    }
    for (const auto* leaf :
         {"gdp/query", "gdp/key", "gdp/value", "gdp/gate", "gdp/decay", "gdp/beta", "gdp/A_log",
          "gdp/dt_bias", "gdp/output_norm", "attention/query", "moe/shared/up", "ffn/up"}) {
        if (ends(name, leaf)) { return halves(ShardAxis::Rows, shape[0]); }
    }
    if (name == "text/output_head") { return halves(ShardAxis::Rows, shape[0]); }
    return {ShardAxis::Replicated, {}, {}};
}

void check_ranges(const std::string& name, const std::vector<artifact::SliceRange>& got,
                  const std::vector<std::pair<std::uint64_t, std::uint64_t>>& want) {
    require(got.size() == want.size(), (name + ": range count").c_str());
    for (std::size_t i = 0; i < got.size(); ++i) {
        require(got[i].begin == want[i].first && got[i].count == want[i].second,
                (name + ": range").c_str());
    }
}

void tp2(const mistral5::Config& c) {
    LoadOptions options;
    options.tp      = 2;
    std::size_t row = 0, column = 0, replicated = 0, host = 0;
    for (const auto& [name, shape] : parameters(c.text)) {
        const auto shard = loading::logical_shard(name, shape, c, options);
        const auto want  = expected(name, shape);
        require(shard.axis == want.axis, (name + ": axis").c_str());
        if (want.axis == ShardAxis::Rows || want.axis == ShardAxis::Columns) {
            check_ranges(name, shard.ranges[0], want.rank0);
            check_ranges(name, shard.ranges[1], want.rank1);
        }
        row += want.axis == ShardAxis::Rows ? 1 : 0;
        column += want.axis == ShardAxis::Columns ? 1 : 0;
        replicated += want.axis == ShardAxis::Replicated ? 1 : 0;
        host += want.axis == ShardAxis::HostMapped ? 1 : 0;
    }
    // 32 GDP blocks x 9 row-split leaves, 9 attention queries, 29 shared up, 4 FFN up, the head;
    // 32 GDP convolutions and outputs, 9 attention outputs, 29 shared down, 4 FFN down; 29 x 16
    // sampled expert matrices.
    require(row == 32 * 9 + 9 + 29 + 4 + 1, "row-split parameters");
    require(column == 32 * 2 + 9 + 29 + 4, "column-split parameters");
    require(host == 29 * 16, "host-mapped experts");
    require(replicated > 0, "replicated parameters");
}

void tp1(const mistral5::Config& c) {
    LoadOptions options;
    for (const bool embedding_host : {false, true}) {
        options.embedding_host = embedding_host;
        for (const auto& [name, shape] : parameters(c.text)) {
            const auto shard = loading::logical_shard(name, shape, c, options);
            const bool host  = name.find("/moe/experts/") != std::string::npos ||
                              (embedding_host && name == "text/token_embedding");
            require(shard.axis == (host ? ShardAxis::HostMapped : ShardAxis::Replicated),
                    (name + ": tp 1 placement").c_str());
            require(shard.ranges[0].empty() && shard.ranges[1].empty(), "tp 1 ranges");
        }
    }
    options.tp = 2;
    require(loading::logical_shard("text/token_embedding", {262144, 3072}, c, options).axis ==
                ShardAxis::HostMapped,
            "embedding_host at tp 2");
}

void rejections(const mistral5::Config& c) {
    LoadOptions options;
    options.tp = 2;
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/layers/0/unknown", {3072}, c, options); },
        "unknown parameter");
    // The vision tower streams from its one page-locked host copy at every width.
    require(loading::logical_shard("vision/layers/0/attention/query", {2048, 2048}, c, options)
                    .axis == ShardAxis::HostMapped,
            "vision parameter is HostMapped");
    options.tp = 3;
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/final_norm", {3072}, c, options); }, "tp 3");
    options.tp          = 2;
    options.vision      = true;
    options.vision_rank = 2;
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/final_norm", {3072}, c, options); },
        "vision rank outside the devices");
    options.vision      = false;
    options.vision_rank = 1;
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/final_norm", {3072}, c, options); },
        "vision rank without --vision");
}

} // namespace

int main() {
    try {
        const auto c = config();
        tp2(c);
        tp1(c);
        rejections(c);
        std::cout << "OK mistral5 shard map\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
