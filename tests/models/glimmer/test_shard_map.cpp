// Glimmer tensor-parallel placement (models/glimmer/load/sharding.h), host only.
//
// 1. Every logical parameter of the released and the synthetic geometry (the converter's name
//    list of the artifact contract, written out here from the config) at tp 2: axis and per-rank
//    ranges against the name table of expected_placement.h, with the per-rank extents of the
//    contract (query and gate 2048 rows, key and value 128, output 2048 columns, gate and up 9984
//    rows, down 9984 columns, output head 101120 rows); whole at tp 1.
// 2. The rank config (16/1 heads, F_r 9984, Vp_r 101120) and the rejections: a parameter without
//    a rule, a layer outside the model, tensor parallelism 3, indivisible heads.
// 3. With embedding_host the token embedding and its global scale alone are HostMapped, at tp 1
//    and tp 2.

#include "artifact/fixture.h"
#include "models/glimmer/config.h"
#include "models/glimmer/execution/tp.h"
#include "models/glimmer/expected_placement.h"
#include "models/glimmer/load/sharding.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace loading = ninfer::models::glimmer::loading;
using artifact::Json;
using artifact::ShardAxis;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;
using Named = std::vector<std::pair<std::string, artifact::Shape>>;

Json component() {
    std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/config_real.json");
    auto text             = Json::parse(stream).at("text_config");
    text["architectures"] = Json::array({"MuseGlimmerForCausalLM"});
    return text;
}

glimmer::TextConfig config(std::uint32_t layers) {
    auto text = component();
    if (layers != 52) {
        Json types = Json::array(), thetas = Json::array();
        for (std::uint32_t l = 0; l < layers; ++l) {
            types.push_back(l % 4 == 3 ? "full_attention" : "sliding_attention");
            thetas.push_back(l % 4 == 3 ? 0.0 : 500000.0);
        }
        text["num_hidden_layers"] = layers;
        text["layer_types"]       = types;
        text["layer_rope_theta"]  = thetas;
    }
    return glimmer::parse_text_config(text);
}

// The logical parameters of the artifact contract, with their shapes.
Named parameters(const glimmer::TextConfig& c) {
    const std::uint64_t h = c.hidden_size, nh = c.num_attention_heads, nkv = c.num_key_value_heads,
                        d = c.head_dim, f = c.intermediate_size;
    Named out{{"text/token_embedding", {c.vocab_size, h}},
              {"text/token_embedding_global_scale", {1}},
              {"text/final_norm", {h}},
              {"text/output_head", {c.padded_vocab_size, h}}};
    for (std::uint32_t layer = 0; layer < c.num_hidden_layers; ++layer) {
        const auto p   = "text/layers/" + std::to_string(layer) + "/";
        const auto add = [&](const std::string& leaf, artifact::Shape shape) {
            out.emplace_back(p + leaf, std::move(shape));
        };
        for (const auto* norm :
             {"input_norm", "post_attention_norm", "pre_ffn_norm", "post_ffn_norm"}) {
            add(norm, {h});
        }
        add("attention/query", {nh * d, h});
        add("attention/key", {nkv * d, h});
        add("attention/value", {nkv * d, h});
        add("attention/gate", {nh * d, h});
        add("attention/output", {h, nh * d});
        add("ffn/gate", {f, h});
        add("ffn/up", {f, h});
        add("ffn/down", {h, f});
    }
    return out;
}

// The per-rank extent of a split parameter in the artifact contract.
std::uint64_t contract_extent(const std::string& name) {
    using ninfer::test::glimmer::ends_with;
    if (name == "text/output_head") { return 101120; }
    if (ends_with(name, "/attention/query") || ends_with(name, "/attention/gate") ||
        ends_with(name, "/attention/output")) {
        return 2048;
    }
    if (ends_with(name, "/attention/key") || ends_with(name, "/attention/value")) { return 128; }
    return 9984; // ffn/gate, ffn/up (rows), ffn/down (columns)
}

std::size_t check_geometry(const glimmer::TextConfig& c, bool released) {
    const LoadOptions tp2{.tp = 2}, tp1{};
    std::map<std::string, std::size_t> kinds;
    const auto named = parameters(c);
    for (const auto& [name, shape] : named) {
        const auto expect = ninfer::test::glimmer::expected_placement(name);
        const auto shard  = loading::logical_shard(name, shape, c, tp2);
        bool ok           = shard.axis == expect.axis;
        if (artifact::is_sharded(expect.axis)) {
            const auto extent = expect.axis == ShardAxis::Rows ? shape.front() : shape.back();
            const auto half   = extent / 2;
            ok = ok && shard.ranges[0] == std::vector<artifact::SliceRange>{{0, half}} &&
                 shard.ranges[1] == std::vector<artifact::SliceRange>{{half, half}} &&
                 (!released || half == contract_extent(name));
        } else {
            ok = ok && shard.ranges[0].empty() && shard.ranges[1].empty();
        }
        if (!ok) { throw std::runtime_error(name + ": unexpected tensor-parallel placement"); }
        const auto whole = loading::logical_shard(name, shape, c, tp1);
        require(whole.axis == ShardAxis::Replicated && whole.ranges[0].empty(), "tp 1 is whole");
        ++kinds[expect.kind];
    }
    for (const auto& [kind, count] : kinds) {
        std::printf("  %-12s %6zu parameters\n", kind.c_str(), count);
    }
    return named.size();
}

void released() {
    const auto c = config(52);
    std::printf("released geometry, tp 2:\n");
    const auto count = check_geometry(c, true);
    require(count == 4 + 52 * 12, "the contract's 628 parameters");
    std::printf("  %zu parameters\n", count);
    for (const int tp : {1, 2}) {
        const LoadOptions host{.tp = tp, .embedding_host = true};
        const LoadOptions device{.tp = tp};
        for (const auto& [name, shape] : parameters(c)) {
            const auto shard = loading::logical_shard(name, shape, c, host);
            const auto plain = loading::logical_shard(name, shape, c, device);
            const bool table =
                name == "text/token_embedding" || name == "text/token_embedding_global_scale";
            const auto want = table ? ShardAxis::HostMapped : plain.axis;
            if (shard.axis != want || shard.ranges != plain.ranges) {
                throw std::runtime_error(name + ": unexpected placement with embedding_host");
            }
        }
    }
    std::printf("  embedding_host: the token embedding and its scale HostMapped at tp 1 and 2\n");
    const auto rank = glimmer::execution::shard_text_config(c, 2);
    require(rank.num_attention_heads == 16 && rank.num_key_value_heads == 1 &&
                rank.intermediate_size == 9984 && rank.padded_vocab_size == 101120 &&
                rank.vocab_size == 202048 && rank.hidden_size == 6656 &&
                rank.attention_input_width() == 4352 && rank.layer_types == c.layer_types,
            "rank config");
    const LoadOptions tp2{.tp = 2};
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/layers/0/attention/unknown", {1}, c, tp2); },
        "a parameter without a rule");
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/layers/52/input_norm", {6656}, c, tp2); },
        "a layer outside the model");
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/embedding_norm", {6656}, c, tp2); },
        "a parameter outside the contract");
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/final_norm", {6656}, c, LoadOptions{.tp = 3}); },
        "tensor parallelism 3");
    auto odd                = c;
    odd.num_key_value_heads = 3;
    rejects<std::invalid_argument>(
        [&] { (void)loading::logical_shard("text/layers/0/attention/key", {384, 6656}, odd, tp2); },
        "indivisible KV heads");
    rejects<std::invalid_argument>([&] { (void)glimmer::execution::shard_text_config(odd, 2); },
                                   "indivisible rank config");
}

void synthetic() {
    const auto c = config(8);
    std::printf("synthetic geometry (8 layers), tp 2:\n");
    const auto count = check_geometry(c, true);
    require(count == 4 + 8 * 12, "the synthetic's 100 parameters");
    std::printf("  %zu parameters\n", count);
}

} // namespace

int main() {
    try {
        released();
        synthetic();
        std::cout << "OK glimmer shard map\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
