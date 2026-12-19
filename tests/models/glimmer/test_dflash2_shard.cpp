// Glimmer tensor-parallel placement of the DFlash2 drafter (models/glimmer/load/sharding.h, the
// dflash2/ rules), host only.
//
// 1. Every logical parameter of the drafter checkpoint's geometry (the converter's name list of
//    the artifact contract, written out here from the drafter config) at tp 2: axis and per-rank
//    ranges, with the per-rank extents of the contract (query 2048 rows, key and value 512 rows,
//    output 2048 columns, gate and up 9984 rows, down 9984 columns; everything else replicated);
//    whole at tp 1.
// 2. With embedding_host the selector's two codebooks are HostMapped at tp 1 and tp 2, every other
//    drafter parameter placed as without it.
// 3. Rejections: a parameter without a rule, a malformed layer index, rows that are not whole
//    heads, heads that do not divide by tp.
//
// `--case N` runs case N alone (0, 1, 2); without arguments all run.

#include "artifact/fixture.h"
#include "models/glimmer/config.h"
#include "models/glimmer/draft/config.h"
#include "models/glimmer/load/sharding.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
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

struct Parameter {
    std::string name;
    artifact::Shape shape;
    ShardAxis axis      = ShardAxis::Replicated;
    std::uint64_t ranks = 0; // the per-rank extent of the split axis
};

Json read(const char* file) {
    std::ifstream stream(std::string(NINFER_SOURCE_DIR "/tests/models/glimmer/") + file);
    if (!stream) { throw std::runtime_error(std::string("cannot read ") + file); }
    return Json::parse(stream);
}

glimmer::TextConfig text_config() {
    auto text             = read("config_real.json").at("text_config");
    text["architectures"] = Json::array({"MuseGlimmerForCausalLM"});
    return glimmer::parse_text_config(text);
}

// The drafter's logical parameters of the artifact contract (models/glimmer/weights.h), with their
// shapes and the placement the contract gives them at tp 2.
std::vector<Parameter> parameters(const glimmer::draft::DFlash2Config& c, std::uint64_t vocab) {
    const std::uint64_t h = c.hidden_size, q = c.query_width(), kv = c.key_width(),
                        f = c.intermediate_size, d = c.head_dim, r = c.selector_rank;
    const std::uint64_t coefficients = c.conv_coefficients();
    std::vector<Parameter> out{{"dflash2/feature_projection", {h, c.feature_width()}},
                               {"dflash2/context_norm", {h}},
                               {"dflash2/final_norm", {h}},
                               {"dflash2/candidate_selector/hidden_projection", {r, h}},
                               {"dflash2/candidate_selector/predecessor_codebook", {vocab, r}},
                               {"dflash2/candidate_selector/successor_codebook", {vocab, r}}};
    for (std::uint32_t layer = 0; layer < c.num_layers; ++layer) {
        const auto p   = "dflash2/layers/" + std::to_string(layer) + "/";
        const auto add = [&](const std::string& leaf, artifact::Shape shape,
                             ShardAxis axis = ShardAxis::Replicated, std::uint64_t ranks = 0) {
            out.push_back({p + leaf, std::move(shape), axis, ranks});
        };
        add("input_norm", {h});
        add("post_attention_norm", {h});
        add("attention/query", {q, h}, ShardAxis::Rows, 2048);
        add("attention/key", {kv, h}, ShardAxis::Rows, 512);
        add("attention/value", {kv, h}, ShardAxis::Rows, 512);
        add("attention/query_norm", {d});
        add("attention/key_norm", {d});
        add("attention/output", {h, q}, ShardAxis::Columns, 2048);
        add("mlp/gate", {f, h}, ShardAxis::Rows, 9984);
        add("mlp/up", {f, h}, ShardAxis::Rows, 9984);
        add("mlp/down", {h, f}, ShardAxis::Columns, 9984);
        for (const auto* branch : {"attention_conv/", "mlp_conv/"}) {
            add(std::string(branch) + "base_kernel", {2, c.conv_taps, h});
            add(std::string(branch) + "kernel_projection", {coefficients, h});
        }
    }
    return out;
}

struct Fixture {
    glimmer::TextConfig text;
    std::vector<Parameter> named;
};

Fixture fixture() {
    Fixture out{text_config(), {}};
    const glimmer::draft::DFlash2Target target{out.text.hidden_size, out.text.vocab_size,
                                               out.text.num_hidden_layers,
                                               out.text.max_position_embeddings};
    const auto drafter = glimmer::draft::parse_dflash2_config(read("dflash2_config.json"), target);
    out.named          = parameters(drafter, out.text.vocab_size);
    return out;
}

void placements(const Fixture& f) {
    const LoadOptions tp2{.tp = 2}, tp1{};
    std::size_t split = 0;
    for (const auto& p : f.named) {
        const auto shard = loading::logical_shard(p.name, p.shape, f.text, tp2);
        bool ok          = shard.axis == p.axis;
        if (artifact::is_sharded(p.axis)) {
            const auto half = p.ranks;
            const auto full = p.axis == ShardAxis::Rows ? p.shape.front() : p.shape.back();
            ok              = ok && full == 2 * half &&
                 shard.ranges[0] == std::vector<artifact::SliceRange>{{0, half}} &&
                 shard.ranges[1] == std::vector<artifact::SliceRange>{{half, half}};
            ++split;
        } else {
            ok = ok && shard.ranges[0].empty() && shard.ranges[1].empty();
        }
        if (!ok) { throw std::runtime_error(p.name + ": unexpected tensor-parallel placement"); }
        const auto whole = loading::logical_shard(p.name, p.shape, f.text, tp1);
        require(whole.axis == ShardAxis::Replicated && whole.ranges[0].empty(),
                (p.name + " is whole at tp 1").c_str());
    }
    require(f.named.size() == 6 + 5 * 15, "the drafter's 81 parameters");
    std::printf("tp 2: %zu drafter parameters, %zu split by heads or MLP halves\n", f.named.size(),
                split);
}

void embedding_host(const Fixture& f) {
    for (const int tp : {1, 2}) {
        const LoadOptions host{.tp = tp, .embedding_host = true};
        const LoadOptions device{.tp = tp};
        for (const auto& p : f.named) {
            const auto shard    = loading::logical_shard(p.name, p.shape, f.text, host);
            const auto plain    = loading::logical_shard(p.name, p.shape, f.text, device);
            const bool codebook = p.name.ends_with("_codebook");
            const auto want     = codebook ? ShardAxis::HostMapped : plain.axis;
            if (shard.axis != want || shard.ranges != plain.ranges) {
                throw std::runtime_error(p.name + ": unexpected placement with embedding_host");
            }
        }
    }
    std::printf("embedding_host: the two codebooks HostMapped at tp 1 and 2\n");
}

void rejections(const Fixture& f) {
    const LoadOptions tp2{.tp = 2};
    const auto shard = [&](const char* name, artifact::Shape shape) {
        return [&f, &tp2, name, shape] { (void)loading::logical_shard(name, shape, f.text, tp2); };
    };
    rejects<std::invalid_argument>(shard("dflash2/layers/0/attention/unknown", {128}),
                                   "a parameter without a rule");
    rejects<std::invalid_argument>(shard("dflash2/mask_embedding", {6656}),
                                   "a parameter outside the contract");
    rejects<std::invalid_argument>(shard("dflash2/layers/x/input_norm", {6656}),
                                   "a malformed layer index");
    rejects<std::invalid_argument>(shard("dflash2/layers/0/attention/key", {1000, 6656}),
                                   "rows that are not whole heads");
    rejects<std::invalid_argument>(shard("dflash2/layers/0/attention/key", {384, 6656}),
                                   "three KV heads over two ranks");
    rejects<std::invalid_argument>(shard("dflash2/layers/0/attention/output", {6656, 384}),
                                   "output columns of three heads over two ranks");
    std::printf("rejections: 6\n");
}

} // namespace

int main(int argc, char** argv) {
    try {
        int only = -1;
        if (argc == 3 && std::string(argv[1]) == "--case") {
            only = std::atoi(argv[2]);
        } else if (argc != 1) {
            std::cerr << "usage: ninfer_glimmer_dflash2_shard_test [--case 0|1|2]\n";
            return 2;
        }
        const Fixture f = fixture();
        if (only < 0 || only == 0) { placements(f); }
        if (only < 0 || only == 1) { embedding_host(f); }
        if (only < 0 || only == 2) { rejections(f); }
        std::cout << "OK glimmer dflash2 shard map\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
