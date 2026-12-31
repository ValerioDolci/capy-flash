// The Qwen4 LoRA loader (models/qwen3_5/load/lora.h) on hand-written adapters of a tiny geometry.
//
// 1. At tp 1 and tp 2, every site's S * scaling * B (A x) computed in FP64 from the source factors
//    against the ranks' operands: rows of output-split sites joined, input-split partials summed,
//    shared-expert operands on rank layer % tp alone. Every product is exact, so equality. The row
//    orders are written out here from docs/maintainer/qwen4-lora.md. Padded and unequal ranks,
//    missing sites.
// 2. Scale 0 leaves no value in any B.
// 3. The refusals of qwen4-lora.md that the loader makes, and those of the server's settings.
//
// With --adapter FILE: loads it against the released geometry instead and prints its summary.

#include "artifact/fixture.h"
#include "models/qwen3_5/load/lora.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace qwen    = ninfer::models::qwen3_5;
namespace loading = ninfer::models::qwen3_5::loading;
using artifact::Json;
using test::artifact_fixture::Fixture;
using test::artifact_fixture::require;
using Vector = std::vector<double>;

qwen::Config geometry(std::uint32_t hidden, qwen::AttentionConfig attention, qwen::GdnConfig gdn,
                      std::uint32_t shared, std::vector<qwen::MixerKind> layers) {
    qwen::Config out;
    auto& c             = out.text;
    c.architecture      = models::Architecture::Qwen4Exp;
    c.hidden_size       = hidden;
    c.num_hidden_layers = std::uint32_t(layers.size());
    c.layer_types       = std::move(layers);
    c.attention         = attention;
    c.gdn               = gdn;
    c.hyper_connection.emplace();
    c.sparse_attention.emplace();
    qwen::MoeConfig moe;
    moe.shared_expert_intermediate_size = shared;
    c.ffn                               = moe;
    return out;
}

constexpr auto kLinear = qwen::MixerKind::LinearAttention;
constexpr auto kFull   = qwen::MixerKind::FullAttention;

// H 12; 4 query and 2 KV heads of 5; 2 key heads of 7 and 4 value heads of 4; F 6.
qwen::Config tiny() {
    return geometry(12, {4, 2, 5}, {2, 7, 4, 4, 4}, 6, {kLinear, kFull, kLinear, kFull});
}

// Rows of one site's B, in an operand's order.
struct Rows {
    std::string leaf;
    std::vector<std::size_t> rows;
};

struct Expected {
    std::size_t k;    // the operand's inputs
    bool input_split; // tp 2 splits the inputs, not the rows
    std::vector<Rows> parts;
};

std::vector<std::size_t> range(std::size_t begin, std::size_t count) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < count; ++i) { out.push_back(begin + i); }
    return out;
}

// The operands of a tiny() layer, in the order of loading::LoraOperand.
std::vector<Expected> operands(bool full) {
    const std::vector<Expected> shared{
        {12, false, {{"moe/shared/gate", range(0, 6)}, {"moe/shared/up", range(0, 6)}}},
        {6, true, {{"moe/shared/down", range(0, 12)}}}};
    std::vector<Expected> out;
    if (full) {
        // Head by head: 5 query rows, then 5 gate rows.
        const std::vector<std::size_t> query{0,  1,  2,  3,  4,  10, 11, 12, 13, 14,
                                             20, 21, 22, 23, 24, 30, 31, 32, 33, 34};
        const std::vector<std::size_t> gate{5,  6,  7,  8,  9,  15, 16, 17, 18, 19,
                                            25, 26, 27, 28, 29, 35, 36, 37, 38, 39};
        out = {{12,
                false,
                {{"attention/query_gate", query},
                 {"attention/key", range(0, 10)},
                 {"attention/query_gate", gate},
                 {"attention/value", range(0, 10)}}},
               {20, true, {{"attention/output", range(0, 12)}}},
               {12, false, {}}};
    } else {
        out = {{12,
                false,
                {{"gdn/qkv", range(0, 14)},
                 {"gdn/qkv", range(14, 14)},
                 {"gdn/qkv", range(28, 16)},
                 {"gdn/z", range(0, 16)}}},
               {16, true, {{"gdn/output", range(0, 12)}}},
               {12, false, {{"gdn/a_projection", range(0, 4)}, {"gdn/b_projection", range(0, 4)}}}};
    }
    out.insert(out.end(), shared.begin(), shared.end());
    return out;
}

struct Source {
    double scaling = 0;
    Vector a, b; // [r, k], [n, r]
};

Vector values(const models::lora::LoraMatrix& matrix) {
    Vector out;
    for (const std::uint16_t word : matrix.values) {
        out.push_back(std::bit_cast<float>(std::uint32_t(word) << 16));
    }
    return out;
}

// Multiples of 1/8 below 1, so every scaled value is a BF16 number.
struct Adapter {
    std::map<std::string, Source> sites;
    Fixture file;

    Adapter() {
        std::mt19937 random(7);
        Json objects = Json::array(), listed = Json::object();
        file.payload.clear();
        const auto matrix = [&](const std::string& id, std::size_t rows, std::size_t columns) {
            const std::size_t offset = (file.payload.size() + 255) / 256 * 256;
            file.payload.resize(offset + rows * columns * 2);
            Vector out(rows * columns);
            for (std::size_t i = 0; i < out.size(); ++i) {
                out[i]          = (double(random() % 15) - 7) / 8;
                const auto bits = std::bit_cast<std::uint32_t>(float(out[i]));
                test::artifact_fixture::put_word(file.payload, offset + 2 * i, bits >> 16, 2);
            }
            objects.push_back({{"id", id},
                               {"kind", "tensor"},
                               {"shape", {rows, columns}},
                               {"format", "bf16"},
                               {"layout", "contiguous_le_v1"},
                               {"offset", offset},
                               {"bytes", rows * columns * 2}});
            return out;
        };
        std::size_t next = 0;
        const auto site  = [&](int layer, const std::string& leaf, std::size_t n, std::size_t k) {
            constexpr std::size_t kRanks[]{3, 1, 5, 2, 3, 8, 9};
            constexpr double kScalings[]{0.5, 1.5, 2.0, 1.0, 1.5};
            const std::size_t r  = kRanks[next % 7];
            const double scaling = kScalings[next++ % 5];
            const auto id        = "text/layers/" + std::to_string(layer) + "/" + leaf;
            Source& s            = sites[id];
            s.scaling            = scaling;
            s.a                  = matrix(id + "/lora_a", r, k);
            s.b                  = matrix(id + "/lora_b", n, r);
            listed[id]           = {{"rank", r}, {"scaling", scaling}};
        };
        // Layers 0 and 1 have every site, layers 2 and 3 few.
        site(0, "gdn/qkv", 44, 12);
        site(0, "gdn/z", 16, 12);
        site(0, "gdn/a_projection", 4, 12);
        site(0, "gdn/b_projection", 4, 12);
        site(0, "gdn/output", 12, 16);
        site(1, "attention/query_gate", 40, 12);
        site(1, "attention/key", 10, 12);
        site(1, "attention/value", 10, 12);
        site(1, "attention/output", 12, 20);
        for (const int layer : {0, 1}) {
            site(layer, "moe/shared/gate", 6, 12);
            site(layer, "moe/shared/up", 6, 12);
            site(layer, "moe/shared/down", 12, 6);
        }
        site(2, "gdn/z", 16, 12);
        site(2, "moe/shared/up", 6, 12);
        site(3, "attention/value", 10, 12);
        auto config     = Json::parse(R"({"kind": "lora", "format_version": 1, "name": "tiny",
            "architecture": "Qwen4ExpForCausalLM", "base_model": "qwen4-35b-a3b",
            "hidden_size": 12, "num_hidden_layers": 4, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 5, "linear_num_key_heads": 2,
            "linear_key_head_dim": 7, "linear_num_value_heads": 4, "linear_value_head_dim": 4,
            "shared_expert_intermediate_size": 6, "layer_types": ["linear_attention",
            "full_attention", "linear_attention", "full_attention"]})");
        config["sites"] = listed;
        file.root       = {
            {"components", {{"text", {{"config", config}}}}},
            {"objects", objects},
            {"bindings", Json::object()},
            {"uses", Json::array()},
            {"files", Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}})}};
        file.write();
    }

    models::lora::Lora load(float scale, int tp) const {
        return loading::load_lora({.path = file.entry, .scale = scale}, tiny(), tp);
    }
};

// w x in FP64, w row-major with x.size() columns.
Vector multiply(const Vector& w, const Vector& x) {
    Vector y(w.size() / x.size());
    for (std::size_t i = 0; i < w.size(); ++i) { y[i / x.size()] += w[i] * x[i % x.size()]; }
    return y;
}

void check_math(const Adapter& adapter, int tp) {
    constexpr float kScale = 0.5F;
    const auto lora        = adapter.load(kScale, tp);
    require(lora.name == "tiny" && lora.sites == 18 && lora.max_rank == 9, "summary");
    std::mt19937 random(11);
    std::set<std::string> compared, types;
    for (std::size_t layer = 0; layer < 4; ++layer) {
        const auto expected = operands(layer % 2 == 1);
        for (std::size_t g = 0; g < expected.size(); ++g) {
            const Expected& operand = expected[g];
            const bool shared       = g >= loading::kLoraSharedGateUp;
            const std::string where =
                "layer " + std::to_string(layer) + " operand " + std::to_string(g);
            Vector x(operand.k);
            for (double& v : x) { v = double(random() % 9) - 4; }
            // The one-device correction, in the operand's row order.
            std::vector<Vector> parts;
            bool adapted = false;
            for (const Rows& part : operand.parts) {
                const auto id = "text/layers/" + std::to_string(layer) + "/" + part.leaf;
                Vector y(part.rows.size());
                if (const auto found = adapter.sites.find(id); found != adapter.sites.end()) {
                    const Source& s  = found->second;
                    const Vector all = multiply(s.b, multiply(s.a, x));
                    for (std::size_t i = 0; i < y.size(); ++i) {
                        y[i] = kScale * s.scaling * all.at(part.rows[i]);
                    }
                    adapted = true;
                    compared.insert(id);
                    types.insert(part.leaf);
                }
                parts.push_back(std::move(y));
            }
            // A shared expert is whole on one rank; the other operands are halved at tp 2.
            const std::size_t split = shared ? 1 : tp;
            Vector sum(operand.input_split ? parts.at(0).size() : 0);
            for (int rank = 0; rank < tp; ++rank) {
                const auto& group = lora.ranks[rank].at(layer).at(g);
                const bool holds  = !shared || int(layer) % tp == rank;
                require(group.present() == (adapted && holds), (where + " presence").c_str());
                if (!group.present()) { continue; }
                const std::size_t own = shared ? 0 : rank;
                const std::size_t k   = operand.input_split ? operand.k / split : operand.k;
                const std::size_t x0  = operand.input_split ? own * k : 0;
                require(group.a.columns == k && group.a.rows % 8 == 0 &&
                            group.b.columns == group.a.rows,
                        (where + " shape").c_str());
                const Vector mine(x.begin() + x0, x.begin() + x0 + k);
                const Vector y = multiply(values(group.b), multiply(values(group.a), mine));
                if (operand.input_split) {
                    require(y.size() == sum.size(), (where + " rows").c_str());
                    for (std::size_t i = 0; i < y.size(); ++i) { sum[i] += y[i]; }
                    continue;
                }
                Vector wanted;
                for (const Vector& part : parts) {
                    const std::size_t n = part.size() / split;
                    wanted.insert(wanted.end(), part.begin() + own * n,
                                  part.begin() + (own + 1) * n);
                }
                require(y == wanted, (where + " rank " + std::to_string(rank)).c_str());
            }
            if (operand.input_split) { require(sum == parts[0], (where + " sum").c_str()); }
        }
    }
    require(compared.size() == 18 && types.size() == 12, "every site was compared");
    std::printf("  tp %d: %zu site types, %zu sites equal the one-device reference\n", tp,
                types.size(), compared.size());
}

void check_scale_zero(const Adapter& adapter) {
    const auto lora = adapter.load(0.0F, 2);
    for (const auto& rank : lora.ranks) {
        for (const auto& layer : rank) {
            for (const auto& group : layer) {
                for (const double v : values(group.b)) { require(v == 0, "scale 0"); }
            }
        }
    }
}

void refuses(const char* what, const std::string& needle, std::function<void(Adapter&)> edit) {
    Adapter adapter;
    edit(adapter);
    adapter.file.write();
    try {
        (void)adapter.load(1.0F, 2);
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        require(message.starts_with("--lora: " + adapter.file.entry.string() + ": ") &&
                    message.find(needle) != std::string::npos,
                (std::string(what) + ": unexpected message: " + message).c_str());
        std::printf("  refused %s: %s\n", what,
                    message.substr(message.find(".ninfer: ") + 9).c_str());
        return;
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

void check_refusals() {
    const std::string first = "text/layers/0/gdn/qkv";
    const auto config       = [](Adapter& a) -> Json& {
        return a.file.root["components"]["text"]["config"];
    };
    const auto set = [&](const char* key, Json to) {
        return [=](Adapter& a) { config(a)[key] = to; };
    };
    const auto unknown = [&](const std::string& id) {
        return [=](Adapter& a) { config(a)["sites"][id] = {{"rank", 1}, {"scaling", 1.0}}; };
    };
    refuses("a wrong architecture", "architecture", set("architecture", "Qwen3_5ForCausalLM"));
    refuses("a wrong base model", "base_model", set("base_model", "qwen3.8-flash-next"));
    refuses("a wrong geometry", "linear_key_head_dim is 8, expected 7",
            set("linear_key_head_dim", 8));
    refuses("other layer types", "layer_types is not this model's",
            [&](Adapter& a) { config(a)["layer_types"][3] = "linear_attention"; });
    for (const char* leaf : {"attention/key", "moe/router", "moe/shared_score",
                             "moe/experts/3/gate", "ple/key", "attention/indexer_query"}) {
        const std::string id = std::string("text/layers/0/") + leaf;
        refuses(leaf, id + " is not a projection", unknown(id));
    }
    refuses("an MTP site", "mtp/layers/0/attention/key is not a projection",
            unknown("mtp/layers/0/attention/key"));
    refuses("a missing lora_b", first + "/lora_b is missing",
            [](Adapter& a) { a.file.root["objects"].erase(1); });
    refuses("a wrong shape", first + "/lora_a has shape [4,9], expected [3,12]",
            [](Adapter& a) { a.file.root["objects"][0]["shape"] = {4, 9}; });
    refuses("an extra object", "text/output_head/lora_a",
            [](Adapter& a) { a.file.root["objects"].back()["id"] = "text/output_head/lora_a"; });
    refuses("rank 65", first + " has rank 65",
            [&](Adapter& a) { config(a)["sites"][first]["rank"] = 65; });
    refuses("a NaN", first + "/lora_a has a NaN",
            [](Adapter& a) { test::artifact_fixture::put_word(a.file.payload, 2, 0x7FC0, 2); });
    // Another model of the family.
    const Adapter adapter;
    qwen::Config dense = tiny();
    dense.text.ffn     = qwen::DenseConfig{8};
    bool refused       = false;
    try {
        (void)loading::load_lora({.path = adapter.file.entry}, dense, 2);
    } catch (const std::invalid_argument& error) {
        refused = std::string(error.what()).find("not supported on") != std::string::npos;
    }
    require(refused, "a dense model was accepted");
}

void check_options() {
    const auto message = [](auto edit) {
        EngineOptions options;
        options.routed_experts.backend = RoutedExpertBackend::Resident;
        edit(options);
        try {
            loading::validate_lora_options(options);
        } catch (const std::invalid_argument& error) { return std::string(error.what()); }
        return std::string("accepted");
    };
    const auto refuses = [&](const std::string& needle, auto edit) {
        const std::string text = message(edit);
        require(text.find(needle) != std::string::npos, (needle + ": " + text).c_str());
        std::printf("  refused: %s\n", text.c_str());
    };
    require(message([](EngineOptions&) {}) == "accepted", "resident experts were refused");
    refuses("--lora on Qwen4 needs --experts resident",
            [](EngineOptions& o) { o.routed_experts.backend = RoutedExpertBackend::Offload; });
    refuses("--lora on Qwen4 cannot be used with --expert-host-layers",
            [](EngineOptions& o) { o.routed_experts.host_layers = 2; });
    refuses("--lora cannot be used with the disk cache", [](EngineOptions& o) {
        o.context_cache.enabled             = true;
        o.context_cache.disk_directory      = "cache";
        o.context_cache.disk_capacity_bytes = 1ULL << 30;
    });
}

void print_adapter(const std::string& path) {
    // Qwen4 35B-A3B: every fourth layer is full attention.
    std::vector<qwen::MixerKind> layers;
    for (int i = 0; i < 40; ++i) { layers.push_back(i % 4 == 3 ? kFull : kLinear); }
    const auto config = geometry(2048, {16, 2, 256}, {16, 128, 32, 128, 4}, 512, layers);
    for (const int tp : {1, 2}) {
        const auto lora = loading::load_lora({.path = path}, config, tp);
        std::printf("%s: tp %d, %zu sites, max rank %u, %.1f and %.1f MiB per rank\n",
                    lora.name.c_str(), tp, lora.sites, lora.max_rank,
                    double(lora.rank_bytes(0)) / 1048576, double(lora.rank_bytes(1)) / 1048576);
        for (int rank = 0; rank < tp; ++rank) {
            std::size_t present = 0;
            std::uint32_t rows = 0, padded = 0;
            for (const auto& layer : lora.ranks[rank]) {
                for (const auto& group : layer) {
                    present += group.present() ? 1 : 0;
                    rows   = std::max(rows, group.b.rows);
                    padded = std::max(padded, group.a.rows);
                }
            }
            std::printf("  rank %d: %zu operands, widest b %u rows, widest R %u\n", rank, present,
                        rows, padded);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--adapter") {
            print_adapter(argv[2]);
            return 0;
        }
        const Adapter adapter;
        check_math(adapter, 1);
        check_math(adapter, 2);
        check_scale_zero(adapter);
        check_refusals();
        check_options();
        std::printf("OK qwen4 lora\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
