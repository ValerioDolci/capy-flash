// The LoRA loader (models/glimmer/load/lora.h) on hand-written adapters of a tiny geometry.
//
// 1. At tp 1 and tp 2, every site's S * scaling * B (A x) computed in FP64 from the source factors
//    against the ranks' operands: rows of output-split sites joined, input-split partials summed.
//    Every product is exact, so equality. Padded and unequal ranks, missing sites.
// 2. Scale 0 leaves no value in any B.
// 3. The refusals of docs/maintainer/glimmer-lora.md.
//
// With --adapter FILE: loads it against the released geometry instead and prints its summary.

#include "artifact/fixture.h"
#include "models/glimmer/load/lora.h"

#include <bit>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace glimmer = ninfer::models::glimmer;
namespace loading = ninfer::models::glimmer::loading;
using artifact::Json;
using test::artifact_fixture::Fixture;
using test::artifact_fixture::require;
using Vector = std::vector<double>;

glimmer::TextConfig tiny() {
    glimmer::TextConfig c;
    c.hidden_size         = 12;
    c.intermediate_size   = 8;
    c.num_hidden_layers   = 2;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim            = 4;
    return c;
}

struct Projection {
    std::string leaf;
    std::size_t n, k;
};

// The operands and their row order, written out from the contract for tiny().
const std::vector<std::vector<Projection>> kOperands{{{"attention/query", 16, 12},
                                                      {"attention/key", 8, 12},
                                                      {"attention/value", 8, 12},
                                                      {"attention/gate", 16, 12}},
                                                     {{"attention/output", 12, 16}},
                                                     {{"ffn/gate", 8, 12}, {"ffn/up", 8, 12}},
                                                     {{"ffn/down", 12, 8}}};

struct Source {
    double scaling = 0;
    Vector a, b; // [r, k], [n, r]
};

// A loaded matrix in FP64.
Vector values(const loading::LoraMatrix& matrix) {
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
        const auto site = [&](int layer, const Projection& p, std::size_t r, double scaling) {
            const auto id = "text/layers/" + std::to_string(layer) + "/" + p.leaf;
            Source& s     = sites[id];
            s.scaling     = scaling;
            s.a           = matrix(id + "/lora_a", r, p.k);
            s.b           = matrix(id + "/lora_b", p.n, r);
            listed[id]    = {{"rank", r}, {"scaling", scaling}};
        };
        // Layer 0 has every site, layer 1 only a key and an up.
        std::size_t i = 0;
        for (const auto& operand : kOperands) {
            for (const Projection& p : operand) {
                constexpr std::size_t kRanks[]{3, 1, 5, 2, 3, 8, 1, 9};
                constexpr double kScalings[]{0.5, 1.5, 2.0, 1.0, 1.5, 0.5, 2.0, 1.5};
                site(0, p, kRanks[i], kScalings[i]);
                ++i;
            }
        }
        site(1, kOperands[0][1], 2, 1.5);
        site(1, kOperands[2][1], 3, 0.5);
        auto config     = Json::parse(R"({"kind": "lora", "format_version": 1, "name": "tiny",
            "architecture": "MuseGlimmerForCausalLM", "base_model": "muse-glimmer-1.5-30b",
            "hidden_size": 12, "intermediate_size": 8, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4})");
        config["sites"] = listed;
        file.root       = {
            {"components", {{"text", {{"config", config}}}}},
            {"objects", objects},
            {"bindings", Json::object()},
            {"uses", Json::array()},
            {"files", Json::array({{{"path", nullptr}, {"payload_bytes", file.payload.size()}}})}};
        file.write();
    }

    loading::Lora load(float scale, int tp) const {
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
    require(lora.name == "tiny" && lora.sites == 10 && lora.max_rank == 9, "summary");
    std::mt19937 random(11);
    std::size_t checked = 0;
    for (std::size_t layer = 0; layer < 2; ++layer) {
        for (std::size_t g = 0; g < kOperands.size(); ++g) {
            const auto& operand = kOperands[g];
            const bool columns  = g % 2 == 1; // output and down split their input
            const std::size_t K = operand[0].k, k = columns ? K / tp : K;
            Vector x(K);
            for (double& v : x) { v = double(random() % 9) - 4; }
            std::vector<Vector> y; // every rank's
            bool present = false;
            for (int rank = 0; rank < tp; ++rank) {
                const auto& group = lora.ranks[rank][layer][g];
                present           = group.present();
                if (!present) { continue; }
                require(group.a.columns == k && group.a.rows % 8 == 0 &&
                            group.b.columns == group.a.rows,
                        "operand shape");
                const Vector own(x.begin() + (columns ? rank * k : 0),
                                 x.begin() + (columns ? (rank + 1) * k : K));
                y.push_back(multiply(values(group.b), multiply(values(group.a), own)));
            }
            std::size_t row = 0; // the site's first local row
            for (const Projection& p : operand) {
                const auto found =
                    adapter.sites.find("text/layers/" + std::to_string(layer) + "/" + p.leaf);
                Vector expected(p.n);
                if (found != adapter.sites.end()) {
                    const Source& s = found->second;
                    expected        = multiply(s.b, multiply(s.a, x));
                    for (double& v : expected) { v *= kScale * s.scaling; }
                    require(present, "an adapted operand is present");
                    ++checked;
                }
                const std::size_t local = columns ? p.n : p.n / tp;
                for (std::size_t i = 0; present && i < p.n; ++i) {
                    double got = 0;
                    if (columns) {
                        for (const Vector& partial : y) { got += partial.at(i); }
                    } else {
                        got = y[i / local].at(row + i % local);
                    }
                    require(got == expected[i], (p.leaf + " row " + std::to_string(i)).c_str());
                }
                row += local;
            }
            require(!present || y[0].size() == row, "operand rows");
        }
    }
    require(checked == 10, "every site was compared");
    std::printf("  tp %d: 8 site types, %zu sites equal the one-device reference\n", tp, checked);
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
        (void)loading::load_lora({.path = adapter.file.entry}, tiny(), 2);
    } catch (const std::invalid_argument& error) {
        const std::string message = error.what();
        if (message.starts_with("--lora: " + adapter.file.entry.string() + ": ") &&
            message.find(needle) != std::string::npos && message.find('\n') == std::string::npos) {
            std::printf("  refused %s: %s\n", what,
                        message.substr(message.find(".ninfer: ") + 9).c_str());
            return;
        }
        throw std::runtime_error(std::string(what) + ": unexpected message: " + message);
    }
    throw std::runtime_error(std::string("accepted ") + what);
}

void check_refusals() {
    const std::string q = "text/layers/0/attention/query";
    const auto config   = [](Adapter& a) -> Json& {
        return a.file.root["components"]["text"]["config"];
    };
    const auto set = [&](const char* key, Json to) {
        return [=](Adapter& a) { config(a)[key] = to; };
    };
    refuses("a base model", "kind", set("kind", nullptr));
    refuses("a wrong version", "format_version", set("format_version", 2));
    refuses("a wrong architecture", "architecture", set("architecture", "Qwen3_5ForCausalLM"));
    refuses("a wrong base model", "base_model", set("base_model", "qwen3.8-27b"));
    refuses("a wrong geometry", "hidden_size is 16, expected 12", set("hidden_size", 16));
    refuses("a wrong shape", q + "/lora_a has shape [4,9], expected [3,12]",
            [](Adapter& a) { a.file.root["objects"][0]["shape"] = {4, 9}; });
    refuses("an unknown site", "text/layers/2/ffn/up", [&](Adapter& a) {
        config(a)["sites"]["text/layers/2/ffn/up"] = {{"rank", 1}, {"scaling", 1.0}};
    });
    refuses("an extra object", "text/output_head/lora_a",
            [](Adapter& a) { a.file.root["objects"].back()["id"] = "text/output_head/lora_a"; });
    refuses("a missing lora_b", q + "/lora_b is missing",
            [](Adapter& a) { a.file.root["objects"].erase(1); });
    refuses("rank 65", q + " has rank 65", [&](Adapter& a) { config(a)["sites"][q]["rank"] = 65; });
    refuses("a NaN", q + "/lora_a has a NaN",
            [](Adapter& a) { test::artifact_fixture::put_word(a.file.payload, 2, 0x7FC0, 2); });
}

void print_adapter(const std::string& path) {
    std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/config_real.json");
    auto text             = Json::parse(stream).at("text_config");
    text["architectures"] = Json::array({"MuseGlimmerForCausalLM"});
    const auto lora       = loading::load_lora({.path = path}, glimmer::parse_text_config(text), 2);
    std::printf("%s: %zu sites, max rank %u, %zu and %zu bytes per rank\n", lora.name.c_str(),
                lora.sites, lora.max_rank, lora.rank_bytes(0), lora.rank_bytes(1));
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
        std::printf("OK glimmer lora\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
