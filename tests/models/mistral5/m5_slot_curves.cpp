// Per-layer slot demand curves of Mistral 5 Nano at tp 2 (28 Text MoE layers, then the MTP layer)
// from routing dumps (M5OffloadOptions::routing_path, or tools/m5_slot_curves.py dump from the
// reference's routing): every dump is replayed through the engine's expert-cache policy
// (ExpertCachePolicy, the engine rule with the RoutedExpertOptions defaults) once per slot count
// of a grid, every layer holding that many slots per GPU, and for every layer and slot count the
// tool prints the missing experts summed over the decode windows and the modelled GPU wait summed
// over the same windows. tools/m5_slot_curves.py turns these tables into
// src/models/mistral5/m5_slot_curves.h (M5OffloadExperts::layer_slot_profile).
// Adapted from tests/qwen4_slot_curves.cpp: 29 layers, the M5 backend's boost, the M5
// wait model below.
//
// Window semantics follow M5OffloadExperts with keep_decode_residency (the default):
// - prompt windows leave residency and frequencies alone (count_prompt);
// - a request that starts a new conversation (--new-prompts) has its prompt's routing counts
//   applied to the frequencies when its first decode window begins (apply_prompt, cap -1);
// - the first `boost_windows` decode windows after a prompt insert up to `boost_cap` per GPU;
// - a decode window decides each layer once on its whole routing (the MTP layer's calls merged).
// Not modelled: lending, fill latency and the elastic columns' shrinking with KV growth.
// --warm-windows N: the first N decode windows run through the policy but are not counted (a
// dump whose first requests only bring the cache to a running server's state).
//
// Dump: records {i32 window, i32 kind (1 prompt, 0 decode), i32 layer, i32 tokens} followed by
// tokens x 10 i32 expert ids (-1: a column that routed nothing).
//
// Wait model (per layer and decode window, m = experts missing on both GPUs): the GPU waits
// max(0, a * m - b_l) us for the CPU partial (a: CPU time per expert, the executor's slope at
// T = 1; b_l: the GPU work of layer l's block that runs after the router while the CPU works, the
// mixer and the shared expert on the main stream minus router and latent down on the routed one,
// tp 2, at 855 GB/s from the decode bytes of the block: 74 us on a GDP block, 22 us on an
// attention block and on the MTP layer). --wait A B sets a and one b for every layer.
//
// The policy parameters (insert cap, admission, half-life, eviction tau) default to the engine's
// (RoutedExpertOptions), the boost after a prompt to the backend's (M5OffloadOptions), so the
// curves model what the engine runs unless an option overrides them.

#include "core/expert_cache_policy.h"
#include "models/mistral5/execution/m5_experts.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::expert_cache;

constexpr std::int32_t kExperts = 512;
constexpr std::int32_t kTopK    = 10;

struct LayerWindow {
    std::int32_t layer  = 0;
    std::int32_t tokens = 0; // routed columns
    std::vector<Routed> routed;
};

struct Window {
    bool prompt        = false;
    bool request_start = false; // first prompt window after a decode window (or the first)
    std::vector<LayerWindow> layers;
};

// The backend at the engine defaults: the boost after a prompt.
const ninfer::models::mistral5::execution::M5OffloadOptions kBackend{ninfer::RoutedExpertOptions{}};

// MoE layers on an attention block (blocks 3, 7, 12, 17, 22, 27, 32, 36), the others on a GDP
// block.
constexpr std::array<std::int32_t, 8> kAttentionLayers = {0, 3, 7, 11, 15, 19, 23, 26};

std::vector<double> m5_hidden_us() {
    std::vector<double> b(29, 74.0);
    for (const std::int32_t l : kAttentionLayers) { b[static_cast<std::size_t>(l)] = 22.0; }
    b[28] = 22.0; // MTP layer
    return b;
}

struct Options {
    std::vector<std::int32_t> grid;
    std::int32_t layers      = 29;
    std::int32_t partitions  = 2;
    std::int32_t insert_cap  = static_cast<std::int32_t>(ninfer::RoutedExpertOptions{}.insert_cap);
    double admit_threshold   = ninfer::RoutedExpertOptions{}.admit_threshold;
    double half_life_tokens  = ninfer::RoutedExpertOptions{}.half_life_tokens;
    double evict_tau_windows = ninfer::RoutedExpertOptions{}.evict_tau_windows;
    std::int32_t boost_windows         = kBackend.boost_windows;
    std::int32_t boost_cap             = kBackend.boost_cap;
    std::string new_prompts            = "all"; // all | first | none
    std::int64_t warm_windows          = 0;
    double wait_per_expert_us          = 58.6;
    std::vector<double> wait_hidden_us = m5_hidden_us(); // [layers]
    unsigned threads                   = 0;
};

std::vector<Window> load(const std::string& path, std::int32_t layers) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open " + path); }
    std::vector<Window> windows;
    std::map<std::int32_t, std::vector<std::int32_t>> ids; // layer -> ids of the open window
    std::map<std::int32_t, std::int32_t> tokens;
    std::int32_t open = -1;
    bool open_prompt  = false;
    bool last_decode  = true;
    auto close        = [&]() {
        if (open < 0) { return; }
        Window w;
        w.prompt        = open_prompt;
        w.request_start = open_prompt && last_decode;
        for (auto& [l, v] : ids) {
            LayerWindow lw;
            lw.layer  = l;
            lw.tokens = tokens[l];
            count_routed(v, kExperts, lw.routed);
            if (!lw.routed.empty()) { w.layers.push_back(std::move(lw)); }
        }
        last_decode = !open_prompt;
        windows.push_back(std::move(w));
        ids.clear();
        tokens.clear();
    };
    std::vector<std::int32_t> row;
    for (;;) {
        std::int32_t h[4];
        if (!in.read(reinterpret_cast<char*>(h), sizeof(h))) { break; }
        const std::int32_t win = h[0], kind = h[1], layer = h[2], t = h[3];
        if (layer < 0 || layer >= layers || t < 0 || (kind != 0 && kind != 1)) {
            throw std::runtime_error("bad record in " + path);
        }
        row.resize(static_cast<std::size_t>(t) * kTopK);
        if (!in.read(reinterpret_cast<char*>(row.data()),
                     static_cast<std::streamsize>(row.size() * sizeof(std::int32_t)))) {
            throw std::runtime_error("truncated " + path);
        }
        if (win != open) {
            close();
            open        = win;
            open_prompt = kind == 1;
        }
        auto& v = ids[layer];
        for (std::int32_t c = 0; c < t; ++c) {
            const std::int32_t* r = row.data() + static_cast<std::size_t>(c) * kTopK;
            if (r[0] < 0) { continue; }
            ++tokens[layer];
            v.insert(v.end(), r, r + kTopK);
        }
    }
    close();
    return windows;
}

struct Curve {
    std::vector<double> missing; // [layer]
    std::vector<double> wait;    // [layer]
};

Curve replay(const std::vector<Window>& windows, const Options& o, std::int32_t slots) {
    PolicyConfig c;
    c.layers                   = o.layers;
    c.experts                  = kExperts;
    c.partitions               = o.partitions;
    c.slots_per_layer          = slots * o.partitions;
    c.admission                = o.admit_threshold > 0.0;
    c.admit_threshold          = o.admit_threshold;
    c.half_life_tokens         = o.half_life_tokens;
    c.evict_tau_windows        = o.evict_tau_windows;
    c.recency_weighted_prompts = true;
    c.insert_cap               = o.insert_cap * o.partitions;
    c.rule                     = Rule::kEngine;
    ExpertCachePolicy policy(c);
    Curve out;
    out.missing.assign(static_cast<std::size_t>(o.layers), 0.0);
    out.wait.assign(static_cast<std::size_t>(o.layers), 0.0);
    LayerDecision d;
    std::vector<std::vector<std::int64_t>> pending(static_cast<std::size_t>(o.layers),
                                                   std::vector<std::int64_t>(kExperts, 0));
    std::vector<std::int64_t> pending_tokens(static_cast<std::size_t>(o.layers), 0);
    bool pending_prompt = false, prompt_new = false, after_prompt = false;
    std::int32_t boost_left = 0, requests = 0;
    std::int64_t decode_index = 0;
    std::vector<Routed> routed;
    for (const Window& w : windows) {
        if (w.prompt) {
            if (w.request_start) {
                ++requests;
                prompt_new = o.new_prompts == "all" || (o.new_prompts == "first" && requests == 1);
            }
            if (boost_left > 0) {
                boost_left = 0;
                policy.set_insert_cap(o.insert_cap * o.partitions);
            }
            for (const LayerWindow& lw : w.layers) {
                if (prompt_new) {
                    auto& p = pending[static_cast<std::size_t>(lw.layer)];
                    for (const Routed& r : lw.routed) {
                        p[static_cast<std::size_t>(r.expert)] += r.count;
                    }
                    pending_tokens[static_cast<std::size_t>(lw.layer)] += lw.tokens;
                    pending_prompt = true;
                }
                policy.count_prompt(lw.layer, lw.routed, lw.tokens, d);
            }
            after_prompt = true;
            continue;
        }
        if (pending_prompt) {
            for (std::int32_t l = 0; l < o.layers; ++l) {
                auto& t = pending_tokens[static_cast<std::size_t>(l)];
                auto& p = pending[static_cast<std::size_t>(l)];
                if (t > 0) {
                    routed.clear();
                    for (std::int32_t e = 0; e < kExperts; ++e) {
                        if (p[static_cast<std::size_t>(e)] > 0) {
                            routed.push_back(Routed{
                                e, static_cast<std::int32_t>(p[static_cast<std::size_t>(e)])});
                        }
                    }
                    policy.count_prompt(l, routed, static_cast<std::int32_t>(t), d,
                                        /*frequencies=*/true);
                }
                t = 0;
                std::fill(p.begin(), p.end(), 0);
            }
            pending_prompt = false;
        }
        if (after_prompt && o.boost_windows > 0 && o.insert_cap > 0) {
            boost_left = o.boost_windows;
            policy.set_insert_cap(o.boost_cap * o.partitions);
        } else if (boost_left > 0 && --boost_left == 0) {
            policy.set_insert_cap(o.insert_cap * o.partitions);
        }
        after_prompt       = false;
        prompt_new         = false;
        const bool counted = decode_index++ >= o.warm_windows;
        for (const LayerWindow& lw : w.layers) {
            policy.decide(lw.layer, lw.routed, lw.tokens, d);
            if (!counted) { continue; }
            const auto m = static_cast<double>(d.missing.size());
            out.missing[static_cast<std::size_t>(lw.layer)] += m;
            out.wait[static_cast<std::size_t>(lw.layer)] +=
                std::max(0.0, o.wait_per_expert_us * m -
                                  o.wait_hidden_us[static_cast<std::size_t>(lw.layer)]);
        }
    }
    return out;
}

std::vector<std::int32_t> parse_list(const std::string& s) {
    std::vector<std::int32_t> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) { v.push_back(std::stoi(x)); }
    return v;
}

[[noreturn]] void usage() {
    std::cerr << "usage: ninfer_m5_slot_curves ROUTING_DUMP [--grid 12,16,...] [--new-prompts "
                 "all|first|none]\n"
                 "  [--half-life T] [--admit F] [--evict-tau W] [--cap N] [--boost W N]\n"
                 "  [--wait A B] [--warm-windows N] [--threads N]\n"
                 "prints: '# windows D' then 'slots layer missing wait_us' (sums over the D "
                 "counted decode windows), slots per GPU and layer\n";
    std::exit(2);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) { usage(); }
    Options o;
    for (std::int32_t s = 12; s <= 256; s += 4) { o.grid.push_back(s); }
    const std::string path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next           = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); }
            return argv[++i];
        };
        if (a == "--grid") {
            o.grid = parse_list(next());
        } else if (a == "--new-prompts") {
            o.new_prompts = next();
            if (o.new_prompts != "all" && o.new_prompts != "first" && o.new_prompts != "none") {
                usage();
            }
        } else if (a == "--half-life") {
            o.half_life_tokens = std::stod(next());
        } else if (a == "--admit") {
            o.admit_threshold = std::stod(next());
        } else if (a == "--evict-tau") {
            o.evict_tau_windows = std::stod(next());
        } else if (a == "--cap") {
            o.insert_cap = std::stoi(next());
        } else if (a == "--boost") {
            o.boost_windows = std::stoi(next());
            o.boost_cap     = std::stoi(next());
        } else if (a == "--wait") {
            o.wait_per_expert_us = std::stod(next());
            o.wait_hidden_us.assign(static_cast<std::size_t>(o.layers), std::stod(next()));
        } else if (a == "--warm-windows") {
            o.warm_windows = std::stoll(next());
        } else if (a == "--threads") {
            o.threads = static_cast<unsigned>(std::stoi(next()));
        } else {
            usage();
        }
    }
    try {
        const std::vector<Window> windows = load(path, o.layers);
        std::int64_t decode               = 0;
        for (const Window& w : windows) { decode += w.prompt ? 0 : 1; }
        if (decode <= o.warm_windows) {
            throw std::runtime_error("no decode window after the warm-up");
        }
        decode -= o.warm_windows;
        std::vector<Curve> curves(o.grid.size());
        const unsigned n =
            o.threads > 0 ? o.threads : std::max(1U, std::thread::hardware_concurrency() / 2);
        std::vector<std::thread> pool;
        std::size_t next = 0;
        std::mutex mu;
        for (unsigned t = 0; t < n; ++t) {
            pool.emplace_back([&]() {
                for (;;) {
                    std::size_t k;
                    {
                        std::lock_guard<std::mutex> lock(mu);
                        if (next >= o.grid.size()) { return; }
                        k = next++;
                    }
                    curves[k] = replay(windows, o, o.grid[k]);
                }
            });
        }
        for (auto& t : pool) { t.join(); }
        std::printf("# windows %lld\n", static_cast<long long>(decode));
        for (std::size_t k = 0; k < o.grid.size(); ++k) {
            for (std::int32_t l = 0; l < o.layers; ++l) {
                std::printf("%d %d %.0f %.0f\n", o.grid[k], l,
                            curves[k].missing[static_cast<std::size_t>(l)],
                            curves[k].wait[static_cast<std::size_t>(l)]);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
