// Glimmer speculative decoding with the DFlash2 drafter against greedy decoding without it,
// through the Program's execution: for each prompt, an execution without a drafter generates N
// tokens greedily (prefill, then decode steps); then for each K an execution with the artifact's
// drafter generates them in verification rounds (speculate(), each round verifying up to K
// proposals within the N tokens). The tokens must be the same, and the rounds' acceptance is
// reported (accepted drafts per round, and per drafted token). Each execution is created alone and
// destroyed before the next.
//
// Usage: --artifact PATH [--tp 1|2] [--prompt FILE]... [--max-new N] [--draft-tokens K,K,...]
//        [--eager] [--json OUT]
// A prompt file is a JSON object with "ids" (the token ids, e.g. tools/ref_gl prompts) or a list
// of ids; without one, a fixed synthetic prompt. Without an artifact, or with an artifact without
// the dflash2 component, it skips (77).

#include "artifact/reader.h"
#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/load.h"
#include "models/glimmer/program/execution.h"
#include "models/glimmer/program/program_impl.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace gl = ninfer::models::glimmer;
using Clock  = std::chrono::steady_clock;

struct Prompt {
    std::string name;
    std::vector<TokenId> ids;
};

Prompt read_prompt(const std::filesystem::path& path) {
    std::ifstream stream(path);
    if (!stream) { throw std::runtime_error("cannot read " + path.string()); }
    const auto json = nlohmann::json::parse(stream);
    const auto& ids = json.is_object() ? json.at("ids") : json;
    return {path.stem().string(), ids.get<std::vector<TokenId>>()};
}

struct Options {
    std::filesystem::path artifact;
    int tp = 2;
    std::vector<Prompt> prompts;
    std::uint32_t max_new = 64;
    std::vector<std::uint32_t> drafts{3};
    bool graph = true;
    std::filesystem::path json;
};

struct Generation {
    std::vector<TokenId> tokens;
    std::uint64_t rounds = 0, drafted = 0, accepted = 0;
    double seconds = 0;
};

class Runner {
public:
    Runner(const Options& options, const gl::execution::Parameters& parameters,
           const gl::execution::Parameters* peer, ExecutionContext& execution)
        : options_(options), parameters_(parameters), peer_(peer), execution_(execution) {}

    // N greedy tokens after `prompt`: decode steps without a drafter (K = 0), rounds with it.
    Generation generate(const Prompt& prompt, std::uint32_t K) {
        const auto context = std::uint32_t(prompt.ids.size()) + options_.max_new + 32U;
        EngineOptions engine;
        engine.tp                    = options_.tp;
        engine.max_context           = context;
        engine.max_concurrency       = 1;
        engine.prefill_chunk         = 1024;
        engine.context_cache.enabled = false;
        engine.use_cuda_graph        = options_.graph;
        if (K > 0) {
            engine.speculative.backend      = SpeculativeBackend::DFlash2;
            engine.speculative.draft_tokens = K;
        }
        const auto layout = gl::detail::plan_sequence_layout(parameters_, peer_, engine);
        auto run = gl::detail::make_program_execution(parameters_, peer_, layout, execution_);
        if (run->draft_tokens() != K) {
            throw std::runtime_error("the execution has " + std::to_string(run->draft_tokens()) +
                                     " drafts per round, not " + std::to_string(K));
        }
        const ResolvedSamplingParameters greedy;
        Generation out;
        const auto begin = Clock::now();
        run->reset(0);
        std::uint32_t executed = 0;
        const std::uint32_t n  = std::uint32_t(prompt.ids.size());
        for (std::uint32_t first = 0; first < n;) {
            const std::uint32_t width = std::min(engine.prefill_chunk, n - first);
            const auto chosen =
                run->prefill(0, std::span<const TokenId>(prompt.ids).subspan(first, width), first,
                             first + width == n ? &greedy : nullptr);
            first += width;
            executed = first;
            if (chosen) { out.tokens.push_back(*chosen); }
        }
        while (out.tokens.size() < options_.max_new) {
            const auto remaining = options_.max_new - std::uint32_t(out.tokens.size());
            if (K == 0) {
                const std::vector<TokenId> last{out.tokens.back()};
                out.tokens.push_back(run->decode(0, last, executed, greedy, out.tokens));
                executed += 1;
                continue;
            }
            const std::uint32_t extent = std::min(K, remaining - 1U);
            const auto licensed =
                run->speculate(0, out.tokens.back(), executed, extent, greedy, out.tokens);
            if (licensed.empty() || licensed.size() > extent + 1U) {
                throw std::runtime_error("a round licensed an invalid count");
            }
            out.rounds += 1;
            out.drafted += extent;
            out.accepted += licensed.size() - 1U;
            out.tokens.insert(out.tokens.end(), licensed.begin(), licensed.end());
            executed += std::uint32_t(licensed.size());
        }
        out.seconds = std::chrono::duration<double>(Clock::now() - begin).count();
        return out;
    }

private:
    const Options& options_;
    const gl::execution::Parameters& parameters_;
    const gl::execution::Parameters* peer_;
    ExecutionContext& execution_;
};

int run(const Options& options) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < options.tp) {
        std::cout << "SKIP: needs " << options.tp << " CUDA devices\n";
        return 77;
    }
    artifact::Reader reader(options.artifact);
    if (!reader.directory().components.contains("dflash2")) {
        std::cout << "SKIP: the artifact has no dflash2 component\n";
        return 77;
    }
    auto plan = gl::plan_load(
        reader, models::LoadOptions{.speculative = SpeculativeBackend::DFlash2, .tp = options.tp});
    std::vector<int> ids;
    for (int device = 0; device < options.tp; ++device) { ids.push_back(device); }
    ExecutionContext execution(ids);
    auto model = gl::materialize_model(std::move(plan), execution);
    if (!model->weights().dflash2) { throw std::runtime_error("the drafter was not bound"); }
    const gl::execution::Parameters parameters(*model, 0);
    std::unique_ptr<const gl::execution::Parameters> peer;
    if (options.tp == 2) { peer = std::make_unique<const gl::execution::Parameters>(*model, 1); }
    Runner runner(options, parameters, peer.get(), execution);

    std::vector<Prompt> prompts = options.prompts;
    if (prompts.empty()) {
        Prompt fixed{"synthetic", {}};
        for (std::uint32_t i = 0; i < 40; ++i) {
            fixed.ids.push_back(TokenId((i * 37U + 11U) % 997U));
        }
        prompts.push_back(fixed);
    }
    nlohmann::json report = nlohmann::json::array();
    int failures          = 0;
    for (const auto& prompt : prompts) {
        const Generation reference = runner.generate(prompt, 0);
        std::printf("%s: %zu prompt tokens, %zu greedy tokens without the drafter (%.2f s)\n",
                    prompt.name.c_str(), prompt.ids.size(), reference.tokens.size(),
                    reference.seconds);
        for (const std::uint32_t K : options.drafts) {
            const Generation drafted = runner.generate(prompt, K);
            std::size_t first        = 0;
            while (first < reference.tokens.size() && first < drafted.tokens.size() &&
                   reference.tokens[first] == drafted.tokens[first]) {
                ++first;
            }
            const bool same = drafted.tokens == reference.tokens;
            const double per_round =
                drafted.rounds ? double(drafted.accepted) / double(drafted.rounds) : 0.0;
            const double rate =
                drafted.drafted ? double(drafted.accepted) / double(drafted.drafted) : 0.0;
            std::printf("  K %2u: %s, %llu rounds, %.3f accepted drafts per round (%.3f tokens), "
                        "%.3f per drafted token (%.2f s)\n",
                        K, same ? "same tokens" : "DIFFERENT tokens",
                        static_cast<unsigned long long>(drafted.rounds), per_round, per_round + 1.0,
                        rate, drafted.seconds);
            if (!same) {
                std::printf("    first difference at generated token %zu\n", first);
                ++failures;
            }
            report.push_back({{"prompt", prompt.name},
                              {"K", K},
                              {"same", same},
                              {"first_difference", same ? -1 : std::int64_t(first)},
                              {"tokens", drafted.tokens.size()},
                              {"rounds", drafted.rounds},
                              {"drafted", drafted.drafted},
                              {"accepted", drafted.accepted},
                              {"accepted_per_round", per_round},
                              {"reference", reference.tokens},
                              {"generated", drafted.tokens}});
        }
    }
    if (!options.json.empty()) { std::ofstream(options.json) << report.dump(1) << '\n'; }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options options;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            const auto value = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument(arg + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--artifact") {
                options.artifact = value();
            } else if (arg == "--tp") {
                options.tp = std::stoi(value());
            } else if (arg == "--prompt") {
                options.prompts.push_back(read_prompt(value()));
            } else if (arg == "--max-new") {
                options.max_new = static_cast<std::uint32_t>(std::stoul(value()));
            } else if (arg == "--draft-tokens") {
                options.drafts.clear();
                std::stringstream list(value());
                for (std::string item; std::getline(list, item, ',');) {
                    options.drafts.push_back(static_cast<std::uint32_t>(std::stoul(item)));
                }
            } else if (arg == "--eager") {
                options.graph = false;
            } else if (arg == "--json") {
                options.json = value();
            } else {
                std::cerr << "usage: --artifact PATH [--tp 1|2] [--prompt FILE]... [--max-new N] "
                             "[--draft-tokens K,...] [--eager] [--json OUT]\n";
                return 2;
            }
        }
        if (options.artifact.empty()) {
            std::cout
                << "SKIP: supply --artifact (a Glimmer artifact with the dflash2 component)\n";
            return 77;
        }
        if (options.max_new < 2 || options.drafts.empty() ||
            std::any_of(
                options.drafts.begin(), options.drafts.end(),
                [](std::uint32_t K) { return K == 0 || K > 15; })) {
            throw std::invalid_argument("--max-new takes at least 2, --draft-tokens 1..15");
        }
        const int failures = run(options);
        if (failures == 77) { return 77; }
        std::cout << (failures ? "FAIL" : "OK")
                  << " glimmer speculative rounds against greedy decoding, tp " << options.tp
                  << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
