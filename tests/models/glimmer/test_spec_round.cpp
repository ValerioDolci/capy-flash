// Glimmer speculative decoding with the DFlash2 drafter against decoding without it, through the
// Program's execution: for each prompt, an execution without a drafter generates N tokens (prefill,
// then decode steps); then for each K an execution with the artifact's drafter generates them in
// verification rounds (speculate(), each round verifying up to K proposals within the N tokens).
// The tokens must be the same, and the rounds' acceptance is reported (accepted drafts per round,
// and per drafted token). Each execution is created alone and destroyed before the next.
//
// The tokens are greedy; with --seeds, also sampled for each seed (temperature 1, top-k 64, top-p
// 0.95), where every K runs three times: with the drafts drawn by the text's noise, by argmax and
// by the text's noise at 0.7 times the temperature (the switches of
// program/speculative/draft_draw.h). All of them must write the tokens of the execution without a
// drafter; the ratio of their rounds is what a draw is worth.
//
// With --adaptive the rounds are those of --adaptive-draft 15: the drafter proposes K drafts or 15,
// and each round verifies as many of them as its price and its extent leave, both changed from
// round to round so that both blocks and every width take turns.
//
// With --rows B,B,... instead, B sequences (2..4) of one execution of four lanes take their rounds
// together, for the largest K of --draft-tokens; every fifth step is an ordinary one of them all
// (it feeds the drafter). This runs twice: with two of the rows sampled and with all of them at
// temperature 1, each with its own seed, whose noise its drafts are drawn with. Every sequence must
// generate the tokens it generates alone without a drafter and, while all B write, accept in
// every round what it accepts alone in rounds of as many drafts. Last, four sequences that start
// and end at different times, so that the rows and the drafts of the rounds go up and down.
//
// The drafter finds its candidates through its screen of the output head; with --whole-head from
// every row of it, as where the startup's memory has no room for the screen.
//
// Usage: --artifact PATH [--tp 1|2] [--prompt FILE]... [--max-new N] [--draft-tokens K,K,...]
//        [--adaptive] [--rows B,B,...] [--seeds S,S,...] [--no-greedy] [--eager] [--whole-head]
//        [--require-p2p|--no-tp-p2p] [--json OUT] [--lora FILE] (with that adapter on the text
//        layers; the drafter has none)
// A prompt file is a JSON object with "ids" (the token ids, e.g. tools/ref_gl prompts) or a list
// of ids; without one, a fixed synthetic prompt (with --rows, one per row). Without an artifact, or
// with an artifact without the dflash2 component, it skips (77). At tp 2 --require-p2p applies the
// production peer-access entry point before loading and skips (77) when direct access is
// unavailable, --no-tp-p2p exercises the configured-off route, and both assert the selected
// transport and that captured rounds use the mailbox.

#include "artifact/reader.h"
#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/load.h"
#include "models/glimmer/load/lora.h"
#include "models/glimmer/program/execution.h"
#include "models/glimmer/program/program_impl.h"
#include "models/glimmer/program/speculative/shape.h"
#include "models/require_peer_access.h"
#include "ninfer/ops/allreduce.h"

#include <nlohmann/json.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <span>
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
    std::vector<std::uint32_t> rows;
    std::vector<std::uint64_t> seeds;
    bool greedy      = true;
    bool graph       = true;
    bool adaptive    = false;
    bool screen      = true;
    bool require_p2p = false;
    bool no_tp_p2p   = false;
    std::filesystem::path json;
    LoraOptions lora;
};

// How the drafter draws: the values of the two switches (null: unset, the default).
struct Draw {
    const char* name;
    const char* draw        = nullptr;
    const char* temperature = nullptr;

    void select() const {
        const auto set = [](const char* variable, const char* value) {
            if (value != nullptr) {
                setenv(variable, value, 1);
            } else {
                unsetenv(variable);
            }
        };
        set("NINFER_GLIMMER_DRAFT_DRAW", draw);
        set("NINFER_GLIMMER_DRAFT_TEMPERATURE", temperature);
    }
};

struct Generation {
    std::vector<TokenId> tokens;
    std::uint64_t rounds = 0, drafted = 0, accepted = 0;
    std::set<std::uint32_t> widths; // the drafts its rounds verified
    double seconds = 0;
};

// The price of adaptive round `i`, and the drafts it may verify: free columns with an extent that
// steps through the widths, then the K of the short block or all of the long one, at prices from
// nearly free to too dear for more than the narrowest round.
constexpr std::uint32_t kAdaptiveDrafts = 15;

gl::speculative::WidthPrice price_of(std::uint64_t i) {
    constexpr std::array<double, 5> kColumn{0.01, 0.1, 0.3, 0.6, 5.0};
    return {.token_ms = 1.0, .column_ms = i % 2 == 0 ? 0.0 : kColumn[i / 2 % kColumn.size()]};
}

std::uint32_t extent_of(std::uint64_t i, std::uint32_t K) {
    if (i % 2 == 0) { return std::uint32_t(i / 2 % kAdaptiveDrafts) + 1U; }
    return i % 4 == 1 ? K : kAdaptiveDrafts;
}

void require_transport_status(const gl::detail::ProgramExecution& run,
                              const ExecutionContext& execution, bool graph) {
    if (execution.tp != 2) { return; }
    const std::string expected_eager =
        execution.peer_access ? "direct peer copies" : "pinned host exchange";
    const std::string expected_prefill =
        execution.peer_access ? "direct peer lanes + slices" : "pinned host lanes + slices";
    const gl::TpTransportStatus status   = run.tp_transport();
    const std::string expected_transport = graph ? "mailbox" : expected_eager;
    if (status.eager_transport != expected_eager || status.prefill_overlap != expected_prefill ||
        status.transport != expected_transport) {
        throw std::runtime_error(
            "transport status does not match peer_access=" + std::to_string(execution.peer_access) +
            ": eager='" + status.eager_transport + "' prefill='" + status.prefill_overlap +
            "' transport='" + status.transport + "'");
    }
}

class Runner {
public:
    Runner(const Options& options, const gl::execution::Parameters& parameters,
           const gl::execution::Parameters* peer, ExecutionContext& execution)
        : options_(options), parameters_(parameters), peer_(peer), execution_(execution) {}

    // N tokens after `prompt`: decode steps without a drafter (K = 0), rounds with it.
    Generation generate(const Prompt& prompt, std::uint32_t K,
                        const ResolvedSamplingParameters& sampling) {
        const auto context = std::uint32_t(prompt.ids.size()) + options_.max_new + 32U;
        EngineOptions engine;
        engine.tp                    = options_.tp;
        engine.max_context           = context;
        engine.max_concurrency       = 1;
        engine.prefill_chunk         = 1024;
        engine.context_cache.enabled = false;
        engine.use_cuda_graph        = options_.graph;
        if (K > 0) {
            engine.speculative.backend         = SpeculativeBackend::DFlash2;
            engine.speculative.draft_tokens    = K;
            engine.speculative.adaptive_drafts = options_.adaptive ? kAdaptiveDrafts : 0U;
        }
        auto layout = gl::detail::plan_sequence_layout(parameters_, peer_, engine);
        if (K > 0 && options_.screen) { layout.take_head_screen(); }
        auto run = gl::detail::make_program_execution(parameters_, peer_, layout, execution_);
        require_transport_status(*run, execution_, options_.graph);
        if (run->draft_tokens() != K) {
            throw std::runtime_error("the execution has " + std::to_string(run->draft_tokens()) +
                                     " drafts per round, not " + std::to_string(K));
        }
        Generation out;
        const auto begin = Clock::now();
        run->reset(0);
        std::uint32_t executed = 0;
        const std::uint32_t n  = std::uint32_t(prompt.ids.size());
        for (std::uint32_t first = 0; first < n;) {
            const std::uint32_t width = std::min(engine.prefill_chunk, n - first);
            const auto chosen =
                run->prefill(0, std::span<const TokenId>(prompt.ids).subspan(first, width), first,
                             first + width == n ? &sampling : nullptr);
            first += width;
            executed = first;
            if (chosen) { out.tokens.push_back(*chosen); }
        }
        while (out.tokens.size() < options_.max_new) {
            const auto remaining = options_.max_new - std::uint32_t(out.tokens.size());
            if (K == 0) {
                const std::vector<TokenId> last{out.tokens.back()};
                out.tokens.push_back(run->decode(0, last, executed, sampling, out.tokens));
                executed += 1;
                continue;
            }
            const std::uint32_t most =
                std::min(options_.adaptive ? extent_of(out.rounds, K) : K, remaining - 1U);
            std::uint32_t extent = most;
            const gl::detail::RoundRow row{
                .lane      = 0,
                .anchor    = out.tokens.back(),
                .frontier  = executed,
                .extent    = most,
                .select    = &sampling,
                .generated = out.tokens,
                .price = options_.adaptive ? price_of(out.rounds) : gl::speculative::WidthPrice{},
                .verified = &extent};
            const auto licensed = run->speculate({&row, 1}).front();
            if (extent > most || licensed.empty() || licensed.size() > extent + 1U) {
                throw std::runtime_error("a round licensed an invalid count");
            }
            out.widths.insert(extent);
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

// One sequence of a row test: its answer so far and what each of its steps gave (0: an ordinary
// step, else the licensed tokens of a round).
struct Row {
    const Prompt* prompt = nullptr;
    ResolvedSamplingParameters sampling;
    std::uint32_t wanted = 0;
    std::uint32_t starts = 0; // the group's step before which it starts
    std::vector<TokenId> tokens;
    std::vector<std::uint32_t> steps;
    std::uint32_t executed = 0;

    [[nodiscard]] bool writes() const { return !tokens.empty() && tokens.size() < wanted; }
};

// Every row at temperature 1 with a seed of its own (`all`), or rows 1 and 3 sampled, row 3 with
// penalties too.
[[nodiscard]] ResolvedSamplingParameters row_sampling(std::size_t row, bool all) {
    ResolvedSamplingParameters out;
    if (all) { return {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F, .seed = 7000 + 13 * row}; }
    if (row % 2 == 0) { return out; }
    out.temperature = 0.7F;
    out.top_p       = 0.95F;
    out.seed        = 1000 + row;
    if (row == 3) { out.presence_penalty = 0.3F; }
    return out;
}

class RowRunner {
public:
    static constexpr std::uint32_t kOrdinary = 5; // every fifth step

    RowRunner(const Options& options, const gl::execution::Parameters& parameters,
              const gl::execution::Parameters* peer, ExecutionContext& execution,
              std::uint32_t context, std::uint32_t lanes, std::uint32_t K) {
        EngineOptions engine;
        engine.tp                    = options.tp;
        engine.max_context           = context;
        engine.max_concurrency       = lanes;
        engine.prefill_chunk         = 1024;
        engine.context_cache.enabled = false;
        engine.use_cuda_graph        = options.graph;
        if (K > 0) {
            // Ordinary steps feed the drafter also at one lane.
            engine.speculative.backend      = SpeculativeBackend::Auto;
            engine.speculative.draft_tokens = K;
        }
        auto layout = gl::detail::plan_sequence_layout(parameters, peer, engine);
        if (K > 0 && options.screen) { layout.take_head_screen(); }
        if (lanes > 1) { layout.pool_pages = lanes * ((context + 63U) / 64U); }
        run_ = gl::detail::make_program_execution(parameters, peer, layout, execution);
        require_transport_status(*run_, execution, options.graph);
        lanes_   = lanes;
        context_ = context;
        drafts_  = K;
    }

    // Runs `rows` to their ends, the ones that write together, row b on lane lanes - 1 - b.
    void run(std::vector<Row>& rows) {
        const auto lane_of = [&](std::size_t b) { return lanes_ - 1U - std::uint32_t(b); };
        for (std::uint32_t step = 0;; ++step) {
            std::vector<std::size_t> writing;
            bool waiting = false;
            for (std::size_t b = 0; b < rows.size(); ++b) {
                if (rows[b].tokens.empty() && step >= rows[b].starts) {
                    start(rows[b], lane_of(b));
                }
                waiting = waiting || rows[b].tokens.empty();
                if (rows[b].writes()) { writing.push_back(b); }
            }
            if (writing.empty()) {
                if (!waiting) { break; }
                continue;
            }
            if (drafts_ == 0 || step % kOrdinary == kOrdinary - 1U) {
                ordinary(rows, writing, lane_of);
                continue;
            }
            const std::uint32_t K = gl::speculative::round_drafts(drafts_, writing.size());
            std::vector<gl::detail::RoundRow> round;
            for (const std::size_t b : writing) {
                const Row& row = rows[b];
                round.push_back(
                    {.lane      = lane_of(b),
                     .anchor    = row.tokens.back(),
                     .frontier  = row.executed,
                     .extent    = std::min(K, row.wanted - std::uint32_t(row.tokens.size()) - 1U),
                     .select    = &row.sampling,
                     .generated = row.tokens});
            }
            const auto licensed = run_->speculate(round);
            for (std::size_t i = 0; i < writing.size(); ++i) {
                Row& row = rows[writing[i]];
                row.tokens.insert(row.tokens.end(), licensed[i].begin(), licensed[i].end());
                row.executed += std::uint32_t(licensed[i].size());
                row.steps.push_back(std::uint32_t(licensed[i].size()));
            }
        }
        for (std::size_t b = 0; b < rows.size(); ++b) { run_->release(lane_of(b)); }
    }

private:
    void start(Row& row, std::uint32_t lane) {
        run_->reset(lane);
        if (lanes_ > 1 && !run_->map_lane(lane, context_)) {
            throw std::runtime_error("the pool cannot map a lane");
        }
        const std::vector<TokenId>& ids = row.prompt->ids;
        for (std::uint32_t first = 0; first < ids.size();) {
            const std::uint32_t width = std::min<std::uint32_t>(1024, ids.size() - first);
            const auto chosen =
                run_->prefill(lane, std::span<const TokenId>(ids).subspan(first, width), first,
                              first + width == ids.size() ? &row.sampling : nullptr);
            first += width;
            row.executed = first;
            if (chosen) { row.tokens.push_back(*chosen); }
        }
    }

    template <class LaneOf>
    void ordinary(std::vector<Row>& rows, const std::vector<std::size_t>& writing,
                  const LaneOf& lane_of) {
        std::vector<std::uint32_t> lanes, positions;
        std::vector<TokenId> tokens;
        std::vector<const ResolvedSamplingParameters*> select;
        std::vector<std::span<const TokenId>> generated;
        for (const std::size_t b : writing) {
            lanes.push_back(lane_of(b));
            tokens.push_back(rows[b].tokens.back());
            positions.push_back(rows[b].executed);
            select.push_back(&rows[b].sampling);
            generated.emplace_back(rows[b].tokens);
        }
        const std::vector<TokenId> next =
            run_->decode_rows(lanes, tokens, positions, select, generated);
        for (std::size_t i = 0; i < writing.size(); ++i) {
            Row& row = rows[writing[i]];
            row.tokens.push_back(next[i]);
            row.executed += 1U;
            row.steps.push_back(0);
        }
    }

    std::unique_ptr<gl::detail::ProgramExecution> run_;
    std::uint32_t lanes_ = 1, context_ = 0, drafts_ = 0;
};

// The rounds of several rows (see the top), all of them sampled or two. Returns the failures.
int run_rows(const Options& options, const gl::execution::Parameters& parameters,
             const gl::execution::Parameters* peer, ExecutionContext& execution, bool all_sampled) {
    std::printf("%s\n", all_sampled ? "every row at temperature 1:" : "rows 1 and 3 sampled:");
    constexpr std::size_t kLanes = 4;
    std::vector<Prompt> prompts  = options.prompts;
    for (std::size_t b = prompts.size(); b < kLanes; ++b) {
        Prompt fixed{"synthetic " + std::to_string(b), {}};
        for (std::uint32_t i = 0; i < 40U + 7U * b; ++i) {
            fixed.ids.push_back(TokenId((i * 37U + 11U + 101U * b) % 997U));
        }
        prompts.push_back(fixed);
    }
    std::size_t longest = 0;
    for (std::size_t b = 0; b < kLanes; ++b) { longest = std::max(longest, prompts[b].ids.size()); }
    const auto context    = std::uint32_t(longest) + options.max_new + 32U;
    const std::uint32_t K = *std::max_element(options.drafts.begin(), options.drafts.end());
    const auto runner     = [&](std::uint32_t lanes, std::uint32_t drafts) {
        return std::make_unique<RowRunner>(options, parameters, peer, execution, context, lanes,
                                               drafts);
    };
    const auto row = [&](std::size_t b) {
        Row out;
        out.prompt   = &prompts[b];
        out.sampling = row_sampling(b, all_sampled);
        out.wanted   = options.max_new;
        return out;
    };
    const auto alone = [&](std::uint32_t drafts) {
        std::vector<Row> out;
        const auto one = runner(1, drafts);
        for (std::size_t b = 0; b < kLanes; ++b) {
            std::vector<Row> rows{row(b)};
            one->run(rows);
            out.push_back(std::move(rows[0]));
        }
        return out;
    };
    const std::vector<Row> reference = alone(0);
    int failures                     = 0;
    const auto same_tokens           = [&](const std::string& what, const std::vector<Row>& rows) {
        for (std::size_t b = 0; b < rows.size(); ++b) {
            const std::vector<TokenId>& got = rows[b].tokens;
            const auto& expected            = reference[b].tokens;
            const std::size_t n             = std::min(got.size(), expected.size());
            const auto first =
                std::mismatch(got.begin(), got.begin() + std::ptrdiff_t(n), expected.begin())
                    .first -
                got.begin();
            if (got.size() == rows[b].wanted && std::size_t(first) == got.size()) { continue; }
            std::printf("  %s, row %zu (%s): DIFFERENT tokens from %td on\n", what.c_str(), b,
                                  rows[b].prompt->name.c_str(), first);
            ++failures;
        }
    };
    std::vector<std::vector<Row>> single(kLanes + 1U);
    for (const std::uint32_t B : options.rows) {
        single[B] = alone(gl::speculative::round_drafts(K, B));
        same_tokens("alone with " + std::to_string(gl::speculative::round_drafts(K, B)) + " drafts",
                    single[B]);
    }
    const auto group = runner(std::uint32_t(kLanes), K);
    for (const std::uint32_t B : options.rows) {
        std::vector<Row> rows;
        for (std::size_t b = 0; b < B; ++b) { rows.push_back(row(b)); }
        group->run(rows);
        const std::string what = std::to_string(B) + " rows";
        same_tokens(what, rows);
        std::size_t all = ~std::size_t{0};
        for (const Row& r : rows) { all = std::min(all, r.steps.size()); }
        std::uint64_t rounds = 0, accepted = 0;
        for (std::size_t b = 0; b < B; ++b) {
            const auto& got     = rows[b].steps;
            const auto& one     = single[B][b].steps;
            const std::size_t n = std::min(all, one.size());
            const auto first =
                std::mismatch(got.begin(), got.begin() + std::ptrdiff_t(n), one.begin()).first -
                got.begin();
            if (std::size_t(first) != all) {
                std::printf("  %s, row %zu: step %td accepts otherwise than alone\n", what.c_str(),
                            b, first);
                ++failures;
            }
            for (std::size_t i = 0; i < all; ++i) {
                rounds += got[i] > 0 ? 1U : 0U;
                accepted += got[i] > 0 ? got[i] - 1U : 0U;
            }
        }
        std::printf("%s of %u drafts: %zu steps together, %.3f accepted drafts per row and round\n",
                    what.c_str(), gl::speculative::round_drafts(K, B), all,
                    rounds > 0 ? double(accepted) / double(rounds) : 0.0);
        if (rounds == 0 || accepted == 0) {
            std::printf("  %s: nothing accepted, nothing tested\n", what.c_str());
            ++failures;
        }
    }
    std::vector<Row> rows;
    for (std::size_t b = 0; b < kLanes; ++b) {
        rows.push_back(row(b));
        rows[b].starts = std::uint32_t(4 * b);
        rows[b].wanted = options.max_new - std::uint32_t(b == 1 ? options.max_new / 2 : 3 * b);
    }
    group->run(rows);
    same_tokens("rows that come and go", rows);
    return failures;
}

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
    if (options.tp == 2) {
        if (options.require_p2p) {
            const int skip = test::require_direct_peer_access(execution);
            if (skip != 0) { return skip; }
        } else if (options.no_tp_p2p) {
            execution.peer_access = false;
        } else {
            execution.peer_access = ops::enable_peer_access(execution);
        }
    }
    auto model = gl::materialize_model(std::move(plan), execution);
    if (!model->weights().dflash2) { throw std::runtime_error("the drafter was not bound"); }
    std::optional<gl::loading::Lora> lora;
    if (!options.lora.path.empty()) {
        lora = gl::loading::load_lora(options.lora, model->config().text, options.tp);
    }
    const gl::loading::Lora* const adapter = lora ? &*lora : nullptr;
    const gl::execution::Parameters parameters(*model, 0, adapter);
    std::unique_ptr<const gl::execution::Parameters> peer;
    if (options.tp == 2) {
        peer = std::make_unique<const gl::execution::Parameters>(*model, 1, adapter);
    }
    if (!options.rows.empty()) {
        return run_rows(options, parameters, peer.get(), execution, false) +
               run_rows(options, parameters, peer.get(), execution, true);
    }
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
    // One prompt with one sampling: the tokens without the drafter, then every K and draw.
    const auto compare = [&](const Prompt& prompt, const std::string& how,
                             const ResolvedSamplingParameters& sampling,
                             const std::vector<Draw>& draws) {
        Draw{"default"}.select();
        const Generation reference = runner.generate(prompt, 0, sampling);
        std::printf("%s, %s: %zu prompt tokens, %zu tokens without the drafter (%.2f s)\n",
                    prompt.name.c_str(), how.c_str(), prompt.ids.size(), reference.tokens.size(),
                    reference.seconds);
        for (const std::uint32_t K : options.drafts) {
            for (const Draw& draw : draws) {
                draw.select();
                const Generation drafted = runner.generate(prompt, K, sampling);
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
                std::printf("  K %2u, %s: %s, %llu rounds, %.3f accepted drafts per round (%.3f "
                            "tokens), %.3f per drafted token (%.2f s)\n",
                            K, draw.name, same ? "same tokens" : "DIFFERENT tokens",
                            static_cast<unsigned long long>(drafted.rounds), per_round,
                            per_round + 1.0, rate, drafted.seconds);
                if (!same) {
                    std::printf("    first difference at generated token %zu\n", first);
                    ++failures;
                }
                if (options.adaptive) {
                    std::printf("    rounds of");
                    for (const std::uint32_t width : drafted.widths) { std::printf(" %u", width); }
                    std::printf(" drafts\n");
                    if (drafted.widths.size() < 2) { ++failures; }
                }
                report.push_back({{"prompt", prompt.name},
                                  {"sampling", how},
                                  {"draw", draw.name},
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
    };
    for (const auto& prompt : prompts) {
        if (options.greedy) { compare(prompt, "greedy", {}, {{"argmax"}}); }
        for (const std::uint64_t seed : options.seeds) {
            compare(prompt, "seed " + std::to_string(seed),
                    {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F, .seed = seed},
                    {{"shared noise"},
                     {"argmax", "argmax"},
                     {"shared noise at 0.7 T", nullptr, "0.7"}});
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
            } else if (arg == "--draft-tokens" || arg == "--rows") {
                auto& values = arg == "--rows" ? options.rows : options.drafts;
                values.clear();
                std::stringstream list(value());
                for (std::string item; std::getline(list, item, ',');) {
                    values.push_back(static_cast<std::uint32_t>(std::stoul(item)));
                }
            } else if (arg == "--seeds") {
                std::stringstream list(value());
                for (std::string item; std::getline(list, item, ',');) {
                    options.seeds.push_back(std::stoull(item));
                }
            } else if (arg == "--no-greedy") {
                options.greedy = false;
            } else if (arg == "--adaptive") {
                options.adaptive = true;
            } else if (arg == "--eager") {
                options.graph = false;
            } else if (arg == "--whole-head") {
                options.screen = false;
            } else if (arg == "--require-p2p") {
                options.require_p2p = true;
            } else if (arg == "--no-tp-p2p") {
                options.no_tp_p2p = true;
            } else if (arg == "--json") {
                options.json = value();
            } else if (arg == "--lora") {
                options.lora.path = value();
            } else {
                std::cerr << "usage: --artifact PATH [--tp 1|2] [--prompt FILE]... [--max-new N] "
                             "[--draft-tokens K,...] [--adaptive] [--rows B,...] [--seeds S,...] "
                             "[--no-greedy] [--eager] [--whole-head] [--require-p2p|--no-tp-p2p] "
                             "[--json OUT] [--lora FILE]\n";
                return 2;
            }
        }
        if (options.artifact.empty()) {
            std::cout
                << "SKIP: supply --artifact (a Glimmer artifact with the dflash2 component)\n";
            return 77;
        }
        if (options.require_p2p && options.no_tp_p2p) {
            throw std::invalid_argument("--require-p2p and --no-tp-p2p are exclusive");
        }
        if ((options.require_p2p || options.no_tp_p2p) && options.tp != 2) {
            throw std::invalid_argument("--require-p2p and --no-tp-p2p require --tp 2");
        }
        if (options.max_new < 2 || options.drafts.empty() ||
            std::any_of(
                options.drafts.begin(), options.drafts.end(),
                [](std::uint32_t K) { return K == 0 || K > 15; })) {
            throw std::invalid_argument("--max-new takes at least 2, --draft-tokens 1..15");
        }
        if (std::any_of(options.rows.begin(), options.rows.end(),
                        [](std::uint32_t B) { return B < 2 || B > gl::speculative::kMaxRows; }) ||
            (!options.rows.empty() && options.max_new < 24)) {
            throw std::invalid_argument("--rows takes 2..4, with --max-new 24 at least");
        }
        const int failures = run(options);
        if (failures == 77) { return 77; }
        std::cout << (failures ? "FAIL" : "OK")
                  << " glimmer speculative rounds against decoding without a drafter, tp "
                  << options.tp << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
