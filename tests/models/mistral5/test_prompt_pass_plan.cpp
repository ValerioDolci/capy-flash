// The passes and chunks of a prompt (models/mistral5/execution/prompt_pass.h), CPU only: the
// divisions of a few lengths, and random prompts through the loop of ProgramImpl::advance_prefill,
// with rewrite and split frontiers and widths that change from pass to pass (the KV grows over the
// columns the slots lend).

#include "models/mistral5/execution/prompt_pass.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace {

namespace exec = ninfer::models::mistral5::execution;

int failures = 0;

void expect(bool condition, const std::string& what) {
    if (condition) { return; }
    if (++failures <= 20) { std::printf("FAIL %s\n", what.c_str()); }
}

std::string text(const std::vector<std::vector<std::int32_t>>& passes) {
    std::string out;
    for (const auto& pass : passes) {
        out += "[";
        for (const std::int32_t columns : pass) { out += " " + std::to_string(columns); }
        out += " ]";
    }
    return out;
}

// The chunks of every pass of a prompt.
std::vector<std::vector<std::int32_t>> divide(const exec::PassLimits& limits, std::int64_t tokens,
                                              std::vector<std::uint32_t> frontiers = {}) {
    std::vector<std::vector<std::int32_t>> out;
    for (std::int64_t begin = 0; begin < tokens;) {
        const auto pass = exec::next_pass(
            limits, {.begin = begin, .end = tokens, .rewrite_frontiers = frontiers}, tokens);
        if (pass.empty()) {
            expect(false, "a pass without a chunk");
            return out;
        }
        out.emplace_back();
        for (const auto& chunk : pass) { out.back().push_back(chunk.columns); }
        begin = std::int64_t{pass.back().begin} + pass.back().columns;
    }
    return out;
}

void check_divisions() {
    const auto check = [](const char* what, const exec::PassLimits& limits, std::int64_t tokens,
                          const std::vector<std::vector<std::int32_t>>& expected,
                          std::vector<std::uint32_t> frontiers = {}) {
        const auto got = divide(limits, tokens, std::move(frontiers));
        expect(got == expected, std::string(what) + ", " + std::to_string(tokens) +
                                    " tokens: " + text(got) + ", expected " + text(expected));
    };
    const exec::PassLimits one{.widths = {19456, 15360, 12288, 11264}, .arena = 1024, .ranks = 1};
    check("one GPU", one, 700, {{700}});
    check("one GPU", one, 8965, {{8965}});
    check("one GPU", one, 19456, {{19456}});
    check("one GPU", one, 19457, {{9856, 9601}});
    check("one GPU", one, 26005, {{13056, 12949}});
    check("one GPU", one, 32000, {{10752, 10624, 10624}});
    check("one GPU", one, 33000, {{16512}, {16488}});
    check("one GPU", one, 55736, {{13952, 13952}, {13952, 13880}});
    const exec::PassLimits two{.widths = {16384, 16384}, .arena = 2048, .ranks = 2};
    check("two GPUs", two, 2000, {{2000}});
    check("two GPUs", two, 8191, {{8191}});
    check("two GPUs", two, 8192, {{4096, 4096}});
    check("two GPUs", two, 8965, {{4608, 4357}});
    check("two GPUs", two, 16263, {{8192, 8071}});
    check("two GPUs", two, 37304, {{9344, 9344}, {9344, 9272}});
    const exec::PassLimits narrow{.widths = {10240, 10240}, .arena = 2048, .ranks = 2};
    check("seven device layers", narrow, 26005, {{6528, 6528}, {6528, 6421}});
    check("seven device layers", narrow, 55736, {{9344, 9344}, {9344, 9216}, {9344, 9144}});
    // Two shares of 6,528 columns would be single chunks: a whole pass and a rest instead.
    const exec::PassLimits tight{.widths = {8192, 6144}, .arena = 2048, .ranks = 2};
    check("a narrow workspace", tight, 12866, {{6144, 6144}, {578}});
    const exec::PassLimits alone{.widths = {8192}, .arena = 1024, .ranks = 1};
    check("no passes", alone, 20000, {{6784}, {6656}, {6560}});
    // A frontier ends the first chunk early and the second takes what it left; one just after the
    // begin of a long message leaves a narrow chunk of its own.
    check("a frontier", one, 26005, {{12000, 14005}}, {12000});
    check("a frontier", one, 40000, {{100}, {9984, 9984}, {9984, 9948}}, {100});
}

// The steps the scheduler counts for a prompt (context::projected_service_work).
std::uint32_t projected_steps(std::uint32_t tokens, std::vector<std::uint32_t> boundaries,
                              std::uint32_t chunk) {
    std::sort(boundaries.begin(), boundaries.end());
    std::uint32_t steps = 0, begin = 0;
    for (const std::uint32_t boundary : boundaries) {
        if (boundary <= begin || boundary >= tokens) { continue; }
        steps += 1 + (boundary - begin - 1) / chunk;
        begin = boundary;
    }
    return steps + 1 + (tokens - begin - 1) / chunk;
}

void check_pass(const std::vector<exec::PromptChunk>& pass, const exec::PassLimits& limits,
                const exec::PromptRest& prompt) {
    expect(!pass.empty() && pass.size() <= static_cast<std::size_t>(exec::kMaxPassChunks),
           "a pass has one to four chunks");
    if (pass.empty()) { return; }
    std::int64_t next = prompt.begin, columns = 0;
    for (const auto& chunk : pass) {
        expect(chunk.begin == next && chunk.columns > 0, "the chunks follow each other");
        next += chunk.columns;
        columns += chunk.columns;
        expect(chunk.columns <= limits.widths[pass.size() - 1], "a chunk fits a pass of so many");
        expect(pass.size() == 1 || chunk.columns >= exec::kPassChunkColumns,
               "a chunk of a pass of several is wide enough");
        std::vector<std::int32_t> inside;
        bool on_frontier = false;
        for (const std::int64_t frontier : prompt.rewrite_frontiers) {
            if (frontier > chunk.begin && frontier < next) {
                inside.push_back(static_cast<std::int32_t>(frontier) - chunk.begin);
            }
            on_frontier = on_frontier || frontier == next;
        }
        expect(chunk.gdp_restarts == inside, "the recurrence restarts at every frontier inside");
        expect(next == prompt.end || on_frontier || inside.empty(),
               "a chunk with a frontier inside ends on one or where the prompt does");
    }
    expect(next <= prompt.end, "a pass stays before the end and the split frontier");
    expect(pass.size() == 1 || pass.front().columns > limits.arena,
           "the first chunk of a pass runs on the lent workspace");
    expect(columns <= exec::widest_pass(limits.widths), "a pass fits the routing log");
}

void check_random_prompts() {
    std::mt19937 random(20);
    const auto below = [&](std::uint32_t n) { return static_cast<std::uint32_t>(random() % n); };
    for (int run = 0; run < 200000; ++run) {
        const int ranks           = 1 + static_cast<int>(below(2));
        const std::uint32_t arena = 128U << below(6);
        // The planned widths are multiples of 1,024 columns above the arenas'.
        const auto widths = [&] {
            exec::PassWidths out{};
            std::uint32_t width = 1024 * (1 + below(ranks == 1 ? 24 : 16));
            for (int chunks = 1; chunks <= (ranks == 1 ? 4 : 2); ++chunks) {
                if (width <= arena || (chunks > 1 && width < 4096)) { break; }
                out[static_cast<std::size_t>(chunks - 1)] = static_cast<std::int32_t>(width);
                width -= std::min(width, 1024 * below(5));
            }
            return out;
        };
        const std::uint32_t chunk  = 1024 * (8 + below(25));
        const std::uint32_t tokens = 1 + below(below(4) == 0 ? 400000 : 90000);
        std::vector<std::uint32_t> frontiers, splits;
        if (below(3) != 0) {
            const std::uint32_t stretch = 1 + below(below(2) == 0 ? 3000 : 60000);
            for (std::uint32_t at = 1 + below(stretch); at < tokens; at += 1 + below(stretch)) {
                frontiers.push_back(at);
            }
        }
        for (std::uint32_t i = below(4); i > 0; --i) { splits.push_back(1 + below(tokens)); }
        std::sort(splits.begin(), splits.end());
        std::vector<std::uint32_t> boundaries = frontiers;
        boundaries.insert(boundaries.end(), splits.begin(), splits.end());
        const std::uint32_t projected = projected_steps(tokens, boundaries, chunk);

        std::uint32_t steps = 0, cursor = 0;
        exec::PassLimits limits{
            .widths = widths(), .arena = static_cast<std::int32_t>(arena), .ranks = ranks};
        while (cursor < tokens && steps <= projected) {
            const auto split        = std::upper_bound(splits.begin(), splits.end(), cursor);
            const std::uint32_t end = split == splits.end() ? tokens : *split;
            const bool passes       = limits.widths[0] > 0;
            const exec::PrefillStep step =
                exec::prefill_step(cursor, end - cursor, chunk, frontiers, passes);
            ++steps;
            while (cursor < step.begin + step.tokens) {
                const exec::PromptRest prompt{
                    .begin = cursor, .end = end, .rewrite_frontiers = frontiers};
                const std::int64_t most = step.begin + step.tokens - cursor;
                std::int64_t columns    = 0;
                if (passes) {
                    if (limits.widths[0] == 0) {
                        limits.widths[0] = static_cast<std::int32_t>(arena);
                    }
                    const auto pass = exec::next_pass(limits, prompt, most);
                    check_pass(pass, limits, prompt);
                    for (const auto& part : pass) { columns += part.columns; }
                } else {
                    columns =
                        exec::cut_prompt_chunk(prompt, cursor, std::min<std::int64_t>(most, arena))
                            .columns;
                }
                if (columns <= 0 || columns > most) {
                    expect(false, "a call runs no column or too many");
                    return;
                }
                cursor += static_cast<std::uint32_t>(columns);
                if (below(8) == 0) { limits.widths = widths(); }
                if (cursor == end || step.ends_at(cursor)) { break; }
            }
        }
        expect(cursor == tokens && steps <= projected,
               std::to_string(tokens) + " tokens took more steps than the " +
                   std::to_string(projected) + " the scheduler counted");
    }
}

} // namespace

int main() {
    check_divisions();
    check_random_prompts();
    std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
