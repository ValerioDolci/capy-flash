// How a Glimmer prompt is cut into calls (prompt_call) and a call into slices (prefill_slices),
// over every length (CPU only): the slices are consecutive, start on the columns where the Ops'
// token tiles do and are never narrow enough to change an Op's route, and their exchange lanes hold
// them; the calls of a prompt read it once, are never more than its scheduler quanta count, put a
// token in a narrow call (up to 16 columns, whose bits are their own) at every prefill chunk and
// beside every load or at none, and beside every load are pieces of the calls of the lone prompt,
// whose tokens they carry.

#include "models/glimmer/execution/forward.h"
#include "models/glimmer/program/program_impl.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace exec = ninfer::models::glimmer::execution;
namespace gl   = ninfer::models::glimmer::detail;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    if (++failures <= 20) { std::cerr << "FAIL: " << what << '\n'; }
}

void slices() {
    constexpr std::int32_t kWidest = 9000;
    const auto lanes               = exec::prefill_slice_widths(kWidest);
    std::array<std::int32_t, exec::kMaxPrefillSlices> reached{};
    for (std::int32_t len = 1; len <= kWidest; ++len) {
        const std::string what         = "slices of " + std::to_string(len);
        const exec::PrefillSlices plan = exec::prefill_slices(len);
        check((plan.count == 0) == (len < 768), what + ": whole or cut");
        std::int32_t next = 0, narrowest = len, widest = 0;
        for (std::int32_t i = 0; i < plan.count; ++i) {
            const std::int32_t columns = plan.columns(i, len);
            check(next % 128 == 0, what + ": a slice starts inside a token tile");
            check(columns <= lanes[std::size_t(i)], what + ": wider than its lane");
            reached[std::size_t(i)] = std::max(reached[std::size_t(i)], columns);
            narrowest               = std::min(narrowest, columns);
            widest                  = std::max(widest, columns);
            next += columns;
        }
        check(plan.count == 0 || next == len, what + ": not the whole chunk");
        check(plan.count == 0 || (plan.count >= 2 && plan.count <= exec::kMaxPrefillSlices &&
                                  narrowest >= exec::kMinPrefillSlice),
              what + ": count or width");
        check(len > 8192 || widest < 1536, what + ": a slice of " + std::to_string(widest));
    }
    check(reached == lanes, "a lane is wider than its widest slice");
    for (const std::int32_t chunk : {2048, 4096, 8192}) {
        const exec::PrefillSlices plan = exec::prefill_slices(chunk);
        check(plan.width == 1024 && plan.count == chunk / 1024,
              "a full chunk of " + std::to_string(chunk) + " is not cut every 1024 columns");
    }
}

void calls() {
    constexpr std::uint32_t kUnit = gl::kSharedPrefillTokens;

    struct Load {
        bool alone;   // whether no other lane runs at the prompt's first call
        bool changes; // whether that changes after every call
    };

    for (std::uint32_t prompt = 1; prompt <= 5 * kUnit; ++prompt) {
        std::optional<std::uint32_t> narrow; // the last tokens, read by a call of up to 16
        for (const std::uint32_t chunk : {1024U, 1500U, kUnit, 3072U, 4096U, 6144U, 8192U}) {
            std::vector<std::uint32_t> lone; // where the calls end when no other lane ever runs
            for (const Load& load :
                 {Load{true, false}, Load{false, false}, Load{true, true}, Load{false, true}}) {
                const std::string what = std::to_string(prompt) + " tokens in chunks of " +
                                         std::to_string(chunk) + (load.alone ? " alone" : "") +
                                         (load.changes ? ", then not" : "");
                const bool first   = lone.empty();
                std::uint32_t read = 0, made = 0, tail = 0, from = 0;
                std::size_t at = 0; // the lone call that starts at `from`
                for (bool alone = load.alone; read < prompt; alone = alone != load.changes) {
                    const auto [tokens, route] = gl::prompt_call(read, prompt - read, chunk, alone);
                    check(tokens > 0 && tokens <= chunk && tokens <= prompt - read,
                          what + ": a call outside the prompt or the chunk");
                    check(alone || tokens <= kUnit, what + ": a wide call beside other lanes");
                    if (tokens == 0) { return; }
                    read += tokens;
                    ++made;
                    if (tokens <= gl::kMaxRoundWidth) { tail = tokens; }
                    if (first) { lone.push_back(read); }
                    check(at < lone.size() && read <= lone[at] && route == lone[at] - from,
                          what +
                              ": a call is not a piece of the lone prompt's, or not of its route");
                    if (at < lone.size() && read == lone[at]) { from = lone[at++]; }
                }
                const std::uint32_t quantum = std::min(chunk, kUnit);
                check(made <= (prompt + quantum - 1U) / quantum, what + ": more calls than quanta");
                if (chunk >= kUnit) {
                    check(tail == narrow.value_or(tail),
                          what + ": the narrow call depends on the chunk or on the load");
                    narrow = tail;
                }
            }
        }
    }
    check(gl::prompt_call(0, 9000, 4096, true).tokens == 4096 &&
              gl::prompt_call(0, 9000, 1024, true).tokens == 1024,
          "a full call is the prefill chunk");
}

} // namespace

int main() {
    slices();
    calls();
    if (failures != 0) {
        std::cerr << failures << " failures\n";
        return 1;
    }
    std::cout << "Glimmer prefill slices: every length up to 9000 columns\n";
    return 0;
}
