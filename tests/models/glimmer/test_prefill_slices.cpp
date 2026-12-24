// How a Glimmer prompt is cut into calls (prompt_call) and a call into slices (prefill_slices),
// over every length (CPU only): the slices are consecutive, start on the columns where the Ops'
// token tiles do and are never narrow enough to change an Op's route, and their exchange lanes hold
// them; the calls of a prompt read it once, are never more than its scheduler quanta count, and put
// a token in a narrow call (up to 16 columns, whose bits are their own) at every prefill chunk and
// beside every load or at none.

#include "models/glimmer/execution/forward.h"
#include "models/glimmer/program/program_impl.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>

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
    for (std::uint32_t prompt = 1; prompt <= 5 * kUnit; ++prompt) {
        // The tokens at the end of the prompt that a narrow call reads.
        const auto narrow = [&](std::uint32_t chunk, bool alone, bool changes) {
            const std::string what = std::to_string(prompt) + " tokens in chunks of " +
                                     std::to_string(chunk) + (alone ? " alone" : "");
            std::uint32_t read = 0, made = 0, tail = 0;
            while (read < prompt) {
                const std::uint32_t tokens = gl::prompt_call(prompt - read, chunk, alone);
                check(tokens > 0 && tokens <= chunk && tokens <= prompt - read,
                      what + ": a call outside the prompt or the chunk");
                check(alone || tokens <= kUnit, what + ": a wide call beside other lanes");
                if (tokens == 0) { break; }
                read += tokens;
                ++made;
                if (tokens <= gl::kMaxRoundWidth) { tail = tokens; }
                alone = alone != changes;
            }
            const std::uint32_t quantum = std::min(chunk, kUnit);
            check(made <= (prompt + quantum - 1U) / quantum, what + ": more calls than quanta");
            return tail;
        };
        const std::uint32_t expected = narrow(kUnit, true, false);
        for (const std::uint32_t chunk : {3072U, 4096U, 6144U, 8192U}) {
            for (const bool alone : {true, false}) {
                for (const bool changes : {true, false}) {
                    check(narrow(chunk, alone, changes) == expected,
                          std::to_string(prompt) + " tokens: the narrow call depends on the chunk");
                }
            }
        }
    }
    check(gl::prompt_call(9000, 4096, true) == 4096 && gl::prompt_call(9000, 1024, true) == 1024,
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
