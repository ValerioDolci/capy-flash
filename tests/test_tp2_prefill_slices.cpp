// The column-slice plan of the sliced tp 2 prefill
// (models/qwen3_5/execution/tp2/prefill_slices.h), host only. The properties the schedule relies
// on: the slices tile the chunk exactly, every boundary is a multiple of 128, no slice is narrower
// than 64 columns, at most eight slices (the split exchange's lanes), and every chunk of at least
// 256 columns gets a plan. The lanes' startup sizes (prefill_lane_columns) hold every half and
// every slice of every chunk up to the prefill chunk, and no more.

#include "models/qwen3_5/execution/tp2/prefill_slices.h"

#include <array>
#include <iostream>
#include <string>

namespace {

using namespace ninfer::models::qwen3_5::execution;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int check_plan(std::int32_t len, const PrefillSlicePlan& plan) {
    const std::string label = "len=" + std::to_string(len);
    if (!plan.usable()) {
        return check(plan.count == 0 && plan.width == 0, label + ": an empty plan is all zero");
    }
    int failures = 0;
    failures += check(plan.count >= 2 && plan.count <= kPrefillSliceMaxCount, label + ": count");
    failures += check(plan.width % kPrefillSliceAlign == 0, label + ": width alignment");
    std::int32_t next = 0;
    for (std::int32_t s = 0; s < plan.count; ++s) {
        const std::int32_t first   = plan.first(s);
        const std::int32_t columns = plan.columns(s, len);
        failures += check(first == next, label + ": slices must be consecutive");
        failures += check(first % kPrefillSliceAlign == 0, label + ": boundary alignment");
        failures += check(columns >= kPrefillSliceMinTail, label + ": narrow slice");
        failures += check(s + 1 == plan.count || columns == plan.width, label + ": inner width");
        failures += check(columns < 2 * plan.width, label + ": last slice too wide");
        next = first + columns;
    }
    failures += check(next == len, label + ": slices must cover the chunk");
    return failures;
}

int check_example(std::int32_t len, std::int32_t width, std::int32_t count) {
    const PrefillSlicePlan plan = prefill_slice_plan(len);
    return check(plan.width == width && plan.count == count,
                 "auto len=" + std::to_string(len) + ": got " + std::to_string(plan.count) + "x" +
                     std::to_string(plan.width) + ", want " + std::to_string(count) + "x" +
                     std::to_string(width));
}

// Every chunk of 1..chunk columns fits the lanes sized for `chunk`, and each lane's size is the
// width of some half or slice (no lane is reserved wider than a chunk uses).
int check_lane_columns(std::int32_t chunk) {
    const auto widest       = prefill_lane_columns(chunk);
    const std::string label = "lanes for chunk " + std::to_string(chunk);
    int failures            = 0;
    std::array<bool, kPrefillSliceMaxCount> attained{};
    const auto fits = [&](std::size_t lane, std::int32_t columns, std::int32_t len) {
        failures +=
            check(columns <= widest[lane], label + ": len=" + std::to_string(len) + " lane " +
                                               std::to_string(lane) + " does not fit");
        attained[lane] = attained[lane] || columns == widest[lane];
    };
    for (std::int32_t len = 1; len <= chunk; ++len) {
        if (const std::int32_t split = prefill_overlap_split(len); split > 0) {
            fits(0, split, len);
            fits(1, len - split, len);
        }
        const PrefillSlicePlan plan = prefill_slice_plan(len);
        for (std::int32_t s = 0; s < plan.count; ++s) {
            fits(static_cast<std::size_t>(s), plan.columns(s, len), len);
        }
    }
    for (std::size_t lane = 0; lane < widest.size(); ++lane) {
        failures += check(attained[lane] || widest[lane] == 0,
                          label + ": lane " + std::to_string(lane) + " wider than any chunk");
    }
    return failures;
}

int check_lane_example(std::int32_t chunk,
                       const std::array<std::int32_t, kPrefillSliceMaxCount>& want) {
    return check(prefill_lane_columns(chunk) == want,
                 "lanes for chunk " + std::to_string(chunk) + ": unexpected widths");
}

} // namespace

int main() {
    int failures = 0;
    for (std::int32_t len = 1; len <= 70000; ++len) {
        const PrefillSlicePlan plan = prefill_slice_plan(len);
        failures += check_plan(len, plan);
        failures += check(plan.usable() == (len >= 256),
                          "len=" + std::to_string(len) + ": usable iff len >= 256");
    }
    // Worked examples of the plan.
    failures += check_example(255, 0, 0);
    failures += check_example(256, 128, 2);
    failures += check_example(300, 128, 2);  // 128 + 172
    failures += check_example(500, 128, 4);  // 3x128 + 116
    failures += check_example(513, 128, 4);  // 3x128 + 129
    failures += check_example(700, 128, 5);  // 4x128 + 188
    failures += check_example(1500, 256, 6); // 5x256 + 220
    failures += check_example(2048, 512, 4);
    failures += check_example(4096, 1024, 4);
    failures += check_example(16384, 4096, 4);
    // Lane sizes: halves of 384-512 and 384-639 columns (len 1023 splits at 384), slices of 256
    // (a multimodal 1024) and tails of up to 191 columns (128 + 63).
    for (const std::int32_t chunk : {128, 256, 1024, 2048, 8192}) {
        failures += check_lane_columns(chunk);
    }
    failures += check_lane_example(128, {0, 0, 0, 0, 0, 0, 0, 0});
    failures += check_lane_example(1024, {512, 639, 256, 256, 191, 191, 191, 127});
    failures += check_lane_example(2048, {1024, 1151, 512, 512, 447, 255, 191, 127});
    static_assert(prefill_slice_plan(700).count == 5);
    static_assert(!prefill_slice_plan(200).usable());
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "OK tp2_prefill_slices\n";
    return 0;
}
