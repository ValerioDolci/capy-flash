#include "models/qwen3_5/program/planning/graph_profiles.h"

#include "core/tp2/device_tuning.h"
#include "ninfer/ops/sparse_attention.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using ninfer::models::qwen3_5::GraphExecutionProfile;
namespace detail = ninfer::models::qwen3_5::detail;

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// The profiles past the QSA split top-k boundary launch the split (another node topology): only
// they are marked, and the topology classes stay as they were.
void check_split(const std::vector<GraphExecutionProfile>& profiles, std::uint32_t offset,
                 bool split, const char* label) {
    bool marked = false;
    for (const GraphExecutionProfile& p : profiles) {
        const bool past = static_cast<std::uint64_t>(p.min) + offset >
                          static_cast<std::uint64_t>(ninfer::ops::kQsaSplitTopkMinKeys);
        expect(p.split_topk == (split && past), label);
        expect(p.topology_class == 0, label);
        marked = marked || p.split_topk;
    }
    expect(marked == split, label);
}

// The tp 2 DFlash2 graph allowance covers 1.25 times the memory the graphs of measured startups
// took on their larger rank (Qwen3.8-27B; RTX 5070 Ti and RTX 5080).
void check_dflash2_allowance() {
    struct Startup {
        std::uint32_t requests;
        std::uint32_t context;
        std::uint32_t drafts;
        std::uint32_t adaptive_drafts; // 0: no adaptive window
        std::size_t observed_mib;
    };

    constexpr Startup kStartups[] = {
        {1, 32768, 7, 0, 24},   {1, 196608, 7, 0, 26},   {2, 262144, 7, 0, 58},
        {4, 262144, 7, 0, 118}, {4, 262144, 7, 15, 202}, {8, 64, 15, 0, 38},
        {8, 128, 15, 0, 76},    {8, 8192, 15, 0, 154},   {8, 65536, 7, 0, 234},
    };
    const ninfer::tp2::DeviceTuning& tuning = ninfer::tp2::kDeviceTuningRows.back();
    for (const Startup& s : kStartups) {
        const std::uint32_t window = s.adaptive_drafts != 0 ? s.adaptive_drafts : s.drafts;
        const std::size_t families =
            s.requests + (s.adaptive_drafts != 0
                              ? static_cast<std::size_t>(std::popcount(
                                    detail::dflash_adaptive_drafts(s.adaptive_drafts, s.drafts)))
                              : 0U);
        // Every DFlash2 profile is its own topology class, hence its own executable.
        const std::size_t executables =
            families * detail::dflash_graph_profiles(s.context, window).size();
        const std::size_t allowance = tuning.tp2_graph_base_allowance_bytes +
                                      executables * tuning.tp2_dflash2_graph_class_allowance_bytes;
        expect(4 * allowance >= 5 * s.observed_mib * ninfer::tp2::kTuningMiB,
               "DFlash2 graph allowance at tp 2 below 1.25 x a measured startup");
    }
}

} // namespace

int main() {
    check_dflash2_allowance();
    const std::uint32_t capacity = 262144;
    check_split(detail::ordinary_graph_profiles(capacity, true), 1, true, "ordinary, Qwen4Exp QSA");
    check_split(detail::ordinary_graph_profiles(capacity, false), 1, false, "ordinary, no QSA");
    check_split(detail::mtp_graph_profiles(capacity, 3, true), 6, true, "MTP K=3, Qwen4Exp QSA");
    check_split(detail::mtp_graph_profiles(capacity, 5, true), 10, true, "MTP K=5, Qwen4Exp QSA");
    check_split(detail::mtp_graph_profiles(capacity, 3, false), 6, false, "MTP K=3, no QSA");
    // A capacity that never reaches the boundary has no split profile.
    check_split(detail::mtp_graph_profiles(65536, 3, true), 6, false, "MTP below the boundary");
    // --round-columns: MTP 3 (4 columns) with a budget of 8 keeps 1-2 rows, narrows 3-8 rows to
    // one draft; never below two columns; 0 is off.
    for (std::uint32_t rows = 1; rows <= 8; ++rows) {
        expect(detail::mtp_budget_width(4, 8, rows) == (rows <= 2 ? 4U : 2U), "budget 8, MTP 3");
        expect(detail::mtp_budget_width(4, 0, rows) == 4U, "budget off");
    }
    expect(detail::mtp_budget_width(4, 12, 3) == 4U, "budget 12, 3 rows");
    expect(detail::mtp_budget_width(4, 12, 4) == 3U, "budget 12, 4 rows");
    expect(detail::mtp_budget_width(6, 1, 2) == 2U, "budget below a row's two columns");
    // A one-row round keeps its base window whatever the budget (no narrow family for one row).
    expect(detail::mtp_budget_width(4, 3, 1) == 4U, "one row, budget below the base window");
    if (failures != 0) { return EXIT_FAILURE; }
    std::printf("graph profiles: ok\n");
    return EXIT_SUCCESS;
}
