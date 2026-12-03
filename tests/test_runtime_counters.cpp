// The RuntimeStats counters for monitoring: speculative totals by draft position, the names of
// the request phases and of the running unit, the active-request table and the defaults a model
// without them publishes.
#include "ninfer/types.h"

#include <cstring>
#include <iostream>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

int speculative_tests() {
    int failures = 0;
    ninfer::SpeculativeTotals totals;
    totals.record(3, 3); // all three accepted
    totals.record(3, 1); // the second rejected: the third is never reached
    totals.record(2, 0); // the first rejected
    failures += check(totals.rounds == 3, "one round per record");
    failures += check(totals.drafted_tokens == 8 && totals.accepted_tokens == 4, "token totals");
    failures += check(totals.reached[0] == 3 && totals.accepted[0] == 2, "position 1");
    failures += check(totals.reached[1] == 2 && totals.accepted[1] == 1, "position 2");
    failures += check(totals.reached[2] == 1 && totals.accepted[2] == 1,
                      "position 3 is reached only after two accepted drafts");
    failures += check(totals.reached[3] == 0, "nothing past the longest window");

    ninfer::SpeculativeTotals wide;
    wide.record(20, 20); // a window past the position table still counts its tokens
    failures += check(wide.drafted_tokens == 20 && wide.accepted_tokens == 20,
                      "tokens past the table are counted");
    failures += check(wide.reached[ninfer::kMaximumDraftPositions - 1] == 1 &&
                          wide.accepted[ninfer::kMaximumDraftPositions - 1] == 1,
                      "positions stop at the table's end");
    return failures;
}

int name_tests() {
    using ninfer::ActiveRequestPhase;
    using ninfer::RuntimeUnitKind;
    int failures = 0;
    failures += check(
        std::strcmp(active_request_phase_name(ActiveRequestPhase::Waiting), "waiting") == 0 &&
            std::strcmp(active_request_phase_name(ActiveRequestPhase::Materializing),
                        "materializing") == 0 &&
            std::strcmp(active_request_phase_name(ActiveRequestPhase::Prefill), "prefill") == 0 &&
            std::strcmp(active_request_phase_name(ActiveRequestPhase::Decode), "decode") == 0 &&
            std::strcmp(active_request_phase_name(ActiveRequestPhase::Finishing), "finishing") == 0,
        "request phase names");
    failures +=
        check(std::strcmp(runtime_unit_kind_name(RuntimeUnitKind::Idle), "idle") == 0 &&
                  std::strcmp(runtime_unit_kind_name(RuntimeUnitKind::Prefill), "prefill") == 0 &&
                  std::strcmp(runtime_unit_kind_name(RuntimeUnitKind::Decode), "decode") == 0 &&
                  std::strcmp(runtime_unit_kind_name(RuntimeUnitKind::Control), "control") == 0,
              "unit names");
    return failures;
}

int default_tests() {
    int failures = 0;
    const ninfer::RuntimeStats stats;
    failures += check(!stats.expert_cache.present, "no slot cache unless a model reports one");
    failures +=
        check(stats.active_request_count == 0 && stats.open_unit == ninfer::RuntimeUnitKind::Idle &&
                  stats.open_unit_elapsed_ns == 0,
              "no active request and an idle worker");
    failures += check(stats.speculative_rounds == 0 && stats.speculative_drafted_tokens == 0,
                      "no speculative rounds");
    failures += check(stats.active_requests.size() == ninfer::kMaximumEngineConcurrency + 1,
                      "a lane per request of the Engine plus the one being materialized");
    return failures;
}

int active_request_tests() {
    int failures = 0;
    ninfer::RuntimeStats stats;
    const std::size_t capacity = stats.active_requests.size();
    std::size_t added          = 0;
    for (std::uint64_t id = 1; id <= capacity + 3; ++id) {
        ninfer::ActiveRequestStats request;
        request.id = id;
        if (stats.add_active_request(request)) { ++added; }
    }
    failures += check(added == capacity && stats.active_request_count == capacity,
                      "a full table refuses further requests");
    failures +=
        check(stats.active_requests.front().id == 1 && stats.active_requests.back().id == capacity,
              "the refused requests write nothing");
    return failures;
}

} // namespace

int main() {
    const int failures =
        speculative_tests() + name_tests() + default_tests() + active_request_tests();
    std::cout << (failures == 0 ? "OK" : "FAIL") << " runtime counters\n";
    return failures == 0 ? 0 : 1;
}
