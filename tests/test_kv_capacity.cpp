#include "runtime/engine/kv_capacity.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

template <class Attempt>
std::string failure_message(const Attempt& attempt) {
    try {
        attempt();
    } catch (const std::invalid_argument& failure) { return failure.what(); }
    return {};
}

} // namespace

int main() {
    int failures = 0;
    const ninfer::runtime::SequenceCapacityCurve curve{
        .main_page_tokens                     = 64,
        .minimum_main_page_groups             = 2,
        .maximum_main_page_groups             = 6,
        .minimum_device_reservation_bytes     = 1000,
        .bytes_per_additional_main_page_group = 128,
    };

    const auto automatic =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 1360);
    failures +=
        check(automatic.main_page_groups == 4 && automatic.resolved_tokens == 256 &&
                  automatic.runtime_reservation_bytes == 1256 &&
                  automatic.automatic_headroom_bytes == 50 && automatic.planned_slack_bytes == 104,
              "automatic KV capacity did not select the largest fitting page count");

    const auto capped =
        ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve, 10000);
    failures += check(capped.main_page_groups == 6 && capped.resolved_tokens == 384,
                      "automatic KV capacity exceeded or missed the target maximum");

    const auto explicit_capacity = ninfer::runtime::resolve_kv_capacity(
        ninfer::KvCapacityPolicy::explicit_capacity(129), curve, 1200);
    failures +=
        check(explicit_capacity.main_page_groups == 3 && explicit_capacity.resolved_tokens == 192 &&
                  explicit_capacity.runtime_reservation_bytes == 1128,
              "explicit KV capacity did not use page-aligned token semantics");

    const std::string insufficient_message = failure_message([&] {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50), curve,
                                                   1049);
    });
    failures += check(!insufficient_message.empty(),
                      "automatic KV capacity accepted less than the minimum reservation");
    failures += check(
        insufficient_message ==
            "automatic KV capacity requires 1050 bytes total (1000 bytes minimum Engine runtime "
            "reservation + 50 bytes automatic headroom), but only 1049 bytes are available after "
            "weights",
        "automatic KV capacity error does not state the combined reservation + headroom total");

    const std::string explicit_message = failure_message([&] {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::explicit_capacity(384),
                                                   curve, 1400);
    });
    failures += check(
        explicit_message ==
            "requested Engine runtime reservation requires 1512 bytes, but only 1400 bytes are "
            "available after weights",
        "explicit KV capacity error does not state the after-weights allowance");

    // Two ranks share one page count sized by the tighter rank's own free memory.
    const std::array<std::size_t, 2> rank_budgets{10000, 1360};
    const auto symmetric = ninfer::runtime::resolve_kv_capacity_symmetric(
        ninfer::KvCapacityPolicy::automatic(50), curve, rank_budgets);
    failures += check(symmetric.main_page_groups == 4 && symmetric.resolved_tokens == 256 &&
                          symmetric.available_after_weights_bytes == 1360,
                      "symmetric KV capacity did not follow the tightest rank");

    // The startup margin stays free: an explicit capacity must leave it, an automatic headroom
    // below it is raised to it.
    auto margined                    = curve;
    margined.startup_margin_bytes    = 100;
    const std::string margin_message = failure_message([&] {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::explicit_capacity(129),
                                                   margined, 1227);
    });
    failures += check(margin_message == "requested Engine runtime reservation requires 1128 bytes "
                                        "+ 100 bytes startup margin, but only 1227 bytes are "
                                        "available after weights",
                      "explicit KV capacity did not leave the startup margin free");
    const auto margin_fit = ninfer::runtime::resolve_kv_capacity(
        ninfer::KvCapacityPolicy::explicit_capacity(129), margined, 1228);
    failures += check(margin_fit.main_page_groups == 3 && margin_fit.planned_slack_bytes == 100 &&
                          margin_fit.automatic_headroom_bytes == 0,
                      "explicit KV capacity refused a reservation that leaves the startup margin");
    const auto raised = ninfer::runtime::resolve_kv_capacity(
        ninfer::KvCapacityPolicy::automatic(50), margined, 1440);
    failures += check(raised.main_page_groups == 4 && raised.automatic_headroom_bytes == 100,
                      "automatic KV headroom below the startup margin was not raised to it");
    const auto kept = ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(500),
                                                           margined, 1800);
    failures += check(kept.main_page_groups == 4 && kept.automatic_headroom_bytes == 500,
                      "automatic KV headroom above the startup margin changed");
    // An automatic refusal names the startup margin when that is the larger of the two.
    const std::string raised_message = failure_message([&] {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50),
                                                   margined, 1099);
    });
    failures += check(raised_message ==
                          "automatic KV capacity requires 1100 bytes total (1000 bytes minimum "
                          "Engine runtime reservation + 100 bytes startup margin), but only 1099 "
                          "bytes are available after weights",
                      "automatic KV capacity error does not name the startup margin it keeps");
    const std::string margin_alone = failure_message([&] {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(50),
                                                   margined, 99);
    });
    failures += check(margin_alone == "startup margin requires 100 bytes, but only 99 bytes are "
                                      "available after weights",
                      "automatic KV capacity error does not name a startup margin that cannot fit");
    const std::string headroom_alone = failure_message([&] {
        (void)ninfer::runtime::resolve_kv_capacity(ninfer::KvCapacityPolicy::automatic(500),
                                                   margined, 499);
    });
    failures += check(headroom_alone == "automatic KV headroom requires 500 bytes, but only 499 "
                                        "bytes are available after weights",
                      "automatic KV capacity error does not name a headroom that cannot fit");

    // An explicit capacity that does not fit names the largest one that does, on the tightest
    // rank and beside the startup margin; the named capacity resolves, one page more does not.
    {
        const auto hint = [&](std::uint32_t tokens, std::size_t tight) {
            const std::array<std::size_t, 2> budgets{10000, tight};
            return ninfer::runtime::smaller_capacity_hint(
                ninfer::KvCapacityPolicy::explicit_capacity(tokens), margined, budgets);
        };
        failures += check(hint(384, 1400) == "; at most --kv-capacity 256 fits",
                          "explicit KV capacity hint did not name the largest fitting capacity");
        const auto named = ninfer::runtime::resolve_kv_capacity(
            ninfer::KvCapacityPolicy::explicit_capacity(256), margined, 1400);
        failures += check(named.main_page_groups == 4,
                          "the capacity named by the explicit KV capacity hint does not resolve");
        failures +=
            check(!failure_message([&] {
                       (void)ninfer::runtime::resolve_kv_capacity(
                           ninfer::KvCapacityPolicy::explicit_capacity(257), margined, 1400);
                   }).empty(),
                  "a capacity above the explicit KV capacity hint fits");
        failures += check(hint(384, 1100) == "; at most --kv-capacity 128 fits",
                          "explicit KV capacity hint missed the curve's minimum");
        failures += check(hint(384, 1099).empty() && hint(384, 1612).empty() &&
                              hint(128, 1050).empty() && hint(1024, 1400).empty(),
                          "explicit KV capacity hint named a capacity without one to name");
    }

    // A request that does not fit names the largest smaller ones that do: a Program of
    // 1000 + 100 per request + 10 per 64-token page in a budget of 2000 bytes.
    int planned     = 0;
    const auto fits = [&](std::uint32_t lanes, std::uint32_t context) {
        ++planned;
        failures += check(lanes >= 1 && context >= 64 && context % 64 == 0,
                          "smaller request hint planned an empty or partial-page candidate");
        return 1000U + 100U * lanes + 10U * ((context + 63U) / 64U) <= 2000U;
    };
    failures += check(ninfer::runtime::smaller_request_hint(8, 4096, 64, fits) ==
                          "; at --max-context 4096 at most --max-concurrency 3 fits, and "
                          "--max-concurrency 8 fits up to --max-context 1280",
                      "smaller request hint did not name the largest fitting requests");
    failures += check(planned <= 7 + 7, "smaller request hint did not bisect the context");
    failures += check(ninfer::runtime::smaller_request_hint(1, 8192, 64, fits) ==
                          "; --max-concurrency 1 fits up to --max-context 5760",
                      "smaller request hint with one request did not name its context");
    failures += check(ninfer::runtime::smaller_request_hint(
                          10, 64, 64, [](std::uint32_t, std::uint32_t) { return false; })
                          .empty(),
                      "smaller request hint named a request that does not fit");

    // A refused capacity names what fits: a smaller explicit capacity first, else the smaller
    // requests, planned with an explicit capacity equal to their context or with the automatic one.
    // The Program is 1000 bytes + 10 per page of KV, one request at 384 tokens needing 1060.
    {
        const auto hint = [&](const ninfer::KvCapacityPolicy& policy, std::size_t budget,
                              std::uint32_t lanes) {
            const auto curve_at = [](std::uint32_t requests, std::uint32_t context) {
                const std::uint32_t pages = (context + 63U) / 64U;
                return ninfer::runtime::SequenceCapacityCurve{
                    .main_page_tokens                     = 64,
                    .minimum_main_page_groups             = pages,
                    .maximum_main_page_groups             = pages * requests,
                    .minimum_device_reservation_bytes     = 1000U + 10U * pages,
                    .bytes_per_additional_main_page_group = 10,
                };
            };
            const std::array<std::size_t, 2> budgets{10000, budget};
            return ninfer::runtime::kv_capacity_hint(
                policy, curve_at(lanes, 384), budgets, lanes, 384,
                [&](const ninfer::KvCapacityPolicy& candidate, std::uint32_t requests,
                    std::uint32_t context) {
                    failures += check(candidate.mode == policy.mode &&
                                          (candidate.mode == ninfer::KvCapacityMode::Automatic ||
                                           candidate.explicit_tokens == context),
                                      "KV capacity hint planned a candidate with another capacity");
                    (void)ninfer::runtime::resolve_kv_capacity_symmetric(
                        candidate, curve_at(requests, context), budgets);
                });
        };
        const auto exactly = ninfer::KvCapacityPolicy::explicit_capacity;
        failures += check(hint(exactly(768), 1090, 2) == "; at most --kv-capacity 576 fits",
                          "KV capacity hint did not prefer a smaller explicit capacity");
        failures += check(hint(exactly(384), 1045, 1) ==
                              "; --max-concurrency 1 fits up to --max-context 256, with "
                              "--kv-capacity equal to --max-context",
                          "KV capacity hint did not name the context of an explicit capacity");
        failures += check(hint(ninfer::KvCapacityPolicy::automatic(0), 1045, 1) ==
                              "; --max-concurrency 1 fits up to --max-context 256",
                          "KV capacity hint did not name the context of an automatic capacity");
        failures +=
            check(hint(exactly(1024), 1200, 1).empty() && hint(exactly(384), 1000, 1).empty(),
                  "KV capacity hint named a request that does not help");
    }

    // An automatic prefill chunk: the widest candidate whose plan fits, each effective width
    // (capped at max_context) planned once, the narrowest when none fits.
    {
        using ninfer::runtime::kAutomaticPrefillChunks;
        using ninfer::runtime::widest_fitting;
        std::vector<std::uint32_t> tried;
        const auto up_to = [&](std::uint32_t widest) {
            return [&tried, widest](std::uint32_t chunk) {
                tried.push_back(chunk);
                return chunk <= widest;
            };
        };
        failures += check(widest_fitting(kAutomaticPrefillChunks, 262144, up_to(8192)) == 8192 &&
                              tried == std::vector<std::uint32_t>{8192},
                          "automatic prefill chunk: 8192 fits but was not chosen at once");
        tried.clear();
        failures += check(widest_fitting(kAutomaticPrefillChunks, 262144, up_to(2048)) == 2048 &&
                              tried == std::vector<std::uint32_t>{8192, 4096, 2048},
                          "automatic prefill chunk: not the widest that fits");
        tried.clear();
        failures += check(widest_fitting(kAutomaticPrefillChunks, 262144, up_to(512)) == 1024 &&
                              tried == std::vector<std::uint32_t>{8192, 4096, 2048, 1024},
                          "automatic prefill chunk: none fits and the narrowest was not chosen");
        // max_context 3000: 8192 and 4096 are both a 3000-token chunk, planned once.
        tried.clear();
        failures += check(widest_fitting(kAutomaticPrefillChunks, 3000, up_to(2048)) == 2048 &&
                              tried == std::vector<std::uint32_t>{8192, 2048},
                          "automatic prefill chunk: one capped width was planned twice");
        // max_context 1000: every candidate is a 1000-token chunk.
        tried.clear();
        failures += check(widest_fitting(kAutomaticPrefillChunks, 1000, up_to(8192)) == 8192 &&
                              tried == std::vector<std::uint32_t>{8192},
                          "automatic prefill chunk below 1024 tokens of context: not one plan");
        tried.clear();
        failures += check(widest_fitting(kAutomaticPrefillChunks, 1000, up_to(512)) == 1024 &&
                              tried == std::vector<std::uint32_t>{8192},
                          "automatic prefill chunk: an unfitting capped width was planned again");
    }

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
