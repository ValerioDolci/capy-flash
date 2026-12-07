#include "runtime/engine/kv_capacity.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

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

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
