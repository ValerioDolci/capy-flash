// The drafts a round of --adaptive-draft verifies (models/glimmer/program/speculative/width.h),
// host only:
//
// 1. the round that verifies a count is the narrowest of kVerifyDrafts that holds it;
// 2. free columns verify every draft of the extent, dear ones the fewest a round has;
// 3. the count is one of kVerifyDrafts or the extent, never above it, and no other of those has
//    more value at the price;
// 4. a draft's chance rises with its lead, and a doubtful draft lowers the chances after it.

#include "models/glimmer/program/speculative/width.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>

namespace {

namespace spec = ninfer::models::glimmer::speculative;
using Leads    = std::array<float, 15>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

double value(const Leads& leads, bool sampled, std::uint32_t k, const spec::WidthPrice& price) {
    double tokens = 0.0, kept = 1.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        kept *= spec::keep_chance(leads, i, sampled);
        tokens += kept;
    }
    return price.token_ms * tokens - price.column_ms * k;
}

} // namespace

int main() {
    try {
        for (std::uint32_t drafts = 0; drafts <= 15; ++drafts) {
            const std::size_t index = spec::round_index(drafts);
            require(spec::kVerifyDrafts.at(index) >= drafts &&
                        (index == 0 || spec::kVerifyDrafts[index - 1U] < drafts),
                    "the round of " + std::to_string(drafts) + " drafts");
        }
        std::mt19937 random(7);
        std::exponential_distribution<float> lead(0.4F);
        std::uniform_real_distribution<double> column(0.02, 2.0);
        std::uniform_int_distribution<std::uint32_t> extents(1, 15);
        for (int round = 0; round < 2000; ++round) {
            const bool sampled = round % 2 == 1;
            Leads leads;
            std::ranges::generate(leads, [&] { return lead(random); });
            const std::uint32_t extent = extents(random);
            const spec::WidthPrice price{.token_ms = 5.0, .column_ms = column(random)};
            require(spec::choose_drafts(leads, sampled, extent, {.token_ms = 5.0}) == extent,
                    "free columns verify the extent");
            require(spec::choose_drafts(leads, sampled, extent,
                                        {.token_ms = 1.0, .column_ms = 100.0}) ==
                        std::min(extent, spec::kVerifyDrafts.front()),
                    "dear columns verify the fewest drafts of a round");
            require(spec::choose_drafts(leads, sampled, 0, price) == 0, "no extent, no drafts");
            const std::uint32_t chosen = spec::choose_drafts(leads, sampled, extent, price);
            const auto allowed         = [&](std::uint32_t k) {
                return k == extent || (k < extent && std::ranges::find(spec::kVerifyDrafts, k) !=
                                                         spec::kVerifyDrafts.end());
            };
            require(allowed(chosen), std::to_string(chosen) + " drafts have no round");
            for (std::uint32_t k = 1; k <= extent; ++k) {
                require(!allowed(k) || value(leads, sampled, k, price) <=
                                           value(leads, sampled, chosen, price) + 1e-9,
                        std::to_string(k) + " drafts are worth more than the chosen " +
                            std::to_string(chosen));
            }
        }
        for (const bool sampled : {false, true}) {
            for (std::size_t i = 0; i < 15; ++i) {
                double last = 0.0;
                for (const float high : {0.0F, 0.1F, 0.5F, 1.0F, 2.0F, 4.0F, 8.0F, 50.0F}) {
                    Leads leads;
                    leads.fill(1.0F);
                    leads[i]            = high;
                    const double chance = spec::keep_chance(leads, i, sampled);
                    require(chance > 0.0 && chance < 1.0 && chance >= last,
                            "the chance of draft " + std::to_string(i) + " at lead " +
                                std::to_string(high));
                    last = chance;
                }
            }
            Leads sure, doubtful;
            sure.fill(4.0F);
            doubtful    = sure;
            doubtful[2] = 0.05F;
            for (std::size_t i = 3; i < 15; ++i) {
                require(spec::keep_chance(doubtful, i, sampled) <=
                            spec::keep_chance(sure, i, sampled),
                        "a doubtful draft lowers the chances after it");
            }
        }
        std::puts("OK the drafts an adaptive round verifies");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
