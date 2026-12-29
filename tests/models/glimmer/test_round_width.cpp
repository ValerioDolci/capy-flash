// The drafts a round of --adaptive-draft verifies (models/glimmer/program/speculative/width.h),
// host only:
//
// 1. the round that verifies a count is the narrowest of kVerifyDrafts that holds it;
// 2. free columns verify every draft of the extent, dear ones the fewest a round has;
// 3. the count is one of kVerifyDrafts or the extent, never above it, and no other of those has
//    more value at the price;
// 4. a draft's chance rises with its probability and with the drafts the lane's rounds accept,
// falls
//    with the entropy of its choice, and a doubtful draft lowers the chances after it.

#include "models/glimmer/program/speculative/width.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>

namespace {

namespace spec = ninfer::models::glimmer::speculative;
using Block    = std::array<spec::DraftConfidence, 15>;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// The chance of every draft of a block for a lane whose rounds accept `accepted` drafts.
std::array<double, 15> chances(const Block& block, double accepted) {
    std::array<double, 15> out{};
    double log_product = 0.0;
    for (std::size_t i = 0; i < block.size(); ++i) {
        log_product += double(block[i].log_probability);
        out[i] = spec::keep_chance(log_product, double(block[i].entropy), accepted);
    }
    return out;
}

double value(const Block& block, std::uint32_t k, const spec::WidthPrice& price) {
    const auto chance = chances(block, price.accepted);
    double tokens = 0.0, kept = 1.0;
    for (std::uint32_t i = 0; i < k; ++i) {
        kept *= chance[i];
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
        std::exponential_distribution<float> surprise(3.0F);
        std::uniform_real_distribution<float> entropy(0.0F, 2.7F);
        std::uniform_real_distribution<double> column(0.02, 2.0), mean(0.0, 12.0);
        std::uniform_int_distribution<std::uint32_t> extents(1, 15);
        for (int round = 0; round < 2000; ++round) {
            Block block;
            std::ranges::generate(
                block, [&] { return spec::DraftConfidence{-surprise(random), entropy(random)}; });
            const std::uint32_t extent = extents(random);
            const spec::WidthPrice price{
                .token_ms = 5.0, .column_ms = column(random), .accepted = mean(random)};
            require(spec::choose_drafts(block, extent, {.token_ms = 5.0}) == extent,
                    "free columns verify the extent");
            require(spec::choose_drafts(block, extent, {.token_ms = 1.0, .column_ms = 100.0}) ==
                        std::min(extent, spec::kVerifyDrafts.front()),
                    "dear columns verify the fewest drafts of a round");
            require(spec::choose_drafts(block, 0, price) == 0, "no extent, no drafts");
            const std::uint32_t chosen = spec::choose_drafts(block, extent, price);
            const auto allowed         = [&](std::uint32_t k) {
                return k == extent || (k < extent && std::ranges::find(spec::kVerifyDrafts, k) !=
                                                         spec::kVerifyDrafts.end());
            };
            require(allowed(chosen), std::to_string(chosen) + " drafts have no round");
            for (std::uint32_t k = 1; k <= extent; ++k) {
                require(!allowed(k) || value(block, k, price) <= value(block, chosen, price) + 1e-9,
                        std::to_string(k) + " drafts are worth more than the chosen " +
                            std::to_string(chosen));
            }
        }
        const auto rises = [](const char* what, auto&& chance,
                              std::initializer_list<double> values) {
            double last = 0.0;
            for (const double x : values) {
                const double now = chance(x);
                require(now > last && now < 1.0,
                        std::string("the chance does not rise with ") + what);
                last = now;
            }
        };
        rises("the drafts' probability", [](double x) { return spec::keep_chance(x, 0.5, 3.0); },
              {-9.0, -4.0, -1.0, -0.1, 0.0});
        rises("the certainty of the choice",
              [](double x) { return spec::keep_chance(-0.5, -x, 3.0); },
              {-2.7, -1.0, -0.3, -0.01, 0.0});
        rises("the lane's mean", [](double x) { return spec::keep_chance(-0.5, 0.5, x); },
              {0.0, 1.0, 3.0, 15.0});
        Block sure;
        sure.fill({-0.02F, 0.1F});
        Block doubtful    = sure;
        doubtful[2]       = {-2.0F, 1.5F};
        const auto before = chances(sure, 3.0), after = chances(doubtful, 3.0);
        for (std::size_t i = 0; i < sure.size(); ++i) {
            require(i < 2 ? after[i] == before[i] : after[i] < before[i],
                    "a doubtful draft lowers its chance and those after it");
        }
        std::puts("OK the drafts an adaptive round verifies");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
