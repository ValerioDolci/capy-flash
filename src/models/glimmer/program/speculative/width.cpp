#include "models/glimmer/program/speculative/width.h"

#include "models/glimmer/program/drafter_tuning.h"

#include <algorithm>
#include <cmath>

namespace ninfer::models::glimmer::speculative {

double keep_chance(std::span<const float> leads, std::size_t i, bool sampled) noexcept {
    namespace tuning              = detail::tuning;
    const tuning::KeepChance& fit = sampled ? tuning::kSampledKeep : tuning::kGreedyKeep;
    const double lead             = std::max(double(leads[i]), tuning::kLeadFloor);
    const double least =
        std::max(double(*std::min_element(leads.begin(), leads.begin() + std::ptrdiff_t(i) + 1)),
                 tuning::kLeadFloor);
    const double score = fit.bias + fit.lead * std::min(lead, tuning::kLeadCap) +
                         fit.log_least * std::log(least) + (i == 0 ? fit.first : 0.0) +
                         fit.place / double(i + 1);
    return 1.0 / (1.0 + std::exp(-score));
}

std::uint32_t choose_drafts(std::span<const float> leads, bool sampled, std::uint32_t extent,
                            const WidthPrice& price) noexcept {
    extent = std::min(extent, std::uint32_t(leads.size()));
    if (extent == 0 || price.column_ms <= 0.0) { return extent; }
    std::uint32_t best = 0;
    double best_value = 0.0, tokens = 0.0, kept = 1.0;
    for (std::uint32_t k = 1; k <= extent; ++k) {
        kept *= keep_chance(leads, k - 1U, sampled);
        tokens += kept;
        if (k != extent && std::ranges::find(kVerifyDrafts, k) == kVerifyDrafts.end()) { continue; }
        const double value = price.token_ms * tokens - price.column_ms * k;
        if (best == 0 || value > best_value) {
            best       = k;
            best_value = value;
        }
    }
    return best;
}

std::size_t round_index(std::uint32_t drafts) noexcept {
    const auto found = std::ranges::lower_bound(kVerifyDrafts, drafts);
    return std::min(std::size_t(found - kVerifyDrafts.begin()), kVerifyDrafts.size() - 1U);
}

} // namespace ninfer::models::glimmer::speculative
