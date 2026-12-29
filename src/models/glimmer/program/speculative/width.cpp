#include "models/glimmer/program/speculative/width.h"

#include "models/glimmer/program/drafter_tuning.h"

#include <algorithm>
#include <cmath>

namespace ninfer::models::glimmer::speculative {

double keep_chance(double log_product, double entropy, double accepted) noexcept {
    namespace tuning         = detail::tuning;
    constexpr tuning::Keep k = tuning::kKeep;
    const double score       = k.bias + k.log_product * log_product +
                         k.log_entropy * std::log(entropy + tuning::kEntropyFloor) +
                         k.log_accepted * std::log1p(accepted);
    return 1.0 / (1.0 + std::exp(-score));
}

std::uint32_t choose_drafts(std::span<const DraftConfidence> block, std::uint32_t extent,
                            const WidthPrice& price) noexcept {
    extent = std::min(extent, std::uint32_t(block.size()));
    if (extent == 0 || price.column_ms <= 0.0) { return extent; }
    std::uint32_t best = 0;
    double best_value = 0.0, tokens = 0.0, kept = 1.0, log_product = 0.0;
    for (std::uint32_t k = 1; k <= extent; ++k) {
        const DraftConfidence& draft = block[k - 1U];
        log_product += double(draft.log_probability);
        kept *= keep_chance(log_product, double(draft.entropy), price.accepted);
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
