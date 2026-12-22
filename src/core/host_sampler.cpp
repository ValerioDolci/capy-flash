#include "core/host_sampler.h"

#include "core/gumbel_noise.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer {

TokenId sample_host(std::span<const float> logits, const ResolvedSamplingParameters& sampling,
                    std::span<const TokenId> generated, std::uint32_t position,
                    std::int32_t max_candidates) {
    std::unordered_map<TokenId, std::uint32_t> counts;
    if (sampling.presence_penalty != 0.0F || sampling.frequency_penalty != 0.0F) {
        for (const TokenId id : generated) { ++counts[id]; }
    }
    const auto adjusted = [&](std::size_t v) {
        float value = logits[v];
        if (!counts.empty()) {
            if (const auto found = counts.find(static_cast<TokenId>(v)); found != counts.end()) {
                value -=
                    sampling.presence_penalty + sampling.frequency_penalty * float(found->second);
            }
        }
        return value;
    };
    const std::size_t k = std::size_t(std::clamp(
        sampling.top_k <= 0 ? max_candidates : sampling.top_k, 1, std::max(max_candidates, 1)));
    std::vector<std::pair<float, TokenId>> best;
    best.reserve(k + 1);
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const float value = adjusted(v);
        if (!std::isfinite(value)) { continue; }
        if (best.size() == k && value <= best.back().first) { continue; }
        auto where = std::upper_bound(best.begin(), best.end(), value,
                                      [](float x, const auto& item) { return x > item.first; });
        best.insert(where, {value, static_cast<TokenId>(v)});
        if (best.size() > k) { best.pop_back(); }
    }
    if (best.empty()) { throw std::runtime_error("sampling found no finite logit"); }
    if (sampling.temperature <= 0.0F) { return best.front().second; }
    const auto scaled = [&](std::size_t i) {
        return double(best[i].first - best.front().first) / sampling.temperature;
    };
    std::vector<double> weights(best.size());
    for (std::size_t i = 0; i < best.size(); ++i) { weights[i] = std::exp(scaled(i)); }
    std::size_t keep = weights.size();
    if (sampling.min_p > 0.0F) {
        while (keep > 1 && weights[keep - 1] < sampling.min_p * weights[0]) { --keep; }
    }
    if (sampling.top_p < 1.0F) {
        const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
        double cumulative  = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            cumulative += weights[i];
            if (cumulative >= sampling.top_p * total) {
                keep = i + 1;
                break;
            }
        }
    }
    std::size_t drawn = 0;
    double winner     = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < keep; ++i) {
        const double score = scaled(i) + double(gumbel_noise(sampling.seed, position,
                                                             std::uint32_t(best[i].second)));
        if (score > winner) {
            winner = score;
            drawn  = i;
        }
    }
    return best[drawn].second;
}

} // namespace ninfer
