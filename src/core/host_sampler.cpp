#include "core/host_sampler.h"

#include "core/gumbel_noise.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer {
namespace {

// Uniform in [0, 1), a pure function of (seed, position).
[[nodiscard]] double uniform(std::uint64_t seed, std::uint32_t position) noexcept {
    std::uint64_t z = seed ^ (0x9e3779b97f4a7c15ULL * (std::uint64_t(position) + 1U));
    z               = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z               = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return double(z >> 11U) * (1.0 / 9007199254740992.0);
}

// The best tokens of a column, best first, at most `limit`: by value, the lower id first on ties.
class Ranking {
public:
    Ranking(const ResolvedSamplingParameters& sampling, std::int32_t max_candidates)
        : limit_(std::size_t(std::clamp(sampling.top_k <= 0 ? max_candidates : sampling.top_k, 1,
                                        std::max(max_candidates, 1)))) {
        best_.reserve(limit_ + 1);
    }

    void consider(float value, TokenId id) {
        const std::pair<float, TokenId> item{value, id};
        if (!std::isfinite(value) || (best_.size() == limit_ && !before(item, best_.back()))) {
            return;
        }
        best_.insert(std::upper_bound(best_.begin(), best_.end(), item, before), item);
        if (best_.size() > limit_) { best_.pop_back(); }
    }

    // The filters and the draw over the ranked tokens.
    [[nodiscard]] TokenId draw(const ResolvedSamplingParameters& sampling, std::uint32_t position,
                               HostDraw draw) const;

private:
    [[nodiscard]] static bool before(const std::pair<float, TokenId>& a,
                                     const std::pair<float, TokenId>& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    }

    std::size_t limit_;
    std::vector<std::pair<float, TokenId>> best_;
};

TokenId Ranking::draw(const ResolvedSamplingParameters& sampling, std::uint32_t position,
                      HostDraw draw) const {
    if (best_.empty()) { throw std::runtime_error("sampling found no finite logit"); }
    if (sampling.temperature <= 0.0F) { return best_.front().second; }
    const auto scaled = [&](std::size_t i) {
        return double(best_[i].first - best_.front().first) / sampling.temperature;
    };
    std::vector<double> weights(best_.size());
    for (std::size_t i = 0; i < best_.size(); ++i) { weights[i] = std::exp(scaled(i)); }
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
    if (draw == HostDraw::InverseCdf) {
        const double kept =
            std::accumulate(weights.begin(), weights.begin() + std::ptrdiff_t(keep), 0.0);
        double left = uniform(sampling.seed, position) * kept;
        for (std::size_t i = 0; i < keep; ++i) {
            left -= weights[i];
            if (left < 0.0) { return best_[i].second; }
        }
        return best_[keep - 1].second;
    }
    std::size_t drawn = 0;
    double winner     = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < keep; ++i) {
        const double score = scaled(i) + double(gumbel_noise(sampling.seed, position,
                                                             std::uint32_t(best_[i].second)));
        if (score > winner) {
            winner = score;
            drawn  = i;
        }
    }
    return best_[drawn].second;
}

} // namespace

TokenId sample_host(std::span<const float> logits, const ResolvedSamplingParameters& sampling,
                    std::span<const TokenId> generated, std::uint32_t position,
                    const HostSamplerRule& rule, std::span<const std::uint32_t> allowed) {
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
    Ranking best(sampling, rule.max_candidates);
    const auto consider = [&](std::size_t v) { best.consider(adjusted(v), TokenId(v)); };
    if (allowed.empty()) {
        for (std::size_t v = 0; v < logits.size(); ++v) { consider(v); }
    } else {
        for (std::size_t word = 0; word < allowed.size(); ++word) {
            for (std::uint32_t bits = allowed[word]; bits != 0U; bits &= bits - 1U) {
                const std::size_t v = word * 32U + static_cast<std::size_t>(std::countr_zero(bits));
                if (v < logits.size()) { consider(v); }
            }
        }
    }
    return best.draw(sampling, position, rule.draw);
}

bool samples_from_candidates(const ResolvedSamplingParameters& sampling) noexcept {
    return sampling.presence_penalty == 0.0F && sampling.frequency_penalty == 0.0F;
}

TokenId sample_host_candidates(std::span<const std::pair<TokenId, float>> candidates,
                               const ResolvedSamplingParameters& sampling, std::uint32_t position,
                               const HostSamplerRule& rule) {
    if (!samples_from_candidates(sampling)) {
        throw std::logic_error("sampling with penalties reads the whole column");
    }
    Ranking best(sampling, rule.max_candidates);
    for (const auto& [id, value] : candidates) { best.consider(value, id); }
    return best.draw(sampling, position, rule.draw);
}

} // namespace ninfer
