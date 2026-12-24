// The Host sampler (core/host_sampler.h) and its noise (core/gumbel_noise.h), CPU only:
//   - the noise follows the standard Gumbel distribution;
//   - over many positions, and over many seeds, the drawn tokens follow the distribution the
//     contract defines (an FP64 oracle written here) and no token outside the filters is drawn; so
//     do the tokens drawn with one uniform per position against the cumulative distribution
//     (HostDraw::InverseCdf), and the two samples do not differ from each other;
//   - the tokens of HostDraw::InverseCdf are those of cumulative_sampler, token by token, with
//     penalties, masks and ties;
//   - tokens of consecutive positions are independent;
//   - temperature 0 is the best token after the penalties, the lowest id on ties;
//   - an allowed mask is the same choice as forbidding the other tokens' logits;
//   - candidates that hold the best tokens, in any order, are the same choice as the whole column,
//     with either draw;
//   - two score sets with the same noise agree as often as the closed form says.

#include "core/gumbel_noise.h"
#include "core/host_sampler.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

// The contract of HostDraw::InverseCdf written apart: the same filters, and one uniform per
// position against the cumulative distribution.
TokenId cumulative_sampler(std::span<const float> logits,
                           const ResolvedSamplingParameters& sampling,
                           std::span<const TokenId> generated, std::uint32_t position, int cap) {
    std::vector<std::pair<float, TokenId>> best;
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const auto count = std::count(generated.begin(), generated.end(), TokenId(v));
        float value      = logits[v];
        if (count > 0) {
            value -= sampling.presence_penalty + sampling.frequency_penalty * float(count);
        }
        if (std::isfinite(value)) { best.push_back({value, TokenId(v)}); }
    }
    std::stable_sort(best.begin(), best.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    const int k = std::clamp(sampling.top_k <= 0 ? cap : sampling.top_k, 1, cap);
    best.resize(std::min(best.size(), std::size_t(k)));
    std::vector<double> weights;
    for (const auto& [value, id] : best) {
        weights.push_back(std::exp(double(value - best[0].first) / sampling.temperature));
    }
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    std::size_t keep   = weights.size();
    while (keep > 1 && weights[keep - 1] < sampling.min_p * weights[0]) { --keep; }
    if (sampling.top_p < 1.0F) {
        double cumulative = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            cumulative += weights[i];
            if (cumulative >= sampling.top_p * total) { keep = i + 1; }
        }
    }
    std::uint64_t z = sampling.seed ^ (0x9e3779b97f4a7c15ULL * (std::uint64_t(position) + 1U));
    z               = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z               = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    double draw = double(z >> 11U) * 0x1p-53 *
                  std::accumulate(weights.begin(), weights.begin() + std::ptrdiff_t(keep), 0.0);
    for (std::size_t i = 0; i < keep; ++i) {
        draw -= weights[i];
        if (draw < 0.0) { return best[i].second; }
    }
    return best[keep - 1].second;
}

// The chi-square value that a sample of the hypothesis exceeds with probability 1e-6
// (Wilson-Hilferty).
double chi_square_limit(double freedom) {
    const double a = 2.0 / (9.0 * freedom);
    return freedom * std::pow(1.0 - a + 4.753424 * std::sqrt(a), 3.0);
}

struct Case {
    std::string name;
    ResolvedSamplingParameters sampling;
    std::vector<TokenId> generated;
};

// The probabilities of the contract, in FP64: token -> probability.
std::map<TokenId, double> distribution(const std::vector<float>& logits, const Case& c, int cap) {
    std::vector<std::pair<double, TokenId>> order;
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const auto count = std::count(c.generated.begin(), c.generated.end(), TokenId(v));
        double value     = logits[v];
        if (count > 0) {
            value -= c.sampling.presence_penalty + c.sampling.frequency_penalty * double(count);
        }
        if (std::isfinite(value)) { order.push_back({-value, TokenId(v)}); }
    }
    std::sort(order.begin(), order.end());
    const int k = c.sampling.top_k <= 0 ? cap : std::min(c.sampling.top_k, cap);
    order.resize(std::min(order.size(), std::size_t(k)));
    std::vector<double> weights;
    for (const auto& [negated, id] : order) {
        weights.push_back(std::exp((order[0].first - negated) / c.sampling.temperature));
    }
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    std::map<TokenId, double> out;
    double mass = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (i > 0 && (weights[i] < c.sampling.min_p ||
                      (c.sampling.top_p < 1.0F && mass >= c.sampling.top_p * total))) {
            break;
        }
        out[order[i].second] = weights[i];
        mass += weights[i];
    }
    for (auto& [id, weight] : out) { weight /= mass; }
    return out;
}

// Pearson's statistic of `draws` tokens against `expected`; cells expected below 5 are pooled.
std::map<TokenId, std::uint32_t>
check_frequencies(const std::string& name, const std::map<TokenId, double>& expected,
                  const std::function<TokenId(std::uint32_t)>& draw, std::uint32_t draws) {
    std::map<TokenId, std::uint32_t> seen;
    for (std::uint32_t i = 0; i < draws; ++i) { ++seen[draw(i)]; }
    double statistic = 0, pooled_expected = 0, pooled_seen = 0;
    int cells = 0;
    for (const auto& [id, count] : seen) {
        if (!expected.contains(id)) {
            check(false, name + ": drew token " + std::to_string(id) + ", outside the filters");
            return seen;
        }
    }
    for (const auto& [id, probability] : expected) {
        const double mean = probability * draws;
        const double got  = seen.contains(id) ? seen[id] : 0;
        if (mean < 5) {
            pooled_expected += mean;
            pooled_seen += got;
            continue;
        }
        statistic += (got - mean) * (got - mean) / mean;
        ++cells;
    }
    if (pooled_expected > 0) {
        statistic += (pooled_seen - pooled_expected) * (pooled_seen - pooled_expected) /
                     std::max(pooled_expected, 1.0);
        ++cells;
    }
    const double limit = cells > 1 ? chi_square_limit(cells - 1) : 1e-9;
    std::printf("  %-34s %3zu tokens, chi-square %7.2f (limit %.2f)\n", name.c_str(),
                expected.size(), statistic, limit);
    check(statistic <= limit, name + ": the frequencies do not follow the distribution");
    return seen;
}

// Two samples of the same size against each other (cells of at least 10 tokens together).
void check_same(const std::string& name, const std::map<TokenId, std::uint32_t>& a,
                const std::map<TokenId, std::uint32_t>& b) {
    std::map<TokenId, std::pair<double, double>> cells;
    for (const auto& [id, count] : a) { cells[id].first = count; }
    for (const auto& [id, count] : b) { cells[id].second = count; }
    double statistic = 0;
    int used         = 0;
    for (const auto& [id, pair] : cells) {
        const double sum = pair.first + pair.second;
        if (sum < 10) { continue; }
        statistic += (pair.first - pair.second) * (pair.first - pair.second) / sum;
        ++used;
    }
    const double limit = used > 1 ? chi_square_limit(used - 1) : 1e-9;
    std::printf("  %-34s            chi-square %7.2f (limit %.2f)\n", name.c_str(), statistic,
                limit);
    check(statistic <= limit, name + ": the two samplers differ");
}

void noise_distribution() {
    constexpr int kDraws = 1 << 21;
    std::vector<double> values(kDraws);
    double mean = 0, square = 0;
    for (int i = 0; i < kDraws; ++i) {
        const double g = gumbel_noise(0x5eedULL + std::uint64_t(i % 7), std::uint32_t(i / 4096),
                                      std::uint32_t(i % 4096) * 49U);
        values[std::size_t(i)] = g;
        mean += g / kDraws;
        square += g * g / kDraws;
    }
    std::sort(values.begin(), values.end());
    double distance = 0; // Kolmogorov-Smirnov
    for (int i = 0; i < kDraws; ++i) {
        const double cdf = std::exp(-std::exp(-values[std::size_t(i)]));
        distance         = std::max(
            {distance, std::abs(cdf - double(i) / kDraws), std::abs(cdf - double(i + 1) / kDraws)});
    }
    const double variance = square - mean * mean;
    const double scaled   = distance * std::sqrt(double(kDraws));
    std::printf("  noise: mean %.5f (0.57722), variance %.5f (1.64493), KS %.3f (limit 2.69)\n",
                mean, variance, scaled);
    check(std::abs(mean - 0.5772157) < 0.005 && std::abs(variance - 1.6449341) < 0.01 &&
              scaled < 2.69,
          "the noise is not a standard Gumbel variable");
}

std::vector<float> make_logits(std::uint32_t seed, std::size_t size, float spread) {
    std::mt19937 engine(seed);
    std::vector<float> out(size);
    for (float& value : out) {
        value = spread * float(engine() >> 8) / float(1 << 24) - spread / 2;
    }
    return out;
}

void frequencies() {
    constexpr std::uint32_t kDraws = 100000;
    constexpr int kCap             = 64;
    std::vector<float> logits      = make_logits(3, 120, 9.0F);
    logits[17] = logits[101] = 5.0F; // two equal best tokens
    logits[40]               = -INFINITY;
    const std::vector<Case> cases{
        {"T 1, top-k 64, top-p 0.95", {.temperature = 1, .top_k = 64, .top_p = 0.95F}, {}},
        {"T 0.7, top-k 20", {.temperature = 0.7F, .top_k = 20}, {}},
        {"T 1.3, no limit", {.temperature = 1.3F, .top_k = 0}, {}},
        {"T 1, min-p 0.1", {.temperature = 1, .top_k = 64, .min_p = 0.1F}, {}},
        {"T 1, penalties, top-p 0.9",
         {.temperature       = 1,
          .top_k             = 64,
          .top_p             = 0.9F,
          .presence_penalty  = 0.8F,
          .frequency_penalty = 0.4F},
         {17, 17, 17, 99, 5}},
        {"T 1, top-p 0.01", {.temperature = 1, .top_k = 64, .top_p = 0.01F}, {}},
    };
    for (Case c : cases) {
        c.sampling.seed     = 474875829263702565ULL;
        const auto expected = distribution(logits, c, kCap);
        const auto drawn    = check_frequencies(
            c.name + ", positions", expected,
            [&](std::uint32_t i) {
                return sample_host(logits, c.sampling, c.generated, i, {kCap});
            },
            kDraws);
        check_frequencies(
            c.name + ", seeds", expected,
            [&](std::uint32_t i) {
                ResolvedSamplingParameters sampling = c.sampling;
                sampling.seed                       = i;
                return sample_host(logits, sampling, c.generated, 1234, {kCap});
            },
            kDraws);
        const auto cumulative = check_frequencies(
            c.name + ", cumulative", expected,
            [&](std::uint32_t i) {
                return sample_host(logits, c.sampling, c.generated, i,
                                   {kCap, HostDraw::InverseCdf});
            },
            kDraws);
        check_same(c.name + ", both", drawn, cumulative);
    }
}

// (token of position 2 i, token of position 2 i + 1) over four tokens: 16 cells of the product.
void consecutive_positions() {
    const std::vector<float> logits{0.0F, 0.7F, -0.4F, 1.1F};
    const Case c{"pairs", {.temperature = 1, .top_k = 64, .seed = 77}, {}};
    const auto single = distribution(logits, c, 64);
    std::map<TokenId, double> pairs;
    for (const auto& [a, p] : single) {
        for (const auto& [b, q] : single) { pairs[a * 4 + b] = p * q; }
    }
    check_frequencies(
        "consecutive positions", pairs,
        [&](std::uint32_t i) {
            return sample_host(logits, c.sampling, {}, 2 * i, {64}) * 4 +
                   sample_host(logits, c.sampling, {}, 2 * i + 1, {64});
        },
        200000);
}

void temperature_zero() {
    std::mt19937 engine(5);
    for (int round = 0; round < 300; ++round) {
        std::vector<float> logits = make_logits(engine(), 400, 6.0F);
        for (float& value : logits) { value = std::round(value * 8) / 8; } // many ties
        std::vector<TokenId> generated;
        for (int i = 0; i < 40; ++i) { generated.push_back(TokenId(engine() % 400)); }
        ResolvedSamplingParameters sampling{.top_k = 1 + int(engine() % 64), .seed = engine()};
        if (round % 2 == 1) {
            sampling.presence_penalty  = 0.5F;
            sampling.frequency_penalty = 0.25F;
        }
        TokenId best      = -1;
        double best_value = -INFINITY;
        for (std::size_t v = 0; v < logits.size(); ++v) {
            const auto count = std::count(generated.begin(), generated.end(), TokenId(v));
            const double value =
                logits[v] -
                (count > 0 ? sampling.presence_penalty + sampling.frequency_penalty * double(count)
                           : 0.0);
            if (value > best_value) {
                best_value = value;
                best       = TokenId(v);
            }
        }
        check(sample_host(logits, sampling, generated, std::uint32_t(round), {64}) == best,
              "temperature 0 is not the best token");
    }
}

void allowed_tokens() {
    std::mt19937 engine(6);
    for (int round = 0; round < 600; ++round) {
        // 397: the mask's last word is partly outside the vocabulary.
        std::vector<float> logits = make_logits(engine(), 397, 6.0F);
        std::vector<TokenId> generated;
        for (int i = 0; i < 40; ++i) { generated.push_back(TokenId(engine() % logits.size())); }
        ResolvedSamplingParameters sampling{.temperature      = round % 3 == 0 ? 0.0F : 0.9F,
                                            .top_k            = int(engine() % 65),
                                            .top_p            = round % 2 == 0 ? 0.9F : 1.0F,
                                            .min_p            = 0.02F,
                                            .presence_penalty = 0.5F,
                                            .seed             = engine()};
        const unsigned share = round % 5 == 0 ? 64U : 2U;
        std::vector<std::uint32_t> mask((logits.size() + 31U) / 32U, 0U);
        mask.back()                  = ~0U << (logits.size() % 32U); // bits of no token
        std::vector<float> forbidden = logits;
        const std::size_t kept       = engine() % logits.size();
        for (std::size_t v = 0; v < logits.size(); ++v) {
            if (v == kept || engine() % share == 0U) {
                mask[v / 32U] |= 1U << (v % 32U);
            } else {
                forbidden[v] = -INFINITY;
            }
        }
        check(sample_host(logits, sampling, generated, std::uint32_t(round), {64}, mask) ==
                  sample_host(forbidden, sampling, generated, std::uint32_t(round), {64}),
              "the allowed mask is not the same choice as forbidden logits");
    }
}

void cumulative_draws() {
    std::mt19937 engine(8);
    int differ_from_gumbel = 0;
    for (int round = 0; round < 3000; ++round) {
        std::vector<float> logits = make_logits(engine(), 397, 6.0F);
        if (round % 2 == 0) { // many ties, also across the ranking's end
            for (float& value : logits) { value = std::round(value * 8) / 8; }
        }
        std::vector<TokenId> generated;
        for (int i = 0; i < 40; ++i) { generated.push_back(TokenId(engine() % logits.size())); }
        const ResolvedSamplingParameters sampling{
            .temperature       = round % 11 == 0 ? 0.0F : 0.3F * float(1 + round % 5),
            .top_k             = int(engine() % 25),
            .top_p             = round % 3 == 0 ? 1.0F : 0.9F,
            .min_p             = round % 4 == 0 ? 0.05F : 0.0F,
            .presence_penalty  = round % 5 < 2 ? 0.5F : 0.0F,
            .frequency_penalty = round % 5 == 1 ? 0.25F : 0.0F,
            .seed              = (std::uint64_t(engine()) << 32U) | engine()};
        std::vector<std::uint32_t> mask;
        std::vector<float> admitted = logits;
        if (round % 3 == 1) {
            mask.assign((logits.size() + 31U) / 32U, 0U);
            const std::size_t kept = engine() % logits.size();
            for (std::size_t v = 0; v < logits.size(); ++v) {
                if (v == kept || engine() % 4U == 0U) {
                    mask[v / 32U] |= 1U << (v % 32U);
                } else {
                    admitted[v] = -INFINITY;
                }
            }
        }
        const auto position = std::uint32_t(engine() % 100000);
        const HostSamplerRule rule{20, HostDraw::InverseCdf};
        const TokenId token  = sample_host(logits, sampling, generated, position, rule, mask);
        const TokenId wanted = sampling.temperature > 0.0F
                                   ? cumulative_sampler(admitted, sampling, generated, position, 20)
                                   : sample_host(logits, sampling, generated, position, {20}, mask);
        check(token == wanted, "round " + std::to_string(round) +
                                   ": the cumulative draw is another token than its contract's");
        differ_from_gumbel +=
            token != sample_host(logits, sampling, generated, position, {20}, mask);
    }
    check(differ_from_gumbel > 300, "the two draws give the same tokens");
}

void candidates() {
    std::mt19937 engine(7);
    for (int round = 0; round < 600; ++round) {
        std::vector<float> logits = make_logits(engine(), 500, 6.0F);
        if (round % 2 == 0) { // many ties, also across the ranking's end
            for (float& value : logits) { value = std::round(value * 8) / 8; }
        }
        for (std::size_t v = round % 7; v < logits.size(); v += 7) { logits[v] = -INFINITY; }
        // The two rules in use.
        const HostSamplerRule rule = round % 4 < 2 ? HostSamplerRule{64, HostDraw::Gumbel}
                                                   : HostSamplerRule{20, HostDraw::InverseCdf};
        const int cap              = rule.max_candidates;
        const ResolvedSamplingParameters sampling{.temperature = round % 3 == 0 ? 0.0F : 0.9F,
                                                  .top_k       = int(engine() % 80),
                                                  .top_p       = round % 8 < 4 ? 0.9F : 1.0F,
                                                  .min_p       = 0.02F,
                                                  .seed        = engine()};
        std::vector<float> order = logits;
        std::sort(order.begin(), order.end(), std::greater<>());
        const float threshold = order[std::size_t(cap - 1 + round % 40)];
        std::vector<std::pair<TokenId, float>> kept;
        for (std::size_t v = 0; v < logits.size(); ++v) {
            if (logits[v] >= threshold) { kept.emplace_back(TokenId(v), logits[v]); }
        }
        std::shuffle(kept.begin(), kept.end(), engine);
        check(samples_from_candidates(sampling) &&
                  sample_host_candidates(kept, sampling, std::uint32_t(round), rule) ==
                      sample_host(logits, sampling, {}, std::uint32_t(round), rule),
              "the candidates are not the same choice as the whole column");
    }
    check(!samples_from_candidates({.presence_penalty = 0.5F}) &&
              !samples_from_candidates({.frequency_penalty = 0.5F}),
          "penalties need the whole column");
}

// Two score sets p, q drawn with the same noise agree on token y with probability
// 1 / sum_j max(p_j / p_y, q_j / q_y).
void shared_draws() {
    const std::vector<float> p = make_logits(21, 40, 7.0F);
    std::vector<float> q       = p;
    const auto shift           = make_logits(22, 40, 2.0F);
    for (std::size_t i = 0; i < q.size(); ++i) { q[i] += shift[i]; }
    ResolvedSamplingParameters sampling{.temperature = 1, .top_k = 64, .seed = 9};
    double expected = 0, by_argmax = 0, total = 0;
    const auto best_q = std::size_t(std::max_element(q.begin(), q.end()) - q.begin());
    for (std::size_t y = 0; y < p.size(); ++y) {
        double sum = 0;
        for (std::size_t j = 0; j < p.size(); ++j) {
            sum += std::exp(std::max(double(p[j]) - p[y], double(q[j]) - q[y]));
        }
        expected += 1 / sum;
        total += std::exp(double(p[y]));
    }
    by_argmax                      = std::exp(double(p[best_q])) / total;
    constexpr std::uint32_t kDraws = 200000;
    std::uint32_t agreed           = 0;
    for (std::uint32_t i = 0; i < kDraws; ++i) {
        agreed += sample_host(p, sampling, {}, i, {64}) == sample_host(q, sampling, {}, i, {64});
    }
    const double rate = double(agreed) / kDraws;
    std::printf("  same noise: agree %.4f (closed form %.4f); the most likely token %.4f\n", rate,
                expected, by_argmax);
    check(std::abs(rate - expected) < 5 * std::sqrt(expected * (1 - expected) / kDraws),
          "draws with the same noise do not agree as the closed form says");
}

} // namespace

int main() {
    noise_distribution();
    frequencies();
    consecutive_positions();
    temperature_zero();
    allowed_tokens();
    cumulative_draws();
    candidates();
    shared_draws();
    std::printf("%s host sampler\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
