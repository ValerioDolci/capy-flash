// greedy_argmax_f32 (m5_head.h) against a host oracle of its contract: columns with and without
// configs, presence and frequency penalties, masks, columns of a positive temperature, exact ties,
// signed zeros, NaN and infinities, columns without a candidate, and token domains that end inside
// a block's rows, a thread's or before the first rows of most blocks.
#include "core/device.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/sampling.h"
#include "ops/op_tester.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;

namespace {

constexpr int kUnwritten = -77;

struct Column {
    float temperature = 0.0F;
    float presence    = 0.0F;
    float frequency   = 0.0F;
    bool masked       = false;
};

// The contract: the lowest index among the largest finite adjusted values of the legal rows.
int oracle(const float* logits, std::int32_t domain, const Column* config,
           const std::vector<int>& counts, const std::vector<std::uint32_t>& mask) {
    if (config != nullptr && config->temperature > 0.0F) { return kUnwritten; }
    int best    = kUnwritten;
    float value = 0.0F;
    for (std::int32_t v = 0; v < domain; ++v) {
        const auto at = static_cast<std::size_t>(v);
        if (config != nullptr && config->masked && ((mask[at / 32] >> (at % 32)) & 1U) == 0U) {
            continue;
        }
        float adjusted = logits[at];
        if (config != nullptr) {
            adjusted = std::fma(-config->presence, counts[at] > 0 ? 1.0F : 0.0F, adjusted);
            adjusted = std::fma(-config->frequency, static_cast<float>(counts[at]), adjusted);
        }
        if (!std::isfinite(adjusted)) { continue; }
        if (best == kUnwritten || adjusted > value) {
            best  = v;
            value = adjusted;
        }
    }
    return best;
}

int run_case(const std::string& label, std::int32_t rows, std::int32_t domain,
             const std::vector<Column>& columns, bool configured, float quantum,
             std::uint32_t seed) {
    const auto B = static_cast<std::int32_t>(columns.size());
    std::vector<float> logits(static_cast<std::size_t>(rows) * columns.size());
    fill_uniform(logits, seed, -30.0F, 30.0F);
    const float inf = std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        // Multiples of the quantum tie often; the penalties below are multiples of it too.
        logits[i] = std::floor(logits[i] / quantum) * quantum;
        if (i % 13 == 5) { logits[i] = std::nanf(""); }
        if (i % 17 == 3) { logits[i] = i % 2 == 0 ? inf : -inf; }
        const auto v = static_cast<std::int32_t>(i % static_cast<std::size_t>(rows));
        if (v >= domain) { logits[i] = 1000.0F; } // past the domain: never chosen
    }
    // The last column has no candidate.
    if (B > 2) {
        for (std::int32_t v = 0; v < domain; ++v) {
            logits[static_cast<std::size_t>(B - 1) * static_cast<std::size_t>(rows) +
                   static_cast<std::size_t>(v)] = v % 2 == 0 ? -inf : std::nanf("");
        }
    }
    std::vector<int> counts(static_cast<std::size_t>(domain));
    for (std::size_t v = 0; v < counts.size(); ++v) {
        counts[v] = v % 3 == 0 ? static_cast<int>(v % 5) : 0;
    }
    std::vector<std::uint32_t> mask(static_cast<std::size_t>(domain) / 32 + 1);
    for (std::size_t w = 0; w < mask.size(); ++w) {
        mask[w] = 0x9E3779B9U * static_cast<std::uint32_t>(w + 1);
    }
    const DeviceBuffer logits_d = to_device(logits);
    const DeviceBuffer counts_d = to_device(counts);
    const DeviceBuffer mask_d   = to_device(mask);
    std::vector<ops::SamplingConfig> configs(columns.size());
    std::vector<int> expected(columns.size());
    for (std::size_t b = 0; b < columns.size(); ++b) {
        const Column& column         = columns[b];
        configs[b].temperature       = column.temperature;
        configs[b].presence_penalty  = column.presence;
        configs[b].frequency_penalty = column.frequency;
        const bool penalized         = column.presence != 0.0F || column.frequency != 0.0F;
        configs[b].token_counts      = penalized ? static_cast<int*>(counts_d.p) : nullptr;
        if (column.masked) {
            configs[b].mask.words  = static_cast<const std::uint32_t*>(mask_d.p);
            configs[b].mask.stride = static_cast<std::int32_t>(mask.size());
        }
        expected[b] = oracle(logits.data() + b * static_cast<std::size_t>(rows), domain,
                             configured ? &column : nullptr, counts, mask);
    }
    const DeviceBuffer configs_d = to_device(configs);
    DeviceBuffer out_d           = to_device(std::vector<int>(columns.size(), kUnwritten));
    const Tensor lt(logits_d.p, DType::FP32, {rows, B});
    Tensor ot(out_d.p, DType::I32, {B});
    const DeviceContext device;
    ops::greedy_argmax_f32(
        lt, configured ? static_cast<const ops::SamplingConfig*>(configs_d.p) : nullptr, domain, ot,
        device.stream);
    cuda_synchronize(device.stream);
    return verify_exact(label.c_str(), from_device<int>(out_d, columns.size()), expected);
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const std::vector<Column> mixed{{},
                                    {.presence = 0.5F},
                                    {.frequency = 0.25F},
                                    {.temperature = 0.7F},
                                    {.masked = true},
                                    {.presence = 1.5F, .frequency = 0.5F, .masked = true},
                                    {}};
    int failures       = 0;
    std::uint32_t seed = 7100;
    // Nemo's vocabulary, one rank's half of it, and domains around the rows of a block
    // (1024 threads x 4 rows) and of a thread.
    for (const auto& [rows, domain] :
         {std::pair{262144, 262144}, std::pair{262144, 262017}, std::pair{131072, 131072},
          std::pair{40000, 32769}, std::pair{4100, 4097}, std::pair{64, 3}, std::pair{1, 1}}) {
        for (const float quantum : {0.25F, 8.0F}) {
            for (const bool configured : {false, true}) {
                const std::string label = "greedy_argmax_f32 rows=" + std::to_string(rows) +
                                          " domain=" + std::to_string(domain) +
                                          " quantum=" + std::to_string(quantum) +
                                          (configured ? " configs" : " plain");
                failures += run_case(label, rows, domain, mixed, configured, quantum, ++seed);
                failures +=
                    run_case(label + " B=1", rows, domain, {Column{}}, configured, quantum, ++seed);
            }
        }
    }
    failures += run_case("greedy_argmax_f32 B=40", 262144, 262144, std::vector<Column>(40), true,
                         0.25F, ++seed);
    std::cout << (failures ? "FAIL" : "OK") << " greedy_argmax_f32\n";
    return failures ? 1 : 0;
}
