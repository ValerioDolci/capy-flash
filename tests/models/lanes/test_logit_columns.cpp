// The host sampler over the logit columns of a step or a round (models/lanes/logit_columns.h):
// every draw is the token sample_host takes from the whole column on the Host, with the sampler
// rules of Muse Glimmer (64 tokens, the Gumbel noise, padded columns) and of Inkling 2 (20 tokens,
// one uniform per position); at a temperature and greedy, with top-k, top-p and min-p, with
// penalties and token masks (which read the column) and without (which read its candidates), over
// columns with random logits, with many equal ones and with more equal ones than the candidates
// have room for, in any order of the columns, and after the next bind. The columns whose rows are
// split over two devices (over two streams of the only one there is) give the same tokens.

#include "core/device.h"
#include "core/device_scope.h"
#include "core/host_sampler.h"
#include "models/lanes/logit_columns.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using ninfer::models::lanes::LogitColumns;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cout << "  FAIL " << what << "\n";
        ++failures;
    }
}

struct Family {
    std::string_view name;
    HostSamplerRule rule;
    std::int32_t vocab, rows, columns;
};

// Column c: random logits; every third one rounded so that a few tie at the top; the last one so
// coarse that thousands do.
std::vector<float> make_columns(const Family& family, std::uint32_t seed) {
    std::vector<float> out(std::size_t(family.rows) * std::size_t(family.columns));
    std::mt19937 engine(seed);
    std::normal_distribution<float> logit(0.0F, 3.0F);
    for (std::int32_t c = 0; c < family.columns; ++c) {
        float* column = out.data() + std::size_t(c) * std::size_t(family.rows);
        for (std::int32_t v = 0; v < family.vocab; ++v) {
            const float value = logit(engine);
            column[v]         = c == family.columns - 1 ? std::min(std::round(value), 5.0F)
                                : c % 3 == 1            ? std::round(value * 8.0F) / 8.0F
                                                        : value;
            if (v % 1009 == 7) { column[v] = -std::numeric_limits<float>::infinity(); }
        }
        for (std::int32_t v = family.vocab; v < family.rows; ++v) { column[v] = 1000.0F; }
    }
    return out;
}

// The rows [first, first + count) of the columns [rows, C].
std::vector<float> rows_of(const std::vector<float>& columns, std::int32_t rows, std::int32_t first,
                           std::int32_t count) {
    std::vector<float> out;
    for (std::size_t at = 0; at < columns.size(); at += std::size_t(rows)) {
        const auto begin = columns.begin() + std::ptrdiff_t(at) + first;
        out.insert(out.end(), begin, begin + count);
    }
    return out;
}

void run_family(const Family& family, int peer_device) {
    DeviceContext device;
    const DeviceContext peer_context(peer_device);
    device.bind_to_current_thread();
    const LogitColumns::Device here{0, device.stream}, peer{peer_device, peer_context.stream};
    LogitColumns columns(here, family.vocab, family.columns, family.rule, family.name);
    LogitColumns split(here, family.vocab, family.columns, family.rule, family.name, peer);
    const std::int32_t half = family.rows / 2;
    std::mt19937 engine(11);
    int draws = 0, from_candidates = 0;
    for (std::uint32_t round = 0; round < 6; ++round) {
        // Fewer columns than there is room for, too.
        const std::int32_t bound        = round % 3 == 2 ? 1 : family.columns;
        const std::vector<float> logits = make_columns(family, 100 + round);
        const DeviceBuffer on_device    = to_device(logits);
        columns.bind(Tensor(on_device.p, DType::FP32, {family.rows, bound}));
        const DeviceBuffer first_rows = to_device(rows_of(logits, family.rows, 0, half));
        const DeviceBuffer peer_rows  = [&] {
            const ScopedCurrentDevice scope(peer_device);
            return to_device(rows_of(logits, family.rows, half, family.rows - half));
        }();
        split.bind(Tensor(first_rows.p, DType::FP32, {half, bound}),
                   Tensor(peer_rows.p, DType::FP32, {family.rows - half, bound}));
        std::vector<std::int32_t> order(std::size_t(3 * bound));
        for (std::size_t i = 0; i < order.size(); ++i) { order[i] = std::int32_t(i) % bound; }
        std::shuffle(order.begin(), order.end(), engine);
        for (const std::int32_t c : order) {
            const std::span<const float> column(logits.data() +
                                                    std::size_t(c) * std::size_t(family.rows),
                                                std::size_t(family.vocab));
            std::vector<TokenId> generated;
            for (int i = 0; i < 30; ++i) {
                generated.push_back(TokenId(engine() % std::uint32_t(family.vocab)));
            }
            generated.push_back(
                TokenId(std::max_element(column.begin(), column.end()) - column.begin()));
            std::vector<std::uint32_t> mask((std::size_t(family.vocab) + 31U) / 32U, 0U);
            for (int i = 0; i < 5000; ++i) {
                const std::uint32_t v = engine() % std::uint32_t(family.vocab);
                mask[v / 32U] |= 1U << (v % 32U);
            }
            const std::uint64_t seed     = (std::uint64_t(engine()) << 32U) | engine();
            const std::uint32_t position = engine() % 800000U;
            const ResolvedSamplingParameters choices[] = {
                {.temperature = 1.0F, .seed = seed},
                {.temperature = 1.0F, .top_k = 64, .top_p = 0.95F, .seed = seed},
                {.temperature = 0.6F, .top_k = 5, .min_p = 0.05F, .seed = seed},
                {.temperature = 1.5F, .top_k = 0, .seed = seed},
                {.temperature = 0.0F, .seed = seed},
                {.temperature = 1.0F, .top_p = 0.9F, .presence_penalty = 0.8F, .seed = seed},
                {.temperature = 0.0F, .frequency_penalty = 2.0F, .seed = seed},
            };
            for (const ResolvedSamplingParameters& sampling : choices) {
                for (const bool masked : {false, true}) {
                    const std::span<const std::uint32_t> allowed =
                        masked ? std::span<const std::uint32_t>(mask)
                               : std::span<const std::uint32_t>();
                    const TokenId wanted =
                        sample_host(column, sampling, generated, position, family.rule, allowed);
                    ++draws;
                    from_candidates += !masked && samples_from_candidates(sampling);
                    for (LogitColumns* source : {&columns, &split}) {
                        const TokenId got = source->draw(c, sampling, generated, position, allowed);
                        check(got == wanted,
                              std::string(family.name) + (source == &split ? " split" : "") +
                                  " column " + std::to_string(c) + " T " +
                                  std::to_string(sampling.temperature) + (masked ? " masked" : "") +
                                  ": token " + std::to_string(got) + ", not " +
                                  std::to_string(wanted));
                    }
                }
            }
        }
    }
    const auto refuses = [&](auto&& call) {
        try {
            call();
        } catch (const std::logic_error& error) {
            return std::string_view(error.what()).starts_with(family.name);
        }
        return false;
    };
    check(refuses([&] { (void)columns.draw(family.columns, {}, {}, 0, {}); }),
          "a draw outside the bound columns was accepted");
    const DeviceBuffer wide(std::size_t(family.rows) * std::size_t(family.columns + 1) * 4);
    check(refuses([&] {
              columns.bind(Tensor(wide.p, DType::FP32, {family.rows, family.columns + 1}));
          }),
          "more columns than planned were bound");
    check(refuses([&] { columns.bind(Tensor(wide.p, DType::FP32, {half, 1})); }),
          "half of the rows were bound as the whole columns");
    check(refuses([&] {
              columns.bind(Tensor(wide.p, DType::FP32, {half, 1}),
                           Tensor(wide.p, DType::FP32, {family.rows - half, 1}));
          }),
          "split columns were bound without a peer");
    std::cout << "  " << family.name << ": " << draws << " draws, " << from_candidates
              << " without penalties and mask\n";
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int devices = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    const int peer = devices > 1 ? 1 : 0;
    run_family({"Glimmer", {64, HostDraw::Gumbel}, 202048, 202240, 16}, peer);
    run_family({"Inkling 2", {20, HostDraw::InverseCdf}, 201024, 201024, 8}, peer);
    std::cout << (failures == 0 ? "OK" : "FAIL") << " logit columns\n";
    return failures == 0 ? 0 : 1;
}
