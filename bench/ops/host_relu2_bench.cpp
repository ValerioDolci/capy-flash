// Microbenchmark: HostRelu2Executor (the relu² routed experts on the CPU) at the decode's shapes,
// against its CPU budget (t <= the bytes it reads / 50 GB/s).
//
//   ninfer_host_relu2_bench [--threads 6,12] [--missing 1,2,3,5,10] [--tokens 2] [--columns 1]
//                           [--layers 2] [--calls 400] [--isa avx512|avx2]
//
// Banks: `layers` layers of 512 experts (1.71 GB each) of random mxfp4 codes, in anonymous memory
// with transparent huge pages; W1 and the inputs share an offset that leaves 15 % of the neurons
// active, the released model's share in decode. A point runs `calls` calls; every call takes
// `missing` experts not read since the last pass over all the banks (shuffled order), so their
// weights come from DRAM, not from the L3. One call is HostRelu2Executor::run on a HostCpuPool of N
// members spread over the CCDs (the engine's placement): T tokens, each expert routed by `columns`
// of them (a prompt chunk: --missing 40 --tokens 64 --columns 3). Reports per point the median, p10
// and p90 of the call time, the rate over the bytes one column's experts read (W1, W2's scale words
// and the codes of the active neurons: 2.0 MB per expert), the budget and, per thread count, the
// least-squares line t = c + a * missing.

#include "ops/host_moe/host_moe_executor.h"
#include "ops/host_relu2/host_relu2_executor.h"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace h = ninfer::ops::host;

constexpr std::int32_t kExperts = 512;
constexpr std::int32_t kH       = h::HostRelu2Executor::kHidden;
constexpr std::int32_t kI       = h::HostRelu2Executor::kIntermediate;
constexpr std::int32_t kTopK    = 10;
constexpr std::int64_t kUpCodes = std::int64_t{kI} * kH / 2, kUpScales = std::int64_t{kI} * kH / 32;
constexpr std::int64_t kDownCodes   = std::int64_t{kH} * kI / 2;
constexpr std::int64_t kDownScales  = std::int64_t{kH} * kI / 32;
constexpr std::int64_t kExpertBytes = kUpCodes + kUpScales + kDownCodes + kDownScales;
constexpr double kActive            = 0.15;
constexpr double kReadBytes         = kUpCodes + kUpScales + kActive * kDownCodes + kDownScales;
constexpr double kBudgetGBs         = 50.0;

// The offset: every row of W1 has the code of -1 in its first kOffset columns, where every input
// is 1.5; the other columns add a sum of deviation 0.96 times that much.
constexpr std::int32_t kOffset    = 32;
constexpr std::uint8_t kMinusOnes = 0xAA;
constexpr std::uint8_t kUpScale   = 120;

std::vector<std::int32_t> parse_list(const std::string& s) {
    std::vector<std::int32_t> v;
    std::stringstream ss(s);
    std::string x;
    while (std::getline(ss, x, ',')) { v.push_back(std::stoi(x)); }
    return v;
}

// One layer's four planes, experts in id order. Random down codes are random in any layout.
struct Layer {
    std::uint8_t* base = nullptr;
    std::size_t bytes  = 0;
    h::HostRelu2Layer view;

    explicit Layer(std::uint64_t seed) {
        bytes   = static_cast<std::size_t>(kExpertBytes) * kExperts;
        void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) { throw std::runtime_error("mmap failed"); }
        madvise(p, bytes, MADV_HUGEPAGE);
        base               = static_cast<std::uint8_t*>(p);
        std::uint8_t* up_c = base;
        std::uint8_t* up_s = up_c + kUpCodes * kExperts;
        std::uint8_t* dn_c = up_s + kUpScales * kExperts;
        std::uint8_t* dn_s = dn_c + kDownCodes * kExperts;
        std::uint64_t x    = seed * 0x9E3779B97F4A7C15ULL + 1;
        auto next          = [&x] {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            return x;
        };
        const auto fill_codes = [&](std::uint8_t* q, std::int64_t n) {
            for (std::int64_t i = 0; i + 8 <= n; i += 8) {
                const std::uint64_t v = next();
                std::memcpy(q + i, &v, 8);
            }
        };
        fill_codes(up_c, kUpCodes * kExperts);
        for (std::int64_t row = 0; row < std::int64_t{kI} * kExperts; ++row) {
            std::memset(up_c + row * (kH / 2), kMinusOnes, kOffset / 2);
        }
        std::memset(up_s, kUpScale, static_cast<std::size_t>(kUpScales) * kExperts);
        fill_codes(dn_c, kDownCodes * kExperts);
        for (std::int64_t i = 0; i < kDownScales * kExperts; ++i) {
            dn_s[i] = static_cast<std::uint8_t>(110 + next() % 17);
        }
        view = {up_c, up_s, dn_c, dn_s, kUpCodes, kUpScales, kDownCodes, kDownScales, kExperts};
    }

    ~Layer() {
        if (base != nullptr) { munmap(base, bytes); }
    }

    Layer(const Layer&)            = delete;
    Layer& operator=(const Layer&) = delete;
};

struct Point {
    double median = 0, p10 = 0, p90 = 0;
};

} // namespace

int main(int argc, char** argv) {
    std::vector<std::int32_t> threads = {6, 12}, missing = {1, 2, 3, 5, 10}, tokens = {2};
    std::int32_t layers = 2, calls = 400, columns = 1;
    std::optional<h::HostRelu2Isa> isa;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next           = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value of " + a); }
            return argv[++i];
        };
        if (a == "--threads") {
            threads = parse_list(next());
        } else if (a == "--missing") {
            missing = parse_list(next());
        } else if (a == "--tokens") {
            tokens = parse_list(next());
        } else if (a == "--columns") {
            columns = std::stoi(next());
        } else if (a == "--layers") {
            layers = std::stoi(next());
        } else if (a == "--calls") {
            calls = std::stoi(next());
        } else if (a == "--isa") {
            const std::string v = next();
            isa                 = v == "avx2" ? h::HostRelu2Isa::Avx2 : h::HostRelu2Isa::Avx512Bf16;
        } else {
            std::fprintf(stderr, "usage: see the header of host_relu2_bench.cpp\n");
            return 2;
        }
    }
    const h::HostRelu2Isa run_isa = isa.value_or(h::host_relu2_isa());
    if (!h::host_relu2_isa_supported(run_isa)) {
        std::printf("SKIP: the CPU does not run %s\n", h::host_relu2_isa_name(run_isa));
        return 77;
    }
    std::vector<std::unique_ptr<Layer>> banks;
    for (std::int32_t l = 0; l < layers; ++l) {
        banks.push_back(std::make_unique<Layer>(static_cast<std::uint64_t>(l) + 1));
    }
    // Every (layer, expert) once per pass, shuffled.
    std::vector<std::pair<std::int32_t, std::int32_t>> order;
    for (std::int32_t l = 0; l < layers; ++l) {
        for (std::int32_t e = 0; e < kExperts; ++e) { order.emplace_back(l, e); }
    }
    std::mt19937_64 rng(5150);
    std::size_t cursor = order.size();
    std::printf("HostRelu2Executor, %s, %d layer(s) of 512 experts (%.2f GB), %.0f of %lld B read "
                "per expert, budget %.0f GB/s\n",
                h::host_relu2_isa_name(run_isa), layers,
                static_cast<double>(kExpertBytes) * kExperts * layers / 1e9, kReadBytes,
                static_cast<long long>(kExpertBytes), kBudgetGBs);
    const std::int32_t max_tokens  = *std::max_element(tokens.begin(), tokens.end());
    const std::int32_t min_tokens  = *std::min_element(tokens.begin(), tokens.end());
    const std::int32_t max_missing = *std::max_element(missing.begin(), missing.end());
    if (columns < 1 || columns > min_tokens || max_missing * columns > min_tokens * kTopK) {
        std::fprintf(stderr,
                     "--columns: at most --tokens, and --missing x --columns pairs must fit "
                     "in 10 positions per token\n");
        return 2;
    }
    std::vector<std::uint16_t> x(static_cast<std::size_t>(max_tokens) * kH);
    for (std::size_t i = 0; i < x.size(); ++i) {
        // BF16 values: the offset's, then |x| <= 1.
        const float f =
            i % kH < kOffset
                ? 1.5F
                : static_cast<float>(static_cast<std::int32_t>(rng() % 2001) - 1000) / 1000.0F;
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        x[i] = static_cast<std::uint16_t>(u >> 16);
    }
    std::vector<float> out(static_cast<std::size_t>(max_tokens) * kH);
    for (const std::int32_t n : threads) {
        const auto cpus = h::spread_cpus(n);
        h::HostCpuPool pool(cpus);
        h::HostRelu2Executor executor(pool, max_tokens, kTopK,
                                      h::HostRelu2Executor::Options{run_isa});
        for (const std::int32_t T : tokens) {
            std::vector<double> fit_m, fit_t;
            for (const std::int32_t m : missing) {
                std::vector<double> us;
                us.reserve(static_cast<std::size_t>(calls));
                std::vector<std::int32_t> ids(static_cast<std::size_t>(T) * kTopK, -1);
                std::vector<float> w(static_cast<std::size_t>(T) * kTopK, 0.1F);
                for (std::int32_t c = -20; c < calls; ++c) {
                    // The call's experts: `m` of one layer not read in this pass.
                    std::vector<std::int32_t> picked;
                    std::int32_t layer = -1;
                    while (static_cast<std::int32_t>(picked.size()) < m) {
                        if (cursor >= order.size()) {
                            std::shuffle(order.begin(), order.end(), rng);
                            cursor = 0;
                        }
                        const auto [l, e] = order[cursor++];
                        if (layer < 0) { layer = l; }
                        if (l == layer) { picked.push_back(e); }
                    }
                    // Pair p is position p / T of token p % T, the pairs of an expert in a row.
                    for (std::int32_t p = 0; p < m * columns; ++p) {
                        ids[static_cast<std::size_t>(p % T) * kTopK + p / T] =
                            picked[static_cast<std::size_t>(p / columns)];
                    }
                    const h::HostMoeJob job{T, kTopK, x.data(), ids.data(), w.data(), out.data()};
                    const auto t0 = std::chrono::steady_clock::now();
                    executor.run(banks[static_cast<std::size_t>(layer)]->view, job);
                    const auto t1 = std::chrono::steady_clock::now();
                    if (c >= 0) {
                        us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                    }
                }
                std::sort(us.begin(), us.end());
                const auto at = [&](double q) {
                    return us[static_cast<std::size_t>(q * static_cast<double>(us.size() - 1))];
                };
                const Point p{at(0.5), at(0.1), at(0.9)};
                const double bytes  = kReadBytes * m;
                const double rate   = bytes / (p.median * 1e3);
                const double budget = bytes / (kBudgetGBs * 1e3);
                std::printf("threads %2d T %d missing %2d: median %7.1f us (p10 %7.1f, p90 %7.1f), "
                            "%6.1f GB/s, budget %6.1f us %s\n",
                            n, T, m, p.median, p.p10, p.p90, rate, budget,
                            p.median <= budget ? "PASS" : "FAIL");
                fit_m.push_back(m);
                fit_t.push_back(p.median);
            }
            if (fit_m.size() >= 2) {
                const double k  = static_cast<double>(fit_m.size());
                const double sm = std::accumulate(fit_m.begin(), fit_m.end(), 0.0);
                const double st = std::accumulate(fit_t.begin(), fit_t.end(), 0.0);
                double smm = 0, smt = 0;
                for (std::size_t i = 0; i < fit_m.size(); ++i) {
                    smm += fit_m[i] * fit_m[i];
                    smt += fit_m[i] * fit_t[i];
                }
                const double a = (k * smt - sm * st) / (k * smm - sm * sm);
                const double c = (st - a * sm) / k;
                std::printf(
                    "threads %2d T %d: t = %.1f + %.1f us x missing (%.1f GB/s per expert)\n", n, T,
                    c, a, kReadBytes / (a * 1e3));
            }
        }
    }
    return 0;
}
