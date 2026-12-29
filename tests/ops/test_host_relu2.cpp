// HostRelu2Executor (src/ops/host_relu2/host_relu2_executor.h) on every ISA the CPU runs, CPU only.
// Against the FP64 oracle of the relu² suite (relu2_fixture.h; criterion in test_moe_relu2.cu: the
// same rigorous per-element bound, the CPU and the GPU differ only in the order of their FP32
// sums): calls of 1 to 256 tokens with empty positions, an expert whose neurons are all active, the
// ends of the admitted scales. Exact properties: the kernels decode every code under every
// admitted scale, whatever the columns beside; pools of 1, 6 and 12 members, and one whose members
// share a cpu and so stop inside their items, give the same bits; a token gets the same bits alone
// and among tokens that share its experts; tokens without a host pair, and experts without an
// active neuron, give +0.
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/mxfp4.h"
#include "ops/moe_relu2/neuron_major.h"
#include "relu2_fixture.h"

#include <array>
#include <cmath>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::relu2;
using ninfer::ops::host::HostCpuPool;
using ninfer::ops::host::HostMoeJob;
using ninfer::ops::host::HostRelu2Executor;
using ninfer::ops::host::HostRelu2Isa;
using ninfer::ops::host::HostRelu2Layer;

namespace ninfer::ops::host {
// host_relu2_avx512.cpp, host_relu2_avx2.cpp.
const HostRelu2Executor::Kernels& host_relu2_avx512_kernels();
const HostRelu2Executor::Kernels& host_relu2_avx2_kernels();
} // namespace ninfer::ops::host

namespace {

namespace mxfp4        = ops::mxfp4;
namespace neuron_major = ops::neuron_major;

constexpr int kExperts   = 64; // of the fixture, then the ones of make_special_experts()
constexpr int kNoneOn    = kExperts;
constexpr int kAllOn     = kExperts + 1;
constexpr int kRoundsTo0 = kExperts + 2;
constexpr int kUpLowest  = kExperts + 3; // up scales 2, down scales 252
constexpr int kUpHighest = kExperts + 4; // up scales 252, down scales 2
constexpr int kBank      = kExperts + 5;
constexpr int kMaxTokens = 256;

// `codes` with the low three bits (the magnitude) nonzero and the given sign.
std::vector<std::uint8_t> signed_codes(std::size_t bytes, bool negative, std::uint64_t& state) {
    auto out = random_bytes(bytes, state);
    for (auto& b : out) {
        const auto magnitude = [](unsigned c) { return 1U + (c & 7U) % 7U; };
        const unsigned sign  = negative ? 0x88U : 0U;
        b = static_cast<std::uint8_t>(sign | magnitude(b) | (magnitude(b >> 4U) << 4U));
    }
    return out;
}

void make_special_experts() {
    HostExpert e            = expert(0);
    const std::size_t words = e.up_scales.size();
    std::uint64_t state     = 0x51CA;
    // Positive inputs only (positive_x).
    e.up_codes = signed_codes(e.up_codes.size(), true, state);
    install_expert(kNoneOn, e);
    e.up_codes = signed_codes(e.up_codes.size(), false, state);
    install_expert(kAllOn, e);
    // |a| <= 768 * 6 * 2^-125 * |x|: its square is 0 in FP32.
    e = expert(1);
    e.up_scales.assign(words, mxfp4::kScaleMin);
    install_expert(kRoundsTo0, e);
    e.down_scales.assign(words, mxfp4::kScaleMax);
    install_expert(kUpLowest, e);
    e.up_scales.assign(words, mxfp4::kScaleMax);
    e.down_scales.assign(words, mxfp4::kScaleMin);
    install_expert(kUpHighest, e);
}

// The bank of experts [0, kBank): the fixture's planes, W2 turned as neuron_major.h defines it.
struct HostBank {
    std::vector<std::uint8_t> up_codes, up_scales, down_codes, down_scales;
    HostRelu2Layer layer;
};

std::unique_ptr<HostBank> make_bank() {
    auto b       = std::make_unique<HostBank>();
    const auto g = ops::kMoeM5Nano;
    b->up_codes.resize(static_cast<std::size_t>(g.up_code_bytes()) * kBank);
    b->up_scales.resize(static_cast<std::size_t>(g.up_scale_bytes()) * kBank);
    b->down_codes.resize(static_cast<std::size_t>(g.down_code_bytes()) * kBank);
    b->down_scales.resize(static_cast<std::size_t>(g.down_scale_bytes()) * kBank);
    for (int e = 0; e < kBank; ++e) {
        const HostExpert& x = expert(e);
        std::memcpy(b->up_codes.data() + e * g.up_code_bytes(), x.up_codes.data(),
                    x.up_codes.size());
        std::memcpy(b->up_scales.data() + e * g.up_scale_bytes(), x.up_scales.data(),
                    x.up_scales.size());
        std::uint8_t* codes  = b->down_codes.data() + e * g.down_code_bytes();
        std::uint8_t* scales = b->down_scales.data() + e * g.down_scale_bytes();
        for (std::int64_t r = 0; r < H; ++r) {
            const std::uint8_t* row = x.down_codes.data() + r * (I / 2);
            for (std::int64_t n = 0; n < I; ++n) {
                const unsigned code = mxfp4::code_at(row, static_cast<std::uint64_t>(n));
                std::uint8_t& byte  = codes[n * neuron_major::kNeuronBytes + r / 2];
                byte                = static_cast<std::uint8_t>(byte | (code << (4 * (r & 1))));
            }
            const auto word = neuron_major::scale_word(static_cast<std::int32_t>(r));
            for (std::int64_t n = 0; n < I / neuron_major::kGroup; ++n) {
                scales[n * neuron_major::kGroupWords + word] =
                    x.down_scales[static_cast<std::size_t>(r * (I / 32) + n)];
            }
        }
    }
    b->layer = {b->up_codes.data(),    b->up_scales.data(),  b->down_codes.data(),
                b->down_scales.data(), g.up_code_bytes(),    g.up_scale_bytes(),
                g.down_code_bytes(),   g.down_scale_bytes(), kBank};
    return b;
}

// One call; the ids of its routing are its host pairs, -1 elsewhere.
struct Call {
    std::string label;
    Routing routing;
    int tokens  = 0;
    bool silent = false; // every output is +0
};

// make_routing over the fixture's experts, those without `on_host` computed elsewhere.
Call routed_call(const std::vector<int>& host_experts, int tokens) {
    Call call{"routed", make_routing(host_experts, kExperts, tokens, 20U + tokens), tokens};
    const auto on_host = presence(host_experts, kExperts);
    for (auto& id : call.routing.ids) {
        if (id >= 0 && !on_host[static_cast<std::size_t>(id)]) { id = -1; }
    }
    return call;
}

// Every token routes `experts` with positive weights around `weight`; |x| in [0.25, 1.7] * `scale`.
Call special_call(const std::string& label, const std::vector<int>& experts, int tokens,
                  bool positive_x, float scale, float weight, bool silent = false) {
    Call call{label, {}, tokens, silent};
    Routing& r = call.routing;
    std::mt19937 rng(77U + static_cast<std::uint32_t>(tokens));
    std::uniform_real_distribution<float> size(0.25F, 1.7F);
    r.x.resize(static_cast<std::size_t>(tokens) * H);
    for (float& v : r.x) { v = scale * (positive_x || (rng() & 1U) != 0 ? size(rng) : -size(rng)); }
    round_to_bf16(r.x);
    r.ids.assign(static_cast<std::size_t>(tokens) * K, -1);
    r.weights.resize(r.ids.size());
    for (float& w : r.weights) { w = weight * size(rng); }
    for (int t = 0; t < tokens; ++t) {
        for (std::size_t j = 0; j < experts.size(); ++j) {
            r.ids[static_cast<std::size_t>(t) * K + 2 * j] = experts[j];
        }
    }
    return call;
}

std::vector<Call> make_calls() {
    std::vector<int> host_experts;
    for (int e = 0; e < kExperts; e += 3) { host_experts.push_back(e); }
    for (int e = 1; e < kExperts; e += 6) { host_experts.push_back(e); }
    std::vector<Call> calls;
    for (const int tokens : {1, 2, 8, 9, 64, kMaxTokens, 3}) { // wide, then narrow again
        calls.push_back(routed_call(host_experts, tokens));
    }
    calls.push_back(special_call("no host pair", {}, 3, false, 1.0F, 0.3F, true));
    calls.push_back(special_call("no neuron on", {kNoneOn}, 9, true, 1.0F, 0.3F, true));
    calls.push_back(special_call("every neuron on", {kAllOn, 5}, 9, true, 1.0F, 0.3F));
    calls.push_back(special_call("h rounds to 0", {kRoundsTo0}, 9, false, 1.0F, 0.3F, true));
    calls.push_back(special_call("scales 2, 252", {kUpLowest}, 9, false, 0x1p109F, 0x1p-100F));
    calls.push_back(special_call("scales 252, 2", {kUpHighest}, 9, false, 0x1p-119F, 0x1p100F));
    return calls;
}

struct Host {
    HostCpuPool pool;
    HostRelu2Executor executor;

    Host(HostRelu2Isa isa, const std::vector<int>& cpus)
        : pool(cpus), executor(pool, kMaxTokens, K, HostRelu2Executor::Options{isa}) {}

    // Tokens [first, first + tokens) of the call's routing as a call of their own.
    std::vector<float> run(const HostBank& bank, const Routing& r, int first, int tokens) {
        const std::size_t begin = static_cast<std::size_t>(first) * H;
        std::vector<std::uint16_t> x(static_cast<std::size_t>(tokens) * H);
        for (std::size_t i = 0; i < x.size(); ++i) { x[i] = f32_to_bf16(r.x[begin + i]); }
        std::vector<float> out(x.size(), -7.0F);
        const std::size_t pairs = static_cast<std::size_t>(first) * K;
        const HostMoeJob job{tokens,    K, x.data(), r.ids.data() + pairs, r.weights.data() + pairs,
                             out.data()};
        executor.run(bank.layer, job);
        return out;
    }
};

bool same_bits(const std::vector<float>& a, const float* b) {
    return std::memcmp(a.data(), b, a.size() * sizeof(float)) == 0;
}

int report(const std::string& label, bool ok) {
    std::cout << "CASE " << label << (ok ? " ok" : " FAIL") << '\n';
    return ok ? 0 : 1;
}

// The dots of one-hot operands are single weights of the row: a block per admitted scale, the
// sixteen codes twice in each, another code first from block to block.
template <class T>
bool row_dots_decode(HostRelu2Executor::RowDots<T> row_dots, T one) {
    constexpr int kColumns = 252 * 32, kInputs = 8;
    std::vector<std::uint8_t> codes(kColumns / 2), scales(kColumns / 32);
    const auto code_of  = [](int c) { return static_cast<unsigned>(c + c / 32) & 15U; };
    const auto scale_of = [](int c) { return std::min(2U + c / 32U, mxfp4::kScaleMax); };
    for (int c = 0; c < kColumns; ++c) {
        const auto i   = static_cast<std::size_t>(c);
        codes[i / 2]   = static_cast<std::uint8_t>(codes[i / 2] | (code_of(c) << (4 * (i & 1))));
        scales[i / 32] = static_cast<std::uint8_t>(scale_of(c));
    }
    bool ok = true;
    std::vector<T> x(static_cast<std::size_t>(kInputs) * kColumns, T{});
    std::array<const T*, kInputs> inputs{};
    for (std::size_t n = 0; n < kInputs; ++n) { inputs[n] = x.data() + n * kColumns; }
    for (int count = 1; count <= kInputs; ++count) {
        for (int c = 0; c + count <= kColumns; c += count) {
            std::array<float, kInputs> out{};
            const auto at = [&](int n) { return static_cast<std::size_t>(n) * (kColumns + 1) + c; };
            for (int n = 0; n < count; ++n) { x[at(n)] = one; }
            row_dots(codes.data(), scales.data(), kColumns, inputs.data(), count, out.data());
            for (int n = 0; n < count; ++n) {
                const double weight =
                    e2m1(code_of(c + n)) * pow2(static_cast<int>(scale_of(c + n)));
                ok &= static_cast<double>(out[static_cast<std::size_t>(n)]) == weight;
                x[at(n)] = T{};
            }
        }
    }
    return ok;
}

// The outputs of a group for one-hot activations are the weights of single neurons, the columns
// at different ones: the admitted scales in turn over the scale words, every code under each.
bool group_outputs_decode(const HostRelu2Executor::Kernels& kernels) {
    using neuron_major::kGroup;
    constexpr int kColumns = 8;
    std::vector<std::uint8_t> codes(kGroup * neuron_major::kNeuronBytes);
    std::vector<std::uint8_t> scales(neuron_major::kGroupWords);
    const auto code_of = [](int n, int r) {
        return static_cast<unsigned>(n + 5 * r + r / 16) & 15U;
    };
    const auto scale_of = [](int r) { return 2 + neuron_major::scale_word(r) % 251; };
    for (int r = 0; r < H; ++r) {
        for (int n = 0; n < kGroup; ++n) {
            auto& b = codes[static_cast<std::size_t>(n * neuron_major::kNeuronBytes + r / 2)];
            b       = static_cast<std::uint8_t>(b | (code_of(n, r) << (4 * (r & 1))));
        }
        scales[static_cast<std::size_t>(neuron_major::scale_word(r))] =
            static_cast<std::uint8_t>(scale_of(r));
    }
    bool ok = true;
    for (int count = 1; count <= kColumns; ++count) {
        for (int first = 0; first < kGroup; ++first) {
            const auto neuron = [&](int c) { return (first + 5 * c) % kGroup; };
            std::array<std::uint16_t[kGroup], kColumns> h{};
            std::vector<float> out(static_cast<std::size_t>(kColumns) * H, 0.0F);
            std::array<float*, kColumns> rows{};
            std::uint32_t active = 0;
            for (int c = 0; c < count; ++c) {
                h[static_cast<std::size_t>(c)][neuron(c)] = f32_to_bf16(1.0F);
                rows[static_cast<std::size_t>(c)]         = out.data() + c * H;
                active |= 1U << neuron(c);
            }
            kernels.group_outputs(codes.data(), scales.data(), active, h.data(), count,
                                  rows.data());
            for (int c = 0; c < count; ++c) {
                for (int r = 0; r < H; ++r) {
                    const double weight = e2m1(code_of(neuron(c), r)) * pow2(scale_of(r));
                    const int word      = neuron_major::scale_word(r);
                    ok &= static_cast<double>(rows[static_cast<std::size_t>(c)][word]) == weight;
                }
            }
        }
    }
    return ok;
}

int check_isa(HostRelu2Isa isa, const HostBank& bank, const std::vector<Call>& calls) {
    const std::string name = ops::host::host_relu2_isa_name(isa);
    if (!ops::host::host_relu2_isa_supported(isa)) {
        std::cout << "CASE " << name << " SKIP (not supported)\n";
        return 0;
    }
    const auto& kernels = isa == HostRelu2Isa::Avx512Bf16 ? ops::host::host_relu2_avx512_kernels()
                                                          : ops::host::host_relu2_avx2_kernels();
    int failures =
        report(name + " row_dots decode exact",
               kernels.row_dots != nullptr ? row_dots_decode(kernels.row_dots, f32_to_bf16(1.0F))
                                           : row_dots_decode(kernels.row_dots_f32, 1.0F));
    failures += report(name + " group_outputs decode exact", group_outputs_decode(kernels));

    // A pool pins the thread that makes it: not this one, whose affinity the oracle's inherit.
    const auto outputs    = std::async(std::launch::async, [&] {
                             std::vector<std::vector<float>> out;
                             Host one(isa, ops::host::packed_cpus(1));
                             for (const Call& c : calls) {
                                 out.push_back(one.run(bank, c.routing, 0, c.tokens));
                             }
                             return out;
                         }).get();
    const auto everywhere = std::vector<bool>(kBank, true);
    for (std::size_t i = 0; i < calls.size(); ++i) {
        const Call& c           = calls[i];
        const std::string label = name + " " + c.label;
        if (c.silent) {
            const std::vector<float> zeros(outputs[i].size(), 0.0F);
            failures += report(label + " +0", same_bits(outputs[i], zeros.data()));
        } else {
            failures += verify(label, c.routing, outputs[i], c.tokens, checked_tokens(c.tokens, 2),
                               everywhere);
        }
    }
    const std::vector<int> two = ops::host::packed_cpus(2);
    for (const std::vector<int>& cpus : {ops::host::packed_cpus(6), ops::host::packed_cpus(12),
                                         std::vector<int>{two[0], two[1], two[1], two[1]}}) {
        failures +=
            std::async(std::launch::async, [&] {
                Host host(isa, cpus);
                bool same = true, alone = true;
                for (std::size_t i = 0; i < calls.size(); ++i) {
                    const Routing& r   = calls[i].routing;
                    const float* wants = outputs[i].data();
                    same &= same_bits(host.run(bank, r, 0, calls[i].tokens), wants);
                    for (int t = 0; t < calls[i].tokens; ++t, wants += H) {
                        alone &= same_bits(host.run(bank, r, t, 1), wants);
                    }
                }
                const std::string pool = name + " " + std::to_string(cpus.size()) + " members" +
                                         (cpus.size() == 4 ? ", three on one cpu" : "");
                return report(pool + ": the bits of 1", same) +
                       report(pool + ": a token alone gets the bits it gets among others", alone);
            }).get();
    }
    return failures;
}

} // namespace

int main() {
    if (!ops::host::host_relu2_isa_supported(HostRelu2Isa::Avx2)) {
        std::cout << "SKIP: the CPU runs no relu2 host ISA\n";
        return 77;
    }
    int failures = 0;
    try {
        make_special_experts();
        const auto bank  = make_bank();
        const auto calls = make_calls();
        for (const HostRelu2Isa isa : {HostRelu2Isa::Avx512Bf16, HostRelu2Isa::Avx2}) {
            failures += check_isa(isa, *bank, calls);
        }
    } catch (const std::exception& error) {
        std::cerr << "host relu2 test error: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "PASS") << " host relu2 (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
