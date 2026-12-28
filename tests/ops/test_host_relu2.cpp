// HostRelu2Executor (src/ops/host_relu2/host_relu2_executor.h) against the FP64 oracle of the
// relu² suite (relu2_fixture.h; criterion in test_moe_relu2.cu: the same rigorous per-element
// bound, the CPU and the GPU differ only in the order of their FP32 sums), on every ISA the CPU
// runs. Exact properties: the row decode of every code under every admitted scale; pools of 1, 6
// and 12 members give the same bits; two runs give the same bits; tokens without a host pair get
// +0; a decode call gives the bits its tokens get in a prompt call, which stores its decoded rows.
// CPU only.
#include "ops/host_relu2/host_relu2_executor.h"
#include "ops/moe_relu2/mxfp4.h"
#include "relu2_fixture.h"

#include <cstring>
#include <iostream>
#include <memory>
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

constexpr int kExperts = 64;

// Every expert of [0, kExperts) in bank order (expert e at e times the per-expert bytes).
struct HostBank {
    std::vector<std::uint8_t> up_codes, up_scales, down_codes, down_scales;
    HostRelu2Layer layer;
};

std::unique_ptr<HostBank> make_bank() {
    auto b       = std::make_unique<HostBank>();
    const auto g = ops::kMoeM5Nano;
    b->up_codes.resize(static_cast<std::size_t>(g.up_code_bytes()) * kExperts);
    b->up_scales.resize(static_cast<std::size_t>(g.up_scale_bytes()) * kExperts);
    b->down_codes.resize(static_cast<std::size_t>(g.down_code_bytes()) * kExperts);
    b->down_scales.resize(static_cast<std::size_t>(g.down_scale_bytes()) * kExperts);
    for (int e = 0; e < kExperts; ++e) {
        const HostExpert& x = expert(e);
        std::memcpy(b->up_codes.data() + e * g.up_code_bytes(), x.up_codes.data(),
                    x.up_codes.size());
        std::memcpy(b->up_scales.data() + e * g.up_scale_bytes(), x.up_scales.data(),
                    x.up_scales.size());
        std::memcpy(b->down_codes.data() + e * g.down_code_bytes(), x.down_codes.data(),
                    x.down_codes.size());
        std::memcpy(b->down_scales.data() + e * g.down_scale_bytes(), x.down_scales.data(),
                    x.down_scales.size());
    }
    b->layer = {b->up_codes.data(),    b->up_scales.data(),  b->down_codes.data(),
                b->down_scales.data(), g.up_code_bytes(),    g.up_scale_bytes(),
                g.down_code_bytes(),   g.down_scale_bytes(), kExperts};
    return b;
}

std::vector<float> run(HostRelu2Isa isa, int members, const HostBank& bank, const Routing& r,
                       const std::vector<std::int32_t>& host_ids, int tokens) {
    const auto cpus = ops::host::packed_cpus(members);
    HostCpuPool pool(cpus);
    HostRelu2Executor executor(pool, tokens, K, HostRelu2Executor::Options{isa});
    std::vector<std::uint16_t> x(r.x.size());
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = f32_to_bf16(r.x[i]); }
    std::vector<float> out(static_cast<std::size_t>(tokens) * H, -7.0F);
    const HostMoeJob job{tokens, K, x.data(), host_ids.data(), r.weights.data(), out.data()};
    executor.run(bank.layer, job);
    return out;
}

int check(const std::string& label, const HostBank& bank, const Routing& r,
          const std::vector<std::int32_t>& host_ids, const std::vector<bool>& on_host, int tokens) {
    int failures = 0;
    for (const HostRelu2Isa isa : {HostRelu2Isa::Avx512Bf16, HostRelu2Isa::Avx2}) {
        if (!ops::host::host_relu2_isa_supported(isa)) {
            std::cout << "CASE " << label << " " << ops::host::host_relu2_isa_name(isa)
                      << " SKIP (not supported)\n";
            continue;
        }
        const std::string name = label + " " + ops::host::host_relu2_isa_name(isa);
        const auto one         = run(isa, 1, bank, r, host_ids, tokens);
        std::size_t mismatches = 0;
        for (const int members : {1, 6, 12}) {
            const auto got = run(isa, members, bank, r, host_ids, tokens);
            mismatches += std::memcmp(got.data(), one.data(), got.size() * 4) != 0;
        }
        std::cout << "CASE " << name << " T=" << tokens
                  << " members_1_6_12_same_bits=" << (mismatches == 0)
                  << (mismatches ? " FAIL" : " ok") << '\n';
        failures += mismatches != 0;
        // The oracle sees the routing with the host's ids: positions elsewhere are -1.
        Routing host = r;
        host.ids     = host_ids;
        failures += verify(name, host, one, tokens, checked_tokens(tokens, 2), on_host);
    }
    return failures;
}

// decode_row of one row holding a block per admitted scale, the sixteen codes twice in each and
// starting at another code from block to block, against the exact BF16 words.
int check_decode() {
    using ops::mxfp4::kScaleMax;
    using ops::mxfp4::kScaleMin;
    constexpr std::size_t kBlocks = kScaleMax - kScaleMin + 1;
    std::vector<std::uint8_t> codes(kBlocks * 16), scales(kBlocks);
    std::vector<std::uint16_t> expected(kBlocks * 32);
    for (std::size_t c = 0; c < expected.size(); ++c) {
        const auto block = static_cast<unsigned>(c / 32);
        const auto code  = static_cast<unsigned>(c + block) & 15U;
        const auto scale = kScaleMin + block;
        scales[c / 32]   = static_cast<std::uint8_t>(scale);
        codes[c / 2]     = static_cast<std::uint8_t>(codes[c / 2] | (code << (4 * (c & 1))));
        expected[c]      = ops::mxfp4::bf16_bits(code, scale);
    }
    int failures = 0;
    for (const HostRelu2Isa isa : {HostRelu2Isa::Avx512Bf16, HostRelu2Isa::Avx2}) {
        if (!ops::host::host_relu2_isa_supported(isa)) { continue; }
        const auto& kernels = isa == HostRelu2Isa::Avx512Bf16
                                  ? ops::host::host_relu2_avx512_kernels()
                                  : ops::host::host_relu2_avx2_kernels();
        std::vector<std::uint16_t> words(expected.size());
        kernels.decode_row(codes.data(), scales.data(), static_cast<std::int32_t>(words.size()),
                           words.data());
        const bool same = words == expected;
        std::cout << "CASE decode " << ops::host::host_relu2_isa_name(isa) << " scales=" << kBlocks
                  << " exact=" << same << (same ? " ok" : " FAIL") << '\n';
        failures += !same;
    }
    return failures;
}

// The tokens of a call of `tokens` columns, alone and as the first columns of a call of 257 whose
// other columns have no host expert.
int check_same_as_wide(const std::string& label, const HostBank& bank, const Routing& r,
                       const std::vector<std::int32_t>& host_ids, int tokens) {
    constexpr int kWide = 257;
    Routing wide        = r;
    wide.x.resize(static_cast<std::size_t>(kWide) * H, 1.0F);
    wide.weights.resize(static_cast<std::size_t>(kWide) * K, 1.0F);
    std::vector<std::int32_t> ids = host_ids;
    ids.resize(static_cast<std::size_t>(kWide) * K, -1);
    int failures = 0;
    for (const HostRelu2Isa isa : {HostRelu2Isa::Avx512Bf16, HostRelu2Isa::Avx2}) {
        if (!ops::host::host_relu2_isa_supported(isa)) { continue; }
        const auto alone = run(isa, 6, bank, r, host_ids, tokens);
        const auto among = run(isa, 6, bank, wide, ids, kWide);
        const bool same  = std::memcmp(alone.data(), among.data(), alone.size() * 4) == 0;
        std::cout << "CASE " << label << " " << ops::host::host_relu2_isa_name(isa)
                  << " T=" << tokens << " same_bits_as_T257=" << same << (same ? " ok" : " FAIL")
                  << '\n';
        failures += !same;
    }
    return failures;
}

} // namespace

int main() {
    if (!ops::host::host_relu2_isa_supported(HostRelu2Isa::Avx2)) {
        std::cout << "SKIP: the CPU runs no relu2 host ISA\n";
        return 77;
    }
    int failures = check_decode();
    try {
        const auto bank = make_bank();
        std::vector<int> host_experts;
        for (int e = 0; e < kExperts; e += 3) { host_experts.push_back(e); }
        for (int e = 1; e < kExperts; e += 6) { host_experts.push_back(e); }
        const auto on_host  = presence(host_experts, kExperts);
        const auto host_ids = [&](const Routing& r) {
            std::vector<std::int32_t> ids = r.ids;
            for (auto& id : ids) {
                if (id >= 0 && !on_host[static_cast<std::size_t>(id)]) { id = -1; }
            }
            return ids;
        };
        // Decode: one token with 5, then 10 host experts.
        {
            const Routing r = make_routing(host_experts, kExperts, 1, 11U);
            auto five       = r.ids;
            for (int j = 5; j < K; ++j) { five[static_cast<std::size_t>(j)] = -1; }
            failures += check("host 5 experts", *bank, r, five, on_host, 1);
            failures += check("host 10 experts", *bank, r, host_ids(r), on_host, 1);
        }
        for (const int tokens : {1, 2, 3, 4, 8, 9, 32, 128, 256}) {
            const Routing r = make_routing(host_experts, kExperts, tokens, 40U + tokens);
            failures += check_same_as_wide("host decode", *bank, r, host_ids(r), tokens);
        }
        for (const int tokens : {4, 64, 257}) {
            const Routing r = make_routing(host_experts, kExperts, tokens, 20U + tokens);
            failures += check("host", *bank, r, host_ids(r), on_host, tokens);
        }
    } catch (const std::exception& error) {
        std::cerr << "host relu2 test error: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "PASS") << " host relu2 (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
