// moe_bank_relu2, moe_slots_relu2 and moe_grouped_relu2 against an FP64 oracle
// (include/ninfer/ops/moe_relu2.h), and the GPU mxfp4 decode against the format definition.
//
// Fixture: routed experts at the geometry of kMoeM5Nano (H 768, I 4096), generated per global id
// on the host (E2M1 codes uniform over all 16 words, UE8M0 scales mostly 120..122 with groups at
// 64 and 126, the two ends of the checkpoint's range), placed in mxfp4 bank parents and in slot
// pools (planar and slot-major), W2 neuron-major. Half of their neurons are active; another bank
// has experts with none, one, a few and all of them (sparse_experts). The oracle decodes every
// weight from those words, independently of the production decode, and evaluates the contract in
// FP64 with its one semantic BF16 rounding (h).
//
// Criterion (rigorous, per element, the arithmetic profile of the moe_bank suite for A16): an
// FP32 dot of n terms differs from FP64 by at most (2n + 8) * 2^-24 * sum |w x|. So a lies in
// a64 +- da, and since relu(16 tanh(a / 16))^2 does not decrease in a, h lies between the BF16
// roundings of f(a64 - da) * (1 - 2^-19) and f(a64 + da) * (1 + 2^-19) (FP32 activation); dev_h
// is the larger distance to h_ref = bf16(f(a64)). o differs from o64 = W2 . h_ref by at most
// dev_o = sum |W2| dev_h + (2I + 8) * 2^-24 * sum |W2| h_max. The partial may differ from
// S_ref = sum_j w_j o64_j by sum_j |w_j| dev_o_j + (k + 2) * 2^-24 * sum_j |w_j| (|o64_j| +
// dev_o_j). No NaN anywhere. Reported: max |partial - S_ref| / limit and the normwise error
// ||partial - S_ref|| / ||S_ref||.
// Exact properties: Accumulate gives fl32(init + Store) bit for bit; two runs give the same bits;
// Store(bank 0) + Accumulate(bank 1) equals fl32(Store(bank 0) + Store(bank 1)); slots and grouped
// give the bits of a bank holding the same experts in a call of the same route; a token has the
// same bits alone and in any narrow call (over the active neurons), and the same in any wide one
// (tile kernels).
#include "core/arena.h"
#include "core/device.h"
#include "core/weight_view.h"
#include "ninfer/ops/moe_relu2.h"
#include "ops/moe_relu2/mxfp4.h"
#include "ops/moe_relu2/mxfp4_device.cuh"
#include "ops/op_tester.h"
#include "relu2_fixture.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::test;
using namespace ninfer::test::relu2;

namespace {


// A bank parent pair on the device holding experts [first_id, first_id + count) by global id.
struct BankParents {
    int first_id = 0, count = 0;
    WeightGeometry up_geometry, down_geometry;
    std::unique_ptr<GuardedDeviceBuffer> up, down;
    WeightParent up_bound, down_bound;
};

std::unique_ptr<BankParents> make_parents(int first_id, int count) {
    auto p                      = std::make_unique<BankParents>();
    p->first_id                 = first_id;
    p->count                    = count;
    const std::uint64_t experts = static_cast<std::uint64_t>(count);
    p->up_geometry   = weight_geometry(QType::MXFP4_E2M1_G32_UE8M0, QuantLayout::BlockScaleK32,
                                       std::array<std::uint64_t, 2>{experts * I, H});
    p->down_geometry = weight_geometry(QType::MXFP4_E2M1_G32_UE8M0, QuantLayout::BlockScaleK32,
                                       std::array<std::uint64_t, 2>{experts * H, I});
    std::vector<std::uint8_t> up(p->up_geometry.bytes, 0), down(p->down_geometry.bytes, 0);
    for (int e = 0; e < count; ++e) {
        const auto [up_codes, up_scales, down_codes, down_scales] =
            stored_planes(expert(first_id + e));
        std::copy(up_codes.begin(), up_codes.end(),
                  up.begin() + static_cast<std::ptrdiff_t>(e) * up_codes.size());
        std::copy(up_scales.begin(), up_scales.end(),
                  up.begin() + static_cast<std::ptrdiff_t>(p->up_geometry.scale_offset +
                                                           e * up_scales.size()));
        std::copy(down_codes.begin(), down_codes.end(),
                  down.begin() + static_cast<std::ptrdiff_t>(e) * down_codes.size());
        std::copy(down_scales.begin(), down_scales.end(),
                  down.begin() + static_cast<std::ptrdiff_t>(p->down_geometry.scale_offset +
                                                             e * down_scales.size()));
    }
    p->up   = std::make_unique<GuardedDeviceBuffer>(up.size());
    p->down = std::make_unique<GuardedDeviceBuffer>(down.size());
    p->up->copy_from_host(up.data(), up.size());
    p->down->copy_from_host(down.data(), down.size());
    p->up_bound.geometry   = p->up_geometry;
    p->up_bound.data       = static_cast<const std::byte*>(p->up->data());
    p->down_bound.geometry = p->down_geometry;
    p->down_bound.data     = static_cast<const std::byte*>(p->down->data());
    return p;
}

// The view of experts [first_id, first_id + count) of the parents.
struct BankView {
    WeightView up, down;
    int first_expert = 0, count = 0;
};

BankView bank_view(const BankParents& p, int first_id, int count) {
    BankView v;
    v.first_expert = first_id;
    v.count        = count;
    const auto e0  = static_cast<std::uint64_t>(first_id - p.first_id);
    const auto n   = static_cast<std::uint64_t>(count);
    v.up.shape     = {n * I, static_cast<std::uint64_t>(H)};
    v.up.parts     = {{&p.up_bound, e0 * I * H, (e0 + n) * I * H}};
    v.down.shape   = {n * H, static_cast<std::uint64_t>(I)};
    v.down.parts   = {{&p.down_bound, e0 * H * I, (e0 + n) * H * I}};
    return v;
}

// A slot pool holding experts by global id; slot_major: one contiguous slot of four planes.
struct Pool {
    bool slot_major = false;
    int slots       = 0;
    std::vector<std::int32_t> table; // [E]
    std::vector<std::unique_ptr<GuardedDeviceBuffer>> planes;
    std::unique_ptr<GuardedDeviceBuffer> table_device;
    ops::Relu2SlotPool pool;
};

std::unique_ptr<Pool> make_pool(const std::vector<int>& residents, int experts, bool slot_major,
                                std::uint32_t seed) {
    auto p        = std::make_unique<Pool>();
    p->slot_major = slot_major;
    p->slots      = static_cast<int>(residents.size()) + 2; // two unused slots
    p->table.assign(static_cast<std::size_t>(experts), -1);
    std::vector<int> order(static_cast<std::size_t>(p->slots));
    for (int i = 0; i < p->slots; ++i) { order[static_cast<std::size_t>(i)] = i; }
    std::mt19937 rng(seed);
    std::shuffle(order.begin(), order.end(), rng);
    const auto& g                         = ops::kMoeM5Nano;
    const std::array<std::int64_t, 4> per = {g.up_code_bytes(), g.up_scale_bytes(),
                                             g.down_code_bytes(), g.down_scale_bytes()};
    const std::int64_t slot_bytes         = g.expert_bytes();
    std::array<std::vector<std::uint8_t>, 4> host;
    if (slot_major) {
        host[0].assign(static_cast<std::size_t>(slot_bytes) * p->slots, 0x77);
    } else {
        for (int q = 0; q < 4; ++q) {
            host[static_cast<std::size_t>(q)].assign(static_cast<std::size_t>(per[q]) * p->slots,
                                                     0x77);
        }
    }
    for (std::size_t i = 0; i < residents.size(); ++i) {
        const int slot                                   = order[i];
        p->table[static_cast<std::size_t>(residents[i])] = slot;
        const auto src                                   = stored_planes(expert(residents[i]));
        std::int64_t offset                              = 0;
        for (int q = 0; q < 4; ++q) {
            const auto& from = src[static_cast<std::size_t>(q)];
            auto& to         = slot_major ? host[0] : host[static_cast<std::size_t>(q)];
            const std::int64_t at =
                slot_major ? slot * slot_bytes + offset : slot * per[static_cast<std::size_t>(q)];
            std::copy(from.begin(), from.end(), to.begin() + at);
            offset += per[static_cast<std::size_t>(q)];
        }
    }
    const int arrays = slot_major ? 1 : 4;
    for (int q = 0; q < arrays; ++q) {
        auto buffer =
            std::make_unique<GuardedDeviceBuffer>(host[static_cast<std::size_t>(q)].size());
        buffer->copy_from_host(host[static_cast<std::size_t>(q)].data(),
                               host[static_cast<std::size_t>(q)].size());
        p->planes.push_back(std::move(buffer));
    }
    p->table_device = std::make_unique<GuardedDeviceBuffer>(p->table.size() * 4);
    p->table_device->copy_from_host(p->table.data(), p->table.size() * 4);
    ops::MoeSlotPlane* planes[4] = {&p->pool.up_codes, &p->pool.up_scales, &p->pool.down_codes,
                                    &p->pool.down_scales};
    std::int64_t offset          = 0;
    for (int q = 0; q < 4; ++q) {
        auto* base = static_cast<std::uint8_t*>(
            p->planes[slot_major ? 0 : static_cast<std::size_t>(q)]->data());
        planes[q]->base   = base + (slot_major ? offset : 0);
        planes[q]->stride = slot_major ? slot_bytes : per[static_cast<std::size_t>(q)];
        offset += per[static_cast<std::size_t>(q)];
    }
    p->pool.slots = p->slots;
    return p;
}

// Device inputs of one routing.
struct Inputs {
    std::unique_ptr<GuardedDeviceBuffer> x, ids, weights;
    Tensor tx, tids, tw;
    int tokens = 0;
};

Inputs upload(const Routing& r, int tokens) {
    Inputs in;
    in.tokens = tokens;
    std::vector<std::uint16_t> bits(r.x.size());
    for (std::size_t i = 0; i < bits.size(); ++i) { bits[i] = f32_to_bf16(r.x[i]); }
    in.x       = std::make_unique<GuardedDeviceBuffer>(bits.size() * 2);
    in.ids     = std::make_unique<GuardedDeviceBuffer>(r.ids.size() * 4);
    in.weights = std::make_unique<GuardedDeviceBuffer>(r.weights.size() * 4);
    in.x->copy_from_host(bits.data(), in.x->bytes());
    in.ids->copy_from_host(r.ids.data(), in.ids->bytes());
    in.weights->copy_from_host(r.weights.data(), in.weights->bytes());
    in.tx   = Tensor(in.x->data(), DType::BF16, {H, tokens});
    in.tids = Tensor(in.ids->data(), DType::I32, {K, tokens});
    in.tw   = Tensor(in.weights->data(), DType::FP32, {K, tokens});
    return in;
}

// Runs `issue(out, mode_accumulate)` into a Store buffer (twice, for determinism) and into an
// Accumulate buffer from a random init; checks the exact properties; returns the Store result.
template <class Issue>
std::vector<float> run_checked(const std::string& label, int tokens, Issue issue, bool graph,
                               int& failures) {
    const std::size_t count = static_cast<std::size_t>(tokens) * H;
    GuardedDeviceBuffer store(count * 4), again(count * 4), acc(count * 4);
    store.fill(0x7f);
    again.fill(0x3c);
    std::vector<float> init(count);
    fill_uniform(init, 4242U + static_cast<std::uint32_t>(tokens), -3.0F, 3.0F);
    acc.copy_from_host(init.data(), acc.bytes());
    Tensor ts(store.data(), DType::FP32, {H, tokens}), ta(again.data(), DType::FP32, {H, tokens}),
        tacc(acc.data(), DType::FP32, {H, tokens});
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto all = [&] {
        issue(ts, false, stream);
        issue(ta, false, stream);
        issue(tacc, true, stream);
    };
    if (graph) {
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        all();
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
    } else {
        all();
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    const auto s    = from_device<float>(store.data(), count);
    const auto a    = from_device<float>(again.data(), count);
    const auto c    = from_device<float>(acc.data(), count);
    std::size_t nan = 0, repeat = 0, accumulate = 0;
    for (std::size_t i = 0; i < count; ++i) {
        nan += std::isnan(s[i]) ? 1 : 0;
        repeat += std::memcmp(&s[i], &a[i], 4) != 0;
        const float want = init[i] + s[i];
        accumulate += std::memcmp(&want, &c[i], 4) != 0;
    }
    if (store.verify_guards("store") + again.verify_guards("again") + acc.verify_guards("acc") !=
        0) {
        std::cerr << label << ": output guard overwritten\n";
        ++failures;
    }
    if (nan != 0 || repeat != 0 || accumulate != 0) {
        std::cerr << label << ": " << nan << " NaN, " << repeat << " run-to-run and " << accumulate
                  << " Accumulate mismatches\n";
        ++failures;
    }
    return s;
}

// The first `tokens` columns of `in`.
Inputs head_of(const Inputs& in, int first, int tokens) {
    Inputs out;
    out.tokens    = tokens;
    const auto at = [first](const Tensor& t, std::int64_t rows, std::size_t size) {
        return static_cast<std::uint8_t*>(t.data) + static_cast<std::size_t>(first * rows) * size;
    };
    out.tx   = Tensor(at(in.tx, H, 2), DType::BF16, {H, tokens});
    out.tids = Tensor(at(in.tids, K, 4), DType::I32, {K, tokens});
    out.tw   = Tensor(at(in.tw, K, 4), DType::FP32, {K, tokens});
    return out;
}

// Every code of every admitted scale through the GPU decodes, against mxfp4::bf16_bits: the BF16
// pairs, and the FP32 values of the codes times that of the scale.
__global__ void decode_all(std::uint32_t* out, float* out_f32) {
    const std::uint32_t s = 2 + blockIdx.x;
    const std::uint32_t w = threadIdx.x == 0 ? 0x76543210U : 0xFEDCBA98U;
    const int at          = blockIdx.x * 2 + threadIdx.x;
    std::uint32_t pairs[4];
    ops::detail::relu2::mxfp4x8(w, ops::detail::relu2::scale_pair(s), pairs);
    for (int p = 0; p < 4; ++p) { out[at * 4 + p] = pairs[p]; }
    float code[8];
    ops::detail::relu2::e2m1_f32x8(w, code);
    for (int i = 0; i < 8; ++i) {
        // The scale word in each byte of a word whose other bytes are not zero.
        const std::uint32_t word = 0xA5A5A5A5U ^ ((s ^ 0xA5U) << (8 * (i % 4)));
        out_f32[at * 8 + i]      = code[i] * ops::detail::relu2::scale_f32(word, i % 4);
    }
}

int check_decode() {
    constexpr int kScales = 251;
    GuardedDeviceBuffer out(static_cast<std::size_t>(kScales) * 2 * 4 * 4),
        out_f32(static_cast<std::size_t>(kScales) * 2 * 8 * 4);
    decode_all<<<kScales, 2>>>(static_cast<std::uint32_t*>(out.data()),
                               static_cast<float*>(out_f32.data()));
    CUDA_CHECK(cudaGetLastError());
    cuda_synchronize();
    const auto words =
        from_device<std::uint32_t>(out.data(), static_cast<std::size_t>(kScales) * 8);
    const auto values =
        from_device<std::uint32_t>(out_f32.data(), static_cast<std::size_t>(kScales) * 16);
    int mismatches = 0;
    for (int b = 0; b < kScales; ++b) {
        for (int half = 0; half < 2; ++half) {
            for (int p = 0; p < 4; ++p) {
                const std::uint32_t pair = words[static_cast<std::size_t>((b * 2 + half) * 4 + p)];
                for (int e = 0; e < 2; ++e) {
                    const unsigned code = static_cast<unsigned>(half * 8 + 2 * p + e);
                    const auto want     = ops::mxfp4::bf16_bits(code, static_cast<unsigned>(2 + b));
                    mismatches += static_cast<std::uint16_t>(pair >> (16 * e)) != want;
                    mismatches +=
                        values[static_cast<std::size_t>((b * 2 + half) * 8 + 2 * p + e)] !=
                        static_cast<std::uint32_t>(want) << 16;
                }
            }
        }
    }
    std::cout << "CASE gpu mxfp4 decode, 16 codes x scales 2..252 mismatches=" << mismatches
              << (mismatches ? " FAIL" : " ok") << '\n';
    return mismatches != 0;
}

// Experts for positive inputs, whose active neurons are the rows of W1 without a negative code:
// none, the first and the last alone, one of 7, all, and one of 7 with the lowest scale words of
// W2.
constexpr int kSparseFirst = 48, kSparseCount = 5;

void make_sparse_experts() {
    const auto on = [](int which, int n) {
        switch (which) {
        case 0:
            return false;
        case 1:
            return n == 0 || n == I - 1;
        case 3:
            return true;
        default:
            return n % 7 == 3;
        }
    };
    for (int which = 0; which < kSparseCount; ++which) {
        HostExpert e = expert(kSparseFirst + which);
        for (int n = 0; n < I; ++n) {
            for (int c = 0; c < H / 2; ++c) {
                std::uint8_t& codes = e.up_codes[static_cast<std::size_t>(n) * (H / 2) + c];
                codes = static_cast<std::uint8_t>((codes & 0x77U) | (on(which, n) ? 0U : 0x88U));
            }
        }
        if (which == 4) { e.down_scales.assign(e.down_scales.size(), ops::mxfp4::kScaleMin); }
        install_expert(kSparseFirst + which, std::move(e));
    }
}

// The bits of `got`'s columns [at, at + tokens) against those of `want`.
int same_columns(const std::string& label, const std::vector<float>& got, std::size_t at,
                 const std::vector<float>& want, int tokens) {
    const bool same = std::memcmp(got.data() + at * H, want.data(),
                                  static_cast<std::size_t>(tokens) * H * sizeof(float)) == 0;
    std::cout << "CASE " << label << " same_bits=" << same << (same ? " ok" : " FAIL") << '\n';
    return same ? 0 : 1;
}

} // namespace

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += check_decode();

        constexpr int kExperts = 64;
        // Parents hold ids 28..47; the bank binds 30..45 (a view inside a larger parent).
        const auto parents  = make_parents(28, 20);
        const BankView bank = bank_view(*parents, 30, 16);
        std::vector<int> bank_ids;
        for (int e = 30; e < 46; ++e) { bank_ids.push_back(e); }
        const auto in_bank = presence(bank_ids, kExperts);

        const auto bank_issue = [&](const Inputs& in, const BankView& v) {
            return [&in, &v](Tensor& out, bool accumulate, cudaStream_t stream) {
                WorkspaceArena work(ops::moe_bank_relu2_workspace_bytes(K, I, in.tokens));
                const ops::MoeBankRelu2 b{v.up, v.down, v.first_expert};
                ops::moe_bank_relu2(in.tx, in.tids, in.tw, b,
                                    accumulate ? ops::MoeBankOutput::Accumulate
                                               : ops::MoeBankOutput::Store,
                                    out, work, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream)); // before the workspace goes
            };
        };

        std::map<int, std::vector<float>> bank_results;
        std::map<int, std::unique_ptr<Routing>> routings;
        for (const int tokens : {1, 2, 8, 9, 33, 320}) {
            routings[tokens] =
                std::make_unique<Routing>(make_routing(bank_ids, kExperts, tokens, 100U + tokens));
            const Routing& r        = *routings[tokens];
            const Inputs in         = upload(r, tokens);
            const std::string label = "bank";
            bank_results[tokens] =
                run_checked(label, tokens, bank_issue(in, bank), false, failures);
            failures += verify(label, r, bank_results[tokens], tokens,
                               checked_tokens(tokens, tokens > 100 ? 4 : 2), in_bank);
        }

        // Graph capture: the workspace is allocated outside the capture.
        {
            const Routing& r = *routings[8];
            const Inputs in  = upload(r, 8);
            WorkspaceArena work(ops::moe_bank_relu2_workspace_bytes(K, I, 8));
            const ops::MoeBankRelu2 b{bank.up, bank.down, bank.first_expert};
            const auto got = run_checked(
                "bank graph", 8,
                [&](Tensor& out, bool accumulate, cudaStream_t stream) {
                    ops::moe_bank_relu2(in.tx, in.tids, in.tw, b,
                                        accumulate ? ops::MoeBankOutput::Accumulate
                                                   : ops::MoeBankOutput::Store,
                                        out, work, stream);
                },
                true, failures);
            const bool same = std::memcmp(got.data(), bank_results[8].data(), got.size() * 4) == 0;
            std::cout << "CASE bank graph T=8 same_bits_as_eager=" << same
                      << (same ? " ok" : " FAIL") << '\n';
            failures += same ? 0 : 1;
        }

        // A token's bits do not depend on the others of its call: the wide T = 320 (128-column
        // tiles on this bank) and its first 33 tokens alone (16-column tiles), the narrow T = 8 and
        // each of its tokens alone.
        const auto bank_columns = [&](const Inputs& in, const BankView& v) {
            const std::size_t count = static_cast<std::size_t>(in.tokens) * H;
            GuardedDeviceBuffer out(count * 4);
            Tensor to(out.data(), DType::FP32, {H, in.tokens});
            bank_issue(in, v)(to, false, nullptr);
            cuda_synchronize();
            return from_device<float>(out.data(), count);
        };
        {
            const Inputs wide = upload(*routings[320], 320), narrow = upload(*routings[8], 8);
            failures += same_columns("bank T=33 alone vs T=320", bank_results[320], 0,
                                     bank_columns(head_of(wide, 0, 33), bank), 33);
            for (int t = 0; t < 8; ++t) {
                failures += same_columns("bank token " + std::to_string(t) + " alone vs T=8",
                                         bank_results[8], static_cast<std::size_t>(t),
                                         bank_columns(head_of(narrow, t, 1), bank), 1);
            }
        }

        // A call wider than its workspace runs in passes, the last one of 8 tokens on the narrow
        // route: nothing is written past the workspace, and a token has the bits of its pass.
        {
            const std::size_t room = ops::moe_bank_relu2_workspace_bytes(K, I, 9);
            int pass               = 9;
            while (ops::moe_bank_relu2_workspace_bytes(K, I, pass + 1) <= room) { ++pass; }
            const int tokens = pass + 8;
            const Inputs in  = upload(make_routing(bank_ids, kExperts, tokens, 700U), tokens);
            const std::size_t count = static_cast<std::size_t>(tokens) * H;
            GuardedDeviceBuffer memory(room, std::size_t{1} << 20), out(count * 4);
            WorkspaceArena work(DeviceSpan{memory.data(), room});
            Tensor to(out.data(), DType::FP32, {H, tokens});
            ops::moe_bank_relu2(in.tx, in.tids, in.tw,
                                ops::MoeBankRelu2{bank.up, bank.down, bank.first_expert},
                                ops::MoeBankOutput::Store, to, work, nullptr);
            cuda_synchronize();
            const auto got = from_device<float>(out.data(), count);
            failures += memory.verify_guards("workspace of a call in passes");
            failures += same_columns("bank in passes, the first of " + std::to_string(pass), got, 0,
                                     bank_columns(head_of(in, 0, pass), bank), pass);
            failures +=
                same_columns("bank in passes, the last of 8", got, static_cast<std::size_t>(pass),
                             bank_columns(head_of(in, pass, 8), bank), 8);
        }

        // Few active neurons, or none, or all: positive inputs, both routes.
        {
            make_sparse_experts();
            const auto sparse_parents = make_parents(kSparseFirst, kSparseCount);
            const BankView sparse     = bank_view(*sparse_parents, kSparseFirst, kSparseCount);
            std::vector<int> ids;
            for (int e = 0; e < kSparseCount; ++e) { ids.push_back(kSparseFirst + e); }
            const auto in_sparse = presence(ids, kExperts);
            for (const int tokens : {1, 6, 8, 40}) {
                Routing r = make_routing(ids, kExperts, tokens, 500U + tokens);
                for (float& v : r.x) { v = std::fabs(v); }
                const Inputs in = upload(r, tokens);
                const auto got =
                    run_checked("sparse", tokens, bank_issue(in, sparse), false, failures);
                failures += verify("sparse", r, got, tokens, checked_tokens(tokens, 2), in_sparse);
            }
            // The expert without active neurons alone: +0.
            Routing r = make_routing(ids, kExperts, 1, 600U);
            for (float& v : r.x) { v = std::fabs(v); }
            r.ids.assign(r.ids.size(), -1);
            r.ids[2]         = kSparseFirst;
            const Inputs in  = upload(r, 1);
            const auto got   = bank_columns(in, sparse);
            const bool zeros = std::all_of(got.begin(), got.end(),
                                           [](float v) { return v == 0.0F && !std::signbit(v); });
            std::cout << "CASE no active neuron zeros=" << zeros << (zeros ? " ok" : " FAIL")
                      << '\n';
            failures += zeros ? 0 : 1;
        }

        // TP: Store(bank 0) then Accumulate(bank 1) equals fl32(p0 + p1).
        {
            const Routing& r     = *routings[33];
            const Inputs in      = upload(r, 33);
            const BankView half0 = bank_view(*parents, 30, 8), half1 = bank_view(*parents, 38, 8);
            const std::size_t count = static_cast<std::size_t>(33) * H;
            GuardedDeviceBuffer p0(count * 4), p1(count * 4), one(count * 4);
            Tensor t0(p0.data(), DType::FP32, {H, 33}), t1(p1.data(), DType::FP32, {H, 33}),
                tone(one.data(), DType::FP32, {H, 33});
            WorkspaceArena work(ops::moe_bank_relu2_workspace_bytes(K, I, 33));
            const ops::MoeBankRelu2 b0{half0.up, half0.down, 30}, b1{half1.up, half1.down, 38};
            ops::moe_bank_relu2(in.tx, in.tids, in.tw, b0, ops::MoeBankOutput::Store, t0, work,
                                nullptr);
            ops::moe_bank_relu2(in.tx, in.tids, in.tw, b1, ops::MoeBankOutput::Store, t1, work,
                                nullptr);
            ops::moe_bank_relu2(in.tx, in.tids, in.tw, b0, ops::MoeBankOutput::Store, tone, work,
                                nullptr);
            ops::moe_bank_relu2(in.tx, in.tids, in.tw, b1, ops::MoeBankOutput::Accumulate, tone,
                                work, nullptr);
            cuda_synchronize();
            const auto a           = from_device<float>(p0.data(), count),
                       b           = from_device<float>(p1.data(), count),
                       c           = from_device<float>(one.data(), count);
            std::size_t mismatches = 0;
            for (std::size_t i = 0; i < count; ++i) {
                const float sum = a[i] + b[i];
                mismatches += std::memcmp(&sum, &c[i], 4) != 0;
            }
            std::cout << "CASE two banks T=33 tp1_vs_tp2_mismatches=" << mismatches
                      << (mismatches ? " FAIL" : " ok") << '\n';
            failures += mismatches != 0;
        }

        // Slots, planar and slot-major, holding the bank's experts: the bank's bits.
        for (const bool slot_major : {false, true}) {
            const auto pool = make_pool(bank_ids, kExperts, slot_major, 77U);
            const ops::Relu2SlotsLayer layer{
                ops::kMoeM5Nano, Tensor(pool->table_device->data(), DType::I32, {kExperts})};
            const std::string label = slot_major ? "slots slot-major" : "slots planar";
            for (const int tokens : {1, 2, 8}) {
                const Routing& r = *routings[tokens];
                const Inputs in  = upload(r, tokens);
                const auto got   = run_checked(
                    label, tokens,
                    [&](Tensor& out, bool accumulate, cudaStream_t stream) {
                        WorkspaceArena work(
                            ops::moe_slots_relu2_workspace_bytes(ops::kMoeM5Nano, tokens));
                        ops::moe_slots_relu2(in.tx, in.tids, in.tw, layer, pool->pool,
                                             accumulate ? ops::MoeSlotsOutput::Accumulate
                                                          : ops::MoeSlotsOutput::Store,
                                               out, work, stream);
                        CUDA_CHECK(cudaStreamSynchronize(stream));
                    },
                    false, failures);
                failures += verify(label, r, got, tokens, checked_tokens(tokens, 2), in_bank);
                const bool same =
                    std::memcmp(got.data(), bank_results[tokens].data(), got.size() * 4) == 0;
                std::cout << "CASE " << label << " T=" << tokens << " same_bits_as_bank=" << same
                          << (same ? " ok" : " FAIL") << '\n';
                failures += same ? 0 : 1;
            }
            for (int i = 0; i < 2; ++i) {
                failures +=
                    pool->planes[static_cast<std::size_t>(i % pool->planes.size())]->verify_guards(
                        "pool") != 0;
            }
        }

        // Grouped over pieces: T = 4097 reports [0, 4096) then [4096, 1). Over the slot table's 512
        // entries T = 9 is a narrow call: the bits of its tokens alone, T = 4097 those of the bank.
        {
            // moe_grouped_relu2 takes a slot table of E entries.
            const int entries = ops::kMoeM5Nano.experts;
            const auto pool   = make_pool(bank_ids, entries, true, 78U);
            const ops::Relu2SlotsLayer layer{
                ops::kMoeM5Nano, Tensor(pool->table_device->data(), DType::I32, {entries})};
            for (const int tokens : {9, 4097}) {
                const Routing r = make_routing(bank_ids, kExperts, tokens, 300U + tokens);
                const Inputs in = upload(r, tokens);
                std::vector<std::pair<int, int>> pieces;
                const std::size_t count = static_cast<std::size_t>(tokens) * H;
                GuardedDeviceBuffer grouped(count * 4), banked(count * 4);
                Tensor tg(grouped.data(), DType::FP32, {H, tokens}),
                    tb(banked.data(), DType::FP32, {H, tokens});
                WorkspaceArena work(
                    ops::moe_grouped_relu2_workspace_bytes(ops::kMoeM5Nano, tokens));
                ops::moe_grouped_relu2(
                    in.tx, in.tids, in.tw, layer, pool->pool, tg, work, nullptr,
                    [&](std::int32_t first, std::int32_t n) { pieces.emplace_back(first, n); });
                WorkspaceArena bank_work(ops::moe_bank_relu2_workspace_bytes(K, I, tokens));
                const ops::MoeBankRelu2 b{bank.up, bank.down, bank.first_expert};
                const bool wide = tokens > ops::kMoeGroupedRelu2Columns;
                const int piece = wide ? ops::kMoeGroupedRelu2Columns : 1;
                for (int first = 0; first < tokens; first += piece) {
                    const Inputs part = head_of(in, first, std::min(piece, tokens - first));
                    Tensor to(static_cast<float*>(tb.data) + static_cast<std::size_t>(first) * H,
                              DType::FP32, {H, part.tokens});
                    ops::moe_bank_relu2(part.tx, part.tids, part.tw, b, ops::MoeBankOutput::Store,
                                        to, bank_work, nullptr);
                }
                cuda_synchronize();
                const auto got = from_device<float>(grouped.data(), count);
                const auto ref = from_device<float>(banked.data(), count);
                const std::vector<std::pair<int, int>> want =
                    tokens > ops::kMoeGroupedRelu2Columns
                        ? std::vector<std::pair<int, int>>{{0, ops::kMoeGroupedRelu2Columns},
                                                           {ops::kMoeGroupedRelu2Columns,
                                                            tokens - ops::kMoeGroupedRelu2Columns}}
                        : std::vector<std::pair<int, int>>{{0, tokens}};
                const bool same     = std::memcmp(got.data(), ref.data(), count * 4) == 0;
                const bool reported = pieces == want;
                std::cout << "CASE grouped T=" << tokens << " pieces_ok=" << reported
                          << " same_bits_as_bank=" << same << ((same && reported) ? " ok" : " FAIL")
                          << '\n';
                failures += (same && reported) ? 0 : 1;
                std::vector<int> checked = checked_tokens(tokens, 1);
                if (tokens > ops::kMoeGroupedRelu2Columns) {
                    checked.push_back(ops::kMoeGroupedRelu2Columns - 1);
                    checked.push_back(ops::kMoeGroupedRelu2Columns);
                }
                failures += verify("grouped", r, got, tokens, checked, in_bank);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "moe_relu2 test error: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAIL" : "PASS") << " moe_relu2 (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
