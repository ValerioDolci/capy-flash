// moe_relu2_stream_plan and moe_relu2_stream_copy (include/ninfer/ops/moe_relu2_stream.h)
// against a host reference of their contracts.
//
// Plan: routings of 512 experts, top-10, at 1, 300, 4096 and 8192 tokens, uniform and skewed (a
// power law over a shuffled order, a fifth of the experts never routed), one and two partitions,
// with and without the host share and a resident table. Integer costs, so every sum of the share
// is exact in FP32 and the reference takes the same prefix. Checked word for word: the slot table,
// the slot tables of one and of three copy groups, the host table, the plan header (group ends)
// and the copy list; at two partitions both GPUs' plans give the same host share, and every routed
// expert is in exactly one group of one GPU or on the host.
// Copy: 48 experts of kMoeM5Nano's planes in mapped page-locked host memory (random bytes), copied
// by a plan into a slot-major device pool with a guard before and after the ring, in one group and
// in three; every copied plane equals its expert's and the guards are untouched. Reports the
// copy's rate (no criterion). Merge: fl32(a + b) bit for bit.
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/moe_relu2_stream.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace ninfer;

namespace {

constexpr int kE = 512;
constexpr int kK = 10;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cout << "FAIL " << what << "\n";
    }
}

std::vector<std::int32_t> make_ids(int tokens, bool skewed, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<double> weight(kE, 1.0);
    if (skewed) {
        std::vector<int> order(kE);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        for (int r = 0; r < kE; ++r) {
            weight[static_cast<std::size_t>(order[static_cast<std::size_t>(r)])] =
                r < kE * 4 / 5 ? 1.0 / std::pow(r + 1.0, 1.1) : 0.0;
        }
    }
    std::vector<std::int32_t> ids(static_cast<std::size_t>(tokens) * kK);
    for (int t = 0; t < tokens; ++t) {
        std::vector<double> w = weight;
        for (int j = 0; j < kK; ++j) {
            std::discrete_distribution<int> pick(w.begin(), w.end());
            const int e                               = pick(rng);
            ids[static_cast<std::size_t>(t) * kK + j] = e;
            w[static_cast<std::size_t>(e)]            = 0.0;
        }
    }
    return ids;
}

struct Expected {
    // table: the G slot tables one after the other (group 0 first).
    std::vector<std::int32_t> table, host_table, plan;
};

Expected reference(const std::vector<std::int32_t>& ids, const std::vector<std::int32_t>* resident,
                   const ops::Relu2StreamPlan& p) {
    std::vector<int> count(kE, 0);
    for (const std::int32_t id : ids) {
        if (id >= 0 && id < kE) { ++count[static_cast<std::size_t>(id)]; }
    }
    std::vector<int> order(kE);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return count[static_cast<std::size_t>(a)] < count[static_cast<std::size_t>(b)];
    });
    std::vector<std::uint8_t> host(kE, 0);
    int taken = 0, host_routes = 0, routed = 0;
    int left[2] = {0, 0}, left_routes[2] = {0, 0};
    for (int e = 0; e < kE; ++e) {
        if (count[static_cast<std::size_t>(e)] > 0) {
            ++left[e % p.partitions];
            left_routes[e % p.partitions] += count[static_cast<std::size_t>(e)];
            ++routed;
        }
    }
    if (p.host_share) {
        // Costs in multiples of 1/4: every product and sum below is exact in FP32.
        float spent = 0.0F;
        for (const int e : order) {
            const int c = count[static_cast<std::size_t>(e)];
            if (c == 0) { continue; }
            const float cost = p.cost.host_expert + p.cost.host_token * static_cast<float>(c);
            --left[e % p.partitions];
            left_routes[e % p.partitions] -= c;
            float device = 0.0F;
            for (int q = 0; q < p.partitions; ++q) {
                device =
                    std::max(device, p.cost.link * static_cast<float>(left[q]) +
                                         p.cost.device_route * static_cast<float>(left_routes[q]));
            }
            if (spent + cost > device) { break; }
            spent += cost;
            host[static_cast<std::size_t>(e)] = 1;
            ++taken;
            host_routes += c;
        }
    }
    Expected x;
    const int G = p.groups;
    x.table.assign(static_cast<std::size_t>(G) * kE, -1);
    x.host_table.assign(kE, 0);
    x.plan.assign(ops::kRelu2StreamPlanWords, -7);
    std::vector<int> copied;
    for (int e = 0; e < kE; ++e) {
        if (host[static_cast<std::size_t>(e)] != 0) {
            x.host_table[static_cast<std::size_t>(e)] = -1;
        }
        if (count[static_cast<std::size_t>(e)] == 0 || host[static_cast<std::size_t>(e)] != 0 ||
            e % p.partitions != p.partition) {
            continue;
        }
        const int slot = resident != nullptr ? (*resident)[static_cast<std::size_t>(e)] : -1;
        if (slot >= 0) {
            x.table[static_cast<std::size_t>(e)] = slot;
        } else {
            copied.push_back(e);
        }
    }
    const int copies = static_cast<int>(copied.size());
    std::vector<int> ends(ops::kRelu2StreamMaxGroups, copies);
    for (int g = 0; g < G; ++g) {
        ends[static_cast<std::size_t>(g)] = ((g + 1) * copies + G - 1) / G;
    }
    for (int i = 0, g = 0; i < copies; ++i) {
        while (i >= ends[static_cast<std::size_t>(g)]) { ++g; }
        const int e = copied[static_cast<std::size_t>(i)];
        x.table[static_cast<std::size_t>(g) * kE + static_cast<std::size_t>(e)] = p.ring_first + i;
        x.plan[static_cast<std::size_t>(ops::kRelu2StreamHeader + i)]           = e;
    }
    for (int g = 0; g < ops::kRelu2StreamMaxGroups; ++g) {
        x.plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] =
            ends[static_cast<std::size_t>(g)];
    }
    x.plan[ops::kRelu2StreamCopies]      = copies;
    x.plan[ops::kRelu2StreamHostExperts] = taken;
    x.plan[ops::kRelu2StreamRouted]      = routed;
    x.plan[ops::kRelu2StreamHostRoutes]  = host_routes;
    return x;
}

struct DeviceInts {
    std::int32_t* p = nullptr;

    explicit DeviceInts(std::size_t n) { CUDA_CHECK(cudaMalloc(&p, n * sizeof(std::int32_t))); }

    ~DeviceInts() { (void)cudaFree(p); }

    DeviceInts(const DeviceInts&)            = delete;
    DeviceInts& operator=(const DeviceInts&) = delete;
};

std::vector<std::int32_t> read(const std::int32_t* p, std::size_t n) {
    std::vector<std::int32_t> v(n);
    CUDA_CHECK(cudaMemcpy(v.data(), p, n * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    return v;
}

// Plans `ids` on the device and compares with the reference; returns the host table.
std::vector<std::int32_t> plan_case(const std::string& name, const std::vector<std::int32_t>& ids,
                                    const std::vector<std::int32_t>* resident,
                                    const ops::Relu2StreamPlan& p,
                                    std::vector<std::int32_t>* table_out) {
    const int tokens = static_cast<int>(ids.size()) / kK;
    const auto G     = static_cast<std::size_t>(p.groups);
    DeviceInts d_ids(ids.size()), d_table(G * kE), d_host(kE), d_plan(ops::kRelu2StreamPlanWords),
        d_resident(kE);
    CUDA_CHECK(cudaMemcpy(d_ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice));
    if (resident != nullptr) {
        CUDA_CHECK(cudaMemcpy(d_resident.p, resident->data(), kE * 4, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_table.p, 0x55, G * kE * 4));
    CUDA_CHECK(cudaMemset(d_host.p, 0x55, kE * 4));
    CUDA_CHECK(cudaMemset(d_plan.p, 0xff, ops::kRelu2StreamPlanWords * 4));
    const Tensor t_ids(d_ids.p, DType::I32, {kK, tokens});
    ops::moe_relu2_stream_plan(t_ids, resident != nullptr ? d_resident.p : nullptr, p, d_table.p,
                               G > 1 ? d_table.p + kE : nullptr, d_host.p, d_plan.p, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Expected x = reference(ids, resident, p);
    const auto table = read(d_table.p, G * kE);
    const auto host  = read(d_host.p, kE);
    auto plan        = read(d_plan.p, ops::kRelu2StreamPlanWords);
    const int n      = x.plan[ops::kRelu2StreamCopies];
    bool plan_ok     = true;
    for (int i = 0; i < ops::kRelu2StreamHeader + n; ++i) {
        plan_ok =
            plan_ok && plan[static_cast<std::size_t>(i)] == x.plan[static_cast<std::size_t>(i)];
    }
    check(table == x.table, name + ": slot tables");
    check(host == x.host_table, name + ": host table");
    check(plan_ok, name + ": plan header and copy list");
    std::cout << name << ": routed " << x.plan[ops::kRelu2StreamRouted] << ", host "
              << x.plan[ops::kRelu2StreamHostExperts] << " (" << x.plan[ops::kRelu2StreamHostRoutes]
              << " routes), copies " << n << " in " << p.groups << " groups\n";
    if (table_out != nullptr) { *table_out = table; }
    return host;
}

void test_plans() {
    const ops::Relu2StreamCost cost{
        .host_expert = 100.0F, .host_token = 36.0F, .link = 128.0F, .device_route = 0.25F};
    std::vector<std::int32_t> resident(kE, -1);
    for (int e = 0; e < kE; e += 3) { resident[static_cast<std::size_t>(e)] = 7 + e / 3; }
    int seed = 1;
    for (const int tokens : {1, 300, 4096, 8192}) {
        for (const bool skewed : {false, true}) {
            const auto ids = make_ids(tokens, skewed, static_cast<std::uint32_t>(seed++));
            const std::string base =
                std::to_string(tokens) + (skewed ? " skewed" : " uniform") + " tokens";
            for (const bool share : {false, true}) {
                ops::Relu2StreamPlan p;
                p.ring_first           = 1000;
                p.ring_slots           = 512;
                p.host_share           = share;
                p.cost                 = cost;
                p.groups               = share ? 3 : 1;
                const std::string what = base + (share ? ", host share, 3 groups" : "");
                plan_case(what + ", one GPU", ids, nullptr, p, nullptr);
                plan_case(what + ", one GPU, residents", ids, &resident, p, nullptr);
                // Two GPUs: the same host share on both; every routed expert on one place.
                p.partitions = 2;
                p.ring_slots = 256;
                std::array<std::vector<std::int32_t>, 2> tables;
                std::array<std::vector<std::int32_t>, 2> hosts;
                for (int r = 0; r < 2; ++r) {
                    p.partition                        = r;
                    hosts[static_cast<std::size_t>(r)] = plan_case(
                        what + ", GPU " + std::to_string(r) + "/2", ids,
                        r == 0 ? &resident : nullptr, p, &tables[static_cast<std::size_t>(r)]);
                }
                check(hosts[0] == hosts[1], base + ": both GPUs take the same host share");
                std::vector<int> count(kE, 0);
                for (const auto id : ids) { ++count[static_cast<std::size_t>(id)]; }
                bool once = true;
                for (int e = 0; e < kE; ++e) {
                    int places = hosts[0][static_cast<std::size_t>(e)] < 0 ? 1 : 0;
                    for (const auto& t : tables) {
                        for (int g = 0; g < p.groups; ++g) {
                            places +=
                                t[static_cast<std::size_t>(g) * kE + static_cast<std::size_t>(e)] >=
                                0;
                        }
                    }
                    once = once && places == (count[static_cast<std::size_t>(e)] > 0 ? 1 : 0);
                }
                check(once,
                      what +
                          ": every routed expert in exactly one group of one GPU or on the host");
            }
        }
    }
}

// Plans ahead of the routing (Relu2StreamPlan::every_expert): the plan of a routing that routes
// every expert once, whatever `ids` holds (none on the device here).
void every_case(const std::string& name, const std::vector<std::int32_t>* resident,
                const ops::Relu2StreamPlan& p) {
    std::vector<std::int32_t> all(kE);
    std::iota(all.begin(), all.end(), 0);
    const auto G = static_cast<std::size_t>(p.groups);
    DeviceInts d_table(G * kE), d_plan(ops::kRelu2StreamPlanWords), d_resident(kE);
    if (resident != nullptr) {
        CUDA_CHECK(cudaMemcpy(d_resident.p, resident->data(), kE * 4, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemset(d_table.p, 0x55, G * kE * 4));
    CUDA_CHECK(cudaMemset(d_plan.p, 0xff, ops::kRelu2StreamPlanWords * 4));
    const Tensor none(nullptr, DType::I32, {1, 1});
    ops::moe_relu2_stream_plan(none, resident != nullptr ? d_resident.p : nullptr, p, d_table.p,
                               G > 1 ? d_table.p + kE : nullptr, nullptr, d_plan.p, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Expected x = reference(all, resident, p);
    const auto table = read(d_table.p, G * kE);
    const auto plan  = read(d_plan.p, ops::kRelu2StreamPlanWords);
    const int n      = x.plan[ops::kRelu2StreamCopies];
    bool plan_ok     = true;
    for (int i = 0; i < ops::kRelu2StreamHeader + n; ++i) {
        if (i == ops::kRelu2StreamHostExperts || i == ops::kRelu2StreamHostRoutes) { continue; }
        plan_ok =
            plan_ok && plan[static_cast<std::size_t>(i)] == x.plan[static_cast<std::size_t>(i)];
    }
    check(table == x.table, name + ": slot tables");
    check(plan_ok, name + ": plan header and copy list");
    std::cout << name << ": copies " << n << " in " << p.groups << " groups\n";
}

void test_plans_ahead() {
    std::vector<std::int32_t> resident(kE, -1);
    for (int e = 0; e < kE; e += 3) { resident[static_cast<std::size_t>(e)] = 7 + e / 3; }
    ops::Relu2StreamPlan p;
    p.ring_first   = 1000;
    p.ring_slots   = 512;
    p.every_expert = true;
    every_case("every expert, one GPU", nullptr, p);
    p.groups = 2;
    every_case("every expert, one GPU, residents, 2 groups", &resident, p);
    p.partitions = 2;
    p.ring_slots = 256;
    for (int r = 0; r < 2; ++r) {
        p.partition = r;
        every_case("every expert, GPU " + std::to_string(r) + "/2, residents, 2 groups", &resident,
                   p);
    }
    // A host share needs the routing: refused.
    p.host_share = true;
    bool refused = false;
    try {
        DeviceInts d_table(2 * kE), d_plan(ops::kRelu2StreamPlanWords);
        const Tensor none(nullptr, DType::I32, {1, 1});
        ops::moe_relu2_stream_plan(none, nullptr, p, d_table.p, d_table.p + kE, nullptr, d_plan.p,
                                   nullptr);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "every expert with a host share is refused");
}

void test_copy() {
    constexpr int kBankExperts              = 48;
    const std::array<std::int64_t, 4> bytes = {
        ops::kMoeM5Nano.up_code_bytes(), ops::kMoeM5Nano.up_scale_bytes(),
        ops::kMoeM5Nano.down_code_bytes(), ops::kMoeM5Nano.down_scale_bytes()};
    const std::int64_t slot_bytes = ops::kMoeM5Nano.expert_bytes();
    // Host bank: four planar arrays of kBankExperts experts, random bytes.
    std::array<std::byte*, 4> bank{};
    std::mt19937_64 rng(99);
    for (int q = 0; q < 4; ++q) {
        void* h = nullptr;
        CUDA_CHECK(cudaHostAlloc(&h, static_cast<std::size_t>(bytes[q]) * kBankExperts,
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        bank[static_cast<std::size_t>(q)] = static_cast<std::byte*>(h);
        auto* w                           = static_cast<std::uint64_t*>(h);
        for (std::int64_t i = 0; i < bytes[q] * kBankExperts / 8; ++i) { w[i] = rng(); }
    }
    // Slot-major device pool: guard slot, ring of kBankExperts slots from slot 2, guard after.
    constexpr int kRingFirst = 2, kSlots = kRingFirst + kBankExperts + 1;
    std::byte* pool = nullptr;
    CUDA_CHECK(cudaMalloc(&pool, static_cast<std::size_t>(slot_bytes) * kSlots));
    CUDA_CHECK(cudaMemset(pool, 0xA5, static_cast<std::size_t>(slot_bytes) * kSlots));
    const std::array<std::int64_t, 4> offset = {0, bytes[0], bytes[0] + bytes[1],
                                                bytes[0] + bytes[1] + bytes[2]};
    const ops::Relu2SlotPool host_bank{.up_codes    = {bank[0], bytes[0]},
                                       .up_scales   = {bank[1], bytes[1]},
                                       .down_codes  = {bank[2], bytes[2]},
                                       .down_scales = {bank[3], bytes[3]},
                                       .slots       = kBankExperts};
    const ops::Relu2SlotPool device_pool{.up_codes    = {pool + offset[0], slot_bytes},
                                         .up_scales   = {pool + offset[1], slot_bytes},
                                         .down_codes  = {pool + offset[2], slot_bytes},
                                         .down_scales = {pool + offset[3], slot_bytes},
                                         .slots       = kSlots};
    // A plan copying experts 47, 46, ..., 2 into ring slots 0.. (descending, so slot != id), in
    // one group; then the same in three groups (ends 16, 31, 46), copied group by group.
    std::vector<std::int32_t> plan(ops::kRelu2StreamPlanWords, 0);
    const int n                   = kBankExperts - 2;
    plan[ops::kRelu2StreamCopies] = n;
    for (int g = 0; g < ops::kRelu2StreamMaxGroups; ++g) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] = n;
    }
    for (int i = 0; i < n; ++i) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamHeader + i)] = kBankExperts - 1 - i;
    }
    DeviceInts d_plan(plan.size());
    CUDA_CHECK(cudaMemcpy(d_plan.p, plan.data(), plan.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    for (const int blocks : {4, 8, 16, 32}) {
        CUDA_CHECK(cudaEventRecord(a));
        ops::moe_relu2_stream_copy(d_plan.p, host_bank, device_pool, kRingFirst, 0, blocks,
                                   nullptr);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        std::cout << "copy " << n << " experts, " << blocks << " CTAs: " << ms << " ms, "
                  << static_cast<double>(n) * slot_bytes / (ms * 1e6) << " GB/s\n";
    }
    std::vector<std::byte> got(static_cast<std::size_t>(slot_bytes) * kSlots);
    const auto verify = [&](const std::string& what) {
        CUDA_CHECK(cudaMemcpy(got.data(), pool, got.size(), cudaMemcpyDeviceToHost));
        bool planes = true, guards = true;
        for (int i = 0; i < n; ++i) {
            const int e = kBankExperts - 1 - i;
            for (int q = 0; q < 4; ++q) {
                const auto qi        = static_cast<std::size_t>(q);
                const std::byte* dst = got.data() + (kRingFirst + i) * slot_bytes + offset[qi];
                const std::byte* src = bank[qi] + e * bytes[qi];
                planes = planes && std::memcmp(dst, src, static_cast<std::size_t>(bytes[qi])) == 0;
            }
        }
        for (const int slot : {0, 1, kRingFirst + n, kSlots - 1}) {
            const std::byte* p = got.data() + static_cast<std::int64_t>(slot) * slot_bytes;
            for (std::int64_t i = 0; i < slot_bytes; ++i) {
                guards = guards && p[i] == std::byte{0xA5};
            }
        }
        check(planes, what + ": every copied plane equals its expert's");
        check(guards, what + ": the slots outside the copies are untouched");
    };
    verify("copy, one group");
    // Three groups: ends 16, 31, 46.
    CUDA_CHECK(cudaMemset(pool, 0xA5, static_cast<std::size_t>(slot_bytes) * kSlots));
    for (int g = 0; g < 3; ++g) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] = ((g + 1) * n + 2) / 3;
    }
    CUDA_CHECK(cudaMemcpy(d_plan.p, plan.data(), plan.size() * 4, cudaMemcpyHostToDevice));
    for (int g = 0; g < 3; ++g) {
        ops::moe_relu2_stream_copy(d_plan.p, host_bank, device_pool, kRingFirst, g, 16, nullptr);
    }
    verify("copy, three groups");
    // An empty plan copies nothing.
    for (int g = 0; g < ops::kRelu2StreamMaxGroups; ++g) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] = 0;
    }
    plan[ops::kRelu2StreamCopies] = 0;
    CUDA_CHECK(cudaMemset(pool, 0xA5, static_cast<std::size_t>(slot_bytes) * kSlots));
    CUDA_CHECK(cudaMemcpy(d_plan.p, plan.data(), plan.size() * 4, cudaMemcpyHostToDevice));
    ops::moe_relu2_stream_copy(d_plan.p, host_bank, device_pool, kRingFirst, 0, 16, nullptr);
    CUDA_CHECK(cudaMemcpy(got.data(), pool, got.size(), cudaMemcpyDeviceToHost));
    check(std::all_of(got.begin(), got.end(), [](std::byte v) { return v == std::byte{0xA5}; }),
          "copy: an empty plan writes nothing");
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    (void)cudaFree(pool);
    for (std::byte* p : bank) { (void)cudaFreeHost(p); }
}

void test_merge() {
    constexpr int kN = 768 * 37;
    std::vector<float> a(kN), b(kN);
    std::mt19937 rng(5);
    std::normal_distribution<float> d(0.0F, 1.0F);
    for (int i = 0; i < kN; ++i) {
        a[static_cast<std::size_t>(i)] = d(rng);
        b[static_cast<std::size_t>(i)] = d(rng);
    }
    float *da = nullptr, *db = nullptr;
    CUDA_CHECK(cudaMalloc(&da, kN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, kN * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(da, a.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), kN * sizeof(float), cudaMemcpyHostToDevice));
    Tensor ta(da, DType::FP32, {768, 37});
    const Tensor tb(db, DType::FP32, {768, 37});
    ops::moe_relu2_stream_merge(ta, tb, nullptr);
    std::vector<float> got(kN);
    CUDA_CHECK(cudaMemcpy(got.data(), da, kN * sizeof(float), cudaMemcpyDeviceToHost));
    bool same = true;
    for (int i = 0; i < kN; ++i) {
        const float want = a[static_cast<std::size_t>(i)] + b[static_cast<std::size_t>(i)];
        same = same && std::memcmp(&want, &got[static_cast<std::size_t>(i)], sizeof(float)) == 0;
    }
    check(same, "merge: fl32(partial + part) bit for bit");
    (void)cudaFree(da);
    (void)cudaFree(db);
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    try {
        test_plans();
        test_plans_ahead();
        test_copy();
        test_merge();
    } catch (const std::exception& e) {
        std::cout << "FAIL exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << (failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
