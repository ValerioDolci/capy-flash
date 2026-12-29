// The Ops of include/ninfer/ops/moe_relu2_stream.h against a host reference of their contracts.
//
// Plan: routings of 512 experts, top-10, at 1, 300, 4096 and 8192 tokens, uniform and skewed (a
// power law over a shuffled order, a fifth of the experts never routed), one and two partitions,
// with and without the host share and a resident table. Integer costs, so every sum of the share
// is exact in FP32 and the reference takes the same prefix. Checked word for word: the slot table,
// the slot tables of one and of three copy groups, the host table, the plan header (group ends)
// and the copy list; at two partitions both GPUs' plans give the same host share, and every routed
// expert is in exactly one group of one GPU or on the host.
// Copies (moe_relu2_stream_copy, moe_relu2_pick_copy, moe_relu2_expert_copy): 48 experts of
// kMoeM5Nano's planes in mapped page-locked host memory, W1 random bytes and W2 neuron-major from
// random rows by the definition of ops/moe_relu2/neuron_major.h, copied into a slot-major device
// pool by a plan in one group and in three, by picks and by lists of 1 to 16 experts. Every slot
// copied holds its expert by rows and every other one is untouched. Reports the copy's rate (no
// criterion). The loader's rearrangement (neuron_major_rows.h) gives the same planes as the
// definition. Merge: fl32(a + b) bit for bit.
#include "core/settled_copy.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/moe_relu2_stream.h"
#include "ops/moe_relu2/neuron_major.h"
#include "ops/moe_relu2/neuron_major_rows.h"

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
    CUDA_CHECK(ninfer::try_copy_to_device(d_ids.p, ids.data(), ids.size() * 4));
    if (resident != nullptr) {
        CUDA_CHECK(ninfer::try_copy_to_device(d_resident.p, resident->data(), kE * 4));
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
        CUDA_CHECK(ninfer::try_copy_to_device(d_resident.p, resident->data(), kE * 4));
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

// One expert's W2 planes in the neuron-major layout from its rows, element by element.
void neurons_from_rows(const std::byte* rows, std::byte* neurons) {
    using namespace ops::neuron_major;
    for (int r = 0; r < kOutputs; ++r) {
        const std::byte* const row = rows + std::int64_t{r} * (kNeurons / 2);
        for (int n = 0; n < kNeurons; ++n) {
            const std::byte code = row[n / 2] >> (n % 2 * 4) & std::byte{0x0F};
            std::byte& pair      = neurons[n * kNeuronBytes + r / 2];
            pair =
                r % 2 == 0 ? (pair & std::byte{0xF0}) | code : (pair & std::byte{0x0F}) | code << 4;
        }
    }
}

void groups_from_rows(const std::byte* rows, std::byte* groups) {
    using namespace ops::neuron_major;
    constexpr int kRow = kNeurons / kGroup;
    for (int r = 0; r < kOutputs; ++r) {
        for (int g = 0; g < kRow; ++g) {
            groups[g * kGroupWords + scale_word(r)] = rows[r * kRow + g];
        }
    }
}

std::vector<std::byte> random_bytes(std::size_t n, std::uint64_t seed) {
    std::vector<std::byte> v(n);
    std::mt19937_64 rng(seed);
    for (std::size_t i = 0; i + 8 <= n; i += 8) {
        const std::uint64_t w = rng();
        std::memcpy(v.data() + i, &w, 8);
    }
    return v;
}

// The loader's rearrangement equals the definition from and to any alignment, and writes nothing
// else.
void test_rows() {
    using namespace ops::neuron_major;

    struct Plane {
        const char* name;
        std::int64_t bytes;
        void (*production)(const std::byte*, std::byte*);
        void (*definition)(const std::byte*, std::byte*);
    };

    const std::array<Plane, 2> planes = {
        {{"codes", kCodeBytes, codes_from_rows, neurons_from_rows},
         {"scale words", kScaleBytes, scales_from_rows, groups_from_rows}}};
    for (const Plane& p : planes) {
        const auto bytes = static_cast<std::size_t>(p.bytes);
        const auto rows  = random_bytes(bytes + 64, 7);
        for (const std::size_t from : {0, 5}) {
            std::vector<std::byte> want(bytes);
            p.definition(rows.data() + from, want.data());
            for (const std::size_t to : {0, 24}) {
                std::vector<std::byte> room(bytes + 256, std::byte{0xA5});
                const auto base      = reinterpret_cast<std::uintptr_t>(room.data());
                const std::size_t at = (64 - base % 64) % 64 + 64 + to;
                p.production(rows.data() + from, room.data() + at);
                const bool same = std::memcmp(room.data() + at, want.data(), bytes) == 0;
                bool around     = true;
                for (std::size_t i = 0; i < room.size(); ++i) {
                    around = around && (i - at < bytes || room[i] == std::byte{0xA5});
                }
                check(same && around, std::string("rows to neurons: ") + p.name + ", from +" +
                                          std::to_string(from) + " to +" + std::to_string(to));
            }
        }
    }
}

template <class Body>
bool refused(Body&& body) {
    try {
        body();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

void test_copy() {
    constexpr int kBankExperts              = 48;
    const std::array<std::int64_t, 4> bytes = {
        ops::kMoeM5Nano.up_code_bytes(), ops::kMoeM5Nano.up_scale_bytes(),
        ops::kMoeM5Nano.down_code_bytes(), ops::kMoeM5Nano.down_scale_bytes()};
    const std::int64_t slot_bytes = ops::kMoeM5Nano.expert_bytes();
    // The experts as a slot holds them, and the host bank: four planar arrays of kBankExperts.
    std::array<std::vector<std::byte>, 4> stored;
    std::array<std::byte*, 4> bank{};
    for (std::size_t q = 0; q < 4; ++q) {
        const auto plane = static_cast<std::size_t>(bytes[q]) * kBankExperts;
        stored[q]        = random_bytes(plane, 99 + q);
        void* h          = nullptr;
        CUDA_CHECK(cudaHostAlloc(&h, plane, cudaHostAllocMapped | cudaHostAllocPortable));
        bank[q] = static_cast<std::byte*>(h);
        for (int e = 0; e < kBankExperts; ++e) {
            const std::byte* const from = stored[q].data() + e * bytes[q];
            std::byte* const to         = bank[q] + e * bytes[q];
            if (q == 2) {
                neurons_from_rows(from, to);
            } else if (q == 3) {
                groups_from_rows(from, to);
            } else {
                std::memcpy(to, from, static_cast<std::size_t>(bytes[q]));
            }
        }
    }
    // Slot-major device pool: guard slots, a ring of kBankExperts slots from slot 2, guard after.
    constexpr int kRingFirst = 2, kSlots = kRingFirst + kBankExperts + 1;
    std::byte* pool = nullptr;
    CUDA_CHECK(cudaMalloc(&pool, static_cast<std::size_t>(slot_bytes) * kSlots));
    const std::array<std::int64_t, 4> offset = {0, bytes[0], bytes[0] + bytes[1],
                                                bytes[0] + bytes[1] + bytes[2]};
    const ops::Relu2SlotPool host_bank{.up_codes    = {bank[0], bytes[0]},
                                       .up_scales   = {bank[1], bytes[1]},
                                       .down_codes  = {bank[2], bytes[2]},
                                       .down_scales = {bank[3], bytes[3]},
                                       .slots       = kBankExperts,
                                       .down_layout = ops::Relu2DownLayout::NeuronMajor};
    const ops::Relu2SlotPool device_pool{.up_codes    = {pool + offset[0], slot_bytes},
                                         .up_scales   = {pool + offset[1], slot_bytes},
                                         .down_codes  = {pool + offset[2], slot_bytes},
                                         .down_scales = {pool + offset[3], slot_bytes},
                                         .slots       = kSlots};
    const auto clear = [&] {
        CUDA_CHECK(cudaMemset(pool, 0xA5, static_cast<std::size_t>(slot_bytes) * kSlots));
        CUDA_CHECK(cudaDeviceSynchronize());
    };
    // held[s]: the expert slot s must hold, -1: none, untouched.
    std::vector<std::byte> got(static_cast<std::size_t>(slot_bytes) * kSlots);
    const auto verify = [&](const std::string& what, const std::vector<int>& held) {
        CUDA_CHECK(cudaMemcpy(got.data(), pool, got.size(), cudaMemcpyDeviceToHost));
        std::array<int, 4> wrong{};
        int written = 0;
        for (int s = 0; s < kSlots; ++s) {
            const int e           = held[static_cast<std::size_t>(s)];
            const std::byte* slot = got.data() + s * slot_bytes;
            if (e < 0) {
                written += !std::all_of(slot, slot + slot_bytes,
                                        [](std::byte v) { return v == std::byte{0xA5}; });
                continue;
            }
            for (std::size_t q = 0; q < 4; ++q) {
                wrong[q] += std::memcmp(slot + offset[q], stored[q].data() + e * bytes[q],
                                        static_cast<std::size_t>(bytes[q])) != 0;
            }
        }
        check(wrong == std::array<int, 4>{},
              what + ": every slot copied holds its expert by rows (wrong W1 codes " +
                  std::to_string(wrong[0]) + ", scales " + std::to_string(wrong[1]) +
                  ", W2 codes " + std::to_string(wrong[2]) + ", scales " +
                  std::to_string(wrong[3]) + ")");
        check(written == 0, what + ": the other slots are untouched");
    };
    // A plan copying experts 47, 46, ..., 2 into ring slots 0.. (descending, so slot != id), in
    // one group; then the same in three groups (ends 16, 31, 46), copied group by group.
    std::vector<std::int32_t> plan(ops::kRelu2StreamPlanWords, 0);
    const int n                   = kBankExperts - 2;
    plan[ops::kRelu2StreamCopies] = n;
    for (int g = 0; g < ops::kRelu2StreamMaxGroups; ++g) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] = n;
    }
    std::vector<int> ring(kSlots, -1);
    for (int i = 0; i < n; ++i) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamHeader + i)] = kBankExperts - 1 - i;
        ring[static_cast<std::size_t>(kRingFirst + i)]              = kBankExperts - 1 - i;
    }
    DeviceInts d_plan(plan.size());
    CUDA_CHECK(ninfer::try_copy_to_device(d_plan.p, plan.data(), plan.size() * 4));
    cudaEvent_t a = nullptr, b = nullptr;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    for (const int blocks : {1, 3, 5, 8, 16, 32}) {
        clear();
        CUDA_CHECK(cudaEventRecord(a));
        ops::moe_relu2_stream_copy(d_plan.p, host_bank, device_pool, kRingFirst, 0, blocks,
                                   nullptr);
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        std::cout << "copy " << n << " experts, " << blocks << " CTAs: " << ms << " ms, "
                  << static_cast<double>(n) * slot_bytes / (ms * 1e6) << " GB/s\n";
        verify("copy, one group, " + std::to_string(blocks) + " blocks", ring);
    }
    // Three groups: ends 16, 31, 46.
    clear();
    for (int g = 0; g < 3; ++g) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] = ((g + 1) * n + 2) / 3;
    }
    CUDA_CHECK(ninfer::try_copy_to_device(d_plan.p, plan.data(), plan.size() * 4));
    for (int g = 0; g < 3; ++g) {
        ops::moe_relu2_stream_copy(d_plan.p, host_bank, device_pool, kRingFirst, g, 16, nullptr);
    }
    verify("copy, three groups", ring);
    // An empty plan copies nothing.
    for (int g = 0; g < ops::kRelu2StreamMaxGroups; ++g) {
        plan[static_cast<std::size_t>(ops::kRelu2StreamGroupEnds + g)] = 0;
    }
    plan[ops::kRelu2StreamCopies] = 0;
    clear();
    CUDA_CHECK(ninfer::try_copy_to_device(d_plan.p, plan.data(), plan.size() * 4));
    ops::moe_relu2_stream_copy(d_plan.p, host_bank, device_pool, kRingFirst, 0, 16, nullptr);
    const std::vector<int> none(kSlots, -1);
    verify("copy, an empty plan", none);

    // Picks: expert picks[i] to slot i, their count on the device.
    for (const int count : {0, 1, 11}) {
        std::vector<std::int32_t> picks(33, -1);
        std::vector<int> held(kSlots, -1);
        for (int i = 0; i < count; ++i) {
            picks[static_cast<std::size_t>(i)] = (7 * i + 5) % kBankExperts;
            held[static_cast<std::size_t>(i)]  = picks[static_cast<std::size_t>(i)];
        }
        picks[32] = count;
        DeviceInts d_picks(picks.size());
        CUDA_CHECK(ninfer::try_copy_to_device(d_picks.p, picks.data(), picks.size() * 4));
        clear();
        ops::moe_relu2_pick_copy(d_picks.p, d_picks.p + 32, host_bank, device_pool, 16, nullptr);
        verify("picks, " + std::to_string(count) + " experts", held);
    }

    // Host lists: any expert to any slot.
    const auto listed = [&](int e, int s) {
        ops::Relu2ExpertCopy c;
        for (std::size_t q = 0; q < 4; ++q) {
            c.bank[q] = bank[q] + e * bytes[q];
            c.slot[q] = pool + s * slot_bytes + offset[q];
        }
        return c;
    };
    for (const int count : {0, 1, 5, ops::kRelu2CopyMaxExperts}) {
        for (const int blocks : {1, 5}) {
            std::vector<ops::Relu2ExpertCopy> list;
            std::vector<int> held(kSlots, -1);
            for (int i = 0; i < count; ++i) {
                const int e = (11 * i + 3) % kBankExperts, s = (5 * i + 4) % kSlots;
                list.push_back(listed(e, s));
                held[static_cast<std::size_t>(s)] = e;
            }
            clear();
            ops::moe_relu2_expert_copy(list, blocks, nullptr);
            verify("list, " + std::to_string(count) + " experts, " + std::to_string(blocks) +
                       " blocks",
                   held);
        }
    }

    // A bank by rows, slots by neurons, more experts than a list holds, no block: refused.
    ops::Relu2SlotPool by_rows = host_bank, by_neurons = device_pool;
    by_rows.down_layout    = ops::Relu2DownLayout::RowMajor;
    by_neurons.down_layout = ops::Relu2DownLayout::NeuronMajor;
    check(refused([&] {
              ops::moe_relu2_stream_copy(d_plan.p, by_rows, device_pool, kRingFirst, 0, 16,
                                         nullptr);
          }) &&
              refused([&] {
                  ops::moe_relu2_stream_copy(d_plan.p, host_bank, by_neurons, kRingFirst, 0, 16,
                                             nullptr);
              }) &&
              refused([&] {
                  ops::moe_relu2_pick_copy(d_plan.p, d_plan.p, by_rows, device_pool, 16, nullptr);
              }),
          "a bank by rows or slots by neurons are refused");
    const std::vector<ops::Relu2ExpertCopy> many(ops::kRelu2CopyMaxExperts + 1, listed(0, 0));
    check(refused([&] { ops::moe_relu2_expert_copy(many, 3, nullptr); }) &&
              refused([&] { ops::moe_relu2_expert_copy({many.data(), 1}, 0, nullptr); }),
          "a list too long and a copy without blocks are refused");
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
    CUDA_CHECK(ninfer::try_copy_to_device(da, a.data(), kN * sizeof(float)));
    CUDA_CHECK(ninfer::try_copy_to_device(db, b.data(), kN * sizeof(float)));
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
        test_rows();
        test_copy();
        test_merge();
    } catch (const std::exception& e) {
        std::cout << "FAIL exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << (failures == 0 ? "PASS\n" : "FAIL\n");
    return failures == 0 ? 0 : 1;
}
