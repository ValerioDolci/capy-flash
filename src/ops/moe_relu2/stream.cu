// ninfer::ops - prefill streaming of the relu² routed experts (moe_relu2_stream.h): the plan of a
// layer from its routing (one CTA: counts, the host share, the tables and the copy list) and the
// merge of a copy group's partial. The copies: bank_copy.cu.
#include "ninfer/ops/moe_relu2_stream.h"

#include "core/device.h" // CUDA_CHECK

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kExperts     = 512;
constexpr int kPlanThreads = kExperts;

static_assert(kMoeM5Nano.experts == kExperts);
static_assert(kRelu2StreamPlanWords == kRelu2StreamHeader + kExperts);

struct PlanArgs {
    const std::int32_t* ids;
    int routes;
    bool every;
    const std::int32_t* resident;
    int partitions, partition, ring_first;
    bool host_share;
    int groups;
    float host_expert, host_token, link, device_route;
    std::int32_t* table;
    std::int32_t* group_tables;
    std::int32_t* host_table;
    std::int32_t* out;
};

__global__ void __launch_bounds__(kPlanThreads) stream_plan_kernel(PlanArgs a) {
    __shared__ std::uint32_t count[kExperts];
    __shared__ std::uint32_t key[kExperts]; // c(e) << 9 | e, sorted ascending
    __shared__ std::uint8_t host[kExperts];
    __shared__ int warp_copies[kExperts / 32];
    __shared__ int header[3];
    const int e = static_cast<int>(threadIdx.x);
    count[e]    = 0;
    host[e]     = 0;
    __syncthreads();
    if (a.every) { count[e] = 1; }
    for (int i = e; i < a.routes; i += kPlanThreads) {
        const std::int32_t id = a.ids[i];
        if (id >= 0 && id < kExperts) { atomicAdd(&count[id], 1U); }
    }
    __syncthreads();
    if (a.host_share) {
        // Bitonic sort of the keys (distinct: the low bits are the id).
        key[e] = (count[e] << 9) | static_cast<std::uint32_t>(e);
        __syncthreads();
        for (int size = 2; size <= kExperts; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const int partner = e ^ stride;
                if (partner > e) {
                    const bool ascending  = (e & size) == 0;
                    const std::uint32_t x = key[e];
                    const std::uint32_t y = key[partner];
                    if ((x > y) == ascending) {
                        key[e]       = y;
                        key[partner] = x;
                    }
                }
                __syncthreads();
            }
        }
        if (e == 0) {
            // Per partition, the routed experts and their routes not (yet) taken by the host.
            int left[2] = {0, 0}, left_routes[2] = {0, 0};
            for (int x = 0; x < kExperts; ++x) {
                if (count[x] > 0) {
                    ++left[x % a.partitions];
                    left_routes[x % a.partitions] += static_cast<int>(count[x]);
                }
            }
            float spent = 0.0F;
            int taken = 0, routes = 0;
            for (int i = 0; i < kExperts; ++i) {
                const std::uint32_t c = key[i] >> 9;
                if (c == 0) { continue; }
                const int x = static_cast<int>(key[i] & 511U);
                const int p = x % a.partitions;
                const float cost =
                    __fadd_rn(a.host_expert, __fmul_rn(a.host_token, static_cast<float>(c)));
                --left[p];
                left_routes[p] -= static_cast<int>(c);
                float device = 0.0F;
                for (int q = 0; q < a.partitions; ++q) {
                    const float t =
                        __fadd_rn(__fmul_rn(a.link, static_cast<float>(left[q])),
                                  __fmul_rn(a.device_route, static_cast<float>(left_routes[q])));
                    device = t > device ? t : device;
                }
                if (__fadd_rn(spent, cost) > device) { break; }
                spent   = __fadd_rn(spent, cost);
                host[x] = 1;
                ++taken;
                routes += static_cast<int>(c);
            }
            header[0] = taken;
            header[1] = routes;
        }
    } else if (e == 0) {
        header[0] = 0;
        header[1] = 0;
    }
    __syncthreads();
    const bool routed = count[e] > 0;
    const bool mine   = e % a.partitions == a.partition;
    const bool device = routed && host[e] == 0;
    const int resident_slot =
        a.resident != nullptr && device && mine ? static_cast<int>(a.resident[e]) : -1;
    const bool copy = device && mine && resident_slot < 0;
    // The copy rank of e: copies below e (ascending ids).
    const unsigned ballot = __ballot_sync(0xffffffffU, copy);
    const int lane        = e & 31;
    const int warp        = e >> 5;
    if (lane == 0) { warp_copies[warp] = __popc(ballot); }
    const unsigned routed_ballot = __ballot_sync(0xffffffffU, routed);
    __syncthreads();
    int before = __popc(ballot & ((1U << lane) - 1U));
    for (int w = 0; w < warp; ++w) { before += warp_copies[w]; }
    if (e == 0) {
        int copies = 0;
        for (int w = 0; w < kExperts / 32; ++w) { copies += warp_copies[w]; }
        header[2] = copies;
    }
    __syncthreads();
    const int n       = header[2];
    const int group   = copy ? before * a.groups / n : 0;
    std::int32_t slot = -1;
    if (device && mine) { slot = copy ? (group == 0 ? a.ring_first + before : -1) : resident_slot; }
    a.table[e] = slot;
    for (int g = 1; g < a.groups; ++g) {
        a.group_tables[(g - 1) * kExperts + e] = copy && group == g ? a.ring_first + before : -1;
    }
    if (a.host_table != nullptr) { a.host_table[e] = host[e] != 0 ? -1 : 0; }
    if (copy) { a.out[kRelu2StreamHeader + before] = e; }
    if (e < kRelu2StreamMaxGroups) {
        a.out[kRelu2StreamGroupEnds + e] =
            e < a.groups ? ((e + 1) * n + a.groups - 1) / a.groups : n;
    }
    __syncthreads();
    if (lane == 0) { warp_copies[warp] = __popc(routed_ballot); }
    __syncthreads();
    if (e == 0) {
        int routed_experts = 0;
        for (int w = 0; w < kExperts / 32; ++w) { routed_experts += warp_copies[w]; }
        a.out[kRelu2StreamCopies]      = header[2];
        a.out[kRelu2StreamHostExperts] = header[0];
        a.out[kRelu2StreamRouted]      = routed_experts;
        a.out[kRelu2StreamHostRoutes]  = header[1];
    }
}

__global__ void stream_merge_kernel(float4* __restrict__ y, const float4* __restrict__ x, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) { return; }
    float4 a       = y[i];
    const float4 b = x[i];
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
    y[i] = a;
}

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

} // namespace

void moe_relu2_stream_plan(const Tensor& ids, const std::int32_t* resident,
                           const Relu2StreamPlan& plan, std::int32_t* slot_table,
                           std::int32_t* group_tables, std::int32_t* host_table,
                           std::int32_t* plan_out, cudaStream_t stream) {
    constexpr const char* kOp = "moe_relu2_stream_plan";
    const bool every          = plan.every_expert;
    require(every || (ids.dtype == DType::I32 && ids.data != nullptr && ids.is_contiguous() &&
                      ids.ne[2] == 1 && ids.ne[3] == 1 && ids.ne[0] >= 1 && ids.ne[1] >= 1),
            kOp, "ids must be a contiguous I32 [K,T]");
    require(!every || !plan.host_share, kOp, "a plan of every expert takes no host share");
    const std::int64_t routes = every ? 0 : ids.ne[0] * ids.ne[1];
    require(routes < (std::int64_t{1} << 22), kOp, "K * T must be below 2^22");
    require(plan.partitions >= 1 && plan.partitions <= 2 && plan.partition >= 0 &&
                plan.partition < plan.partitions,
            kOp, "partitions must be 1 or 2 and partition one of them");
    require(plan.ring_first >= 0 &&
                plan.ring_slots >= (kExperts + plan.partitions - 1) / plan.partitions,
            kOp, "the ring must hold the partition's experts");
    require(plan.cost.host_expert >= 0.0F && plan.cost.host_token >= 0.0F &&
                plan.cost.link >= 0.0F && plan.cost.device_route >= 0.0F,
            kOp, "costs must be non-negative");
    require(plan.groups >= 1 && plan.groups <= kRelu2StreamMaxGroups &&
                (plan.groups == 1 || group_tables != nullptr),
            kOp, "groups must be in [1, kRelu2StreamMaxGroups], with group_tables above one");
    require(
        slot_table != nullptr && plan_out != nullptr && slot_table != plan_out &&
            host_table != slot_table && host_table != plan_out &&
            (group_tables == nullptr || (group_tables != slot_table && group_tables != host_table &&
                                         group_tables != plan_out)),
        kOp, "slot_table and plan_out are required and the outputs distinct");
    PlanArgs a{};
    a.ids          = every ? nullptr : static_cast<const std::int32_t*>(ids.data);
    a.routes       = static_cast<int>(routes);
    a.every        = every;
    a.resident     = resident;
    a.partitions   = plan.partitions;
    a.partition    = plan.partition;
    a.ring_first   = plan.ring_first;
    a.host_share   = plan.host_share;
    a.groups       = plan.groups;
    a.group_tables = group_tables;
    a.host_expert  = plan.cost.host_expert;
    a.host_token   = plan.cost.host_token;
    a.link         = plan.cost.link;
    a.device_route = plan.cost.device_route;
    a.table        = slot_table;
    a.host_table   = host_table;
    a.out          = plan_out;
    stream_plan_kernel<<<1, kPlanThreads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void moe_relu2_stream_merge(Tensor& partial, const Tensor& part, cudaStream_t stream) {
    constexpr const char* kOp = "moe_relu2_stream_merge";
    require(partial.dtype == DType::FP32 && part.dtype == DType::FP32 && partial.data != nullptr &&
                part.data != nullptr && partial.data != part.data && partial.is_contiguous() &&
                part.is_contiguous() && partial.numel() == part.numel() &&
                partial.numel() % 4 == 0 && aligned16(partial.data) && aligned16(part.data),
            kOp, "partial and part must be distinct contiguous FP32 tensors of one size");
    const auto vectors = static_cast<int>(partial.numel() / 4);
    if (vectors == 0) { return; }
    constexpr int kThreads = 256;
    stream_merge_kernel<<<(vectors + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<float4*>(partial.data), static_cast<const float4*>(part.data), vectors);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
