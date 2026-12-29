// Implements: moe_bank_copy_routed (include/ninfer/ops/moe_bank.h)
// One kernel. Every block marks the experts of the bank that the ids name, then copies bands of 8
// KiB of them, every gridDim.x-th: 128 threads load 4 x 16 bytes each, so a warp's load covers 512
// contiguous bytes, and issue the next band's loads when these have arrived. The link is the only
// limit: the grid is as many blocks as keep it busy.
// Streaming loads and stores: neither the bank nor the copies should push other data out of L2.
#include "ops/moe_bank/launch.h"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <cstdint>

namespace ninfer::ops::detail {
namespace {

constexpr int kThreads   = 128;
constexpr int kLoads     = 4;                 // 16-byte loads in flight per thread
constexpr int kBandUnits = kThreads * kLoads; // 16-byte units
constexpr int kBlocks    = 24;
constexpr int kMaskWords = kMoeBankCopyMaxExperts / 32;
static_assert(kMaskWords <= kThreads);

// One plane of the experts' rows: expert b's bytes are units [b * units, (b + 1) * units).
struct Plane {
    const uint4* from = nullptr;
    uint4* to         = nullptr;
    int units         = 0;
    int bands         = 0;
};

struct Divisors {
    const float* from = nullptr;
    float* to         = nullptr;
    int count         = 0; // per expert
};

struct Copy {
    Plane planes[4];      // codes and scales of gate_up, then of down
    Divisors divisors[2]; // gate_up, down
    int bands        = 0; // per expert
    int first_expert = 0;
    int experts      = 0;
};

// Position of the n-th set bit of `mask`.
__device__ __forceinline__ int nth_bit(const std::uint32_t* mask, int n) {
    int word = 0;
    for (; n >= __popc(mask[word]); ++word) { n -= __popc(mask[word]); }
    std::uint32_t bits = mask[word];
    for (; n > 0; --n) { bits &= bits - 1U; }
    return 32 * word + __ffs(static_cast<int>(bits)) - 1;
}

__global__ void __launch_bounds__(kThreads)
    moe_bank_copy_routed_kernel(const std::int32_t* __restrict__ ids, int count, const Copy copy) {
    __shared__ std::uint32_t routed[kMaskWords]; // bit b: expert b of the bank
    const int t     = static_cast<int>(threadIdx.x);
    const int words = (copy.experts + 31) / 32;
    if (t < words) { routed[t] = 0U; }
    __syncthreads();
    for (int i = t; i < count; i += kThreads) {
        const int id = ids[i], b = id - copy.first_expert;
        if (id >= 0 && b >= 0 && b < copy.experts) { atomicOr(&routed[b / 32], 1U << (b % 32)); }
    }
    __syncthreads();
    int experts = 0;
    for (int w = 0; w < words; ++w) { experts += __popc(routed[w]); }
    const int bands = experts * copy.bands;
    int held = -1, b = 0; // the last band's expert: the held-th of the routed ones, b of the bank
    for (int band = static_cast<int>(blockIdx.x); band < bands;
         band += static_cast<int>(gridDim.x)) {
        if (band / copy.bands != held) {
            held = band / copy.bands;
            b    = nth_bit(routed, held);
        }
        int at = band - held * copy.bands;
        if (at == 0) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const Divisors& d = copy.divisors[m];
                if (t < d.count) { d.to[b * d.count + t] = d.from[b * d.count + t]; }
            }
        }
        int p = 0;
        for (; at >= copy.planes[p].bands; ++p) { at -= copy.planes[p].bands; }
        const Plane& plane       = copy.planes[p];
        const int units          = min(plane.units - at * kBandUnits, kBandUnits);
        const std::int64_t first = static_cast<std::int64_t>(b) * plane.units + at * kBandUnits;
        uint4 v[kLoads];
#pragma unroll
        for (int u = 0; u < kLoads; ++u) {
            const int unit = u * kThreads + t;
            if (unit < units) { v[u] = __ldcs(plane.from + first + unit); }
        }
#pragma unroll
        for (int u = 0; u < kLoads; ++u) {
            const int unit = u * kThreads + t;
            if (unit < units) { __stcs(plane.to + first + unit, v[u]); }
        }
    }
}

} // namespace

void moe_bank_copy_routed_launch(const Tensor& ids, const MoeBankPlane (&from)[2],
                                 const MoeBankPlane (&to)[2], const MoeBankShape& shape,
                                 cudaStream_t stream) {
    Copy copy;
    copy.first_expert = shape.first_expert;
    copy.experts      = shape.experts;
    for (int m = 0; m < 2; ++m) {
        // Whole blocks of 128 rows: an expert's scale bytes are contiguous, like its codes.
        const std::int64_t rows    = m == 0 ? 2 * shape.intermediate : shape.hidden;
        const std::int64_t bytes[] = {from[m].columns / 2, from[m].columns / 16}; // per row
        for (int q = 0; q < 2; ++q) {
            const auto start = [&](const MoeBankPlane& plane) {
                return plane.data + (q == 0 ? 0 : plane.scale_offset) + plane.row_begin * bytes[q];
            };
            Plane& plane = copy.planes[2 * m + q];
            plane.from   = reinterpret_cast<const uint4*>(start(from[m]));
            plane.to     = reinterpret_cast<uint4*>(const_cast<std::byte*>(start(to[m])));
            plane.units  = static_cast<int>(rows * bytes[q] / 16);
            plane.bands  = (plane.units + kBandUnits - 1) / kBandUnits;
            copy.bands += plane.bands;
        }
        const auto words = [&](const MoeBankPlane& plane) {
            return reinterpret_cast<const float*>(plane.data + plane.divisor_offset) +
                   plane.row_begin / plane.rows_per_divisor;
        };
        copy.divisors[m] = {words(from[m]), const_cast<float*>(words(to[m])),
                            static_cast<int>(rows / from[m].rows_per_divisor)};
    }
    CUDA_CHECK(pdl::launch_ordered(
        {dim3(kBlocks), dim3(kThreads), 0, stream}, moe_bank_copy_routed_kernel,
        static_cast<const std::int32_t*>(ids.data), static_cast<int>(ids.numel()), copy));
}

} // namespace ninfer::ops::detail
