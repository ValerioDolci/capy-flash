// ninfer::ops - split BF16 planes of a BF16 matrix (split_bf16.h).
#include "ninfer/ops/split_bf16.h"

#include "core/device.h"
#include "ops/common/split_bf16.cuh"
#include "ops/common/validate.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

constexpr int kThreads                = 256;
constexpr int kWarps                  = kThreads / kWarpSize;
constexpr int kCodes                  = 15;  // exponent fields of a row's window
constexpr int kLargestField           = 253; // the inverse of a row's scale stays a normal number
constexpr int kNoField                = 127; // scale 1 for a row without a field in 1..253
constexpr std::size_t kPlaneAlignment = 256;

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

__device__ __forceinline__ int field_of(unsigned word) {
    return static_cast<int>(word >> 7 & 255U);
}

// One row a block: the largest exponent field and the number of listed words.
__global__ void __launch_bounds__(kThreads)
    measure_kernel(const std::uint16_t* __restrict__ weight, int n, int k,
                   SplitBf16Row* __restrict__ rows) {
    __shared__ int parts[kWarps];
    const int lane = threadIdx.x % kWarpSize, warp = threadIdx.x / kWarpSize;
    for (int v = blockIdx.x; v < n; v += gridDim.x) {
        const std::uint16_t* row = weight + static_cast<std::size_t>(v) * k;
        int top                  = 0;
        for (int i = threadIdx.x; i < k; i += kThreads) {
            const int field = field_of(row[i]);
            if (field <= kLargestField) { top = max(top, field); }
        }
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            top = max(top, __shfl_xor_sync(kFullWarpMask, top, offset));
        }
        if (lane == 0) { parts[warp] = top; }
        __syncthreads();
        for (int i = 0; i < kWarps; ++i) { top = max(top, parts[i]); }
        if (top == 0) { top = kNoField; }
        int listed = 0;
        for (int i = threadIdx.x; i < k; i += kThreads) {
            const int field = field_of(row[i]);
            listed += row[i] != 0 && (field == 0 || field <= top - kCodes || field > top);
        }
        listed = warp_sum(listed);
        __syncthreads();
        if (lane == 0) { parts[warp] = listed; }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int i = 1; i < kWarps; ++i) { listed += parts[i]; }
            rows[v] = {__uint_as_float(static_cast<unsigned>(top) << 23),
                       static_cast<std::uint32_t>(listed)};
        }
        __syncthreads();
    }
}

// One row a block, staged as two bytes a position: the high plane's and the half byte.
__global__ void __launch_bounds__(kThreads)
    pack_kernel(const std::uint16_t* __restrict__ weight, int n, int k,
                const SplitBf16Row* __restrict__ rows, std::uint8_t* __restrict__ high,
                std::uint32_t* __restrict__ low, SplitBf16Row* __restrict__ rows_out,
                std::uint32_t* __restrict__ exceptions) {
    __shared__ std::uint8_t highs[kSplitBf16MaxK];
    __shared__ std::uint8_t lows[kSplitBf16MaxK];
    constexpr std::uint8_t kListed = 0xFF; // in lows, until the row's list is written
    for (int v = blockIdx.x; v < n; v += gridDim.x) {
        const std::uint16_t* row  = weight + static_cast<std::size_t>(v) * k;
        const SplitBf16Row record = rows[v];
        const int top             = static_cast<int>(__float_as_uint(record.scale) >> 23);
        for (int p = threadIdx.x; p < k; p += kThreads) {
            const unsigned word = row[split_bf16::weight_index(p, k)];
            const int field     = field_of(word);
            if (field > 0 && field > top - kCodes && field <= top) {
                highs[p] = (word >> 8 & 0x80U) |
                           static_cast<unsigned>(field - (top - kCodes)) << 3 | (word >> 4 & 7U);
                lows[p] = word & 15U;
            } else {
                highs[p] = 0;
                lows[p]  = word == 0U ? 0 : kListed;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            rows_out[v]       = record;
            std::uint32_t* to = exceptions + record.exceptions;
            unsigned rank     = 0;
            for (int p = 0; p < k; ++p) {
                if (lows[p] != kListed) { continue; }
                to[rank] = static_cast<unsigned>(p) << 16 | row[split_bf16::weight_index(p, k)];
                const unsigned rest = 1U + rank % split_bf16::kListStride;
                highs[p]            = (rest >> 7) << 7 | (rest >> 4 & 7U);
                lows[p]             = rest & 15U;
                ++rank;
            }
        }
        __syncthreads();
        for (int p = threadIdx.x; p < k; p += kThreads) {
            high[static_cast<std::size_t>(v) * k + p] = highs[p];
        }
        for (int i = threadIdx.x; i < k / 8; i += kThreads) {
            unsigned word = 0;
            for (int j = 0; j < 8; ++j) {
                word |= static_cast<unsigned>(lows[8 * i + j]) << split_bf16::low_shift(j);
            }
            low[static_cast<std::size_t>(v) * (k / 8) + i] = word;
        }
        __syncthreads();
    }
}

// The words of N weights of a lane, in increasing weight index: eight a uint4.
template <int N>
__device__ void unpack_lane(const split_bf16::LaneBytes<N>& bytes, const SplitBf16Row& record,
                            const std::uint32_t* list, int position, uint4* out) {
    float weights[N];
    unsigned words[N];
    split_bf16::decode(bytes, weights);
    for (int j = 0; j < N; ++j) { words[j] = __float_as_uint(weights[j] * record.scale) >> 16; }
    if (split_bf16::has_escapes(bytes)) {
        split_bf16::for_escapes(bytes, list, position,
                                [&](int j, unsigned word) { words[j] = word; });
    }
    for (int f = 0; f < N / 8; ++f) {
        const unsigned* w = words + 8 * f;
        out[32 * f] = {w[0] | w[1] << 16, w[2] | w[3] << 16, w[4] | w[5] << 16, w[6] | w[7] << 16};
    }
}

// One row a warp.
__global__ void __launch_bounds__(kThreads)
    unpack_kernel(SplitBf16 weight, uint4* __restrict__ out) {
    const int lane = threadIdx.x % kWarpSize;
    const int k    = weight.k;
    for (int v = blockIdx.x * kWarps + threadIdx.x / kWarpSize; v < weight.n;
         v += gridDim.x * kWarps) {
        const split_bf16::LanePointers at = split_bf16::lane_pointers(weight, v, lane);
        const SplitBf16Row record         = weight.rows[v];
        const std::uint32_t* list         = weight.exceptions + record.exceptions;
        uint4* to                         = out + static_cast<std::size_t>(v) * (k / 8) + lane;
        int step                          = 0;
        for (; step + split_bf16::kStep <= k; step += split_bf16::kStep) {
            split_bf16::LaneBytes<16> bytes;
            split_bf16::load_lane(at.high + step, at.low + step / 2, bytes);
            unpack_lane(bytes, record, list, step + 16 * lane, to + step / 8);
        }
        if (step < k) {
            split_bf16::LaneBytes<8> bytes;
            split_bf16::load_lane(at.high + step - 8 * lane, at.low + step / 2 - 4 * lane, bytes);
            unpack_lane(bytes, record, list, step + 8 * lane, to + step / 8);
        }
    }
}

std::size_t aligned(std::size_t bytes) {
    return (bytes + kPlaneAlignment - 1) / kPlaneAlignment * kPlaneAlignment;
}

const std::uint16_t* checked_words(const Weight& weight, const char* op) {
    const void* words    = weight.qdata != nullptr ? weight.qdata : weight.payload;
    const std::int64_t n = weight.n, k = weight.k;
    require(weight.qtype == QType::BF16 && words != nullptr && n > 0 && k > 0 &&
                weight.payload_bytes == static_cast<std::uint64_t>(2 * n * k),
            op, "weight must be a contiguous BF16 [N,K] payload");
    require(k % 256 == 0 && k <= kSplitBf16MaxK, op, "K must be a multiple of 256 up to 8192");
    return static_cast<const std::uint16_t*>(words);
}

} // namespace

std::size_t split_bf16_bytes(std::int64_t n, std::int64_t k, std::int64_t exceptions) {
    require(n > 0 && k > 0 && k % 256 == 0 && exceptions >= 0, "split_bf16_bytes",
            "n and k must be positive, k a multiple of 256");
    const auto weights = static_cast<std::size_t>(n) * static_cast<std::size_t>(k);
    return aligned(weights) + aligned(weights / 2) +
           aligned(static_cast<std::size_t>(n) * sizeof(SplitBf16Row)) +
           aligned(static_cast<std::size_t>(1 + exceptions) * sizeof(std::uint32_t));
}

std::int64_t split_bf16_measure(const Weight& weight, SplitBf16Row* rows) {
    constexpr const char* op = "split_bf16_measure";
    const auto* words        = checked_words(weight, op);
    require(detail::aligned_to(rows, alignof(SplitBf16Row)), op, "rows must be a device array [N]");
    measure_kernel<<<std::min(weight.n, 1024), kThreads, 0, nullptr>>>(words, weight.n, weight.k,
                                                                       rows);
    CUDA_CHECK(cudaGetLastError());
    // The kernel leaves each row's own count; the list wants the counts before it.
    std::vector<SplitBf16Row> host(static_cast<std::size_t>(weight.n));
    const std::size_t bytes = host.size() * sizeof(SplitBf16Row);
    CUDA_CHECK(cudaMemcpy(host.data(), rows, bytes, cudaMemcpyDeviceToHost));
    std::int64_t total = 0;
    for (SplitBf16Row& row : host) {
        const std::int64_t before = total;
        total += row.exceptions;
        require(total <= std::numeric_limits<std::uint32_t>::max(), op, "too many exceptions");
        row.exceptions = static_cast<std::uint32_t>(before);
    }
    CUDA_CHECK(cudaMemcpy(rows, host.data(), bytes, cudaMemcpyHostToDevice));
    return total;
}

SplitBf16 split_bf16_pack(const Weight& weight, const SplitBf16Row* rows, void* storage) {
    constexpr const char* op = "split_bf16_pack";
    const auto* words        = checked_words(weight, op);
    require(rows != nullptr, op, "rows must be the array split_bf16_measure wrote");
    require(detail::aligned_to(storage, kPlaneAlignment), op, "storage must be 256-byte aligned");
    const auto weights = static_cast<std::size_t>(weight.n) * static_cast<std::size_t>(weight.k);
    auto* high         = static_cast<std::uint8_t*>(storage);
    auto* low          = high + aligned(weights);
    auto* rows_out     = reinterpret_cast<SplitBf16Row*>(low + aligned(weights / 2));
    auto* counter      = reinterpret_cast<std::uint32_t*>(
        reinterpret_cast<std::uint8_t*>(rows_out) +
        aligned(static_cast<std::size_t>(weight.n) * sizeof(SplitBf16Row)));
    auto* exceptions = counter + 1;
    CUDA_CHECK(cudaMemset(counter, 0, sizeof(*counter)));
    pack_kernel<<<std::min(weight.n, 1024), kThreads, 0, nullptr>>>(
        words, weight.n, weight.k, rows, high, reinterpret_cast<std::uint32_t*>(low), rows_out,
        exceptions);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return {high, low, rows_out, exceptions, weight.n, weight.k};
}

void split_bf16_unpack(const SplitBf16& weight, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "split_bf16_unpack";
    require(weight.high != nullptr && weight.low != nullptr && weight.rows != nullptr &&
                weight.exceptions != nullptr && weight.n > 0 && weight.k > 0 && weight.k % 256 == 0,
            op, "weight must be a packed matrix");
    require(out.dtype == DType::BF16 && detail::aligned_to(out.data, 16) && out.is_contiguous() &&
                out.ne[0] == weight.k && out.ne[1] == weight.n && out.ne[2] == 1 && out.ne[3] == 1,
            op, "out must be contiguous BF16 [K,N], 16-byte aligned");
    unpack_kernel<<<std::min((weight.n + kWarps - 1) / kWarps, 1024), kThreads, 0, stream>>>(
        weight, static_cast<uint4*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
