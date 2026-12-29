// ninfer::ops - copies of whole relu² experts from a neuron-major host bank into device slots by
// the SMs (moe_relu2_stream.h): the experts of a plan's group, the picks of a miss split, a host
// list.
//
// A block copies bands of 12 KiB, contiguous in the bank, 6 KiB at a time: 128 threads read
// 3 x 16 bytes each, so a warp's load covers 512 contiguous bytes. W1 is copied as it is; W2
// (neuron_major.h) becomes rows on the way. A band of it is 32 neurons (codes) or 16 neuron groups
// (scales) of all 768 outputs, that is 16 bytes of each of the plane's 768 rows: the block
// exchanges it through shared memory and transposes it in registers.
#include "ninfer/ops/moe_relu2_stream.h"
#include "ops/moe_relu2/neuron_major.h"

#include "core/device.h" // CUDA_CHECK
#include "core/pdl.cuh"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr int kThreads      = 128;
constexpr int kLoads        = 3;   // 16-byte loads in flight per thread
constexpr int kBandUnits    = 768; // 16-byte units
constexpr int kReads        = kBandUnits / (kThreads * kLoads); // of kLoads per thread and band
constexpr int kBandBytes    = kBandUnits * 16;
constexpr int kCodeBands    = static_cast<int>(kMoeM5Nano.up_code_bytes() / kBandBytes);
constexpr int kScaleBands   = static_cast<int>(kMoeM5Nano.up_scale_bytes() / kBandBytes);
constexpr int kMatrixBands  = kCodeBands + kScaleBands;
constexpr int kExpertBands  = 2 * kMatrixBands;
constexpr int kTurnRows     = 8; // rows a thread transposes
constexpr int kTurnThreads  = neuron_major::kOutputs / kTurnRows;
constexpr int kNeuronWords  = static_cast<int>(neuron_major::kNeuronBytes / 4);
constexpr int kGroupWords32 = static_cast<int>(neuron_major::kGroupWords / 4);

static_assert(kReads * kThreads * kLoads == kBandUnits);
static_assert(kMoeM5Nano.up_code_bytes() == kCodeBands * std::int64_t{kBandBytes} &&
              kMoeM5Nano.up_scale_bytes() == kScaleBands * std::int64_t{kBandBytes} &&
              kMoeM5Nano.down_code_bytes() == kMoeM5Nano.up_code_bytes() &&
              kMoeM5Nano.down_scale_bytes() == kMoeM5Nano.up_scale_bytes());
static_assert(neuron_major::kOutputs == kMoeM5Nano.hidden &&
              neuron_major::kNeurons == kMoeM5Nano.intermediate &&
              kBandBytes == 32 * neuron_major::kNeuronBytes &&
              kBandBytes == 16 * neuron_major::kGroupWords && kTurnThreads <= kThreads);

// The experts to copy: listed in the launch parameters, or by their ids in device memory (read at
// execution) in a bank and a pool.
struct HostList {
    int count;
    const uint4* bank[kRelu2CopyMaxExperts][4];
    uint4* slot[kRelu2CopyMaxExperts][4];

    using Expert = int; // position in the list

    __device__ __forceinline__ int first() const { return 0; }

    __device__ __forceinline__ int size(int) const { return count; }

    __device__ __forceinline__ Expert expert(int, int i) const { return i; }

    __device__ __forceinline__ const uint4* source(Expert e, int q) const { return bank[e][q]; }

    __device__ __forceinline__ uint4* target(Expert e, int q) const { return slot[e][q]; }
};

struct DeviceList {
    const std::int32_t* experts;
    const std::int32_t* begin; // null: 0
    const std::int32_t* end;
    int slot_first; // slot of the list's first expert
    const uint4* bank[4];
    uint4* pool[4];
    std::int64_t bank_stride[4]; // 16-byte units
    std::int64_t pool_stride[4];

    struct Expert {
        std::int32_t id, slot;
    };

    __device__ __forceinline__ int first() const { return begin == nullptr ? 0 : *begin; }

    __device__ __forceinline__ int size(int first) const { return *end - first; }

    __device__ __forceinline__ Expert expert(int first, int i) const {
        return {experts[first + i], slot_first + first + i};
    }

    __device__ __forceinline__ const uint4* source(Expert e, int q) const {
        return bank[q] + e.id * bank_stride[q];
    }

    __device__ __forceinline__ uint4* target(Expert e, int q) const {
        return pool[q] + e.slot * pool_stride[q];
    }
};

// The bytes of four words as four words: y[i] holds byte i of a, b, c, d.
__device__ __forceinline__ void transpose_bytes(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                                                std::uint32_t d, std::uint32_t (&y)[4]) {
    const std::uint32_t ab_low  = __byte_perm(a, b, 0x5140);
    const std::uint32_t ab_high = __byte_perm(a, b, 0x7362);
    const std::uint32_t cd_low  = __byte_perm(c, d, 0x5140);
    const std::uint32_t cd_high = __byte_perm(c, d, 0x7362);
    y[0]                        = __byte_perm(ab_low, cd_low, 0x5410);
    y[1]                        = __byte_perm(ab_low, cd_low, 0x7632);
    y[2]                        = __byte_perm(ab_high, cd_high, 0x5410);
    y[3]                        = __byte_perm(ab_high, cd_high, 0x7632);
}

// Rows 8k .. 8k + 7 of a neuron-major band of codes: row[r][w] holds the nibbles of neurons
// 8w .. 8w + 7 of the band at output 8k + r.
__device__ __forceinline__ void code_rows(const std::uint32_t* band, int k,
                                          std::uint32_t (&row)[kTurnRows][4]) {
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        std::uint32_t even[4], odd[4]; // a byte: one output of two neurons
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const std::uint32_t x = band[(8 * w + 2 * p) * kNeuronWords + k];
            const std::uint32_t y = band[(8 * w + 2 * p + 1) * kNeuronWords + k];
            even[p]               = (x & 0x0F0F0F0FU) | ((y << 4) & 0xF0F0F0F0U);
            odd[p]                = ((x >> 4) & 0x0F0F0F0FU) | (y & 0xF0F0F0F0U);
        }
        std::uint32_t e[4], o[4];
        transpose_bytes(even[0], even[1], even[2], even[3], e);
        transpose_bytes(odd[0], odd[1], odd[2], odd[3], o);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            row[2 * i][w]     = e[i];
            row[2 * i + 1][w] = o[i];
        }
    }
}

// Rows 8k .. 8k + 7 of a neuron-major band of scales: row[r][w] holds the words of groups
// 4w .. 4w + 3 of the band at output 8k + r. The words of outputs 8k .. 8k + 3 are together, those
// of 8k + 4 .. 8k + 7 sixteen words later (neuron_major::scale_word).
__device__ __forceinline__ void scale_rows(const std::uint32_t* band, int k,
                                           std::uint32_t (&row)[kTurnRows][4]) {
    static_assert(neuron_major::scale_word(4) == neuron_major::scale_word(0) + 16 &&
                  neuron_major::scale_word(3) == neuron_major::scale_word(0) + 3);
    const std::uint32_t* const word = band + neuron_major::scale_word(kTurnRows * k) / 4;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const std::uint32_t* const g = word + 4 * w * kGroupWords32;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            std::uint32_t y[4];
            transpose_bytes(g[4 * half], g[kGroupWords32 + 4 * half],
                            g[2 * kGroupWords32 + 4 * half], g[3 * kGroupWords32 + 4 * half], y);
#pragma unroll
            for (int i = 0; i < 4; ++i) { row[4 * half + i][w] = y[i]; }
        }
    }
}

// One band of the experts to copy.
struct Band {
    const uint4* from; // its first unit in the bank
    uint4* to;         // W1: its first unit in the slot; W2: its unit of row 0
    bool down;         // W2
    bool scales;
};

// Copies every band of the listed experts; the grid strides over them. A thread always has its
// kLoads loads in flight and no more: once they have arrived it issues the next ones, those of the
// block's following band before this one is transposed, so the reads never pause and a block never
// has more than kThreads * kLoads * 16 bytes of them on the link.
// Streaming loads and stores: neither the bank nor the slots just written belong in L2.
template <class List>
__global__ void __launch_bounds__(kThreads) bank_copy_kernel(const List list) {
    __shared__ uint4 exchange[kBandUnits];
    const int t     = static_cast<int>(threadIdx.x);
    const int step  = static_cast<int>(gridDim.x);
    const int first = list.first();
    const int bands = list.size(first) * kExpertBands;
    int held        = -1; // the expert of the last band
    typename List::Expert expert{};
    const auto locate = [&](int b) {
        if (b / kExpertBands != held) {
            held   = b / kExpertBands;
            expert = list.expert(first, held);
        }
        int at          = b - held * kExpertBands;
        const bool down = at >= kMatrixBands;
        at -= down ? kMatrixBands : 0;
        const bool scales = at >= kCodeBands;
        at -= scales ? kCodeBands : 0;
        const int q = (down ? 2 : 0) + (scales ? 1 : 0);
        return Band{list.source(expert, q) + at * kBandUnits,
                    list.target(expert, q) + (down ? at : at * kBandUnits), down, scales};
    };
    uint4 v[kLoads];
    const auto load = [&](const Band& band, int read) {
#pragma unroll
        for (int u = 0; u < kLoads; ++u) {
            v[u] = __ldcs(band.from + (read * kLoads + u) * kThreads + t);
        }
    };
    int b = static_cast<int>(blockIdx.x);
    if (b >= bands) { return; }
    Band band = locate(b);
    load(band, 0);
    for (bool more = true; more; b += step) {
#pragma unroll
        for (int read = 0; read < kReads; ++read) {
            if (read > 0) { load(band, read); }
#pragma unroll
            for (int u = 0; u < kLoads; ++u) {
                const int unit = (read * kLoads + u) * kThreads + t;
                if (band.down) {
                    exchange[unit] = v[u];
                } else {
                    __stcs(band.to + unit, v[u]);
                }
            }
        }
        const Band current = band;
        more               = b + step < bands;
        if (more) {
            band = locate(b + step);
            load(band, 0);
        }
        if (!current.down) { continue; }
        __syncthreads();
        if (t < kTurnThreads) {
            const auto* const words = reinterpret_cast<const std::uint32_t*>(exchange);
            std::uint32_t row[kTurnRows][4];
            if (current.scales) {
                scale_rows(words, t, row);
            } else {
                code_rows(words, t, row);
            }
            // 16-byte units from one row to the next.
            const int stride =
                static_cast<int>(kMoeM5Nano.intermediate) / (current.scales ? 512 : 32);
#pragma unroll
            for (int r = 0; r < kTurnRows; ++r) {
                __stcs(current.to + (kTurnRows * t + r) * stride,
                       make_uint4(row[r][0], row[r][1], row[r][2], row[r][3]));
            }
        }
        __syncthreads();
    }
}

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool aligned16(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

// `list`'s planes from a bank and the pool that receives its experts.
void set_planes(DeviceList& list, const Relu2SlotPool& bank, const Relu2SlotPool& pool,
                const char* op) {
    const MoeSlotPlane* from[4] = {&bank.up_codes, &bank.up_scales, &bank.down_codes,
                                   &bank.down_scales};
    const MoeSlotPlane* to[4]   = {&pool.up_codes, &pool.up_scales, &pool.down_codes,
                                   &pool.down_scales};
    const std::int64_t bytes[4] = {kMoeM5Nano.up_code_bytes(), kMoeM5Nano.up_scale_bytes(),
                                   kMoeM5Nano.down_code_bytes(), kMoeM5Nano.down_scale_bytes()};
    require(bank.down_layout == Relu2DownLayout::NeuronMajor &&
                pool.down_layout == Relu2DownLayout::RowMajor,
            op, "copies from a neuron-major bank into slots by rows");
    for (int q = 0; q < 4; ++q) {
        require(from[q]->base != nullptr && to[q]->base != nullptr && aligned16(from[q]->base) &&
                    aligned16(to[q]->base) && from[q]->stride % 16 == 0 &&
                    to[q]->stride % 16 == 0 && from[q]->stride >= bytes[q] &&
                    to[q]->stride >= bytes[q],
                op, "plane bases and strides must be 16-byte aligned and hold an expert");
        list.bank[q]        = static_cast<const uint4*>(from[q]->base);
        list.pool[q]        = static_cast<uint4*>(const_cast<void*>(to[q]->base));
        list.bank_stride[q] = from[q]->stride / 16;
        list.pool_stride[q] = to[q]->stride / 16;
    }
}

template <class List>
void launch(const List& list, std::int32_t blocks, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_ordered({dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, stream},
                                   bank_copy_kernel<List>, list));
}

} // namespace

void moe_relu2_stream_copy(const std::int32_t* plan_out, const Relu2SlotPool& bank,
                           const Relu2SlotPool& pool, std::int32_t ring_first, std::int32_t group,
                           std::int32_t blocks, cudaStream_t stream) {
    constexpr const char* kOp = "moe_relu2_stream_copy";
    require(plan_out != nullptr && blocks >= 1 && blocks <= 1024 && ring_first >= 0 && group >= 0 &&
                group < kRelu2StreamMaxGroups,
            kOp, "plan_out, a group, 1 <= blocks <= 1024 and ring_first >= 0 are required");
    require(pool.slots >= ring_first + 1, kOp, "the ring must start inside the pool");
    const std::int32_t* const ends = plan_out + kRelu2StreamGroupEnds;
    DeviceList list{};
    list.experts    = plan_out + kRelu2StreamHeader;
    list.begin      = group == 0 ? nullptr : ends + group - 1;
    list.end        = ends + group;
    list.slot_first = ring_first;
    set_planes(list, bank, pool, kOp);
    launch(list, blocks, stream);
}

void moe_relu2_pick_copy(const std::int32_t* picks, const std::int32_t* count,
                         const Relu2SlotPool& bank, const Relu2SlotPool& pool, std::int32_t blocks,
                         cudaStream_t stream) {
    constexpr const char* kOp = "moe_relu2_pick_copy";
    require(picks != nullptr && count != nullptr && blocks >= 1 && blocks <= 1024, kOp,
            "picks, their count and 1 <= blocks <= 1024 are required");
    DeviceList list{};
    list.experts = picks;
    list.end     = count;
    set_planes(list, bank, pool, kOp);
    launch(list, blocks, stream);
}

void moe_relu2_expert_copy(std::span<const Relu2ExpertCopy> experts, std::int32_t blocks,
                           cudaStream_t stream) {
    constexpr const char* kOp = "moe_relu2_expert_copy";
    require(experts.size() <= static_cast<std::size_t>(kRelu2CopyMaxExperts) && blocks >= 1 &&
                blocks <= 1024,
            kOp, "at most kRelu2CopyMaxExperts experts and 1 <= blocks <= 1024");
    if (experts.empty()) { return; }
    HostList list{};
    list.count = static_cast<int>(experts.size());
    for (std::size_t i = 0; i < experts.size(); ++i) {
        for (std::size_t q = 0; q < 4; ++q) {
            const void* const from = experts[i].bank[q];
            void* const to         = experts[i].slot[q];
            require(from != nullptr && to != nullptr && aligned16(from) && aligned16(to), kOp,
                    "planes must be 16-byte aligned");
            list.bank[i][q] = static_cast<const uint4*>(from);
            list.slot[i][q] = static_cast<uint4*>(to);
        }
    }
    launch(list, blocks, stream);
}

} // namespace ninfer::ops
