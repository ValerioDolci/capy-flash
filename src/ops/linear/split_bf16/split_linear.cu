// ops::linear over split BF16 planes (split_linear.h).
#include "ops/linear/split_bf16/split_linear.h"

#include "core/device.h"
#include "ops/common/pdl_launch.cuh"
#include "ops/common/split_bf16_weight.h"
#include "ops/linear/bf16/bf16_dispatch.h"
#include "ops/linear/split_bf16/split_gemv.cuh"
#include "ops/linear/split_bf16/split_mma.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::ops::detail {
namespace {

constexpr int kGemvColumns = 16;  // the BF16 routes are GEMVs up to here, tensor cores beyond
constexpr int kTileColumns = 384; // the widest call over the planes in place
// The GEMV of a tall matrix: a few blocks that loop over the rows while DRAM sets their pace, one
// row a warp for more columns.
constexpr int kLoopColumns = 4;
constexpr int kLoopBlocks  = 2; // an SM
// Rows of a slice: at most the L2 share left beside the activations, whole row tiles of the BF16
// tensor-core schedules.
constexpr int kSliceRows = 4480;

// Calls visit.template operator()<K, Sums>() for a registered shape; Sums as in split_gemv.cuh, 8
// for the matrices whose BF16 GEMV gives 8 warps to a row.
template <class Visit>
bool visit_shape(std::int32_t n, std::int32_t k, Visit&& visit) {
    if (k == 3072 && (n == 18528 || n == 9264)) {
        visit.template operator()<3072, 1>();
    } else if (n == 768 && k == 3072) {
        visit.template operator()<3072, 8>();
    } else if (n == 3072 && k == 1536) {
        visit.template operator()<1536, 8>();
    } else if (n == 3072 && k == 768) {
        visit.template operator()<768, 8>();
    } else {
        return false;
    }
    return true;
}

[[noreturn]] void unsupported(std::int32_t n, std::int32_t k) {
    throw std::invalid_argument("split BF16 linear: unsupported shape [" + std::to_string(n) + "," +
                                std::to_string(k) + "]");
}

using Gemv = void (*)(SplitBf16, const uint4*, __nv_bfloat16*);

template <int K, int Sums, int NC>
constexpr Gemv gemv_kernel() {
    if constexpr (Sums == 1 && NC <= kLoopColumns) {
        return split_gemv_loop_kernel<K, NC>;
    } else {
        return split_gemv_kernel<K, Sums, NC, false>;
    }
}

template <int K, int Sums, int... Before>
Gemv select_gemv(int columns, bool beside, std::integer_sequence<int, Before...>) {
    if constexpr (K == 3072 && Sums == 8) { // the latent MoE down, behind the router's selection
        constexpr Gemv kBeside[] = {split_gemv_kernel<K, Sums, Before + 1, true>...};
        if (beside) { return kBeside[columns - 1]; }
    }
    constexpr Gemv kKernels[] = {gemv_kernel<K, Sums, Before + 1>()...};
    return kKernels[columns - 1];
}

int multiprocessors() {
    int device = 0, count = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device));
    return count;
}

template <int K, int Sums>
void launch_gemv(const Tensor& x, const SplitBf16& weight, Tensor& out, bool beside,
                 cudaStream_t stream) {
    const int columns = x.ne[1];
    int blocks        = weight.n / kSplitGemvWarps;
    if (Sums == 1 && columns <= kLoopColumns) {
        blocks = std::min(blocks, kLoopBlocks * multiprocessors());
    }
    launch_maybe_dependent(
        true, dim3(static_cast<unsigned>(blocks)), dim3(kSplitGemvThreads), 0, stream,
        select_gemv<K, Sums>(columns, beside, std::make_integer_sequence<int, kGemvColumns>{}),
        weight, static_cast<const uint4*>(x.data), static_cast<__nv_bfloat16*>(out.data));
}

// Blocks of 48 rows and of parts of 32 or 64 tokens: the size that leaves fewer columns empty, and
// as many parts a block as it takes to put every block on an SM at once.
template <int K>
void launch_tiles(const Tensor& x, const SplitBf16& weight, Tensor& out, cudaStream_t stream) {
    using Narrow      = SplitMmaSchedule<32, 3>;
    using Wide        = SplitMmaSchedule<64, 6>;
    const int tokens  = x.ne[1];
    const int sms     = multiprocessors();
    const auto blocks = [&](int part) {
        return weight.n / Wide::kBlockRows * ((tokens + part - 1) / part);
    };
    const auto launch = [&]<class Schedule>(int parts) {
        launch_split_mma<Schedule, K>(
            weight, static_cast<const uint4*>(x.data),
            LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, tokens, parts,
            stream);
    };
    if (blocks(32) <= sms) {
        launch.template operator()<Narrow>(1);
    } else if (tokens <= 32 || (tokens > 64 && tokens <= 96)) {
        launch.template operator()<Narrow>((tokens + 31) / 32);
    } else {
        launch.template operator()<Wide>(
            std::min((tokens + 63) / 64, (blocks(64) + sms - 1) / sms));
    }
}

void launch_slices(const Tensor& x, const Weight& w, const SplitBf16& weight, Tensor& out,
                   WorkspaceArena& workspace, cudaStream_t stream) {
    const auto launch  = select_bf16_launch(w.n, w.k, x.ne[1], LinearPolicy::A16Only);
    auto scope         = workspace.scope();
    const Tensor words = workspace.alloc(DType::BF16, {w.k, std::min(kSliceRows, w.n)});
    for (int first = 0; first < w.n; first += kSliceRows) {
        const int rows = std::min(kSliceRows, w.n - first);
        Tensor slice   = words.slice(1, 0, rows);
        split_bf16_unpack(weight.slice(first, rows), slice, stream);
        Weight unpacked{};
        unpacked.qtype         = QType::BF16;
        unpacked.layout        = QuantLayout::Contiguous;
        unpacked.payload       = slice.data;
        unpacked.payload_bytes = slice.bytes();
        unpacked.qdata         = slice.data;
        unpacked.ndim          = 2;
        unpacked.n = unpacked.shape[0] = unpacked.padded_shape[0] = rows;
        unpacked.k = unpacked.shape[1] = unpacked.padded_shape[1] = w.k;
        Tensor part                                               = out.slice(0, first, rows);
        launch(x, unpacked, part, stream);
    }
}

} // namespace

std::size_t split_linear_workspace_bytes(std::int32_t n, std::int32_t k, std::int32_t max_tokens) {
    constexpr std::size_t kAlignment = 256;
    std::size_t bytes                = 0;
    const bool known                 = visit_shape(n, k, [&]<int K, int Sums>() {
        if (max_tokens <= kTileColumns) { return; }
        bytes = static_cast<std::size_t>(std::min(kSliceRows, n)) * K * sizeof(std::uint16_t) +
                kAlignment;
    });
    if (!known) { unsupported(n, k); }
    return bytes;
}

void split_linear_dispatch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena* workspace,
                           cudaStream_t stream, bool beside) {
    const SplitBf16 weight = split_bf16_planes(w);
    if (w.layout != QuantLayout::SplitPlanes || weight.high == nullptr || weight.low == nullptr ||
        weight.rows == nullptr || weight.exceptions == nullptr) {
        throw std::invalid_argument("split BF16 linear: the weight must have all its planes");
    }
    const std::int32_t tokens = x.ne[1];
    if (tokens > kTileColumns && workspace == nullptr) {
        throw std::invalid_argument("split BF16 linear: more than " + std::to_string(kTileColumns) +
                                    " columns need a workspace");
    }
    const bool known = visit_shape(w.n, w.k, [&]<int K, int Sums>() {
        if (tokens <= kGemvColumns) {
            launch_gemv<K, Sums>(x, weight, out, beside, stream);
        } else if (tokens <= kTileColumns) {
            launch_tiles<K>(x, weight, out, stream);
        } else {
            launch_slices(x, w, weight, out, *workspace, stream);
        }
    });
    if (!known) { unsupported(w.n, w.k); }
}

} // namespace ninfer::ops::detail
