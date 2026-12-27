#include "ops/glimmer/attention/launch.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/pdl_launch.cuh"
#include "ops/launcher/kernel_attr_once.h"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_pipeline.h>

#include <array>
#include <atomic>
#include <climits>
#include <cstdint>
#include <mutex>
#include <type_traits>

namespace ninfer::ops::detail {
namespace {

constexpr int kWarp    = 32;
constexpr int D        = kGlimmerHeadDim;
constexpr int kTile    = kGlimmerTileKeys;
constexpr int kRow     = D + 8; // padded shared row: conflict-free ldmatrix
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float round_bf16(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ unsigned load_pair(const __nv_bfloat16* at) {
    return *reinterpret_cast<const unsigned*>(at);
}

// bf16(o), or with the gate bf16(bf16(o) * sigmoid(gate)) exactly as ops::sigmoid_mul computes it.
__device__ __forceinline__ __nv_bfloat16 output_value(float o, const __nv_bfloat16* gate) {
    if (gate != nullptr) o = round_bf16(o) * sigmoid(__bfloat162float(*gate));
    return __float2bfloat16_rn(o);
}

__device__ __forceinline__ void prefetch_l2(const void* line) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(line));
}

struct RingAccess {
    GlimmerRing ring;

    __device__ int first_visible(int p) const { return max(0, p - ring.window + 1); }

    // Row x of a guessed lane (K for plane 0, V for plane 1), nullptr outside the store.
    __device__ const __nv_bfloat16* guess(int row, int g, int x, int plane) const {
        if (row < 0 || row >= ring.lanes || x < 0) return nullptr;
        return plane == 0 ? key(row, g, x) : value(row, g, x);
    }

    // Whether position x survives a call that ends at `end` (later positions overwrite it).
    __device__ bool retains(int x, int end) const { return x >= end - ring.capacity; }

    __device__ std::int64_t slot(int row, int g, int x) const {
        return static_cast<std::int64_t>(x % ring.capacity) * ring.k_stride[0] +
               g * ring.k_stride[1] + row * ring.k_stride[2];
    }

    __device__ __nv_bfloat16* key(int row, int g, int x) const { return ring.k + slot(row, g, x); }

    __device__ __nv_bfloat16* value(int row, int g, int x) const {
        return ring.v + static_cast<std::int64_t>(x % ring.capacity) * ring.v_stride[0] +
               g * ring.v_stride[1] + row * ring.v_stride[2];
    }
};

struct PageAccess {
    GlimmerPages pages;

    __device__ int first_visible(int) const { return 0; }

    // Row x of a guessed table row, read around L1; nullptr outside the table or the pages.
    __device__ const __nv_bfloat16* guess(int row, int g, int x, int plane) const {
        if (row < 0 || row >= pages.rows || x < 0 || (x >> 6) >= pages.logical_pages)
            return nullptr;
        const int frame = __ldcg(pages.block_table + (x >> 6) * pages.table_stride[0] +
                                 row * pages.table_stride[1]);
        if (frame < 0 || frame >= pages.pages) return nullptr;
        const std::int64_t at = (x & 63) * pages.k_stride[0] + g * pages.k_stride[1];
        return plane == 0 ? pages.k + at + frame * pages.k_stride[2]
                          : pages.v + (x & 63) * pages.v_stride[0] + g * pages.v_stride[1] +
                                frame * pages.v_stride[2];
    }

    __device__ bool retains(int, int) const { return true; }

    __device__ std::int64_t page(int row, int x) const {
        return pages.block_table[(x >> 6) * pages.table_stride[0] + row * pages.table_stride[1]];
    }

    __device__ __nv_bfloat16* key(int row, int g, int x) const {
        return pages.k + (x & 63) * pages.k_stride[0] + g * pages.k_stride[1] +
               page(row, x) * pages.k_stride[2];
    }

    __device__ __nv_bfloat16* value(int row, int g, int x) const {
        return pages.v + (x & 63) * pages.v_stride[0] + g * pages.v_stride[1] +
               page(row, x) * pages.v_stride[2];
    }
};

__device__ __forceinline__ const __nv_bfloat16*
input_row(const __nv_bfloat16* base, const std::int64_t* stride, int t, int b, int g) {
    return base + t * stride[0] + b * stride[1] + g * D;
}

// Copies keys s0 .. s0 + 63 of KV head g of batch row b into a shared tile: keys before L from
// the cache, the call's own keys from k/v; keys outside [first, end) are zero (a stale ring row
// must not reach the value product, where 0 * NaN would not vanish).
template <class Cache>
__device__ __forceinline__ void load_tile(const GlimmerAttentionOperands& op, const Cache& cache,
                                          int row, int g, int b, int L, int first, int s0, int end,
                                          __nv_bfloat16 (*k)[kRow], __nv_bfloat16 (*v)[kRow]) {
    constexpr int kVectors = D / 8;
    for (int i = threadIdx.x; i < kTile * kVectors; i += blockDim.x) {
        const int key = i / kVectors, d = (i % kVectors) * 8;
        const int s = s0 + key;
        if (s >= first && s < end) {
            const __nv_bfloat16* ks =
                s < L ? cache.key(row, g, s) : input_row(op.k, op.k_stride, s - L, b, g);
            const __nv_bfloat16* vs =
                s < L ? cache.value(row, g, s) : input_row(op.v, op.v_stride, s - L, b, g);
            __pipeline_memcpy_async(&k[key][d], ks + d, 16);
            __pipeline_memcpy_async(&v[key][d], vs + d, 16);
        } else {
            *reinterpret_cast<uint4*>(&k[key][d]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&v[key][d]) = make_uint4(0, 0, 0, 0);
        }
    }
}

// The online softmax of a warp's 16 query rows over `Keys` keys from `key0` of a tile: scales the
// scores x = q.k to log2 units, masks them by `visible(col, row)`, updates (m, l), leaves in alpha
// the factor of the sums taken under the old maximum and in pa the probabilities bf16(exp2(x - m))
// as MMA operands. Rows i = 0, 1 are this lane's rows g4 and g4 + 8.
template <int Keys, class Visible>
__device__ __forceinline__ void
tile_probabilities(float (&x)[Keys / 8][4], int key0, float c, const Visible& visible,
                   float (&m)[2], float (&l)[2], float (&alpha)[2], unsigned (&pa)[Keys / 16][4]) {
    const int q4 = threadIdx.x % 4;
    float top[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int nt = 0; nt < Keys / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int col = key0 + nt * 8 + q4 * 2 + e % 2;
            x[nt][e]      = visible(col, e / 2) ? __fmul_rn(x[nt][e], c) : -INFINITY;
            top[e / 2]    = fmaxf(top[e / 2], x[nt][e]);
        }
    float shift[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        top[i]            = fmaxf(top[i], __shfl_xor_sync(0xffffffffU, top[i], 1));
        top[i]            = fmaxf(top[i], __shfl_xor_sync(0xffffffffU, top[i], 2));
        const float fresh = fmaxf(m[i], top[i]);
        shift[i]          = fresh == -INFINITY ? 0.0f : fresh;
        alpha[i]          = exp2_approx(__fsub_rn(m[i], shift[i]));
        m[i]              = fresh;
        l[i]              = __fmul_rn(l[i], alpha[i]);
    }
#pragma unroll
    for (int kc = 0; kc < Keys / 16; ++kc) {
        float p[2][4];
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                // The probability as it enters the product with v, and the normalizer from the
                // same rounded values.
                p[half][e] = round_bf16(exp2_approx(__fsub_rn(x[2 * kc + half][e], shift[e / 2])));
                l[e / 2]   = __fadd_rn(l[e / 2], p[half][e]);
            }
        pa[kc][0] = pack_bf16x2(p[0][0], p[0][1]);
        pa[kc][1] = pack_bf16x2(p[0][2], p[0][3]);
        pa[kc][2] = pack_bf16x2(p[1][0], p[1][1]);
        pa[kc][3] = pack_bf16x2(p[1][2], p[1][3]);
    }
}

// One warp's share of a tile for 16 query rows over `Keys` keys from `key0` of the tile: the scores
// q.k, their softmax and o += bf16(exp2(s - m)) . v.
template <int Keys, class Visible>
__device__ __forceinline__ void
tile_step(const unsigned (&qa)[D / 16][4], unsigned k_base, unsigned v_base, int key0, float c,
          const Visible& visible, float (&m)[2], float (&l)[2], float (&o)[D / 8][4]) {
    const int lane       = threadIdx.x % kWarp;
    float x[Keys / 8][4] = {};
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
#pragma unroll
        for (int np = 0; np < Keys / 16; ++np) {
            const int key = key0 + np * 16 + (lane / 16) * 8 + lane % 8;
            const int d   = kk * 16 + ((lane / 8) % 2) * 8;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, k_base + (key * kRow + d) * 2);
            mma_bf16(x[2 * np][0], x[2 * np][1], x[2 * np][2], x[2 * np][3], qa[kk][0], qa[kk][1],
                     qa[kk][2], qa[kk][3], b0, b1);
            mma_bf16(x[2 * np + 1][0], x[2 * np + 1][1], x[2 * np + 1][2], x[2 * np + 1][3],
                     qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
        }
    }
    float alpha[2];
    unsigned pa[Keys / 16][4];
    tile_probabilities<Keys>(x, key0, c, visible, m, l, alpha, pa);
#pragma unroll
    for (int nd = 0; nd < D / 8; ++nd) {
        o[nd][0] = __fmul_rn(o[nd][0], alpha[0]);
        o[nd][1] = __fmul_rn(o[nd][1], alpha[0]);
        o[nd][2] = __fmul_rn(o[nd][2], alpha[1]);
        o[nd][3] = __fmul_rn(o[nd][3], alpha[1]);
    }
#pragma unroll
    for (int kc = 0; kc < Keys / 16; ++kc)
#pragma unroll
        for (int np = 0; np < D / 16; ++np) {
            const int key = key0 + kc * 16 + ((lane / 8) % 2) * 8 + lane % 8;
            const int d   = np * 16 + (lane / 16) * 8;
            unsigned b0, b1, b2, b3;
            ldmatrix_x4_t(b0, b1, b2, b3, v_base + (key * kRow + d) * 2);
            mma_bf16(o[2 * np][0], o[2 * np][1], o[2 * np][2], o[2 * np][3], pa[kc][0], pa[kc][1],
                     pa[kc][2], pa[kc][3], b0, b1);
            mma_bf16(o[2 * np + 1][0], o[2 * np + 1][1], o[2 * np + 1][2], o[2 * np + 1][3],
                     pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3], b2, b3);
        }
}

// ---------------------------------------------------------------------------------------------
// Split route (T <= 16). One block per (chunk slot, KV head, column) computes the partial (max,
// normalizer, value sum) of the column's 16 query heads over one chunk of the canonical
// decomposition. Warp w takes keys 16w .. 16w + 15 of every tile, and the four warps are combined
// in warp order, so a query's partials, hence its bits, depend on the query alone. The chunks of a
// query are combined in chunk order (combine_chunks), with the same bits wherever that happens:
//   - grid resident at once and at least 16 slots: in the split kernel. The group of a (column,
//     KV head) is its slot blocks; each publishes its partial and arrives on the group's word;
//     the group's last 16 slots wait for every arrival, worker r combines head r and worker 0
//     appends the column's K/V row of the head. Every block a worker waits for can be resident,
//     so the waits end.
//   - otherwise (waiting blocks would hold the SMs the rest of the grid needs, or a worker would
//     combine several heads in turn): the split kernel writes the partials and the finish kernel
//     combines them and appends.
// Several columns of a row over long pages (T >= 2, chunks of more than one tile) take
// shared_split_kernel instead of split_kernel, which reads each key tile once for four columns and
// writes the same partials.
// The appended row's slot holds no position a query of the call reads (ring capacity >= window +
// 15, positions L .. L + 15; pages are written only at the call's positions, read below L).
// ---------------------------------------------------------------------------------------------

constexpr int kSplitWarps   = 4;
constexpr int kSplitThreads = kSplitWarps * kWarp;

template <int Stages>
struct SplitShared {
    __nv_bfloat16 k[Stages][kTile][kRow];
    __nv_bfloat16 v[Stages][kTile][kRow];
};

struct SplitReduction {
    float o[kSplitWarps][kGlimmerGroup][D];
    float m[kSplitWarps][kGlimmerGroup];
    float l[kSplitWarps][kGlimmerGroup];
};

static_assert(sizeof(SplitReduction) <= sizeof(SplitShared<1>));
static_assert(2 * sizeof(SplitReduction) <= sizeof(SplitShared<2>));

// The chunk maxima and normalizers of one head, shared by the block's threads.
struct SplitMerge {
    float m[kGlimmerMaxChunks];
    float z[kGlimmerMaxChunks];
};

using DeviceWord = cuda::atomic_ref<std::int32_t, cuda::thread_scope_device>;

// Thread d's value of query head row `base` (partials of `chunks` chunks, written by other blocks:
// read from L2) combined in chunk order: the maximum, then the weighted sums of values and
// normalizers. Every thread of the block calls it; `merge` is free again on return.
__device__ __forceinline__ float combine_chunks(const GlimmerAttentionOperands& op,
                                                std::int64_t base, int chunks, SplitMerge& merge) {
    const int d = threadIdx.x;
    if (d < chunks) {
        merge.m[d] = __ldcg(op.partial_m + base + d);
        merge.z[d] = __ldcg(op.partial_z + base + d);
    }
    __syncthreads();
    float top = -INFINITY;
    for (int c = 0; c < chunks; ++c) top = fmaxf(top, merge.m[c]);
    float acc = 0.0f, z = 0.0f;
#pragma unroll 8
    for (int c = 0; c < chunks; ++c) {
        const float weight = exp2_approx(__fsub_rn(merge.m[c], top));
        acc                = __fmaf_rn(weight, __ldcg(op.partial_o + (base + c) * D + d), acc);
        z                  = __fmaf_rn(weight, merge.z[c], z);
    }
    __syncthreads();
    return __fdiv_rn(acc, z);
}

__device__ __forceinline__ const __nv_bfloat16* gate_row(const GlimmerAttentionOperands& op, int t,
                                                         int b, int h) {
    return op.gate != nullptr ? op.gate + t * op.g_stride[0] + b * op.g_stride[1] + h * D : nullptr;
}

// The query rows of one (column, KV head) as MMA operands: rows g4 and g4 + 8 of this lane.
__device__ __forceinline__ void load_query(const GlimmerAttentionOperands& op, int column, int h0,
                                           int g4, int q4, unsigned (&qa)[D / 16][4]) {
    const __nv_bfloat16* q0 =
        op.q + (static_cast<std::int64_t>(column) * op.query_heads + h0 + g4) * D;
    const __nv_bfloat16* q1 = q0 + 8 * D;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        const int d = kk * 16 + q4 * 2;
        qa[kk][0]   = load_pair(q0 + d);
        qa[kk][1]   = load_pair(q1 + d);
        qa[kk][2]   = load_pair(q0 + d + 8);
        qa[kk][3]   = load_pair(q1 + d + 8);
    }
}

// Warp `warp` of a column leaves its partials in the column's reduction buffer.
__device__ __forceinline__ void deposit_warp(SplitReduction& red, int warp, int g4, int q4,
                                             const float (&m)[2], float (&l)[2],
                                             const float (&o)[D / 8][4]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] = __fadd_rn(l[i], __shfl_xor_sync(0xffffffffU, l[i], 1));
        l[i] = __fadd_rn(l[i], __shfl_xor_sync(0xffffffffU, l[i], 2));
        if (q4 == 0) {
            red.m[warp][g4 + 8 * i] = m[i];
            red.l[warp][g4 + 8 * i] = l[i];
        }
#pragma unroll
        for (int nd = 0; nd < D / 8; ++nd) {
            red.o[warp][g4 + 8 * i][nd * 8 + q4 * 2]     = o[nd][2 * i];
            red.o[warp][g4 + 8 * i][nd * 8 + q4 * 2 + 1] = o[nd][2 * i + 1];
        }
    }
}

// Thread d of a column's 128 combines the four warps in warp order and writes the partials of the
// column's 16 heads over `chunk`.
__device__ __forceinline__ void write_partials(const GlimmerAttentionOperands& op,
                                               const SplitReduction& red, int column, int h0,
                                               int chunk, int d) {
    for (int r = 0; r < kGlimmerGroup; ++r) {
        float top = red.m[0][r];
#pragma unroll
        for (int w = 1; w < kSplitWarps; ++w) top = fmaxf(top, red.m[w][r]);
        float acc = 0.0f, z = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplitWarps; ++w) {
            const float weight = exp2_approx(__fsub_rn(red.m[w][r], top));
            acc                = __fmaf_rn(weight, red.o[w][r][d], acc);
            z                  = __fmaf_rn(weight, red.l[w][r], z);
        }
        const std::int64_t at =
            (static_cast<std::int64_t>(column) * op.query_heads + h0 + r) * op.slots + chunk;
        op.partial_o[at * D + d] = acc;
        if (d == 0) {
            op.partial_m[at] = top;
            op.partial_z[at] = z;
        }
    }
}

template <class Cache, int Stages, bool Combine>
__global__ void __launch_bounds__(kSplitThreads)
    split_kernel(GlimmerAttentionOperands op, Cache cache) {
    extern __shared__ __align__(16) unsigned char split_smem[];
    __shared__ SplitMerge merge;
    auto& sh         = *reinterpret_cast<SplitShared<Stages>*>(split_smem);
    const int chunk  = blockIdx.x;
    const int g      = blockIdx.y;
    const int column = blockIdx.z;
    const int warp   = threadIdx.x / kWarp;
    const int lane   = threadIdx.x % kWarp;
    const int g4 = lane / 4, q4 = lane % 4;
    {
        // Before waiting on the previous kernel: guess the chunk's first cached rows from a
        // position and row read around L1 and ask L2 for them. A stale guess costs a reload,
        // never a wrong value; guessed addresses stay inside the store.
        const int b     = column / op.tokens;
        const int p     = __ldcg(op.positions + column);
        const int L     = __ldcg(op.positions + op.tokens * b);
        const int row   = __ldcg(op.rows + b);
        const int lo    = cache.first_visible(max(p, 0));
        const int keys  = glimmer_chunk_keys(max(p, 0) - lo + 1);
        const int begin = lo + chunk * keys;
        const int end   = min(min(begin + min(keys, Stages * kTile), p + 1), L);
        for (int i = threadIdx.x; i < (end - begin) * 4; i += blockDim.x) {
            const __nv_bfloat16* at = cache.guess(row, g, begin + i / 4, (i / 2) % 2);
            if (at != nullptr) prefetch_l2(at + (i % 2) * 64);
        }
    }
    pdl_enter();
    const int b       = column / op.tokens;
    const int t       = column % op.tokens;
    const int p       = op.positions[column];
    const int L       = op.positions[op.tokens * b];
    const int row     = op.rows[b];
    const int lo      = cache.first_visible(p);
    const int visible = p - lo + 1;
    const int keys    = glimmer_chunk_keys(visible);
    const int h0      = g * kGlimmerGroup;
    if (chunk * keys < visible) {
        const int begin = lo + chunk * keys;
        const int end   = min(begin + keys, p + 1);
        unsigned qa[D / 16][4];
        load_query(op, column, h0, g4, q4, qa);
        float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
        float o[D / 8][4] = {};
        const float c     = __fmul_rn(op.scale, kLog2e);
        const int tiles   = (end - begin + kTile - 1) / kTile;
#pragma unroll
        for (int s = 0; s < Stages - 1; ++s) {
            if (s < tiles)
                load_tile(op, cache, row, g, b, L, begin, begin + s * kTile, end, sh.k[s], sh.v[s]);
            __pipeline_commit();
        }
        for (int tile = 0; tile < tiles; ++tile) {
            const int next = tile + Stages - 1;
            if (next < tiles)
                load_tile(op, cache, row, g, b, L, begin, begin + next * kTile, end,
                          sh.k[next % Stages], sh.v[next % Stages]);
            __pipeline_commit();
            __pipeline_wait_prior(Stages - 1);
            __syncthreads();
            const int buffer = tile % Stages;
            const int s0     = begin + tile * kTile;
            tile_step<16>(
                qa, smem_addr(&sh.k[buffer][0][0]), smem_addr(&sh.v[buffer][0][0]), warp * 16, c,
                [&](int key, int) { return s0 + key < end; }, m, l, o);
            __syncthreads();
        }
        // Combine the four warps in warp order.
        auto& red = *reinterpret_cast<SplitReduction*>(split_smem);
        deposit_warp(red, warp, g4, q4, m, l, o);
        __syncthreads();
        write_partials(op, red, column, h0, chunk, threadIdx.x);
    }
    if constexpr (!Combine) return;
    // Publish the partial (release, cumulative over the barrier) and arrive.
    __syncthreads();
    DeviceWord arrivals(op.arrivals[column * op.kv_heads + g]);
    if (threadIdx.x == 0) arrivals.fetch_add(1, cuda::memory_order_release);
    const int worker = op.slots - 1 - chunk;
    if (worker >= kGlimmerGroup) return;
    int departed = 0;
    if (threadIdx.x == 0) {
        while (arrivals.load(cuda::memory_order_acquire) < op.slots) {}
        // Seen every arrival: leave now (the last of the 16 workers to leave clears the word for
        // the next call); the count returns while the chunks are combined.
        departed = arrivals.fetch_add(1, cuda::memory_order_relaxed);
    }
    __syncthreads();
    const int d               = threadIdx.x;
    const int h               = h0 + worker;
    const std::int64_t at     = static_cast<std::int64_t>(column) * op.query_heads + h;
    const float o             = combine_chunks(op, at * op.slots, glimmer_chunks(visible), merge);
    const __nv_bfloat16* gate = gate_row(op, t, b, h);
    op.out[at * D + d]        = output_value(o, gate != nullptr ? gate + d : nullptr);
    if (worker == 0 && cache.retains(p, L + op.tokens)) {
        cache.key(row, g, p)[d]   = input_row(op.k, op.k_stride, t, b, g)[d];
        cache.value(row, g, p)[d] = input_row(op.v, op.v_stride, t, b, g)[d];
    }
    if (threadIdx.x == 0 && departed == op.slots + kGlimmerGroup - 1)
        arrivals.store(0, cuda::memory_order_relaxed);
}

// Columns of one block of shared_split_kernel: with four warps each they fill an SM's registers.
constexpr int kSharedColumns = 4;
constexpr int kSharedThreads = kSharedColumns * kSplitThreads;

// Three key tiles, two value tiles and the query rows of the block's columns, all without padding:
// permuted() keeps ldmatrix free of bank conflicts.
struct SharedSplitTiles {
    __nv_bfloat16 k[3][kTile][D];
    __nv_bfloat16 v[2][kTile][D];
    __nv_bfloat16 q[kSharedColumns][kGlimmerGroup][D];
};

static_assert(2 * sizeof(SplitReduction) <= sizeof(SharedSplitTiles));

// Byte offset of dimensions d .. d + 7 of a row: the low bits of the row permute its 16-byte
// groups.
__device__ __forceinline__ unsigned permuted(unsigned row, unsigned d) {
    return row * (D * 2) + ((d * 2) ^ ((row & 7) * 16));
}

// tile_step's scores over 16 keys, with the query rows in shared memory.
__device__ __forceinline__ void shared_scores(unsigned q_base, unsigned k_base, int key0,
                                              float (&x)[2][4]) {
    const int lane = threadIdx.x % kWarp;
    const int key  = key0 + (lane / 16) * 8 + lane % 8;
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        unsigned a0, a1, a2, a3, b0, b1, b2, b3;
        ldmatrix_x4(a0, a1, a2, a3, q_base + permuted(lane % 16, kk * 16 + (lane / 16) * 8));
        ldmatrix_x4(b0, b1, b2, b3, k_base + permuted(key, kk * 16 + ((lane / 8) % 2) * 8));
        mma_bf16(x[0][0], x[0][1], x[0][2], x[0][3], a0, a1, a2, a3, b0, b1);
        mma_bf16(x[1][0], x[1][1], x[1][2], x[1][3], a0, a1, a2, a3, b2, b3);
    }
}

// tile_step's sums over 16 keys. The products of 16 dimensions follow their rescaling, so they
// overlap the rescaling of the next ones.
__device__ __forceinline__ void shared_values(unsigned v_base, int key0, const float (&alpha)[2],
                                              const unsigned (&pa)[4], float (&o)[D / 8][4]) {
    const int lane = threadIdx.x % kWarp;
    const int key  = key0 + ((lane / 8) % 2) * 8 + lane % 8;
#pragma unroll
    for (int np = 0; np < D / 16; ++np) {
        unsigned b0, b1, b2, b3;
        ldmatrix_x4_t(b0, b1, b2, b3, v_base + permuted(key, np * 16 + (lane / 16) * 8));
        float (&lo)[4] = o[2 * np];
        float (&hi)[4] = o[2 * np + 1];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            lo[e] = __fmul_rn(lo[e], alpha[e / 2]);
            hi[e] = __fmul_rn(hi[e], alpha[e / 2]);
        }
        mma_bf16(lo[0], lo[1], lo[2], lo[3], pa[0], pa[1], pa[2], pa[3], b0, b1);
        mma_bf16(hi[0], hi[1], hi[2], hi[3], pa[0], pa[1], pa[2], pa[3], b2, b3);
    }
}

// One plane (K or V) of a KV head as a thread of the shared block loads it: two vectors of 8
// dimensions of every tile, 32 keys apart.
struct SharedPlane {
    const __nv_bfloat16* cached;   // the first vector in page frame 0
    const __nv_bfloat16* input;    // the same dimensions of the call's first key
    int frame_stride, half_stride; // elements of a page and of 32 keys
    std::int64_t input_stride;
};

// Loads the thread's vectors of keys s0 .. s0 + 63: `cached` tells that the page `frame` holds them
// all; otherwise the keys from L on are the call's own and those from `end` on are zero.
__device__ __forceinline__ void load_plane(const SharedPlane& plane, bool cached, int frame, int s0,
                                           int L, int end, __nv_bfloat16 (*tile)[D]) {
    constexpr int kVectors = D / 8; // of a key
    constexpr int kHalf    = kTile / 2;
    static_assert(kHalf * kVectors == kSharedThreads);
    const int key = threadIdx.x / kVectors, d = threadIdx.x % kVectors * 8;
    unsigned char* at = reinterpret_cast<unsigned char*>(tile) + permuted(key, d);
    const __nv_bfloat16* from =
        plane.cached + static_cast<std::int64_t>(frame) * plane.frame_stride;
    if (cached) {
        __pipeline_memcpy_async(at, from, 16);
        __pipeline_memcpy_async(at + kHalf * D * 2, from + plane.half_stride, 16);
        return;
    }
    for (int half = 0; half < 2; ++half) {
        const int s = s0 + key + half * kHalf;
        void* to    = at + half * kHalf * D * 2;
        if (s < end)
            __pipeline_memcpy_async(to,
                                    s < L ? from + half * plane.half_stride
                                          : plane.input + (s - L) * plane.input_stride,
                                    16);
        else
            *static_cast<uint4*>(to) = make_uint4(0, 0, 0, 0);
    }
}

// Split over pages for several columns of a row. The visible keys of every column start at 0 and
// chunks are whole tiles, so the columns read the same key tiles: one block per (group of
// kSharedColumns adjacent columns, chunk slot, KV head) loads a tile once, and four warps per
// column run on it the steps of split_kernel (the same chunks, warps and order of sums, hence the
// same partials). A column masks the later columns' keys of its last tile. The groups of a chunk
// are adjacent in the grid, so they run together and find its rows in L2.
// The last two columns work half a tile ahead of the first two: in one round of the loop they add
// the values of its tile and take the scores and softmax of the next, while the first two take the
// scores, softmax and values of its tile. So one pair's softmax overlaps the other pair's matrix
// products, and a tile needs one barrier. A warp starts the loads of the next rows between its two
// steps, so the matrix products begin with the round.
__global__ void __launch_bounds__(kSharedThreads)
    shared_split_kernel(GlimmerAttentionOperands op, PageAccess cache) {
    extern __shared__ __align__(16) unsigned char split_smem[];
    auto& sh          = *reinterpret_cast<SharedSplitTiles*>(split_smem);
    const int groups  = (op.tokens + kSharedColumns - 1) / kSharedColumns; // of a row
    const int b       = blockIdx.x / groups;
    const int t0      = (blockIdx.x % groups) * kSharedColumns;
    const int chunk   = blockIdx.y;
    const int g       = blockIdx.z;
    const int column0 = b * op.tokens + t0;
    const int member  = threadIdx.x / kSplitThreads;
    const int warp    = threadIdx.x / kWarp % kSplitWarps;
    const int lane    = threadIdx.x % kWarp;
    {
        // The guess of split_kernel, for the group's first column.
        const int p     = max(__ldcg(op.positions + column0), 0);
        const int L     = __ldcg(op.positions + b * op.tokens);
        const int row   = __ldcg(op.rows + b);
        const int keys  = glimmer_chunk_keys(p + 1);
        const int begin = chunk * keys;
        const int end   = min(min(begin + min(keys, 2 * kTile), p + 1), L);
        for (int i = threadIdx.x; i < (end - begin) * 4; i += blockDim.x) {
            const __nv_bfloat16* at = cache.guess(row, g, begin + i / 4, (i / 2) % 2);
            if (at != nullptr) prefetch_l2(at + (i % 2) * 64);
        }
    }
    pdl_enter();
    const int L   = op.positions[b * op.tokens];
    const int row = op.rows[b];
    // [own_begin, own_end) are the chunk's keys of this column, empty past its last chunk;
    // [begin, end) spans those of the group. The columns differ in their last key and, where the
    // chunk size steps between two of them, in whole tiles.
    int begin = INT_MAX, end = 0, own_begin = 0, own_end = 0;
    for (int i = 0; i < kSharedColumns && t0 + i < op.tokens; ++i) {
        const int visible = op.positions[column0 + i] + 1;
        const int keys    = glimmer_chunk_keys(visible);
        const int from = chunk * keys, to = min(from + keys, visible);
        if (from >= to) continue;
        begin = min(begin, from);
        end   = max(end, to);
        if (i == member) {
            own_begin = from;
            own_end   = to;
        }
    }
    if (begin >= end) return;
    const bool live  = own_begin < own_end;
    const bool ahead = member >= kSharedColumns / 2;
    const int h0     = g * kGlimmerGroup;
    const int tiles  = (end - begin + kTile - 1) / kTile;

    // A tile is a page of the store. Its frame is read a round before its rows.
    const GlimmerPages& pages = cache.pages;
    const std::int32_t* frames =
        pages.block_table + (begin / kTile) * pages.table_stride[0] + row * pages.table_stride[1];
    const auto frame_of = [&](int tile) {
        return tile < tiles ? frames[tile * pages.table_stride[0]] : 0;
    };
    const int key = threadIdx.x / (D / 8), d = threadIdx.x % (D / 8) * 8;
    const SharedPlane k_plane{pages.k + g * pages.k_stride[1] + key * pages.k_stride[0] + d,
                              input_row(op.k, op.k_stride, 0, b, g) + d,
                              static_cast<int>(pages.k_stride[2]),
                              static_cast<int>(kTile / 2 * pages.k_stride[0]), op.k_stride[0]};
    const SharedPlane v_plane{pages.v + g * pages.v_stride[1] + key * pages.v_stride[0] + d,
                              input_row(op.v, op.v_stride, 0, b, g) + d,
                              static_cast<int>(pages.v_stride[2]),
                              static_cast<int>(kTile / 2 * pages.v_stride[0]), op.v_stride[0]};
    const int cached     = (min(L, end) - begin) / kTile; // leading tiles of cached keys only
    const auto load_keys = [&](int tile, int frame, int buffer) {
        if (tile < tiles)
            load_plane(k_plane, tile < cached, frame, begin + tile * kTile, L, end, sh.k[buffer]);
    };
    const auto load_values = [&](int tile, int frame, int buffer) {
        if (tile < tiles)
            load_plane(v_plane, tile < cached, frame, begin + tile * kTile, L, end, sh.v[buffer]);
    };
    const int frame0 = frame_of(0);
    int frame1 = frame_of(1), frame2 = frame_of(2);
    load_keys(0, frame0, 0);
#pragma unroll
    for (int i = threadIdx.x; i < kSharedColumns * kGlimmerGroup * (D / 8); i += kSharedThreads) {
        const int r = i / (D / 8);
        const int t = t0 + r / kGlimmerGroup, h = h0 + r % kGlimmerGroup;
        if (t < op.tokens)
            __pipeline_memcpy_async(
                reinterpret_cast<unsigned char*>(sh.q) + permuted(r, d),
                op.q + (static_cast<std::int64_t>(b * op.tokens + t) * op.query_heads + h) * D + d,
                16);
    }
    __pipeline_commit();
    load_keys(1, frame1, 1);
    load_values(0, frame0, 0);
    __pipeline_commit();

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f}, alpha[2] = {1.0f, 1.0f};
    unsigned pa[1][4]     = {};
    float o[D / 8][4]     = {};
    const float c         = __fmul_rn(op.scale, kLog2e);
    const unsigned q_base = smem_addr(&sh.q[member][0][0]);
    const auto own        = [&](int tile) {
        const int s0 = begin + tile * kTile;
        return s0 >= own_begin && s0 < own_end;
    };
    const auto softmax = [&](int tile) {
        const int s0  = begin + tile * kTile;
        float x[2][4] = {};
        shared_scores(q_base, smem_addr(&sh.k[tile % 3][0][0]), warp * 16, x);
        tile_probabilities<16>(
            x, warp * 16, c, [&](int key, int) { return s0 + key < own_end; }, m, l, alpha, pa);
    };
    const auto values = [&](int tile) {
        shared_values(smem_addr(&sh.v[tile % 2][0][0]), warp * 16, alpha, pa[0], o);
    };
    __pipeline_wait_prior(1);
    __syncthreads();
    if (ahead && own(0)) softmax(0);
    __pipeline_wait_prior(0);
    __syncthreads();
    for (int tile = 0; tile < tiles; ++tile) {
        const auto load_next = [&] {
            load_keys(tile + 2, frame2, (tile + 2) % 3);
            load_values(tile + 1, frame1, (tile + 1) % 2);
            __pipeline_commit();
            frame1 = frame2;
            frame2 = frame_of(tile + 3);
        };
        if (ahead) {
            if (own(tile)) values(tile);
            load_next();
            if (own(tile + 1)) softmax(tile + 1);
        } else {
            if (own(tile)) softmax(tile);
            load_next();
            if (own(tile)) values(tile);
        }
        __pipeline_wait_prior(0);
        __syncthreads();
    }
    // The tiles' memory holds the reductions of two columns at a time.
    auto& red = reinterpret_cast<SplitReduction*>(split_smem)[member % 2];
    for (int pair = 0; pair < kSharedColumns / 2; ++pair) {
        const bool turn = live && member / 2 == pair;
        if (turn) deposit_warp(red, warp, lane / 4, lane % 4, m, l, o);
        __syncthreads();
        if (turn) write_partials(op, red, column0 + member, h0, chunk, threadIdx.x % kSplitThreads);
        __syncthreads();
    }
}

// Finish (grids not resident at once, and shared_split_kernel): one block per (column, query head)
// combines the column's chunks, writes the (gated) output and, for head 0, appends the column's K/V
// rows. The split kernel has completed (it is the previous kernel), so ring rows it read are no
// longer needed.
template <class Cache>
__global__ void __launch_bounds__(D) finish_kernel(GlimmerAttentionOperands op, Cache cache) {
    __shared__ SplitMerge merge;
    const int column = blockIdx.x;
    const int h      = blockIdx.y;
    const int d      = threadIdx.x;
    pdl_enter();
    const int b       = column / op.tokens;
    const int t       = column % op.tokens;
    const int p       = op.positions[column];
    const int visible = p - cache.first_visible(p) + 1;
    const float o =
        combine_chunks(op, (static_cast<std::int64_t>(column) * op.query_heads + h) * op.slots,
                       glimmer_chunks(visible), merge);
    const __nv_bfloat16* gate = gate_row(op, t, b, h);
    op.out[(static_cast<std::int64_t>(column) * op.query_heads + h) * D + d] =
        output_value(o, gate != nullptr ? gate + d : nullptr);
    if (h == 0) {
        const int row = op.rows[b];
        const int end = op.positions[op.tokens * b] + op.tokens;
        if (cache.retains(p, end))
            for (int g = 0; g < op.kv_heads; ++g) {
                cache.key(row, g, p)[d]   = input_row(op.k, op.k_stride, t, b, g)[d];
                cache.value(row, g, p)[d] = input_row(op.v, op.v_stride, t, b, g)[d];
            }
    }
}

// ---------------------------------------------------------------------------------------------
// Flash route (T > 16, B = 1), FlashAttention-2 style. One block per (64 query positions, two
// query heads of one KV head); warp w takes 16 positions of head w / 4. Key tiles of 64 keys
// aligned to multiples of 64 positions in a double buffer; only the tiles holding visible keys
// are visited. Results agree with the split route within the oracle criterion, not bit for bit;
// equal calls give equal bits.
// ---------------------------------------------------------------------------------------------

constexpr int kFlashPositions = 64;
constexpr int kFlashHeads     = 2;
constexpr int kFlashWarps     = kFlashHeads * kFlashPositions / 16;
constexpr int kFlashThreads   = kFlashWarps * kWarp;

struct FlashShared {
    __nv_bfloat16 k[2][kTile][kRow];
    __nv_bfloat16 v[2][kTile][kRow];
};

template <class Cache>
__global__ void __launch_bounds__(kFlashThreads, 1)
    flash_kernel(GlimmerAttentionOperands op, Cache cache) {
    extern __shared__ __align__(16) unsigned char flash_smem[];
    FlashShared& sh = *reinterpret_cast<FlashShared*>(flash_smem);
    const int lane  = threadIdx.x % kWarp;
    const int warp  = threadIdx.x / kWarp;
    const int g4 = lane / 4, q4 = lane % 4;
    const int T     = op.tokens;
    const int Hq    = op.query_heads;
    const int tiles = (T + kFlashPositions - 1) / kFlashPositions;
    // Heaviest query tiles (most keys under the causal mask) first.
    const int t0    = (tiles - 1 - static_cast<int>(blockIdx.x)) * kFlashPositions;
    const int per_g = kGlimmerGroup / kFlashHeads;
    const int g     = blockIdx.y / per_g;
    const int h     = g * kGlimmerGroup + (blockIdx.y % per_g) * kFlashHeads + warp / 4;
    const int r0    = (warp % 4) * 16;
    const int rows  = min(kFlashPositions, T - t0);
    const int L     = op.positions[0];
    const int row   = op.rows[0];
    const int p0    = L + t0;
    const int last  = p0 + rows - 1;
    const int first = cache.first_visible(p0);
    const int start = first - first % kTile;

    int position[2], lo[2];
    bool live[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r = r0 + g4 + 8 * i;
        live[i]     = r < rows;
        position[i] = p0 + r;
        lo[i]       = cache.first_visible(position[i]);
    }
    const int warp_first = cache.first_visible(p0 + r0);
    const int warp_last  = min(p0 + r0 + 15, last);
    const bool warp_live = r0 < rows;
    const auto query_at  = [&](int i) {
        return (static_cast<std::int64_t>(t0 + r0 + g4 + 8 * i) * Hq + h) * D;
    };
    unsigned qa[D / 16][4];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk) {
        const int d = kk * 16 + q4 * 2;
        qa[kk][0]   = live[0] ? load_pair(op.q + query_at(0) + d) : 0U;
        qa[kk][1]   = live[1] ? load_pair(op.q + query_at(1) + d) : 0U;
        qa[kk][2]   = live[0] ? load_pair(op.q + query_at(0) + d + 8) : 0U;
        qa[kk][3]   = live[1] ? load_pair(op.q + query_at(1) + d + 8) : 0U;
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[D / 8][4] = {};
    const float c     = __fmul_rn(op.scale, kLog2e);
    const int count   = (last - start) / kTile + 1;
    const int end     = last + 1;
    load_tile(op, cache, row, g, 0, L, first, start, end, sh.k[0], sh.v[0]);
    __pipeline_commit();
    for (int tile = 0; tile < count; ++tile) {
        const int s0     = start + tile * kTile;
        const int buffer = tile & 1;
        if (tile + 1 < count)
            load_tile(op, cache, row, g, 0, L, first, s0 + kTile, end, sh.k[buffer ^ 1],
                      sh.v[buffer ^ 1]);
        __pipeline_commit();
        __pipeline_wait_prior(1);
        __syncthreads();
        if (warp_live && s0 <= warp_last && s0 + kTile - 1 >= warp_first)
            tile_step<kTile>(
                qa, smem_addr(&sh.k[buffer][0][0]), smem_addr(&sh.v[buffer][0][0]), 0, c,
                [&](int key, int i) {
                    const int s = s0 + key;
                    return live[i] && s >= lo[i] && s <= position[i];
                },
                m, l, o);
        __syncthreads();
    }
    if (!warp_live) return;
    const __nv_bfloat16* gate = op.gate;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        l[i] = __fadd_rn(l[i], __shfl_xor_sync(0xffffffffU, l[i], 1));
        l[i] = __fadd_rn(l[i], __shfl_xor_sync(0xffffffffU, l[i], 2));
    }
#pragma unroll
    for (int nd = 0; nd < D / 8; ++nd)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!live[i]) continue;
            const int t    = t0 + r0 + g4 + 8 * i;
            const int d    = nd * 8 + q4 * 2;
            const auto at  = query_at(i) + d;
            const auto* gp = gate != nullptr ? gate + t * op.g_stride[0] + h * D + d : nullptr;
            op.out[at]     = output_value(__fdiv_rn(o[nd][2 * i], l[i]), gp);
            op.out[at + 1] =
                output_value(__fdiv_rn(o[nd][2 * i + 1], l[i]), gp != nullptr ? gp + 1 : nullptr);
        }
}

// Flash route: the append runs after the attention kernel on the same stream, so the attention
// reads ring rows before they are overwritten.
template <class Cache>
__global__ void __launch_bounds__(D) append_kernel(GlimmerAttentionOperands op, Cache cache) {
    const int column = blockIdx.x;
    const int b = column / op.tokens, t = column % op.tokens;
    const int p   = op.positions[column];
    const int end = op.positions[op.tokens * b] + op.tokens;
    if (!cache.retains(p, end)) return;
    const int row = op.rows[b];
    const int d   = threadIdx.x;
    for (int g = 0; g < op.kv_heads; ++g) {
        cache.key(row, g, p)[d]   = input_row(op.k, op.k_stride, t, b, g)[d];
        cache.value(row, g, p)[d] = input_row(op.v, op.v_stride, t, b, g)[d];
    }
}

// Blocks of one kernel the device holds at once, per device (one instance per launch site).
class ResidentBlocksPerDevice {
public:
    template <class Kernel>
    int get(Kernel* kernel, int threads, std::size_t smem) {
        int device = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        if (device < 0 || device >= kMaxDevices) return 0; // treated as not resident
        int known = blocks_[device].load(std::memory_order_acquire);
        if (known != 0) return known;
        const std::lock_guard<std::mutex> lock(mutex_);
        int per_sm = 0, sms = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        known = per_sm * sms;
        blocks_[device].store(known, std::memory_order_release);
        return known;
    }

private:
    static constexpr int kMaxDevices = 64;
    std::array<std::atomic<int>, kMaxDevices> blocks_{};
    std::mutex mutex_;
};

template <class Cache>
void launch_finish(const GlimmerAttentionOperands& op, const Cache& cache, cudaStream_t stream) {
    const int columns = op.tokens * op.batch;
    launch_maybe_dependent(
        true, dim3(static_cast<unsigned>(columns), static_cast<unsigned>(op.query_heads)), dim3(D),
        0, stream, finish_kernel<Cache>, op, cache);
}

template <class Cache, int Stages>
void launch_split(const GlimmerAttentionOperands& op, const Cache& cache, std::size_t smem,
                  cudaStream_t stream) {
    const int columns = op.tokens * op.batch;
    const dim3 grid(static_cast<unsigned>(op.slots), static_cast<unsigned>(op.kv_heads),
                    static_cast<unsigned>(columns));
    const auto blocks = static_cast<long long>(op.slots) * op.kv_heads * columns;
    static FuncAttrPerDevice combine_attribute, split_attribute;
    static ResidentBlocksPerDevice resident;
    if (smem > 48 * 1024) {
        combine_attribute.ensure(split_kernel<Cache, Stages, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(smem));
        split_attribute.ensure(split_kernel<Cache, Stages, false>,
                               cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    }
    if (op.slots >= kGlimmerGroup &&
        blocks <= resident.get(split_kernel<Cache, Stages, true>, kSplitThreads, smem)) {
        launch_maybe_dependent(true, grid, dim3(kSplitThreads), smem, stream,
                               split_kernel<Cache, Stages, true>, op, cache);
        return;
    }
    launch_maybe_dependent(true, grid, dim3(kSplitThreads), smem, stream,
                           split_kernel<Cache, Stages, false>, op, cache);
    launch_finish(op, cache, stream);
}

void launch_shared_split(const GlimmerAttentionOperands& op, const PageAccess& cache,
                         cudaStream_t stream) {
    constexpr int kBytes = sizeof(SharedSplitTiles);
    static FuncAttrPerDevice attribute;
    attribute.ensure(shared_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
    const int groups = (op.tokens + kSharedColumns - 1) / kSharedColumns * op.batch;
    launch_maybe_dependent(true,
                           dim3(static_cast<unsigned>(groups), static_cast<unsigned>(op.slots),
                                static_cast<unsigned>(op.kv_heads)),
                           dim3(kSharedThreads), kBytes, stream, shared_split_kernel, op, cache);
    launch_finish(op, cache, stream);
}

template <class Cache>
void launch_routes(const GlimmerAttentionOperands& op, const Cache& cache, int max_visible,
                   cudaStream_t stream) {
    const int columns = op.tokens * op.batch;
    if (op.tokens <= kGlimmerSplitMaxTokens) {
        // A single tile per chunk needs no second stage (more blocks per SM).
        if (glimmer_chunk_keys(max_visible) == kTile) {
            launch_split<Cache, 1>(op, cache, sizeof(SplitShared<1>), stream);
            return;
        }
        if constexpr (std::is_same_v<Cache, PageAccess>) {
            if (op.tokens > 1) {
                launch_shared_split(op, cache, stream);
                return;
            }
        }
        launch_split<Cache, 2>(op, cache, sizeof(SplitShared<2>), stream);
        return;
    }
    constexpr int kBytes = sizeof(FlashShared);
    static FuncAttrPerDevice attribute;
    attribute.ensure(flash_kernel<Cache>, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes);
    const int tiles = (op.tokens + kFlashPositions - 1) / kFlashPositions;
    flash_kernel<Cache><<<dim3(tiles, op.kv_heads * (kGlimmerGroup / kFlashHeads)), kFlashThreads,
                          kBytes, stream>>>(op, cache);
    CUDA_CHECK(cudaGetLastError());
    append_kernel<Cache><<<columns, D, 0, stream>>>(op, cache);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void glimmer_attention_launch(const GlimmerAttentionOperands& operands, const GlimmerRing& ring,
                              int max_visible, cudaStream_t stream) {
    launch_routes(operands, RingAccess{ring}, max_visible, stream);
}

void glimmer_attention_launch(const GlimmerAttentionOperands& operands, const GlimmerPages& pages,
                              int max_visible, cudaStream_t stream) {
    launch_routes(operands, PageAccess{pages}, max_visible, stream);
}

} // namespace ninfer::ops::detail
