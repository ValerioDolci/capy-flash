#include "ops/glimmer/attention_k8v4/launch.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/pdl_launch.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"
#include "ops/launcher/kernel_attr_once.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

// An attention block goes through its keys in batches of 128, 8 units of 16. In a batch each of
// the 8 warps decodes one unit into shared memory, as the operands its lanes feed to the products;
// then the warps attend over the batch, 16 query rows at a time: the 16 query heads of a KV head
// in one column. A block has up to 8 columns, which so share the pages' reads and their decoding;
// with 1, 2 or 4 columns the warps of a column divide the units of the products q . k and the
// values of the products p . v. The sums of a batch depend on its keys alone: scores and value
// sums accumulate in FP16, at the full rate of the tensor cores, in the order of the values and of
// the units, the probabilities are relative to the batch's maximum. FP32 carries them from batch
// to batch. Two powers of two keep the sums inside FP16 and are taken back in FP32: 2^-7 in q,
// 2^-14 in the decoded values (e2m1_pair).

namespace ninfer::ops::detail {
namespace {

constexpr int kWarp     = 32;
constexpr int D         = kGlimmerHeadDim;
constexpr int kUnit     = 16; // keys
constexpr int kBatch    = kGlimmerK8v4Batch;
constexpr int kWarps    = kBatch / kUnit; // of an attention block
constexpr int kThreads  = kWarps * kWarp;
constexpr int kVectors  = D / 16; // 16-byte operands a lane holds of a unit's K, of its V, of q
constexpr float kLog2e  = 1.4426950408889634f;
constexpr float kQuery  = 0x1p-7f;
constexpr float kDecode = 0x1p14f;
// The largest probability of a batch is 2^kTopLog2 in FP16: 128 products of it with the largest
// decoded value, 2688 * 2^-14, stay finite.
constexpr float kTopLog2 = 11.0f;

static_assert(kGlimmerGroup == 16 && kGlimmerK8v4Columns == kWarps);

__device__ __forceinline__ unsigned bits(__half2 x) {
    return *reinterpret_cast<const unsigned*>(&x);
}

__device__ __forceinline__ __half2 halves(unsigned x) {
    return *reinterpret_cast<const __half2*>(&x);
}

__device__ __forceinline__ float exp2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// The E2M1 values of nibble p of both halves of `word`, times 2^-14: an E2M1 magnitude placed at
// the top of an FP16 mantissa and the bottom of its exponent is that value, subnormals included.
__device__ __forceinline__ __half2 e2m1_pair(unsigned word, int p) {
    const unsigned magnitude = p < 3 ? word << (9 - 4 * p) : word >> 3;
    const unsigned sign      = word << (12 - 4 * p);
    return halves((magnitude & 0x0e000e00U) | (sign & 0x80008000U));
}

// The INT8 values of bytes p and p + 2 of `word`, each a code plus 128: placed at the bottom of the
// mantissa of an FP16 between 2^10 and 2^11 a byte adds its own value.
__device__ __forceinline__ __half2 int8_pair(unsigned word, int p) {
    const unsigned stored = (p == 0 ? word : word >> 8) & 0x00ff00ffU;
    return __hsub2(halves(stored | 0x64006400U), halves(0x64806480U));
}

// Two E4M3 scales (the low 16 bits).
__device__ __forceinline__ unsigned scale_pair(unsigned codes) {
    __nv_fp8x2_e4m3 packed;
    packed.__x = static_cast<std::uint16_t>(codes);
    return bits(static_cast<__half2>(packed));
}

// A thread's place in the 16x8x16 products of its warp: rows (of q, p) or columns (of k, v) n and
// n + 8, values or keys 2 j, 2 j + 1 and 8 more.
struct Place {
    int warp, lane, n, j;

    __device__ explicit Place(int thread)
        : warp(thread / kWarp), lane(thread % kWarp), n(lane / 4), j(lane % 4) {}

    __device__ int key(int block) const { return 8 * block + n; }

    __device__ int value(int i) const { return 8 * (i / 2) + 2 * j + i % 2; }
};

// The packed rows of a unit that one lane reads: for q . k the codes of keys key(b), at the values
// 2 j, 2 j + 1 (mod 8); for p . v those of keys value(i) at the values n (mod 8).
struct Unit {
    uint4 k[2][2];
    unsigned k_scale[2];
    uint2 v[4];
    uint2 v_scale[4];
};

__device__ __forceinline__ Unit load_unit(const GlimmerK8v4Pages& pages, int kv_heads, int frame,
                                          int g, int key0, const Place& at) {
    const std::int64_t row = (static_cast<std::int64_t>(frame) * kv_heads + g) * 64 + (key0 & 63);
    Unit unit;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const std::uint8_t* codes =
            pages.k_codes + (row + at.key(b)) * kGlimmerK8v4KeyBytes + 32 * at.j;
        unit.k[b][0] = load_vec<uint4>(codes);
        unit.k[b][1] = load_vec<uint4>(codes + 16);
        unit.k_scale[b] =
            load_vec<unsigned>(pages.k_scales + (row + at.key(b)) * kGlimmerK8v4KeyScales);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        unit.v[i] = load_vec<uint2>(pages.v_codes + (row + at.value(i)) * kGlimmerK8v4ValueBytes +
                                    8 * at.n);
        unit.v_scale[i] =
            load_vec<uint2>(pages.v_scales + (row + at.value(i)) * kGlimmerK8v4ValueScales);
    }
    return unit;
}

// Clears the rows of keys past the first `valid`: a page may hold any byte there.
__device__ __forceinline__ void clip_unit(Unit& unit, int valid, const Place& at) {
#pragma unroll
    for (int b = 0; b < 2; ++b)
        if (at.key(b) >= valid) unit.k_scale[b] = 0U;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        if (at.value(i) >= valid) unit.v[i] = unit.v_scale[i] = make_uint2(0, 0);
}

// Shared memory of an attention block: operands by lane, one load each.
//   k[unit][i][lane]    right operands of the unit's two products (keys 0-7, 8-15) over the values
//                       16 i .. 16 i + 15
//   v[unit][i][lane]    those of the products that give the values 16 i .. 16 i + 7 and + 8 .. 15
//   q[column][i][lane]  left operand over the values 16 i .. 16 i + 15
// The warps that share a column exchange their maxima in the place of the last column, free then,
// and the probabilities of unit u in k[u][column], read by then.
struct BlockShared {
    uint4 k[kWarps][kVectors][kWarp];
    uint4 v[kWarps][kVectors][kWarp];
    uint4 q[kWarps][kVectors][kWarp];
};

__device__ __forceinline__ void decode_unit(BlockShared& sh, const Unit& unit, const Place& at) {
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        unsigned operand[4];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint4& words     = unit.k[b][i / 4];
            const unsigned codes[] = {words.x, words.y, words.z, words.w};
            const unsigned both    = unit.k_scale[b];
            const __half2 s        = halves(__byte_perm(both, both, i < 4 ? 0x1010U : 0x3232U));
            operand[2 * b]         = bits(__hmul2(int8_pair(codes[i % 4], 0), s));
            operand[2 * b + 1]     = bits(__hmul2(int8_pair(codes[i % 4], 1), s));
        }
        sh.k[at.warp][i][at.lane] = make_uint4(operand[0], operand[1], operand[2], operand[3]);
    }
#pragma unroll
    for (int i = 0; i < kVectors; ++i) {
        unsigned operand[2][2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const uint2 &a = unit.v[2 * r], &b = unit.v[2 * r + 1];
            const uint2 &sa = unit.v_scale[2 * r], &sb = unit.v_scale[2 * r + 1];
            const unsigned codes =
                __byte_perm(i < 4 ? a.x : a.y, i < 4 ? b.x : b.y, i % 4 < 2 ? 0x5410U : 0x7632U);
            const __half2 s = halves(scale_pair(
                __byte_perm(i < 4 ? sa.x : sa.y, i < 4 ? sb.x : sb.y, 0x40U + 0x11U * (i % 4))));
#pragma unroll
            for (int e = 0; e < 2; ++e)
                operand[e][r] = bits(__hmul2(e2m1_pair(codes, 2 * i % 4 + e), s));
        }
        sh.v[at.warp][i][at.lane] =
            make_uint4(operand[0][0], operand[0][1], operand[1][0], operand[1][1]);
    }
}

__device__ __forceinline__ unsigned query_pair(const __nv_bfloat16* at) {
    return bits(__floats2half2_rn(__fmul_rn(__bfloat162float(at[0]), kQuery),
                                  __fmul_rn(__bfloat162float(at[1]), kQuery)));
}

// Member's part of the query of a block's column: 16 query heads from `q` on.
template <int Members>
__device__ __forceinline__ void load_query(BlockShared& sh, const __nv_bfloat16* q,
                                           const Place& at) {
    const __nv_bfloat16* q0 = q + at.n * D + 2 * at.j;
    const __nv_bfloat16* q1 = q0 + 8 * D;
    for (int i = at.warp % Members; i < kVectors; i += Members)
        sh.q[at.warp / Members][i][at.lane] =
            make_uint4(query_pair(q0 + 16 * i), query_pair(q1 + 16 * i),
                       query_pair(q0 + 16 * i + 8), query_pair(q1 + 16 * i + 8));
}

// The running softmax of a column's 16 query rows; this lane holds rows n and n + 8: their
// maximum in log2 units, their normalizers and its share of a member's value sums.
template <int Members>
struct Rows {
    static constexpr int kSums = D / 8 / Members; // of 8 values

    float m[2]        = {-INFINITY, -INFINITY};
    float l[2]        = {0.0f, 0.0f};
    float o[kSums][4] = {};
};

// The scores of keys `key`, key + 1 of a batch, minus infinity from key `valid` on.
__device__ __forceinline__ unsigned mask_pair(unsigned x, int key, int valid) {
    return key + 1 < valid ? x : key < valid ? (x & 0xffffU) | 0xfc000000U : 0xfc00fc00U;
}

// Adds a batch whose first `valid` keys are visible to the column of this warp; with valid <= 0
// the warp only takes part in the barriers. c is the scale of a decoded score in log2 units.
template <int Members>
__device__ __forceinline__ void attend_batch(Rows<Members>& rows, BlockShared& sh, int valid,
                                             float c, const Place& at) {
    constexpr int kUnits = kWarps / Members; // of this warp in q . k
    constexpr int kSums  = Rows<Members>::kSums;
    const int column = at.warp / Members, member = at.warp % Members;
    const bool live = valid > 0;
    // x[unit][b][i]: keys 8 b + 2 j, 8 b + 2 j + 1 of row n + 8 i; scores, then probabilities.
    unsigned x[kWarps][2][2] = {};
    __half2 top[2]           = {};
    if (live) {
#pragma unroll
        for (int i = 0; i < kVectors; ++i) {
            const uint4 q = sh.q[column][i][at.lane];
#pragma unroll
            for (int u = 0; u < kUnits; ++u) {
                const uint4 k = sh.k[member * kUnits + u][i][at.lane];
                mma_f16_hacc(x[u][0][0], x[u][0][1], q.x, q.y, q.z, q.w, k.x, k.y);
                mma_f16_hacc(x[u][1][0], x[u][1][1], q.x, q.y, q.z, q.w, k.z, k.w);
            }
        }
        if (valid < kBatch) {
#pragma unroll
            for (int u = 0; u < kUnits; ++u)
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int key = (member * kUnits + u) * kUnit + 8 * b + 2 * at.j;
                    x[u][b][0]    = mask_pair(x[u][b][0], key, valid);
                    x[u][b][1]    = mask_pair(x[u][b][1], key, valid);
                }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            top[i] = __hmax2(halves(x[0][0][i]), halves(x[0][1][i]));
#pragma unroll
            for (int u = 1; u < kUnits; ++u)
                top[i] = __hmax2(top[i], __hmax2(halves(x[u][0][i]), halves(x[u][1][i])));
        }
    }
    if constexpr (Members > 1) {
        uint4(&tops)[kVectors][kWarp] = sh.q[kWarps - 1];
        if (live) tops[at.warp][at.lane] = make_uint4(bits(top[0]), bits(top[1]), 0U, 0U);
        __syncthreads();
        if (live) {
#pragma unroll
            for (int w = 0; w < Members; ++w) {
                const uint4 other = tops[column * Members + w][at.lane];
                top[0]            = __hmax2(top[0], halves(other.x));
                top[1]            = __hmax2(top[1], halves(other.y));
            }
        }
    }
    float m[2] = {}, l[2] = {};
    if (live) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 pair = __half22float2(top[i]);
            float most        = fmaxf(pair.x, pair.y);
            most              = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
            most              = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
            m[i]              = __fmul_rn(most, c);
        }
#pragma unroll
        for (int u = 0; u < kUnits; ++u)
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float2 score = __half22float2(halves(x[u][b][i]));
                    const float shift  = __fsub_rn(kTopLog2, m[i]);
                    x[u][b][i] = bits(__floats2half2_rn(exp2_ftz(__fmaf_rn(score.x, c, shift)),
                                                        exp2_ftz(__fmaf_rn(score.y, c, shift))));
                }
    }
    if constexpr (Members > 1) {
        if (live) {
#pragma unroll
            for (int u = 0; u < kUnits; ++u)
                sh.k[member * kUnits + u][column][at.lane] =
                    make_uint4(x[u][0][0], x[u][0][1], x[u][1][0], x[u][1][1]);
        }
        __syncthreads();
        if (live) {
#pragma unroll
            for (int u = 0; u < kWarps; ++u) {
                const uint4 p = sh.k[u][column][at.lane];
                x[u][0][0]    = p.x;
                x[u][0][1]    = p.y;
                x[u][1][0]    = p.z;
                x[u][1][1]    = p.w;
            }
        }
    }
    if (!live) return;
    float keep[2], take[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int u = 0; u < kWarps; ++u)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float2 p = __half22float2(halves(x[u][b][i]));
                l[i]           = __fadd_rn(l[i], __fadd_rn(p.x, p.y));
            }
        l[i]            = __fadd_rn(l[i], __shfl_xor_sync(0xffffffffU, l[i], 1));
        l[i]            = __fadd_rn(l[i], __shfl_xor_sync(0xffffffffU, l[i], 2));
        const float all = fmaxf(rows.m[i], m[i]);
        keep[i]         = exp2_ftz(__fsub_rn(rows.m[i], all));
        take[i]         = exp2_ftz(__fsub_rn(m[i], all));
        rows.m[i]       = all;
        rows.l[i]       = __fmaf_rn(rows.l[i], keep[i], __fmul_rn(take[i], l[i]));
    }
#pragma unroll
    for (int s = 0; s < kSums; s += 4) {
        constexpr int kChains    = kSums < 4 ? kSums : 4;
        unsigned sum[kChains][2] = {};
#pragma unroll
        for (int u = 0; u < kWarps; ++u)
#pragma unroll
            for (int e = 0; e < kChains; e += 2) {
                const uint4 v = sh.v[u][(member * kSums + s + e) / 2][at.lane];
                mma_f16_hacc(sum[e][0], sum[e][1], x[u][0][0], x[u][0][1], x[u][1][0], x[u][1][1],
                             v.x, v.y);
                mma_f16_hacc(sum[e + 1][0], sum[e + 1][1], x[u][0][0], x[u][0][1], x[u][1][0],
                             x[u][1][1], v.z, v.w);
            }
#pragma unroll
        for (int e = 0; e < kChains; ++e)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 add = __half22float2(halves(sum[e][i]));
                float (&o)[4]    = rows.o[s + e];
                o[2 * i]         = __fmaf_rn(o[2 * i], keep[i], __fmul_rn(take[i], add.x));
                o[2 * i + 1]     = __fmaf_rn(o[2 * i + 1], keep[i], __fmul_rn(take[i], add.y));
            }
    }
}

// The block goes through keys [begin, end), begin a multiple of 128; the column of this warp sees
// those before `own_end`. The next batch's rows are on their way while one is computed.
template <int Members>
__device__ __forceinline__ void attend(Rows<Members>& rows, BlockShared& sh,
                                       const GlimmerAttentionOperands& op,
                                       const GlimmerK8v4Pages& pages, const std::int32_t* table,
                                       int g, int begin, int end, int own_end, const Place& at) {
    const float c       = __fmul_rn(__fmul_rn(op.scale, kLog2e), 1.0f / kQuery);
    const int own       = begin + at.warp * kUnit; // the first key of this warp's units
    const auto key_of   = [&](int batch) { return own + batch * kBatch; };
    const auto frame_of = [&](int batch) {
        return key_of(batch) < end ? table[key_of(batch) >> 6] : 0;
    };
    const auto unit_of = [&](int batch, int frame) {
        Unit unit = {};
        if (key_of(batch) < end) unit = load_unit(pages, op.kv_heads, frame, g, key_of(batch), at);
        return unit;
    };
    // The frame of the next batch, looked up a batch before its use.
    int frame1 = frame_of(1);
    Unit unit  = unit_of(0, frame_of(0));
    for (int batch = 0; begin + batch * kBatch < end; ++batch) {
        const int frame2 = frame_of(batch + 2);
        const Unit next  = unit_of(batch + 1, frame1);
        if (end - key_of(batch) < kUnit) clip_unit(unit, end - key_of(batch), at);
        decode_unit(sh, unit, at);
        __syncthreads();
        attend_batch<Members>(rows, sh, min(own_end - (begin + batch * kBatch), kBatch), c, at);
        __syncthreads();
        unit   = next;
        frame1 = frame2;
    }
}

// bf16(o), or with the gate bf16(bf16(o) * sigmoid(gate)) exactly as ops::sigmoid_mul computes it.
__device__ __forceinline__ __nv_bfloat16 output_value(float o, const __nv_bfloat16* gate) {
    if (gate != nullptr)
        o = __bfloat162float(__float2bfloat16_rn(o)) * sigmoid(__bfloat162float(*gate));
    return __float2bfloat16_rn(o);
}

__device__ __forceinline__ const __nv_bfloat16* gate_row(const GlimmerAttentionOperands& op, int t,
                                                         int b, int h) {
    return op.gate != nullptr ? op.gate + t * op.g_stride[0] + b * op.g_stride[1] + h * D : nullptr;
}

// ---------------------------------------------------------------------------------------------
// Append: one block per (column, KV head).
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(D)
    append_kernel(GlimmerAttentionOperands op, GlimmerK8v4Pages pages) {
    __shared__ float values[2][D];
    // In the order of the values.
    __shared__ float k_inverse[kGlimmerK8v4KeyScales];
    __shared__ std::uint8_t k_codes[D];
    __shared__ std::uint32_t v_codes[D / 8];
    pdl_enter();
    const int d      = threadIdx.x;
    const int column = blockIdx.x, g = blockIdx.y;
    const int b = column / op.tokens, t = column % op.tokens;
    const int p            = op.positions[column];
    const int frame        = pages.block_table[(p >> 6) + op.rows[b] * pages.table_stride];
    const std::int64_t row = (static_cast<std::int64_t>(frame) * op.kv_heads + g) * 64 + (p & 63);
    values[0][d] = __bfloat162float(op.k[t * op.k_stride[0] + b * op.k_stride[1] + g * D + d]);
    values[1][d] = __bfloat162float(op.v[t * op.v_stride[0] + b * op.v_stride[1] + g * D + d]);
    __syncthreads();
    if (d < D / 16) {
        const auto packed  = kv_cache_nvfp4_quantize_group16(values[1] + 16 * d);
        v_codes[2 * d]     = packed.codes_lo;
        v_codes[2 * d + 1] = packed.codes_hi;
        pages.v_scales[row * kGlimmerK8v4ValueScales + d] = packed.scale;
    } else if (const int group = d - D / 16; group < kGlimmerK8v4KeyScales) {
        constexpr int kGroup = D / kGlimmerK8v4KeyScales;
        float top            = 0.0f;
        for (int i = 0; i < kGroup; ++i) top = fmaxf(top, fabsf(values[0][kGroup * group + i]));
        const auto params                                   = kv_cache_int8_quant_params(top);
        k_inverse[group]                                    = params.inverse_scale;
        pages.k_scales[row * kGlimmerK8v4KeyScales + group] = params.scale;
    }
    __syncthreads();
    k_codes[d] = static_cast<std::uint8_t>(
        kv_cache_int8_quant_code(values[0][d], k_inverse[d / (D / kGlimmerK8v4KeyScales)]) + 128);
    __syncthreads();
    if (d < D / 4) {
        std::uint32_t out = 0;
        for (int i = 0; i < 4; ++i)
            out |= static_cast<std::uint32_t>(k_codes[glimmer_k8v4_key_value(d, i)]) << (8 * i);
        reinterpret_cast<std::uint32_t*>(pages.k_codes + row * kGlimmerK8v4KeyBytes)[d] = out;
    } else if (const int word = d - D / 4; word < D / 8) {
        std::uint32_t out = 0;
        for (int i = 0; i < 8; ++i) {
            const int value = glimmer_k8v4_value_value(word, i);
            out |= ((v_codes[value / 8] >> (4 * (value % 8))) & 15U) << (4 * i);
        }
        reinterpret_cast<std::uint32_t*>(pages.v_codes + row * kGlimmerK8v4ValueBytes)[word] = out;
    }
}

// ---------------------------------------------------------------------------------------------
// Split route (calls that divide a query's keys, in up to `most` chunks): one block per (up to
// 8 / Members adjacent columns of a row, chunk, KV head); finish_kernel combines a column's chunks
// in chunk order. The blocks of a chunk are adjacent in the grid, so they run together and find
// its rows in L2.
// ---------------------------------------------------------------------------------------------

template <int Members>
__global__ void __launch_bounds__(kThreads, 1)
    split_kernel(GlimmerAttentionOperands op, GlimmerK8v4Pages pages, int most) {
    constexpr int kColumns = kWarps / Members;
    extern __shared__ __align__(16) unsigned char split_smem[];
    auto& sh = *reinterpret_cast<BlockShared*>(split_smem);
    const Place at(threadIdx.x);
    const int groups = (op.tokens + kColumns - 1) / kColumns; // of a row
    const int b      = blockIdx.x / groups;
    const int t0     = blockIdx.x % groups * kColumns;
    const int chunk  = blockIdx.y;
    const int g      = blockIdx.z;
    const int first  = b * op.tokens + t0;
    const int count  = min(kColumns, op.tokens - t0);
    const int own    = at.warp / Members;
    const int h0     = g * kGlimmerGroup;
    pdl_enter();
    if (own < count)
        load_query<Members>(
            sh, op.q + (static_cast<std::int64_t>(first + own) * op.query_heads + h0) * D, at);
    Rows<Members> rows;
    const std::int32_t* table = pages.block_table + op.rows[b] * pages.table_stride;
    // The columns whose chunks have the same size read the same keys and go together; between
    // adjacent positions the size changes at most once.
    bool live = false;
    for (int from = 0, to = 0; from < count; from = to) {
        const int keys  = glimmer_k8v4_chunk_keys(op.positions[first + from] + 1, most);
        const int begin = chunk * keys;
        int end = begin, own_end = begin;
        for (; to < count; ++to) {
            const int visible = op.positions[first + to] + 1;
            if (glimmer_k8v4_chunk_keys(visible, most) != keys) break;
            const int last = min(begin + keys, visible);
            end            = max(end, last);
            if (to == own) own_end = last;
        }
        attend<Members>(rows, sh, op, pages, table, g, begin, end, own_end, at);
        live = live || own_end > begin;
    }
    if (!live) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const std::int64_t to =
            (static_cast<std::int64_t>(first + own) * op.query_heads + h0 + at.key(i)) * op.slots +
            chunk;
#pragma unroll
        for (int s = 0; s < Rows<Members>::kSums; ++s) {
            const int nd = at.warp % Members * Rows<Members>::kSums + s;
            store_vec(op.partial_o + to * D + 8 * nd + 2 * at.j,
                      make_float2(rows.o[s][2 * i], rows.o[s][2 * i + 1]));
        }
        if (at.warp % Members == 0 && at.j == 0) {
            op.partial_m[to] = rows.m[i];
            op.partial_z[to] = rows.l[i];
        }
    }
}

// One block per (column, query head).
__global__ void __launch_bounds__(D) finish_kernel(GlimmerAttentionOperands op, int most) {
    __shared__ float m[kGlimmerK8v4Blocks], z[kGlimmerK8v4Blocks];
    const int column = blockIdx.x;
    const int h      = blockIdx.y;
    const int d      = threadIdx.x;
    pdl_enter();
    const int b = column / op.tokens, t = column % op.tokens;
    const int chunks         = glimmer_k8v4_chunks(op.positions[column] + 1, most);
    const std::int64_t row   = static_cast<std::int64_t>(column) * op.query_heads + h;
    const std::int64_t first = row * op.slots;
    if (d < chunks) {
        m[d] = op.partial_m[first + d];
        z[d] = op.partial_z[first + d];
    }
    __syncthreads();
    float top = -INFINITY;
    for (int c = 0; c < chunks; ++c) top = fmaxf(top, m[c]);
    float acc = 0.0f, sum = 0.0f;
#pragma unroll 8
    for (int c = 0; c < chunks; ++c) {
        const float weight = exp2_ftz(__fsub_rn(m[c], top));
        acc                = __fmaf_rn(weight, op.partial_o[(first + c) * D + d], acc);
        sum                = __fmaf_rn(weight, z[c], sum);
    }
    const __nv_bfloat16* gate = gate_row(op, t, b, h);
    op.out[row * D + d] =
        output_value(__fmul_rn(__fdiv_rn(acc, sum), kDecode), gate != nullptr ? gate + d : nullptr);
}

// ---------------------------------------------------------------------------------------------
// Flash route (longer calls, B = 1): one block per (8 adjacent columns, KV head) over all their
// keys, the columns with most keys first.
// ---------------------------------------------------------------------------------------------

__global__ void __launch_bounds__(kThreads, 1)
    flash_kernel(GlimmerAttentionOperands op, GlimmerK8v4Pages pages) {
    extern __shared__ __align__(16) unsigned char flash_smem[];
    auto& sh = *reinterpret_cast<BlockShared*>(flash_smem);
    const Place at(threadIdx.x);
    const int g      = blockIdx.y;
    const int h0     = g * kGlimmerGroup;
    const int first  = ((op.tokens - 1) / kWarps - blockIdx.x) * kWarps;
    const int count  = min(kWarps, op.tokens - first);
    const int column = first + at.warp;
    const bool live  = at.warp < count;
    int end          = 0;
    for (int i = 0; i < count; ++i) end = max(end, op.positions[first + i] + 1);
    if (live)
        load_query<1>(sh, op.q + (static_cast<std::int64_t>(column) * op.query_heads + h0) * D, at);
    Rows<1> rows;
    attend<1>(rows, sh, op, pages, pages.block_table + op.rows[0] * pages.table_stride, g, 0, end,
              live ? op.positions[column] + 1 : 0, at);
    if (!live) return;
    const __nv_bfloat16* gate = gate_row(op, column, 0, 0);
#pragma unroll
    for (int nd = 0; nd < Rows<1>::kSums; ++nd)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const std::int64_t to =
                static_cast<std::int64_t>(h0 + at.key(e / 2)) * D + nd * 8 + at.j * 2 + e % 2;
            op.out[static_cast<std::int64_t>(column) * op.query_heads * D + to] =
                output_value(__fmul_rn(__fdiv_rn(rows.o[nd][e], rows.l[e / 2]), kDecode),
                             gate != nullptr ? gate + to : nullptr);
        }
}

template <int Members>
void launch_split(const GlimmerAttentionOperands& op, const GlimmerK8v4Pages& pages, int most,
                  cudaStream_t stream) {
    static FuncAttrPerDevice attribute;
    attribute.ensure(split_kernel<Members>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                     static_cast<int>(sizeof(BlockShared)));
    constexpr int kColumns = kWarps / Members;
    const int groups       = (op.tokens + kColumns - 1) / kColumns * op.batch;
    launch_maybe_dependent(op.tokens <= kDependentLaunchMaxTokens,
                           dim3(static_cast<unsigned>(groups), static_cast<unsigned>(op.slots),
                                static_cast<unsigned>(op.kv_heads)),
                           dim3(kThreads), sizeof(BlockShared), stream, split_kernel<Members>, op,
                           pages, most);
}

} // namespace

void glimmer_attention_k8v4_launch(const GlimmerAttentionOperands& op,
                                   const GlimmerK8v4Pages& pages, int max_chunks,
                                   cudaStream_t stream) {
    const int columns    = op.tokens * op.batch;
    const bool dependent = op.tokens <= kDependentLaunchMaxTokens;
    launch_maybe_dependent(dependent,
                           dim3(static_cast<unsigned>(columns), static_cast<unsigned>(op.kv_heads)),
                           dim3(D), 0, stream, append_kernel, op, pages);
    if (max_chunks > 1) {
        if (op.tokens == 1)
            launch_split<8>(op, pages, max_chunks, stream);
        else if (op.tokens == 2)
            launch_split<4>(op, pages, max_chunks, stream);
        else if (op.tokens <= 4)
            launch_split<2>(op, pages, max_chunks, stream);
        else
            launch_split<1>(op, pages, max_chunks, stream);
        launch_maybe_dependent(
            dependent, dim3(static_cast<unsigned>(columns), static_cast<unsigned>(op.query_heads)),
            dim3(D), 0, stream, finish_kernel, op, max_chunks);
        return;
    }
    static FuncAttrPerDevice attribute;
    attribute.ensure(flash_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                     static_cast<int>(sizeof(BlockShared)));
    flash_kernel<<<dim3((op.tokens + kWarps - 1) / kWarps, op.kv_heads), kThreads,
                   sizeof(BlockShared), stream>>>(op, pages);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
