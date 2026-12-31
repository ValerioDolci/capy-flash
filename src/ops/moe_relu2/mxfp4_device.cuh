#pragma once

// The GPU decode of mxfp4_e2m1_g32_ue8m0 (ops/moe_relu2/mxfp4.h) and the BF16 tensor-core product
// of the relu² expert kernels.
//
// K order of a product. A 128-column chunk q of a weight row holds the scale groups G = 4q + t
// (t = 0..3), 16 code bytes each. In mma.m16n8k16 the k slots {2t, 2t+1, 2t+8, 2t+9} belong to the
// lanes with lane % 4 = t; step s (0..7) of the chunk gives them the columns 32G + 4s + {0, 1, 2,
// 3} of the weights and of the activations alike. Every column of the chunk enters once, and each
// lane reads one 16-byte code vector per row and the 32 consecutive activations of its group: the
// dot product of the natural order, accumulated in this one.

#include "ops/moe_relu2/mxfp4.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace ninfer::ops::detail::relu2 {

__device__ __forceinline__ std::uint32_t prmt(std::uint32_t a, std::uint32_t b,
                                              std::uint32_t selector) {
    std::uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(selector));
    return out;
}

// 2^(s - 127) in both halves of a BF16 pair: a normal BF16 number for every admitted scale.
__device__ __forceinline__ std::uint32_t scale_pair(std::uint32_t s) {
    return (s << 7) | (s << 23);
}

// Product of two BF16 pairs, exact when both products are normal BF16 numbers.
__device__ __forceinline__ std::uint32_t bf16x2_mul(std::uint32_t a, std::uint32_t b) {
    std::uint32_t out;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

// Codes 0..3 (the nibbles of the low 16 bits of `w`) as two BF16 pairs of their E2M1 values: the
// magnitude bytes by table (mxfp4::kE2m1High / kE2m1Low), the sign bits moved to the high bytes.
__device__ __forceinline__ void e2m1x4(std::uint32_t w, std::uint32_t& p01, std::uint32_t& p23) {
    constexpr auto kHigh0     = static_cast<std::uint32_t>(mxfp4::kE2m1High);
    constexpr auto kHigh1     = static_cast<std::uint32_t>(mxfp4::kE2m1High >> 32);
    constexpr auto kLow0      = static_cast<std::uint32_t>(mxfp4::kE2m1Low);
    constexpr auto kLow1      = static_cast<std::uint32_t>(mxfp4::kE2m1Low >> 32);
    const std::uint32_t index = w & 0x7777U;
    // Bytes 0, 1 of the spread are byte 0 of w (signs of codes 0, 1 at bits 3, 7), bytes 2, 3 its
    // byte 1 (codes 2, 3): bit 3 of bytes 0 and 2 moves to bit 7, bit 7 of bytes 1 and 3 stays.
    const std::uint32_t spread = prmt(w & 0x8888U, 0, 0x1100);
    const std::uint32_t sign   = ((spread << 4) & 0x00800080U) | (spread & 0x80008000U);
    const std::uint32_t high   = prmt(kHigh0, kHigh1, index) | sign;
    const std::uint32_t low    = prmt(kLow0, kLow1, index);
    p01                        = prmt(low, high, 0x5140);
    p23                        = prmt(low, high, 0x7362);
}

// The eight codes of `w` (elements 2p and 2p + 1 in out[p]) times the scale pair: the exact
// weights, bit for bit mxfp4::bf16_bits (the table, then 2^(s - 127) on the nonzero codes).
__device__ __forceinline__ void mxfp4x8(std::uint32_t w, std::uint32_t scale,
                                        std::uint32_t (&out)[4]) {
    e2m1x4(w, out[0], out[1]);
    e2m1x4(w >> 16, out[2], out[3]);
#pragma unroll
    for (int p = 0; p < 4; ++p) { out[p] = bf16x2_mul(out[p], scale); }
}

// The E2M1 values of the eight codes of `w` in FP32: the magnitude bytes by table, the signs (bit 7
// of the bytes of w for odd codes, of w << 4 for even ones) into the high bytes.
__device__ __forceinline__ void e2m1_f32x8(std::uint32_t w, float (&out)[8]) {
    constexpr auto kHigh0       = static_cast<std::uint32_t>(mxfp4::kE2m1High);
    constexpr auto kHigh1       = static_cast<std::uint32_t>(mxfp4::kE2m1High >> 32);
    constexpr auto kLow0        = static_cast<std::uint32_t>(mxfp4::kE2m1Low);
    constexpr auto kLow1        = static_cast<std::uint32_t>(mxfp4::kE2m1Low >> 32);
    const std::uint32_t indices = w & 0x77777777U;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        // Selector of the bytes (a0, b0, a1, b1) or (a2, b2, a3, b3) of two words a and b.
        const std::uint32_t both  = half == 0 ? 0x5140U : 0x7362U;
        const std::uint32_t index = half == 0 ? indices : indices >> 16;
        const std::uint32_t signs = prmt(w << 4, w, both) & 0x80808080U;
        const std::uint32_t high  = prmt(kHigh0, kHigh1, index) | signs;
        const std::uint32_t low   = prmt(kLow0, kLow1, index);
        const std::uint32_t p01 = prmt(low, high, 0x5140), p23 = prmt(low, high, 0x7362);
        out[4 * half]     = __uint_as_float(p01 << 16);
        out[4 * half + 1] = __uint_as_float(p01 & 0xFFFF0000U);
        out[4 * half + 2] = __uint_as_float(p23 << 16);
        out[4 * half + 3] = __uint_as_float(p23 & 0xFFFF0000U);
    }
}

// 2^(s - 127) in FP32 for the scale word s in byte `i` of `words`.
__device__ __forceinline__ float scale_f32(std::uint32_t words, int i) {
    const std::uint32_t at = i < 3 ? words << (23 - 8 * i) : words >> 1;
    return __uint_as_float(at & 0x7F800000U);
}

// d += A . B over one k16 step, BF16 operands, FP32 accumulation.
__device__ __forceinline__ void mma_bf16(float (&d)[4], std::uint32_t a0, std::uint32_t a1,
                                         std::uint32_t a2, std::uint32_t a3, std::uint32_t b0,
                                         std::uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
                 "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// h = BF16(relu(16 tanh(a / 16))^2), evaluated in FP32 (a / 16 and the factor 16 are exact).
__device__ __forceinline__ std::uint16_t relu2_bf16(float a) {
    const float capped = fmaxf(16.0F * tanhf(a * 0.0625F), 0.0F);
    return __bfloat16_as_ushort(__float2bfloat16_rn(capped * capped));
}

// One 128-column chunk of a 16-row tile against one n8 column tile: `row_g` / `row_g8` are the
// lane's code vectors of rows g and g + 8 (group 4q + lane % 4), `scale_g` / `scale_g8` their
// scale words, `b` the 32 activations of that group for column g of the tile (BF16 pairs).
__device__ __forceinline__ void chunk_product(float (&d)[4], const uint4& row_g,
                                              const uint4& row_g8, std::uint32_t scale_g,
                                              std::uint32_t scale_g8, const uint4 (&b)[4]) {
    const std::uint32_t sg = scale_pair(scale_g), sg8 = scale_pair(scale_g8);
    const std::uint32_t wg[4]  = {row_g.x, row_g.y, row_g.z, row_g.w};
    const std::uint32_t wg8[4] = {row_g8.x, row_g8.y, row_g8.z, row_g8.w};
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        std::uint32_t pg[4], pg8[4];
        mxfp4x8(wg[v], sg, pg);
        mxfp4x8(wg8[v], sg8, pg8);
        mma_bf16(d, pg[0], pg8[0], pg[1], pg8[1], b[v].x, b[v].y);
        mma_bf16(d, pg[2], pg8[2], pg[3], pg8[3], b[v].z, b[v].w);
    }
}

} // namespace ninfer::ops::detail::relu2
