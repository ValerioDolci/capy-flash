#pragma once

// ninfer::ops::detail::gated_delta_product::chunked - the chunked prefill route of
// gated_delta_product.
//
// A chunk is 16 tokens, that is 48 Householder sub-steps s = 3 tau + j: the decay of token tau
// applies at its first sub-step, the query reads after its third. Within a chunk the sub-steps
// follow the WY form of the gated delta rule (flash-linear-attention, MIT: chunk.py,
// chunk_scaled_dot_kkt.py, solve_tril.py of the reference fork's
// vllm/third_party/flash_linear_attention/ops @ 16916ca), with Gamma_s = exp(G_tau(s)) the decay
// accumulated over the chunk's tokens up to s and r_s = 1 / ||k_s|| (eps as the Op):
//   L[s][p] = beta_s r_s r_p (Gamma_s / Gamma_p) k_s . k_p          (p < s)
//   A       = (I + L)^-1 diag(beta)
//   U       = A (V - diag(Gamma r) K S^T)                         (the applied updates)
//   out_tau = Gamma_tau / ||q_tau|| / sqrt(128) S q_tau + sum_{p <= 3 tau + 2} M[tau][p] U_p
//   S      <- Gamma_last S + U^T diag(Gamma_last / Gamma r) K
// with K and Q the raw (unnormalized) BF16 rows and M[tau][p] = (Gamma_tau / Gamma_p) r_p q_tau .
// k_p / ||q_tau|| / sqrt(128). prepare.cu builds one Packet per (chunk, head) in parallel;
// recurrence.cu carries the FP32 state of a value stripe through the chunks of one head.
//
// The chunks run in pieces, each a packet kernel and then the recurrence over its chunks. The
// packets of piece i + 1 are a programmatic dependent of the recurrence of piece i: they read only
// the inputs, write their own packets and run on the SMs the recurrence leaves free, while the
// recurrence of piece i + 1 starts after both, from the state piece i published. No kernel waits on
// another's data; one packet CTA per dependent piece waits on the earlier recurrence's completion,
// so that each recurrence follows the previous one. A single piece is the plain sequence.

#include "core/device.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::detail::gated_delta_product::chunked {

inline constexpr int kChunkTokens = 16;
inline constexpr int kChunkSteps  = 48;
inline constexpr int kSolveBlocks = 12; // (m-tile i, k8 block kb) with kb <= 2i + 1
inline constexpr int kReadBlocks  = 6;  // k8 blocks of the 16 x 48 readout matrix

// Public prefill widths at or above this take the chunked route.
inline constexpr std::int32_t kMinTokens = 4;

// Per (chunk, head). X = (I + L)^-1 and M are stored as FP16 m16n8k8 A fragments, lane-major
// (both bounded: |M| <= 128^-1/2, X the inverse of a unit triangular WY factor):
// solve[i (i + 1) + kb][lane] = {X[16i+g][8kb+t], X[16i+g+8][8kb+t], X[16i+g][8kb+t+4],
// X[16i+g+8][8kb+t+4]} with g = lane / 4, t = lane % 4; read[kb][lane] likewise for M. The
// recurrence widens them exactly to TF32 and applies A = X diag(beta) as beta on the residual.
struct alignas(256) Packet {
    uint2 solve[kSolveBlocks][32];
    uint2 read[kReadBlocks][32];
    float beta[kChunkSteps];
    float prediction[kChunkSteps]; // Gamma_s r_s
    float update[kChunkSteps];     // Gamma_last / Gamma_s r_s
    float readout[kChunkTokens];   // Gamma_tau / ||q_tau|| / sqrt(128)
    float decay;                   // Gamma_last
    float unused[31];
};

static_assert(sizeof(Packet) == 5376);

struct Arguments {
    const __nv_bfloat16* q = nullptr; // [128,H,T]
    const __nv_bfloat16* k = nullptr; // [128,3,H,T]
    const __nv_bfloat16* v = nullptr; // [64,3,H,T]
    const __nv_bfloat16* a = nullptr; // [H,T]
    const __nv_bfloat16* b = nullptr; // [3,H,T]
    const float* a_log     = nullptr; // [H]
    const float* dt_bias   = nullptr; // [H]
    const float* state_in  = nullptr; // [128,64,H]
    float* state_out       = nullptr; // [128,64,H]
    __nv_bfloat16* out     = nullptr; // [64,H,T]
    Packet* packets        = nullptr; // [chunks * H], index chunk * H + head
    std::int32_t heads     = 0;
    std::int32_t tokens    = 0;
    std::int32_t begin     = 0; // chunks [begin, end) of one launch
    std::int32_t end       = 0;
};

__host__ __device__ constexpr std::int32_t chunk_count(std::int32_t tokens) noexcept {
    return (tokens + kChunkTokens - 1) / kChunkTokens;
}

// True when a prefill of `tokens` columns takes this route.
[[nodiscard]] bool takes_route(std::int32_t tokens) noexcept;

// Workspace (the packets) for every T up to max_tokens; zero when none of them takes this route.
[[nodiscard]] std::size_t workspace_bytes(std::int32_t heads, std::int32_t max_tokens) noexcept;

// Every piece of the call, stream ordered; `args.packets` points at workspace_bytes(heads, tokens)
// bytes and `begin`, `end` are set per piece.
void launch(const Arguments& args, DeviceExecutionView execution);

// Test hooks. Route: 0 = the width rule, 1 = chunked at every width, 2 = never chunked.
// Value tile: 0 = the launch rule, else 2 or 4 n-tiles of 8 values per CTA. Pieces: 0 = the launch
// rule, else that many. Every tile and piece count computes the same bits.
void force_route_for_test(int route) noexcept;
void force_value_tile_for_test(int n_tiles) noexcept;
void force_pieces_for_test(int pieces) noexcept;

} // namespace ninfer::ops::detail::gated_delta_product::chunked
