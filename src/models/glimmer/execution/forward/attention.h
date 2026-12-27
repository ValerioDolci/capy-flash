#pragma once

// The gated attention of a layer over each rank's heads (16/1 of 32/2 at tp 2):
//
//   P        = W h: one Linear over the stacked query | key | value | gate rows
//   q', k'   = glimmer_qk_prep(P.q, P.k): unweighted norm per head, q scaled by qk_scale, BF16,
//              NEOX rotation at the position on the rotated (local) layers
//   o        = glimmer_local_attention (the layer's ring, window) or glimmer_global_attention
//              (the layer's pages, causal; glimmer_global_attention_k8v4 on K8V4 pages), gated by
//              sigmoid(P.gate); v and the gate are read in place from P
//   y        = Wo o: one Linear, or at tp 2 row-parallel with one BF16 all-reduce
//
// Member definitions of Forward (forward.h), included only by forward.cpp.

#include "models/glimmer/execution/forward.h"

#include "ninfer/ops/glimmer_attention.h"
#include "ninfer/ops/glimmer_attention_k8v4.h"

#include <algorithm>
#include <cmath>

namespace ninfer::models::glimmer::execution {

// Rows [row, row + heads * D) of the projection output P [N, T*B], viewed as {D, heads, T, B}:
// contiguous heads within a column, P's column stride.
inline Tensor head_rows(const Tensor& P, std::int32_t row, std::int32_t heads, std::int32_t D,
                        std::int32_t T, std::int32_t B) {
    Tensor out = P;
    out.data   = static_cast<std::byte*>(P.data) + std::size_t(row) * 2;
    out.ne[0]  = D;
    out.ne[1]  = heads;
    out.ne[2]  = T;
    out.ne[3]  = B;
    out.nb[0]  = 2;
    out.nb[1]  = 2 * std::int64_t(D);
    out.nb[2]  = P.nb[1];
    out.nb[3]  = P.nb[1] * T;
    return out;
}

template <class Arena>
void Forward<Arena>::attention(std::uint32_t l, const RankTensors& h, RankTensors& y) {
    const auto held = scopes();
    const auto qw   = static_cast<std::int32_t>(rc().query_width());
    auto o          = alloc(DType::BF16, {qw, T_});
    each([&](int r) { attention_rank(l, r, h[at(r)], o[at(r)]); });
    row_parallel(
        o, {&layer(0, l).attention_output, width_ == 2 ? &layer(1, l).attention_output : nullptr},
        layer(0, l).attention_output.policy, lora(l, &LayerLora::attention_output), y);
}

template <class Arena>
void Forward<Arena>::attention_rank(std::uint32_t l, int r, const Tensor& h, Tensor& o) {
    const TextConfig& c  = rc();
    const auto& p        = layer(r, l);
    const bool global    = c.global(l);
    const auto D         = static_cast<std::int32_t>(c.head_dim);
    const auto Hq        = static_cast<std::int32_t>(c.num_attention_heads);
    const auto Hkv       = static_cast<std::int32_t>(c.num_key_value_heads);
    const std::int32_t C = T_;
    const std::int32_t B = B_;
    const std::int32_t T = C / B;
    const auto rows      = static_cast<std::int32_t>(c.attention_input_width());
    auto scope           = work(r).scope();
    Tensor P             = work(r).alloc(DType::BF16, {rows, C});
    Tensor q             = work(r).alloc(DType::BF16, {D, Hq, C});
    Tensor k             = work(r).alloc(DType::BF16, {D, Hkv, C});
    linear(r, h, p.attention_input, p.attention_input.policy, P);
    lora_add(r, h, p.lora.attention_input, P);

    const ops::AttentionHeadGeometry geometry{D, Hq, Hkv};
    const float scale = 1.0F / std::sqrt(static_cast<float>(D));
    if constexpr (kExecute) {
        const Tensor& positions = *r_[at(r)].positions;
        const Tensor rotation   = c.rotary[l] ? text(r).inv_freq : Tensor{};
        ops::glimmer_qk_prep(head_rows(P, 0, Hq, D, C, 1), head_rows(P, Hq * D, Hkv, D, C, 1),
                             positions, rotation, c.qk_scale, c.rms_norm_eps, q, k, s(r));
        const Tensor q4    = q.view({D, Hq, T, B});
        const Tensor k4    = k.view({D, Hkv, T, B});
        const Tensor v4    = head_rows(P, (Hq + Hkv) * D, Hkv, D, T, B);
        const Tensor g4    = head_rows(P, (Hq + 2 * Hkv) * D, Hq, D, T, B);
        const Tensor pos   = positions.view({T, B});
        Tensor o4          = o.view({D, Hq, T, B});
        const KvState& st  = state(r);
        const Tensor lanes = B == 1 ? st.row() : st.rows(B);
        if (global && st.layout().storage == kKvStateK8v4) {
            ops::glimmer_global_attention_k8v4(
                q4, k4, v4, &g4, pos, lanes, geometry, scale, st.k8v4_pages(l),
                {min_keys_, max_keys_, route_tokens_}, work(r), o4, s(r));
        } else if (global) {
            ops::glimmer_global_attention(q4, k4, v4, &g4, pos, lanes, geometry, scale, st.pages(l),
                                          {min_keys_, max_keys_, route_tokens_}, work(r), o4, s(r));
        } else {
            ops::glimmer_local_attention(q4, k4, v4, &g4, pos, lanes, geometry, scale,
                                         static_cast<std::int32_t>(c.sliding_window), st.ring(l),
                                         work(r), o4, s(r));
        }
    } else {
        // Every width the forward runs: one row of up to max_tokens columns, or b of up to max_rows
        // rows of one column or of as many as max_row_columns holds.
        const std::int32_t rows_max = std::min(bounds_.max_rows, 8);
        const auto row_columns      = [&](std::int32_t b) {
            return std::max(1, bounds_.max_row_columns / b);
        };
        std::size_t bytes = 0;
        if (global) {
            const ops::GlimmerAttentionEnvelope envelope{1, bounds_.max_context};
            const auto need = bounds_.kv_storage == kKvStateK8v4
                                  ? ops::glimmer_global_attention_k8v4_workspace_bytes
                                  : ops::glimmer_global_attention_workspace_bytes;
            bytes           = need(geometry, envelope, 1, 1, bounds_.max_tokens);
            for (std::int32_t b = 2; b <= rows_max; ++b) {
                bytes = std::max(bytes, need(geometry, envelope, b, 1, row_columns(b)));
            }
        } else {
            bytes =
                ops::glimmer_local_attention_workspace_bytes(geometry, 1, 1, bounds_.max_tokens);
            for (std::int32_t b = 2; b <= rows_max; ++b) {
                bytes = std::max(bytes, ops::glimmer_local_attention_workspace_bytes(
                                            geometry, b, 1, row_columns(b)));
            }
        }
        reserve(bytes, r);
    }
}

} // namespace ninfer::models::glimmer::execution
