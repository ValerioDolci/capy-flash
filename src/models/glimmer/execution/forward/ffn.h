#pragma once

// The SwiGLU FFN of a layer over each rank's half of the width at tp 2:
//
//   G = W h: one Linear over the stacked gate | up rows (AllowA4 past the decode widths)
//   u = silu(G.gate) * G.up
//   z = Wdown u: one Linear, or at tp 2 row-parallel with one BF16 all-reduce
//
// Where the Ops register a rank's projections (the tp 2 halves), up to kFusedGateUpColumns columns
// the first two steps are one linear_swiglu, past them the last two are one swiglu_linear (whose A4
// quantizer forms u); either way with the bits of the Linear, silu_mul and the Linear. Otherwise
// they are the three Ops. A LoRA adapter of the gate|up projection corrects G before anything reads
// it, so the decode widths then run the three Ops too.
//
// Member definitions of Forward (forward.h), included only by forward.cpp.

#include "models/glimmer/execution/forward.h"

#include "ninfer/ops/linear_swiglu.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/swiglu_linear.h"

#include <algorithm>
#include <utility>

namespace ninfer::models::glimmer::execution {

// The decode and verification widths, at which the FFN's projections are A16: the SwiGLU goes into
// the gate|up projection's epilogue. Past them the down projection quantizes its input to A4.
inline constexpr std::int32_t kFusedGateUpColumns = 16;

template <class Arena>
void Forward<Arena>::ffn(std::uint32_t l, const RankTensors& h, RankTensors& z) {
    const auto F    = static_cast<std::int32_t>(rc().intermediate_size);
    const auto held = scopes();
    const std::array<const LinearParameters*, 2> down{
        &layer(0, l).ffn_down, width_ == 2 ? &layer(1, l).ffn_down : nullptr};
    const Weight& wd     = down[0]->weight;
    const auto down_lora = lora(l, &LayerLora::ffn_down);
    if constexpr (!kExecute) {
        // The decode widths' separate Ops under an adapter hold more buffers per column than the
        // wide route: planned at their widest too.
        if (T_ > kFusedGateUpColumns && layer(0, l).lora.ffn_input.present()) {
            const std::int32_t wide = std::exchange(T_, kFusedGateUpColumns);
            ffn(l, h, z);
            T_ = wide;
        }
    }
    if (T_ > kFusedGateUpColumns && ops::swiglu_linear_registered(wd.qtype, wd.n, wd.k)) {
        auto G = alloc(DType::BF16, {2 * F, T_});
        each([&](int r) {
            const auto& p = layer(r, l);
            linear(r, h[at(r)], p.ffn_input, ops::decode_policy(p.ffn_input.policy), G[at(r)]);
            lora_add(r, h[at(r)], p.lora.ffn_input, G[at(r)]);
        });
        row_parallel_swiglu(G, down, down[0]->policy, down_lora, z);
        return;
    }
    auto u = alloc(DType::BF16, {F, T_});
    each([&](int r) {
        const auto& p                  = layer(r, l);
        const Weight& w                = p.ffn_input.weight;
        const ops::LinearPolicy policy = ops::decode_policy(p.ffn_input.policy);
        if (!p.lora.ffn_input.present() && ops::linear_swiglu_registered(w.qtype, w.n, w.k)) {
            if constexpr (kExecute) {
                ops::linear_swiglu(h[at(r)], w, u[at(r)], policy, work(r), s(r));
            } else {
                reserve(ops::linear_swiglu_workspace_capacity_bytes(
                            w.qtype, w.n, w.k, policy, 1,
                            std::max(bounds_.max_tokens, bounds_.max_rows)),
                        r);
            }
            return;
        }
        auto scope = work(r).scope();
        Tensor G   = work(r).alloc(DType::BF16, {2 * F, T_});
        linear(r, h[at(r)], p.ffn_input, policy, G);
        lora_add(r, h[at(r)], p.lora.ffn_input, G);
        if constexpr (kExecute) {
            ops::silu_mul(G.slice(0, 0, F), G.slice(0, F, F), u[at(r)], s(r));
        }
    });
    row_parallel(u, down, down[0]->policy, down_lora, z);
}

} // namespace ninfer::models::glimmer::execution
