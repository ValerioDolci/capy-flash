#pragma once

// The tp 2 decode L2 prefetch hints of a block's exchanges (execution/tp2/exchange_prefetch.h).
// Member definitions of Forward (execution/forward.h), included only by forward.cpp.

#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/tp2/exchange_prefetch.h"

namespace ninfer::models::mistral5::execution {

template <class Arena>
std::size_t Forward<Arena>::exchange_bytes() const {
    return static_cast<std::size_t>(hidden()) * static_cast<std::size_t>(columns()) * 2;
}

template <class Arena>
std::size_t Forward<Arena>::exchange_prefetch() const {
    if constexpr (kExecute) {
        if (width_ == 2 && !c(0).prefill) {
            return exchange_prefetch_budget(*tp_.events, *tp_.execution, exchange_bytes());
        }
    }
    return 0;
}

template <class Arena>
void Forward<Arena>::stage_prefetch(const std::array<ExchangePrefetch, 2>& hint) {
    if constexpr (kExecute) {
        stage_exchange_prefetch(*tp_.events, *tp_.execution, exchange_bytes(), hint);
    } else {
        (void)hint;
    }
}

template <class Arena>
std::size_t Forward<Arena>::append_mixer_input(int r, std::size_t b, std::size_t bytes,
                                               ExchangePrefetch& out) const {
    if (b >= config_.blocks.size()) {
        // The head's screen reads the high plane first (ops::head_f32_screened).
        return append_prefetch_codes(parameters(r).text.output_head.weight, bytes, out);
    }
    const BlockParameters& p = block(r, b);
    if (p.gdp) { return append_prefetch_prefix(p.gdp->input.weight, bytes, out); }
    if (!p.attention) { return 0; }
    // The query and K/V projections read the same input one after the other.
    const std::size_t query = append_prefetch_prefix(p.attention->query.weight, bytes, out);
    return query + append_prefetch_prefix(p.attention->kv.weight, bytes - query, out);
}

template <class Arena>
auto Forward<Arena>::mixer_hint(std::size_t b, std::size_t bytes) const
    -> std::array<ExchangePrefetch, 2> {
    std::array<ExchangePrefetch, 2> hint;
    for (int r = 0; r < width_; ++r) {
        const BlockParameters& p = block(r, b);
        if (p.moe) {
            (void)append_prefetch_prefix(p.moe->shared_up.weight, bytes, hint[at(r)]);
        } else if (p.dense) {
            (void)append_prefetch_prefix(p.dense->up.weight, bytes, hint[at(r)]);
        } else {
            (void)append_mixer_input(r, b + 1, bytes, hint[at(r)]);
        }
    }
    return hint;
}

template <class Arena>
auto Forward<Arena>::ffn_hint(std::size_t b, std::size_t bytes) const
    -> std::array<ExchangePrefetch, 2> {
    std::array<ExchangePrefetch, 2> hint;
    for (int r = 0; r < width_; ++r) {
        const BlockParameters& p = block(r, b);
        ExchangePrefetch& out    = hint[at(r)];
        std::size_t left         = bytes;
        if (p.moe) {
            // Up to half the L2, the latent up projection first (the GEMM right after the join).
            // The hint rides on the exchange X2 shares with X1 (pairs_exchange), after the join's
            // wait for the host's experts; without the pair on X2 alone, before that wait.
            left = std::max(bytes, half_l2_bytes(r_[at(r)].device));
            left -= append_prefetch_prefix(p.moe->up.weight, left, out);
        }
        (void)append_mixer_input(r, b + 1, left, out);
    }
    return hint;
}

} // namespace ninfer::models::mistral5::execution
