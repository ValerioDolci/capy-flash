#pragma once

// The wide residual: the embedding widened to the three streams, the fused write-then-read steps
// (ops::wide_residual_step) and the readout. Member definitions of Forward (execution/forward.h),
// included only by forward.cpp.

#include "ninfer/ops/scatter.h"
#include "models/mistral5/execution/forward.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/wide_residual.h"

#include <vector>

namespace ninfer::models::mistral5::execution {

template <class Arena>
void Forward<Arena>::embed(const RankTensors& ids, Residual& residual) {
    const std::int32_t T = columns();
    auto scopes          = std::array<std::optional<typename Arena::Scope>, 2>{};
    for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
    RankTensors e = alloc(DType::BF16, {hidden(), T});
    if constexpr (kExecute) {
        each([&](int r) {
            ops::embedding(ids[at(r)], parameters(r).text.token_embedding, e[at(r)], s(r));
            const ForwardColumns& c = r_[at(r)].columns;
            if (c.image_rows != nullptr) {
                // The image's merged embeddings take its columns (each rank its own copy).
                ops::scatter(*c.image_rows, *c.image_columns, e[at(r)], s(r));
            }
            ops::wide_residual_init(e[at(r)], residual.streams[at(r)], s(r));
        });
    } else {
        (void)ids;
    }
}

template <class Arena>
auto Forward<Arena>::attention_read(std::size_t b, RankTensors& out) const -> Read {
    Read read;
    for (int r = 0; r < width_; ++r) {
        read.logit[at(r)] = &block(r, b).attn_conn.read;
        read.norm[at(r)]  = &block(r, b).attn_norm;
    }
    read.out = &out;
    return read;
}

template <class Arena>
auto Forward<Arena>::shortcut_read(std::size_t b, RankTensors& out) const -> Read {
    Read read;
    for (int r = 0; r < width_; ++r) {
        const auto& moe   = *block(r, b).moe;
        read.logit[at(r)] = &*moe.shortcut_read;
        read.norm[at(r)]  = &moe.shortcut_norm;
    }
    read.out = &out;
    return read;
}

template <class Arena>
auto Forward<Arena>::ffn_read(std::size_t b, RankTensors& out) const -> Read {
    Read read;
    for (int r = 0; r < width_; ++r) {
        read.logit[at(r)] = &block(r, b).ffn_conn->read;
        read.norm[at(r)]  = &block(r, b).ffn_norm;
    }
    read.out = &out;
    return read;
}

template <class Arena>
void Forward<Arena>::set_pending(Residual& residual, std::size_t b, const RankTensors& u0,
                                 const RankTensors* u1, bool ffn) {
    Pending pending;
    pending.u0     = u0;
    pending.second = u1 != nullptr;
    if (u1 != nullptr) { pending.u1 = *u1; }
    for (int r = 0; r < width_; ++r) {
        pending.connection[at(r)] = ffn ? &*block(r, b).ffn_conn : &block(r, b).attn_conn;
    }
    pending.block    = static_cast<std::int32_t>(b);
    pending.ffn      = ffn;
    residual.pending = pending;
}

template <class Arena>
void Forward<Arena>::step(Residual& residual, const Read& first, const Read* second) {
    if constexpr (kExecute) {
        const float eps = config_.rms_norm_eps;
        each([&](int r) {
            std::vector<ops::WideRead> reads;
            reads.push_back({*first.logit[at(r)], *first.norm[at(r)], (*first.out)[at(r)]});
            if (second != nullptr) {
                reads.push_back(
                    {*second->logit[at(r)], *second->norm[at(r)], (*second->out)[at(r)]});
            }
            if (residual.pending) {
                const Pending& p = *residual.pending;
                const ops::WideWrite write{p.connection[at(r)]->write, p.connection[at(r)]->retain};
                ops::wide_residual_step(residual.streams[at(r)], &p.u0[at(r)],
                                        p.second ? &p.u1[at(r)] : nullptr, &write, reads, eps,
                                        s(r));
            } else {
                ops::wide_residual_step(residual.streams[at(r)], nullptr, nullptr, nullptr, reads,
                                        eps, s(r));
            }
        });
        if (residual.pending) {
            const Pending& p = *residual.pending;
            tap(static_cast<std::size_t>(p.block), p.ffn ? "S_out" : "S_mid", 0,
                residual.streams[0]);
        }
        // S after the written block (the reads leave it unchanged).
        ForwardTaps* taps = state(0).taps;
        if (residual.pending && taps != nullptr && taps->wants(residual.pending->block)) {
            const ScopedCurrentDevice device(r_[0].device);
            taps->hidden(residual.pending->block, residual.streams[0], c(0).first_position, s(0));
        }
    } else {
        (void)first;
        (void)second;
    }
    residual.pending.reset();
}

template <class Arena>
void Forward<Arena>::readout(Residual& residual, RankTensors& x_final) {
    Read read;
    for (int r = 0; r < width_; ++r) {
        read.logit[at(r)] = &parameters(r).text.readout;
        read.norm[at(r)]  = &parameters(r).text.final_norm;
    }
    read.out = &x_final;
    step(residual, read, nullptr);
    if constexpr (kExecute) {
        if (ForwardTaps* taps = state(0).taps; taps != nullptr) {
            const ScopedCurrentDevice device(r_[0].device);
            taps->final_hidden(x_final[0], c(0).first_position, s(0));
        }
    }
}

} // namespace ninfer::models::mistral5::execution
