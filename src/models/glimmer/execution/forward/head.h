#pragma once

// The output head: from hn = rmsnorm(x, final_norm) in BF16 (a scale without offset, computed by
// the last layer's residual step); over the last `logit_columns` columns each rank computes its
// rows of the padded vocabulary with glimmer_head's capped FP32 epilogue (cap * tanh(m a / cap),
// rows past the vocabulary -inf); at tp 2 rank 0 gathers both ranks' FP32 rows (concat_rows_rank0
// over the same words as BF16, an exact copy) into [Vp, n], unless the caller takes each rank's
// rows where they are (ForwardLogits::rows).
//
// Member definitions of Forward (forward.h), included only by forward.cpp.

#include "models/glimmer/execution/forward.h"

#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/tp2/concat_rows.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace ninfer::models::glimmer::execution {

template <class Arena>
void Forward<Arena>::head(const RankTensors& hn, const ForwardColumns& columns,
                          const ForwardLogits& out) {
    const auto held = scopes();
    tap(ForwardTap::kHeadTap, "final", hn);

    const std::int32_t n = kExecute ? columns.logit_columns : bounds_.max_logit_columns;
    if (n == 0) { return; }
    const auto vocabulary = static_cast<std::int32_t>(config_.padded_vocab_size);
    const auto rows       = [&](int r) { return text(r).head_rows; };
    if constexpr (kExecute) {
        const auto require = [&](const Tensor* logits, std::int32_t count) {
            if (logits == nullptr || logits->dtype != DType::FP32 || logits->ne[0] != count ||
                logits->ne[1] != n || !logits->is_contiguous()) {
                throw std::invalid_argument(
                    "Glimmer forward: logits must be FP32 [Vp, n] on rank 0, or each rank's rows");
            }
        };
        if (out.rows == nullptr) { require(out.logits, vocabulary); }
        for (int r = 0; out.rows != nullptr && r < width_; ++r) {
            require(&(*out.rows)[at(r)], rows(r));
        }
    }
    const ops::GlimmerHeadParams base{.multiplier = config_.output_multiplier,
                                      .softcap    = config_.final_logit_softcap,
                                      .valid_rows = 0,
                                      .epilogue   = ops::GlimmerHeadEpilogue::CappedF32};
    RankTensors part;
    for (int r = 0; r < width_; ++r) {
        if (kExecute && out.rows != nullptr) {
            part[at(r)] = (*out.rows)[at(r)];
        } else {
            part[at(r)] =
                width_ == 1 && kExecute ? *out.logits : work(r).alloc(DType::FP32, {rows(r), n});
        }
    }
    each([&](int r) {
        const auto& p = text(r);
        if constexpr (kExecute) {
            const Tensor last = hn[at(r)].slice(1, T_ - n, n);
            auto params       = base;
            params.valid_rows = p.valid_rows;
            ops::glimmer_head(last, p.output_head.weight, params, work(r), part[at(r)], s(r));
        } else {
            reserve(ops::glimmer_head_workspace_bytes(p.head_rows, 1,
                                                      std::max(bounds_.max_logit_columns, 1)),
                    r);
        }
    });
    if (kExecute && out.rows != nullptr) { return; }
    if (width_ == 2) {
        // The FP32 rows of each rank as twice as many BF16 words: the gather is a copy.
        const auto words = [&](const Tensor& t) {
            return Tensor(t.data, DType::BF16, {2 * t.ne[0], t.ne[1]});
        };
        Tensor staging = work(0).alloc(DType::BF16, {2 * rows(1), n});
        if constexpr (kExecute) {
            Tensor gathered = words(*out.logits);
            ops::concat_rows_rank0({words(part[0]), words(part[1])}, staging, gathered,
                                   *tp_.execution, *tp_.events);
        } else {
            (void)staging, (void)words;
        }
    }
    if constexpr (kExecute) {
        if (tap_ != nullptr && tap_->wants(ForwardTap::kHeadTap, "logits")) {
            std::optional<ScopedCurrentDevice> rank0;
            if (width_ == 2) { rank0.emplace(r_[0].device); }
            tap_->capture(ForwardTap::kHeadTap, "logits", *out.logits, first_position_, s(0));
        }
    }
}

} // namespace ninfer::models::glimmer::execution
