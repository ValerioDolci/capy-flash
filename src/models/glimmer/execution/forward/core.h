#pragma once

// The forward's construction and the operands every layer uses: the rank loop, the arena, the
// per-rank Linear, the row-parallel projection, the taps and the feature sinks.
//
// Member definitions of Forward (forward.h), included only by forward.cpp, which instantiates
// them for execution and for planning.

#include "models/glimmer/execution/forward.h"

#include "core/device_scope.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/peer_mailbox.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/swiglu_linear.h"
#include "ninfer/ops/tp2/linear.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::execution {

// Bytes of the next GEMM's weight that a captured exchange of `columns` columns prefetches into L2
// while it waits on PCIe. In a decode step about what the DRAM moves in that wait: a larger hint
// keeps prefetching under the next kernels and slows the step. From four columns, a round's
// verification, those kernels compute longer on every weight and leave the DRAM time for more.
[[nodiscard]] constexpr std::size_t exchange_prefetch_bytes(std::int32_t columns) noexcept {
    return std::size_t{columns < 4 ? 2U : 20U} << 20;
}

template <class Arena>
Forward<Arena>::Forward(const TextConfig& config, std::array<Rank, 2> ranks, int width,
                        ForwardCollectives collectives, ForwardBounds bounds)
    : config_(config), r_(ranks), width_(width), tp_(collectives), bounds_(bounds) {
    if (width_ != 1 && width_ != 2) {
        throw std::invalid_argument("Glimmer forward width must be 1 or 2");
    }
    if (bounds_.max_tokens <= 0 || bounds_.max_logit_columns < 0 ||
        bounds_.max_logit_columns > std::max(bounds_.max_tokens, bounds_.max_rows) ||
        bounds_.max_rows <= 0 || bounds_.max_row_columns < 0 ||
        bounds_.max_row_columns > bounds_.max_tokens || bounds_.max_context == 0) {
        throw std::invalid_argument("Glimmer forward bounds are invalid");
    }
    for (int r = 0; r < width_; ++r) {
        const Rank& rank = r_[at(r)];
        if (rank.config == nullptr || rank.parameters == nullptr || rank.work == nullptr ||
            rank.parameters->text.layers.size() != config_.num_hidden_layers ||
            rank.config->num_hidden_layers != config_.num_hidden_layers) {
            throw std::invalid_argument("Glimmer forward rank " + std::to_string(r) +
                                        " has no Text Parameters");
        }
    }
    if constexpr (kExecute) {
        if (width_ == 2 &&
            (tp_.execution == nullptr || tp_.events == nullptr || tp_.execution->tp != 2)) {
            throw std::invalid_argument("Glimmer forward at tp 2 has no collectives");
        }
    }
}

template <class Arena>
std::int32_t Forward<Arena>::hidden() const {
    return static_cast<std::int32_t>(config_.hidden_size);
}

template <class Arena>
template <class Body>
void Forward<Arena>::each(Body&& body) {
    if constexpr (kExecute) {
        if (width_ == 2) {
            const ScopedCurrentDevice restore;
            for (int r = 0; r < width_; ++r) {
                ScopedCurrentDevice::select(r_[at(r)].device);
                body(r);
            }
            return;
        }
    }
    for (int r = 0; r < width_; ++r) { body(r); }
}

template <class Arena>
auto Forward<Arena>::scopes() -> Scopes {
    Scopes out;
    for (int r = 0; r < width_; ++r) { out.held[at(r)].emplace(work(r).scope()); }
    return out;
}

template <class Arena>
auto Forward<Arena>::alloc(DType dtype, std::initializer_list<std::int32_t> shape) -> RankTensors {
    RankTensors out;
    for (int r = 0; r < width_; ++r) { out[at(r)] = work(r).alloc(dtype, shape); }
    return out;
}

template <class Arena>
void Forward<Arena>::reserve(std::size_t bytes, int rank) {
    if constexpr (!kExecute) {
        if (bytes == 0) { return; }
        for (int r = 0; r < width_; ++r) {
            if (rank >= 0 && rank != r) { continue; }
            auto scope = work(r).scope();
            (void)work(r).alloc_bytes(bytes);
        }
    } else {
        (void)bytes, (void)rank;
    }
}

template <class Arena>
void Forward<Arena>::linear(int r, const Tensor& x, const LinearParameters& p,
                            ops::LinearPolicy policy, Tensor& out) {
    if constexpr (kExecute) {
        ops::linear(x, p.weight, out, policy, work(r), s(r));
    } else {
        (void)x, (void)out;
        reserve(
            ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, policy, 1,
                                                 std::max(bounds_.max_tokens, bounds_.max_rows)),
            r);
    }
}

template <class Arena>
void Forward<Arena>::lora_add(int r, const Tensor& x, const LoraParameters& p, Tensor& out) {
    if (!p.present()) { return; }
    auto scope = work(r).scope();
    Tensor u   = work(r).alloc(DType::BF16, {p.a.weight.n, T_});
    Tensor d   = work(r).alloc(DType::BF16, {p.b.weight.n, T_});
    linear(r, x, p.a, p.a.policy, u);
    linear(r, u, p.b, p.b.policy, d);
    if constexpr (kExecute) { ops::residual_add(d, out, s(r)); }
}

template <class Arena>
void Forward<Arena>::row_parallel(const RankTensors& x, std::array<const LinearParameters*, 2> w,
                                  ops::LinearPolicy policy,
                                  std::array<const LoraParameters*, 2> lora, RankTensors& y) {
    if (width_ == 1) {
        linear(0, x[0], *w[0], policy, y[0]);
        lora_add(0, x[0], *lora[0], y[0]);
        return;
    }
    const auto partials = [&] {
        each([&](int r) {
            linear(r, x[at(r)], *w[at(r)], policy, y[at(r)]);
            lora_add(r, x[at(r)], *lora[at(r)], y[at(r)]);
        });
    };
    if (slice_ != nullptr) {
        // The partials of linear_row_parallel, then only the first phase of its all-reduce, on
        // the slice's lane and staging columns: the same bits once the slice's next block has
        // received it and formed the sum in its residual step.
        partials();
        close_slice(y);
        return;
    }
    const auto held = scopes();
    auto staging    = alloc(DType::BF16, {hidden(), T_});
    if (lora[0]->present()) {
        // linear_row_parallel's steps with the adapter between them.
        partials();
        if constexpr (kExecute) { ops::allreduce_sum(y, staging, *tp_.execution, *tp_.events); }
        return;
    }
    if constexpr (kExecute) {
        ops::linear_row_parallel(x, {w[0]->weight, w[1]->weight}, y, staging, policy,
                                 {&work(0), &work(1)}, *tp_.execution, *tp_.events);
    } else {
        for (int r = 0; r < width_; ++r) { linear(r, x[at(r)], *w[at(r)], policy, y[at(r)]); }
    }
}

template <class Arena>
void Forward<Arena>::row_parallel_swiglu(const RankTensors& gate_up,
                                         std::array<const LinearParameters*, 2> w,
                                         ops::LinearPolicy policy,
                                         std::array<const LoraParameters*, 2> lora,
                                         RankTensors& y) {
    // row_parallel()'s steps with every rank's partial from swiglu_linear.
    const auto partials = [&] {
        each([&](int r) {
            const Weight& weight = w[at(r)]->weight;
            if constexpr (kExecute) {
                ops::swiglu_linear(gate_up[at(r)], weight, y[at(r)], policy, work(r), s(r));
            } else {
                reserve(ops::swiglu_linear_workspace_capacity_bytes(
                            weight.qtype, weight.n, weight.k, policy, 1,
                            std::max(bounds_.max_tokens, bounds_.max_rows)),
                        r);
            }
            if (!lora[at(r)]->present()) { return; }
            const std::int32_t F = weight.k;
            auto scope           = work(r).scope();
            Tensor u             = work(r).alloc(DType::BF16, {F, T_});
            if constexpr (kExecute) {
                const Tensor& G = gate_up[at(r)];
                ops::silu_mul(G.slice(0, 0, F), G.slice(0, F, F), u, s(r));
            }
            lora_add(r, u, *lora[at(r)], y[at(r)]);
        });
    };
    if (width_ == 1) {
        partials();
        return;
    }
    if (slice_ != nullptr) {
        partials();
        close_slice(y);
        return;
    }
    const auto held = scopes();
    auto staging    = alloc(DType::BF16, {hidden(), T_});
    partials();
    if constexpr (kExecute) { ops::allreduce_sum(y, staging, *tp_.execution, *tp_.events); }
}

template <class Arena>
void Forward<Arena>::stage_prefetch(std::array<const Weight*, 2> next) {
    if constexpr (kExecute) {
        if (width_ != 2) { return; }
        const ScopedCurrentDevice restore; // captured_mailbox_for() changes the current device
        const std::size_t exchange = std::size_t(hidden()) * std::size_t(T_) * 2;
        ops::PeerMailbox* mailbox =
            ops::detail::captured_mailbox_for(exchange, *tp_.execution, *tp_.events);
        if (mailbox == nullptr) { return; }
        for (int r = 0; r < width_; ++r) {
            const Weight& w = *next[at(r)];
            if (w.qtype != QType::NVFP4 || w.layout != QuantLayout::BlockScaleK16M128x4 ||
                w.qdata == nullptr || w.scales == nullptr || w.n <= 0 || w.k <= 0) {
                continue;
            }
            // NVFP4 rows: K/2 code bytes each, then K/16 scale bytes each in tiles of 128 rows.
            const auto k            = std::size_t(w.k);
            const std::int64_t rows = std::min<std::int64_t>(
                w.n, std::int64_t(exchange_prefetch_bytes(T_) / (k / 2 + k / 16)));
            const std::int64_t tiles = std::min<std::int64_t>((rows + 127) / 128 * 128, w.n);
            const std::array<ops::PeerL2Range, 2> ranges{
                ops::PeerL2Range{w.qdata, std::size_t(rows) * (k / 2)},
                ops::PeerL2Range{w.scales, std::size_t(tiles) * (k / 16)}};
            mailbox->set_l2_prefetch(r, ranges);
        }
    }
}

template <class Arena>
void Forward<Arena>::tap(std::int32_t layer, std::string_view part, const RankTensors& value) {
    if constexpr (kExecute) {
        if (tap_ == nullptr || !tap_->wants(layer, part)) { return; }
        std::optional<ScopedCurrentDevice> rank0;
        if (width_ == 2) { rank0.emplace(r_[0].device); }
        tap_->capture(layer, part, value[0], first_position_, s(0));
        if (width_ == 2) { tap_->compare_ranks(layer, part, value[0], value[1], s(0), s(1)); }
    } else {
        (void)layer, (void)part, (void)value;
    }
}

template <class Arena>
void Forward<Arena>::sink(std::uint32_t l, const RankTensors& x, std::int32_t first) {
    if constexpr (kExecute) {
        if (r_[0].features == nullptr) { return; }
        each([&](int r) {
            const FeatureSink& sink = *r_[at(r)].features;
            const auto found        = std::find(sink.layers.begin(), sink.layers.end(), l);
            if (found == sink.layers.end()) { return; }
            // Columns [begin, end) of the call, those of x the sink takes.
            const std::int32_t begin = std::max(first, sink.first), end = first + x[at(r)].ne[1];
            if (begin >= end) { return; }
            const auto block  = static_cast<std::size_t>(found - sink.layers.begin());
            const auto row    = std::size_t(hidden()) * 2;
            const auto stride = std::size_t(sink.features.nb[1]);
            auto* column      = static_cast<std::byte*>(sink.features.data) + block * row +
                           std::size_t(begin - sink.first) * stride;
            const auto* source =
                static_cast<const std::byte*>(x[at(r)].data) + std::size_t(begin - first) * row;
            CUDA_CHECK(cudaMemcpy2DAsync(column, stride, source, row, row, std::size_t(end - begin),
                                         cudaMemcpyDeviceToDevice, s(r)));
        });
    } else {
        (void)l, (void)x, (void)first;
    }
}

} // namespace ninfer::models::glimmer::execution
