#pragma once

// The forward's construction, its arenas and per-rank Linear, the tp 2 exchange and run().
// Member definitions of Forward (execution/forward.h), included only by forward.cpp.

#include "models/mistral5/execution/forward.h"
#include "ninfer/ops/copy_rows.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {

template <class Arena>
Forward<Arena>::Forward(const TextConfig& config, std::array<Rank, 2> ranks, int width,
                        ForwardCollectives collectives, std::int32_t first, std::int32_t last)
    : config_(config), r_(std::move(ranks)), width_(width), tp_(collectives), first_(first),
      last_(last) {
    if (first_ <= 0 || last_ < first_) {
        throw std::invalid_argument("Mistral 5 forward column interval is invalid");
    }
    if (width_ != 1 && width_ != 2) {
        throw std::invalid_argument("Mistral 5 forward width must be 1 or 2");
    }
    for (int r = 0; r < width_; ++r) {
        const Rank& rank = r_[at(r)];
        if (rank.config == nullptr || rank.parameters == nullptr || rank.work == nullptr ||
            rank.parameters->text.blocks.size() != config_.blocks.size()) {
            throw std::invalid_argument("Mistral 5 forward rank " + std::to_string(r) +
                                        " has no Text Parameters");
        }
        if (rank.routed && rank.routed_work == nullptr) {
            throw std::invalid_argument("Mistral 5 forward: the routed stream needs its arena");
        }
        if (rank.columns.replay_records != nullptr && rank.columns.prefill) {
            throw std::invalid_argument("Mistral 5 forward: records need a decode window");
        }
    }
    if constexpr (kExecute) {
        if (width_ == 2 &&
            (tp_.execution == nullptr || tp_.events == nullptr || tp_.execution->tp != 2)) {
            throw std::invalid_argument("Mistral 5 forward at tp 2 has no collectives");
        }
    }
}

template <class Arena>
auto Forward<Arena>::alloc(DType dtype, std::initializer_list<std::int32_t> shape) -> RankTensors {
    RankTensors out;
    for (int r = 0; r < width_; ++r) { out[at(r)] = work(r).alloc(dtype, shape); }
    return out;
}

template <class Arena>
auto Forward<Arena>::alloc_routed(DType dtype, std::initializer_list<std::int32_t> shape)
    -> RankTensors {
    RankTensors out;
    for (int r = 0; r < width_; ++r) { out[at(r)] = routed_work(r).alloc(dtype, shape); }
    return out;
}

template <class Arena>
void Forward<Arena>::reserve(std::size_t bytes, int rank, bool routed) {
    if constexpr (!kExecute) {
        if (bytes == 0) { return; }
        for (int r = 0; r < width_; ++r) {
            if (rank >= 0 && rank != r) { continue; }
            Arena& arena = routed ? routed_work(r) : work(r);
            auto scope   = arena.scope();
            (void)arena.alloc_bytes(bytes);
        }
    } else {
        (void)bytes;
        (void)rank;
        (void)routed;
    }
}

template <class Arena>
void Forward<Arena>::linear(int r, const Tensor& x, const LinearParameters& p, Tensor& out,
                            bool routed) {
    if constexpr (kExecute) {
        auto& arena = routed ? routed_work(r) : work(r);
        auto scope  = arena.scope();
        ops::linear(x, p.weight, out, p.policy, arena, routed ? routed_stream(r) : s(r));
    } else {
        (void)x;
        (void)out;
        reserve(
            ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k, p.policy,
                                                 first_, last_) +
                ops::linear_optional_workspace_bytes(p.weight.qtype, p.weight.n, p.weight.k, last_),
            r, routed);
    }
}

template <class Arena>
Tensor Forward<Arena>::split_rows(int r, const Tensor& source, std::int32_t row0, std::int32_t rows,
                                  const Tensor& destination) {
    if constexpr (kExecute) {
        const std::int64_t columns = source.numel() / source.ne[0];
        const std::size_t element  = dtype_size(source.dtype);
        if (columns == 1) {
            Tensor view = destination;
            view.data =
                static_cast<std::byte*>(source.data) + static_cast<std::size_t>(row0) * element;
            return view;
        }
        ops::copy_rows(
            destination.data,
            static_cast<const std::byte*>(source.data) + static_cast<std::size_t>(row0) * element,
            static_cast<std::size_t>(source.ne[0]) * element,
            static_cast<std::size_t>(rows) * element, static_cast<std::size_t>(columns), s(r));
    } else {
        (void)r;
        (void)source;
        (void)row0;
        (void)rows;
    }
    return destination;
}

template <class Arena>
void Forward<Arena>::exchange(RankTensors& x, const RankTensors& staging) {
    if (width_ == 2 && c(0).prefill && m5_prefill_int8_exchange()) {
        // INT8 payload (m5_force_prefill_int8_exchange): the codes go out of `staging` (2 bytes
        // per element hold the 17 / 16 of the payload) and the peer's come into `receive`.
        std::array<std::optional<typename Arena::Scope>, 2> scopes;
        for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
        const std::int64_t rows    = x[0].ne[0];
        const std::int64_t columns = static_cast<std::int64_t>(x[0].numel()) / rows;
        RankTensors receive =
            alloc(DType::U8, {dimension(ops::HostExchange::bf16_int8_bytes(rows, columns))});
        if constexpr (kExecute) {
            ops::HostExchange* pipe = tp_.events->host_exchange();
            if (pipe == nullptr || !pipe->sum_bf16_int8(x, staging, receive, *tp_.execution)) {
                ops::allreduce_sum(x, staging, *tp_.execution, *tp_.events);
            }
        } else {
            (void)staging;
        }
        return;
    }
    if constexpr (kExecute) {
        if (width_ == 2) { ops::allreduce_sum(x, staging, *tp_.execution, *tp_.events); }
    } else {
        (void)x;
        (void)staging;
    }
}

template <class Arena>
void Forward<Arena>::tap(std::size_t b, const char* name, int r, const Tensor& tensor,
                         bool routed) {
    if constexpr (kExecute) {
        ForwardTaps* taps = state(0).taps;
        const auto block  = static_cast<std::int32_t>(b);
        if (taps == nullptr || !taps->wants_intermediates(block)) { return; }
        const ScopedCurrentDevice device(r_[at(r)].device);
        taps->intermediate(block, name, r, tensor, columns(), c(0).first_position,
                           routed ? routed_stream(r) : s(r));
    } else {
        (void)b;
        (void)name;
        (void)r;
        (void)tensor;
        (void)routed;
    }
}

template <class Arena>
void Forward<Arena>::run(const Tensor& ids, Tensor& x_final) {
    if (width_ != 1) { throw std::invalid_argument("Mistral 5 forward: one-device run at tp 2"); }
    RankTensors i{ids, Tensor{}};
    RankTensors x{x_final, Tensor{}};
    run(i, x);
}

template <class Arena>
void Forward<Arena>::run(const RankTensors& ids, RankTensors& x_final) {
    const std::int32_t T = columns();
    const std::int32_t H = hidden();
    std::array<std::optional<typename Arena::Scope>, 2> scopes;
    std::array<std::optional<typename Arena::Scope>, 2> routed_scopes;
    for (int r = 0; r < width_; ++r) {
        scopes[at(r)].emplace(work(r).scope());
        if (r_[at(r)].routed) { routed_scopes[at(r)].emplace(routed_work(r).scope()); }
    }
    Residual residual;
    residual.streams = alloc(DType::FP32, {H, 3, T});
    Buffers b        = buffers();
    embed(ids, residual);
    for (std::size_t block = 0; block < config_.blocks.size(); ++block) {
        run_block(block, residual, b);
    }
    readout(residual, x_final);
}

} // namespace ninfer::models::mistral5::execution
