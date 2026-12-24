#pragma once

// The forward's construction, its arenas and per-rank Linear, the tp 2 exchange and run().
// Member definitions of Forward (execution/forward.h), included only by forward.cpp.

#include "models/mistral5/execution/forward.h"
#include "ninfer/ops/copy_rows.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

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
    if constexpr (kExecute) {
        if (width_ != 2) { return; }
        if (lane_ < 0) {
            ops::allreduce_sum(x, staging, *tp_.execution, *tp_.events);
            return;
        }
        ops::allreduce_sum_begin(x, staging, *tp_.execution, *tp_.events, lane_);
        open_[at(lane_)] = true;
    } else {
        (void)x;
        (void)staging;
    }
}

template <class Arena>
void Forward<Arena>::settle() {
    if constexpr (kExecute) {
        if (lane_ < 0 || !open_[at(lane_)]) { return; }
        open_[at(lane_)] = false;
        ops::allreduce_sum_finish(*tp_.execution, *tp_.events, lane_);
    }
}

template <class Arena>
bool Forward<Arena>::overlaps(std::span<const PassChunk> chunks) const {
    if constexpr (kExecute) {
        if (width_ != 2 || chunks.size() < 2 || chunks.size() > kPassOverlapChunks ||
            !ops::allreduce_sum_split_available(*tp_.execution, *tp_.events)) {
            return false;
        }
        for (int r = 0; r < width_; ++r) {
            if (!r_[at(r)].routed || r_[at(r)].routed->pass_ready[0] == nullptr) { return false; }
        }
        if (const ForwardTaps* taps = state(0).taps; taps != nullptr) {
            // Intermediates are read as a block computes them.
            for (std::size_t b = 0; b < config_.blocks.size(); ++b) {
                if (taps->wants_intermediates(static_cast<std::int32_t>(b))) { return false; }
            }
        }
        if (tp_.events->peer_lanes() != nullptr) { return true; }
        const ops::HostExchange* exchange = tp_.events->host_exchange();
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            const std::size_t bytes = std::size_t(hidden()) * sizeof(std::uint16_t) *
                                      std::size_t(chunks[i].columns[0].width);
            const std::size_t partial = std::size_t(dimension(config_.expert_latent)) *
                                        sizeof(float) * std::size_t(chunks[i].columns[0].width);
            const int lane = static_cast<int>(i);
            if (exchange == nullptr || exchange->lane_capacity(lane) < bytes ||
                exchange->lane_capacity(partial_lane(lane)) < partial) {
                return false;
            }
        }
        return true;
    } else {
        (void)chunks;
        return false;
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

template <class Arena>
void Forward<Arena>::run_pass(std::span<PassChunk> chunks) {
    if (chunks.empty()) { throw std::invalid_argument("Mistral 5 forward: a pass has no chunk"); }
    std::array<std::optional<typename Arena::Scope>, 2> scopes;
    std::array<std::optional<typename Arena::Scope>, 2> routed_scopes;
    for (int r = 0; r < width_; ++r) {
        scopes[at(r)].emplace(work(r).scope());
        if (r_[at(r)].routed) { routed_scopes[at(r)].emplace(routed_work(r).scope()); }
    }
    const bool overlap = overlaps(chunks);
    std::array<cudaEvent_t, 2> routed_ready{};
    for (int r = 0; r < width_; ++r) {
        if (r_[at(r)].routed) { routed_ready[at(r)] = r_[at(r)].routed->routed_ready; }
    }
    const auto enter = [&](std::size_t i) {
        for (int r = 0; r < width_; ++r) {
            r_[at(r)].columns = chunks[i].columns[at(r)];
            if (overlap) { r_[at(r)].routed->routed_ready = r_[at(r)].routed->pass_ready[i]; }
        }
        if (overlap) { lane_ = static_cast<int>(i); }
    };
    const std::int32_t H = hidden(), L = dimension(config_.expert_latent);
    // The blocks' buffers are shared: a chunk is done with them when the next one enters the
    // block. What a chunk carries from block to block is its own: S and the pending write's
    // operands (u_mix, or the FFN's and the routed experts' outputs; u_mix is written to S before
    // the block's routed output exists, so one tensor serves both). With overlapped exchanges also
    // what it carries from part to part: the stagings of its open lanes, and the shortcut and the
    // partial, which R reads and writes while M runs the other chunks.
    enter(static_cast<std::size_t>(std::max_element(chunks.begin(), chunks.end(),
                                                    [](const PassChunk& a, const PassChunk& b) {
                                                        return a.columns[0].width <
                                                               b.columns[0].width;
                                                    }) -
                                   chunks.begin()));
    const Buffers shared = buffers();

    struct Live {
        Residual residual;
        Buffers buffers;
    };

    std::vector<Live> live(chunks.size());
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        enter(i);
        const std::int32_t T     = columns();
        live[i].residual.streams = alloc(DType::FP32, {H, 3, T});
        live[i].buffers          = narrow(shared, T);
        if (i > 0) {
            live[i].buffers.u_mix   = alloc(DType::BF16, {H, T});
            live[i].buffers.routed  = live[i].buffers.u_mix;
            live[i].buffers.ffn_out = alloc(DType::BF16, {H, T});
            if (overlap) {
                live[i].buffers.sc              = alloc(DType::BF16, {H, T});
                live[i].buffers.staging         = alloc(DType::BF16, {H, T});
                live[i].buffers.partial         = alloc(DType::FP32, {L, T});
                live[i].buffers.partial_staging = alloc(DType::FP32, {L, T});
            }
        }
        embed(chunks[i].ids, live[i].residual);
    }
    const auto every = [&](auto&& part) {
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            enter(i);
            part(live[i].residual, live[i].buffers);
        }
    };
    try {
        for (std::size_t b = 0; b < config_.blocks.size(); ++b) {
            if (!overlap) {
                every([&](Residual& s, Buffers& t) { run_block(b, s, t); });
                continue;
            }
            every([&](Residual& s, Buffers& t) { mixer_part(b, s, t); });
            every([&](Residual& s, Buffers& t) { ffn_part(b, s, t); });
            every([&](Residual& s, Buffers& t) { join_part(b, s, t); });
        }
        for (std::size_t i = 0; i < chunks.size(); ++i) {
            enter(i);
            settle();
            readout(live[i].residual, chunks[i].x_final);
        }
    } catch (...) {
        // Close the open lanes: their buffers belong to the caller again.
        for (std::size_t i = 0; overlap && i < chunks.size(); ++i) {
            lane_ = static_cast<int>(i);
            try {
                settle();
                if (partial_open_[i]) {
                    partial_open_[i] = false;
                    ops::allreduce_sum_receive(*tp_.execution, *tp_.events, partial_lane(lane_));
                }
            } catch (...) {}
        }
        throw;
    }
    lane_ = -1;
    for (int r = 0; r < width_; ++r) {
        if (r_[at(r)].routed) { r_[at(r)].routed->routed_ready = routed_ready[at(r)]; }
    }
}

} // namespace ninfer::models::mistral5::execution
