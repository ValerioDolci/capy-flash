#pragma once

// The half-chunk overlap of a tp 2 prompt chunk: the chunk's halves A = [0, split) and
// B = [split, T) (prefill_overlap_split) run as two consecutive prompt chunks - each half's
// attention appends its K/V and reads those of the positions before it, its envelope ends at its
// own last position - issued block by block in the order
//
//   attention(0) A, attention(0) B, FFN(0) A, FFN(0) B, attention(1) A, ...
//
// A block of half i receives the all-reduce its half's previous block began on lane i of the
// split exchange (allreduce_sum_receive: the half's y holds the rank's partial, staging the
// peer's), applies that block's residual step to the half's columns with the all-reduce's combine
// folded in (the two-operand glimmer_norm_residual_norm), computes, and begins its own closing
// all-reduce on lane i (allreduce_sum_begin in row_parallel). So one half's exchange moves while
// the other half's block computes. Every Op takes the columns of a half as a call of that width,
// and each column gets the bits of the chunk as one call. The taps and the feature sinks receive a
// layer's output per half once its residual step has run (in the half's next block, or after the
// last layer).
//
// Member definitions of Forward (forward.h), included only by forward.cpp.

#include "models/glimmer/execution/forward.h"

#include "ninfer/ops/allreduce.h"

namespace ninfer::models::glimmer::execution {

template <class Arena>
std::int32_t Forward<Arena>::overlap_split(const ForwardColumns& columns) const {
    if constexpr (kExecute) {
        if (width_ != 2 || columns.rows != 1 || columns.max_visible_keys != 0) { return 0; }
        const std::int32_t split = prefill_overlap_split(columns.width);
        return split > 0 && ops::allreduce_sum_split_available(*tp_.execution, *tp_.events) ? split
                                                                                            : 0;
    } else {
        (void)columns;
        return 0;
    }
}

template <class Arena>
void Forward<Arena>::overlap_layers(std::array<std::int32_t, 2> widths, RankTensors& x,
                                    RankTensors& h) {
    const auto held = scopes();
    auto y          = alloc(DType::BF16, {hidden(), T_});
    auto staging    = alloc(DType::BF16, {hidden(), T_});
    Chunk chunk{T_, first_position_, min_keys_, max_keys_, {}};
    for (int r = 0; r < width_; ++r) { chunk.positions[at(r)] = r_[at(r)].positions; }
    std::array<Half, 2> halves;
    for (int i = 0; i < 2; ++i) {
        Half& half = halves[at(i)];
        half.lane  = i;
        half.first = i == 0 ? 0 : widths[0];
        half.count = widths[at(i)];
        // Planning reads no operand: the half's buffers stay the chunk's.
        half.x       = x;
        half.h       = h;
        half.y       = y;
        half.staging = staging;
        if constexpr (kExecute) {
            for (RankTensors* t : {&half.x, &half.h, &half.y, &half.staging}) {
                for (int r = 0; r < width_; ++r) {
                    (*t)[at(r)] = (*t)[at(r)].slice(1, half.first, half.count);
                }
            }
            for (int r = 0; r < width_; ++r) {
                half.positions[at(r)] = chunk.positions[at(r)]->slice(0, half.first, half.count);
            }
        }
    }
    const std::uint32_t layers = config_.num_hidden_layers;
    try {
        for (std::uint32_t l = 0; l < layers; ++l) {
            for (Half& half : halves) {
                half_block(half, chunk, [&](Half& part) {
                    if (l > 0) {
                        residual(part.y, &LayerParameters::post_ffn_norm, l - 1U, part.x,
                                 &LayerParameters::input_norm, l, part.h, &part.staging);
                        half_output(l - 1U, part);
                    }
                    attention(l, part.h, part.y);
                });
            }
            for (Half& half : halves) {
                half_block(half, chunk, [&](Half& part) {
                    residual(part.y, &LayerParameters::post_attention_norm, l, part.x,
                             &LayerParameters::pre_ffn_norm, l, part.h, &part.staging);
                    ffn(l, part.h, part.y);
                });
            }
        }
        // The last layer's residual steps end in the final norm, the head's input.
        for (Half& half : halves) {
            half_block(half, chunk, [&](Half& part) {
                residual(part.y, &LayerParameters::post_ffn_norm, layers - 1U, part.x,
                         &LayerParameters::input_norm, layers, part.h, &part.staging);
                half_output(layers - 1U, part);
            });
        }
    } catch (...) {
        abandon_halves(halves);
        restore_chunk(chunk);
        throw;
    }
}

template <class Arena>
template <class Body>
void Forward<Arena>::half_block(Half& half, const Chunk& chunk, Body&& body) {
    receive_half(half);
    T_              = half.count;
    first_position_ = chunk.first_position + half.first;
    max_keys_       = std::uint32_t(first_position_ + half.count);
    min_keys_       = max_keys_;
    if constexpr (kExecute) {
        for (int r = 0; r < width_; ++r) { r_[at(r)].positions = &half.positions[at(r)]; }
    }
    half_ = &half;
    body(half);
    restore_chunk(chunk);
}

template <class Arena>
void Forward<Arena>::receive_half(Half& half) {
    if (!half.open) { return; }
    half.open = false;
    if constexpr (kExecute) { ops::allreduce_sum_receive(*tp_.execution, *tp_.events, half.lane); }
}

template <class Arena>
void Forward<Arena>::restore_chunk(const Chunk& chunk) {
    half_           = nullptr;
    T_              = chunk.width;
    first_position_ = chunk.first_position;
    min_keys_       = chunk.min_keys;
    max_keys_       = chunk.max_keys;
    for (int r = 0; r < width_; ++r) { r_[at(r)].positions = chunk.positions[at(r)]; }
}

template <class Arena>
void Forward<Arena>::abandon_halves(std::array<Half, 2>& halves) noexcept {
    for (Half& half : halves) {
        try {
            receive_half(half);
        } catch (...) { half.open = false; }
    }
}

template <class Arena>
void Forward<Arena>::half_output(std::uint32_t l, const Half& half) {
    tap(static_cast<std::int32_t>(l), "", half.x);
    sink(l, half.x, half.first);
}

} // namespace ninfer::models::glimmer::execution
