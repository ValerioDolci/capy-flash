#pragma once

// The slices of a tp 2 prompt chunk (prefill_slices): they run as consecutive prompt chunks - each
// slice's attention appends its K/V and reads those of the positions before it, its envelope ends
// at its own last position - issued block by block in the order
//
//   attention(0) of every slice, FFN(0) of every slice, attention(1) of every slice, ...
//
// A block of slice i receives the all-reduce its slice's previous block began on lane i of the
// split exchange (allreduce_sum_receive: with peer access the direct PeerLanes, otherwise the
// pinned-host HostExchange; the slice's y holds the rank's partial, staging the peer's), applies
// that block's residual step to the slice's columns with the all-reduce's combine
// folded in (the two-operand glimmer_norm_residual_norm), computes, and begins its own closing
// all-reduce on lane i (close_slice). So one slice's exchange moves while the other slices compute:
// with three or more it always ends before its slice goes on; with two, an exchange longer than the
// other slice's FFN is waited for. Every Op takes the columns of a slice as a call of that width,
// and each column gets the bits of the chunk as one call. The taps and the feature sinks receive a
// layer's output per slice once its residual step has run (in the slice's next block, or after the
// last layer).
//
// Member definitions of Forward (forward.h), included only by forward.cpp.

#include "models/glimmer/execution/forward.h"

#include "ninfer/ops/allreduce.h"

namespace ninfer::models::glimmer::execution {

template <class Arena>
PrefillSlices Forward<Arena>::slices_of(const ForwardColumns& columns) const {
    if (width_ != 2 || columns.rows != 1 || columns.max_visible_keys != 0) { return {}; }
    return prefill_slices(columns.width);
}

template <class Arena>
void Forward<Arena>::sliced_layers(const std::array<std::int32_t, kMaxPrefillSlices>& widths,
                                   RankTensors& x, RankTensors& h) {
    const auto held = scopes();
    auto y          = alloc(DType::BF16, {hidden(), T_});
    auto staging    = alloc(DType::BF16, {hidden(), T_});
    Chunk chunk{T_, first_position_, min_keys_, max_keys_, {}};
    for (int r = 0; r < width_; ++r) { chunk.positions[at(r)] = r_[at(r)].positions; }
    bool split = true;
    if constexpr (kExecute) {
        split = ops::allreduce_sum_split_available(*tp_.execution, *tp_.events);
    }
    std::vector<Slice> slices;
    slices.reserve(widths.size());
    for (std::int32_t first = 0; const std::int32_t width : widths) {
        if (width == 0) { break; }
        Slice& slice = slices.emplace_back();
        slice.lane   = int(slices.size()) - 1;
        slice.first  = first;
        slice.count  = width;
        slice.split  = split;
        // Planning reads no operand: the slice's buffers stay the chunk's.
        slice.x       = x;
        slice.h       = h;
        slice.y       = y;
        slice.staging = staging;
        if constexpr (kExecute) {
            for (RankTensors* t : {&slice.x, &slice.h, &slice.y, &slice.staging}) {
                for (int r = 0; r < width_; ++r) {
                    (*t)[at(r)] = (*t)[at(r)].slice(1, slice.first, slice.count);
                }
            }
            for (int r = 0; r < width_; ++r) {
                slice.positions[at(r)] = chunk.positions[at(r)]->slice(0, slice.first, slice.count);
            }
        }
        first += width;
    }
    const std::uint32_t layers = config_.num_hidden_layers;
    try {
        for (std::uint32_t l = 0; l < layers; ++l) {
            for (Slice& slice : slices) {
                slice_block(slice, chunk, [&](Slice& part) {
                    if (l > 0) {
                        residual(part.y, &LayerParameters::post_ffn_norm, l - 1U, part.x,
                                 &LayerParameters::input_norm, l, part.h, part.peer());
                        slice_output(l - 1U, part);
                    }
                    attention(l, part.h, part.y);
                });
            }
            for (Slice& slice : slices) {
                slice_block(slice, chunk, [&](Slice& part) {
                    residual(part.y, &LayerParameters::post_attention_norm, l, part.x,
                             &LayerParameters::pre_ffn_norm, l, part.h, part.peer());
                    ffn(l, part.h, part.y);
                });
            }
        }
        // The last layer's residual steps end in the final norm, the head's input.
        for (Slice& slice : slices) {
            slice_block(slice, chunk, [&](Slice& part) {
                residual(part.y, &LayerParameters::post_ffn_norm, layers - 1U, part.x,
                         &LayerParameters::input_norm, layers, part.h, part.peer());
                slice_output(layers - 1U, part);
            });
        }
    } catch (...) {
        abandon_slices(slices);
        restore_chunk(chunk);
        throw;
    }
}

template <class Arena>
template <class Body>
void Forward<Arena>::slice_block(Slice& slice, const Chunk& chunk, Body&& body) {
    receive_slice(slice);
    T_              = slice.count;
    first_position_ = chunk.first_position + slice.first;
    max_keys_       = std::uint32_t(first_position_ + slice.count);
    min_keys_       = max_keys_;
    if constexpr (kExecute) {
        for (int r = 0; r < width_; ++r) { r_[at(r)].positions = &slice.positions[at(r)]; }
    }
    slice_ = &slice;
    body(slice);
    restore_chunk(chunk);
}

template <class Arena>
void Forward<Arena>::close_slice(RankTensors& y) {
    if constexpr (kExecute) {
        if (!slice_->split) {
            ops::allreduce_sum(y, slice_->staging, *tp_.execution, *tp_.events);
            return;
        }
        ops::allreduce_sum_begin(y, slice_->staging, *tp_.execution, *tp_.events, slice_->lane);
    }
    slice_->open = true;
}

template <class Arena>
void Forward<Arena>::receive_slice(Slice& slice) {
    if (!slice.open) { return; }
    slice.open = false;
    if constexpr (kExecute) { ops::allreduce_sum_receive(*tp_.execution, *tp_.events, slice.lane); }
}

template <class Arena>
void Forward<Arena>::restore_chunk(const Chunk& chunk) {
    slice_          = nullptr;
    T_              = chunk.width;
    first_position_ = chunk.first_position;
    min_keys_       = chunk.min_keys;
    max_keys_       = chunk.max_keys;
    for (int r = 0; r < width_; ++r) { r_[at(r)].positions = chunk.positions[at(r)]; }
}

template <class Arena>
void Forward<Arena>::abandon_slices(std::vector<Slice>& slices) noexcept {
    for (Slice& slice : slices) {
        try {
            receive_slice(slice);
        } catch (...) { slice.open = false; }
    }
}

template <class Arena>
void Forward<Arena>::slice_output(std::uint32_t l, const Slice& slice) {
    tap(static_cast<std::int32_t>(l), "", slice.x);
    sink(l, slice.x, slice.first);
}

} // namespace ninfer::models::glimmer::execution
