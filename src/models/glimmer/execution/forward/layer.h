#pragma once

// The layers in order from the normed embedding, then the head. One layer, per rank:
//
//   h  = rmsnorm(x, 1 + input_norm, eps)                          [replicated]
//   y  = gated attention of h, output projection, all-reduce      [heads per rank]
//   x  = x + rmsnorm(y, 1 + post_attention_norm, post_eps)        [replicated]
//   h' = rmsnorm(x, 1 + pre_ffn_norm, eps)                        [replicated]
//   z  = SwiGLU FFN of h', down projection, all-reduce            [FFN width per rank]
//   x  = x + rmsnorm(z, 1 + post_ffn_norm, post_eps)              [replicated]
//
// Each residual step (the post norm, the add and the norm after it) is one
// glimmer_norm_residual_norm call, with the chain's arithmetic. A chunk cut in slices runs the same
// steps per slice (forward/overlap.h).
//
// Member definitions of Forward (forward.h), included only by forward.cpp.

#include "models/glimmer/execution/forward.h"

#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/glimmer_norm.h"
#include "ninfer/ops/rmsnorm.h"

#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::execution {

template <class Arena>
void Forward<Arena>::run(const RankTensors& ids, const ForwardColumns& columns,
                         const ForwardLogits& out, ForwardTap* taps) {
    if constexpr (kExecute) {
        const bool many           = columns.rows > 1;
        const bool blocks         = many && columns.width > columns.rows;
        const std::int32_t widest = blocks ? bounds_.max_row_columns
                                    : many ? bounds_.max_rows
                                           : bounds_.max_tokens;
        if (columns.width <= 0 || columns.width > widest || columns.first_position < 0 ||
            columns.logit_columns < 0 || columns.logit_columns > columns.width ||
            columns.logit_columns > bounds_.max_logit_columns || columns.rows < 1 ||
            (many && (columns.rows > bounds_.max_rows || columns.width % columns.rows != 0 ||
                      taps != nullptr || columns.max_visible_keys == 0)) ||
            columns.min_visible_keys > columns.max_visible_keys ||
            columns.max_visible_keys > bounds_.max_context) {
            throw std::invalid_argument("Glimmer forward columns are out of the planned bounds");
        }
        for (int r = 0; r < width_; ++r) {
            const Rank& rank = r_[at(r)];
            if (rank.state == nullptr || rank.positions == nullptr ||
                rank.positions->ne[0] != columns.width ||
                (columns.rows > 1 && rank.state->lanes() < std::uint32_t(columns.rows)) ||
                (columns.rows == 1 &&
                 std::uint64_t(columns.first_position) + std::uint64_t(columns.width) >
                     rank.state->max_context())) {
                throw std::invalid_argument("Glimmer forward rank " + std::to_string(r) +
                                            " has no state or positions for the columns");
            }
            const FeatureSink* sink = rank.features;
            if ((sink == nullptr) != (r_[0].features == nullptr) ||
                (sink != nullptr &&
                 (sink->features.dtype != DType::BF16 || sink->layers.empty() ||
                  sink->layers != r_[0].features->layers || sink->features.nb[0] != 2 ||
                  sink->features.ne[0] != hidden() * std::int32_t(sink->layers.size()) ||
                  sink->features.nb[1] < 2 * std::int64_t(sink->features.ne[0]) ||
                  sink->first < 0 || sink->first != r_[0].features->first ||
                  sink->features.ne[1] != columns.width - sink->first)) ||
                (sink != nullptr &&
                 std::any_of(sink->layers.begin(), sink->layers.end(),
                             [&](std::uint32_t l) { return l >= config_.num_hidden_layers; }))) {
                throw std::invalid_argument("Glimmer forward rank " + std::to_string(r) +
                                            ": feature sinks must be BF16 {H * layers, T - first} "
                                            "on every rank, for the same layers and columns");
            }
            const ForwardImage* image = rank.image;
            if ((image == nullptr) != (r_[0].image == nullptr) ||
                (image != nullptr &&
                 (many || image->rows.dtype != DType::BF16 || image->rows.ne[0] != hidden() ||
                  image->rows.ne[1] < 1 || image->rows.ne[2] != 1 || image->rows.ne[3] != 1 ||
                  !image->rows.is_contiguous() || image->column < 0 ||
                  image->column > columns.width - image->rows.ne[1] ||
                  image->column != r_[0].image->column ||
                  image->rows.ne[1] != r_[0].image->rows.ne[1]))) {
                throw std::invalid_argument("Glimmer forward rank " + std::to_string(r) +
                                            ": image rows must be BF16 [H, n] inside the columns "
                                            "of a one-sequence call, the same on every rank");
            }
        }
        T_        = columns.width;
        B_        = columns.rows;
        max_keys_ = columns.max_visible_keys != 0
                        ? columns.max_visible_keys
                        : std::uint32_t(columns.first_position + columns.width);
        min_keys_ =
            columns.max_visible_keys != 0 ? std::max(1U, columns.min_visible_keys) : max_keys_;
        route_tokens_ = columns.route_tokens != 0 ? columns.route_tokens
                                                  : std::uint32_t(columns.width / columns.rows);
    } else {
        T_        = bounds_.max_tokens;
        B_        = 1;
        min_keys_ = 1;
        max_keys_ = bounds_.max_context;
    }
    first_position_ = columns.first_position;
    tap_            = taps;

    const auto held = scopes();
    auto x          = alloc(DType::BF16, {hidden(), T_});
    auto h          = alloc(DType::BF16, {hidden(), T_});
    embed(ids, x);
    tap(ForwardTap::kHeadTap, "embed", x);
    each([&](int r) {
        if constexpr (kExecute) {
            ops::rmsnorm(x[at(r)], layer(r, 0).input_norm, config_.rms_norm_eps, true, h[at(r)],
                         s(r));
        }
    });
    const auto whole_layers = [&] {
        for (std::uint32_t l = 0; l < config_.num_hidden_layers; ++l) {
            layer_step(l, x, h);
            tap(static_cast<std::int32_t>(l), "", x);
            sink(l, x);
        }
    };
    if constexpr (kExecute) {
        if (const PrefillSlices slices = slices_of(columns); slices.count > 0) {
            std::array<std::int32_t, kMaxPrefillSlices> widths{};
            for (std::int32_t i = 0; i < slices.count; ++i) {
                widths[at(i)] = slices.columns(i, T_);
            }
            sliced_layers(widths, x, h);
        } else {
            whole_layers();
        }
    } else {
        // The widest call that runs whole, then the slices' buffers and blocks at their widest.
        const ForwardBounds bounds = bounds_;
        const auto widths          = prefill_slice_widths(T_);
        const bool sliced          = width_ == 2 && widths[0] > 0;
        if (sliced) { T_ = bounds_.max_tokens = std::max(unsliced_columns(T_), bounds.max_rows); }
        whole_layers();
        T_ = bounds.max_tokens;
        if (sliced) {
            bounds_.max_tokens = *std::max_element(widths.begin(), widths.end());
            sliced_layers(widths, x, h);
        }
        bounds_ = bounds;
    }
    head(h, columns, out);
}

template <class Arena>
void Forward<Arena>::embed(const RankTensors& ids, RankTensors& x) {
    each([&](int r) {
        if constexpr (kExecute) {
            const EmbeddingParameters& e = text(r).embedding;
            ops::glimmer_embedding_nvfp4(ids[at(r)], e.table, e.global_scale, true,
                                         config_.rms_norm_eps, x[at(r)], s(r));
            // The image's rows are normed already.
            if (const ForwardImage* image = r_[at(r)].image) {
                const Tensor columns = x[at(r)].slice(1, image->column, image->rows.ne[1]);
                CUDA_CHECK(::ninfer::memcpy_device_async(columns.data, image->rows.data,
                                                         image->rows.bytes(), s(r)));
            }
        }
    });
}

template <class Arena>
void Forward<Arena>::residual(const RankTensors& y, Tensor LayerParameters::* gain, std::uint32_t l,
                              RankTensors& x, Tensor LayerParameters::* next,
                              std::uint32_t next_layer, RankTensors& h, const RankTensors* peer) {
    const bool last = next_layer == config_.num_hidden_layers;
    each([&](int r) {
        if constexpr (kExecute) {
            const Tensor& post_gain = layer(r, l).*gain;
            const Tensor& next_gain = last ? text(r).final_norm : layer(r, next_layer).*next;
            if (peer != nullptr) {
                ops::glimmer_norm_residual_norm(y[at(r)], (*peer)[at(r)], post_gain,
                                                config_.post_norm_eps, x[at(r)], next_gain,
                                                config_.rms_norm_eps, !last, h[at(r)], s(r));
            } else {
                ops::glimmer_norm_residual_norm(y[at(r)], post_gain, config_.post_norm_eps,
                                                x[at(r)], next_gain, config_.rms_norm_eps, !last,
                                                h[at(r)], s(r));
            }
        }
    });
}

template <class Arena>
void Forward<Arena>::layer_step(std::uint32_t l, RankTensors& x, RankTensors& h) {
    const std::int32_t H = hidden();
    const auto held      = scopes();
    auto y               = alloc(DType::BF16, {H, T_});
    // The attention's exchange prefetches the FFN's gate|up rows, the FFN's the next layer's
    // attention input (after the last layer the head).
    const auto weight = [&](int r, LinearParameters LayerParameters::* p, std::uint32_t index) {
        return &(layer(r, index).*p).weight;
    };
    stage_prefetch({weight(0, &LayerParameters::ffn_input, l),
                    width_ == 2 ? weight(1, &LayerParameters::ffn_input, l) : nullptr});
    attention(l, h, y);
    residual(y, &LayerParameters::post_attention_norm, l, x, &LayerParameters::pre_ffn_norm, l, h);
    const bool last = l + 1U == config_.num_hidden_layers;
    const auto next = [&](int r) {
        return last ? &text(r).output_head.weight
                    : weight(r, &LayerParameters::attention_input, l + 1U);
    };
    stage_prefetch({next(0), width_ == 2 ? next(1) : nullptr});
    ffn(l, h, y);
    residual(y, &LayerParameters::post_ffn_norm, l, x, &LayerParameters::input_norm, l + 1U, h);
}

} // namespace ninfer::models::glimmer::execution
