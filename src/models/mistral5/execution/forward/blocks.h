#pragma once

// One block on the two streams and its mixers and FFNs. Member definitions of
// Forward (execution/forward.h), included only by forward.cpp.

#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/row_blocks.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/gated_delta_product.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_relu2.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/moe_sigmoid_route.h"
#include "ninfer/ops/rmsnorm_f32.h"

#include <cmath>
#include <stdexcept>

namespace ninfer::models::mistral5::execution {

template <class Arena>
auto Forward<Arena>::buffers() -> Buffers {
    const std::int32_t T = columns(), H = hidden();
    const std::int32_t k = dimension(config_.experts_per_token);
    const std::int32_t L = dimension(config_.expert_latent);
    const std::int32_t E = dimension(config_.num_experts);
    Buffers out;
    for (RankTensors* t :
         {&out.x_mix, &out.sc, &out.x_ffn, &out.u_mix, &out.ffn_out, &out.routed, &out.staging}) {
        *t = alloc(DType::BF16, {H, T});
    }
    if (config_.count(Ffn::Moe) != 0) {
        out.ids     = alloc_routed(DType::I32, {k, T});
        out.weights = alloc_routed(DType::FP32, {k, T});
        // The router's workspace serves decode and verification widths only.
        if (T <= ops::kMoeSigmoidRouteWorkspaceMaxColumns) {
            out.route_work = alloc_routed(DType::FP32, {2 * E, T});
        }
        out.latent          = alloc_routed(DType::BF16, {L, T});
        out.partial         = alloc_routed(DType::FP32, {L, T});
        out.partial_staging = alloc(DType::FP32, {L, T});
    }
    return out;
}

template <class Arena>
auto Forward<Arena>::narrow(const Buffers& buffers, std::int32_t columns) const -> Buffers {
    Buffers out = buffers;
    for (RankTensors* t :
         {&out.x_mix, &out.sc, &out.x_ffn, &out.u_mix, &out.ffn_out, &out.routed, &out.staging,
          &out.ids, &out.weights, &out.latent, &out.partial, &out.partial_staging}) {
        for (int r = 0; r < width_; ++r) {
            Tensor& tensor = (*t)[at(r)];
            if (tensor.data != nullptr) { tensor = tensor.slice(1, 0, columns); }
        }
    }
    return out;
}

template <class Arena>
void Forward<Arena>::run_block(std::size_t b, Residual& residual, Buffers& buffers) {
    mixer_part(b, residual, buffers);
    ffn_part(b, residual, buffers);
    join_part(b, residual, buffers);
}

template <class Arena>
void Forward<Arena>::mixer_part(std::size_t b, Residual& residual, Buffers& buffers) {
    const Block& kind = config_.blocks[b];
    const bool moe    = kind.ffn == Ffn::Moe;
    settle();
    // M1: the pending write, then the mixer's read and (MoE) the shortcut read of S before the
    // mixer.
    {
        const Read mixer_read = attention_read(b, buffers.x_mix);
        if (moe) {
            const Read sc = shortcut_read(b, buffers.sc);
            step(residual, mixer_read, &sc);
        } else {
            step(residual, mixer_read, nullptr);
        }
    }
    tap(b, "x_mix", 0, buffers.x_mix[0]);
    if (moe) { tap(b, "sc", 0, buffers.sc[0]); }
    // R1-R2 on the routed stream, ordered after M1 by shortcut_ready.
    if (moe) { moe_routed(b, buffers); }
    // Captured tp 2 decode: X0 and X2 prefetch the weights the GEMMs after them stream.
    const std::size_t prefetch = exchange_prefetch();
    // M2: the mixer.
    if (prefetch != 0) { stage_prefetch(mixer_hint(b, prefetch)); }
    if (kind.mixer == Mixer::Gdp) {
        gdp_mixer(b, buffers.x_mix, buffers.u_mix, buffers.staging);
    } else {
        dsa_mixer(b, buffers.x_mix, buffers.u_mix, buffers.staging);
    }
    set_pending(residual, b, buffers.u_mix, nullptr, false);
}

template <class Arena>
void Forward<Arena>::ffn_part(std::size_t b, Residual& residual, Buffers& buffers) {
    const Block& kind = config_.blocks[b];
    const bool moe    = kind.ffn == Ffn::Moe;
    if (kind.ffn == Ffn::None) { return; }
    settle();
    // M3: the mixer's write, then the FFN read of S after the mixer.
    {
        const Read read = ffn_read(b, buffers.x_ffn);
        step(residual, read, nullptr);
    }
    tap(b, "x_ffn", 0, buffers.x_ffn[0]);
    // M4: the shared expert or the dense FFN.
    std::array<const LinearParameters*, 2> up{}, down{};
    for (int r = 0; r < width_; ++r) {
        const auto& p = block(r, b);
        up[at(r)]     = moe ? &p.moe->shared_up : &p.dense->up;
        down[at(r)]   = moe ? &p.moe->shared_down : &p.dense->down;
    }
    const std::uint32_t intermediate = moe ? rc().shared_intermediate : rc().dense_intermediate;
    const std::size_t prefetch       = exchange_prefetch();
    if (prefetch != 0) { stage_prefetch(ffn_hint(b, prefetch)); }
    relu2_ffn(b, buffers.x_ffn, up, down, dimension(intermediate), buffers.ffn_out, buffers.staging,
              moe && pairs_exchange());
    if (moe) {
        moe_exchange(b, buffers);
    } else {
        set_pending(residual, b, buffers.ffn_out, nullptr, true);
    }
}

template <class Arena>
void Forward<Arena>::join_part(std::size_t b, Residual& residual, Buffers& buffers) {
    if (config_.blocks[b].ffn != Ffn::Moe) { return; }
    moe_join(b, buffers);
    set_pending(residual, b, buffers.routed, &buffers.ffn_out, true);
}

template <class Arena>
void Forward<Arena>::gdp_mixer(std::size_t b, const RankTensors& x, RankTensors& u,
                               const RankTensors& staging) {
    const std::int32_t T = columns(), H = hidden();
    const auto& g0            = *block(0, b).gdp;
    const std::int32_t heads  = g0.heads;
    const std::int32_t C      = g0.query_rows + g0.key_rows + g0.value_rows;
    const std::int32_t rows   = C + g0.gate_rows + g0.decay_rows + g0.beta_rows;
    const std::uint32_t layer = config_.blocks[b].gdp;
    std::array<std::optional<typename Arena::Scope>, 2> scopes;
    for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
    // The projection's workspace (split planes at prefill widths) before the other tensors, which
    // need more than it does.
    RankTensors proj = alloc(DType::BF16, {rows, T});
    each([&](int r) {
        linear(r, x[at(r)], block(r, b).gdp->input, proj[at(r)]);
        tap(b, "gdp.proj", r, proj[at(r)]);
    });
    RankTensors qkv   = alloc(DType::BF16, {C, T});
    RankTensors gate  = alloc(DType::BF16, {g0.gate_rows, T});
    RankTensors decay = alloc(DType::BF16, {heads, T});
    RankTensors beta  = alloc(DType::BF16, {g0.beta_rows, T});
    RankTensors q     = alloc(DType::BF16, {g0.query_rows, T});
    RankTensors k     = alloc(DType::BF16, {g0.key_rows, T});
    RankTensors v     = alloc(DType::BF16, {g0.value_rows, T});
    RankTensors o     = alloc(DType::BF16, {ops::kGdpValueDim, heads, T});
    RankTensors y     = alloc(DType::BF16, {g0.gate_rows, T});
    if constexpr (kExecute) {
        const float eps = config_.rms_norm_eps;
        each([&](int r) {
            const auto& g             = *block(r, b).gdp;
            const ForwardColumns& col = c(r);
            const std::int32_t W = col.width, B = col.batch;
            if (col.source_slots == nullptr || col.destination_slots == nullptr ||
                state(r).linear == nullptr) {
                throw std::invalid_argument("Mistral 5 GDP needs its state pool and selectors");
            }
            auto layer_view                 = state(r).linear->layer_view(layer);
            const GdnReplayRecords* records = col.replay_records;
            if (!col.prefill) {
                // Decode and verification: conv, GDP step and gate-norm in one launch, over the row
                // blocks of the projection where they are.
                std::optional<GdnReplayRecordLayer> record;
                std::optional<ops::GdpLayerRecords> planes;
                if (records != nullptr) {
                    record = records->layer(static_cast<std::int32_t>(layer), B);
                    planes.emplace(ops::GdpLayerRecords{record->conv, record->key, record->value,
                                                        record->gate});
                }
                Tensor y_out = y[at(r)].view({g.gate_rows, W, B});
                ops::gdp_decode_layer(row_block_view(proj[at(r)], 0, {C, W, B}), g.conv,
                                      layer_view.conv,
                                      row_block_view(proj[at(r)], C + g.gate_rows, {heads, W, B}),
                                      row_block_view(proj[at(r)], C + g.gate_rows + heads,
                                                     {ops::kGdpHouseholder, heads, W, B}),
                                      row_block_view(proj[at(r)], C, {g.gate_rows, W, B}), g.a_log,
                                      g.dt_bias, g.output_norm, eps, layer_view.recurrent,
                                      *col.source_slots, *col.destination_slots,
                                      col.valid_columns != nullptr ? *col.valid_columns : Tensor{},
                                      planes ? &*planes : nullptr, y_out, s(r));
                return;
            }
            // Prefill: the chunked recurrence from the source slot into the destination slot.
            std::array<Tensor, 4> parts{qkv[at(r)], gate[at(r)], decay[at(r)], beta[at(r)]};
            split_row_blocks(proj[at(r)], parts, s(r));
            const Tensor x_qkv = parts[0].view({C, W, B});
            const Tensor& z    = parts[1];
            const Tensor a3    = parts[2].view({heads, T});
            const Tensor b3    = parts[3].view({ops::kGdpHouseholder, heads, T});
            Tensor q_out       = q[at(r)].view({g.query_rows, W, B});
            Tensor k_out       = k[at(r)].view({g.key_rows, W, B});
            Tensor v_out       = v[at(r)].view({g.value_rows, W, B});
            ops::gdp_conv_silu(x_qkv, g.conv, layer_view.conv, *col.source_slots,
                               *col.destination_slots, true, nullptr, q_out, k_out, v_out, s(r));
            tap(b, "gdp.q", r, q[at(r)]);
            tap(b, "gdp.k", r, k[at(r)]);
            tap(b, "gdp.v", r, v[at(r)]);
            Tensor& out      = o[at(r)];
            Tensor state_in  = state(r).linear->recurrent_slot(layer, col.source_slot);
            Tensor state_out = state(r).linear->recurrent_slot(layer, col.destination_slot);
            {
                // One call per piece between the chunk's GDP restarts: the first from the
                // source slot, the others from the destination the previous piece wrote.
                const Tensor q4 = q[at(r)].view({ops::kGdpKeyDim, heads, T});
                const Tensor k4 = k[at(r)].view({ops::kGdpKeyDim, ops::kGdpHouseholder, heads, T});
                const Tensor v4 =
                    v[at(r)].view({ops::kGdpValueDim, ops::kGdpHouseholder, heads, T});
                std::int32_t begin = 0;
                for (std::size_t i = 0; i <= col.gdp_restarts.size(); ++i) {
                    const std::int32_t end = i < col.gdp_restarts.size() ? col.gdp_restarts[i] : T;
                    if (end <= begin || end > T) {
                        throw std::invalid_argument(
                            "Mistral 5 GDP restarts are not inside the chunk");
                    }
                    const std::int32_t n = end - begin;
                    auto scope           = work(r).scope();
                    Tensor piece_out     = out.slice(2, begin, n);
                    ops::gated_delta_product(
                        q4.slice(2, begin, n), k4.slice(3, begin, n), v4.slice(3, begin, n),
                        a3.slice(1, begin, n), b3.slice(2, begin, n), g.a_log, g.dt_bias, work(r),
                        begin == 0 ? state_in : state_out, state_out, piece_out,
                        DeviceExecutionView{s(r), r_[at(r)].execution.multiprocessor_count});
                    begin = end;
                }
            }
            tap(b, "gdp.o", r, out);
            ops::gdp_output_gate_norm(out, z.view({ops::kGdpValueDim, heads, T}), g.output_norm,
                                      eps, y[at(r)], s(r));
            tap(b, "gdp.y", r, y[at(r)]);
        });
    } else {
        reserve(ops::gated_delta_product_workspace_bytes(heads, first_, last_));
    }
    each([&](int r) {
        linear(r, y[at(r)], block(r, b).gdp->output, u[at(r)]);
        tap(b, "gdp.out_part", r, u[at(r)]);
    });
    exchange(u, staging);
    tap(b, "u_mix", 0, u[0]);
    (void)H;
}

template <class Arena>
void Forward<Arena>::dsa_mixer(std::size_t b, const RankTensors& x, RankTensors& u,
                               const RankTensors& staging) {
    const std::int32_t T = columns(), H = hidden();
    const auto& a0                 = *block(0, b).attention;
    const std::int32_t D           = dimension(config_.head_dim);
    const std::int32_t index_heads = dimension(config_.dsa.heads);
    const std::int32_t index_dim   = dimension(config_.dsa.head_dim);
    const std::int32_t top_k       = dimension(config_.dsa.top_k);
    const std::uint32_t layer      = config_.blocks[b].attention;
    std::array<std::optional<typename Arena::Scope>, 2> scopes;
    for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
    const std::int32_t rank_rows = a0.query_heads * D;
    RankTensors kv_proj          = alloc(DType::BF16, {2 * a0.kv_rows, T});
    RankTensors q                = alloc(DType::BF16, {rank_rows, T});
    RankTensors k                = alloc(DType::BF16, {a0.kv_rows, T});
    RankTensors v                = alloc(DType::BF16, {a0.kv_rows, T});
    RankTensors xq               = alloc(DType::BF16, {H, T});
    RankTensors iq               = alloc(DType::BF16, {index_heads * index_dim, T});
    RankTensors kw               = alloc(DType::BF16, {index_dim + index_heads, T});
    RankTensors ikey             = alloc(DType::BF16, {index_dim, T});
    RankTensors hw               = alloc(DType::BF16, {index_heads, T});
    RankTensors sel              = alloc(DType::I32, {top_k, T});
    RankTensors counts           = alloc(DType::I32, {T});
    RankTensors attended         = alloc(DType::BF16, {rank_rows, T});
    each([&](int r) {
        linear(r, x[at(r)], block(r, b).attention->query, q[at(r)]);
        linear(r, x[at(r)], block(r, b).attention->kv, kv_proj[at(r)]);
        tap(b, "attn.q", r, q[at(r)]);
        tap(b, "attn.kv", r, kv_proj[at(r)]);
    });
    if constexpr (kExecute) {
        each([&](int r) {
            const auto& p = *block(r, b).attention;
            ops::layer_norm(x[at(r)], p.indexer.query_norm_weight, p.indexer.query_norm_bias,
                            config_.dsa.norm_eps, xq[at(r)], s(r));
            tap(b, "attn.xq", r, xq[at(r)]);
        });
    }
    each([&](int r) {
        const auto& p = *block(r, b).attention;
        linear(r, xq[at(r)], p.indexer.query, iq[at(r)]);
        linear(r, x[at(r)], p.indexer.key_weights, kw[at(r)]);
        tap(b, "attn.iq", r, iq[at(r)]);
        tap(b, "attn.kw", r, kw[at(r)]);
    });
    if constexpr (kExecute) {
        // K/V and indexer keys, then the selection of columns [first, first + n).
        const auto select = [&](int r, std::int32_t first, std::int32_t n) {
            const auto& p             = *block(r, b).attention;
            const ForwardColumns& col = c(r);
            const std::int32_t W = col.width, B = col.batch;
            if (state(r).kv == nullptr || col.cache_positions == nullptr ||
                col.table_rows == nullptr) {
                throw std::invalid_argument("Mistral 5 attention needs its KV pool and columns");
            }
            const ops::DsaKvLayerView kv = state(r).kv->text_kv.layer_view(layer);
            const Tensor valid = col.valid_columns != nullptr ? *col.valid_columns : Tensor{};
            // I32 [W,B]: an ordinary decode batch passes its positions as [B].
            const Tensor positions = col.cache_positions->view({W, B});
            std::array<Tensor, 2> kv_parts{k[at(r)], v[at(r)]};
            std::array<Tensor, 2> kw_parts{ikey[at(r)], hw[at(r)]};
            split_row_blocks(kv_proj[at(r)], kv_parts, s(r));
            split_row_blocks(kw[at(r)], kw_parts, s(r));
            const auto& [tk, tv]            = kv_parts;
            const auto& [key, head_weights] = kw_parts;
            ops::dsa_append(tk.view({D, W, B}), tv.view({D, W, B}), key.view({index_dim, W, B}),
                            p.indexer.key_norm_weight, p.indexer.key_norm_bias, positions, valid,
                            *col.table_rows, kv, s(r));
            Tensor selected = sel[at(r)].view({top_k, W, B}).slice(1, first, n);
            Tensor count    = counts[at(r)].view({W, B}).slice(0, first, n);
            auto scope      = work(r).scope();
            ops::dsa_select(iq[at(r)].view({index_dim, index_heads, W, B}).slice(2, first, n),
                            head_weights.view({index_heads, W, B}).slice(1, first, n),
                            positions.slice(0, first, n), valid, *col.table_rows, kv, top_k,
                            col.max_visible, work(r), selected, count, s(r));
        };
        const auto attend = [&](int r) {
            const auto& p             = *block(r, b).attention;
            const ForwardColumns& col = c(r);
            const std::int32_t W = col.width, B = col.batch;
            const ops::DsaKvLayerView kv = state(r).kv->text_kv.layer_view(layer);
            const Tensor valid     = col.valid_columns != nullptr ? *col.valid_columns : Tensor{};
            const Tensor positions = col.cache_positions->view({W, B});
            const Tensor tq        = q[at(r)];
            Tensor selected        = sel[at(r)].view({top_k, W, B});
            Tensor count           = counts[at(r)].view({W, B});
            if (r == 0 && state(0).taps != nullptr &&
                state(0).taps->wants(static_cast<std::int32_t>(b))) {
                state(0).taps->topk(static_cast<std::int32_t>(b), selected, count,
                                    col.first_position, s(0));
            }
            Tensor out        = attended[at(r)].view({D, p.query_heads, W, B});
            auto scope        = work(r).scope();
            const float scale = 1.0F / std::sqrt(static_cast<float>(D));
            if (const ops::DsaStagingRegion* region = state(r).kv->text_kv.staging()) {
                staged_dsa_attention(tq.view({D, p.query_heads, W, B}), selected, count, positions,
                                     valid, *col.table_rows, kv, *region,
                                     static_cast<std::int32_t>(layer), col.prefill, col.max_visible,
                                     scale, work(r), out, s(r));
            } else {
                ops::dsa_attention(tq.view({D, p.query_heads, W, B}), selected, count,
                                   *col.table_rows, kv, scale, work(r), out, s(r));
            }
            tap(b, "attn.o", r, attended[at(r)]);
        };
        if (splits_selection()) {
            const std::int32_t half = T / 2;
            each([&](int r) { select(r, r * half, half); });
            ops::allgather_halves(sel, *tp_.execution, *tp_.events);
            ops::allgather_halves({counts[0].view({1, T}), counts[1].view({1, T})}, *tp_.execution,
                                  *tp_.events);
            each(attend);
        } else {
            each([&](int r) {
                select(r, 0, c(r).width);
                attend(r);
            });
        }
    } else {
        for (int r = 0; r < width_; ++r) {
            const ForwardColumns& col = c(r);
            const std::int32_t W      = col.width > 0 ? col.width : last_;
            const std::int32_t B      = col.batch > 0 ? col.batch : 1;
            reserve(ops::dsa_select_workspace_bytes(col.max_visible, W, B, top_k), r);
            const std::size_t attention = ops::dsa_attention_workspace_bytes(
                block(r, b).attention->query_heads, last_, top_k);
            // Active KV in RAM stages the selection (execution/kv_staging.h): its rewritten
            // selection is planned whether or not the pools are Host planes.
            reserve(attention + staged_dsa_attention_workspace_bytes(col.prefill, W * B, top_k,
                                                                     col.max_visible),
                    r);
        }
    }
    each([&](int r) {
        linear(r, attended[at(r)], block(r, b).attention->output, u[at(r)]);
        tap(b, "attn.out_part", r, u[at(r)]);
    });
    exchange(u, staging);
    tap(b, "u_mix", 0, u[0]);
}

template <class Arena>
bool Forward<Arena>::splits_selection() const {
    if constexpr (kExecute) {
        const ForwardColumns& col = c(0);
        return width_ == 2 && col.prefill && col.batch == 1 && col.valid_columns == nullptr &&
               col.width >= kSplitSelectionColumns && col.width % 2 == 0 &&
               col.max_visible >= kSplitSelectionKeys &&
               static_cast<std::size_t>(config_.dsa.top_k) * sizeof(std::int32_t) / 2 <=
                   exchange_column_bytes(config_);
    } else {
        return false;
    }
}

template <class Arena>
void Forward<Arena>::moe_routed(std::size_t b, Buffers& buffers) {
    const std::int32_t T = columns();
    const std::int32_t k = dimension(config_.experts_per_token);
    if constexpr (kExecute) {
        each([&](int r) {
            const auto& m = *block(r, b).moe;
            if (const auto& routed = r_[at(r)].routed) {
                CUDA_CHECK(cudaEventRecord(routed->shortcut_ready, s(r)));
                CUDA_CHECK(cudaStreamWaitEvent(routed->stream, routed->shortcut_ready, 0));
            }
            const cudaStream_t R = routed_stream(r);
            ops::moe_sigmoid_route(
                buffers.sc[at(r)], m.router, m.router_bias, k, config_.route_scale,
                buffers.ids[at(r)], buffers.weights[at(r)], R, c(r).valid_columns,
                columns() <= ops::kMoeSigmoidRouteWorkspaceMaxColumns ? &buffers.route_work[at(r)]
                                                                      : nullptr);
            if (r == 0 && state(0).taps != nullptr &&
                state(0).taps->wants(static_cast<std::int32_t>(b))) {
                state(0).taps->route(static_cast<std::int32_t>(b), buffers.ids[0],
                                     buffers.weights[0], c(0).first_position, R);
            }
        });
    }
    // The router reads the same columns: the projection runs beside its selection.
    each([&](int r) {
        linear(r, buffers.sc[at(r)], block(r, b).moe->down, buffers.latent[at(r)], true, true);
        tap(b, "moe.latent", r, buffers.latent[at(r)], true);
    });
    if constexpr (kExecute) {
        each([&](int r) {
            const auto& m = *block(r, b).moe;
            auto& arena   = routed_work(r);
            auto scope    = arena.scope();
            if (M5RoutedExperts* experts = state(r).experts) {
                const M5ExpertBank& bank =
                    state(r).expert_banks[static_cast<std::size_t>(m.moe_layer)];
                experts->routed(m.moe_layer, bank, buffers.latent[at(r)], buffers.ids[at(r)],
                                buffers.weights[at(r)], arena, routed_stream(r));
                experts->run(m.moe_layer, bank, buffers.latent[at(r)], buffers.ids[at(r)],
                             buffers.weights[at(r)], buffers.partial[at(r)], arena,
                             routed_stream(r));
            } else {
                const ops::MoeBankRelu2 bank{m.bank.up, m.bank.down, m.bank.first_expert,
                                             m.bank.down_layout};
                ops::moe_bank_relu2(buffers.latent[at(r)], buffers.ids[at(r)],
                                    buffers.weights[at(r)], bank, ops::MoeBankOutput::Store,
                                    buffers.partial[at(r)], arena, routed_stream(r));
            }
            tap(b, "moe.partial", r, buffers.partial[at(r)], true);
            if (const auto& routed = r_[at(r)].routed) {
                CUDA_CHECK(cudaEventRecord(routed->routed_ready, routed->stream));
            }
        });
    } else {
        reserve(routed_experts_workspace_bytes(config_, last_), -1, true);
    }
    (void)T;
}

template <class Arena>
bool Forward<Arena>::pairs_exchange() const {
    if constexpr (kExecute) {
        return width_ == 2 && !c(0).prefill && lane_ < 0 &&
               ops::allreduce_sum_pair_fits(exchange_bytes(),
                                            static_cast<std::size_t>(config_.expert_latent) *
                                                static_cast<std::size_t>(columns()) * sizeof(float),
                                            *tp_.execution, *tp_.events);
    } else {
        return false;
    }
}

template <class Arena>
void Forward<Arena>::moe_exchange(std::size_t b, Buffers& buffers) {
    if constexpr (kExecute) {
        each([&](int r) {
            if (const auto& routed = r_[at(r)].routed) {
                CUDA_CHECK(cudaStreamWaitEvent(s(r), routed->routed_ready, 0));
            }
        });
        if (pairs_exchange()) {
            ops::allreduce_sum_pair(buffers.ffn_out, buffers.staging, buffers.partial,
                                    buffers.partial_staging, *tp_.execution, *tp_.events);
            tap(b, "ffn_out", 0, buffers.ffn_out[0]);
        } else if (width_ == 2 && lane_ >= 0) {
            ops::allreduce_sum_f32_begin(buffers.partial, buffers.partial_staging, *tp_.execution,
                                         *tp_.events, partial_lane(lane_));
            partial_open_[at(lane_)] = true;
        } else if (width_ == 2) {
            ops::allreduce_sum_f32(buffers.partial, buffers.partial_staging, nullptr,
                                   *tp_.execution, *tp_.events);
        }
        experts_exchanged(b);
    } else {
        (void)b;
        (void)buffers;
    }
}

template <class Arena>
void Forward<Arena>::moe_join(std::size_t b, Buffers& buffers) {
    const std::int32_t T = columns();
    const std::int32_t L = dimension(config_.expert_latent);
    std::array<std::optional<typename Arena::Scope>, 2> scopes;
    for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
    RankTensors latent = alloc(DType::BF16, {L, T});
    if constexpr (kExecute) {
        if (lane_ >= 0 && partial_open_[at(lane_)]) {
            partial_open_[at(lane_)] = false;
            ops::allreduce_sum_f32_finish(buffers.partial, buffers.partial_staging, *tp_.execution,
                                          *tp_.events, partial_lane(lane_));
        }
        each([&](int r) {
            ops::rmsnorm_f32(buffers.partial[at(r)], block(r, b).moe->latent_norm,
                             config_.rms_norm_eps, latent[at(r)], s(r));
            tap(b, "moe.r", r, latent[at(r)]);
        });
    }
    each([&](int r) {
        linear(r, latent[at(r)], block(r, b).moe->up, buffers.routed[at(r)]);
        tap(b, "moe.routed", r, buffers.routed[at(r)]);
    });
}

template <class Arena>
void Forward<Arena>::experts_exchanged(std::size_t b) {
    if constexpr (kExecute) {
        if (width_ != 2) { return; }
        each([&](int r) {
            M5RoutedExperts* experts = state(r).experts;
            if (experts == nullptr) { return; }
            experts->exchanged(block(r, b).moe->moe_layer, s(r));
        });
    } else {
        (void)b;
    }
}

template <class Arena>
void Forward<Arena>::relu2_ffn(std::size_t b, const RankTensors& x,
                               std::array<const LinearParameters*, 2> up,
                               std::array<const LinearParameters*, 2> down,
                               std::int32_t intermediate, RankTensors& out,
                               const RankTensors& staging, bool pair) {
    const std::int32_t T = columns();
    std::array<std::optional<typename Arena::Scope>, 2> scopes;
    for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
    RankTensors h = alloc(DType::BF16, {intermediate, T});
    if constexpr (kExecute) {
        each([&](int r) {
            auto scope = work(r).scope();
            ops::linear_relu2(x[at(r)], up[at(r)]->weight, h[at(r)], work(r), s(r));
            tap(b, "ffn.h", r, h[at(r)]);
        });
    } else {
        reserve(ops::linear_relu2_workspace_bytes(intermediate, hidden(), first_, last_));
    }
    each([&](int r) {
        linear(r, h[at(r)], *down[at(r)], out[at(r)]);
        tap(b, "ffn.out_part", r, out[at(r)]);
    });
    if (pair) { return; }
    exchange(out, staging);
    tap(b, "ffn_out", 0, out[0]);
}

} // namespace ninfer::models::mistral5::execution
