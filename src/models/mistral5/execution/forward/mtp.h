#pragma once

// The Mistral 5 MTP layer: one module shared by the three
// draft depths, on one residual stream.
//
//   x  = stem([RMSNorm_e(embed(tok)); RMSNorm_h(h)])          6144 -> 3072
//   r  = x + DSA(RMSNorm_attn(x))                             MTP pool (BF16 K/V, FP8 indexer)
//   u  = LatentMoE(RMSNorm_ffn(r), shortcut = RMSNorm_sc(x))  routed on the shortcut, shared on r
//   x' = RMSNorm_final(r + u)                                  -> the Text output head; next depth
//
// h is the target's x_final (depth 1) or the previous depth's x'. The mixer and the MoE are the
// Text block's (execution/forward/blocks.h) over the MTP layer's parameters and its own pool,
// in the serial order on each rank's stream. At tp 2 the stem, the norms, K/V and the indexer are
// replicated, the query heads and the shared expert split, the routed experts partitioned like
// the Text layers': the same exchanges X0 (attention output), X1 (routed partial, FP32) and X2
// (shared expert output). Prompt columns that propose nothing run `append_only`: the stem and the
// K/V and indexer append.
//
// One template serves execution (WorkspaceArena) and startup sizing (WorkspaceLayoutBuilder).

#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/mistral5/config.h"
#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/kv_staging.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/state/decoder_state.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/copy_rows.h"
#include "ninfer/ops/dsa.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/layer_norm.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/linear_relu2.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/moe_sigmoid_route.h"
#include "ninfer/ops/residual_add.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/rmsnorm_f32.h"
#include "ninfer/ops/scatter.h"
#include "ops/launcher/concat_rows.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::models::mistral5::execution {

template <class Arena>
class MtpForward {
public:
    static constexpr bool kExecute = std::is_same_v<Arena, WorkspaceArena>;
    using RankTensors              = std::array<Tensor, 2>;

    struct Rank {
        const TextConfig* config     = nullptr; // the rank's geometry
        const Parameters* parameters = nullptr; // with the MTP layer
        Arena* work                  = nullptr;
        cudaStream_t stream          = nullptr;
        int device                   = 0;
        // width/batch, cache_positions, valid_columns, table_rows (MTP rows), max_visible.
        ForwardColumns columns;
        const DsaKvCache* kv = nullptr; // the MTP pool
        // The routed-expert backend and the stored banks (ForwardState); null: moe_bank_relu2.
        M5RoutedExperts* experts = nullptr;
        std::span<const M5ExpertBank> expert_banks;
    };

    MtpForward(const TextConfig& config, std::array<Rank, 2> ranks, int width,
               ForwardCollectives collectives, std::int32_t first, std::int32_t last)
        : config_(config), r_(std::move(ranks)), width_(width), tp_(collectives), first_(first),
          last_(last) {
        if (first_ <= 0 || last_ < first_ || (width_ != 1 && width_ != 2)) {
            throw std::invalid_argument("Mistral 5 MTP forward shape is invalid");
        }
        for (int r = 0; r < width_; ++r) {
            const Rank& rank = r_[at(r)];
            if (rank.config == nullptr || rank.parameters == nullptr || rank.work == nullptr ||
                !rank.parameters->mtp) {
                throw std::invalid_argument("Mistral 5 MTP forward rank " + std::to_string(r) +
                                            " has no MTP Parameters");
            }
            if constexpr (kExecute) {
                if (rank.kv == nullptr || rank.columns.cache_positions == nullptr ||
                    rank.columns.table_rows == nullptr) {
                    throw std::invalid_argument("Mistral 5 MTP forward needs its pool and rows");
                }
            }
        }
        if constexpr (kExecute) {
            if (width_ == 2 &&
                (tp_.execution == nullptr || tp_.events == nullptr || tp_.execution->tp != 2)) {
                throw std::invalid_argument("Mistral 5 MTP forward at tp 2 has no collectives");
            }
        }
    }

    // ids I32 [T] and h BF16 [H,T] per rank; x' BF16 [H,T] per rank (untouched with
    // `append_only`).
    void run(const RankTensors& ids, const RankTensors& hidden, RankTensors& out,
             bool append_only) {
        const std::int32_t T = columns(), H = dimension(config_.hidden_size);
        auto scopes   = scope_all();
        RankTensors x = alloc(DType::BF16, {H, T});
        stem(ids, hidden, x);
        RankTensors sc = alloc(DType::BF16, {H, T});
        if (!append_only) {
            norm(
                x, [](const MtpParameters& m) -> const Tensor& { return m.moe.shortcut_norm; }, sc);
        }
        RankTensors xa = alloc(DType::BF16, {H, T});
        norm(x, [](const MtpParameters& m) -> const Tensor& { return m.attn_norm; }, xa);
        RankTensors u       = alloc(DType::BF16, {H, T});
        RankTensors staging = alloc(DType::BF16, {H, T});
        attention(xa, u, staging, append_only);
        if (append_only) { return; }
        // r = x + attention, in place in x.
        if constexpr (kExecute) {
            each([&](int r) { ops::residual_add(u[at(r)], x[at(r)], s(r)); });
        }
        RankTensors xf = alloc(DType::BF16, {H, T});
        norm(x, [](const MtpParameters& m) -> const Tensor& { return m.ffn_norm; }, xf);
        RankTensors routed = alloc(DType::BF16, {H, T});
        RankTensors shared = alloc(DType::BF16, {H, T});
        moe(sc, routed);
        relu2_shared(xf, shared, staging);
        // u = routed + shared; r + u, then the final norm.
        if constexpr (kExecute) {
            each([&](int r) {
                ops::residual_add(shared[at(r)], routed[at(r)], s(r));
                ops::residual_add(routed[at(r)], x[at(r)], s(r));
            });
        }
        norm(x, [](const MtpParameters& m) -> const Tensor& { return m.final_norm; }, out);
    }

    // Startup sizing: run() over the planned interval.
    void plan(bool append_only) {
        static_assert(!kExecute);
        RankTensors none, out;
        run(none, none, out, append_only);
    }

private:
    [[nodiscard]] static std::size_t at(int r) { return static_cast<std::size_t>(r); }

    [[nodiscard]] const MtpParameters& mtp(int r) const { return *r_[at(r)].parameters->mtp; }

    [[nodiscard]] Arena& work(int r) const { return *r_[at(r)].work; }

    [[nodiscard]] cudaStream_t s(int r) const { return r_[at(r)].stream; }

    [[nodiscard]] const ForwardColumns& c(int r) const { return r_[at(r)].columns; }

    [[nodiscard]] const TextConfig& rc() const { return *r_[0].config; }

    [[nodiscard]] std::int32_t columns() const {
        if constexpr (kExecute) {
            return r_[0].columns.width * r_[0].columns.batch;
        } else {
            return last_;
        }
    }

    template <class Body>
    void each(Body&& body) {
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

    [[nodiscard]] std::array<std::optional<typename Arena::Scope>, 2> scope_all() {
        std::array<std::optional<typename Arena::Scope>, 2> scopes;
        for (int r = 0; r < width_; ++r) { scopes[at(r)].emplace(work(r).scope()); }
        return scopes;
    }

    [[nodiscard]] RankTensors alloc(DType dtype, std::initializer_list<std::int32_t> shape) {
        RankTensors out;
        for (int r = 0; r < width_; ++r) { out[at(r)] = work(r).alloc(dtype, shape); }
        return out;
    }

    void reserve(std::size_t bytes, int rank = -1) {
        if constexpr (!kExecute) {
            if (bytes == 0) { return; }
            for (int r = 0; r < width_; ++r) {
                if (rank >= 0 && rank != r) { continue; }
                auto scope = work(r).scope();
                (void)work(r).alloc_bytes(bytes);
            }
        } else {
            (void)bytes;
            (void)rank;
        }
    }

    void linear(int r, const Tensor& x, const LinearParameters& p, Tensor& out) {
        if constexpr (kExecute) {
            auto scope = work(r).scope();
            ops::linear(x, p.weight, out, p.policy, work(r), s(r));
        } else {
            (void)x;
            (void)out;
            reserve(ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                         p.policy, first_, last_) +
                        ops::linear_optional_workspace_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                             last_),
                    r);
        }
    }

    Tensor split_rows(int r, const Tensor& source, std::int32_t row0, std::int32_t rows,
                      const Tensor& destination) {
        if constexpr (kExecute) {
            const std::int64_t cols   = source.numel() / source.ne[0];
            const std::size_t element = dtype_size(source.dtype);
            if (cols == 1) {
                Tensor view = destination;
                view.data =
                    static_cast<std::byte*>(source.data) + static_cast<std::size_t>(row0) * element;
                return view;
            }
            ops::copy_rows(destination.data,
                           static_cast<const std::byte*>(source.data) +
                               static_cast<std::size_t>(row0) * element,
                           static_cast<std::size_t>(source.ne[0]) * element,
                           static_cast<std::size_t>(rows) * element, static_cast<std::size_t>(cols),
                           s(r));
        } else {
            (void)r;
            (void)source;
            (void)row0;
            (void)rows;
        }
        return destination;
    }

    void exchange(RankTensors& x, const RankTensors& staging) {
        if constexpr (kExecute) {
            if (width_ == 2) { ops::allreduce_sum(x, staging, *tp_.execution, *tp_.events); }
        } else {
            (void)x;
            (void)staging;
        }
    }

    template <class Weight>
    void norm(const RankTensors& x, Weight weight, RankTensors& out) {
        if constexpr (kExecute) {
            each([&](int r) {
                ops::rmsnorm(x[at(r)], weight(mtp(r)), config_.rms_norm_eps, false, out[at(r)],
                             s(r));
            });
        } else {
            (void)x;
            (void)weight;
            (void)out;
        }
    }

    void stem(const RankTensors& ids, const RankTensors& hidden, RankTensors& x) {
        const std::int32_t T = columns(), H = dimension(config_.hidden_size);
        auto scopes     = scope_all();
        RankTensors e   = alloc(DType::BF16, {H, T});
        RankTensors en  = alloc(DType::BF16, {H, T});
        RankTensors hn  = alloc(DType::BF16, {H, T});
        RankTensors cat = alloc(DType::BF16, {2 * H, T});
        if constexpr (kExecute) {
            each([&](int r) {
                const MtpParameters& m = mtp(r);
                ops::embedding(ids[at(r)], r_[at(r)].parameters->text.token_embedding, e[at(r)],
                               s(r));
                // Image prompts: the merged image rows at their (shifted) columns.
                const ForwardColumns& c = r_[at(r)].columns;
                if (c.image_rows != nullptr) {
                    ops::scatter(*c.image_rows, *c.image_columns, e[at(r)], s(r));
                }
                ops::rmsnorm(e[at(r)], m.embedding_norm, config_.rms_norm_eps, false, en[at(r)],
                             s(r));
                ops::rmsnorm(hidden[at(r)], m.hidden_norm, config_.rms_norm_eps, false, hn[at(r)],
                             s(r));
                ops::detail::concat_rows_bf16_launch(en[at(r)], hn[at(r)], cat[at(r)], s(r));
            });
        }
        each([&](int r) { linear(r, cat[at(r)], mtp(r).stem, x[at(r)]); });
    }

    void attention(const RankTensors& x, RankTensors& u, const RankTensors& staging,
                   bool append_only) {
        const std::int32_t T = columns(), H = dimension(config_.hidden_size);
        const AttentionParameters& a0  = mtp(0).attention;
        const std::int32_t D           = dimension(config_.head_dim);
        const std::int32_t index_heads = dimension(config_.mtp_dsa.heads);
        const std::int32_t index_dim   = dimension(config_.mtp_dsa.head_dim);
        const std::int32_t top_k       = dimension(config_.mtp_dsa.top_k);
        auto scopes                    = scope_all();
        const std::int32_t rank_rows   = a0.query_heads * D;
        RankTensors kv_proj            = alloc(DType::BF16, {2 * a0.kv_rows, T});
        RankTensors q                  = alloc(DType::BF16, {rank_rows, T});
        RankTensors k                  = alloc(DType::BF16, {a0.kv_rows, T});
        RankTensors v                  = alloc(DType::BF16, {a0.kv_rows, T});
        RankTensors xq                 = alloc(DType::BF16, {H, T});
        RankTensors iq                 = alloc(DType::BF16, {index_heads * index_dim, T});
        RankTensors kw                 = alloc(DType::BF16, {index_dim + index_heads, T});
        RankTensors ikey               = alloc(DType::BF16, {index_dim, T});
        RankTensors hw                 = alloc(DType::BF16, {index_heads, T});
        RankTensors sel                = alloc(DType::I32, {top_k, T});
        RankTensors counts             = alloc(DType::I32, {T});
        RankTensors attended           = alloc(DType::BF16, {rank_rows, T});
        each([&](int r) {
            if (!append_only) { linear(r, x[at(r)], mtp(r).attention.query, q[at(r)]); }
            linear(r, x[at(r)], mtp(r).attention.kv, kv_proj[at(r)]);
        });
        if (!append_only) {
            if constexpr (kExecute) {
                each([&](int r) {
                    const auto& p = mtp(r).attention;
                    ops::layer_norm(x[at(r)], p.indexer.query_norm_weight,
                                    p.indexer.query_norm_bias, config_.mtp_dsa.norm_eps, xq[at(r)],
                                    s(r));
                });
            }
            each([&](int r) { linear(r, xq[at(r)], mtp(r).attention.indexer.query, iq[at(r)]); });
        }
        each([&](int r) { linear(r, x[at(r)], mtp(r).attention.indexer.key_weights, kw[at(r)]); });
        if constexpr (kExecute) {
            each([&](int r) {
                const auto& p             = mtp(r).attention;
                const ForwardColumns& col = c(r);
                const std::int32_t W = col.width, B = col.batch;
                const ops::DsaKvLayerView kv = r_[at(r)].kv->layer_view(0);
                const Tensor valid = col.valid_columns != nullptr ? *col.valid_columns : Tensor{};
                Tensor tq          = q[at(r)];
                Tensor tk          = split_rows(r, kv_proj[at(r)], 0, p.kv_rows, k[at(r)]);
                Tensor tv          = split_rows(r, kv_proj[at(r)], p.kv_rows, p.kv_rows, v[at(r)]);
                Tensor key         = split_rows(r, kw[at(r)], 0, index_dim, ikey[at(r)]);
                ops::dsa_append(tk.view({D, W, B}), tv.view({D, W, B}), key.view({index_dim, W, B}),
                                p.indexer.key_norm_weight, p.indexer.key_norm_bias,
                                *col.cache_positions, valid, *col.table_rows, kv, s(r));
                if (append_only) { return; }
                Tensor head_weights = split_rows(r, kw[at(r)], index_dim, index_heads, hw[at(r)]);
                Tensor selected     = sel[at(r)].view({top_k, W, B});
                Tensor count        = counts[at(r)].view({W, B});
                {
                    auto scope = work(r).scope();
                    ops::dsa_select(iq[at(r)].view({index_dim, index_heads, W, B}),
                                    head_weights.view({index_heads, W, B}), *col.cache_positions,
                                    valid, *col.table_rows, kv, top_k, col.max_visible, work(r),
                                    selected, count, s(r));
                }
                Tensor out        = attended[at(r)].view({D, p.query_heads, W, B});
                auto scope        = work(r).scope();
                const float scale = 1.0F / std::sqrt(static_cast<float>(D));
                if (const ops::DsaStagingRegion* region = r_[at(r)].kv->staging()) {
                    staged_dsa_attention(tq.view({D, p.query_heads, W, B}), selected, count,
                                         col.cache_positions->view({W, B}), valid, *col.table_rows,
                                         kv, *region, 0, col.prefill, col.max_visible, scale,
                                         work(r), out, s(r));
                } else {
                    ops::dsa_attention(tq.view({D, p.query_heads, W, B}), selected, count,
                                       *col.table_rows, kv, scale, work(r), out, s(r));
                }
            });
        } else {
            for (int r = 0; r < width_; ++r) {
                const ForwardColumns& col = c(r);
                const std::int32_t W      = col.width > 0 ? col.width : last_;
                const std::int32_t B      = col.batch > 0 ? col.batch : 1;
                reserve(ops::dsa_select_workspace_bytes(col.max_visible, W, B, top_k), r);
                const std::size_t attention =
                    ops::dsa_attention_workspace_bytes(mtp(r).attention.query_heads, last_, top_k);
                // Active KV in RAM stages the selection (execution/kv_staging.h): its rewritten
                // selection is planned whether or not the pools are Host planes.
                reserve(attention + staged_dsa_attention_workspace_bytes(col.prefill, W * B, top_k,
                                                                         col.max_visible),
                        r);
            }
        }
        if (append_only) { return; }
        each([&](int r) { linear(r, attended[at(r)], mtp(r).attention.output, u[at(r)]); });
        exchange(u, staging);
    }

    // The routed experts on the shortcut: router, latent down, experts (FP32 partial), X1 at tp 2,
    // latent norm and up projection into `routed`.
    void moe(const RankTensors& sc, RankTensors& routed) {
        const std::int32_t T = columns();
        const std::int32_t k = dimension(config_.experts_per_token);
        const std::int32_t L = dimension(config_.expert_latent);
        auto scopes          = scope_all();
        RankTensors ids      = alloc(DType::I32, {k, T});
        RankTensors weights  = alloc(DType::FP32, {k, T});
        // The router's workspace serves decode and verification widths only.
        const bool route_workspace = T <= ops::kMoeSigmoidRouteWorkspaceMaxColumns;
        RankTensors rwork;
        if (route_workspace) {
            rwork = alloc(DType::FP32, {2 * dimension(config_.num_experts), T});
        }
        RankTensors latent   = alloc(DType::BF16, {L, T});
        RankTensors partial  = alloc(DType::FP32, {L, T});
        RankTensors pstaging = alloc(DType::FP32, {L, T});
        RankTensors normed   = alloc(DType::BF16, {L, T});
        if constexpr (kExecute) {
            each([&](int r) {
                const MoeParameters& m = mtp(r).moe;
                ops::moe_sigmoid_route(sc[at(r)], m.router, m.router_bias, k, config_.route_scale,
                                       ids[at(r)], weights[at(r)], s(r), c(r).valid_columns,
                                       route_workspace ? &rwork[at(r)] : nullptr);
            });
        }
        each([&](int r) { linear(r, sc[at(r)], mtp(r).moe.down, latent[at(r)]); });
        if constexpr (kExecute) {
            each([&](int r) {
                const MoeParameters& m = mtp(r).moe;
                auto scope             = work(r).scope();
                if (M5RoutedExperts* experts = r_[at(r)].experts) {
                    const M5ExpertBank& bank =
                        r_[at(r)].expert_banks[static_cast<std::size_t>(m.moe_layer)];
                    experts->routed(m.moe_layer, bank, latent[at(r)], ids[at(r)], weights[at(r)],
                                    work(r), s(r));
                    experts->run(m.moe_layer, bank, latent[at(r)], ids[at(r)], weights[at(r)],
                                 partial[at(r)], work(r), s(r));
                } else {
                    const ops::MoeBankRelu2 bank{m.bank.up, m.bank.down, m.bank.first_expert};
                    ops::moe_bank_relu2(latent[at(r)], ids[at(r)], weights[at(r)], bank,
                                        ops::MoeBankOutput::Store, partial[at(r)], work(r), s(r));
                }
            });
            if (width_ == 2) {
                ops::allreduce_sum_f32(partial, pstaging, nullptr, *tp_.execution, *tp_.events);
            }
            each([&](int r) {
                ops::rmsnorm_f32(partial[at(r)], mtp(r).moe.latent_norm, config_.rms_norm_eps,
                                 normed[at(r)], s(r));
            });
        } else {
            reserve(routed_experts_workspace_bytes(config_, last_));
        }
        each([&](int r) { linear(r, normed[at(r)], mtp(r).moe.up, routed[at(r)]); });
    }

    void relu2_shared(const RankTensors& x, RankTensors& out, const RankTensors& staging) {
        const std::int32_t T            = columns();
        const std::int32_t intermediate = dimension(rc().shared_intermediate);
        auto scopes                     = scope_all();
        RankTensors h                   = alloc(DType::BF16, {intermediate, T});
        if constexpr (kExecute) {
            each([&](int r) {
                auto scope = work(r).scope();
                ops::linear_relu2(x[at(r)], mtp(r).moe.shared_up.weight, h[at(r)], work(r), s(r));
            });
        } else {
            reserve(ops::linear_relu2_workspace_bytes(intermediate, dimension(config_.hidden_size),
                                                      first_, last_));
        }
        each([&](int r) { linear(r, h[at(r)], mtp(r).moe.shared_down, out[at(r)]); });
        exchange(out, staging);
    }

    const TextConfig& config_;
    std::array<Rank, 2> r_;
    int width_ = 1;
    ForwardCollectives tp_;
    std::int32_t first_ = 1;
    std::int32_t last_  = 1;
};

} // namespace ninfer::models::mistral5::execution
