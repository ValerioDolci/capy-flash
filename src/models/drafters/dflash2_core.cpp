#include "models/drafters/dflash2_core.h"

#include "core/device.h"
#include "core/settled_copy.h"
#include "ninfer/ops/dflash2_draft.h"
#include "ninfer/ops/glimmer_draft.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::drafters {
namespace {

constexpr std::int32_t kHeadDim    = kDFlash2HeadDim;
constexpr std::int32_t kCandidates = kDFlash2Candidates;
// The arena's alignment padding of every allocation of one call.
constexpr std::size_t kAlignmentAllowance = std::size_t(256) << 10;

[[nodiscard]] std::size_t attention_workspace(const DFlash2Geometry& rank,
                                              const DFlash2Extents& extents) {
    const auto heads = static_cast<std::int32_t>(rank.num_attention_heads);
    if (extents.attention == BlockAttention::Single) {
        return ops::block_attention_workspace_bytes(heads, extents.columns);
    }
    std::size_t bytes = 0;
    for (std::int32_t rows = 1; rows <= extents.rows; ++rows) {
        bytes = std::max(bytes, ops::glimmer_sliding_block_attention_workspace_bytes(
                                    heads, extents.columns / rows, rows));
    }
    return bytes;
}

// The workspace of one materialization, then of one round's blocks (the materialization's buffers
// are released before the blocks').
[[nodiscard]] std::size_t workspace_for(const DFlash2Geometry& geometry,
                                        const DFlash2Geometry& rank,
                                        const DFlash2Extents& extents) {
    const std::size_t H = geometry.hidden_size, N = std::size_t(extents.columns);
    const std::size_t G = std::size_t(extents.proposals()), C = geometry.conv_coefficients();
    const std::size_t q = rank.query_width(), kv = 2 * rank.key_width(), F = rank.intermediate_size;
    const std::size_t materialize =
        extents.context_bytes +
        (2 * H + geometry.num_layers * kv) * std::size_t(extents.context_columns) * 2 +
        kAlignmentAllowance;
    // The blocks' persistent operands (x, coefficients, z), one layer's buffers (scoped), then the
    // candidates of the proposals.
    const std::size_t persistent = (2 * H + C) * N * 2;
    const std::size_t layer =
        (4 * H + 2 * (q + kv) + q + 3 * F) * N * 2 + attention_workspace(rank, extents);
    const std::size_t candidates = H * G * 2 + extents.head_bytes + 2 * kCandidates * G * 2 * 4 +
                                   std::size_t(geometry.selector_rank) * G * 2 +
                                   ops::vocab_top16_workspace_bytes(extents.proposals()) +
                                   ops::candidate_selector_path_workspace_capacity_bytes(
                                       1, extents.proposals(), 1, extents.rows);
    const std::size_t block = persistent + std::max(layer, candidates) + kAlignmentAllowance;
    return std::max(materialize, block) + (std::size_t(4) << 20);
}

void copy(const Tensor& to, const Tensor& from, std::size_t bytes, cudaStream_t stream) {
    CUDA_CHECK(::ninfer::memcpy_device_async(to.data, from.data, bytes, stream));
}

} // namespace

DFlash2Core::DFlash2Core(const DFlash2Geometry& geometry, PerRank<DFlash2CoreRank> ranks, int width,
                         Collectives collectives, const DFlash2Extents& extents)
    : geometry_(geometry), extents_(extents),
      ranks_({ranks[0].rank, ranks[1].rank}, width, collectives) {
    if ((width != 1 && width != 2) || extents.rows < 1 || extents.lanes < 1 ||
        extents.columns < 2 || extents.context_columns < 1 || geometry.block_size < 2 ||
        geometry.head_dim != std::uint32_t(kHeadDim) ||
        geometry.selector_top_k != std::uint32_t(kCandidates) || geometry.num_layers > 8 ||
        geometry.sliding_window > std::uint32_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("DFlash2 drafter: unsupported geometry or bounds");
    }
    const auto H      = static_cast<std::int32_t>(geometry.hidden_size);
    const auto window = static_cast<std::int32_t>(geometry.sliding_window);
    const auto N = extents.columns, G = extents.proposals(), B = extents.rows;
    ranks_.each([&](int r) {
        const DFlash2CoreRank& d = ranks[at(r)];
        if (d.geometry == nullptr || d.operands == nullptr ||
            d.operands->layers.size() != geometry.num_layers) {
            throw std::invalid_argument("DFlash2 drafter: incomplete rank " + std::to_string(r));
        }
        operands_[at(r)]    = d.operands;
        query_heads_[at(r)] = static_cast<std::int32_t>(d.geometry->num_attention_heads);
        kv_heads_[at(r)]    = static_cast<std::int32_t>(d.geometry->num_key_value_heads);
        const auto buffer   = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
            return ranks_.buffer(r, dtype, shape);
        };
        State& own       = state_[at(r)];
        const auto rings = [&](std::vector<ops::DraftKVCacheView>& caches, std::int32_t lanes) {
            for (std::uint32_t l = 0; l < geometry.num_layers; ++l) {
                caches.push_back({buffer(DType::BF16, {kHeadDim, kv_heads_[at(r)], window, lanes}),
                                  buffer(DType::BF16, {kHeadDim, kv_heads_[at(r)], window, lanes}),
                                  window});
            }
        };
        rings(own.caches, extents.lanes);
        // A row whose context is not complete drafts from what its rings hold: finite values.
        for (const auto& cache : own.caches) {
            for (const Tensor& t : {cache.k, cache.v}) {
                CUDA_CHECK(cudaMemsetAsync(t.data, 0, t.bytes(), d.rank.stream));
            }
        }
        own.images.resize(extents.images);
        for (auto& image : own.images) { rings(image, 1); }
        own.masks           = buffer(DType::BF16, {H, G});
        own.residual        = buffer(DType::BF16, {H, N});
        own.positions       = buffer(DType::I32, {extents.context_columns});
        own.block_positions = buffer(DType::I32, {N});
        own.frontier        = buffer(DType::I32, {1});
        own.pairs           = buffer(DType::FP32, {2, kCandidates, G, width});
        own.ids             = buffer(DType::I32, {kCandidates, G});
        own.values          = buffer(DType::FP32, {kCandidates, G});
        own.proposal_q      = buffer(DType::FP32, {kCandidates, G});
        own.anchor          = buffer(DType::I32, {B});
        own.base            = buffer(DType::I32, {B});
        own.drafts          = buffer(DType::I32, {G});
        own.confidence      = buffer(DType::FP32, {2, G});
        ranks_.reserve_workspace(r, workspace_for(geometry, *d.geometry, extents));
    });
}

Tensor DFlash2Core::mask_token(int r) {
    const auto mask = static_cast<std::int32_t>(geometry_.mask_token_id);
    Tensor id       = ranks_.work(r).alloc(DType::I32, {1});
    copy_to_device(id.data, &mask, 4);
    return id;
}

void DFlash2Core::repeat_mask(int r) {
    const Tensor& masks  = state_[at(r)].masks;
    const Tensor first   = masks.slice(1, 0, 1);
    const cudaStream_t s = ranks_.stream(r);
    for (std::int32_t c = 1; c < masks.ne[1]; ++c) {
        copy(masks.slice(1, c, 1), first, first.bytes(), s);
    }
    CUDA_CHECK(cudaStreamSynchronize(s));
    ranks_.work(r).reset();
}

std::size_t DFlash2Core::image_bytes(const DFlash2Geometry& rank) {
    return std::size_t(rank.num_layers) * 2 * rank.key_width() * rank.sliding_window * 2;
}

std::size_t DFlash2Core::planned_bytes(const DFlash2Geometry& geometry, const DFlash2Geometry& rank,
                                       const DFlash2Extents& extents) {
    const std::size_t H = geometry.hidden_size, N = std::size_t(extents.columns);
    const std::size_t G = std::size_t(extents.proposals()), B = std::size_t(extents.rows);
    const std::size_t state = image_bytes(rank) * (std::size_t(extents.lanes) + extents.images) +
                              H * (G + N) * 2 + (std::size_t(extents.context_columns) + N + 1) * 4 +
                              2 * kCandidates * G * 2 * 4 + 3 * kCandidates * G * 4 +
                              2 * (B + G) * 4;
    return state + workspace_for(geometry, rank, extents);
}

void DFlash2Core::tap(std::string_view stage, std::int32_t layer, int r, const Tensor& value,
                      bool every_rank) const {
    if (tap_ != nullptr && (r == 0 || every_rank)) {
        tap_->capture(stage, layer, r, value, ranks_.stream(r));
    }
}

void DFlash2Core::open(Scopes& scopes) const {
    for (int r = 0; r < ranks_.width(); ++r) { scopes[at(r)].emplace(ranks_.work(r).scope()); }
}

PerRank<Tensor> DFlash2Core::eager_frontier(std::int32_t frontier) {
    const PerRank<Tensor> out{state_[0].frontier, state_[1].frontier};
    ranks_.write_word(out, frontier);
    ranks_.reset();
    return out;
}

void DFlash2Core::store_context(const DFlash2Context& c) {
    const auto H               = static_cast<std::int32_t>(geometry_.hidden_size);
    const auto L               = static_cast<std::int32_t>(geometry_.num_layers);
    const float eps            = geometry_.rms_norm_eps;
    const std::int32_t columns = c.rows * c.width;
    if (c.rows < 1 || c.width < 1 || columns > extents_.context_columns || c.lane < 0 ||
        c.lane >= extents_.lanes) {
        throw std::invalid_argument("DFlash2 drafter: a context wider than planned or no lane");
    }
    ranks_.each([&](int r) {
        const DFlash2Operands& p = operands(r);
        State& own               = state_[at(r)];
        WorkspaceArena& work     = ranks_.work(r);
        const cudaStream_t s     = ranks_.stream(r);
        const auto scope         = work.scope();
        const Tensor positions   = own.positions.slice(0, 0, columns);
        for (std::int32_t b = 0; b < c.rows; ++b) {
            const Tensor count = c.count[at(r)].slice(0, b, 1);
            Tensor row         = positions.slice(0, b * c.width, c.width);
            ops::consecutive_positions(c.frontier[at(r)].slice(0, b, 1), &count, row, s);
        }
        Tensor projected = work.alloc(DType::BF16, {H, columns});
        ops::linear(c.features[at(r)], p.feature_projection.weight, projected,
                    p.feature_projection.policy, work, s);
        Tensor context = work.alloc(DType::BF16, {H, columns});
        ops::rmsnorm(projected, p.context_norm, eps, false, context, s);
        tap("context", -1, r, projected);
        tap("context_normed", -1, r, context);
        const bool by_row = c.lanes[at(r)].data != nullptr;
        std::array<Tensor, 8> raw;
        std::array<const Tensor*, 8> raw_views{}, key_norms{};
        std::array<ops::DraftKVCacheView, 8> caches{};
        for (std::int32_t l = 0; l < L; ++l) {
            const auto i                      = std::size_t(l);
            const DFlash2LayerOperands& layer = p.layers[i];
            const ops::DraftKVCacheView& ring = own.caches[i];
            raw[i] = work.alloc(DType::BF16, {layer.context.weight.n, columns});
            ops::linear(context, layer.context.weight, raw[i], layer.context.policy, work, s);
            raw_views[i] = &raw[i];
            key_norms[i] = &layer.key_norm;
            if (by_row) {
                ops::head_rmsnorm_rope(raw[i], 0, ring.k.ne[1], layer.key_norm, layer.key_norm,
                                       positions, geometry_.rope_theta, eps, s);
                caches[i] = ring;
            } else {
                caches[i] = {ring.k.slice(3, c.lane, 1), ring.v.slice(3, c.lane, 1), ring.capacity};
            }
        }
        if (by_row) {
            ops::glimmer_context_store(raw_views, caches, L, positions, c.lanes[at(r)],
                                       c.count[at(r)], s);
        } else {
            ops::context_kv_store(raw_views, key_norms, caches, L, positions, c.count[at(r)],
                                  geometry_.rope_theta, eps, s);
        }
    });
}

void DFlash2Core::begin_blocks(DFlash2Blocks& blocks) {
    const std::int32_t W = blocks.width, N = blocks.rows * W;
    if (blocks.rows < 1 || blocks.rows > extents_.rows || W < 2 || N > extents_.columns) {
        throw std::invalid_argument("DFlash2 drafter: blocks out of range");
    }
    ranks_.each([&](int r) {
        State& own              = state_[at(r)];
        const cudaStream_t s    = ranks_.stream(r);
        blocks.positions[at(r)] = own.block_positions.slice(0, 0, N);
        blocks.residual[at(r)]  = own.residual.slice(1, 0, N);
        for (std::int32_t b = 0; b < blocks.rows; ++b) {
            Tensor row = blocks.positions[at(r)].slice(0, b * W, W);
            ops::consecutive_positions(blocks.frontier[at(r)].slice(0, b, 1), nullptr, row, s);
            const Tensor masks = blocks.residual[at(r)].slice(1, b * W + 1, W - 1);
            copy(masks, own.masks, masks.bytes(), s);
        }
    });
}

void DFlash2Core::run_layers(const DFlash2Blocks& blocks) {
    const auto H         = static_cast<std::int32_t>(geometry_.hidden_size);
    const auto C         = static_cast<std::int32_t>(geometry_.conv_coefficients());
    const auto window    = static_cast<std::int32_t>(geometry_.sliding_window);
    const float eps      = geometry_.rms_norm_eps;
    const float scale    = static_cast<float>(1.0 / std::sqrt(double(kHeadDim)));
    const std::int32_t B = blocks.rows, W = blocks.width, N = B * W;
    PerRank<Tensor> residual = blocks.residual;
    PerRank<Tensor> x, coefficients, z;
    ranks_.each([&](int r) {
        WorkspaceArena& work = ranks_.work(r);
        x[at(r)]             = work.alloc(DType::BF16, {H, N});
        coefficients[at(r)]  = work.alloc(DType::BF16, {C, N});
        z[at(r)]             = work.alloc(DType::BF16, {H, N});
    });
    const auto project = [&](int r, const Tensor& in, const LinearParameters& weight) {
        Tensor out = ranks_.work(r).alloc(DType::BF16, {weight.weight.n, N});
        ops::linear(in, weight.weight, out, weight.policy, ranks_.work(r), ranks_.stream(r));
        return out;
    };
    // The input side of a sublayer's convolution: the norm, the kernel projection of the normed
    // input (kept for the output side) and the convolved input.
    const auto convolve_input = [&](int r, const Tensor& norm, const DFlash2ConvOperands& conv) {
        const cudaStream_t s = ranks_.stream(r);
        Tensor out           = ranks_.work(r).alloc(DType::BF16, {H, N});
        ops::rmsnorm(residual[at(r)], norm, eps, false, x[at(r)], s);
        ops::linear(x[at(r)], conv.kernel_projection.weight, coefficients[at(r)],
                    conv.kernel_projection.policy, ranks_.work(r), s);
        for (std::int32_t b = 0; b < B; ++b) {
            Tensor block = out.slice(1, b * W, W);
            ops::dynamic_conv_input(x[at(r)].slice(1, b * W, W),
                                    coefficients[at(r)].slice(1, b * W, W), conv.base_kernel, block,
                                    s);
        }
        return out;
    };
    // The output side: the convolution of z added to the residual.
    const auto convolve_output = [&](int r, const DFlash2ConvOperands& conv) {
        for (std::int32_t b = 0; b < B; ++b) {
            Tensor block = residual[at(r)].slice(1, b * W, W);
            ops::dynamic_conv_output_add(z[at(r)].slice(1, b * W, W),
                                         coefficients[at(r)].slice(1, b * W, W), conv.base_kernel,
                                         block, ranks_.stream(r));
        }
    };
    const auto attend = [&](int r, const DFlash2LayerOperands& layer, std::uint32_t l,
                            const Tensor& convolved) {
        const cudaStream_t s  = ranks_.stream(r);
        WorkspaceArena& work  = ranks_.work(r);
        const std::int32_t nq = query_heads_[at(r)], nkv = kv_heads_[at(r)];
        Tensor qkv = project(r, convolved, layer.attention_input);
        if (layer.key_value) {
            // The attention reads query and key|value from one column.
            const std::array<Tensor, 2> parts{qkv, project(r, convolved, *layer.key_value)};
            qkv       = work.alloc(DType::BF16, {parts[0].ne[0] + parts[1].ne[0], N});
            auto* row = static_cast<std::byte*>(qkv.data);
            for (const Tensor& part : parts) {
                const std::size_t bytes = std::size_t(part.ne[0]) * 2;
                CUDA_CHECK(cudaMemcpy2DAsync(row, std::size_t(qkv.ne[0]) * 2, part.data, bytes,
                                             bytes, std::size_t(N), cudaMemcpyDeviceToDevice, s));
                row += bytes;
            }
        }
        ops::head_rmsnorm_rope(qkv, nq, nkv, layer.query_norm, layer.key_norm,
                               blocks.positions[at(r)], geometry_.rope_theta, eps, s);
        Tensor out                        = work.alloc(DType::BF16, {nq * kHeadDim, N});
        const ops::DraftKVCacheView& ring = state_[at(r)].caches[l];
        const Tensor& frontier            = blocks.frontier[at(r)];
        if (extents_.attention == BlockAttention::Single) {
            ops::sliding_block_attention(qkv, nq, nkv, ring, frontier, window, scale, work, out, s);
        } else {
            const Tensor& lanes = blocks.lanes[at(r)];
            Tensor rows         = out.view({nq * kHeadDim, W, B});
            ops::glimmer_sliding_block_attention(qkv.view({qkv.ne[0], W, B}), nq, nkv, ring,
                                                 lanes.data != nullptr ? &lanes : nullptr, frontier,
                                                 window, scale, work, rows, s);
        }
        return out;
    };
    // Every rank's `weight` of layer l (the second null at width 1).
    const auto weights = [&](std::uint32_t l, LinearParameters DFlash2LayerOperands::* weight) {
        return PerRank<const LinearParameters*>{
            &(operands_[0]->layers[l].*weight),
            ranks_.width() == 2 ? &(operands_[1]->layers[l].*weight) : nullptr};
    };
    for (std::uint32_t l = 0; l < geometry_.num_layers; ++l) {
        const auto index = static_cast<std::int32_t>(l);
        // One layer's buffers, released before the next layer's.
        Scopes held;
        open(held);
        PerRank<Tensor> heads, product;
        ranks_.each([&](int r) {
            const DFlash2LayerOperands& layer = operands(r).layers[l];
            const Tensor convolved = convolve_input(r, layer.input_norm, layer.attention_conv);
            tap("attention_conv_input", index, r, convolved);
            heads[at(r)] = attend(r, layer, l, convolved);
        });
        ranks_.project_rows(heads, weights(l, &DFlash2LayerOperands::output), z);
        ranks_.each([&](int r) {
            const DFlash2LayerOperands& layer = operands(r).layers[l];
            tap("attention", index, r, z[at(r)]);
            convolve_output(r, layer.attention_conv);
            tap("attention_residual", index, r, residual[at(r)]);
            const Tensor convolved = convolve_input(r, layer.post_attention_norm, layer.mlp_conv);
            tap("mlp_conv_input", index, r, convolved);
            const Tensor gate_up = project(r, convolved, layer.gate_up);
            const std::int32_t F = gate_up.ne[0] / 2;
            product[at(r)]       = ranks_.work(r).alloc(DType::BF16, {F, N});
            ops::silu_mul(gate_up.slice(0, 0, F), gate_up.slice(0, F, F), product[at(r)],
                          ranks_.stream(r));
        });
        ranks_.project_rows(product, weights(l, &DFlash2LayerOperands::down), z);
        ranks_.each([&](int r) {
            tap("mlp", index, r, z[at(r)]);
            convolve_output(r, operands(r).layers[l].mlp_conv);
            tap("residual", index, r, residual[at(r)]);
        });
    }
}

Tensor DFlash2Core::proposal_states(int r, const DFlash2Blocks& blocks, std::int32_t proposals) {
    const std::int32_t W = blocks.width, K = proposals;
    if (K < 1 || K >= W) { throw std::invalid_argument("DFlash2 drafter: proposals out of range"); }
    const Tensor& residual = blocks.residual[at(r)];
    Tensor out             = ranks_.work(r).alloc(DType::BF16, {residual.ne[0], blocks.rows * K});
    for (std::int32_t b = 0; b < blocks.rows; ++b) {
        Tensor row = out.slice(1, b * K, K);
        ops::rmsnorm(residual.slice(1, b * W + 1, K), operands(r).final_norm,
                     geometry_.rms_norm_eps, false, row, ranks_.stream(r));
    }
    return out;
}

Tensor DFlash2Core::candidate_slots(int r, std::int32_t columns) const {
    return {state_[at(r)].pairs.data, DType::FP32, {2, kCandidates, columns, ranks_.width()}};
}

void DFlash2Core::offer_candidates(int r, const Tensor& logits, std::int32_t first) {
    Tensor pairs = candidate_slots(r, logits.ne[1]);
    ops::vocab_top16_slots(logits, first, r, pairs, ranks_.work(r), ranks_.stream(r));
}

void DFlash2Core::select(const DFlash2Walk& walk, const PerRank<Tensor>& states) {
    const std::int32_t B = walk.rows, K = walk.proposals, G = B * K;
    PerRank<Tensor> pairs;
    for (int r = 0; r < ranks_.width(); ++r) { pairs[at(r)] = candidate_slots(r, G); }
    ranks_.sum(pairs);
    ranks_.each([&](int r) {
        const DFlash2Operands& p = operands(r);
        State& own               = state_[at(r)];
        WorkspaceArena& work     = ranks_.work(r);
        const cudaStream_t s     = ranks_.stream(r);
        Tensor ids(own.ids.data, DType::I32, {kCandidates, G});
        Tensor values(own.values.data, DType::FP32, {kCandidates, G});
        ops::vocab_top16_merge(pairs[at(r)], ids, values, s);
        const auto rank  = static_cast<std::int32_t>(geometry_.selector_rank);
        Tensor projected = work.alloc(DType::BF16, {rank, G});
        ops::linear(states[at(r)], p.hidden_projection.weight, projected,
                    p.hidden_projection.policy, work, s);
        // The selector's operands at its alignment: the anchors and their positions in, the drafts
        // out.
        const Tensor anchors = own.anchor.slice(0, 0, B), bases = own.base.slice(0, 0, B);
        copy(anchors, walk.anchor[at(r)], anchors.bytes(), s);
        copy(bases, walk.frontier[at(r)], bases.bytes(), s);
        Tensor drafts(own.drafts.data, DType::I32, {K, B});
        Tensor q(own.proposal_q.data, DType::FP32, {kCandidates, K, B});
        Tensor confidence(own.confidence.data, DType::FP32, {2, K, B});
        const bool asked = r == 0 && walk.confidence.data != nullptr;
        ops::candidate_selector_path(ids.view({kCandidates, K, B}),
                                     values.view({kCandidates, K, B}), projected.view({rank, K, B}),
                                     anchors, p.predecessor_codebook, p.successor_codebook, bases,
                                     walk.configs[at(r)], drafts, q, work, s, walk.draw,
                                     asked ? &confidence : nullptr);
        if (asked) { copy(walk.confidence, confidence, confidence.bytes(), s); }
        copy(walk.drafts[at(r)], drafts, drafts.bytes(), s);
    });
}

void DFlash2Core::copy_image(std::int32_t lane, std::uint32_t image, bool save) {
    if (image >= extents_.images || lane < 0 || lane >= extents_.lanes) {
        throw std::logic_error("DFlash2 drafter has no such state image or lane");
    }
    ranks_.each([&](int r) {
        const State& own     = state_[at(r)];
        const cudaStream_t s = ranks_.stream(r);
        const auto move      = [&](const Tensor& rings, const Tensor& kept) {
            const Tensor live = rings.slice(3, lane, 1);
            copy(save ? kept : live, save ? live : kept, kept.bytes(), s);
        };
        for (std::size_t l = 0; l < own.caches.size(); ++l) {
            move(own.caches[l].k, own.images[image][l].k);
            move(own.caches[l].v, own.images[image][l].v);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    });
}

std::vector<std::uint8_t> DFlash2Core::lane_ring_bytes(int r, std::int32_t lane,
                                                       std::int32_t live_slots) const {
    if (r < 0 || r >= ranks_.width() || lane < 0 || lane >= extents_.lanes || live_slots < 0) {
        throw std::out_of_range("DFlash2 drafter: no such ring or lane");
    }
    const State& own = state_[at(r)];
    CUDA_CHECK(cudaStreamSynchronize(ranks_.stream(r)));
    std::vector<std::uint8_t> out;
    const auto append = [&](const Tensor& t) {
        std::vector<std::uint8_t> host(t.bytes());
        CUDA_CHECK(cudaMemcpy(host.data(), t.data, host.size(), cudaMemcpyDeviceToHost));
        const std::int32_t live = std::min(live_slots, t.ne[2]);
        if (live == t.ne[2] && t.ne[3] == 1) {
            out.insert(out.end(), host.begin(), host.end());
            return;
        }
        if (live == 0) { return; }
        const auto* bytes      = static_cast<const std::uint8_t*>(host.data());
        const std::size_t elem = dtype_size(t.dtype);
        for (std::int32_t d = 0; d < t.ne[0]; ++d) {
            for (std::int32_t h = 0; h < t.ne[1]; ++h) {
                for (std::int32_t w = 0; w < live; ++w) {
                    const std::size_t offset = std::size_t(d) * t.nb[0] + std::size_t(h) * t.nb[1] +
                                               std::size_t(w) * t.nb[2] +
                                               std::size_t(lane) * t.nb[3];
                    out.insert(out.end(), bytes + offset, bytes + offset + elem);
                }
            }
        }
    };
    for (const ops::DraftKVCacheView& cache : own.caches) {
        append(cache.k);
        append(cache.v);
    }
    return out;
}

PerRank<Tensor> DFlash2Core::candidates(int r, std::int32_t columns) const {
    if (r < 0 || r >= ranks_.width() || columns < 1 || columns > extents_.proposals()) {
        throw std::invalid_argument("DFlash2 drafter: no such candidates");
    }
    const State& own = state_[at(r)];
    return {Tensor(own.ids.data, DType::I32, {kCandidates, columns}),
            Tensor(own.values.data, DType::FP32, {kCandidates, columns})};
}

} // namespace ninfer::models::drafters
