#include "models/glimmer/draft/dflash2.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dflash2_draft.h"
#include "ninfer/ops/dspark_draft.h"
#include "ninfer/ops/glimmer_draft.h"
#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/tp2/linear.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::glimmer::draft {
namespace {

[[nodiscard]] std::size_t at(int rank) { return static_cast<std::size_t>(rank); }

constexpr std::int32_t kHeadDim    = 128;
constexpr std::int32_t kCandidates = 16;
// The arena's alignment padding of every allocation of one call.
constexpr std::size_t kAlignmentAllowance = std::size_t(256) << 10;

// The workspace of one materialization of up to `max_width` columns, then of one proposal of up
// to block size - 1 drafts (the materialization's buffers are released before the block's).
[[nodiscard]] std::size_t workspace_for(const DFlash2Config& config, const DFlash2Config& rank,
                                        std::int32_t rows, std::int32_t max_width) {
    const std::size_t H = config.hidden_size, B = config.block_size, W = std::size_t(max_width);
    const std::size_t G = B - 1, layers = config.num_layers, D = kHeadDim;
    const std::size_t q = D * rank.num_attention_heads, kv = 2 * D * rank.num_key_value_heads;
    const std::size_t F = rank.intermediate_size, C = config.conv_coefficients();
    const std::size_t materialize = (2 * H * W + layers * kv * W) * 2 + kAlignmentAllowance;
    // The block's persistent operands (x, coefficients, z), one layer's buffers (scoped), then the
    // candidates of the proposals.
    const std::size_t persistent = (2 * H + C) * B * 2;
    const std::size_t layer =
        (4 * H + 2 * (q + kv) + q + 3 * F) * B * 2 +
        ops::glimmer_sliding_block_attention_workspace_bytes(
            static_cast<std::int32_t>(rank.num_attention_heads), static_cast<std::int32_t>(B));
    const std::size_t candidates =
        H * G * 2 + std::size_t(rows) * G * 2 +
        ops::glimmer_head_workspace_bytes(rows, 1, static_cast<std::int32_t>(G)) +
        2 * kCandidates * G * 2 * 4 + std::size_t(config.selector_rank) * G * 2 +
        ops::vocab_top16_workspace_bytes(static_cast<std::int32_t>(G)) +
        ops::candidate_selector_path_workspace_capacity_bytes(1, static_cast<std::int32_t>(G), 1,
                                                              1);
    const std::size_t block = persistent + std::max(layer, candidates) + kAlignmentAllowance;
    return std::max(materialize, block) + (std::size_t(4) << 20);
}

} // namespace

// Rank r's device state and workspace.
struct DFlash2Drafter::Rank {
    std::vector<std::unique_ptr<DeviceBuffer>> memory;
    std::vector<ops::DraftKVCacheView> caches, image;
    Tensor pending; // BF16 [5H, max_width]: the five states of a column, contiguous
    execution::FeatureSink sink;
    Tensor input;           // BF16 [H, B]: the anchor column, then the mask token's
    Tensor residual;        // BF16 [H, B]
    Tensor positions;       // I32 [max_width]
    Tensor block_positions; // I32 [B]
    Tensor count;           // I32 [1]: columns of the pending features to consume
    Tensor frontier;        // I32 [1]: the eager append's frontier
    Tensor pairs;           // FP32 [2, 16, B - 1, ranks]: the candidates' exchange
    Tensor ids, values;     // I32 / FP32 [16, B - 1]: the merged candidates
    Tensor proposal_q;      // FP32 [16, B - 1]: the selector's distribution (one-hot here)
    Tensor anchor, drafts;  // I32 [1], [B - 1]: the selector's (16-byte aligned) operands
    Tensor sampling;        // the selector's SamplingConfig (greedy)
    std::unique_ptr<WorkspaceArena> work;

    Tensor buffer(DType dtype, std::initializer_list<std::int32_t> shape, std::size_t& total) {
        std::size_t elements = 1;
        for (const auto d : shape) { elements *= static_cast<std::size_t>(d); }
        const std::size_t bytes = elements * (dtype == DType::BF16 ? 2 : 4);
        memory.push_back(std::make_unique<DeviceBuffer>(bytes));
        total += bytes;
        return Tensor(memory.back()->p, dtype, shape);
    }
};

DFlash2Drafter::DFlash2Drafter(const DFlash2Config& config, std::array<DFlash2Rank, 2> ranks,
                               int width, execution::ForwardCollectives collectives,
                               std::int32_t max_width, bool with_image)
    : config_(config), ranks_(ranks), width_(width), tp_(collectives), max_width_(max_width) {
    if ((width != 1 && width != 2) || max_width < std::int32_t(config.block_size) ||
        config.head_dim != std::uint32_t(kHeadDim) || config.block_size < 2 ||
        config.block_size > 16 || config.selector_top_k != std::uint32_t(kCandidates) ||
        config.sliding_window > std::uint32_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: unsupported geometry or bounds");
    }
    const auto H      = static_cast<std::int32_t>(config.hidden_size);
    const auto B      = static_cast<std::int32_t>(config.block_size);
    const auto G      = B - 1;
    const auto F      = static_cast<std::int32_t>(config.feature_width());
    const auto window = static_cast<std::int32_t>(config.sliding_window);
    for (int r = 0; r < width_; ++r) {
        const DFlash2Rank& d = ranks_[at(r)];
        if (d.config == nullptr || d.parameters == nullptr || d.target == nullptr ||
            d.parameters->layers.size() != config.num_layers) {
            throw std::invalid_argument("Glimmer DFlash2 drafter: incomplete rank " +
                                        std::to_string(r));
        }
        const ScopedCurrentDevice scope(d.device);
        rank_[at(r)]      = std::make_unique<Rank>();
        Rank& own         = *rank_[at(r)];
        std::size_t total = 0;
        const auto kv     = static_cast<std::int32_t>(d.config->num_key_value_heads);
        for (std::uint32_t l = 0; l < config.num_layers; ++l) {
            own.caches.push_back({own.buffer(DType::BF16, {kHeadDim, kv, window}, total),
                                  own.buffer(DType::BF16, {kHeadDim, kv, window}, total), window});
            if (with_image) {
                own.image.push_back({own.buffer(DType::BF16, {kHeadDim, kv, window}, total),
                                     own.buffer(DType::BF16, {kHeadDim, kv, window}, total),
                                     window});
            }
        }
        own.pending         = own.buffer(DType::BF16, {F, max_width}, total);
        own.input           = own.buffer(DType::BF16, {H, B}, total);
        own.residual        = own.buffer(DType::BF16, {H, B}, total);
        own.positions       = own.buffer(DType::I32, {max_width}, total);
        own.block_positions = own.buffer(DType::I32, {B}, total);
        own.count           = own.buffer(DType::I32, {1}, total);
        own.frontier        = own.buffer(DType::I32, {1}, total);
        own.pairs           = own.buffer(DType::FP32, {2, kCandidates, G, width_}, total);
        own.ids             = own.buffer(DType::I32, {kCandidates, G}, total);
        own.values          = own.buffer(DType::FP32, {kCandidates, G}, total);
        own.proposal_q      = own.buffer(DType::FP32, {kCandidates, G}, total);
        own.anchor          = own.buffer(DType::I32, {1}, total);
        own.drafts          = own.buffer(DType::I32, {G}, total);
        own.sampling =
            own.buffer(DType::I32, {std::int32_t((sizeof(ops::SamplingConfig) + 3) / 4)}, total);
        const ops::SamplingConfig greedy{};
        CUDA_CHECK(cudaMemcpy(own.sampling.data, &greedy, sizeof(greedy), cudaMemcpyHostToDevice));
        const std::int32_t zero = 0;
        CUDA_CHECK(cudaMemcpy(own.count.data, &zero, 4, cudaMemcpyHostToDevice));
        const auto rows  = d.target->text.head_rows;
        workspace_bytes_ = workspace_for(config, *d.config, rows, max_width);
        own.work         = std::make_unique<WorkspaceArena>(workspace_bytes_);
        state_bytes_     = total;

        // The mask token's embedding (without the norm) fills columns 1 .. B - 1 of the block's
        // input.
        const std::int32_t mask = static_cast<std::int32_t>(config.mask_token_id);
        Tensor id               = own.work->alloc(DType::I32, {1});
        CUDA_CHECK(cudaMemcpy(id.data, &mask, 4, cudaMemcpyHostToDevice));
        const execution::EmbeddingParameters& e = d.target->text.embedding;
        Tensor column                           = own.input.slice(1, 1, 1);
        ops::glimmer_embedding_nvfp4(id, e.table, e.global_scale, false, config.rms_norm_eps,
                                     column, d.stream);
        for (std::int32_t c = 2; c < B; ++c) {
            CUDA_CHECK(::ninfer::memcpy_device_async(static_cast<std::byte*>(own.input.data) +
                                                         std::size_t(c) * H * 2,
                                                     column.data, std::size_t(H) * 2, d.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(d.stream));
        own.work->reset();
    }
}

DFlash2Drafter::~DFlash2Drafter() = default;

std::size_t DFlash2Drafter::planned_bytes(const DFlash2Config& config, const DFlash2Config& rank,
                                          std::int32_t rows, std::int32_t max_width, bool image) {
    const std::size_t H = config.hidden_size, B = config.block_size, D = kHeadDim;
    const std::size_t kv = rank.num_key_value_heads, G = B - 1;
    std::size_t state =
        config.num_layers * 2 * D * kv * config.sliding_window * 2 * (image ? 2 : 1);
    state += config.feature_width() * std::size_t(max_width) * 2 + 2 * H * B * 2 +
             std::size_t(max_width) * 4 + B * 4 + 8 + 2 * kCandidates * G * 2 * 4 +
             3 * kCandidates * G * 4 + sizeof(ops::SamplingConfig) + 4 + 4 + G * 4;
    return state + workspace_for(config, rank, rows, max_width);
}

void DFlash2Drafter::tap(std::string_view stage, std::int32_t layer, int r, const Tensor& value,
                         bool every_rank) {
    if (tap_ != nullptr && (r == 0 || every_rank)) {
        tap_->capture(stage, layer, r, value, ranks_[at(r)].stream);
    }
}

template <class Body>
void DFlash2Drafter::each(Body&& body) {
    const ScopedCurrentDevice restore;
    for (int r = 0; r < width_; ++r) {
        ScopedCurrentDevice::select(ranks_[at(r)].device);
        body(r);
    }
}

const execution::FeatureSink* DFlash2Drafter::sink(int rank, std::int32_t width) {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: sink wider than planned");
    }
    Rank& own = *rank_[at(rank)];
    own.sink  = {
        std::vector<std::uint32_t>(config_.feature_layers.begin(), config_.feature_layers.end()),
        own.pending.slice(1, 0, width)};
    return &own.sink;
}

void DFlash2Drafter::materialize(const std::array<Tensor, 2>& frontier, std::int32_t width) {
    const auto H = static_cast<std::int32_t>(config_.hidden_size);
    const auto L = static_cast<std::int32_t>(config_.num_layers);
    each([&](int r) {
        const DFlash2Rank& d       = ranks_[at(r)];
        const DFlash2Parameters& p = *d.parameters;
        Rank& own                  = *rank_[at(r)];
        const cudaStream_t s       = d.stream;
        auto scope                 = own.work->scope();
        Tensor positions(own.positions.data, DType::I32, {width});
        ops::consecutive_positions(frontier[at(r)], &own.count, positions, s);
        // Column t of the projection's input: the five states of column t, in order.
        const Tensor features = own.pending.slice(1, 0, width);
        Tensor projected      = own.work->alloc(DType::BF16, {H, width});
        ops::linear(features, p.feature_projection.weight, projected, p.feature_projection.policy,
                    *own.work, s);
        Tensor context = own.work->alloc(DType::BF16, {H, width});
        ops::rmsnorm(projected, p.context_norm, config_.rms_norm_eps, false, context, s);
        tap("context", -1, r, projected);
        tap("context_normed", -1, r, context);
        std::array<Tensor, 8> raw;
        std::array<const Tensor*, 8> raw_views{}, key_norms{};
        std::array<ops::DraftKVCacheView, 8> caches{};
        for (std::int32_t l = 0; l < L; ++l) {
            const auto& layer   = p.layers[std::size_t(l)];
            raw[std::size_t(l)] = own.work->alloc(DType::BF16, {layer.context.weight.n, width});
            ops::linear(context, layer.context.weight, raw[std::size_t(l)], layer.context.policy,
                        *own.work, s);
            raw_views[std::size_t(l)] = &raw[std::size_t(l)];
            key_norms[std::size_t(l)] = &layer.key_norm;
            caches[std::size_t(l)]    = own.caches[std::size_t(l)];
        }
        ops::context_kv_store(raw_views, key_norms, caches, L, positions, own.count,
                              config_.rope_theta, config_.rms_norm_eps, s);
    });
}

void DFlash2Drafter::append(std::int32_t first, std::int32_t width) {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: append wider than planned");
    }
    std::array<Tensor, 2> frontier;
    each([&](int r) {
        Rank& own = *rank_[at(r)];
        CUDA_CHECK(cudaStreamSynchronize(ranks_[at(r)].stream));
        own.work->reset();
        const std::int32_t end = first + width;
        CUDA_CHECK(cudaMemcpy(own.frontier.data, &end, 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(own.count.data, &width, 4, cudaMemcpyHostToDevice));
        frontier[at(r)] = own.frontier;
    });
    materialize(frontier, width);
    clear_pending();
}

void DFlash2Drafter::clear_pending() {
    each([&](int r) {
        CUDA_CHECK(cudaStreamSynchronize(ranks_[at(r)].stream));
        const std::int32_t zero = 0;
        CUDA_CHECK(cudaMemcpy(rank_[at(r)]->count.data, &zero, 4, cudaMemcpyHostToDevice));
    });
}

void DFlash2Drafter::catch_up(std::int32_t frontier, std::int32_t width) {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: pending width out of range");
    }
    std::array<Tensor, 2> frontiers;
    each([&](int r) {
        Rank& own = *rank_[at(r)];
        CUDA_CHECK(cudaStreamSynchronize(ranks_[at(r)].stream));
        own.work->reset();
        CUDA_CHECK(cudaMemcpy(own.frontier.data, &frontier, 4, cudaMemcpyHostToDevice));
        frontiers[at(r)] = own.frontier;
    });
    materialize(frontiers, width);
    clear_pending();
}

void DFlash2Drafter::save_image() { copy_image(true); }

void DFlash2Drafter::restore_image() {
    copy_image(false);
    clear_pending();
}

void DFlash2Drafter::copy_image(bool save) {
    each([&](int r) {
        Rank& own = *rank_[at(r)];
        if (own.image.empty()) {
            throw std::logic_error("Glimmer DFlash2 drafter has no anchor image");
        }
        const cudaStream_t s = ranks_[at(r)].stream;
        const auto copy      = [&](const Tensor& live, const Tensor& image) {
            CUDA_CHECK(::ninfer::memcpy_device_async(
                save ? image.data : live.data, save ? live.data : image.data, live.bytes(), s));
        };
        for (std::size_t l = 0; l < own.caches.size(); ++l) {
            copy(own.caches[l].k, own.image[l].k);
            copy(own.caches[l].v, own.image[l].v);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    });
}

void DFlash2Drafter::commit(const std::array<Tensor, 2>& count) {
    each([&](int r) {
        CUDA_CHECK(::ninfer::memcpy_device_async(rank_[at(r)]->count.data, count[at(r)].data, 4,
                                                 ranks_[at(r)].stream));
    });
}

std::array<Tensor, 2> DFlash2Drafter::candidates(int rank, std::int32_t proposals) const {
    if (rank < 0 || rank >= width_ || proposals < 1 ||
        proposals > std::int32_t(config_.proposals())) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: no such candidates");
    }
    const Rank& own = *rank_[at(rank)];
    return {Tensor(own.ids.data, DType::I32, {kCandidates, proposals}),
            Tensor(own.values.data, DType::FP32, {kCandidates, proposals})};
}

void DFlash2Drafter::project_rows(const std::array<Tensor, 2>& x,
                                  std::array<const LinearParameters*, 2> weight,
                                  std::array<Tensor, 2>& out) {
    if (width_ == 1) {
        const ScopedCurrentDevice scope(ranks_[0].device);
        ops::linear(x[0], weight[0]->weight, out[0], weight[0]->policy, *rank_[0]->work,
                    ranks_[0].stream);
        return;
    }
    std::array<Tensor, 2> staging;
    each([&](int r) {
        staging[at(r)] =
            rank_[at(r)]->work->alloc(DType::BF16, {out[at(r)].ne[0], out[at(r)].ne[1]});
    });
    ops::linear_row_parallel(x, {weight[0]->weight, weight[1]->weight}, out, staging,
                             weight[0]->policy, {rank_[0]->work.get(), rank_[1]->work.get()},
                             *tp_.execution, *tp_.events);
}

void DFlash2Drafter::propose(const std::array<Tensor, 2>& anchor,
                             const std::array<Tensor, 2>& frontier,
                             const std::array<Tensor, 2>& drafts, std::int32_t width,
                             std::int32_t proposals) {
    const auto H      = static_cast<std::int32_t>(config_.hidden_size);
    const auto C      = static_cast<std::int32_t>(config_.conv_coefficients());
    const auto window = static_cast<std::int32_t>(config_.sliding_window);
    const float eps   = config_.rms_norm_eps;
    const float scale = static_cast<float>(1.0 / std::sqrt(double(kHeadDim)));
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: pending width out of range");
    }
    if (proposals < 1 || proposals > std::int32_t(config_.proposals())) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: proposals out of range");
    }
    // The block: the anchor and one mask column per proposal.
    const std::int32_t K = proposals, W = proposals + 1;
    each([&](int r) { rank_[at(r)]->work->reset(); });
    materialize(frontier, width);

    std::array<Tensor, 2> x, coefficients, z, residual, positions;
    each([&](int r) {
        const DFlash2Rank& d = ranks_[at(r)];
        Rank& own            = *rank_[at(r)];
        const cudaStream_t s = d.stream;
        positions[at(r)]     = own.block_positions.slice(0, 0, W);
        ops::consecutive_positions(frontier[at(r)], nullptr, positions[at(r)], s);
        const execution::EmbeddingParameters& e = d.target->text.embedding;
        Tensor column                           = own.input.slice(1, 0, 1);
        ops::glimmer_embedding_nvfp4(anchor[at(r)], e.table, e.global_scale, false, eps, column, s);
        residual[at(r)] = own.residual.slice(1, 0, W);
        CUDA_CHECK(::ninfer::memcpy_device_async(residual[at(r)].data, own.input.data,
                                                 residual[at(r)].bytes(), s));
        tap("embed", -1, r, residual[at(r)]);
        x[at(r)]            = own.work->alloc(DType::BF16, {H, W});
        coefficients[at(r)] = own.work->alloc(DType::BF16, {C, W});
        z[at(r)]            = own.work->alloc(DType::BF16, {H, W});
    });
    // The input side of a sublayer's convolution: the norm, the kernel projection of the normed
    // input (kept for the output side) and the convolved input in `out`.
    const auto convolve_input = [&](int r, const Tensor& norm, const DFlash2ConvParameters& conv,
                                    Tensor& out) {
        Rank& own            = *rank_[at(r)];
        const cudaStream_t s = ranks_[at(r)].stream;
        ops::rmsnorm(residual[at(r)], norm, eps, false, x[at(r)], s);
        ops::linear(x[at(r)], conv.kernel_projection.weight, coefficients[at(r)],
                    conv.kernel_projection.policy, *own.work, s);
        ops::dynamic_conv_input(x[at(r)], coefficients[at(r)], conv.base_kernel, out, s);
    };
    for (std::uint32_t l = 0; l < config_.num_layers; ++l) {
        // One layer's buffers, released before the next layer's.
        std::array<std::optional<WorkspaceArena::Scope>, 2> held;
        each([&](int r) { held[at(r)].emplace(rank_[at(r)]->work->scope()); });
        std::array<Tensor, 2> o, h;
        each([&](int r) {
            const DFlash2Rank& d = ranks_[at(r)];
            Rank& own            = *rank_[at(r)];
            const auto& layer    = d.parameters->layers[l];
            const cudaStream_t s = d.stream;
            const auto nq        = static_cast<std::int32_t>(d.config->num_attention_heads);
            const auto nkv       = static_cast<std::int32_t>(d.config->num_key_value_heads);
            Tensor convolved     = own.work->alloc(DType::BF16, {H, W});
            convolve_input(r, layer.input_norm, layer.attention_conv, convolved);
            tap("attention_conv_input", std::int32_t(l), r, convolved);
            // query and key|value are two parents; the attention reads them from one column.
            const std::int32_t q_rows = layer.query.weight.n, kv_rows = layer.key_value.weight.n;
            Tensor q  = own.work->alloc(DType::BF16, {q_rows, W});
            Tensor kv = own.work->alloc(DType::BF16, {kv_rows, W});
            ops::linear(convolved, layer.query.weight, q, layer.query.policy, *own.work, s);
            ops::linear(convolved, layer.key_value.weight, kv, layer.key_value.policy, *own.work,
                        s);
            Tensor qkv              = own.work->alloc(DType::BF16, {q_rows + kv_rows, W});
            const std::size_t pitch = std::size_t(q_rows + kv_rows) * 2;
            CUDA_CHECK(cudaMemcpy2DAsync(qkv.data, pitch, q.data, std::size_t(q_rows) * 2,
                                         std::size_t(q_rows) * 2, std::size_t(W),
                                         cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<std::byte*>(qkv.data) + std::size_t(q_rows) * 2, pitch, kv.data,
                std::size_t(kv_rows) * 2, std::size_t(kv_rows) * 2, std::size_t(W),
                cudaMemcpyDeviceToDevice, s));
            ops::head_rmsnorm_rope(qkv, nq, nkv, layer.query_norm, layer.key_norm, positions[at(r)],
                                   config_.rope_theta, eps, s);
            o[at(r)] = own.work->alloc(DType::BF16, {nq * kHeadDim, W});
            ops::glimmer_sliding_block_attention(qkv, nq, nkv, own.caches[l], frontier[at(r)],
                                                 window, scale, *own.work, o[at(r)], s);
        });
        project_rows(o,
                     {&ranks_[0].parameters->layers[l].output,
                      width_ == 2 ? &ranks_[1].parameters->layers[l].output : nullptr},
                     z);
        each([&](int r) {
            tap("attention", std::int32_t(l), r, z[at(r)]);
            const DFlash2Rank& d = ranks_[at(r)];
            Rank& own            = *rank_[at(r)];
            const auto& layer    = d.parameters->layers[l];
            const cudaStream_t s = d.stream;
            ops::dynamic_conv_output_add(z[at(r)], coefficients[at(r)],
                                         layer.attention_conv.base_kernel, residual[at(r)], s);
            tap("attention_residual", std::int32_t(l), r, residual[at(r)]);
            Tensor convolved = own.work->alloc(DType::BF16, {H, W});
            convolve_input(r, layer.post_attention_norm, layer.mlp_conv, convolved);
            tap("mlp_conv_input", std::int32_t(l), r, convolved);
            const std::int32_t F = layer.gate_up.weight.n / 2;
            Tensor gu            = own.work->alloc(DType::BF16, {2 * F, W});
            ops::linear(convolved, layer.gate_up.weight, gu, layer.gate_up.policy, *own.work, s);
            h[at(r)] = own.work->alloc(DType::BF16, {F, W});
            ops::silu_mul(gu.slice(0, 0, F), gu.slice(0, F, F), h[at(r)], s);
        });
        project_rows(h,
                     {&ranks_[0].parameters->layers[l].down,
                      width_ == 2 ? &ranks_[1].parameters->layers[l].down : nullptr},
                     z);
        each([&](int r) {
            const auto& layer = ranks_[at(r)].parameters->layers[l];
            tap("mlp", std::int32_t(l), r, z[at(r)]);
            ops::dynamic_conv_output_add(z[at(r)], coefficients[at(r)], layer.mlp_conv.base_kernel,
                                         residual[at(r)], ranks_[at(r)].stream);
            tap("residual", std::int32_t(l), r, residual[at(r)]);
        });
    }

    // The proposals' hidden states, their candidates over every rank's vocabulary rows by the
    // raw logits.
    std::array<Tensor, 2> hidden, pairs;
    const auto first_rows = ranks_[0].target->text.head_rows;
    each([&](int r) {
        const DFlash2Rank& d       = ranks_[at(r)];
        const DFlash2Parameters& p = *d.parameters;
        Rank& own                  = *rank_[at(r)];
        const cudaStream_t s       = d.stream;
        hidden[at(r)]              = own.work->alloc(DType::BF16, {H, K});
        ops::rmsnorm(residual[at(r)].slice(1, 1, K), p.final_norm, eps, false, hidden[at(r)], s);
        const execution::TextParameters& text = d.target->text;
        Tensor logits                         = own.work->alloc(DType::BF16, {text.head_rows, K});
        const ops::GlimmerHeadParams raw{.multiplier = 1.0F,
                                         .softcap    = 0.0F,
                                         .valid_rows = text.valid_rows,
                                         .epilogue   = ops::GlimmerHeadEpilogue::RawBf16};
        ops::glimmer_head(hidden[at(r)], text.output_head.weight, raw, *own.work, logits, s);
        tap("final", -1, r, hidden[at(r)]);
        tap("logits", -1, r, logits, true);
        pairs[at(r)] = Tensor(own.pairs.data, DType::FP32, {2, kCandidates, K, width_});
        ops::vocab_top16_slots(logits, r * first_rows, r, pairs[at(r)], *own.work, s);
    });
    if (width_ == 2) {
        std::array<Tensor, 2> staging;
        each([&](int r) {
            staging[at(r)] = rank_[at(r)]->work->alloc(DType::FP32, {2, kCandidates, K, width_});
        });
        ops::allreduce_sum_f32(pairs, staging, nullptr, *tp_.execution, *tp_.events);
    }
    each([&](int r) {
        const DFlash2Rank& d       = ranks_[at(r)];
        const DFlash2Parameters& p = *d.parameters;
        Rank& own                  = *rank_[at(r)];
        const cudaStream_t s       = d.stream;
        Tensor ids(own.ids.data, DType::I32, {kCandidates, K});
        Tensor values(own.values.data, DType::FP32, {kCandidates, K});
        ops::vocab_top16_merge(pairs[at(r)], ids, values, s);
        const auto rank  = static_cast<std::int32_t>(config_.selector_rank);
        Tensor projected = own.work->alloc(DType::BF16, {rank, K});
        ops::linear(hidden[at(r)], p.hidden_projection.weight, projected,
                    p.hidden_projection.policy, *own.work, s);
        // The selector's operands at its alignment: the anchor in, the drafts out (the base
        // position, read only when sampling, is the block's first).
        CUDA_CHECK(::ninfer::memcpy_device_async(own.anchor.data, anchor[at(r)].data, 4, s));
        Tensor out_drafts(own.drafts.data, DType::I32, {K, 1});
        Tensor q(own.proposal_q.data, DType::FP32, {kCandidates, K, 1});
        ops::candidate_selector_path(ids.view({kCandidates, K, 1}),
                                     values.view({kCandidates, K, 1}), projected.view({rank, K, 1}),
                                     own.anchor, p.predecessor_codebook, p.successor_codebook,
                                     own.block_positions.slice(0, 0, 1),
                                     static_cast<const ops::SamplingConfig*>(own.sampling.data),
                                     out_drafts, q, *own.work, s);
        CUDA_CHECK(::ninfer::memcpy_device_async(drafts[at(r)].data, own.drafts.data,
                                                 std::size_t(K) * 4, s));
    });
}

} // namespace ninfer::models::glimmer::draft
