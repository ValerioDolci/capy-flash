#include "models/glimmer/draft/dflash2.h"

#include "core/device.h"
#include "core/device_scope.h"
#include "core/settled_copy.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/candidate_selector.h"
#include "ninfer/ops/dflash2_draft.h"
#include "ninfer/ops/dspark_draft.h"
#include "ninfer/ops/glimmer_draft.h"
#include "ninfer/ops/glimmer_head.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"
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

// The most drafts of a round over every row.
constexpr std::int32_t kMaxProposals = kMaxColumns - 1;

// The pending columns of every lane beside the sink's buffer (which holds one lane's).
[[nodiscard]] std::int32_t kept_lanes(std::int32_t lanes) { return lanes > 1 ? lanes : 0; }

// The workspace of one materialization of up to `max_width` columns (or a lane's pending ones),
// then of one proposal of up to kMaxColumns columns (the materialization's buffers are released
// before the blocks').
[[nodiscard]] std::size_t workspace_for(const DFlash2Config& config, const DFlash2Config& rank,
                                        std::int32_t rows, std::int32_t max_width,
                                        std::int32_t lanes) {
    const std::size_t H = config.hidden_size, B = kMaxColumns, G = kMaxProposals;
    const std::size_t W = std::size_t(lanes > 1 ? std::max(max_width, kLaneColumns) : max_width);
    const std::size_t layers = config.num_layers, D = kHeadDim;
    const std::size_t q = D * rank.num_attention_heads, kv = 2 * D * rank.num_key_value_heads;
    const std::size_t F = rank.intermediate_size, C = config.conv_coefficients();
    // With several lanes a round also gathers its rows' pending columns.
    const std::size_t gathered = lanes > 1 ? config.feature_width() * B : 0;
    const std::size_t materialize =
        (gathered + 2 * H * W + layers * kv * W) * 2 + kAlignmentAllowance;
    // The blocks' persistent operands (x, coefficients, z), one layer's buffers (scoped), then the
    // candidates of the proposals.
    const std::size_t persistent = (2 * H + C) * B * 2;
    std::size_t attention        = 0;
    for (std::int32_t b = 1; b <= (lanes > 1 ? kMaxRows : 1); ++b) {
        attention = std::max(attention, ops::glimmer_sliding_block_attention_workspace_bytes(
                                            static_cast<std::int32_t>(rank.num_attention_heads),
                                            kMaxColumns / b, b));
    }
    const std::size_t layer = (4 * H + 2 * (q + kv) + q + 3 * F) * B * 2 + attention;
    const std::size_t candidates =
        H * G * 2 + std::size_t(rows) * G * 2 +
        ops::glimmer_head_workspace_bytes(rows, 1, kMaxProposals) + 2 * kCandidates * G * 2 * 4 +
        std::size_t(config.selector_rank) * G * 2 +
        ops::vocab_top16_workspace_bytes(kMaxProposals) +
        ops::candidate_selector_path_workspace_capacity_bytes(1, kMaxProposals, 1,
                                                              lanes > 1 ? kMaxRows : 1);
    const std::size_t block = persistent + std::max(layer, candidates) + kAlignmentAllowance;
    return std::max(materialize, block) + (std::size_t(4) << 20);
}

} // namespace

// Rank r's device state and workspace.
struct DFlash2Drafter::Rank {
    std::vector<std::unique_ptr<DeviceBuffer>> memory;
    std::vector<ops::DraftKVCacheView> caches;              // per layer, [128, Hkv, window, lanes]
    std::vector<std::vector<ops::DraftKVCacheView>> images; // per state image, one lane's caches
    Tensor features; // BF16 [5H, max_width]: the last call's five states of a column, contiguous
    Tensor pending;  // BF16 [5H, columns, lanes]: with one lane, features
    execution::FeatureSink sink;
    Tensor masks;           // BF16 [H, kMaxProposals]: the mask token's embedding
    Tensor residual;        // BF16 [H, kMaxColumns]
    Tensor positions;       // I32 [the widest materialization]
    Tensor block_positions; // I32 [kMaxColumns]
    Tensor count;           // I32 [1]: the columns of an eager materialization
    Tensor frontier;        // I32 [1]: and where they end
    Tensor pairs;           // FP32 [2, 16, kMaxProposals, ranks]: the candidates' exchange
    Tensor ids, values;     // I32 / FP32 [16, kMaxProposals]: the merged candidates
    Tensor proposal_q;      // FP32 [16, kMaxProposals]: the selector's distribution (not read)
    // The selector's (16-byte aligned) operands: I32 [kMaxRows], [kMaxRows], [kMaxProposals] and
    // FP32 [kMaxProposals].
    Tensor anchor, base, drafts, leads;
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
                               std::int32_t max_width, std::int32_t lanes, std::uint32_t images)
    : config_(config), ranks_(ranks), width_(width), tp_(collectives), max_width_(max_width),
      lanes_(lanes) {
    if ((width != 1 && width != 2) || max_width < std::int32_t(config.block_size) || lanes < 1 ||
        config.head_dim != std::uint32_t(kHeadDim) || config.block_size < 2 ||
        config.block_size > std::uint32_t(kMaxColumns) ||
        config.selector_top_k != std::uint32_t(kCandidates) ||
        config.sliding_window > std::uint32_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: unsupported geometry or bounds");
    }
    const auto H      = static_cast<std::int32_t>(config.hidden_size);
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
        const auto rings  = [&](std::vector<ops::DraftKVCacheView>& caches, std::int32_t copies) {
            for (std::uint32_t l = 0; l < config.num_layers; ++l) {
                caches.push_back({own.buffer(DType::BF16, {kHeadDim, kv, window, copies}, total),
                                  own.buffer(DType::BF16, {kHeadDim, kv, window, copies}, total),
                                  window});
            }
        };
        rings(own.caches, lanes_);
        // A row whose context is not complete drafts from what its rings hold: finite values.
        for (const auto& memory : own.memory) { memory->fill(0); }
        own.images.resize(images);
        for (auto& image : own.images) { rings(image, 1); }
        own.features        = own.buffer(DType::BF16, {F, max_width}, total);
        own.pending         = lanes_ > 1
                                  ? own.buffer(DType::BF16, {F, kLaneColumns, kept_lanes(lanes_)}, total)
                                  : own.features;
        own.masks           = own.buffer(DType::BF16, {H, kMaxProposals}, total);
        own.residual        = own.buffer(DType::BF16, {H, kMaxColumns}, total);
        own.positions       = own.buffer(DType::I32, {std::max(max_width, kLaneColumns)}, total);
        own.block_positions = own.buffer(DType::I32, {kMaxColumns}, total);
        own.count           = own.buffer(DType::I32, {1}, total);
        own.frontier        = own.buffer(DType::I32, {1}, total);
        own.pairs        = own.buffer(DType::FP32, {2, kCandidates, kMaxProposals, width_}, total);
        own.ids          = own.buffer(DType::I32, {kCandidates, kMaxProposals}, total);
        own.values       = own.buffer(DType::FP32, {kCandidates, kMaxProposals}, total);
        own.proposal_q   = own.buffer(DType::FP32, {kCandidates, kMaxProposals}, total);
        own.anchor       = own.buffer(DType::I32, {kMaxRows}, total);
        own.base         = own.buffer(DType::I32, {kMaxRows}, total);
        own.drafts       = own.buffer(DType::I32, {kMaxProposals}, total);
        own.leads        = own.buffer(DType::FP32, {kMaxProposals}, total);
        const auto rows  = d.target->text.head_rows;
        workspace_bytes_ = workspace_for(config, *d.config, rows, max_width, lanes_);
        own.work         = std::make_unique<WorkspaceArena>(workspace_bytes_);
        state_bytes_     = total;

        // Every column of a block after the anchor's holds the mask token's embedding (without the
        // norm).
        const std::int32_t mask = static_cast<std::int32_t>(config.mask_token_id);
        Tensor id               = own.work->alloc(DType::I32, {1});
        copy_to_device(id.data, &mask, 4);
        const execution::EmbeddingParameters& e = d.target->text.embedding;
        Tensor column                           = own.masks.slice(1, 0, 1);
        ops::glimmer_embedding_nvfp4(id, e.table, e.global_scale, false, config.rms_norm_eps,
                                     column, d.stream);
        for (std::int32_t c = 1; c < kMaxProposals; ++c) {
            CUDA_CHECK(::ninfer::memcpy_device_async(static_cast<std::byte*>(own.masks.data) +
                                                         std::size_t(c) * H * 2,
                                                     column.data, std::size_t(H) * 2, d.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(d.stream));
        own.work->reset();
    }
}

DFlash2Drafter::~DFlash2Drafter() = default;

std::size_t DFlash2Drafter::planned_bytes(const DFlash2Config& config, const DFlash2Config& rank,
                                          std::int32_t rows, std::int32_t max_width,
                                          std::int32_t lanes) {
    const std::size_t H = config.hidden_size, B = kMaxColumns, G = kMaxProposals, R = kMaxRows;
    std::size_t state = image_bytes(rank) * std::size_t(lanes);
    state +=
        config.feature_width() * 2 *
            (std::size_t(max_width) + std::size_t(kLaneColumns) * std::size_t(kept_lanes(lanes))) +
        H * (G + B) * 2 + std::size_t(std::max(max_width, kLaneColumns)) * 4 + B * 4 + 8 +
        2 * kCandidates * G * 2 * 4 + 3 * kCandidates * G * 4 + 2 * R * 4 + 2 * G * 4;
    return state + workspace_for(config, rank, rows, max_width, lanes);
}

std::size_t DFlash2Drafter::image_bytes(const DFlash2Config& rank) {
    return std::size_t(rank.num_layers) * 2 * kHeadDim * rank.num_key_value_heads *
           rank.sliding_window * 2;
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
        own.features.slice(1, 0, width)};
    return &own.sink;
}

Tensor DFlash2Drafter::pending(int rank) const {
    const Tensor& t = rank_[at(rank)]->pending;
    return Tensor(t.data, DType::BF16, {t.ne[0], t.ne[1], lanes_});
}

void DFlash2Drafter::materialize(const Arrears& a) {
    const auto H               = static_cast<std::int32_t>(config_.hidden_size);
    const auto L               = static_cast<std::int32_t>(config_.num_layers);
    const std::int32_t columns = a.rows * a.width;
    each([&](int r) {
        const DFlash2Rank& d       = ranks_[at(r)];
        const DFlash2Parameters& p = *d.parameters;
        Rank& own                  = *rank_[at(r)];
        const cudaStream_t s       = d.stream;
        auto scope                 = own.work->scope();
        const Tensor positions     = own.positions.slice(0, 0, columns);
        for (std::int32_t b = 0; b < a.rows; ++b) {
            const Tensor count = a.count[at(r)].slice(0, b, 1);
            Tensor row         = positions.slice(0, b * a.width, a.width);
            ops::consecutive_positions(a.frontier[at(r)].slice(0, b, 1), &count, row, s);
        }
        // Column t of the projection's input: the five states of column t, in order.
        Tensor projected = own.work->alloc(DType::BF16, {H, columns});
        ops::linear(a.features[at(r)], p.feature_projection.weight, projected,
                    p.feature_projection.policy, *own.work, s);
        Tensor context = own.work->alloc(DType::BF16, {H, columns});
        ops::rmsnorm(projected, p.context_norm, config_.rms_norm_eps, false, context, s);
        tap("context", -1, r, projected);
        tap("context_normed", -1, r, context);
        const bool by_row = a.lanes[at(r)].data != nullptr;
        std::array<Tensor, 8> raw;
        std::array<const Tensor*, 8> raw_views{}, key_norms{};
        std::array<ops::DraftKVCacheView, 8> caches{};
        for (std::int32_t l = 0; l < L; ++l) {
            const auto i      = std::size_t(l);
            const auto& layer = p.layers[i];
            const auto& cache = own.caches[i];
            raw[i]            = own.work->alloc(DType::BF16, {layer.context.weight.n, columns});
            ops::linear(context, layer.context.weight, raw[i], layer.context.policy, *own.work, s);
            raw_views[i] = &raw[i];
            key_norms[i] = &layer.key_norm;
            if (by_row) {
                ops::head_rmsnorm_rope(raw[i], 0, cache.k.ne[1], layer.key_norm, layer.key_norm,
                                       positions, config_.rope_theta, config_.rms_norm_eps, s);
                caches[i] = cache;
            } else {
                caches[i] = {cache.k.slice(3, a.lane, 1), cache.v.slice(3, a.lane, 1),
                             cache.capacity};
            }
        }
        if (by_row) {
            ops::glimmer_context_store(raw_views, caches, L, positions, a.lanes[at(r)],
                                       a.count[at(r)], s);
        } else {
            ops::context_kv_store(raw_views, key_norms, caches, L, positions, a.count[at(r)],
                                  config_.rope_theta, config_.rms_norm_eps, s);
        }
    });
}

void DFlash2Drafter::materialize_lane(std::int32_t lane, std::int32_t frontier, std::int32_t width,
                                      const std::array<Tensor, 2>& features) {
    if (lane < 0 || lane >= lanes_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter has no such lane");
    }
    Arrears arrears{.rows = 1, .width = width, .lane = lane, .features = features};
    each([&](int r) {
        Rank& own = *rank_[at(r)];
        CUDA_CHECK(cudaStreamSynchronize(ranks_[at(r)].stream));
        own.work->reset();
        copy_to_device(own.frontier.data, &frontier, 4);
        copy_to_device(own.count.data, &width, 4);
        arrears.frontier[at(r)] = own.frontier;
        arrears.count[at(r)]    = own.count;
    });
    materialize(arrears);
    each([&](int r) { CUDA_CHECK(cudaStreamSynchronize(ranks_[at(r)].stream)); });
}

void DFlash2Drafter::append(std::int32_t lane, std::int32_t first, std::int32_t width) {
    if (width <= 0 || width > max_width_) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: append wider than planned");
    }
    std::array<Tensor, 2> features;
    for (int r = 0; r < width_; ++r) {
        features[at(r)] = rank_[at(r)]->features.slice(1, 0, width);
    }
    materialize_lane(lane, first + width, width, features);
}

void DFlash2Drafter::catch_up(std::int32_t lane, std::int32_t frontier, std::int32_t count) {
    if (count <= 0 || count > pending_columns() || count > frontier) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: pending columns out of range");
    }
    std::array<Tensor, 2> features;
    for (int r = 0; r < width_; ++r) {
        features[at(r)] = pending(r).slice(2, lane, 1).slice(1, 0, count);
    }
    materialize_lane(lane, frontier, count, features);
}

void DFlash2Drafter::keep(const std::array<Tensor, 2>& lanes, const std::array<Tensor, 2>& columns,
                          std::int32_t rows, std::int32_t width) {
    if (lanes_ == 1) { return; }
    if (rows < 1 || width < 1 || rows * width > max_width_ || width > kLaneColumns) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: a call wider than planned");
    }
    each([&](int r) {
        const Tensor& features = rank_[at(r)]->features;
        const Tensor source(features.data, DType::BF16, {features.ne[0], width, rows});
        Tensor kept = pending(r);
        ops::scatter_bf16_batch(source, lanes[at(r)], columns[at(r)], kept, ranks_[at(r)].stream);
    });
}

void DFlash2Drafter::save_image(std::int32_t lane, std::uint32_t image) {
    copy_image(lane, image, true);
}

void DFlash2Drafter::restore_image(std::int32_t lane, std::uint32_t image) {
    copy_image(lane, image, false);
}

void DFlash2Drafter::copy_image(std::int32_t lane, std::uint32_t index, bool save) {
    each([&](int r) {
        Rank& own = *rank_[at(r)];
        if (index >= own.images.size() || lane < 0 || lane >= lanes_) {
            throw std::logic_error("Glimmer DFlash2 drafter has no such state image or lane");
        }
        const std::vector<ops::DraftKVCacheView>& kept = own.images[index];
        const cudaStream_t s                           = ranks_[at(r)].stream;
        const auto copy = [&](const Tensor& rings, const Tensor& image) {
            const Tensor live = rings.slice(3, lane, 1);
            CUDA_CHECK(::ninfer::memcpy_device_async(
                save ? image.data : live.data, save ? live.data : image.data, image.bytes(), s));
        };
        for (std::size_t l = 0; l < own.caches.size(); ++l) {
            copy(own.caches[l].k, kept[l].k);
            copy(own.caches[l].v, kept[l].v);
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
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

void DFlash2Drafter::propose(const DFlash2Round& round) {
    const auto H      = static_cast<std::int32_t>(config_.hidden_size);
    const auto C      = static_cast<std::int32_t>(config_.conv_coefficients());
    const auto window = static_cast<std::int32_t>(config_.sliding_window);
    const float eps   = config_.rms_norm_eps;
    const float scale = static_cast<float>(1.0 / std::sqrt(double(kHeadDim)));
    // Each row's block: the anchor and one mask column per proposal. N and G: the columns and the
    // proposals of every row.
    const std::int32_t rows = round.rows, K = round.proposals, W = K + 1;
    if (K < 1 || K > std::int32_t(config_.proposals()) || rows < 1 || rows > kMaxRows ||
        rows > lanes_ || rows * W > kMaxColumns) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: proposals out of range");
    }
    const std::int32_t N = rows * W, G = rows * K;
    const bool by_row = lanes_ > 1;
    if (round.width <= 0 || round.width > pending_columns() ||
        (by_row && rows * round.width > kMaxColumns)) {
        throw std::invalid_argument("Glimmer DFlash2 drafter: pending width out of range");
    }
    each([&](int r) { rank_[at(r)]->work->reset(); });
    {
        Arrears arrears{.rows = rows, .width = round.width, .lane = 0};
        arrears.frontier = round.frontier;
        arrears.count    = round.pending;
        std::array<std::optional<WorkspaceArena::Scope>, 2> held;
        each([&](int r) {
            Rank& own = *rank_[at(r)];
            held[at(r)].emplace(own.work->scope());
            if (!by_row) {
                arrears.features[at(r)] = own.features.slice(1, 0, round.width);
                return;
            }
            const auto F         = own.features.ne[0];
            arrears.lanes[at(r)] = round.lanes[at(r)];
            Tensor gathered      = own.work->alloc(DType::BF16, {F, round.width, rows});
            ops::glimmer_gather_columns(pending(r), round.lanes[at(r)], round.pending[at(r)],
                                        gathered, ranks_[at(r)].stream);
            arrears.features[at(r)] = gathered.view({F, rows * round.width});
        });
        materialize(arrears);
    }

    std::array<Tensor, 2> x, coefficients, z, residual, positions;
    each([&](int r) {
        const DFlash2Rank& d                    = ranks_[at(r)];
        Rank& own                               = *rank_[at(r)];
        const cudaStream_t s                    = d.stream;
        positions[at(r)]                        = own.block_positions.slice(0, 0, N);
        residual[at(r)]                         = own.residual.slice(1, 0, N);
        const execution::EmbeddingParameters& e = d.target->text.embedding;
        for (std::int32_t b = 0; b < rows; ++b) {
            Tensor row = positions[at(r)].slice(0, b * W, W);
            ops::consecutive_positions(round.frontier[at(r)].slice(0, b, 1), nullptr, row, s);
            Tensor first = residual[at(r)].slice(1, b * W, 1);
            ops::glimmer_embedding_nvfp4(round.anchor[at(r)].slice(0, b, 1), e.table,
                                         e.global_scale, false, eps, first, s);
            const Tensor masks = residual[at(r)].slice(1, b * W + 1, K);
            CUDA_CHECK(::ninfer::memcpy_device_async(masks.data, own.masks.data, masks.bytes(), s));
        }
        tap("embed", -1, r, residual[at(r)]);
        x[at(r)]            = own.work->alloc(DType::BF16, {H, N});
        coefficients[at(r)] = own.work->alloc(DType::BF16, {C, N});
        z[at(r)]            = own.work->alloc(DType::BF16, {H, N});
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
        for (std::int32_t b = 0; b < rows; ++b) {
            Tensor row = out.slice(1, b * W, W);
            ops::dynamic_conv_input(x[at(r)].slice(1, b * W, W),
                                    coefficients[at(r)].slice(1, b * W, W), conv.base_kernel, row,
                                    s);
        }
    };
    // The output side: the convolution of z added to the residual.
    const auto convolve_output = [&](int r, const DFlash2ConvParameters& conv) {
        for (std::int32_t b = 0; b < rows; ++b) {
            Tensor row = residual[at(r)].slice(1, b * W, W);
            ops::dynamic_conv_output_add(z[at(r)].slice(1, b * W, W),
                                         coefficients[at(r)].slice(1, b * W, W), conv.base_kernel,
                                         row, ranks_[at(r)].stream);
        }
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
            Tensor convolved     = own.work->alloc(DType::BF16, {H, N});
            convolve_input(r, layer.input_norm, layer.attention_conv, convolved);
            tap("attention_conv_input", std::int32_t(l), r, convolved);
            // query and key|value are two parents; the attention reads them from one column.
            const std::int32_t q_rows = layer.query.weight.n, kv_rows = layer.key_value.weight.n;
            Tensor q  = own.work->alloc(DType::BF16, {q_rows, N});
            Tensor kv = own.work->alloc(DType::BF16, {kv_rows, N});
            ops::linear(convolved, layer.query.weight, q, layer.query.policy, *own.work, s);
            ops::linear(convolved, layer.key_value.weight, kv, layer.key_value.policy, *own.work,
                        s);
            Tensor qkv              = own.work->alloc(DType::BF16, {q_rows + kv_rows, N});
            const std::size_t pitch = std::size_t(q_rows + kv_rows) * 2;
            CUDA_CHECK(cudaMemcpy2DAsync(qkv.data, pitch, q.data, std::size_t(q_rows) * 2,
                                         std::size_t(q_rows) * 2, std::size_t(N),
                                         cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(cudaMemcpy2DAsync(
                static_cast<std::byte*>(qkv.data) + std::size_t(q_rows) * 2, pitch, kv.data,
                std::size_t(kv_rows) * 2, std::size_t(kv_rows) * 2, std::size_t(N),
                cudaMemcpyDeviceToDevice, s));
            ops::head_rmsnorm_rope(qkv, nq, nkv, layer.query_norm, layer.key_norm, positions[at(r)],
                                   config_.rope_theta, eps, s);
            o[at(r)]    = own.work->alloc(DType::BF16, {nq * kHeadDim, N});
            Tensor seen = o[at(r)].view({nq * kHeadDim, W, rows});
            ops::glimmer_sliding_block_attention(
                qkv.view({q_rows + kv_rows, W, rows}), nq, nkv, own.caches[l],
                by_row ? &round.lanes[at(r)] : nullptr, round.frontier[at(r)], window, scale,
                *own.work, seen, s);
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
            convolve_output(r, layer.attention_conv);
            tap("attention_residual", std::int32_t(l), r, residual[at(r)]);
            Tensor convolved = own.work->alloc(DType::BF16, {H, N});
            convolve_input(r, layer.post_attention_norm, layer.mlp_conv, convolved);
            tap("mlp_conv_input", std::int32_t(l), r, convolved);
            const std::int32_t F = layer.gate_up.weight.n / 2;
            Tensor gu            = own.work->alloc(DType::BF16, {2 * F, N});
            ops::linear(convolved, layer.gate_up.weight, gu, layer.gate_up.policy, *own.work, s);
            h[at(r)] = own.work->alloc(DType::BF16, {F, N});
            ops::silu_mul(gu.slice(0, 0, F), gu.slice(0, F, F), h[at(r)], s);
        });
        project_rows(h,
                     {&ranks_[0].parameters->layers[l].down,
                      width_ == 2 ? &ranks_[1].parameters->layers[l].down : nullptr},
                     z);
        each([&](int r) {
            const auto& layer = ranks_[at(r)].parameters->layers[l];
            tap("mlp", std::int32_t(l), r, z[at(r)]);
            convolve_output(r, layer.mlp_conv);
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
        hidden[at(r)]              = own.work->alloc(DType::BF16, {H, G});
        for (std::int32_t b = 0; b < rows; ++b) {
            Tensor row = hidden[at(r)].slice(1, b * K, K);
            ops::rmsnorm(residual[at(r)].slice(1, b * W + 1, K), p.final_norm, eps, false, row, s);
        }
        const execution::TextParameters& text = d.target->text;
        Tensor logits                         = own.work->alloc(DType::BF16, {text.head_rows, G});
        const ops::GlimmerHeadParams raw{.multiplier = 1.0F,
                                         .softcap    = 0.0F,
                                         .valid_rows = text.valid_rows,
                                         .epilogue   = ops::GlimmerHeadEpilogue::RawBf16};
        ops::glimmer_head(hidden[at(r)], text.output_head.weight, raw, *own.work, logits, s);
        tap("final", -1, r, hidden[at(r)]);
        tap("logits", -1, r, logits, true);
        pairs[at(r)] = Tensor(own.pairs.data, DType::FP32, {2, kCandidates, G, width_});
        ops::vocab_top16_slots(logits, r * first_rows, r, pairs[at(r)], *own.work, s);
    });
    if (width_ == 2) {
        std::array<Tensor, 2> staging;
        each([&](int r) {
            staging[at(r)] = rank_[at(r)]->work->alloc(DType::FP32, {2, kCandidates, G, width_});
        });
        ops::allreduce_sum_f32(pairs, staging, nullptr, *tp_.execution, *tp_.events);
    }
    each([&](int r) {
        const DFlash2Rank& d       = ranks_[at(r)];
        const DFlash2Parameters& p = *d.parameters;
        Rank& own                  = *rank_[at(r)];
        const cudaStream_t s       = d.stream;
        Tensor ids(own.ids.data, DType::I32, {kCandidates, G});
        Tensor values(own.values.data, DType::FP32, {kCandidates, G});
        ops::vocab_top16_merge(pairs[at(r)], ids, values, s);
        const auto rank  = static_cast<std::int32_t>(config_.selector_rank);
        Tensor projected = own.work->alloc(DType::BF16, {rank, G});
        ops::linear(hidden[at(r)], p.hidden_projection.weight, projected,
                    p.hidden_projection.policy, *own.work, s);
        // The selector's operands at its alignment: the anchors in, the drafts out. A row's
        // base position is its anchor's: draft i is drawn with the noise of the column that
        // verifies it.
        const Tensor anchors = own.anchor.slice(0, 0, rows), bases = own.base.slice(0, 0, rows);
        CUDA_CHECK(::ninfer::memcpy_device_async(anchors.data, round.anchor[at(r)].data,
                                                 anchors.bytes(), s));
        CUDA_CHECK(::ninfer::memcpy_device_async(bases.data, round.frontier[at(r)].data,
                                                 bases.bytes(), s));
        Tensor out_drafts(own.drafts.data, DType::I32, {K, rows});
        Tensor q(own.proposal_q.data, DType::FP32, {kCandidates, K, rows});
        Tensor leads(own.leads.data, DType::FP32, {K, rows});
        const bool led = r == 0 && round.leads.data != nullptr;
        ops::candidate_selector_path(
            ids.view({kCandidates, K, rows}), values.view({kCandidates, K, rows}),
            projected.view({rank, K, rows}), anchors, p.predecessor_codebook, p.successor_codebook,
            bases, round.draw[at(r)], out_drafts, q, *own.work, s, ops::CandidateDraw::SharedGumbel,
            led ? &leads : nullptr);
        if (led) {
            CUDA_CHECK(
                ::ninfer::memcpy_device_async(round.leads.data, leads.data, std::size_t(G) * 4, s));
        }
        CUDA_CHECK(::ninfer::memcpy_device_async(round.drafts[at(r)].data, own.drafts.data,
                                                 std::size_t(G) * 4, s));
    });
}

} // namespace ninfer::models::glimmer::draft
