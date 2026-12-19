#include "models/glimmer/program/execution.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/layout.h"
#include "models/glimmer/draft/dflash2.h"
#include "models/glimmer/draft/parameters.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/execution/tp.h"
#include "models/glimmer/program/drafter_tuning.h"
#include "models/glimmer/program/program_impl.h"
#include "models/glimmer/program/speculative/round.h"
#include "models/glimmer/state/kv_state.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/glimmer_argmax.h"
#include "ninfer/ops/m5_head.h"
#include "ninfer/ops/peer_mailbox.h"
#include "ninfer/ops/scatter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::glimmer::detail {
namespace {

namespace exec = execution;

// Logit columns of one scoring call: the capped FP32 logits come back to the Host, 4 bytes per
// padded vocabulary row a column of Host traffic and of device buffer.
constexpr std::int32_t kScoreColumns = 64;

// The mailbox slot of the captured decode step's all-reduces (one token's BF16 partial sums).
constexpr std::size_t kMailboxSlotBytes = std::size_t{16} << 10;

// Bytes of the next GEMM's weight each captured exchange prefetches into L2 while it waits on
// PCIe (PeerMailbox::set_l2_prefetch, the forward's stage_prefetch hints): about what the DRAM
// moves in that wait. A larger hint keeps prefetching under the next kernels and slows the step.
constexpr std::size_t kExchangePrefetchBytes = std::size_t{2} << 20;

// Device memory planned per rank for the startup warmup and the decode graph: the kernels' code
// loaded on first launch, the instantiated graph and its upload.
constexpr std::size_t kGraphAllowanceBytes = std::size_t{16} << 20;
// Device memory planned per rank for each graph of a step of batch rows.
constexpr std::size_t kRowsGraphAllowanceBytes = std::size_t{6} << 20;

// Device memory planned per rank for the speculative round beside the drafter's own: its logits
// and buffers, and its graph.
constexpr std::size_t kRoundAllowanceBytes = std::size_t{32} << 20;

// The most candidates the Host sampler keeps (top_k up to the model card's 64).
constexpr std::int32_t kHostTopK = 64;

[[nodiscard]] std::size_t at(int rank) { return static_cast<std::size_t>(rank); }

// Counter-based uniform draw in [0, 1) keyed by (seed, position): no state, the same draw for the
// same request position.
[[nodiscard]] double uniform(std::uint64_t seed, std::uint32_t position) noexcept {
    std::uint64_t z = seed ^ (0x9e3779b97f4a7c15ULL * (std::uint64_t(position) + 1U));
    z               = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z               = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    z ^= z >> 31U;
    return double(z >> 11U) * (1.0 / 9007199254740992.0);
}

// The sampling contract of ops::sample (ninfer/ops/sampling.h) over Host FP32 logits: penalties,
// then the top_k best (lower id first on ties; at most kHostTopK), weights
// exp((v - max) / temperature), min_p, top_p, one draw.
[[nodiscard]] TokenId sample_host(std::span<const float> logits,
                                  const ResolvedSamplingParameters& sampling,
                                  std::span<const TokenId> generated, std::uint32_t position) {
    std::unordered_map<TokenId, std::uint32_t> counts;
    if (sampling.presence_penalty != 0.0F || sampling.frequency_penalty != 0.0F) {
        for (const TokenId id : generated) { ++counts[id]; }
    }
    const auto adjusted = [&](std::size_t v) {
        float value = logits[v];
        if (!counts.empty()) {
            if (const auto found = counts.find(static_cast<TokenId>(v)); found != counts.end()) {
                value -=
                    sampling.presence_penalty + sampling.frequency_penalty * float(found->second);
            }
        }
        return value;
    };
    const std::size_t k =
        std::size_t(std::clamp(sampling.top_k <= 0 ? kHostTopK : sampling.top_k, 1, kHostTopK));
    std::vector<std::pair<float, TokenId>> best;
    best.reserve(k + 1);
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const float value = adjusted(v);
        if (!std::isfinite(value)) { continue; }
        if (best.size() == k && value <= best.back().first) { continue; }
        auto where = std::upper_bound(best.begin(), best.end(), value,
                                      [](float x, const auto& item) { return x > item.first; });
        best.insert(where, {value, static_cast<TokenId>(v)});
        if (best.size() > k) { best.pop_back(); }
    }
    if (best.empty()) { throw std::runtime_error("sampling found no finite logit"); }
    if (sampling.temperature <= 0.0F) { return best.front().second; }
    std::vector<double> weights(best.size());
    for (std::size_t i = 0; i < best.size(); ++i) {
        weights[i] = std::exp(double(best[i].first - best.front().first) / sampling.temperature);
    }
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    std::size_t keep   = weights.size();
    if (sampling.min_p > 0.0F) {
        while (keep > 1 && weights[keep - 1] < sampling.min_p * weights[0]) { --keep; }
    }
    if (sampling.top_p < 1.0F) {
        double cumulative = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            cumulative += weights[i];
            if (cumulative >= sampling.top_p * total) {
                keep = i + 1;
                break;
            }
        }
    }
    const double kept =
        std::accumulate(weights.begin(), weights.begin() + std::ptrdiff_t(keep), 0.0);
    double draw = uniform(sampling.seed, position) * kept;
    for (std::size_t i = 0; i < keep; ++i) {
        draw -= weights[i];
        if (draw < 0.0) { return best[i].second; }
    }
    return best[keep - 1].second;
}

// The bytes of a rank's KV state that an anchor image keeps: the rings, one contiguous range
// planned first. The global pages stay in place and the batch row is the one lane's.
[[nodiscard]] std::size_t image_bytes(const KvStateLayout& layout) {
    return layout.ring_end - layout.ring_begin;
}

// The widest call whose features the drafter consumes: a prompt chunk, or a round's block.
[[nodiscard]] std::int32_t draft_width(const SequenceLayout& layout,
                                       const draft::DFlash2Config& config) {
    return std::max<std::int32_t>(std::int32_t(layout.forward_tokens),
                                  std::int32_t(config.block_size));
}

// A row whose token needs the capped FP32 logits on the Host: sampling or penalties.
[[nodiscard]] bool host_choice(const ResolvedSamplingParameters& sampling) noexcept {
    return sampling.temperature > 0.0F || sampling.presence_penalty != 0.0F ||
           sampling.frequency_penalty != 0.0F;
}

[[nodiscard]] std::size_t free_device_bytes() {
    std::size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// The Glimmer forward over the lanes' sequences: prompt chunks run eagerly on one lane, a
// single-token decode replays one captured graph (eagerly without CUDA Graphs), and a decode step
// of B lanes runs as one forward of B rows (one captured graph per B). Every lane owns its ring
// lane and its block-table row, so a call only writes the batch rows' lanes (set_rows()).
//
// With --spec dflash2 the drafter follows one lane's sequence (owner_): at one lane always, at
// more the lane that started while it followed none, until that lane decodes as a row of a
// multi-row step (ordinary steps do not feed it). Its context comes from every call on that lane
// with more than one token (prompt chunks, forced tokens) and from the rounds (speculate()), each
// replayed from one captured graph at its K. With --spec auto the Program also takes ordinary
// steps between rounds, and the decode step of that lane feeds the drafter too: its graph copies
// the step's five states into a staging column and appends it to the pending features at the
// pending count (the step words); the next round materializes them inside its graph when there
// are at most K + 1, otherwise eagerly before it (catch_up), as before a prompt chunk.
class ForwardExecution final : public ProgramExecution {
public:
    ForwardExecution(const exec::Parameters& parameters, const exec::Parameters* peer,
                     const SequenceLayout& layout, ExecutionContext& execution)
        : execution_(execution), tp_(execution.tp), layout_(layout),
          config_(parameters.model.config().text),
          rank_config_(tp_ == 2 ? exec::shard_text_config(config_, 2) : config_),
          parameters_{&parameters, peer} {
        if (layout_.max_concurrency == 0 || layout_.max_concurrency > kMaximumEngineConcurrency ||
            (layout_.max_concurrency > 1 && layout_.context_cache)) {
            throw std::logic_error("Glimmer execution runs 1.." +
                                   std::to_string(kMaximumEngineConcurrency) +
                                   " lanes, without the context cache at more than one");
        }
        lanes_ = layout_.max_concurrency;
        if ((layout_.pool_pages != 0) != (lanes_ > 1)) {
            throw std::logic_error("Glimmer execution: a page pool exactly with more lanes");
        }
        // The pool's free pages, lowest index taken first.
        free_pages_.reserve(layout_.pool_pages);
        for (std::uint32_t page = layout_.pool_pages; page > 0; --page) {
            free_pages_.push_back(std::int32_t(page - 1U));
        }
        lane_pages_.assign(lanes_, {});
        rows_host_.assign(lanes_, 0);
        max_logits_ = std::int32_t(std::max(layout_.logit_columns, lanes_));
        bounds_     = {.max_tokens        = std::int32_t(layout_.forward_tokens),
                       .max_logit_columns = max_logits_,
                       .max_rows          = std::int32_t(lanes_),
                       .max_context       = layout_.capacity};
        if (tp_ == 2) {
            const bool peer_access = ops::enable_peer_access(execution_);
            events_.emplace(execution_);
            if (!peer_access) {
                // Page-locked once, for the widest call (the prefill chunk, or a step of every
                // lane) and the widest logits. Chunks of 1 MiB: each chunk's host-to-device leg
                // overlaps the next chunk's device-to-host leg.
                const auto capacity = exec::host_exchange_capacity(
                    std::int32_t(config_.hidden_size), parameters_[1]->text.head_rows,
                    std::max(bounds_.max_tokens, bounds_.max_rows), max_logits_);
                try {
                    exchange_.emplace(execution_, capacity, std::size_t(1) << 20);
                } catch (const std::runtime_error& error) {
                    throw std::runtime_error(std::string(error.what()) +
                                             ". It grows with --prefill-chunk (" +
                                             std::to_string(layout_.prefill_chunk) + " here)");
                }
                events_->attach_host_exchange(&*exchange_);
            }
        }
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            LayoutBuilder builder;
            state_layout_[at(r)] =
                plan_kv_state(builder, rank_config_, layout_.capacity, lanes_, layout_.pool_pages);
            backing_[at(r)] = std::make_unique<DeviceBuffer>(state_layout_[at(r)].bytes);
            // Positions the sequence has not reached hold zeros, not stale device memory.
            backing_[at(r)]->fill(0);
            state_[at(r)] = std::make_unique<KvState>(
                DeviceSpan{backing_[at(r)]->p, backing_[at(r)]->bytes}, state_layout_[at(r)]);
            workspace_[at(r)] = std::make_unique<DeviceBuffer>(layout_.workspace_bytes);
            work_[at(r)]      = std::make_unique<WorkspaceArena>(
                DeviceSpan{workspace_[at(r)]->p, layout_.workspace_bytes});
            const std::size_t columns = std::max(layout_.forward_tokens, lanes_);
            ids_[at(r)]               = std::make_unique<DeviceBuffer>(columns * 4);
            positions_[at(r)]         = std::make_unique<DeviceBuffer>(columns * 4);
            if (layout_.context_cache) {
                image_[at(r)] = std::make_unique<DeviceBuffer>(image_bytes(state_layout_[at(r)]));
            }
        }
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        const std::size_t Vp = config_.padded_vocab_size;
        logits_mem_          = std::make_unique<DeviceBuffer>(Vp * std::size_t(max_logits_) * 4);
        argmax_mem_          = std::make_unique<DeviceBuffer>(std::size_t(lanes_) * 4);
        argmax_partials_     = std::make_unique<DeviceBuffer>(
            ops::glimmer_argmax_partial_bytes(static_cast<std::int32_t>(lanes_)));
        step_io_ = std::make_unique<PinnedHostBuffer>(kStepWords * sizeof(std::int32_t));
        if (layout_.draft_tokens > 0) { create_drafter(); }
        prepare();
    }

    void reset(std::uint32_t lane) override {
        require_lane(lane);
        if (lanes_ == 1) {
            for (int r = 0; r < tp_; ++r) {
                const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
                state_[at(r)]->reset(stream(r));
                CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            }
        }
        if (owner_ >= 0 && owner_ != std::int32_t(lane)) { return; }
        owner_ = drafter_ ? std::int32_t(lane) : -1;
        if (drafter_) { drafter_->clear_pending(); }
        forget_pending();
    }

    void release(std::uint32_t lane) noexcept override {
        if (lanes_ > 1 && owner_ == std::int32_t(lane)) { owner_ = -1; }
        unmap(lane);
    }

    std::uint32_t pool_free_pages() const noexcept override {
        return std::uint32_t(free_pages_.size());
    }

    bool map_lane(std::uint32_t lane, std::uint32_t positions) override {
        require_lane(lane);
        const std::uint32_t pages = (positions + kKvStatePageTokens - 1) / kKvStatePageTokens;
        if (layout_.pool_pages == 0 || pages > state_layout_[0].pages) {
            throw std::logic_error("Glimmer execution: no pool, or pages beyond the lane");
        }
        unmap(lane);
        if (pages > free_pages_.size()) { return false; }
        std::vector<std::int32_t>& held = lane_pages_[lane];
        held.assign(free_pages_.end() - std::ptrdiff_t(pages), free_pages_.end());
        std::reverse(held.begin(), held.end());
        free_pages_.resize(free_pages_.size() - pages);
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            state_[at(r)]->map_pages(lane, held);
        }
        return true;
    }

    // At one lane the drafter always follows it (also across a resume from the context cache).
    bool drafts(std::uint32_t lane) const noexcept override {
        return drafter_ && (lanes_ == 1 || owner_ == std::int32_t(lane));
    }

    std::vector<TokenId> decode_rows(std::span<const std::uint32_t> lanes,
                                     std::span<const TokenId> tokens,
                                     std::span<const std::uint32_t> positions,
                                     std::span<const ResolvedSamplingParameters* const> select,
                                     std::span<const std::span<const TokenId>> generated) override {
        const std::size_t B = lanes.size();
        if (B == 0 || B > lanes_ || tokens.size() != B || positions.size() != B ||
            select.size() != B || generated.size() != B) {
            throw std::logic_error("Glimmer decode rows are invalid");
        }
        std::vector<std::int32_t> at_positions(B);
        for (std::size_t b = 0; b < B; ++b) {
            require_lane(lanes[b]);
            if (positions[b] + 1U > layout_.capacity ||
                std::count(lanes.begin(), lanes.end(), lanes[b]) != 1) {
                throw std::logic_error("Glimmer decode rows exceed their planned extent");
            }
            at_positions[b] = std::int32_t(positions[b]);
        }
        // Ordinary steps do not feed the drafter: it stops following a lane that decodes here.
        if (owner_ >= 0 &&
            std::find(lanes.begin(), lanes.end(), std::uint32_t(owner_)) != lanes.end()) {
            owner_ = -1;
        }
        set_rows(lanes);
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            ids_[at(r)]->copy_from_host(tokens.data(), B * 4);
            positions_[at(r)]->copy_from_host(at_positions.data(), B * 4);
        }
        const auto rows = std::int32_t(B);
        {
            const ScopedCurrentDevice scope(execution_.dev[0]->device);
            if (!layout_.cuda_graph) {
                rows_body(rows);
            } else {
                auto& graph = rows_graph_.at(B - 1U);
                if (!graph.ready()) { capture_rows(rows); }
                if (tp_ == 2) { bridge_->gate_launch(stream(1), stream(0)); }
                graph.launch(stream(0));
                if (tp_ == 2) { bridge_->gate_peer_after_launch(stream(1), stream(0)); }
            }
        }
        synchronize();
        // The rows' tokens: the device argmax for greedy rows without penalties, sample_host over
        // the row's capped logits otherwise.
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        bind_logits(rows);
        std::vector<TokenId> out(B);
        CUDA_CHECK(cudaMemcpy(out.data(), argmax_mem_->p, B * 4, cudaMemcpyDeviceToHost));
        std::vector<float> host;
        const std::size_t Vp = config_.padded_vocab_size, V = config_.vocab_size;
        for (std::size_t b = 0; b < B; ++b) {
            if (!host_choice(*select[b])) { continue; }
            host.resize(V);
            CUDA_CHECK(cudaMemcpy(host.data(), static_cast<const float*>(logits_mem_->p) + b * Vp,
                                  V * 4, cudaMemcpyDeviceToHost));
            out[b] = sample_host(host, *select[b], generated[b], positions[b]);
        }
        return out;
    }

    void save_image(std::uint32_t lane) override {
        copy_image(lane, true);
        if (drafter_) { drafter_->save_image(); }
    }

    void restore_image(std::uint32_t lane) override {
        copy_image(lane, false);
        if (drafter_) { drafter_->restore_image(); }
        forget_pending();
    }

    std::uint32_t draft_tokens() const noexcept override {
        return drafter_ ? layout_.draft_tokens : 0U;
    }

    std::vector<StartupCost> startup_costs() const override { return startup_costs_; }

    std::vector<TokenId> speculate(std::uint32_t lane, TokenId anchor, std::uint32_t frontier,
                                   std::uint32_t extent, const ResolvedSamplingParameters& select,
                                   std::span<const TokenId> generated) override {
        require_lane(lane);
        const std::uint32_t K = layout_.draft_tokens;
        if (!drafts(lane) || extent > K || frontier + K + 1U > layout_.capacity) {
            throw std::logic_error("Glimmer speculative round outside its planned extent");
        }
        bind(lane);
        // The round materializes at most its own width of pending columns; ordinary steps
        // (--spec auto) may have left more.
        if (pending_columns_ > std::int32_t(K) + 1) { catch_up(frontier); }
        if (!round_) {
            transport();
            std::array<speculative::RoundRank, 2> ranks{};
            for (int r = 0; r < tp_; ++r) {
                ranks[at(r)] = {.config     = &rank_config_,
                                .parameters = parameters_[at(r)],
                                .work       = work_[at(r)].get(),
                                .stream     = stream(r),
                                .device     = execution_.dev[at(r)]->device,
                                .state      = state_[at(r)].get()};
            }
            round_ = std::make_unique<speculative::VerifyRound>(
                config_, ranks, tp_,
                exec::ForwardCollectives{&execution_, events_ ? &*events_ : nullptr},
                bridge_ ? &*bridge_ : nullptr, K, bounds_, drafter_.get());
        }
        speculative::VerifyIngress& in = round_->ingress();
        in.anchor                      = anchor;
        in.frontier                    = static_cast<std::int32_t>(frontier);
        in.extent                      = static_cast<std::int32_t>(extent);
        round_->launch(layout_.cuda_graph);
        pending_width_                       = std::int32_t(K) + 1;
        const speculative::VerifyEgress& out = round_->egress();
        pending_columns_                     = out.count;
        if (!host_choice(select)) {
            return {out.licensed.begin(), out.licensed.begin() + out.count};
        }
        // The Host sampler, column by column, on the capped FP32 logits of the columns verified.
        const std::size_t Vp = config_.padded_vocab_size, V = config_.vocab_size;
        if (!sampled_) {
            sampled_ =
                std::make_unique<PinnedHostBuffer>(Vp * (std::size_t(K) + 1U) * sizeof(float));
        }
        const std::span<const float> host(static_cast<const float*>(sampled_->data()),
                                          Vp * (std::size_t(extent) + 1U));
        {
            const ScopedCurrentDevice scope(execution_.dev[0]->device);
            CUDA_CHECK(cudaMemcpy(sampled_->data(), round_->logits().data, host.size() * 4,
                                  cudaMemcpyDeviceToHost));
        }
        std::vector<TokenId> history(generated.begin(), generated.end());
        std::vector<TokenId> taken;
        for (std::uint32_t j = 0; j <= extent; ++j) {
            const TokenId token =
                sample_host(host.subspan(std::size_t(j) * Vp, V), select, history, frontier + j);
            taken.push_back(token);
            if (j == extent || token != out.drafts[j]) { break; }
            history.push_back(token);
        }
        if (static_cast<std::int32_t>(taken.size()) != out.count) {
            round_->recommit(static_cast<std::int32_t>(taken.size()));
            pending_columns_ = static_cast<std::int32_t>(taken.size());
        }
        return taken;
    }

    void settle(std::uint32_t lane, std::uint32_t committed) override {
        require_lane(lane);
        if (!round_ || !drafts(lane)) {
            throw std::logic_error("Glimmer settle without a speculative round");
        }
        bind(lane);
        round_->recommit(static_cast<std::int32_t>(committed));
        pending_columns_ = static_cast<std::int32_t>(committed);
    }

    std::optional<TokenId> prefill(std::uint32_t lane, std::span<const TokenId> tokens,
                                   std::uint32_t position,
                                   const ResolvedSamplingParameters* select) override {
        require_lane(lane);
        bind(lane);
        run(tokens, position, select != nullptr ? 1 : 0, drafts(lane));
        if (select == nullptr) { return std::nullopt; }
        return choose(*select, {}, position + std::uint32_t(tokens.size()) - 1U);
    }

    TokenId decode(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
                   const ResolvedSamplingParameters& select,
                   std::span<const TokenId> generated) override {
        require_lane(lane);
        bind(lane);
        if (tokens.size() == 1 && layout_.cuda_graph) {
            replay(tokens.front(), position, drafts(lane));
            return choose(select, generated, position, true);
        }
        run(tokens, position, 1, drafts(lane));
        return choose(select, generated, position + std::uint32_t(tokens.size()) - 1U);
    }

    std::vector<float> score(std::span<const TokenId> tokens, std::uint32_t first_target) override {
        reset(0);
        bind(0);
        std::vector<float> out;
        out.reserve(tokens.size() - first_target);
        const std::size_t Vp = config_.padded_vocab_size, V = config_.vocab_size;
        std::vector<float> host;
        // Column t of a call at `begin` predicts tokens[begin + t + 1]; the last token predicts
        // nothing and is not run.
        const std::uint32_t inputs = static_cast<std::uint32_t>(tokens.size()) - 1U;
        for (std::uint32_t begin = 0; begin < inputs;) {
            const std::uint32_t width =
                std::min({std::uint32_t(max_logits_), layout_.prefill_chunk, inputs - begin});
            const bool wanted = begin + width >= first_target;
            run(tokens.subspan(begin, width), begin, wanted ? std::int32_t(width) : 0);
            if (wanted) {
                host.resize(Vp * width);
                const ScopedCurrentDevice scope(execution_.dev[0]->device);
                CUDA_CHECK(cudaMemcpy(host.data(), logits_mem_->p, host.size() * 4,
                                      cudaMemcpyDeviceToHost));
                for (std::uint32_t t = 0; t < width; ++t) {
                    const std::uint32_t target = begin + t + 1U;
                    if (target < first_target) { continue; }
                    const float* column = host.data() + std::size_t(t) * Vp;
                    const float peak    = *std::max_element(column, column + V);
                    double sum          = 0.0;
                    for (std::size_t v = 0; v < V; ++v) {
                        sum += std::exp(double(column[v] - peak));
                    }
                    out.push_back(float(double(column[tokens[target]] - peak) - std::log(sum)));
                }
            }
            begin += width;
        }
        return out;
    }

    // Rank 0's device (tp 2 ranks hold the same shapes): weights, the fixed sequence memory (the
    // KV state with its global K/V at max_context, the anchor image, the token and logit
    // buffers), the workspace, and the startup warmup and graph preparation per rank.
    MemorySummary memory_summary() const override {
        MemorySummary out;
        out.device          = execution_.dev[0]->device;
        out.max_context     = layout_.capacity;
        out.kv_cache        = KvCacheStorage::BFloat16;
        const auto& weights = parameters_[0]->model.storage_stats();
        const std::size_t weight_bytes =
            tp_ == 2 ? weights.per_device_capacity_bytes[0] : weights.device_capacity_bytes;
        out.weights                = ArenaMemorySummary{weight_bytes, weight_bytes, weight_bytes};
        std::size_t sequence_bytes = backing_[0]->bytes + ids_[0]->bytes + positions_[0]->bytes +
                                     logits_mem_->bytes + argmax_mem_->bytes +
                                     argmax_partials_->bytes;
        if (image_[0] != nullptr) { sequence_bytes += image_[0]->bytes; }
        if (drafter_) { sequence_bytes += drafter_->state_bytes() + drafter_->workspace_bytes(); }
        out.sequence = ArenaMemorySummary{sequence_bytes, sequence_bytes, sequence_bytes};
        out.workspace =
            ArenaMemorySummary{workspace_[0]->bytes, work_[0]->used(), work_[0]->peak_used()};
        out.workspace_logical_peak_bytes = work_[0]->peak_used();
        out.cuda_graph_allowance_bytes   = layout_.graph_allowance_bytes;
        out.cuda_graph_observed_bytes    = graph_observed_bytes_;
        out.kv_payload_bytes             = layout_.page_group_bytes *
                               (layout_.pool_pages != 0
                                    ? std::size_t(layout_.pool_pages)
                                    : std::size_t(state_layout_[0].pages) * state_layout_[0].lanes);
        out.prefill_chunk = layout_.prefill_chunk;
        return out;
    }

    void reset_memory_peaks() noexcept override {
        for (int r = 0; r < tp_; ++r) { work_[at(r)]->reset_peak(); }
    }

    std::vector<std::uint8_t> snapshot(std::uint32_t lane) const override {
        require_lane(lane);
        std::vector<std::uint8_t> out;
        const auto append = [&](const void* device, std::size_t bytes) {
            const std::size_t offset = out.size();
            out.resize(offset + bytes);
            CUDA_CHECK(cudaMemcpy(out.data() + offset, device, bytes, cudaMemcpyDeviceToHost));
        };
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            append(backing_[at(r)]->p, backing_[at(r)]->bytes);
        }
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        const std::size_t Vp     = config_.padded_vocab_size;
        const std::size_t column = std::size_t(std::max<std::int64_t>(logits_.ne[1] - 1, 0)) * Vp;
        append(static_cast<const float*>(logits_mem_->p) + column, Vp * 4);
        return out;
    }

    TpTransportStatus tp_transport() const override {
        TpTransportStatus out;
        if (drafter_) {
            out.drafter = "DFlash2 (dflash2), " + std::to_string(layout_.draft_tokens) +
                          " drafts per round" +
                          (feeds_ ? " or an ordinary step, chosen per step" : "") +
                          (tp_ == 2 ? ", split by heads and vocabulary over 2 ranks" : "");
            if (!startup_costs_.empty()) {
                out.drafter += "; startup ms of a round / a step at";
                for (const StartupCost& cost : startup_costs_) {
                    char text[64];
                    std::snprintf(text, sizeof(text), " %u: %.2f / %.2f", cost.position,
                                  cost.round_ms, cost.step_ms);
                    out.drafter += text;
                }
            }
        }
        if (tp_ != 2) { return out; }
        out.eager_transport = exchange_ ? "pinned host exchange" : "direct peer copies";
        if (layout_.cuda_graph) {
            out.transport  = "mailbox";
            out.slot_bytes = kMailboxSlotBytes;
        } else {
            out.transport = out.eager_transport;
        }
        return out;
    }

private:
    void require_lane(std::uint32_t lane) const {
        if (lane >= lanes_) { throw std::logic_error("Glimmer execution has no such lane"); }
    }

    // The lane's pool pages back to the pool (their table entries stay until the next mapping).
    void unmap(std::uint32_t lane) noexcept {
        if (lane >= lane_pages_.size()) { return; }
        std::vector<std::int32_t>& held = lane_pages_[lane];
        for (auto page = held.rbegin(); page != held.rend(); ++page) {
            free_pages_.push_back(*page);
        }
        held.clear();
    }

    // At more than one lane: the batch rows' lanes the forward reads (KvState::rows()).
    void set_rows(std::span<const std::uint32_t> lanes) {
        if (lanes_ == 1 ||
            std::equal(lanes.begin(), lanes.end(), rows_host_.begin(),
                       [](std::uint32_t a, std::int32_t b) { return std::int32_t(a) == b; })) {
            return;
        }
        std::copy(lanes.begin(), lanes.end(), rows_host_.begin());
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            CUDA_CHECK(cudaMemcpy(state_[at(r)]->rows(std::int32_t(lanes.size())).data,
                                  rows_host_.data(), lanes.size() * 4, cudaMemcpyHostToDevice));
        }
    }

    // A call on lane `lane` alone: batch row 0 on its lane.
    void bind(std::uint32_t lane) { set_rows(std::span<const std::uint32_t>(&lane, 1)); }

    [[nodiscard]] cudaStream_t stream(int r) const { return execution_.dev[at(r)]->stream; }

    void synchronize() const {
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
        }
    }

    // Saves (or restores) the rings of every rank's state, stream ordered, then waits.
    void copy_image(std::uint32_t lane, bool save) {
        require_lane(lane);
        if (lanes_ != 1) { throw std::logic_error("Glimmer anchor images hold one lane"); }
        if (!layout_.context_cache) {
            throw std::logic_error("Glimmer execution has no anchor image without context cache");
        }
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            const KvStateLayout& state = state_layout_[at(r)];
            auto* live  = static_cast<unsigned char*>(backing_[at(r)]->p) + state.ring_begin;
            auto* image = static_cast<unsigned char*>(image_[at(r)]->p);
            CUDA_CHECK(cudaMemcpyAsync(save ? image : live, save ? live : image, image_bytes(state),
                                       cudaMemcpyDeviceToDevice, stream(r)));
        }
        synchronize();
    }

    // The two-device transport of the captured graphs, created once: the mailbox (wide slots for
    // a step of every lane and for the speculative round's columns) and the bridge.
    void transport() {
        if (tp_ != 2 || mailbox_) { return; }
        const std::size_t columns =
            std::max<std::size_t>(lanes_ > 1 ? lanes_ : 0, drafter_ ? speculative::kMaxWidth : 0);
        const std::size_t wide = std::size_t(config_.hidden_size) * 2 * columns;
        mailbox_.emplace(execution_, kMailboxSlotBytes, 2, wide > kMailboxSlotBytes ? wide : 0);
        // Every kernel that follows an exchange of the forward waits for its dependency before it
        // reads the stream's data, so an exchange may release it at entry: it launches while the
        // exchange waits on the peer.
        mailbox_->set_release_dependents(true);
        mailbox_->set_l2_prefetch_budget(kExchangePrefetchBytes);
        events_->attach_mailbox(&*mailbox_);
        bridge_.emplace(execution_.dev[0]->device, execution_.dev[1]->device);
    }

    void bind_logits(std::int32_t columns) {
        logits_ = Tensor(logits_mem_->p, DType::FP32,
                         {std::int32_t(config_.padded_vocab_size), std::max(columns, 1)});
    }

    [[nodiscard]] std::array<exec::ForwardRank<WorkspaceArena>, 2>
    forward_ranks(std::int32_t T, std::array<Tensor, 2>& ids, std::array<Tensor, 2>& positions) {
        std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
        for (int r = 0; r < tp_; ++r) {
            ids[at(r)]       = Tensor(ids_[at(r)]->p, DType::I32, {T});
            positions[at(r)] = Tensor(positions_[at(r)]->p, DType::I32, {T});
            ranks[at(r)]     = {.config     = &rank_config_,
                                .parameters = parameters_[at(r)],
                                .work       = work_[at(r)].get(),
                                .stream     = stream(r),
                                .device     = execution_.dev[at(r)]->device,
                                .state      = state_[at(r)].get(),
                                .positions  = &positions[at(r)]};
        }
        return ranks;
    }

    // Runs `tokens` at `position` on every rank (batch row 0's lane); the head writes the last
    // `logit_columns` columns. With `feed`, the call's states become the drafter's context.
    void run(std::span<const TokenId> tokens, std::uint32_t position, std::int32_t logit_columns,
             bool feed = false) {
        const auto T = static_cast<std::int32_t>(tokens.size());
        if (T == 0 || T > bounds_.max_tokens || logit_columns > max_logits_ ||
            position + tokens.size() > layout_.capacity) {
            throw std::logic_error("Glimmer forward call exceeds its planned extent");
        }
        std::vector<std::int32_t> positions(tokens.size());
        std::iota(positions.begin(), positions.end(), std::int32_t(position));
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            ids_[at(r)]->copy_from_host(tokens.data(), tokens.size() * 4);
            positions_[at(r)]->copy_from_host(positions.data(), positions.size() * 4);
        }
        std::array<Tensor, 2> ids, position_tensors;
        auto ranks = forward_ranks(T, ids, position_tensors);
        // The drafter's context of the last round first: this call's features replace it.
        feed = feed && drafter_;
        if (feed && pending_width_ > 0) { catch_up(position); }
        for (int r = 0; feed && r < tp_; ++r) { ranks[at(r)].features = drafter_->sink(r, T); }
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(logit_columns);
        {
            const ScopedCurrentDevice scope(execution_.dev[0]->device);
            forward.run(ids, exec::ForwardColumns{T, std::int32_t(position), logit_columns},
                        exec::ForwardLogits{&logits_});
        }
        synchronize();
        if (feed) {
            drafter_->append(std::int32_t(position), T);
            forget_pending();
        }
    }

    // Eager: the last round's licensed columns become the drafter's context, ending at
    // `frontier`.
    void catch_up(std::uint32_t frontier) {
        if (std::uint32_t(pending_columns_) > frontier) {
            throw std::logic_error("Glimmer pending drafter features beyond their frontier");
        }
        if (pending_width_ > 0) { drafter_->catch_up(std::int32_t(frontier), pending_width_); }
        forget_pending();
    }

    void forget_pending() {
        pending_width_   = 0;
        pending_columns_ = 0;
    }

    // The drafter of the artifact's dflash2 component, split like the target at tp 2.
    void create_drafter() {
        const auto& weights = parameters_[0]->model.weights().dflash2;
        if (!weights) { throw std::logic_error("Glimmer draft tokens without a drafter"); }
        const draft::DFlash2Config& logical = weights->config;
        dflash2_config_                     = draft::shard_dflash2_config(logical, tp_);
        std::array<draft::DFlash2Rank, 2> ranks{};
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            dflash2_parameters_[at(r)] = std::make_unique<draft::DFlash2Parameters>(
                parameters_[at(r)]->model, r, dflash2_config_);
            ranks[at(r)] = {&dflash2_config_, dflash2_parameters_[at(r)].get(), parameters_[at(r)],
                            stream(r), execution_.dev[at(r)]->device};
        }
        draft_width_ = draft_width(layout_, logical);
        drafter_     = std::make_unique<draft::DFlash2Drafter>(
            logical, ranks, tp_,
            exec::ForwardCollectives{&execution_, events_ ? &*events_ : nullptr}, draft_width_,
            layout_.context_cache);
        if (layout_.draft_backend != SpeculativeBackend::Auto) { return; }
        feeds_       = true;
        const auto H = std::int32_t(config_.hidden_size);
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            pending_[at(r)]   = drafter_->sink(r, draft_width_)->features;
            staging_[at(r)]   = std::make_unique<DeviceBuffer>(std::size_t(H) * kFed * 2);
            fed_words_[at(r)] = std::make_unique<DeviceBuffer>(3 * sizeof(std::int32_t));
            fed_sinks_[at(r)] = {drafter_->sink(r, 1)->layers,
                                 Tensor(staging_[at(r)]->p, DType::BF16, {H * kFed, 1})};
        }
    }

    // Startup, before the first request: one eager prompt block as wide as a prefill chunk with
    // the score path's logit columns, then the decode step (captured and replayed with CUDA Graphs,
    // eager otherwise) and the steps of batch rows, so the first request finds every kernel's code
    // loaded and the graphs uploaded. With CUDA Graphs the device memory this took on each rank
    // is the graph preparation's observation.
    void prepare() {
        if (layout_.capacity < 2) { return; }
        std::array<std::size_t, 2> free_before{};
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaDeviceSynchronize());
            free_before[at(r)] = free_device_bytes();
        }
        const ResolvedSamplingParameters greedy;
        const std::uint32_t width = std::min(layout_.prefill_chunk, layout_.capacity - 1U);
        const std::vector<TokenId> block(width, 0);
        // With a pool every lane maps the positions the warmup writes, each to pages of its own.
        if (layout_.pool_pages != 0) {
            for (std::uint32_t lane = 0; lane < lanes_; ++lane) {
                if (!map_lane(lane,
                              std::min(layout_.capacity, width + layout_.draft_tokens + 2U))) {
                    throw std::invalid_argument(
                        "Glimmer KV page pool is smaller than one prefill chunk per lane: raise "
                        "--kv-capacity");
                }
            }
        }
        bind(0);
        owner_ = drafter_ ? 0 : -1;
        run(block, 0, std::min<std::int32_t>(max_logits_, std::int32_t(width)),
            drafter_ != nullptr);
        (void)choose(greedy, {}, width - 1U);
        const std::array<TokenId, 1> next{0};
        (void)decode(0, next, width, greedy, {});
        // The speculative round's graph, captured here like the decode step's.
        if (drafter_ && width + 1U + layout_.draft_tokens + 1U <= layout_.capacity) {
            (void)speculate(0, 0, width + 1U, 0, greedy, {});
            if (feeds_ && layout_.cuda_graph && lanes_ == 1) { time_steps(width + 1U); }
        }
        // The steps of 2..lanes batch rows, captured like the decode step's (each row a lane of
        // its own at the same position).
        if (lanes_ > 1) {
            std::vector<std::uint32_t> lanes(lanes_), positions(lanes_, width);
            std::iota(lanes.begin(), lanes.end(), 0U);
            const std::vector<TokenId> tokens(lanes_, 0);
            const std::vector<const ResolvedSamplingParameters*> select(lanes_, &greedy);
            const std::vector<std::span<const TokenId>> generated(lanes_);
            for (std::size_t B = 2; B <= lanes_; ++B) {
                (void)decode_rows(std::span(lanes).first(B), std::span(tokens).first(B),
                                  std::span(positions).first(B), std::span(select).first(B),
                                  std::span(generated).first(B));
            }
        }
        for (std::uint32_t lane = 0; lane < lanes_; ++lane) {
            reset(lane);
            unmap(lane);
        }
        owner_ = -1;
        if (!layout_.cuda_graph) { return; }
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::size_t free_after = free_device_bytes();
            graph_observed_bytes_[at(r)] =
                free_before[at(r)] > free_after ? free_before[at(r)] - free_after : 0;
        }
    }

    // The startup's timing of the decode steps of --spec auto (startup_costs()): at every context
    // of the cost table from `first` on that leaves room for a round, and at the last position
    // that does, five fed ordinary steps and five rounds of K drafts, each block's median of its
    // last three. Every call runs at its position with nothing pending, so the drafter
    // materializes nothing; prepare() resets the state afterwards.
    void time_steps(std::uint32_t first) {
        using Clock              = std::chrono::steady_clock;
        const std::uint32_t K    = layout_.draft_tokens;
        const std::uint32_t last = layout_.capacity - K - 1U;
        const ResolvedSamplingParameters greedy;
        const std::array<TokenId, 1> token{0};
        std::vector<std::uint32_t> positions;
        for (const tuning::CostKnot& knot : tuning::kCosts) {
            const std::uint32_t at = std::max(knot.context, first);
            if (at <= last && (positions.empty() || at > positions.back())) {
                positions.push_back(at);
            }
        }
        if (positions.empty() || last > positions.back()) { positions.push_back(last); }
        const auto median = [&](const auto& call) {
            std::array<double, 3> ms{};
            for (std::size_t i = 0; i < 5; ++i) {
                drafter_->clear_pending();
                forget_pending();
                const auto begin = Clock::now();
                call();
                if (i >= 2) {
                    ms[i - 2] =
                        std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
                }
            }
            std::sort(ms.begin(), ms.end());
            return ms[1];
        };
        for (const std::uint32_t at : positions) {
            StartupCost cost;
            cost.position = at;
            cost.step_ms  = median([&] { (void)decode(0, token, at, greedy, {}); });
            cost.round_ms = median([&] { (void)speculate(0, 0, at, K, greedy, {}); });
            startup_costs_.push_back(cost);
        }
        drafter_->clear_pending();
        forget_pending();
    }

    // One decode step from the captured graph: the token and its position go to the fixed device
    // buffers the graph reads; the state advances inside it. With `feed` (--spec auto, the lane the
    // drafter follows) its states join the drafter's pending features, which are caught up first
    // when they fill the drafter's widest call.
    void replay(TokenId token, std::uint32_t position, bool feed) {
        if (position + 1U > layout_.capacity) {
            throw std::logic_error("Glimmer decode exceeds its planned extent");
        }
        feed = feed && feeds_;
        if (feed && pending_columns_ >= draft_width_) { catch_up(position); }
        if (!graph_.ready()) { capture_decode(position); }
        // Every replay ends synchronized, so no graph still reads the step's host words.
        auto* io = static_cast<std::int32_t*>(step_io_->data());
        io[0]    = token;
        io[1]    = static_cast<std::int32_t>(position);
        if (feeds_) {
            io[3] = pending_columns_;
            io[4] = feed ? kFed : 0;
            io[5] = pending_columns_ + (feed ? 1 : 0);
        }
        {
            const ScopedCurrentDevice scope(execution_.dev[0]->device);
            if (tp_ == 2) { bridge_->gate_launch(stream(1), stream(0)); }
            graph_.launch(stream(0));
            if (tp_ == 2) { bridge_->gate_peer_after_launch(stream(1), stream(0)); }
        }
        synchronize();
        if (feed) {
            ++pending_columns_;
            pending_width_ = std::max(pending_width_, pending_columns_);
        }
    }

    // The decode step: T = 1 with its capped logits and the argmax on rank 0, one graph over both
    // devices whose all-reduces go through the mailbox. Captured once, at the first single-token
    // decode, and replayed for every later step of every request: the state, the token, the
    // position and the workspace keep their addresses (the arena is deterministic at T = 1), and
    // the global attention's envelope is every position of the context. `position` only bounds
    // the call; the graph reads the position from its device buffer.
    void capture_decode(std::uint32_t position) {
        transport();
        synchronize();
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        const auto body = [&] { decode_body(position); };
        if (tp_ == 2) {
            definition_.capture(stream(0), body, DecodeGraphPeerCapture{&*bridge_, stream(1)});
        } else {
            definition_.capture(stream(0), body);
        }
        graph_.instantiate(definition_);
        graph_.upload(stream(0));
        synchronize();
    }

    // The step of B batch rows, captured once per B like capture_decode.
    void capture_rows(std::int32_t B) {
        transport();
        synchronize();
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        auto& definition = rows_definition_.at(std::size_t(B) - 1U);
        auto& graph      = rows_graph_.at(std::size_t(B) - 1U);
        const auto body  = [&] { rows_body(B); };
        if (tp_ == 2) {
            definition.capture(stream(0), body, DecodeGraphPeerCapture{&*bridge_, stream(1)});
        } else {
            definition.capture(stream(0), body);
        }
        graph.instantiate(definition);
        graph.upload(stream(0));
        synchronize();
    }

    // The work of a step of B batch rows (decode_rows): the forward of the B tokens in ids_ at the
    // positions in positions_ over the lanes of KvState::rows(), the logits of every row and the
    // argmax of each row on rank 0.
    void rows_body(std::int32_t B) {
        std::array<Tensor, 2> ids, position_tensors;
        const auto ranks = forward_ranks(B, ids, position_tensors);
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(B);
        forward.run(ids, exec::ForwardColumns{B, 0, B, B, 1, layout_.capacity},
                    exec::ForwardLogits{&logits_});
        argmax(logits_);
    }

    // The decode step's work (stream ordered, captured by capture_decode): the forward of the
    // token in ids_ at the position in positions_ (`position` only bounds the call), its capped
    // logits and argmax. With --spec auto the forward writes the step's five states into the
    // staging column, and the step copies them into the drafter's pending features at the column
    // of step word 3 (word 4: the states copied, 0 for a lane the drafter does not follow) and
    // sets the drafter's pending count to word 5.
    void decode_body(std::uint32_t position) {
        // The token and the position come from the pinned step words and the argmax goes back
        // to them, as copies inside the graph (no host copies around a replay).
        auto* io = static_cast<std::int32_t*>(step_io_->data());
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaMemcpyAsync(ids_[at(r)]->p, io, 4, cudaMemcpyHostToDevice, stream(r)));
            CUDA_CHECK(cudaMemcpyAsync(positions_[at(r)]->p, io + 1, 4, cudaMemcpyHostToDevice,
                                       stream(r)));
            if (feeds_) {
                CUDA_CHECK(cudaMemcpyAsync(fed_words_[at(r)]->p, io + 3, 3 * sizeof(std::int32_t),
                                           cudaMemcpyHostToDevice, stream(r)));
            }
        }
        std::array<Tensor, 2> ids, position_tensors;
        auto ranks = forward_ranks(1, ids, position_tensors);
        for (int r = 0; feeds_ && r < tp_; ++r) { ranks[at(r)].features = &fed_sinks_[at(r)]; }
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(1);
        forward.run(ids, exec::ForwardColumns{1, std::int32_t(position), 1, 1, 1, layout_.capacity},
                    exec::ForwardLogits{&logits_});
        argmax(logits_);
        CUDA_CHECK(cudaMemcpyAsync(io + 2, argmax_mem_->p, 4, cudaMemcpyDeviceToHost, stream(0)));
        if (!feeds_) { return; }
        const auto H = std::int32_t(config_.hidden_size);
        std::array<Tensor, 2> counts;
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            auto* words = static_cast<std::int32_t*>(fed_words_[at(r)]->p);
            const Tensor source(staging_[at(r)]->p, DType::BF16, {H, kFed, 1});
            Tensor destination(pending_[at(r)].data, DType::BF16, {H, kFed, pending_[at(r)].ne[1]});
            ops::scatter_bf16_batch(source, Tensor(words, DType::I32, {1}),
                                    Tensor(words + 1, DType::I32, {1}), destination, stream(r));
            counts[at(r)] = Tensor(words + 2, DType::I32, {1});
        }
        drafter_->commit(counts);
    }

    // The argmax of each column of `logits` (rank 0) over the vocabulary into argmax_mem_.
    void argmax(const Tensor& logits) {
        Tensor out(argmax_mem_->p, DType::I32, {logits.ne[1]});
        Tensor partials(argmax_partials_->p, DType::U8,
                        {static_cast<std::int32_t>(argmax_partials_->bytes)});
        ops::glimmer_argmax_f32(logits, std::int32_t(config_.vocab_size), partials, out, stream(0));
    }

    // The token of the last logit column: the argmax of the capped logits over the vocabulary for
    // a greedy row without penalties, otherwise sample_host over them. `replayed`: the captured
    // step already wrote the argmax.
    [[nodiscard]] TokenId choose(const ResolvedSamplingParameters& sampling,
                                 std::span<const TokenId> generated, std::uint32_t position,
                                 bool replayed = false) {
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        if (replayed) { bind_logits(1); }
        if (!host_choice(sampling)) {
            if (!replayed) {
                argmax(logits_.slice(1, logits_.ne[1] - 1, 1));
                CUDA_CHECK(cudaStreamSynchronize(stream(0)));
            }
            if (replayed) { return static_cast<const std::int32_t*>(step_io_->data())[2]; }
            TokenId id = 0;
            CUDA_CHECK(cudaMemcpy(&id, argmax_mem_->p, 4, cudaMemcpyDeviceToHost));
            return id;
        }
        std::vector<float> host(config_.vocab_size);
        const std::size_t column = std::size_t(logits_.ne[1] - 1) * config_.padded_vocab_size;
        CUDA_CHECK(cudaMemcpy(host.data(), static_cast<const float*>(logits_mem_->p) + column,
                              host.size() * 4, cudaMemcpyDeviceToHost));
        return sample_host(host, sampling, generated, position);
    }

    ExecutionContext& execution_;
    int tp_ = 1;
    SequenceLayout layout_;
    const TextConfig& config_;
    TextConfig rank_config_;
    std::array<const exec::Parameters*, 2> parameters_{};
    exec::ForwardBounds bounds_;
    std::optional<ops::PeerEvents> events_;
    std::optional<ops::HostExchange> exchange_;
    std::optional<ops::PeerMailbox> mailbox_;
    std::optional<DecodeGraphPeerBridge> bridge_;
    DecodeGraphDefinition definition_;
    DecodeGraphExecutable graph_;
    // The step of B batch rows (index B - 1).
    std::array<DecodeGraphDefinition, kMaximumEngineConcurrency> rows_definition_;
    std::array<DecodeGraphExecutable, kMaximumEngineConcurrency> rows_graph_;
    // Lanes, and at more than one the batch rows' lanes last written to the device.
    std::uint32_t lanes_ = 1;
    std::vector<std::int32_t> rows_host_;
    // With a pool: the pages no lane holds, and each lane's pages in position order.
    std::vector<std::int32_t> free_pages_;
    std::vector<std::vector<std::int32_t>> lane_pages_;
    std::int32_t max_logits_ = 1;
    std::array<std::size_t, 2> graph_observed_bytes_{};
    std::array<KvStateLayout, 2> state_layout_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> backing_, ids_, positions_, image_;
    std::array<std::unique_ptr<KvState>, 2> state_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> workspace_;
    std::array<std::unique_ptr<WorkspaceArena>, 2> work_;
    // Rank 0's capped FP32 logits [Vp, columns] of the last call, and the rows' argmax.
    std::unique_ptr<DeviceBuffer> logits_mem_, argmax_mem_, argmax_partials_;
    // The decode graph's step words: token, position (read by the graph), argmax (written by it),
    // then with --spec auto the drafter's feeding: column, states copied, pending count after it.
    static constexpr std::size_t kStepWords = 6;
    std::unique_ptr<PinnedHostBuffer> step_io_;
    Tensor logits_;
    // The drafter and its round (--spec dflash2 with the artifact's component), the lane it
    // follows (-1: none), and the capped logits of a sampled round's columns on the Host.
    draft::DFlash2Config dflash2_config_;
    std::array<std::unique_ptr<draft::DFlash2Parameters>, 2> dflash2_parameters_;
    std::unique_ptr<draft::DFlash2Drafter> drafter_;
    std::unique_ptr<speculative::VerifyRound> round_;
    std::int32_t owner_ = -1;
    std::unique_ptr<PinnedHostBuffer> sampled_;
    // The width of the round whose features the drafter has not consumed (0: none), and how many
    // of its columns are pending (the drafter's device count).
    std::int32_t pending_width_ = 0, pending_columns_ = 0;
    // The drafter's widest call (its pending features' columns).
    std::int32_t draft_width_ = 0;
    // --spec auto: the decode step feeds the drafter (feeds_). Per rank the step's states
    // (staging_, BF16 [5 H, 1], the forward's sink fed_sinks_) join the drafter's pending
    // features (pending_, BF16 [5 H, draft_width_]) at the column in fed_words_ (I32: column,
    // states copied, pending count after the step; step words 3-5).
    static constexpr std::int32_t kFed = std::int32_t(draft::kFeatures);
    bool feeds_                        = false;
    std::array<Tensor, 2> pending_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> staging_, fed_words_;
    std::array<exec::FeatureSink, 2> fed_sinks_;
    // The startup's timings (time_steps()).
    std::vector<StartupCost> startup_costs_;
};

} // namespace

SequenceLayout plan_sequence_layout(const exec::Parameters& parameters,
                                    const exec::Parameters* peer_parameters,
                                    const EngineOptions& options) {
    const TextConfig& logical = parameters.model.config().text;
    const int tp              = options.tp;
    const TextConfig config   = tp == 2 ? exec::shard_text_config(logical, 2) : logical;
    SequenceLayout layout;
    layout.capacity        = options.max_context;
    layout.max_concurrency = options.max_concurrency;
    layout.prefill_chunk   = options.prefill_chunk;
    layout.page_tokens     = std::uint32_t(kKvStatePageTokens);
    LayoutBuilder builder;
    const KvStateLayout state =
        plan_kv_state(builder, config, options.max_context, options.max_concurrency);
    // BF16 K and V of the rank's KV heads at every global layer.
    layout.page_group_bytes = std::size_t(kKvStatePageTokens) * 2 * 2 * config.key_width() *
                              config.layers_of(LayerKind::Global);
    std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
    const std::array<const exec::Parameters*, 2> rank_parameters{&parameters, peer_parameters};
    for (int r = 0; r < tp; ++r) {
        ranks[at(r)].config     = &config;
        ranks[at(r)].parameters = rank_parameters[at(r)];
        ranks[at(r)].device     = r;
    }
    // --spec dflash2 or auto on an artifact with the drafter: a round of K + 1 columns with their
    // logits.
    const auto& dflash2 = parameters.model.weights().dflash2;
    const bool drafted  = (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                          options.speculative.backend == SpeculativeBackend::Auto) &&
                         dflash2 && options.speculative.draft_tokens > 0;
    const std::uint32_t round = drafted ? options.speculative.draft_tokens + 1U : 0U;
    layout.forward_tokens     = std::max(options.prefill_chunk, round);
    layout.logit_columns =
        std::max(std::min<std::uint32_t>(kScoreColumns, options.prefill_chunk), round);
    const auto lanes = std::max<std::uint32_t>(options.max_concurrency, 1);
    const exec::ForwardBounds bounds{.max_tokens = std::int32_t(layout.forward_tokens),
                                     .max_logit_columns =
                                         std::int32_t(std::max(layout.logit_columns, lanes)),
                                     .max_rows    = std::int32_t(lanes),
                                     .max_context = options.max_context};
    layout.workspace_bytes = exec::forward_workspace_bytes(logical, ranks, tp, bounds);
    const std::size_t Vp   = logical.padded_vocab_size;
    const std::size_t io   = std::size_t(std::max(options.prefill_chunk, lanes)) * 8 +
                           Vp * std::size_t(bounds.max_logit_columns) * 4 + lanes * 4;
    // The global K/V planes are the curve's page groups (max_context per lane at one lane, the
    // plan's pool at more): the fixed bytes leave them out.
    const std::size_t global_kv = layout.page_group_bytes * state.pages * state.lanes;
    layout.context_cache        = options.context_cache.enabled;
    layout.cuda_graph           = options.use_cuda_graph;
    layout.image_bytes          = layout.context_cache ? image_bytes(state) : 0;
    // One graph per batch width beside the decode step's at more than one lane (a few MiB each).
    layout.graph_allowance_bytes =
        !layout.cuda_graph ? 0
        : state.lanes > 1  ? 2 * kGraphAllowanceBytes + kRowsGraphAllowanceBytes * state.lanes
                           : kGraphAllowanceBytes;
    if (drafted) {
        layout.draft_tokens  = options.speculative.draft_tokens;
        layout.draft_backend = options.speculative.backend;
        layout.draft_bytes   = draft::DFlash2Drafter::planned_bytes(
                                 dflash2->config, draft::shard_dflash2_config(dflash2->config, tp),
                                 parameters.text.head_rows, draft_width(layout, dflash2->config),
                                 layout.context_cache) +
                             kRoundAllowanceBytes;
    }
    layout.fixed_bytes = state.bytes - std::min(state.bytes, global_kv) + layout.workspace_bytes +
                         io + layout.image_bytes + layout.graph_allowance_bytes +
                         layout.draft_bytes;
    return layout;
}

std::unique_ptr<ProgramExecution> make_program_execution(const exec::Parameters& parameters,
                                                         const exec::Parameters* peer_parameters,
                                                         const SequenceLayout& layout,
                                                         ExecutionContext& execution) {
    return std::make_unique<ForwardExecution>(parameters, peer_parameters, layout, execution);
}

} // namespace ninfer::models::glimmer::detail
