#include "models/glimmer/program/execution.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/host_sampler.h"
#include "core/layout.h"
#include "core/settled_copy.h"
#include "models/glimmer/draft/dflash2.h"
#include "models/glimmer/draft/parameters.h"
#include "models/glimmer/execution/forward.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/execution/tp.h"
#include "models/glimmer/execution/vision.h"
#include "models/glimmer/program/drafter_context.h"
#include "models/glimmer/program/drafter_tuning.h"
#include "models/glimmer/program/page_pool.h"
#include "models/glimmer/program/program_impl.h"
#include "models/glimmer/program/speculative/draft_draw.h"
#include "models/glimmer/program/speculative/round.h"
#include "models/glimmer/program/speculative/width.h"
#include "models/glimmer/state/kv_state.h"
#include "models/glimmer/vision_layout.h"
#include "models/lanes/logit_columns.h"
#include "models/load_options.h"
#include "models/vision/prefill_session.h"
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
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::detail {
namespace {

namespace exec = execution;

// Logit columns of one scoring call: the capped FP32 logits come back to the Host, 4 bytes per
// padded vocabulary row a column of Host traffic and of device buffer.
constexpr std::int32_t kScoreColumns = 64;

// The mailbox slot of the captured decode step's all-reduces (one token's BF16 partial sums).
constexpr std::size_t kMailboxSlotBytes = std::size_t{16} << 10;

// Device memory planned per rank for the startup warmup and the decode graph: the kernels' code
// loaded on first launch, the instantiated graph and its upload.
constexpr std::size_t kGraphAllowanceBytes = std::size_t{16} << 20;
// Device memory planned per rank for each graph of a step or a speculative round of batch rows.
constexpr std::size_t kRowsGraphAllowanceBytes = std::size_t{6} << 20;

// Device memory planned per rank for the speculative round beside the drafter's own: its logits
// and buffers, and its graph.
constexpr std::size_t kRoundAllowanceBytes = std::size_t{32} << 20;

// The Host sampler: top_k up to the model card's 64, and the noise the drafter's own draws share.
constexpr HostSamplerRule kHostSampler{64, HostDraw::Gumbel};

[[nodiscard]] std::size_t at(int rank) { return static_cast<std::size_t>(rank); }

// The bytes of a rank's KV state that a state image keeps: one lane's rings. The global pages stay
// in place and the batch row is written before every call.
[[nodiscard]] std::size_t ring_bytes(const KvStateLayout& layout) {
    return layout.ring.payload_bytes() / layout.lanes;
}

// With shared leading blocks, then the K/V of one global page: the last one of a block, which its
// end may leave partial.
[[nodiscard]] std::size_t image_bytes(const KvStateLayout& state, const SequenceLayout& layout) {
    return ring_bytes(state) + (layout.shared_prefix_tokens != 0 ? layout.page_group_bytes : 0U);
}

// The most columns of a call whose features the drafter consumes: those of a prompt chunk within
// its window, or a round's block.
[[nodiscard]] std::int32_t draft_width(const SequenceLayout& layout,
                                       const draft::DFlash2Config& config) {
    return std::int32_t(
        std::max(std::min(layout.forward_tokens, config.sliding_window), config.block_size));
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
// With --spec dflash2 or auto the drafter holds a context per lane (context_). It comes from every
// call with more than one token (the prompt chunks' columns it will read, forced tokens), from the
// rounds (speculate(), one captured graph per number of rows) and, with --spec auto or several
// lanes, from the ordinary steps: there a lane takes one whenever more rows run together than a
// round takes, and must find its context complete when fewer do. The step's graph copies its rows'
// five states into a staging block and appends them to the lanes' pending features at the columns
// of the step words; a round materializes its rows' pending features inside its graph when there
// are at most K + 1, otherwise they become context eagerly before it (catch_up), as before a prompt
// chunk.
class ForwardExecution final : public ProgramExecution {
public:
    ForwardExecution(const exec::Parameters& parameters, const exec::Parameters* peer,
                     const SequenceLayout& layout, ExecutionContext& execution)
        : execution_(execution), tp_(execution.tp), layout_(layout),
          config_(parameters.model.config().text),
          rank_config_(tp_ == 2 ? exec::shard_text_config(config_, 2) : config_),
          parameters_{&parameters, peer} {
        if (layout_.max_concurrency == 0 || layout_.max_concurrency > kMaximumEngineConcurrency) {
            throw std::logic_error("Glimmer execution runs 1.." +
                                   std::to_string(kMaximumEngineConcurrency) + " lanes");
        }
        lanes_ = layout_.max_concurrency;
        if (lanes_ > 1 && layout_.pool_pages == 0) {
            throw std::logic_error("Glimmer execution: several lanes share a page pool");
        }
        pool_ = PagePool(layout_.pool_pages, lanes_);
        rows_host_.assign(lanes_, 0);
        max_logits_ = std::int32_t(std::max(layout_.logit_columns, lanes_));
        bounds_     = {.max_tokens        = std::int32_t(layout_.forward_tokens),
                       .max_logit_columns = max_logits_,
                       .max_rows          = std::int32_t(lanes_),
                       .max_row_columns   = std::int32_t(layout_.round_columns),
                       .max_context       = layout_.capacity,
                       .kv_storage        = layout_.kv_cache};
        if (tp_ == 2) {
            events_.emplace(execution_);
            if (!execution_.peer_access) {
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
            } else {
                // Over direct copies the split-phase sums need their lanes: without them a sum
                // waits for its transfer and the compute beside it for the sum.
                peer_lanes_.emplace(execution_, true);
                events_->attach_peer_lanes(&*peer_lanes_);
            }
        }
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            LayoutBuilder builder;
            state_layout_[at(r)] = plan_kv_state(builder, rank_config_, layout_.capacity, lanes_,
                                                 layout_.pool_pages, layout_.kv_cache);
            backing_[at(r)]      = std::make_unique<DeviceBuffer>(state_layout_[at(r)].bytes);
            // Positions the sequence has not reached hold zeros, not stale device memory.
            backing_[at(r)]->fill(0);
            state_[at(r)] = std::make_unique<KvState>(
                DeviceSpan{backing_[at(r)]->p, backing_[at(r)]->bytes}, state_layout_[at(r)]);
            for (std::uint32_t lane = 0; lane < lanes_; ++lane) {
                rings_[at(r)].push_back(lane_rings(state_layout_[at(r)], lane));
            }
            // The forward's arena, then what images need past it (SequenceLayout::vision).
            workspace_[at(r)] = std::make_unique<DeviceBuffer>(layout_.rank_workspace_bytes(r));
            work_[at(r)]      = std::make_unique<WorkspaceArena>(
                DeviceSpan{workspace_[at(r)]->p, layout_.workspace_bytes});
            const std::size_t columns = std::max(layout_.forward_tokens, lanes_);
            ids_[at(r)]               = std::make_unique<DeviceBuffer>(columns * 4);
            positions_[at(r)]         = std::make_unique<DeviceBuffer>(columns * 4);
            if (layout_.image_slots > 0) {
                images_[at(r)] = std::make_unique<DeviceBuffer>(
                    image_bytes(state_layout_[at(r)], layout_) * layout_.image_slots);
            }
        }
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        const std::size_t Vp = config_.padded_vocab_size;
        logits_mem_          = std::make_unique<DeviceBuffer>(Vp * std::size_t(max_logits_) * 4);
        argmax_mem_          = std::make_unique<DeviceBuffer>(std::size_t(lanes_) * 4);
        argmax_partials_     = std::make_unique<DeviceBuffer>(
            ops::glimmer_argmax_partial_bytes(static_cast<std::int32_t>(lanes_)));
        step_io_ = std::make_unique<PinnedHostBuffer>(kStepWords * lanes_ * sizeof(std::int32_t));
        const auto device_of = [&](int r) {
            return lanes::LogitColumns::Device{execution_.dev[at(r)]->device, stream(r)};
        };
        host_columns_ = std::make_unique<lanes::LogitColumns>(
            device_of(0), std::int32_t(config_.vocab_size),
            std::int32_t(std::max(lanes_, speculative::kMaxWidth)), kHostSampler, "Glimmer",
            tp_ == 2 ? std::optional(device_of(1)) : std::nullopt);
        if (layout_.draft_tokens > 0) { create_drafter(); }
        if (layout_.vision[at(layout_.vision_rank)]) {
            encoder_.emplace(execution_.dev[at(layout_.vision_rank)]->device);
        }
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
        if (drafter_) {
            context_.reset(lane);
            pending_[lane] = 0;
        }
    }

    void resume(std::uint32_t lane) override { require_lane(lane); }

    void release(std::uint32_t lane) noexcept override {
        pool_.release(lane); // its table entries stay until the next mapping
    }

    std::uint32_t pool_free_pages() const noexcept override { return pool_.free_pages(); }

    bool map_lane(std::uint32_t lane, std::uint32_t positions) override {
        require_lane(lane);
        const std::uint32_t pages = pages_of(positions);
        if (layout_.pool_pages == 0 || pages > state_layout_[0].pages) {
            throw std::logic_error("Glimmer execution: no pool, or pages beyond the lane");
        }
        const std::size_t first = pool_.lane(lane).size();
        if (!pool_.map(lane, pages)) { return false; }
        if (pages > first) { write_table(lane, std::uint32_t(first)); }
        return true;
    }

    std::vector<std::int32_t> detach_pages(std::uint32_t lane,
                                           std::uint32_t positions) noexcept override {
        return pool_.detach(lane, pages_of(positions));
    }

    void attach_pages(std::uint32_t lane, std::vector<std::int32_t>&& pages) override {
        require_pool(lane);
        pool_.attach(lane, std::move(pages));
        write_table(lane, 0);
    }

    void free_pages(std::vector<std::int32_t>&& pages) noexcept override {
        pool_.give_up(pages);
        pages.clear();
    }

    std::vector<std::int32_t> share_pages(std::uint32_t lane, std::uint32_t pages) override {
        require_pool(lane);
        return pool_.share(lane, pages);
    }

    void attach_shared(std::uint32_t lane, std::span<const std::int32_t> pages) override {
        require_pool(lane);
        pool_.attach_shared(lane, pages);
        write_table(lane, 0);
    }

    bool drafts(std::uint32_t lane, std::uint32_t frontier) const noexcept override {
        return drafter_ && context_.covers(lane, frontier);
    }

    std::vector<TokenId>
    decode_rows(std::span<const std::uint32_t> lanes, std::span<const TokenId> tokens,
                std::span<const std::uint32_t> positions,
                std::span<const ResolvedSamplingParameters* const> select,
                std::span<const std::span<const TokenId>> generated,
                std::span<runtime::RowConstraint* const> constraints = {}) override {
        const std::size_t B = lanes.size();
        if (B == 0 || B > lanes_ || tokens.size() != B || positions.size() != B ||
            select.size() != B || generated.size() != B ||
            (!constraints.empty() && constraints.size() != B)) {
            throw std::logic_error("Glimmer decode rows are invalid");
        }
        for (std::size_t b = 0; b < B; ++b) {
            require_mapped(lanes[b], positions[b], std::uint64_t(positions[b]) + 1U);
            if (positions[b] + 1U > layout_.capacity ||
                std::count(lanes.begin(), lanes.end(), lanes[b]) != 1) {
                throw std::logic_error("Glimmer decode rows exceed their planned extent");
            }
        }
        step(lanes, tokens, positions);
        // The rows' tokens: the device argmax for greedy rows without penalties when the row's
        // constraint admits it, the Host sampler over the row's capped logits otherwise.
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        bind_logits(std::int32_t(B));
        const std::int32_t* argmax = step_words(B, StepWord::Argmax);
        std::vector<TokenId> out(argmax, argmax + B);
        host_columns_->bind(logits_);
        for (std::size_t b = 0; b < B; ++b) {
            runtime::RowConstraint* constraint = constraints.empty() ? nullptr : constraints[b];
            if (constraint != nullptr) { constraint->fill({}, config_.vocab_size); }
            if (!host_choice(*select[b]) &&
                (constraint == nullptr || constraint->admit({&out[b], 1}))) {
                continue;
            }
            out[b] = host_columns_->draw(std::int32_t(b), *select[b], generated[b], positions[b],
                                         runtime::admitted(constraint, 0));
        }
        return out;
    }

    void save_image(std::uint32_t lane, std::uint32_t image) override {
        copy_image(lane, image, true);
        if (!drafter_ || !context_.save(lane, image)) { return; }
        catch_up(lane);
        drafter_->save_image(std::int32_t(lane), image);
    }

    void restore_image(std::uint32_t lane, std::uint32_t image) override {
        copy_image(lane, image, false);
        if (!drafter_) { return; }
        if (context_.restore(lane, image)) { drafter_->restore_image(std::int32_t(lane), image); }
        pending_[lane] = 0;
    }

    void save_page(std::uint32_t lane, std::uint32_t page, std::uint32_t image) override {
        copy_page(lane, page, image, true);
    }

    void restore_page(std::uint32_t lane, std::uint32_t page, std::uint32_t image) override {
        copy_page(lane, page, image, false);
    }

    std::uint32_t draft_tokens() const noexcept override {
        return drafter_ ? layout_.draft_tokens : 0U;
    }

    std::vector<StartupCost> startup_costs() const override { return startup_costs_; }

    std::vector<std::vector<TokenId>> speculate(std::span<const RoundRow> rows) override {
        const std::size_t B   = rows.size();
        const bool adaptive   = B == 1 && layout_.adaptive_drafts > 0;
        const std::uint32_t K = adaptive ? block_drafts(rows[0].extent)
                                         : speculative::round_drafts(layout_.draft_tokens, B);
        // The pending columns a round takes: with --adaptive-draft those of the widest round.
        const std::uint32_t width = (adaptive ? most_drafts() : K) + 1U;
        if (!drafter_ || B > lanes_ || K == 0) {
            throw std::logic_error("Glimmer speculative round of an unplanned number of rows");
        }
        std::array<std::uint32_t, speculative::kMaxRows> lanes{};
        for (std::size_t b = 0; b < B; ++b) {
            const RoundRow& row = rows[b];
            require_mapped(row.lane, row.frontier, std::uint64_t(row.frontier) + K + 1U);
            if (row.select == nullptr || row.extent > K ||
                std::uint64_t(row.frontier) + K + 1U > layout_.capacity ||
                std::count(lanes.begin(), lanes.begin() + std::ptrdiff_t(b), row.lane) != 0) {
                throw std::logic_error("Glimmer speculative round outside its planned extent");
            }
            lanes[b] = row.lane;
            // The round's graph takes a row's pending features as the ones that end at its frontier
            // and materializes at most `width` of them; ordinary steps, or a round of fewer rows,
            // may have left more.
            if (pending_[row.lane] > std::int32_t(width) ||
                context_.end(row.lane) != row.frontier) {
                catch_up(row.lane);
            }
        }
        set_rows(std::span(lanes).first(B));
        speculative::VerifyRound& round = adaptive ? draft_and_choose(rows[0]) : round_of(B, K);
        speculative::VerifyIngress& in  = round.ingress();
        for (std::size_t b = 0; b < B && !adaptive; ++b) { fill(in, b, rows[b]); }
        round.launch(layout_.cuda_graph);
        written_logits_                      = round.logits();
        const speculative::VerifyEgress& out = round.egress();
        for (std::size_t b = 0; b < B; ++b) {
            pending_[rows[b].lane] = out.count[b];
            context_.feed(rows[b].lane, rows[b].frontier, std::uint32_t(out.count[b]));
        }
        std::vector<std::vector<TokenId>> licensed(B);
        const std::size_t stride = round.drafts();
        for (std::size_t b = 0; b < B; ++b) {
            const TokenId* drafts = &out.drafts[b * stride];
            const auto extent     = static_cast<std::uint32_t>(in.extent[b]);
            const std::span<const TokenId> tokens(out.licensed.data() + b * (stride + 1U),
                                                  std::size_t(out.count[b]));
            if (rows[b].verified != nullptr) { *rows[b].verified = extent; }
            if (rows[b].constraint != nullptr) {
                rows[b].constraint->fill({drafts, extent}, config_.vocab_size);
            }
            // The round's own tokens are the row's unless it samples or its constraint refuses one.
            if (!host_choice(*rows[b].select) &&
                (rows[b].constraint == nullptr || rows[b].constraint->admit(tokens))) {
                licensed[b].assign(tokens.begin(), tokens.end());
                continue;
            }
            licensed[b] = sample_row(round, rows[b], extent, b * (stride + 1U), drafts);
            if (licensed[b].size() != tokens.size()) {
                settle(rows[b].lane, static_cast<std::uint32_t>(licensed[b].size()));
            }
        }
        return licensed;
    }

    void settle(std::uint32_t lane, std::uint32_t committed) override {
        require_lane(lane);
        if (!drafter_ || committed == 0 || committed > speculative::kMaxWidth) {
            throw std::logic_error("Glimmer settle without a speculative round");
        }
        context_.cut(lane, std::uint32_t(pending_[lane]), committed);
        pending_[lane] = static_cast<std::int32_t>(committed);
    }

    std::optional<TokenId> prefill(std::uint32_t lane, std::span<const TokenId> tokens,
                                   std::uint32_t position, const ResolvedSamplingParameters* select,
                                   const vision::Chunk* vision, runtime::RowConstraint* constraint,
                                   PromptEnd* end, std::uint32_t drafted_at,
                                   std::uint32_t route_tokens) override {
        require_mapped(lane, position, std::uint64_t(position) + tokens.size());
        bind(lane);
        const std::uint32_t after = position + std::uint32_t(tokens.size());
        const std::uint32_t from  = std::max(position, context_.reads_from(drafted_at));
        run(lane, tokens, position, select != nullptr ? 1 : 0, after - std::min(after, from),
            vision, route_tokens);
        if (select == nullptr) { return std::nullopt; }
        if (end == nullptr) { return choose(*select, {}, after - 1U, false, constraint); }
        end->argmax   = argmax_of_last();
        end->logits   = logits_of_last();
        end->frontier = after;
        return choose(*end, *select, constraint);
    }

    TokenId choose(const PromptEnd& end, const ResolvedSamplingParameters& select,
                   runtime::RowConstraint* constraint) override {
        if (end.frontier == 0 || end.logits.size() != config_.vocab_size) {
            throw std::logic_error("Glimmer execution: no logits after the prompt");
        }
        if (constraint != nullptr) { constraint->fill({}, config_.vocab_size); }
        if (!host_choice(select) &&
            (constraint == nullptr || constraint->admit({&end.argmax, 1}))) {
            return end.argmax;
        }
        return sample_host(end.logits, select, {}, end.frontier - 1U, kHostSampler,
                           runtime::admitted(constraint, 0));
    }

    std::unique_ptr<vision::PrefillSession>
    start_vision(const std::vector<vision::Item>& items,
                 std::vector<std::shared_ptr<const vision::Payload>>& payloads,
                 std::size_t prompt_tokens, std::vector<vision::UseSpan> uses) override {
        const int rank = layout_.vision_rank;
        if (!encoder_ || !parameters_[at(rank)]->vision) {
            throw std::logic_error("Glimmer execution has no image tower");
        }
        std::array<vision::Rank, 2> ranks{};
        for (int r = 0; r < tp_; ++r) {
            ranks[at(r)] = {&*execution_.dev[at(r)],
                            DeviceSpan{workspace_[at(r)]->p, workspace_[at(r)]->bytes},
                            &*layout_.vision[at(r)]};
        }
        const VisionConfig& config           = *parameters_[0]->model.config().vision;
        const exec::VisionHostWeights& tower = *parameters_[at(rank)]->vision;
        return std::make_unique<vision::PrefillSession>(
            std::span<const vision::Rank>(ranks.data(), at(tp_)), rank, items, payloads,
            prompt_tokens, std::move(uses), config.patch_features(),
            [this, &config, &tower, &items](std::uint32_t item,
                                            std::span<const std::uint16_t> patches, Tensor& output,
                                            const vision::Rank& on) {
                encoder_->encode_image(config, tower, build_vision_layout(items[item].grid, config),
                                       patches, config_.rms_norm_eps, output, on.workspace,
                                       *on.plan, on.device->stream);
            },
            handoff_peak_bytes_);
    }

    TokenId decode(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
                   const ResolvedSamplingParameters& select, std::span<const TokenId> generated,
                   runtime::RowConstraint* constraint = nullptr) override {
        require_mapped(lane, position, std::uint64_t(position) + tokens.size());
        if (tokens.size() == 1 && layout_.cuda_graph) {
            step({&lane, 1}, tokens, {&position, 1});
            return choose(select, generated, position, true, constraint);
        }
        bind(lane);
        run(lane, tokens, position, 1, std::uint32_t(tokens.size()));
        return choose(select, generated, position + std::uint32_t(tokens.size()) - 1U, false,
                      constraint);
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
        require_mapped(0, 0, inputs);
        for (std::uint32_t begin = 0; begin < inputs;) {
            const std::uint32_t width =
                std::min({std::uint32_t(max_logits_), layout_.prefill_chunk, inputs - begin});
            const bool wanted = begin + width >= first_target;
            run(0, tokens.subspan(begin, width), begin, wanted ? std::int32_t(width) : 0, 0);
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
    // KV state with its global K/V pages, the state images, the token and logit buffers), the
    // workspace, and the startup warmup and graph preparation per rank.
    MemorySummary memory_summary() const override {
        MemorySummary out;
        out.device          = execution_.dev[0]->device;
        out.max_context     = layout_.capacity;
        out.kv_cache        = layout_.kv_cache;
        const auto& weights = parameters_[0]->model.storage_stats();
        const std::size_t weight_bytes =
            tp_ == 2 ? weights.per_device_capacity_bytes[0] : weights.device_capacity_bytes;
        out.weights                = ArenaMemorySummary{weight_bytes, weight_bytes, weight_bytes};
        std::size_t sequence_bytes = backing_[0]->bytes + ids_[0]->bytes + positions_[0]->bytes +
                                     logits_mem_->bytes + argmax_mem_->bytes +
                                     argmax_partials_->bytes;
        if (images_[0] != nullptr) { sequence_bytes += images_[0]->bytes; }
        if (drafter_) { sequence_bytes += drafter_->state_bytes() + drafter_->workspace_bytes(); }
        out.sequence = ArenaMemorySummary{sequence_bytes, sequence_bytes, sequence_bytes};
        out.workspace =
            ArenaMemorySummary{workspace_[0]->bytes, work_[0]->used(), work_[0]->peak_used()};
        out.workspace_logical_peak_bytes = work_[0]->peak_used();
        if (const auto& plan = layout_.vision[0]) {
            out.vision_workspace = VisionWorkspaceMemorySummary{
                .aggregate_prompt_tokens = layout_.vision_prompt_tokens,
                .max_item_tokens         = plan->max_merged_tokens,
                .general_capacity_bytes  = plan->general_capacity_bytes,
                .encode_peak_bytes       = plan->encode_peak_bytes,
                .handoff_offset_bytes    = plan->handoff_offset_bytes,
                .handoff_capacity_bytes  = plan->handoff_capacity_bytes,
                .handoff_peak_bytes      = handoff_peak_bytes_,
            };
        }
        out.cuda_graph_allowance_bytes = layout_.graph_allowance_bytes;
        out.cuda_graph_observed_bytes  = graph_observed_bytes_;
        out.kv_payload_bytes           = layout_.page_group_bytes *
                               (layout_.pool_pages != 0
                                    ? std::size_t(layout_.pool_pages)
                                    : std::size_t(state_layout_[0].pages) * state_layout_[0].lanes);
        out.prefill_chunk = layout_.prefill_chunk;
        return out;
    }

    void reset_memory_peaks() noexcept override {
        for (int r = 0; r < tp_; ++r) { work_[at(r)]->reset_peak(); }
        handoff_peak_bytes_ = 0;
    }

    std::vector<std::uint8_t> snapshot(std::uint32_t lane) const override {
        require_lane(lane);
        ProgramObservation state;
        collect_kv_logits(state);
        std::vector<std::uint8_t> out;
        out.reserve(state.kv.size() + state.logits.size());
        out.insert(out.end(), state.kv.begin(), state.kv.end());
        out.insert(out.end(), state.logits.begin(), state.logits.end());
        return out;
    }

    ProgramObservation observation(std::uint32_t lane) const override {
        require_lane(lane);
        ProgramObservation out;
        collect_kv_logits(out);
        if (drafter_) {
            // Pending columns are not materialized into the rings until catch_up/round, so the
            // live ring frontier is the fed frontier less the pending columns.
            const std::uint32_t fed       = context_.end(lane);
            const std::uint32_t pending   = static_cast<std::uint32_t>(pending_[lane]);
            const std::uint32_t material  = fed > pending ? fed - pending : 0U;
            out.drafter_fed               = fed;
            out.drafter_material_frontier = material;
            out.drafter_pending_columns   = pending;
            out.drafter =
                drafter_->snapshot(static_cast<std::int32_t>(lane), material, pending_[lane]);
        }
        return out;
    }

    TpTransportStatus tp_transport() const override {
        TpTransportStatus out;
        if (drafter_) {
            out.drafter =
                "DFlash2 (dflash2), " + std::to_string(layout_.draft_tokens) +
                (layout_.adaptive_drafts > 0 ? " or " + std::to_string(layout_.adaptive_drafts) +
                                                   " drafts a round, verified as they pay,"
                                             : " drafts per round") +
                (layout_.draft_backend == SpeculativeBackend::Auto
                     ? " or an ordinary step, chosen per step"
                     : "") +
                speculative::describe(draft_draw_) +
                (tp_ == 2 ? ", split by heads and vocabulary over 2 ranks" : "") +
                (layout_.head_screen
                     ? ", its candidates through a screen of the output head"
                     : ", its candidates from the whole output head: no memory for the screen of " +
                           std::to_string(layout_.head_screen_bytes >> 20) + " MiB per rank");
            if (lanes_ > 1) {
                out.drafter += "; together";
                for (std::uint32_t rows = 2; rows <= lanes_ && round_rows(rows); ++rows) {
                    out.drafter +=
                        (rows > 2 ? ", " : " ") + std::to_string(rows) + " requests of " +
                        std::to_string(speculative::round_drafts(layout_.draft_tokens, rows));
                }
            }
            for (std::uint32_t rows = 0; const StartupCost& cost : startup_costs_) {
                if (cost.rows != rows) {
                    out.drafter += rows == 0 ? "; startup ms of a round / a step at" : ";";
                    if (cost.rows > 1) {
                        out.drafter += " with " + std::to_string(cost.rows) + " requests";
                    }
                    rows = cost.rows;
                }
                char text[64];
                std::snprintf(text, sizeof(text), " %u: %.2f / %.2f", cost.position, cost.round_ms,
                              cost.step_ms);
                out.drafter += text;
            }
        }
        if (tp_ != 2) { return out; }
        out.eager_transport = exchange_ ? "pinned host exchange" : "direct peer copies";
        if (peer_lanes_) {
            out.prefill_overlap = "direct peer lanes + slices";
        } else if (exchange_) {
            out.prefill_overlap = "pinned host lanes + slices";
        }
        if (layout_.cuda_graph) {
            out.transport  = "mailbox";
            out.slot_bytes = kMailboxSlotBytes;
        } else {
            out.transport = out.eager_transport;
        }
        return out;
    }

private:
    // The one collection of every rank's KV bytes and written capped logits, with their byte
    // counts; snapshot() serializes the two parts and observation() adds the drafter's state.
    void collect_kv_logits(ProgramObservation& out) const {
        const auto append = [](std::vector<std::uint8_t>& destination, const void* device,
                               std::size_t bytes) {
            const std::size_t offset = destination.size();
            destination.resize(offset + bytes);
            CUDA_CHECK(
                cudaMemcpy(destination.data() + offset, device, bytes, cudaMemcpyDeviceToHost));
        };
        for (int r = 0; r < tp_; ++r) {
            const auto rank = static_cast<std::size_t>(at(r));
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            out.kv_rank_bytes[rank] = backing_[at(r)]->bytes;
            append(out.kv, backing_[at(r)]->p, backing_[at(r)]->bytes);
        }
        for (int r = 0; r < tp_ && written_logits_[at(r)].data != nullptr; ++r) {
            const auto rank = static_cast<std::size_t>(at(r));
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            const Tensor& rows          = written_logits_[at(r)];
            const std::size_t bytes     = std::size_t(rows.ne[0]) * 4U;
            out.logits_rank_bytes[rank] = bytes;
            append(out.logits, rows.slice(1, rows.ne[1] - 1, 1).data, bytes);
        }
    }

    void require_lane(std::uint32_t lane) const {
        if (lane >= lanes_) { throw std::logic_error("Glimmer execution has no such lane"); }
    }

    void require_pool(std::uint32_t lane) const {
        require_lane(lane);
        if (layout_.pool_pages == 0) {
            throw std::logic_error("Glimmer execution: the lanes own their pages");
        }
    }

    // A call of the lane that writes positions [begin, end). With a pool the lane must hold their
    // pages, since the table entries past them still name pages that may be another sequence's,
    // and be their one user: a shared page is only read.
    void require_mapped(std::uint32_t lane, std::uint64_t begin, std::uint64_t end) const {
        require_lane(lane);
        if (layout_.pool_pages != 0 && end <= layout_.capacity &&
            !pool_.writable(lane, begin / kKvStatePageTokens,
                            (end + kKvStatePageTokens - 1U) / kKvStatePageTokens)) {
            throw std::logic_error("Glimmer execution: a call writes beyond the lane's own KV "
                                   "pages");
        }
    }

    // The pages of positions [0, positions).
    [[nodiscard]] static constexpr std::uint32_t pages_of(std::uint32_t positions) noexcept {
        return std::uint32_t((std::uint64_t(positions) + kKvStatePageTokens - 1U) /
                             kKvStatePageTokens);
    }

    // The lane's table entries from page `first` on, on every rank.
    void write_table(std::uint32_t lane, std::uint32_t first) {
        const std::span<const std::int32_t> pages = pool_.lane(lane).subspan(first);
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaStreamSynchronize(stream(r)));
            state_[at(r)]->map_pages(lane, first, pages);
        }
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
            copy_to_device(state_[at(r)]->rows(std::int32_t(lanes.size())).data, rows_host_.data(),
                           lanes.size() * 4);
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

    // Saves (or restores) the lane's rings on every rank, stream ordered, then waits.
    void copy_image(std::uint32_t lane, std::uint32_t index, bool save) {
        require_lane(lane);
        copy_ranges(index, 0, save, [&](int r) -> const auto& { return rings_[at(r)][lane]; });
    }

    // The same for one of the lane's pages, after the rings in the image.
    void copy_page(std::uint32_t lane, std::uint32_t page, std::uint32_t index, bool save) {
        require_pool(lane);
        const std::span<const std::int32_t> held = pool_.lane(lane);
        if (layout_.shared_prefix_tokens == 0 || page >= held.size() ||
            (!save && !pool_.writable(lane, page, page + 1U))) {
            throw std::logic_error("Glimmer execution: a page copy outside the lane's own pages");
        }
        copy_ranges(index, ring_bytes(state_layout_[0]), save, [&](int r) {
            return page_ranges(state_layout_[at(r)], std::uint32_t(held[page]));
        });
    }

    // Copies each rank's `ranges(rank)` of the backing to image `index`, one after the other from
    // byte `offset` of it on, or back.
    template <class Ranges>
    void copy_ranges(std::uint32_t index, std::size_t offset, bool save, Ranges&& ranges) {
        if (index >= layout_.image_slots) {
            throw std::logic_error("Glimmer execution has no such state image");
        }
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            auto* backing = static_cast<unsigned char*>(backing_[at(r)]->p);
            auto* image   = static_cast<unsigned char*>(images_[at(r)]->p) +
                          std::size_t(index) * image_bytes(state_layout_[at(r)], layout_) + offset;
            for (const ByteRange& range : ranges(r)) {
                unsigned char* live = backing + range.offset;
                CUDA_CHECK(cudaMemcpyAsync(save ? image : live, save ? live : image, range.bytes,
                                           cudaMemcpyDeviceToDevice, stream(r)));
                image += range.bytes;
            }
        }
        synchronize();
    }

    // Whether `rows` rows run a speculative round together.
    [[nodiscard]] bool round_rows(std::uint32_t rows) const noexcept {
        return drafter_ && speculative::round_drafts(layout_.draft_tokens, rows) > 0;
    }

    // Row b of a round's record, without its drafts.
    void fill(speculative::VerifyIngress& in, std::size_t b, const RoundRow& row) const {
        in.anchor[b]   = row.anchor;
        in.frontier[b] = static_cast<std::int32_t>(row.frontier);
        in.extent[b]   = static_cast<std::int32_t>(row.extent);
        in.pending[b]  = pending_[row.lane];
        in.proposal[b] = speculative::proposal_config(draft_draw_, *row.select);
    }

    // The most drafts of a round of one row.
    [[nodiscard]] std::uint32_t most_drafts() const {
        return std::max(layout_.draft_tokens, layout_.adaptive_drafts);
    }

    // The drafts of the block that serves `extent` of them with --adaptive-draft.
    [[nodiscard]] std::uint32_t block_drafts(std::uint32_t extent) const {
        return extent > layout_.draft_tokens ? most_drafts() : layout_.draft_tokens;
    }

    // The drafter's block for `row`, then the round of the width that pays for its drafts, its
    // record filled.
    speculative::VerifyRound& draft_and_choose(const RoundRow& row) {
        const std::uint32_t drafts = block_drafts(row.extent);
        auto& drafter_round        = draft_rounds_.at(drafts > layout_.draft_tokens ? 1 : 0);
        if (!drafter_round) {
            transport();
            drafter_round = std::make_unique<speculative::DraftRound>(
                round_ranks(), tp_, bridge_ ? &*bridge_ : nullptr, drafts, most_drafts() + 1U,
                *drafter_);
        }
        fill(drafter_round->ingress(), 0, row);
        drafter_round->launch(layout_.cuda_graph);
        const speculative::DraftEgress& block = drafter_round->egress();
        const speculative::VerifyIngress& in  = drafter_round->ingress();
        const std::uint32_t verified          = speculative::choose_drafts(
            std::span(block.confidence).first(drafts), row.extent, row.price);
        const std::size_t index = speculative::round_index(verified);
        auto& round             = given_rounds_.at(index);
        if (!round) {
            round = make_round(1, std::min(speculative::kVerifyDrafts[index], most_drafts()),
                               speculative::Drafts::Given);
        }
        speculative::VerifyIngress& given = round->ingress();
        given                             = in;
        given.extent[0]                   = static_cast<std::int32_t>(verified);
        given.pending[0]                  = 0; // the block took them
        std::copy_n(block.drafts.begin(), round->drafts(), given.drafts.begin());
        return *round;
    }

    // The round of B rows of K drafts each, created at its first use.
    speculative::VerifyRound& round_of(std::size_t B, std::uint32_t K) {
        auto& round = rounds_.at(B - 1U);
        if (!round) { round = make_round(B, K, speculative::Drafts::Proposed); }
        return *round;
    }

    [[nodiscard]] std::unique_ptr<speculative::VerifyRound>
    make_round(std::size_t B, std::uint32_t K, speculative::Drafts source) {
        transport();
        return std::make_unique<speculative::VerifyRound>(
            config_, round_ranks(), tp_,
            exec::ForwardCollectives{&execution_, events_ ? &*events_ : nullptr},
            bridge_ ? &*bridge_ : nullptr, std::uint32_t(B), K, bounds_, round_logits(),
            drafter_.get(), source);
    }

    // The rounds' logits: rank 0's where every other call's are, the peer's rows of the widest
    // round in memory of their own.
    [[nodiscard]] std::array<void*, 2> round_logits() {
        if (tp_ != 2) { return {logits_mem_->p, nullptr}; }
        if (!peer_logits_mem_) {
            const ScopedCurrentDevice scope(execution_.dev[1]->device);
            peer_logits_mem_ = std::make_unique<DeviceBuffer>(
                std::size_t(parameters_[1]->text.head_rows) * speculative::kMaxWidth * 4);
        }
        return {logits_mem_->p, peer_logits_mem_->p};
    }

    [[nodiscard]] std::array<speculative::RoundRank, 2> round_ranks() {
        std::array<speculative::RoundRank, 2> ranks{};
        for (int r = 0; r < tp_; ++r) {
            ranks[at(r)] = {.config     = &rank_config_,
                            .parameters = parameters_[at(r)],
                            .work       = work_[at(r)].get(),
                            .stream     = stream(r),
                            .device     = execution_.dev[at(r)]->device,
                            .state      = state_[at(r)].get()};
        }
        return ranks;
    }

    // The Host sampler over the columns a round verified for `row`, from its logit column `first`
    // on, column by column: `drafts` are the row's, `extent` of them verified.
    [[nodiscard]] std::vector<TokenId> sample_row(const speculative::VerifyRound& round,
                                                  const RoundRow& row, std::uint32_t extent,
                                                  std::size_t first, const TokenId* drafts) {
        const auto columns = [&](int r) {
            return round.logits()[at(r)].slice(1, std::int32_t(first), std::int32_t(extent) + 1);
        };
        if (tp_ == 2) {
            host_columns_->bind(columns(0), columns(1));
        } else {
            host_columns_->bind(columns(0));
        }
        std::vector<TokenId> history(row.generated.begin(), row.generated.end());
        std::vector<TokenId> taken;
        for (std::uint32_t j = 0; j <= extent; ++j) {
            const TokenId token =
                host_columns_->draw(std::int32_t(j), *row.select, history, row.frontier + j,
                                    runtime::admitted(row.constraint, j));
            taken.push_back(token);
            if (j == extent || token != drafts[j]) { break; }
            history.push_back(token);
        }
        return taken;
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
        events_->attach_mailbox(&*mailbox_);
        bridge_.emplace(execution_.dev[0]->device, execution_.dev[1]->device);
    }

    void bind_logits(std::int32_t columns) {
        logits_         = Tensor(logits_mem_->p, DType::FP32,
                                 {std::int32_t(config_.padded_vocab_size), std::max(columns, 1)});
        written_logits_ = {logits_, Tensor{}};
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

    // Every rank's rows of the chunk's image among the T columns from `position`: one run, since an
    // image is one span of the prompt; none when the image has no row there.
    [[nodiscard]] std::optional<std::array<exec::ForwardImage, 2>>
    image_rows(const vision::Chunk* vision, std::int32_t position, std::int32_t T) const {
        if (vision == nullptr || !vision->item) { return std::nullopt; }
        const std::span<const std::int32_t> rows = vision->token_positions;
        const auto first = std::lower_bound(rows.begin(), rows.end(), position);
        const auto last  = std::lower_bound(first, rows.end(), position + T);
        const auto count = std::int32_t(last - first);
        if (count == 0) { return std::nullopt; }
        if (*(last - 1) - *first != count - 1) {
            throw std::logic_error("Glimmer image rows are not one run of the prompt");
        }
        const std::array<const Tensor*, 2> handoff{&vision->embeddings, &vision->peer_embeddings};
        std::array<exec::ForwardImage, 2> out{};
        for (int r = 0; r < tp_; ++r) {
            out[at(r)] = {*first - position,
                          handoff[at(r)]->slice(1, std::int32_t(first - rows.begin()), count)};
        }
        return out;
    }

    // Runs `tokens` at `position` on every rank, on lane `lane` (batch row 0's); the head writes
    // the last `logit_columns` columns. With a drafter the states of the last `fed` columns, or of
    // the last of its window, become its context. With `vision`, the rows of its image among the
    // tokens take the image's merged embeddings. `route_tokens` as exec::ForwardColumns.
    void run(std::uint32_t lane, std::span<const TokenId> tokens, std::uint32_t position,
             std::int32_t logit_columns, std::uint32_t fed, const vision::Chunk* vision = nullptr,
             std::uint32_t route_tokens = 0) {
        const auto T = static_cast<std::int32_t>(tokens.size());
        if (T == 0 || T > bounds_.max_tokens || logit_columns > max_logits_ ||
            position + tokens.size() > layout_.capacity) {
            throw std::logic_error("Glimmer forward call exceeds its planned extent");
        }
        const auto image = image_rows(vision, std::int32_t(position), T);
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
        std::array<exec::FeatureSink, 2> sinks;
        fed = drafter_ ? std::min({fed, std::uint32_t(T), dflash2_config_.sliding_window}) : 0U;
        if (fed > 0) {
            // The lane's pending features first: with one lane this call's replace them.
            catch_up(lane);
            for (int r = 0; r < tp_; ++r) {
                sinks[at(r)]          = *drafter_->sink(r, std::int32_t(fed));
                sinks[at(r)].first    = T - std::int32_t(fed);
                ranks[at(r)].features = &sinks[at(r)];
            }
        }
        for (int r = 0; image && r < tp_; ++r) { ranks[at(r)].image = &(*image)[at(r)]; }
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(logit_columns);
        {
            const ScopedCurrentDevice scope(execution_.dev[0]->device);
            forward.run(ids,
                        exec::ForwardColumns{.width          = T,
                                             .first_position = std::int32_t(position),
                                             .logit_columns  = logit_columns,
                                             .route_tokens   = route_tokens},
                        exec::ForwardLogits{&logits_});
        }
        synchronize();
        if (fed > 0) {
            const std::uint32_t first = position + std::uint32_t(T) - fed;
            drafter_->append(std::int32_t(lane), std::int32_t(first), std::int32_t(fed));
            context_.feed(lane, first, fed);
        }
    }

    // Eager: the lane's pending features (the last round's licensed columns, the ordinary steps'
    // since) become its context, ending at the last position it was fed.
    void catch_up(std::uint32_t lane) {
        const std::int32_t count = pending_[lane];
        if (count == 0) { return; }
        if (std::uint32_t(count) > context_.end(lane)) {
            throw std::logic_error("Glimmer pending drafter features beyond their frontier");
        }
        drafter_->catch_up(std::int32_t(lane), std::int32_t(context_.end(lane)), count);
        pending_[lane] = 0;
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
        drafter_ = std::make_unique<draft::DFlash2Drafter>(
            logical, ranks, tp_,
            exec::ForwardCollectives{&execution_, events_ ? &*events_ : nullptr},
            draft_width(layout_, logical), std::int32_t(lanes_), layout_.image_slots,
            layout_.head_screen);
        context_ = DrafterContext(dflash2_config_.sliding_window, lanes_, layout_.image_slots);
        pending_.assign(lanes_, 0);
        feeds_ = layout_.draft_backend == SpeculativeBackend::Auto || lanes_ > 1;
        if (!feeds_) { return; }
        const std::vector<std::int32_t> states(lanes_, kFed);
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            staging_[at(r)]     = std::make_unique<DeviceBuffer>(std::size_t(config_.hidden_size) *
                                                                 kFed * lanes_ * 2);
            fed_columns_[at(r)] = std::make_unique<DeviceBuffer>(std::size_t(lanes_) * 4);
            fed_states_[at(r)]  = std::make_unique<DeviceBuffer>(std::size_t(lanes_) * 4);
            fed_states_[at(r)]->copy_from_host(states.data(), states.size() * 4);
        }
    }

    // Startup, before the first request: one eager prompt block as wide as a prefill chunk with
    // the score path's logit columns, then the decode step (captured and replayed with CUDA Graphs,
    // eager otherwise), the steps of batch rows and the speculative rounds of every number of rows,
    // so the first request finds every kernel's code loaded and the graphs uploaded. With CUDA
    // Graphs the device memory this took on each rank is the graph preparation's observation.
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
            const std::uint32_t written = width + most_drafts() + 2U;
            for (std::uint32_t lane = 0; lane < lanes_; ++lane) {
                if (!map_lane(lane, std::min(layout_.capacity, written))) {
                    throw std::invalid_argument(
                        "Glimmer KV page pool is smaller than one prefill chunk per lane: raise "
                        "--kv-capacity");
                }
            }
        }
        bind(0);
        for (std::uint32_t lane = 0; drafter_ && lane < lanes_; ++lane) { context_.reset(lane); }
        run(0, block, 0, std::min<std::int32_t>(max_logits_, std::int32_t(width)), width);
        (void)choose(greedy, {}, width - 1U);
        (void)choose({.temperature = 1.0F}, {}, width - 1U);
        const std::array<TokenId, 1> next{0};
        (void)decode(0, next, width, greedy, {});
        // The steps of 2..lanes batch rows, captured like the decode step's (each row a lane of
        // its own at the same position), and the rounds of every number of rows.
        for (std::uint32_t rows = 2; rows <= lanes_; ++rows) { step_together(rows, width); }
        const std::uint32_t after = width + 1U;
        if (drafter_ && after + most_drafts() + 1U <= layout_.capacity) {
            for (std::uint32_t rows = 1; rows <= lanes_ && round_rows(rows); ++rows) {
                draft_together(rows, after, 0);
            }
            if (layout_.adaptive_drafts > 0) { // free columns: both blocks, every width
                for (const std::uint32_t drafts : speculative::kVerifyDrafts) {
                    draft_together(1, after, std::min(drafts, most_drafts()));
                }
            }
            if ((layout_.draft_backend == SpeculativeBackend::Auto ||
                 layout_.adaptive_drafts > 0) &&
                layout_.cuda_graph) {
                time_steps(after);
            }
        }
        for (std::uint32_t lane = 0; lane < lanes_; ++lane) {
            reset(lane);
            release(lane);
        }
        if (!layout_.cuda_graph) { return; }
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::size_t free_after = free_device_bytes();
            graph_observed_bytes_[at(r)] =
                free_before[at(r)] > free_after ? free_before[at(r)] - free_after : 0;
        }
    }

    // One ordinary step, or one round of drafts, of lanes 0..rows - 1 at one position (the
    // startup's warmup and timing).
    void step_together(std::uint32_t rows, std::uint32_t position) {
        const ResolvedSamplingParameters greedy;
        const std::array<TokenId, 1> token{0};
        if (rows == 1) {
            (void)decode(0, token, position, greedy, {});
            return;
        }
        std::vector<std::uint32_t> lanes(rows);
        std::iota(lanes.begin(), lanes.end(), 0U);
        (void)decode_rows(lanes, std::vector<TokenId>(rows, 0),
                          std::vector<std::uint32_t>(rows, position),
                          std::vector<const ResolvedSamplingParameters*>(rows, &greedy),
                          std::vector<std::span<const TokenId>>(rows));
    }

    void draft_together(std::uint32_t rows, std::uint32_t position, std::uint32_t extent) {
        const ResolvedSamplingParameters greedy;
        std::vector<RoundRow> round(rows);
        for (std::uint32_t lane = 0; lane < rows; ++lane) {
            round[lane] = {.lane = lane, .frontier = position, .extent = extent, .select = &greedy};
        }
        (void)speculate(round);
    }

    // The startup's timing of the decode steps of --spec auto or --adaptive-draft
    // (startup_costs()): for every number of rows of a round, at every context of the cost table
    // from `first` on that leaves room for the round (and whose pages the pool holds for every
    // row), and at the last position that does, five fed ordinary steps and five rounds, each
    // block's median of its last three. Every call runs at its position with nothing pending, so
    // the drafter materializes nothing; prepare() resets the state afterwards.
    void time_steps(std::uint32_t first) {
        using Clock       = std::chrono::steady_clock;
        const auto median = [&](const auto& call) {
            std::array<double, 3> ms{};
            for (std::size_t i = 0; i < 5; ++i) {
                std::fill(pending_.begin(), pending_.end(), 0);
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
        for (std::uint32_t rows = 1; rows <= lanes_ && round_rows(rows); ++rows) {
            const std::uint32_t K = speculative::round_drafts(layout_.draft_tokens, rows);
            // The drafts verified by the rounds of the cost table, whose time it is.
            const std::uint32_t timed = std::min(K, tuning::kCostDrafts);
            std::uint64_t reach       = layout_.capacity;
            if (layout_.pool_pages != 0) {
                for (std::uint32_t lane = 0; lane < lanes_; ++lane) { pool_.release(lane); }
                reach = std::min(reach, std::uint64_t(layout_.pool_pages / rows) *
                                            std::uint64_t(kKvStatePageTokens));
            }
            if (reach < std::uint64_t(first) + K + 1U) { return; }
            const auto last = std::uint32_t(reach - K - 1U);
            std::vector<std::uint32_t> positions;
            for (const tuning::CostKnot& knot : tuning::kCosts) {
                const std::uint32_t at = std::max(knot.context, first);
                if (at <= last && (positions.empty() || at > positions.back())) {
                    positions.push_back(at);
                }
            }
            if (positions.empty() || last > positions.back()) { positions.push_back(last); }
            for (const std::uint32_t at : positions) {
                for (std::uint32_t lane = 0; layout_.pool_pages != 0 && lane < rows; ++lane) {
                    if (!map_lane(lane, at + K + 1U)) {
                        throw std::logic_error("Glimmer execution: the timed steps miss pages");
                    }
                }
                StartupCost cost;
                cost.rows     = rows;
                cost.position = at;
                cost.step_ms  = median([&] { step_together(rows, at); });
                cost.round_ms = median([&] { draft_together(rows, at, timed); });
                startup_costs_.push_back(cost);
            }
        }
    }

    // The step's words of `kind`, one per row, in a step of B rows.
    enum class StepWord : std::uint8_t { Token, Position, Argmax, Column };

    [[nodiscard]] std::int32_t* step_words(std::size_t B, StepWord kind) const {
        return static_cast<std::int32_t*>(step_io_->data()) + std::size_t(kind) * B;
    }

    // One ordinary step of B rows, row b token tokens[b] at positions[b] on lane lanes[b], from its
    // captured graph (eagerly without CUDA Graphs): the words go to the pinned step words that the
    // step reads, and the rows' argmax comes back there; the states advance inside it. With feeds_
    // the rows' features join the lanes' pending ones, which are caught up first when they fill
    // their columns or end before the row's position.
    void step(std::span<const std::uint32_t> lanes, std::span<const TokenId> tokens,
              std::span<const std::uint32_t> positions) {
        const std::size_t B = lanes.size();
        for (std::size_t b = 0; b < B; ++b) {
            if (positions[b] + 1U > layout_.capacity) {
                throw std::logic_error("Glimmer decode exceeds its planned extent");
            }
            if (feeds_ && (pending_[lanes[b]] >= drafter_->pending_columns() ||
                           context_.end(lanes[b]) != positions[b])) {
                catch_up(lanes[b]);
            }
        }
        set_rows(lanes);
        auto& graph = step_graph_.at(B - 1U);
        if (layout_.cuda_graph && !graph.ready()) { capture_step(B, positions[0]); }
        // Every step ends synchronized, so none still reads the step's host words.
        for (std::size_t b = 0; b < B; ++b) {
            step_words(B, StepWord::Token)[b]    = tokens[b];
            step_words(B, StepWord::Position)[b] = static_cast<std::int32_t>(positions[b]);
            if (feeds_) {
                step_words(B, StepWord::Column)[b] =
                    std::int32_t(lanes[b]) * drafter_->pending_columns() + pending_[lanes[b]];
            }
        }
        {
            const ScopedCurrentDevice scope(execution_.dev[0]->device);
            if (!layout_.cuda_graph) {
                step_body(B, positions[0]);
            } else {
                if (tp_ == 2) { bridge_->gate_launch(stream(1), stream(0)); }
                graph.launch(stream(0));
                if (tp_ == 2) { bridge_->gate_peer_after_launch(stream(1), stream(0)); }
            }
        }
        synchronize();
        for (std::size_t b = 0; feeds_ && b < B; ++b) {
            ++pending_[lanes[b]];
            context_.feed(lanes[b], positions[b], 1);
        }
    }

    // The step of B rows with its capped logits and the argmax on rank 0, one graph over both
    // devices whose all-reduces go through the mailbox. Captured once per B, at its first use, and
    // replayed for every later step of every request: the state, the words and the workspace keep
    // their addresses (the arena is deterministic at B columns), and the global attention's
    // envelope is every position of the context. `position` only bounds the call; the graph reads
    // the positions from the step words.
    void capture_step(std::size_t B, std::uint32_t position) {
        transport();
        synchronize();
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        auto& definition = step_definition_.at(B - 1U);
        auto& graph      = step_graph_.at(B - 1U);
        const auto body  = [&] { step_body(B, position); };
        if (tp_ == 2) {
            definition.capture(stream(0), body, DecodeGraphPeerCapture{&*bridge_, stream(1)});
        } else {
            definition.capture(stream(0), body);
        }
        graph.instantiate(definition);
        graph.upload(stream(0));
        synchronize();
    }

    // The step's work (stream ordered, captured by capture_step): the forward of the B rows' tokens
    // at their positions over the lanes of KvState::rows() (`position`, the first row's, only
    // bounds the call), the logits of every row and their argmax. With feeds_ the forward writes
    // the rows' five states into the staging block, and the step copies them into the drafter's
    // pending features, every lane's columns in one row, at the columns of the step words.
    void step_body(std::size_t B, std::uint32_t position) {
        // The words come from the pinned step words and the argmax goes back to them, as copies
        // inside the graph (no host copies around a replay).
        const auto rows         = std::int32_t(B);
        const std::size_t bytes = B * sizeof(std::int32_t);
        const auto H            = std::int32_t(config_.hidden_size);
        const auto upload       = [&](const DeviceBuffer& to, StepWord kind, int r) {
            CUDA_CHECK(cudaMemcpyAsync(to.p, step_words(B, kind), bytes, cudaMemcpyHostToDevice,
                                             stream(r)));
        };
        std::array<Tensor, 2> ids, position_tensors;
        std::array<exec::FeatureSink, 2> sinks;
        auto ranks = forward_ranks(rows, ids, position_tensors);
        for (int r = 0; r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            upload(*ids_[at(r)], StepWord::Token, r);
            upload(*positions_[at(r)], StepWord::Position, r);
            if (!feeds_) { continue; }
            upload(*fed_columns_[at(r)], StepWord::Column, r);
            sinks[at(r)]          = {drafter_->sink(r, 1)->layers,
                                     Tensor(staging_[at(r)]->p, DType::BF16, {H * kFed, rows})};
            ranks[at(r)].features = &sinks[at(r)];
        }
        exec::Forward<WorkspaceArena> forward(
            config_, ranks, tp_, {&execution_, events_ ? &*events_ : nullptr}, bounds_);
        bind_logits(rows);
        forward.run(ids,
                    exec::ForwardColumns{rows, B == 1 ? std::int32_t(position) : 0, rows, rows, 1,
                                         layout_.capacity},
                    exec::ForwardLogits{&logits_});
        argmax(logits_);
        CUDA_CHECK(cudaMemcpyAsync(step_words(B, StepWord::Argmax), argmax_mem_->p, bytes,
                                   cudaMemcpyDeviceToHost, stream(0)));
        for (int r = 0; feeds_ && r < tp_; ++r) {
            const ScopedCurrentDevice scope(execution_.dev[at(r)]->device);
            const Tensor source(staging_[at(r)]->p, DType::BF16, {H, kFed, rows});
            const Tensor pending = drafter_->pending(r);
            Tensor destination(pending.data, DType::BF16,
                               {H, kFed, pending.ne[1] * std::int32_t(lanes_)});
            ops::scatter_bf16_batch(source, Tensor(fed_columns_[at(r)]->p, DType::I32, {rows}),
                                    Tensor(fed_states_[at(r)]->p, DType::I32, {rows}), destination,
                                    stream(r));
        }
    }

    // The argmax of each column of `logits` (rank 0) over the vocabulary into argmax_mem_.
    void argmax(const Tensor& logits) {
        Tensor out(argmax_mem_->p, DType::I32, {logits.ne[1]});
        Tensor partials(argmax_partials_->p, DType::U8,
                        {static_cast<std::int32_t>(argmax_partials_->bytes)});
        ops::glimmer_argmax_f32(logits, std::int32_t(config_.vocab_size), partials, out, stream(0));
    }

    // The argmax of the last logit column over the vocabulary, and the column on the Host.
    [[nodiscard]] TokenId argmax_of_last() {
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        argmax(logits_.slice(1, logits_.ne[1] - 1, 1));
        CUDA_CHECK(cudaStreamSynchronize(stream(0)));
        TokenId id = 0;
        CUDA_CHECK(cudaMemcpy(&id, argmax_mem_->p, 4, cudaMemcpyDeviceToHost));
        return id;
    }

    [[nodiscard]] std::vector<float> logits_of_last() const {
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        std::vector<float> host(config_.vocab_size);
        const std::size_t column = std::size_t(logits_.ne[1] - 1) * config_.padded_vocab_size;
        CUDA_CHECK(cudaMemcpy(host.data(), static_cast<const float*>(logits_mem_->p) + column,
                              host.size() * 4, cudaMemcpyDeviceToHost));
        return host;
    }

    // The token of the last logit column: the argmax of the capped logits over the vocabulary for
    // a greedy row without penalties when `constraint` admits it, otherwise the Host sampler's.
    // `replayed`: the captured step already wrote the argmax.
    [[nodiscard]] TokenId choose(const ResolvedSamplingParameters& sampling,
                                 std::span<const TokenId> generated, std::uint32_t position,
                                 bool replayed                      = false,
                                 runtime::RowConstraint* constraint = nullptr) {
        const ScopedCurrentDevice scope(execution_.dev[0]->device);
        if (replayed) { bind_logits(1); }
        if (constraint != nullptr) { constraint->fill({}, config_.vocab_size); }
        if (!host_choice(sampling)) {
            const TokenId id = replayed ? *step_words(1, StepWord::Argmax) : argmax_of_last();
            if (constraint == nullptr || constraint->admit({&id, 1})) { return id; }
        }
        host_columns_->bind(logits_.slice(1, logits_.ne[1] - 1, 1));
        return host_columns_->draw(0, sampling, generated, position,
                                   runtime::admitted(constraint, 0));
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
    std::optional<ops::PeerLanes> peer_lanes_;
    std::optional<ops::PeerMailbox> mailbox_;
    std::optional<DecodeGraphPeerBridge> bridge_;
    // The ordinary step of B batch rows (index B - 1).
    std::array<DecodeGraphDefinition, kMaximumEngineConcurrency> step_definition_;
    std::array<DecodeGraphExecutable, kMaximumEngineConcurrency> step_graph_;
    // Lanes, and at more than one the batch rows' lanes last written to the device.
    std::uint32_t lanes_ = 1;
    std::vector<std::int32_t> rows_host_;
    PagePool pool_; // with a pool (SequenceLayout::pool_pages)
    std::int32_t max_logits_ = 1;
    std::array<std::size_t, 2> graph_observed_bytes_{};
    std::array<KvStateLayout, 2> state_layout_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> backing_, ids_, positions_;
    // image_slots images (image_bytes()), and where each lane's rings are in backing_.
    std::array<std::unique_ptr<DeviceBuffer>, 2> images_;
    std::array<std::vector<std::vector<ByteRange>>, 2> rings_;
    std::array<std::unique_ptr<KvState>, 2> state_;
    std::array<std::unique_ptr<DeviceBuffer>, 2> workspace_;
    std::array<std::unique_ptr<WorkspaceArena>, 2> work_;
    std::optional<exec::VisionEncoder> encoder_; // on rank layout_.vision_rank
    std::size_t handoff_peak_bytes_ = 0;         // of the images' merged embeddings
    // Rank 0's capped FP32 logits [Vp, columns] of the last call, and the rows' argmax. After a
    // round logits_mem_ holds rank 0's rows of its columns, peer_logits_mem_ rank 1's.
    std::unique_ptr<DeviceBuffer> logits_mem_, argmax_mem_, argmax_partials_, peer_logits_mem_;
    // The Host sampler over columns of those logits.
    std::unique_ptr<lanes::LogitColumns> host_columns_;
    // The step words of a step of B rows, B of each StepWord: token and position (read by the
    // step), argmax (written by it) and, with feeds_, the pending column of the drafter the row
    // joins.
    static constexpr std::size_t kStepWords = 4;
    std::unique_ptr<PinnedHostBuffer> step_io_;
    Tensor logits_;
    // The logits of the last call, a round's too, by rank (snapshot()/observation()).
    std::array<Tensor, 2> written_logits_;
    // The drafter (--spec dflash2 or auto with the artifact's component), the context it holds of
    // every lane (the pending features included), and the rounds of B rows (index B - 1).
    draft::DFlash2Config dflash2_config_;
    std::array<std::unique_ptr<draft::DFlash2Parameters>, 2> dflash2_parameters_;
    std::unique_ptr<draft::DFlash2Drafter> drafter_;
    std::array<std::unique_ptr<speculative::VerifyRound>, speculative::kMaxRows> rounds_;
    // With --adaptive-draft, in place of the round of one row: the drafter's blocks of
    // --draft-tokens and of --adaptive-draft, and the rounds that verify kVerifyDrafts of one.
    std::array<std::unique_ptr<speculative::DraftRound>, 2> draft_rounds_;
    std::array<std::unique_ptr<speculative::VerifyRound>, speculative::kVerifyDrafts.size()>
        given_rounds_;
    DrafterContext context_;
    const speculative::DraftDraw draft_draw_ = speculative::draft_draw_from_environment();
    // Per lane, the last positions fed that are pending features, not context yet.
    std::vector<std::int32_t> pending_;
    // The ordinary steps feed the drafter (feeds_: --spec auto, or several lanes). Per rank the
    // rows' states (staging_, BF16 [5 H, rows], the forward's sink) join the lanes' pending
    // features at the columns in fed_columns_ (I32 [rows]), all kFed states of each (fed_states_).
    static constexpr std::int32_t kFed = std::int32_t(draft::kFeatures);
    bool feeds_                        = false;
    std::array<std::unique_ptr<DeviceBuffer>, 2> staging_, fed_columns_, fed_states_;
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
    layout.kv_cache        = options.kv_cache;
    LayoutBuilder builder;
    const KvStateLayout state = plan_kv_state(builder, config, options.max_context,
                                              options.max_concurrency, 0, layout.kv_cache);
    layout.page_group_bytes   = global_page_bytes(config, layout.kv_cache);
    std::array<exec::ForwardRank<WorkspaceArena>, 2> ranks{};
    const std::array<const exec::Parameters*, 2> rank_parameters{&parameters, peer_parameters};
    for (int r = 0; r < tp; ++r) {
        ranks[at(r)].config     = &config;
        ranks[at(r)].parameters = rank_parameters[at(r)];
        ranks[at(r)].device     = r;
    }
    // --spec dflash2 or auto on an artifact with the drafter: rounds of K + 1 columns per row with
    // their logits.
    const auto& dflash2 = parameters.model.weights().dflash2;
    const bool drafted  = (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                          options.speculative.backend == SpeculativeBackend::Auto) &&
                         dflash2 && options.speculative.draft_tokens > 0;
    const std::uint32_t K =
        drafted ? std::max(options.speculative.draft_tokens, options.speculative.adaptive_drafts)
                : 0U;
    const auto lanes      = std::max<std::uint32_t>(options.max_concurrency, 1);
    layout.round_columns  = speculative::round_columns(K, lanes);
    layout.forward_tokens = std::max(options.prefill_chunk, layout.round_columns);
    layout.logit_columns  = std::max(std::min<std::uint32_t>(kScoreColumns, options.prefill_chunk),
                                     layout.round_columns);
    const exec::ForwardBounds bounds{.max_tokens = std::int32_t(layout.forward_tokens),
                                     .max_logit_columns =
                                         std::int32_t(std::max(layout.logit_columns, lanes)),
                                     .max_rows        = std::int32_t(lanes),
                                     .max_row_columns = std::int32_t(layout.round_columns),
                                     .max_context     = options.max_context,
                                     .kv_storage      = layout.kv_cache};
    layout.workspace_bytes = exec::forward_workspace_bytes(logical, ranks, tp, bounds);
    if (options.enable_vision) {
        // One image of up to the frontend's item ceiling in the handoff; the encoding rank encodes
        // over the forward's part of its workspace, which no forward uses meanwhile.
        const auto& tower = parameters.model.config().vision;
        if (!tower) { throw std::logic_error("Glimmer Vision layout without the image tower"); }
        const int encoder          = models::vision_rank(options);
        layout.vision_rank         = encoder;
        layout.vision[at(encoder)] = exec::plan_vision_workspace(
            *tower,
            std::min({options.max_context, kDefaultMaxVisionTokens,
                      options.max_vision_tokens.value_or(kDefaultMaxVisionTokens)}),
            layout.workspace_bytes);
        if (tp == 2) {
            layout.vision[at(1 - encoder)] =
                vision::plan_receiver_workspace(*layout.vision[at(encoder)]);
        }
        layout.vision_prompt_tokens =
            std::min(options.max_context,
                     options.max_prompt_vision_tokens.value_or(kDefaultMaxPromptVisionTokens));
    }
    const std::size_t Vp = logical.padded_vocab_size;
    const std::size_t io = std::size_t(std::max(options.prefill_chunk, lanes)) * 8 +
                           Vp * std::size_t(bounds.max_logit_columns) * 4 + lanes * 4;
    // The global K/V planes are the curve's page groups: the fixed bytes leave them out.
    const std::size_t global_kv = layout.page_group_bytes * state.pages * state.lanes;
    layout.context_cache        = options.context_cache.enabled;
    layout.cuda_graph           = options.use_cuda_graph;
    // At least one prefill chunk, as --kv-lease-window says, and a step more than the pages an
    // answer that cannot grow ends in (ProgramImpl::extend_lane); 0 stays the whole output.
    layout.kv_lease_window = options.kv_lease_window_tokens == 0
                                 ? 0
                                 : std::max({options.kv_lease_window_tokens, options.prefill_chunk,
                                             K + 1U + layout.page_tokens});
    if (layout.context_cache && options.context_cache.max_shared_prefixes.value_or(0U) != 0) {
        layout.shared_prefix_tokens = kSharedPrefixTokens;
    }
    layout.image_bytes = layout.context_cache ? image_bytes(state, layout) : 0;
    // At more than one lane, beside the decode step's graph, one per number of rows of a step and
    // of a round (a few MiB each).
    std::uint32_t graphs = state.lanes;
    for (std::uint32_t rows = 2; rows <= lanes && speculative::round_drafts(K, rows) > 0; ++rows) {
        ++graphs;
    }
    layout.graph_allowance_bytes =
        !layout.cuda_graph ? 0
        : state.lanes > 1  ? 2 * kGraphAllowanceBytes + kRowsGraphAllowanceBytes * graphs
                           : kGraphAllowanceBytes;
    if (drafted) {
        layout.draft_tokens    = options.speculative.draft_tokens;
        layout.adaptive_drafts = options.speculative.adaptive_drafts;
        layout.draft_backend   = options.speculative.backend;
        if (layout.adaptive_drafts > 0 && layout.cuda_graph) { // two blocks, a graph per width
            layout.graph_allowance_bytes +=
                kRowsGraphAllowanceBytes * (speculative::kVerifyDrafts.size() + 1U);
        }
        const auto drafter_bytes = [&](bool head_screen) {
            return draft::DFlash2Drafter::planned_bytes(
                dflash2->config, draft::shard_dflash2_config(dflash2->config, tp),
                parameters.text.head_rows, draft_width(layout, dflash2->config),
                std::int32_t(lanes), head_screen);
        };
        layout.draft_bytes       = drafter_bytes(false) + kRoundAllowanceBytes;
        layout.head_screen_bytes = drafter_bytes(true) - drafter_bytes(false);
        if (layout.context_cache) {
            layout.image_bytes += draft::DFlash2Drafter::image_bytes(
                draft::shard_dflash2_config(dflash2->config, tp));
        }
    }
    std::size_t workspace = 0;
    for (int r = 0; r < tp; ++r) {
        workspace = std::max(workspace, layout.rank_workspace_bytes(r));
    }
    layout.fixed_bytes = state.bytes - std::min(state.bytes, global_kv) + workspace + io +
                         layout.graph_allowance_bytes + layout.draft_bytes;
    return layout;
}

std::unique_ptr<ProgramExecution> make_program_execution(const exec::Parameters& parameters,
                                                         const exec::Parameters* peer_parameters,
                                                         const SequenceLayout& layout,
                                                         ExecutionContext& execution) {
    return std::make_unique<ForwardExecution>(parameters, peer_parameters, layout, execution);
}

} // namespace ninfer::models::glimmer::detail
