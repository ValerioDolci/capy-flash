#include "models/mistral5/execution/vision.h"
#include "models/mistral5/execution/forward.h"
#include "models/mistral5/execution/forward/mtp.h"
#include "ninfer/ops/m5_head_screen.h"
#include "models/mistral5/execution/tp.h"
#include "models/mistral5/program/planning/graph_profiles.h"
#include "models/mistral5/program/internal.h"
#include "models/mistral5/program/planning/startup.h"
#include "core/checked.h"
#include "core/device.h"
#include "core/tp2/device_tuning.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include <algorithm>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5::detail {

// The merged image tokens one prefill chunk holds (WorkspacePlan::handoff_tokens).
constexpr std::uint32_t kM5ChunkImageTokens = 8192;

namespace {

using execution::dimension;

constexpr std::size_t kMiB        = 1024ULL * 1024ULL;
constexpr std::size_t kArenaAlign = 256ULL;
// The staging region that stays reserved beside elastic indexer keys, unless --kv-ram-region-tokens
// sets it: Qwen4Exp's default.
constexpr std::uint32_t kElasticStagingRegionTokens = 262144;
// Device memory a Program's startup takes beyond its reservation, per device: the modules of the
// kernels its warmup launches first, the tp 2 exchange buffers, the peak of the CUDA Graph
// instantiation (a margin measured on two RTX 5070 Ti).
constexpr std::size_t kStartupMarginBytes = 24 * kMiB;

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error(label);
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return kv_pages_for_tokens(capacity);
}

template <class ProfileAllowance>
std::size_t graph_topology_allowance(const std::vector<GraphExecutionProfile>& profiles,
                                     ProfileAllowance&& profile_allowance, const char* label) {
    std::vector<std::pair<std::uint32_t, std::size_t>> classes;
    for (const GraphExecutionProfile profile : profiles) {
        const std::size_t allowance = profile_allowance(profile);
        const auto existing = std::find_if(classes.begin(), classes.end(), [&](const auto& entry) {
            return entry.first == profile.topology_class;
        });
        if (existing == classes.end()) {
            classes.emplace_back(profile.topology_class, allowance);
        } else {
            existing->second = std::max(existing->second, allowance);
        }
    }

    std::size_t total = 0;
    for (const auto& [topology_class, allowance] : classes) {
        (void)topology_class;
        total = checked_add(total, allowance, label);
    }
    return total;
}

TensorLayout add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

void reserve_scratch(WorkspaceLayoutBuilder& layout, std::size_t bytes) {
    if (bytes == 0) { return; }
    auto scope = layout.scope();
    (void)layout.alloc_bytes(bytes);
}

// The vocabulary the sampler draws from: every row of the output head.
std::int32_t sampled_vocabulary(const execution::ProgramParameters& parameters) {
    return dimension(parameters.model.config().text.vocab_size);
}

// Rank `rank_index`'s persistent layout; both ranks of tp 2 hold the same one. The DSA pools are
// replicated (planned from the logical config); the GDP state of the
// StateImages and the replay records are the rank's half of the GDP heads.
PersistentLayout persistent_layout(const SequencePlanImpl& plan, int rank_index) {
    (void)rank_index;
    const auto& parameters = *plan.inputs.parameters;
    const auto& config     = parameters.model.config().text;
    // One rank's GDP heads; the whole config at tp 1. The round state keeps the complete
    // vocabulary: rank 0 gathers the complete logits and samples there. Rank 1's round state has
    // the same layout, so its logits frames are allocated but unused.
    const TextConfig rank = execution::shard_text_config(config, plan.inputs.tp);

    if (!plan.inputs.context_cache.device_state_slots) {
        throw std::logic_error("Mistral 5 context cache options are not normalized");
    }
    const std::int32_t state_image_slots =
        checked_i32(static_cast<std::uint64_t>(plan.inputs.max_concurrency) +
                        *plan.inputs.context_cache.device_state_slots,
                    "Mistral 5 StateImage slot count exceeds int32");
    // With lent prompt workspace only the base chunk: a wider chunk keeps its x_final in the lent
    // arena and its last column here.
    const auto effective_prefill_chunk = static_cast<std::int32_t>(
        std::min(plan.base_chunk > 0 ? plan.base_chunk : plan.prefill_chunk, plan.inputs.capacity));
    const std::uint32_t physical_pages = plan.main_page_groups;
    const bool mtp                     = plan.inputs.speculative_backend == SpeculativeBackend::Mtp;
    // Each lane's MTP pool also holds the drafts of a round past its main frontier.
    const std::uint64_t mtp_extra_pages =
        mtp ? static_cast<std::uint64_t>(plan.inputs.max_concurrency) *
                  ((static_cast<std::uint64_t>(plan.inputs.draft_window - 1U) + kPagedKVPageSize -
                    1U) /
                   static_cast<std::uint32_t>(kPagedKVPageSize))
            : 0ULL;
    const std::uint32_t mtp_physical_pages = static_cast<std::uint32_t>(
        checked_i32(static_cast<std::uint64_t>(physical_pages) + mtp_extra_pages,
                    "MTP Paged KV physical pages exceed int32"));
    LayoutBuilder builder;
    PersistentLayout out;
    // The hidden a column carries (continuation, StateImage, round): x_final BF16 [H], the output
    // head's input and the MTP layer's h.
    const std::int32_t carried_hidden = dimension(config.hidden_size);
    DecoderStateSpec decoder_spec     = mistral5::decoder_state_spec(
        config, plan.inputs.capacity, static_cast<std::int32_t>(plan.inputs.max_concurrency), mtp);
    decoder_spec.text_physical_page_groups = physical_pages;
    decoder_spec.mtp_physical_page_groups  = mtp ? mtp_physical_pages : 0U;
    if (plan.inputs.kv_ram_active) {
        decoder_spec.kv_ram_active  = true;
        decoder_spec.staging_window = static_cast<std::int32_t>(plan.inputs.draft_window + 1U);
        decoder_spec.staging_cache_blocks  = plan.inputs.kv_ram_cache_blocks;
        decoder_spec.staging_region_tokens = plan.inputs.kv_ram_region_tokens;
    }
    // The indexer keys share their memory with the offload backend's expert slots
    // (storage/elastic_index.h). The staging pages past the fixed region do too, so by default
    // that region is not the whole context.
    LayoutBuilder index;
    const bool elastic_index = plan.inputs.kv_ram_active && !plan.inputs.causal_scoring &&
                               plan.inputs.experts.backend == RoutedExpertBackend::Offload &&
                               plan.inputs.experts.slots_per_layer == 0;
    if (elastic_index && decoder_spec.staging_region_tokens == 0) {
        decoder_spec.staging_region_tokens = kElasticStagingRegionTokens;
    }
    out.decoder =
        mistral5::plan_decoder_state(builder, decoder_spec, elastic_index ? &index : nullptr);
    if (elastic_index) { out.index_bytes = index.finish(kArenaAlign, "indexer key layout"); }
    const mistral5::StateImageSpec state_image_spec{
        .linear = mistral5::gdp_state_spec(rank, state_image_slots),
        .hidden = carried_hidden,
    };
    out.state_images = mistral5::plan_state_image_device_pool(builder, state_image_spec);
    if (plan.inputs.speculative_backend != SpeculativeBackend::None) {
        // One record row per lane over the verified window.
        out.replay_records = plan_gdn_replay_records(
            builder, mistral5::gdp_replay_record_spec(
                         rank, static_cast<std::int32_t>(plan.inputs.max_concurrency),
                         static_cast<std::int32_t>(plan.inputs.draft_window + 1U)));
    }

    out.round = mistral5::begin_round_state_layout(
        builder, mistral5::RoundStateSpec{.hidden         = carried_hidden,
                                          .output_rows    = dimension(config.vocab_size),
                                          .batch_capacity = plan.inputs.max_concurrency,
                                          .draft_window   = plan.inputs.draft_window,
                                          .backend        = plan.inputs.speculative_backend,
                                          .causal_scoring = plan.inputs.causal_scoring});
    out.prefill_hidden = add_tensor(builder, DType::BF16, {carried_hidden, effective_prefill_chunk},
                                    "step prefill hidden");
    if (plan.inputs.causal_scoring) {
        out.score_hidden = add_tensor(builder, DType::BF16,
                                      {carried_hidden, static_cast<std::int32_t>(kCausalScoreTile)},
                                      "causal score hidden staging");
    }
    mistral5::complete_round_state_layout(builder, out.round);
    if (!plan.inputs.causal_scoring) {
        const std::int32_t vocabulary = sampled_vocabulary(parameters);
        out.token_counts =
            add_tensor(builder, DType::I32,
                       {vocabulary, static_cast<std::int32_t>(plan.inputs.max_concurrency)},
                       "sampling token counts");
        const auto config_words = static_cast<std::int32_t>(
            (sizeof(ops::SamplingConfig) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t));
        out.sampling_config =
            add_tensor(builder, DType::I32,
                       {config_words, static_cast<std::int32_t>(plan.inputs.max_concurrency)},
                       "sampling config");
        if (rank_index == 0) {
            // Structured output: one token-mask slot per lane, on the sampling rank only. MTP
            // verifies K+1 columns; ordinary rounds read one.
            const auto positions =
                static_cast<std::int32_t>(mtp ? plan.inputs.draft_window + 1U : 1U);
            out.grammar_masks =
                add_tensor(builder, DType::I32,
                           {dimension((static_cast<std::uint64_t>(vocabulary) + 31U) / 32U),
                            positions, static_cast<std::int32_t>(plan.inputs.max_concurrency)},
                           "structured output token masks");
            if (plan.inputs.script_mask) {
                out.script_mask =
                    add_tensor(builder, DType::I32,
                               {dimension((static_cast<std::uint64_t>(vocabulary) + 31U) / 32U)},
                               "script token mask");
            }
        }
    }
    out.bytes            = builder.finish(kArenaAlign, "persistent layout");
    out.kv_payload_bytes = out.decoder.kv_payload_bytes();
    return out;
}

// The tensor-parallel checks of validate_target_options().
void validate_tensor_parallel_options(const execution::ProgramParameters& parameters,
                                      const execution::ProgramParameters* peer_parameters,
                                      const EngineOptions& options) {
    if (options.tp != 1 && options.tp != execution::kTensorParallelWidth) {
        throw std::invalid_argument("Mistral 5 tensor-parallel width must be 1 or 2");
    }
    if (options.tp != 1) {
        if (parameters.model.device_count() != options.tp || parameters.device != 0 ||
            peer_parameters == nullptr || &peer_parameters->model != &parameters.model ||
            peer_parameters->device != 1) {
            throw std::invalid_argument("tensor-parallel planning requires rank 0 and rank 1 "
                                        "Parameters of one two-device Model");
        }
        // Rejects extents the width does not divide.
        (void)execution::shard_text_config(parameters.model.config().text, options.tp);
    }
}

// The Text forward (execution::Forward) at one device or at tp 2, replayed in planning mode
// (identical allocations) over both ranks' Parameters and shard geometry: prefill chunks, ordinary
// decode rounds, causal-score tiles and, under MTP, the target verification of a round, the MTP
// layer's alignment, drafts and proposals, the prompt's MTP KV and the prefix-reuse bridge. Each
// rank has two arenas, one per stream (M: the rank's stream, R: the routed stream); every phase is
// planned twice, with the routed stream (M and R arenas) and in the serial order on M alone, and
// the M arena takes the larger of the two. Both ranks allocate the larger rank's figures.
WorkspacePlan build_workspace_plan(const SequencePlanImpl& plan) {
    const auto& parameters = *plan.inputs.parameters;
    const auto& config     = parameters.model.config().text;
    const bool tp2         = plan.inputs.tp == execution::kTensorParallelWidth;
    if (tp2 && plan.inputs.peer_parameters == nullptr) {
        throw std::logic_error("Mistral 5 tp 2 workspace plan has no rank 1 Parameters");
    }
    const TextConfig shard        = execution::shard_text_config(config, plan.inputs.tp);
    const int ranks               = tp2 ? 2 : 1;
    const std::uint32_t chunk_u32 = std::min(plan.prefill_chunk, plan.inputs.capacity);
    if (chunk_u32 == 0 ||
        chunk_u32 > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("sequence workspace dimensions are invalid");
    }
    const auto chunk           = static_cast<std::int32_t>(chunk_u32);
    const auto H               = dimension(config.hidden_size);
    const auto vocab           = dimension(config.vocab_size);
    const auto rank_parameters = [&](int rank) -> const execution::ProgramParameters& {
        return rank == 0 ? parameters : *plan.inputs.peer_parameters;
    };

    // The arenas of one phase: each rank's M and R arenas, or M alone (`serial`).
    struct Layouts {
        std::array<WorkspaceLayoutBuilder, 2> main, routed;
        bool serial = false;
    };

    // `rows` x `tokens` on every rank's M arena.
    const auto matrix = [&](Layouts& layout, DType dtype, std::int32_t rows, std::int32_t tokens) {
        for (int r = 0; r < ranks; ++r) {
            (void)layout.main[static_cast<std::size_t>(r)].alloc(dtype, {rows, tokens});
        }
    };
    // One scope per rank's M arena around a sub-phase.
    const auto scoped = [&](Layouts& layout, auto&& body) {
        std::array<std::optional<WorkspaceLayoutBuilder::Scope>, 2> scope;
        for (int r = 0; r < ranks; ++r) {
            scope[static_cast<std::size_t>(r)].emplace(
                layout.main[static_cast<std::size_t>(r)].scope());
        }
        body();
    };
    const auto linear_scratch = [&](WorkspaceLayoutBuilder& layout,
                                    const execution::LinearParameters& p, int first, int last) {
        reserve_scratch(layout, ops::linear_workspace_capacity_bytes(
                                    p.weight.qtype, p.weight.n, p.weight.k, p.policy, first, last));
    };
    // One forward over W columns of B lanes (prefill: W = chunk, B = 1) on every rank.
    const auto make = [&](Layouts& layout, bool prefill, std::int32_t width, std::int32_t batch,
                          std::int32_t first, std::int32_t last) {
        execution::ForwardColumns columns;
        columns.width       = width;
        columns.batch       = batch;
        columns.max_visible = plan.inputs.capacity;
        columns.prefill     = prefill;
        std::array<execution::ForwardRank<WorkspaceLayoutBuilder>, 2> rank_operands;
        for (int r = 0; r < ranks; ++r) {
            const auto i        = static_cast<std::size_t>(r);
            auto& operands      = rank_operands[i];
            operands.config     = &shard;
            operands.parameters = &rank_parameters(r);
            operands.work       = &layout.main[i];
            if (!layout.serial) {
                operands.routed_work = &layout.routed[i];
                operands.routed      = execution::RoutedStream{};
            }
            operands.columns = columns;
        }
        return execution::Forward<WorkspaceLayoutBuilder>(config, rank_operands, ranks, {}, first,
                                                          last);
    };
    const auto forward = [&](Layouts& layout, bool prefill, std::int32_t width, std::int32_t batch,
                             std::int32_t first, std::int32_t last) {
        auto f = make(layout, prefill, width, batch, first, last);
        std::array<Tensor, 2> none{};
        std::array<Tensor, 2> out{};
        f.run(none, out);
    };
    // The MTP layer (execution/forward/mtp.h) over W columns of B lanes: the shifted ids, the
    // target's x_final and the layer's output x' (the output head's input); `append_only`: the
    // prompt columns that only append their MTP K/V and indexer keys.
    const auto mtp = [&](Layouts& layout, bool prefill, std::int32_t width, std::int32_t batch,
                         bool append_only, std::int32_t first = 0) {
        const std::int32_t lo = first > 0 ? first : width * batch;
        std::array<execution::MtpForward<WorkspaceLayoutBuilder>::Rank, 2> rank_operands;
        for (int r = 0; r < ranks; ++r) {
            auto& operands               = rank_operands[static_cast<std::size_t>(r)];
            operands.config              = &shard;
            operands.parameters          = &rank_parameters(r);
            operands.work                = &layout.main[static_cast<std::size_t>(r)];
            operands.columns.width       = width;
            operands.columns.batch       = batch;
            operands.columns.max_visible = plan.inputs.capacity;
            operands.columns.prefill     = prefill;
        }
        execution::MtpForward<WorkspaceLayoutBuilder> f(config, rank_operands, ranks, {}, lo,
                                                        width * batch);
        f.plan(append_only);
    };
    // The output head over `columns` x_final columns (TextContext::head_logits): the complete FP32
    // logits [V, columns] on rank 0, kept for the sampling that follows; at tp 2 each rank's
    // vocabulary rows into its FP32 half [n_r, columns], rank 0 also a staging of rank 1's half for
    // the gather. With the head's screen (TextContext::verify_logits), its workspace beside them.
    // The BF16 Linear's scratch covers the causal-score tiles' BF16 head.
    const auto logits = [&](Layouts& layout, std::int32_t first, std::int32_t last) {
        const auto screen = [&](WorkspaceLayoutBuilder& own, const Weight& weight) {
            if (!plan.inputs.head_screen) { return; }
            (void)own.alloc_bytes(ops::head_screen_workspace_bytes(
                dimension(weight.n), dimension(weight.k),
                std::min<std::int32_t>(last, ops::kHeadScreenColumns)));
        };
        (void)layout.main[0].alloc(DType::FP32, {vocab, last});
        if (!tp2) {
            {
                auto call = layout.main[0].scope();
                screen(layout.main[0], parameters.text.output_head.weight);
            }
            linear_scratch(layout.main[0], parameters.text.output_head, first, last);
            return;
        }
        for (int r = 0; r < ranks; ++r) {
            auto& own                               = layout.main[static_cast<std::size_t>(r)];
            const execution::LinearParameters& head = rank_parameters(r).text.output_head;
            const execution::LinearParameters& peer = rank_parameters(1 - r).text.output_head;
            auto call                               = own.scope();
            (void)own.alloc(DType::FP32, {dimension(head.weight.n), last});
            if (r == 0) { (void)own.alloc(DType::FP32, {dimension(peer.weight.n), last}); }
            {
                auto scan = own.scope();
                screen(own, head.weight);
            }
            linear_scratch(own, head, first, last);
        }
    };
    const auto head = [&](Layouts& layout, std::int32_t columns) {
        logits(layout, columns, columns);
    };
    // Plans `body` in both stream forms; `slot` takes the larger M arena peak of either form,
    // routed_capacity the R arena peak.
    WorkspacePlan out;
    const auto phase = [&](std::size_t& slot, auto&& body) {
        for (const bool serial : {false, true}) {
            Layouts layout;
            layout.serial = serial;
            body(layout);
            for (int r = 0; r < ranks; ++r) {
                const auto i = static_cast<std::size_t>(r);
                slot         = std::max(slot, layout.main[i].peak_bytes(1));
                if (!serial) {
                    out.routed_capacity =
                        std::max(out.routed_capacity, layout.routed[i].peak_bytes(1));
                }
            }
        }
    };
    const bool mtp_enabled = plan.inputs.speculative_backend == SpeculativeBackend::Mtp;
    const auto drafts      = static_cast<std::int32_t>(plan.inputs.draft_window);
    const auto verify      = drafts + 1;
    if (mtp_enabled && (!parameters.mtp || (tp2 && !plan.inputs.peer_parameters->mtp))) {
        throw std::logic_error("Mistral 5 MTP workspace plan has no MTP Parameters");
    }

    phase(out.text_prefill, [&](Layouts& text_prefill) {
        matrix(text_prefill, DType::I32, 1, chunk); // ids
        matrix(text_prefill, DType::I32, 1, chunk); // positions
        if (plan.inputs.features.vision) {
            matrix(text_prefill, DType::I32, 1, chunk); // image columns
        }
        forward(text_prefill, true, chunk, 1, 1, chunk);
        if (plan.inputs.causal_scoring) { return; }
        scoped(text_prefill, [&] {
            head(text_prefill, 1);
            reserve_scratch(text_prefill.main[0],
                            ops::sampling_workspace_capacity_bytes(vocab, 1, 1));
        });
        if (!mtp_enabled) { return; }
        // MTP prompt KV: append-only columns, then the last column's layer, its proposal and the
        // autoregressive drafts.
        matrix(text_prefill, DType::I32, 1, chunk); // shifted ids
        scoped(text_prefill, [&] {
            if (plan.inputs.features.vision) {
                matrix(text_prefill, DType::I32, 1, chunk); // MTP image columns
            }
            matrix(text_prefill, DType::BF16, H, chunk);
            mtp(text_prefill, true, chunk, 1, true, 1);
        });
        scoped(text_prefill, [&] {
            if (plan.inputs.features.vision) {
                matrix(text_prefill, DType::I32, 1, 1); // MTP image column
            }
            mtp(text_prefill, true, 1, 1, false);
            head(text_prefill, 1);
            matrix(text_prefill, DType::BF16, H, 1);
            matrix(text_prefill, DType::I32, 1, 1);
            mtp(text_prefill, true, 1, 1, false);
        });
    });
    out.mtp_prefill = mtp_enabled ? out.text_prefill : 0;

    if (plan.inputs.causal_scoring) {
        // ProgramImpl::causal_score's flush of one score tile: the head over the tile's x_final
        // (at tp 2 rank 1's copy in its persistent score_hidden).
        const auto tile = static_cast<std::int32_t>(kCausalScoreTile);
        phase(out.causal_score, [&](Layouts& causal_score) {
            (void)causal_score.main[0].alloc(DType::BF16, {vocab, tile});
            (void)causal_score.main[0].alloc(DType::I32, {1, tile});
            (void)causal_score.main[0].alloc(DType::FP32, {1, tile});
            logits(causal_score, 1, tile);
        });
    }
    if (!plan.inputs.causal_scoring && !mtp_enabled) {
        for (std::int32_t batch = 1;
             batch <= static_cast<std::int32_t>(plan.inputs.max_concurrency); ++batch) {
            phase(out.ordinary_round, [&](Layouts& ordinary) {
                forward(ordinary, false, 1, batch, batch, batch);
                head(ordinary, batch);
                reserve_scratch(ordinary.main[0],
                                ops::sampling_workspace_capacity_bytes(vocab, batch, batch));
            });
        }
    }
    if (!plan.inputs.causal_scoring && mtp_enabled) {
        // A round verifies K+1 columns per lane through the Text forward in record mode and the
        // head, then the MTP layer's alignment over the window, its autoregressive drafts and
        // their proposals, and the acceptance.
        for (std::int32_t batch = 1;
             batch <= static_cast<std::int32_t>(plan.inputs.max_concurrency); ++batch) {
            const std::int32_t aggregate = verify * batch;
            phase(out.mtp_round, [&](Layouts& target) {
                forward(target, false, verify, batch, aggregate, aggregate);
                head(target, aggregate);
            });
            phase(out.mtp_round,
                  [&](Layouts& alignment) { mtp(alignment, false, verify, batch, false); });
            phase(out.mtp_round, [&](Layouts& ar) { mtp(ar, false, 1, batch, false); });
            phase(out.mtp_round, [&](Layouts& proposal) { head(proposal, batch); });
            out.mtp_round = std::max(out.mtp_round,
                                     ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                                         vocab, drafts, drafts, batch, batch));
        }
        // The prefix-reuse bridge: one MTP column and its proposal drafts on the prefill row.
        phase(out.ordinary_round, [&](Layouts& bridge) {
            matrix(bridge, DType::I32, 1, 3);
            mtp(bridge, true, 1, 1, false);
            head(bridge, 1);
        });
    }
    out.general_capacity = std::max(
        {out.text_prefill, out.ordinary_round, out.mtp_prefill, out.mtp_round, out.causal_score});
    out.capacity = out.general_capacity;
    if (plan.inputs.features.vision) {
        const auto& vision_config = plan.inputs.parameters->model.config().vision;
        if (!vision_config) { throw std::logic_error("Mistral 5 Vision has no tower config"); }
        const std::uint32_t items =
            std::min(plan.inputs.max_vision_item_tokens, plan.inputs.capacity);
        // Several images per prefill chunk: a handoff of kM5ChunkImageTokens merged tokens (an
        // agent's screenshots, ~1,700 tokens each at 1920 x 1080), at least one item's.
        out.vision = execution::plan_vision_workspace(
            *vision_config, items, out.general_capacity,
            std::max(items, std::min(kM5ChunkImageTokens, plan.inputs.capacity)));
        out.capacity = std::max(out.capacity, out.vision->capacity_bytes);
        if (plan.inputs.tp == 2) {
            out.vision_receiver = vision::plan_receiver_workspace(*out.vision);
            out.receiver_capacity =
                std::max(out.general_capacity, out.vision_receiver->capacity_bytes);
        }
    }
    return out;
}

void validate_target_options(const execution::ProgramParameters& parameters,
                             const execution::ProgramParameters* peer_parameters,
                             DeviceContext& device, const EngineOptions& options) {
    const TextConfig& config = parameters.model.config().text;
    if (config.count(Mixer::Attention) == 0) {
        throw std::invalid_argument("Mistral 5 Program requires at least one attention block");
    }
    if (parameters.model.options() != models::load_options(options)) {
        throw std::invalid_argument(
            "loaded components do not match the requested execution options");
    }
    // DSA attention is NoPE: the context ceiling is the config's.
    if (options.rope_yarn_factor > 1.0F) {
        throw std::invalid_argument("Mistral 5 has no RoPE: rope_yarn_factor does not apply");
    }
    if (options.max_context == 0 || options.max_context > config.max_position_embeddings) {
        throw std::invalid_argument("max_context exceeds the configured position capacity");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % kPrefillChunkAlignment != 0) {
        throw std::invalid_argument("prefill_chunk must be a nonzero multiple of 128");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("max_concurrency must be in [1,8]");
    }
    const std::uint32_t logical_pages = page_count(options.max_context);
    const std::uint32_t minimum_pages = std::max(logical_pages, options.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(options.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit: {
        if (options.kv_capacity.explicit_tokens < options.max_context) {
            throw std::invalid_argument("kv_capacity must be at least max_context");
        }
        const std::uint32_t requested_pages = page_count(options.kv_capacity.explicit_tokens);
        if (requested_pages < minimum_pages || requested_pages > maximum_pages64) {
            throw std::invalid_argument(
                "kv_capacity is outside the usable range for max_context and max_concurrency");
        }
        break;
    }
    case KvCapacityMode::Automatic:
        break;
    default:
        throw std::invalid_argument("unknown kv_capacity policy");
    }
    switch (options.speculative.backend) {
    case SpeculativeBackend::None:
        if (options.speculative.draft_tokens != 0 ||
            options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "disabled speculative decoding requires draft_tokens=0 and the full proposal head");
        }
        break;
    case SpeculativeBackend::Mtp:
        if (options.speculative.draft_tokens == 0 ||
            options.speculative.draft_tokens > kMtpMaximumProposalDrafts) {
            throw std::invalid_argument("MTP draft window must be in [1,5]");
        }
        if (options.speculative.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument("Mistral 5 MTP proposes over the full vocabulary only");
        }
        if (!parameters.mtp ||
            (options.tp == 2 && (peer_parameters == nullptr || !peer_parameters->mtp))) {
            throw std::invalid_argument("Mistral 5: the artifact has no MTP layer");
        }
        break;
    case SpeculativeBackend::DFlash2:
        throw std::invalid_argument("Mistral 5: only MTP speculation is implemented");
    case SpeculativeBackend::Auto:
        throw std::invalid_argument("--spec auto is the Inkling 2 drafters' choice");
    }
    // The KV formats are the config's (dsa.fp8_kv_cache, mtp.dsa): the Main pool FP8, the MTP pool
    // BF16.
    if (options.kv_cache != KvCacheStorage::BFloat16) {
        throw std::invalid_argument(
            "Mistral 5 keeps its KV in the formats of its config; kv_cache does not apply");
    }
    if (options.elastic_kv.enabled) {
        throw std::invalid_argument("Mistral 5: elastic KV is not implemented");
    }
    const LossyPrefillOptions& lossy = options.lossy_prefill;
    if (lossy.q8_a8 != 0 || lossy.attn_pv_f16acc || lossy.tp_ar_payload_int8) {
        throw std::invalid_argument("Mistral 5 has no lossy prefill modes");
    }
    if (device.compute_capability() != 120) {
        throw std::invalid_argument("Mistral 5 runtime requires compute capability 12.0");
    }
    validate_tensor_parallel_options(parameters, peer_parameters, options);
}

// Prompt chunks wider than the Program's prefill chunk on the workspace the offload expert backend
// lends for the prompt (RoutedExpertOptions::prompt_chunk): every width prompt_chunk,
// prompt_chunk / 2, ... above the base chunk, with the bytes one GPU's lent span needs (the routed
// arena, then the main arena of the prefill phase and the chunk's x_final, plus slack). The expert
// slots are sized after the Program, so the backend lends the widest of these whose workspace fits
// beside its streaming ring (M5OffloadExperts::workspace_layers) and the chunks are capped there.
// None without prefill streaming, for causal scoring (it reads every column's x_final from
// prefill_hidden) and for a dense FFN.
execution::PromptWorkspacePlan prompt_workspace_plan(const SequencePlanImpl& plan) {
    execution::PromptWorkspacePlan out;
    const SequencePlanningInputs& inputs = plan.inputs;
    const RoutedExpertOptions& experts   = inputs.experts;
    const TextConfig& config             = inputs.parameters->model.config().text;
    const std::uint32_t base             = std::min(inputs.prefill_chunk, inputs.capacity);
    if (experts.backend != RoutedExpertBackend::Offload || experts.stream_min_tokens == 0 ||
        inputs.causal_scoring || config.count(Ffn::Moe) == 0 || experts.prompt_chunk <= base) {
        return out;
    }
    const auto H = static_cast<std::size_t>(config.hidden_size);
    for (std::uint32_t chunk = experts.prompt_chunk; chunk > base; chunk /= 2) {
        const std::uint32_t width = std::min(chunk, inputs.capacity);
        if (width <= base || width % kPrefillChunkAlignment != 0 ||
            (!out.steps.empty() && out.steps.back().columns == static_cast<std::int32_t>(width))) {
            continue;
        }
        SequencePlanImpl wide    = plan;
        wide.prefill_chunk       = width;
        wide.base_chunk          = 0;
        const WorkspacePlan need = build_workspace_plan(wide);
        const std::size_t hidden = H * width * sizeof(std::uint16_t);
        out.steps.push_back({.columns = static_cast<std::int32_t>(width),
                             .bytes   = std::max(need.text_prefill, need.mtp_prefill) + hidden +
                                      need.routed_capacity + (std::size_t(64) << 20),
                             .routed_bytes     = need.routed_capacity,
                             .pass_chunk_bytes = execution::prompt_pass_chunk_bytes(
                                 config, static_cast<std::int32_t>(width), inputs.tp)});
    }
    if (out.steps.empty()) { return out; }
    std::reverse(out.steps.begin(), out.steps.end());
    out.base_chunk = static_cast<std::int32_t>(base);
    return out;
}

std::unique_ptr<SequencePlanImpl> build_sequence_candidate(const SequencePlanningInputs& inputs,
                                                           std::uint32_t main_page_groups) {
    if (main_page_groups == 0) {
        throw std::invalid_argument("Main KV physical page count must be positive");
    }
    auto impl                             = std::make_unique<SequencePlanImpl>();
    impl->inputs                          = inputs;
    impl->main_page_groups                = main_page_groups;
    impl->kv_capacity                     = static_cast<std::uint32_t>(checked_i32(
        static_cast<std::uint64_t>(main_page_groups) * static_cast<std::uint32_t>(kPagedKVPageSize),
        "resolved Paged KV capacity exceeds int32"));
    impl->prefill_chunk                   = inputs.prefill_chunk;
    execution::PromptWorkspacePlan prompt = prompt_workspace_plan(*impl);
    if (prompt.base_chunk > 0) {
        impl->base_chunk    = static_cast<std::uint32_t>(prompt.base_chunk);
        impl->prefill_chunk = static_cast<std::uint32_t>(prompt.steps.back().columns);
    }
    impl->persistent = persistent_layout(*impl, 0);
    if (impl->inputs.tp != 1) { impl->peer_persistent = persistent_layout(*impl, 1); }
    if (impl->base_chunk > 0) {
        SequencePlanImpl narrow = *impl;
        narrow.prefill_chunk    = impl->base_chunk;
        impl->workspace         = build_workspace_plan(narrow);
        impl->workspace.prompt  = std::move(prompt);
    } else {
        impl->workspace = build_workspace_plan(*impl);
    }
    if (impl->inputs.use_cuda_graph) {
        // Definitions remain per execution profile, but only one executable is instantiated for
        // each reachable node-topology class. These bounds cover the largest profile installed in
        // each class and the driver/module state materialized while qualifying all definitions.
        if (impl->inputs.speculative_backend == SpeculativeBackend::None) {
            // Per device; tp 2 uses its measured allowance (core/tp2/device_tuning.h).
            const std::size_t per_batch =
                impl->inputs.tp == 1
                    ? 12ULL * kMiB
                    : tp2::device_tuning(impl->inputs.device).tp2_ordinary_graph_allowance_bytes;
            impl->graph_allowance_bytes = checked_mul(per_batch, impl->inputs.max_concurrency,
                                                      "ordinary exact-b graph allowance");
        } else {
            // One family per verified width: the MTP's own (mtp_drafts + 1, every batch size) and,
            // with prompt lookup, each lookup window (one row).
            const std::uint32_t drafts =
                impl->inputs.mtp_drafts != 0 ? impl->inputs.mtp_drafts : impl->inputs.draft_window;
            const auto family_allowance = [&](std::uint32_t width, std::uint32_t k) {
                const auto profiles = mtp_graph_profiles(impl->inputs.capacity, width, k);
                // Per device; tp 2 uses its measured class allowance (core/tp2/device_tuning.h).
                return graph_topology_allowance(
                    profiles,
                    [&](GraphExecutionProfile profile) -> std::size_t {
                        if (impl->inputs.tp != 1) {
                            return tp2::device_tuning(impl->inputs.device)
                                .tp2_mtp_graph_class_allowance_bytes;
                        }
                        const std::uint64_t final_visible = std::min<std::uint64_t>(
                            impl->inputs.capacity,
                            static_cast<std::uint64_t>(profile.max) + (width - 1ULL) + k);
                        return (final_visible <= 4096 ? 12ULL : 82ULL) * kMiB;
                    },
                    "MTP graph allowance");
            };
            // The families of ProgramImpl: the base window (every batch size) drafting the base
            // drafts, and one-row windows of the draft policy (prompt lookup, adaptive window).
            const std::uint32_t low =
                impl->inputs.mtp_base_drafts != 0 ? impl->inputs.mtp_base_drafts : drafts;
            const std::uint32_t base_drafts = impl->inputs.adaptive_window ? low : drafts;
            const std::uint32_t t_mtp       = base_drafts + 1U;
            const std::uint32_t t_max       = impl->inputs.draft_window + 1U;
            impl->graph_allowance_bytes =
                checked_mul(family_allowance(t_mtp, base_drafts), impl->inputs.max_concurrency,
                            "MTP exact-b graph allowance");
            unsigned widths = 0;
            if (impl->inputs.adaptive_window) {
                // The base window and the wider ones, drafting the more drafts (ProgramImpl:
                // the window never narrows below the base one).
                for (std::uint32_t w = t_mtp; w <= std::min(drafts + 1U, t_max); ++w) {
                    widths |= 1U << w;
                }
            }
            if (impl->inputs.prompt_lookup) {
                for (const std::uint32_t w : {t_mtp + 1U, t_mtp + 2U, t_max}) {
                    if (w > t_mtp && w <= t_max) { widths |= 1U << w; }
                }
            }
            for (std::uint32_t w = 2U; w <= t_max; ++w) {
                if (((widths >> w) & 1U) == 0) { continue; }
                impl->graph_allowance_bytes =
                    checked_add(impl->graph_allowance_bytes, family_allowance(w, drafts),
                                "lookup graph allowance");
            }
            // --round-columns: the narrower window of each batch size that passes the budget
            // (ProgramImpl::mtp_low_graphs), drafting what it verifies.
            for (std::uint32_t b = 2U; b <= impl->inputs.max_concurrency; ++b) {
                const std::uint32_t w = mtp_budget_width(t_mtp, impl->inputs.round_columns, b);
                if (w >= t_mtp) { continue; }
                impl->graph_allowance_bytes =
                    checked_add(impl->graph_allowance_bytes, family_allowance(w, w - 1U),
                                "narrow window graph allowance");
            }
        }
    }

    // Both ranks are budgeted for the larger persistent layout, both workspace arenas and the
    // graph allowance.
    impl->device_reservation_bytes = checked_add(
        checked_add(std::max(impl->persistent_bytes(0), impl->persistent_bytes(1)),
                    checked_add(impl->workspace.capacity, impl->workspace.routed_capacity,
                                "sequence workspace plan"),
                    "sequence memory plan"),
        impl->graph_allowance_bytes, "sequence graph allowance");
    return impl;
}

// The MTP draft shortlist file: EngineOptions' ("none": full-vocabulary proposals) or, by default,
// the artifact's sidecar `<artifact stem>.draft_shortlist.txt` when it exists.
std::string draft_shortlist_path(const EngineOptions& options, bool mtp_rounds) {
    std::string path = options.speculative.draft_shortlist;
    if (!mtp_rounds) {
        if (!path.empty() && path != "none") {
            throw std::invalid_argument("a draft shortlist needs MTP");
        }
        return {};
    }
    if (path.empty() && !options.artifact_path.empty()) {
        std::filesystem::path sidecar = options.artifact_path;
        sidecar.replace_extension(".draft_shortlist.txt");
        std::error_code error;
        if (std::filesystem::is_regular_file(sidecar, error)) { path = sidecar.string(); }
    }
    return path == "none" ? std::string{} : path;
}

// The widest window a round verifies past its anchor. MTP with --prompt-lookup or the adaptive
// window: up to kMaximumMtpDraftTokens, the MTP's own drafts stay at --draft-tokens. Otherwise
// --draft-tokens.
std::uint32_t verified_draft_window(const EngineOptions& options) {
    if ((options.speculative.prompt_lookup || options.speculative.adaptive_drafts != 0) &&
        options.speculative.backend == SpeculativeBackend::Mtp &&
        options.purpose != EnginePurpose::CausalScoring) {
        return std::max(options.speculative.draft_tokens, kMaximumMtpDraftTokens);
    }
    return options.speculative.draft_tokens;
}

// With the adaptive window the MTP drafts --adaptive-draft tokens every round; otherwise
// --draft-tokens.
bool adaptive_mtp_window(const EngineOptions& options) {
    return options.speculative.adaptive_drafts != 0 &&
           options.speculative.backend == SpeculativeBackend::Mtp &&
           options.purpose != EnginePurpose::CausalScoring;
}

} // namespace

std::unique_ptr<mistral5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::ProgramParameters& parameters,
                           const execution::ProgramParameters* peer_parameters,
                           DeviceContext& device, const EngineOptions& options) {
    validate_target_options(parameters, peer_parameters, device, options);
    if (options.tp == 1 && peer_parameters != nullptr) {
        throw std::invalid_argument("single-device planning takes no rank 1 Parameters");
    }
    const bool mtp_rounds = options.speculative.backend == SpeculativeBackend::Mtp &&
                            options.purpose != EnginePurpose::CausalScoring;
    const SequencePlanningInputs inputs{
        .parameters             = &parameters,
        .peer_parameters        = peer_parameters,
        .capacity               = options.max_context,
        .max_concurrency        = options.max_concurrency,
        .prefill_chunk          = std::min(options.prefill_chunk, options.max_context),
        .kv_lease_window_tokens = options.kv_lease_window_tokens,
        .draft_window           = verified_draft_window(options),
        .mtp_drafts             = adaptive_mtp_window(options) ? options.speculative.adaptive_drafts
                                                               : options.speculative.draft_tokens,
        .mtp_base_drafts        = options.speculative.draft_tokens,
        .round_columns          = mtp_rounds ? options.speculative.round_columns : 0U,
        .prompt_lookup          = options.speculative.prompt_lookup && mtp_rounds,
        .adaptive_window        = adaptive_mtp_window(options),
        .head_screen            = options.speculative.head_screen && mtp_rounds,
        .speculative_backend    = options.speculative.backend,
        .kv_storage             = options.kv_cache,
        .features               = models::load_options(options),
        .use_cuda_graph         = options.use_cuda_graph,
        .causal_scoring         = options.purpose == EnginePurpose::CausalScoring,
        .script_mask            = !options.masked_scripts.empty(),
        .device                 = options.device,
        .tp                     = options.tp,
        .tp_mailbox             = options.tp_mailbox,
        .context_cache          = options.context_cache,
        .experts                = options.routed_experts,
        .draft_shortlist        = draft_shortlist_path(options, mtp_rounds),
        .draft_shortlist_rows   = options.speculative.draft_shortlist_rows,
        .kv_ram_active          = options.kv_ram_active,
        .kv_ram_region_tokens   = options.kv_ram_region_tokens,
        .kv_ram_cache_blocks    = options.kv_ram_cache_blocks,
        .validation             = options.validation,
        .max_vision_item_tokens = options.max_vision_tokens.value_or(kDefaultMaxVisionTokens),
    };
    const std::uint32_t logical_pages = page_count(inputs.capacity);
    const std::uint32_t minimum_pages = std::max(logical_pages, inputs.max_concurrency);
    const std::uint64_t maximum_pages64 =
        static_cast<std::uint64_t>(inputs.max_concurrency) * logical_pages;
    if (maximum_pages64 > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("maximum Main KV page count exceeds uint32");
    }
    const auto maximum_pages = static_cast<std::uint32_t>(maximum_pages64);

    auto planner     = std::make_unique<mistral5::detail::SequencePlannerImpl>();
    planner->inputs  = inputs;
    planner->minimum = build_sequence_candidate(inputs, minimum_pages);
    planner->curve   = runtime::SequenceCapacityCurve{
          .main_page_tokens                     = static_cast<std::uint32_t>(kPagedKVPageSize),
          .minimum_main_page_groups             = minimum_pages,
          .maximum_main_page_groups             = maximum_pages,
          .minimum_device_reservation_bytes     = planner->minimum->device_reservation_bytes,
          .bytes_per_additional_main_page_group = 0,
          .startup_margin_bytes                 = kStartupMarginBytes,
    };
    if (minimum_pages < maximum_pages) {
        auto adjacent = build_sequence_candidate(inputs, minimum_pages + 1U);
        if (adjacent->device_reservation_bytes <= planner->minimum->device_reservation_bytes) {
            throw std::logic_error(
                "Mistral 5 sequence layout has a nonpositive KV capacity stride");
        }
        planner->curve.bytes_per_additional_main_page_group =
            adjacent->device_reservation_bytes - planner->minimum->device_reservation_bytes;
    }
    return planner;
}

std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<mistral5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups) {
    if (planner == nullptr || planner->minimum == nullptr) {
        throw std::invalid_argument("Mistral 5 sequence planner is empty");
    }
    const std::size_t expected = planner->curve.reservation_bytes(main_page_groups);
    std::unique_ptr<SequencePlanImpl> plan;
    if (main_page_groups == planner->curve.minimum_main_page_groups) {
        plan = std::move(planner->minimum);
    } else {
        plan = build_sequence_candidate(planner->inputs, main_page_groups);
    }
    if (plan->device_reservation_bytes != expected) {
        throw std::logic_error(
            "Mistral 5 physical sequence layout is not affine in Main KV page capacity");
    }
    return plan;
}

} // namespace ninfer::models::mistral5::detail

namespace ninfer::models::mistral5 {

// The Host planes of both pools at their largest (max_concurrency x max_context tokens).
std::uint64_t active_kv_host_pinned_bytes(const Config& config, const EngineOptions& options) {
    if (!options.kv_ram_active || options.max_context == 0) { return 0; }
    const bool mtp = options.speculative.backend == SpeculativeBackend::Mtp &&
                     options.purpose != EnginePurpose::CausalScoring;
    const auto rows = static_cast<std::int32_t>(std::max(options.max_concurrency, 1U));
    DecoderStateSpec spec =
        mistral5::decoder_state_spec(config.text, options.max_context, rows, mtp);
    spec.kv_ram_active  = true;
    spec.staging_window = static_cast<std::int32_t>(options.speculative.draft_tokens + 1U);
    // MTP drafts past the Main frontier: one page more per lane.
    if (mtp) { spec.mtp_physical_page_groups += static_cast<std::uint32_t>(rows); }
    return mistral5::active_kv_host_plane_bytes(spec);
}

} // namespace ninfer::models::mistral5
