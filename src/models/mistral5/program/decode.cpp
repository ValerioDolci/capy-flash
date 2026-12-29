#include <string_view>
#include "models/mistral5/program/program_impl.h"
#include "models/context/planning/context_work.h"
#include "models/mistral5/program/attention_envelopes.h"
#include "models/mistral5/program/context.h"
#include "models/context/graph_execution.h"
#include "models/mistral5/program/planning/graph_profiles.h"
#include "core/nvtx.h"
#include "core/device.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scatter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::execution {
namespace {

auto ordinary_batch_body(OrdinaryBatchContext& state, std::int32_t batch_size,
                         ops::CausalAttentionExecutionEnvelope envelope) {
    return [&state, batch_size, envelope] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency)) {
            throw std::logic_error("ordinary decode batch state is incomplete");
        }

        mistral5::OrdinaryDecodeState& ordinary = state.frame;
        CUDA_CHECK(cudaMemcpyAsync(ordinary.ingress.data, &state.host_ingress,
                                   sizeof(mistral5::OrdinaryDecodeIngress), cudaMemcpyHostToDevice,
                                   state.execution.device.stream));
        if (state.execution.tp != nullptr) {
            // Rank 1 reads its own upload of the same record: the same tokens, positions, KV rows
            // (its execution tables mirror rank 0's row for row) and StateImage slots. It never
            // samples, so the record's rank-0 sampling configs are never read there.
            if (state.peer_frame == nullptr) {
                throw std::logic_error("tensor-parallel decode requires rank 1's ordinary frame");
            }
            const DeviceContext& rank1 = *state.execution.tp->execution->dev[1];
            const ScopedCurrentDevice scope(rank1.device);
            CUDA_CHECK(cudaMemcpyAsync(state.peer_frame->ingress.data, &state.host_ingress,
                                       sizeof(mistral5::OrdinaryDecodeIngress),
                                       cudaMemcpyHostToDevice, rank1.stream));
        }

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         state.execution.decoder, state.execution.tp);
        card.set_routed(state.execution.routed);
        card.set_experts(state.execution.experts);

        Tensor tokens             = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions    = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor kv_rows            = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor state_sources      = ordinary.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = ordinary.state_destination_slots.slice(0, 0, batch_size);
        Tensor hidden             = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits             = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled            = ordinary.sampled_tokens.slice(0, 0, batch_size);

        // The rows' tokens: sampled on the BF16 logits, greedy rows on the FP32 logits.
        const SampleRequest sample{.configs   = ordinary.sampling,
                                   .positions = &cache_positions,
                                   .purpose   = ops::kSamplePurposeDecode,
                                   .out       = &sampled};
        card.ordinary_decode_batch(tokens, cache_positions, kv_rows, state_sources,
                                   state_destinations, envelope, hidden, logits, &sample);
        ops::scatter(hidden, state_destinations, state.continuation_hidden_store,
                     state.execution.device.stream);
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, ordinary.egress.data,
                                   sizeof(mistral5::OrdinaryDecodeEgress), cudaMemcpyDeviceToHost,
                                   state.execution.device.stream));
    };
}

} // namespace

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    capture_graph(state, definition, body);
}

void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    run_prepared(state, executable, body);
}

} // namespace ninfer::models::mistral5::execution

namespace ninfer::models::mistral5::detail {

void ProgramImpl::install_sampling(SequenceState& sequence, RequestControl& request,
                                   const ops::SamplingConfig& config,
                                   std::uint32_t accepted_length_steps,
                                   std::uint32_t output_tokens) {
    Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(sequence.lane), 1)
                        .view({dimension(parameters.model.config().text.vocab_size)});
    request.sampling_host = config;
    // The first token is sampled with the lane's config: the script mask, if any; a constrained
    // request binds its own mask over it (GrammarMasks::bind_prefill).
    request.sampling_host.mask = grammar_masks.script();
    request.speculative_stats  = SpeculativeStats{
         .backend               = speculative_backend,
         .enabled               = speculative_backend != SpeculativeBackend::None,
         .draft_window          = draft_window,
         .accepted_per_position = std::vector<std::uint64_t>(draft_window, 0),
    };
    // Every decode step commits at least one of the output tokens, so the bound below is never
    // exceeded and recording never reallocates inside a round.
    request.accepted_length_steps = speculative_backend == SpeculativeBackend::None
                                        ? 0U
                                        : std::min(accepted_length_steps, output_tokens);
    if (request.accepted_length_steps != 0) {
        request.speculative_stats.accepted_lengths.reserve(request.accepted_length_steps);
    }
    const bool penalties = request.sampling_host.presence_penalty != 0.0F ||
                           request.sampling_host.frequency_penalty != 0.0F;
    if (penalties) { CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream)); }
    request.sampling_host.token_counts =
        penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    CUDA_CHECK(cudaMemcpyAsync(config_lane.data, &request.sampling_host,
                               sizeof(request.sampling_host), cudaMemcpyHostToDevice,
                               device.stream));
}

void ProgramImpl::copy_tail(SequenceState& sequence, std::int32_t column) {
    // `column` is the last one of a prompt chunk of at most prefill_chunk columns.
    if (column < 0 ||
        column >= std::max(prefill_hidden.ne[1], static_cast<std::int32_t>(prefill_chunk)) ||
        sequence.tail_hidden.data == nullptr) {
        throw std::logic_error("target tail hidden column is invalid");
    }
    column              = execution::carried_last_column(column + 1, prefill_hidden.ne[1]);
    const Tensor source = prefill_hidden.slice(1, column, 1);
    CUDA_CHECK(::ninfer::memcpy_device_async(sequence.tail_hidden.data, source.data,
                                             sequence.tail_hidden.bytes(), device.stream));
    if (peer_retains_hidden()) {
        // The hidden axis is replicated, so rank 1's final-normed chunk holds the same column:
        // a local copy on rank 1's stream, after the chunk that wrote it.
        const Tensor peer_source      = peer->prefill_hidden.slice(1, column, 1);
        const Tensor peer_destination = peer_tail_hidden(sequence);
        const ScopedCurrentDevice rank1(peer->device.device);
        CUDA_CHECK(::ninfer::memcpy_device_async(peer_destination.data, peer_source.data,
                                                 peer_destination.bytes(), peer->device.stream));
    }
    sequence.tail_hidden_valid = true;
}

void ProgramImpl::copy_round_token() {
    CUDA_CHECK(cudaMemcpyAsync(host_tokens, io.token.data, sizeof(TokenId), cudaMemcpyDeviceToHost,
                               device.stream));
}

void ProgramImpl::mark_workspace_usage(std::size_t phase_bytes) noexcept {
    workspace_logical_peak_bytes = std::max(workspace_logical_peak_bytes, phase_bytes);
}

void ProgramImpl::require_logits(std::span<const ops::SamplingConfig> rows) {
    bool every = validation != nullptr;
    for (const ops::SamplingConfig& row : rows) {
        every |= row.token_counts != nullptr || row.mask.words != nullptr;
    }
    head_screen->set_every(every);
}

void ProgramImpl::validate_licensed_tokens(std::span<const TokenId> tokens) const {
    for (const TokenId token : tokens) {
        if (token < 0 || token >= dimension(parameters.model.config().text.vocab_size)) {
            throw std::runtime_error("target returned a token outside the public token domain");
        }
    }
}

runtime::BatchedGeneratedRound
ProgramImpl::decode_ordinary_batch(std::span<const std::uint32_t> lanes,
                                   std::span<const runtime::RoundBudget> budgets,
                                   runtime::ExecutionTiming* failed_timing) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeOrdinaryRound, nvtx::Category::Decode,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::None) {
        throw std::logic_error("ordinary batch execution requires the ordinary backend");
    }
    require_round_membership(lanes, budgets, max_concurrency, "ordinary batch");

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        require_round_lane(lanes, row, max_concurrency, "ordinary batch");
        const std::uint32_t lane      = lanes[row];
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            sequence.execution_frontier >= capacity || !ledger_at_decode_frontier(sequence)) {
            throw std::logic_error("ordinary batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto start = Clock::now();
    std::optional<execution::ExpertWindow> window;
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* executable = nullptr;
        ops::CausalAttentionExecutionEnvelope envelope{maximum_frontier + 1, maximum_frontier + 1};
        if (use_cuda_graph) {
            const RoundGraph graph = select_round_graph(ordinary_graphs, lanes.size(),
                                                        maximum_frontier, "ordinary batch");
            executable             = graph.executable;
            envelope               = {graph.profile.min_execution_frontier + 1,
                                      graph.profile.max_execution_frontier + 1};
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence            = active_sequence(lanes[row]);
            const RequestControl& request      = requests[lanes[row]];
            const std::uint32_t frontier       = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "ordinary batch position");
            ordinary_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            const StateImageSelectors selectors                 = state_selectors(sequence);
            ordinary_host_ingress->state_source_slots[row]      = selectors.source;
            ordinary_host_ingress->state_destination_slots[row] = selectors.destination;
            ordinary_host_ingress->sampling[row]                = request.sampling_host;
            // Structured output: the row's mask, uploaded before the launch.
            ordinary_host_ingress->sampling[row].mask = grammar_masks.fill(row, lanes[row], {});
            ensure_sequence_kv_mapped(sequence, frontier + 1, 0);
        }
        require_logits({ordinary_host_ingress->sampling.data(), lanes.size()});

        execution::OrdinaryBatchContext schedule_state{
            {device, parameters, work, state_images->linear(),
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             tp_binding(), graph_peer_bridge(), decoder.get(), routed_lane.get(),
             routed_experts.rank(0)},
            decoder->text_kv,
            *io.ordinary,
            *ordinary_host_ingress,
            *ordinary_host_egress,
            state_images->continuation_hidden_store(),
            peer ? &*peer->io.ordinary : nullptr};

        mark_workspace_usage(workspace_plan.ordinary_round);
        routed_experts.open_window(window, *this, execution::M5Window::Decode);
        execution::ordinary_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                         envelope, executable);
        submit_range.reset();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            // The expert cache policy reads the round's routing while the devices run it.
            window->observe();
            synchronize_devices();
        }
        timing.end_wait();
        window->end();
        if (validation) {
            validation->after_ordinary_round(
                *this, lanes, ordinary_host_egress->sampled_tokens.data(), io.ordinary->logits);
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence    = active_sequence(lanes[row]);
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            TokenId token              = ordinary_host_egress->sampled_tokens[row];
            if (validation) {
                validation->on_ordinary_commit(*this, base_E, seconds, sequence.ledger.size(),
                                               token, ordinary_host_egress->sampled_tokens[row]);
            }
            validate_licensed_tokens(std::span<const TokenId>(&token, 1));
            sequence.text_kv_valid = base_E + 1;
            commit_sequence_kv(sequence, sequence.text_kv_valid, 0);
            sequence.tail_hidden_valid = true;
            sequence.ledger.push_back(token);
            sequence.prefix_identity.append_generated(1, 0);
            sequence.prefix_digests.append_generated(std::span<const TokenId>(&token, 1), 0);
            set_round_pending(request, PendingKind::Ordinary, base_E, base_S, 1, seconds);
        }
        return runtime::BatchedGeneratedRound{
            .tokens =
                std::span<const TokenId>(ordinary_host_egress->sampled_tokens.data(), lanes.size()),
            .timing = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeOrdinaryWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            synchronize_devices();
        } catch (...) {}
        timing.end_wait();
        window.reset();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImpl::decode_mtp_batch(std::span<const std::uint32_t> lanes,
                              std::span<const runtime::RoundBudget> budgets,
                              runtime::ExecutionTiming* failed_timing) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::Mtp || !io.mtp_decode ||
        decoder->mtp_cache() == nullptr) {
        throw std::logic_error("MTP batch execution requires the MTP backend");
    }
    require_round_membership(lanes, budgets, max_concurrency, "MTP batch");

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        require_round_lane(lanes, row, max_concurrency, "MTP batch");
        const std::uint32_t lane      = lanes[row];
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            backend_kv_addresses->bound_row(*sequence.kv->backend) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.mtp_kv_valid != sequence.execution_frontier ||
            !ledger_at_decode_frontier(sequence) || sequence.mtp_draft_count > draft_window) {
            throw std::logic_error("MTP batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    // The round's verified columns: the MTP's base window (mtp_base_width), or a window the draft
    // policy prefers for a one-row round: with --adaptive-draft, the MTP's own drafts cut where
    // their stated probabilities stop paying; with --prompt-lookup, a window copied from
    // an earlier repeat of the row's own text (Strata's suffix drafter). The MTP still drafts
    // for the next round.
    const std::uint32_t mtp_width = mtp_base_width;
    std::uint32_t width           = mtp_width;
    std::array<TokenId, kVerifyMaximumDrafts> looked_up{};
    std::uint32_t looked_up_count = 0;
    int lookup_match              = 0;
    bool lookup_round             = false;
    // The stated probabilities of the row's drafts (adaptive window), when all are known.
    std::array<float, kMtpDecodeMaximumDrafts> chance{};
    bool chances = false;
    // The rounds the policy learns from: one unconstrained row, no validation hooks.
    const bool policy_on = lookup_enabled || adaptive_enabled;
    const bool policy_round =
        policy_on && lanes.size() == 1 && !validation && !grammar_masks.constrained(0);
    const auto round_start = std::chrono::steady_clock::now();
    // Drafting more follows the same request's previous one-row round only: a request's first
    // round, a round of another request or of several rows drafts the base drafts and spends no
    // probe of DraftPolicy::draft_more.
    adaptive_draft_more = false;
    if (policy_on && lookup_observation.pending) {
        // The previous one-row round's outcome. When this round is the same lane's next one, the
        // time between their starts covers that round's commit too (its replay fold runs at this
        // round's start); otherwise, or after a gap (another request's prompt), its launch to
        // completion.
        LookupObservation& o = lookup_observation;
        const double between =
            std::chrono::duration<double, std::milli>(round_start - o.started).count();
        const double alone = o.round_seconds * 1000.0;
        const bool next    = lanes.size() == 1 && lanes[0] == o.lane && between <= 3.0 * alone;
        const double ms    = next ? between : alone;
        // Adaptive window: a round that kept every draft it verified (base ones at least), each
        // stated at 0.9 or more, lets the next round draft more. A round whose drafts were kept
        // at lower chances (conversation) rarely widens past the base window, and drafting more
        // for it costs MTP steps the window does not verify.
        bool sure = true;
        for (int i = 0; o.chances && i + 1 < o.t; ++i) { sure = sure && o.chance[i] >= 0.9F; }
        if (o.chances) {
            lookup_policy->observe_window(o.chance.data(), o.t, o.accepted, ms, o.more, o.avail);
        } else {
            lookup_policy->observe(o.lookup, o.t, o.accepted, o.match, ms);
        }
        // Drafting more also has to pay for itself (DraftPolicy::draft_more), asked last: a
        // declined chance counts toward its next probe.
        const bool same_request =
            policy_round && lanes[0] == o.lane && lane_epochs[o.lane] == o.epoch;
        adaptive_draft_more = adaptive_enabled && same_request && o.accepted == o.t - 1 &&
                              o.t - 1 >= static_cast<int>(mtp_low_drafts) && sure &&
                              lookup_policy->draft_more();
        o.pending = false;
    }
    int policy_avail = 0; // the drafts the policy chose this round's window from
    if (policy_round) {
        const std::uint32_t lane      = lanes[0];
        const SequenceState& sequence = active_sequence(lane);
        // The drafts' stated probabilities: none after a prompt (its proposals carry none).
        const std::uint32_t drafted = std::min(sequence.mtp_draft_count, mtp_drafts);
        policy_avail                = static_cast<int>(drafted);
        if (adaptive_enabled && drafted > 0) {
            chances = true;
            for (std::uint32_t i = 0; i < drafted && chances; ++i) {
                const float lp = sequence.mtp_draft_logprobs[i];
                chances        = std::isfinite(lp);
                chance[i]      = chances ? std::exp(std::min(lp, 0.0F)) : 0.0F;
            }
        }
        int k = 0;
        if (lookup_enabled) {
            std::unique_ptr<::ninfer::spec::SuffixDrafter>& drafter = lookup_drafters[lane];
            if (!drafter) {
                // Strata's settings: matches of 3 to 64 tokens, a table for the whole context.
                drafter = std::make_unique<::ninfer::spec::SuffixDrafter>(3, 64, capacity + 4096U);
                if (!number_tokens.empty() && draft_window > kMtpDecodeMaximumDrafts) {
                    series_drafters[lane] =
                        std::make_unique<::ninfer::spec::SeriesDrafter>(number_tokens);
                }
            }
            ::ninfer::spec::SeriesDrafter* const series = series_drafters[lane].get();
            // The drafter indexes the row's ledger (prompt + accepted tokens) incrementally; a new
            // request in the lane (another lane epoch), or a ledger that is not the history's
            // continuation, starts it again.
            const std::vector<TokenId>& ledger    = sequence.ledger;
            const std::vector<std::int32_t>& hist = drafter->history();
            if (lookup_epochs[lane] != lane_epochs[lane] || hist.size() > ledger.size() ||
                (!hist.empty() &&
                 (hist.front() != ledger.front() || hist.back() != ledger[hist.size() - 1]))) {
                drafter->reset();
                if (series != nullptr) { series->reset(); }
                lookup_policy->begin_text();
                lookup_epochs[lane] = lane_epochs[lane];
            }
            if (hist.size() < ledger.size()) {
                if (series != nullptr) {
                    // The end of a prompt is enough: a few rows of a table.
                    constexpr std::size_t kSeriesPromptTokens = 4096;
                    const std::size_t begin                   = std::max(
                        hist.size(), ledger.size() - std::min(ledger.size(), kSeriesPromptTokens));
                    series->append(ledger.data() + begin, ledger.size() - begin);
                }
                drafter->append(ledger.data() + hist.size(), ledger.size() - hist.size());
            }
            const std::uint32_t room = std::min({draft_window, drafts_within_budget(budgets[0]),
                                                 capacity - sequence.execution_frontier - 1U});
            // As Strata: a proposal counts only when the MTP has no drafts or its first draft
            // agrees with the proposal's first token.
            const auto counts = [&](int proposed) {
                return proposed > 0 &&
                       (sequence.mtp_draft_count == 0 || looked_up[0] == sequence.mtp_drafts[0]);
            };
            // Rows that count on come first: a repeat of the row before has the old numbers.
            if (series != nullptr && room > kMtpDecodeMaximumDrafts) {
                k = series->propose(static_cast<int>(room), looked_up.data());
            }
            if (counts(k)) {
                lookup_match = ::ninfer::spec::DraftPolicy::kSeriesMatch;
            } else {
                k = room > 0 ? drafter->propose(static_cast<int>(room), looked_up.data()) : 0;
                if (!counts(k)) { k = 0; }
                if (k > 0) { lookup_match = drafter->last_match(); }
            }
        }
        ::ninfer::spec::DraftPolicy::Pick pick;
        pick.t = static_cast<int>(mtp_width);
        if (chances) {
            pick = lookup_policy->choose_window(chance.data(), static_cast<int>(drafted), k,
                                                lookup_match, adaptive_draft_more);
        } else if (k > 0) {
            pick = lookup_policy->choose(static_cast<int>(mtp_width), k, lookup_match);
        }
        if (pick.lookup) {
            lookup_round = true;
            // Every lookup window is the MTP's or wider (Program: lookup_widths); a shorter
            // proposal runs in the MTP's own window.
            width           = std::max(static_cast<std::uint32_t>(pick.t), mtp_width);
            looked_up_count = std::min(static_cast<std::uint32_t>(k), width - 1U);
            chances         = false;
        } else if (chances) {
            // The MTP's own drafts, cut to the policy's window; never below the base window (its
            // family verifies fewer drafts when fewer were made).
            width = std::max(static_cast<std::uint32_t>(pick.t), mtp_width);
        }
    }
    // The drafts this round makes for the next one: the base drafts, or with the adaptive window
    // the more drafts after a round that kept all its drafts, or when this window is wider than
    // the base one (a lookup window too, up to the MTP's widest: wide_window_drafts).
    std::uint32_t round_drafts = mtp_low_drafts;
    if (policy_round && (lookup_round || adaptive_draft_more || width > mtp_width)) {
        round_drafts = wide_window_drafts(width, mtp_drafts, mtp_low_drafts);
    }
    if (!policy_round) { adaptive_draft_more = false; }
    // --round-columns: a round of several rows whose base windows pass the budget verifies the
    // narrower window that fits and drafts only what it verifies.
    if (const std::uint32_t narrow =
            mtp_budget_width(mtp_width, round_columns, static_cast<std::uint32_t>(lanes.size()));
        !policy_round && !validation && narrow < width) {
        width        = narrow;
        round_drafts = narrow - 1U;
    }
    DecodeGraphFamily* family = &mtp_low_graphs[width];
    if (width == mtp_width && round_drafts == mtp_low_drafts) {
        family = &mtp_graphs;
    } else if (round_drafts == wide_window_drafts(width, mtp_drafts, mtp_low_drafts) &&
               ((lookup_widths >> width) & 1U) != 0) {
        family = &mtp_wide_graphs[width];
    }
    DecodeGraphFamily& graph_family = *family;
    mtp_round_width                 = width;
    // The adaptive window reads the drafts' stated probabilities only after a round that drafted
    // more (the policy picks among those drafts); the base family drafts without them, as without
    // the adaptive window (DraftPolicy::draft_more).
    mtp_round_logprobs = adaptive_enabled && round_drafts == mtp_drafts;

    const auto started = Clock::now();
    std::optional<execution::ExpertWindow> window;
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeMtpSubmit, nvtx::Category::Mtp,
                             static_cast<std::uint64_t>(lanes.size()));
        std::optional<nvtx::ScopedRange> prepare_range;
        prepare_range.emplace(nvtx::Name::DecodeMtpPrepare, nvtx::Category::Mtp,
                              static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* executable = nullptr;
        execution::MtpCausalAttentionEnvelopes envelopes =
            mtp_causal_attention_envelopes(maximum_frontier, width, round_drafts, capacity);
        if (use_cuda_graph) {
            const RoundGraph graph =
                select_round_graph(graph_family, lanes.size(), maximum_frontier, "MTP batch");
            executable = graph.executable;
            envelopes  = mtp_causal_attention_envelopes(graph.profile.max_execution_frontier, width,
                                                        round_drafts, capacity);
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence              = active_sequence(lanes[row]);
            const RequestControl& request        = requests[lanes[row]];
            const std::uint32_t frontier         = sequence.execution_frontier;
            const std::uint32_t max_by_budget    = drafts_within_budget(budgets[row]);
            const std::uint32_t drafts_in_window = width - 1U;
            const std::uint32_t proposed_extent =
                lookup_round ? looked_up_count : sequence.mtp_draft_count;
            const std::uint32_t extent_limit =
                std::min({drafts_in_window, max_by_budget, mistral5::kVerifyMaximumDrafts,
                          capacity - sequence.execution_frontier - 1});
            const std::uint32_t extent =
                validation ? validation->cap_mtp_extent(proposed_extent, extent_limit)
                           : std::min(proposed_extent, extent_limit);
            mtp_host_ingress->anchors[row]        = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] = checked_i32(frontier, "MTP batch frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining, "MTP batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1);
            for (std::uint32_t j = 0; j < drafts_in_window; ++j) {
                mtp_host_ingress->current_drafts[row * drafts_in_window + j] =
                    j < extent ? (lookup_round ? looked_up[j] : sequence.mtp_drafts[j])
                               : sequence.ledger.back();
            }
            mtp_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            mtp_host_ingress->mtp_kv_table_rows[row] =
                backend_kv_addresses->bound_row(*sequence.kv->backend);
            const StateImageSelectors selectors            = state_selectors(sequence);
            mtp_host_ingress->state_source_slots[row]      = selectors.source;
            mtp_host_ingress->state_destination_slots[row] = selectors.destination;
            mtp_host_ingress->sampling[row]                = request.sampling_host;
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1,
                                      std::min(capacity, frontier + extent + draft_window));
            if (validation) {
                validation->override_mtp_drafts(
                    sequence.ledger, frontier, extent,
                    &mtp_host_ingress->current_drafts[row * drafts_in_window]);
            }
            // Structured output: masks of the K+1 verified columns from the host drafts of this
            // round (lookahead, matcher unchanged); columns past an illegal draft carry a safe
            // nonempty mask. Uploaded before the launch.
            mtp_host_ingress->sampling[row].mask = grammar_masks.fill(
                row, lanes[row],
                std::span<const TokenId>(&mtp_host_ingress->current_drafts[row * drafts_in_window],
                                         extent));
        }
        require_logits({mtp_host_ingress->sampling.data(), lanes.size()});

        // The records at the round's width, on both ranks (rank 1's through a copy of the binding).
        std::optional<execution::TpExecution> tp_round;
        if (const execution::TpExecution* tp = tp_binding(); tp != nullptr) {
            tp_round.emplace(*tp);
            tp_round->replay_records = &*peer->replay_records_at[width];
        }
        execution::MtpBatchContext schedule_state{
            {device, parameters, work, state_images->linear(), &*replay_records_at[width], io,
             prefill_hidden, prefill_chunk, tp_round ? &*tp_round : nullptr, graph_peer_bridge(),
             decoder.get(), routed_lane.get(), routed_experts.rank(0)},
            decoder->text_kv,
            *decoder->mtp_cache(),
            *io.mtp_decode,
            *mtp_host_ingress,
            *mtp_host_egress,
            state_images->continuation_hidden_store(),
            peer ? &*peer->io.mtp_decode : nullptr,
            peer ? &peer->state_images->continuation_hidden_store() : nullptr,
            (validation && validation->mtp_calib()) || mtp_round_logprobs};

        prepare_range.reset();
        mark_workspace_usage(workspace_plan.mtp_round);
        routed_experts.open_window(window, *this, execution::M5Window::Decode);
        execution::mtp_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()), width,
                                    round_drafts, envelopes, executable);
        submit_range.reset();
        timing.begin_wait();
        {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeMtpWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            // The expert cache policy reads the round's routing while the devices run it.
            window->observe();
            synchronize_devices();
        }
        timing.end_wait();
        window->end();
        if (validation) {
            // The round wrote its logits as a dense [rows, width, B] prefix of the frame tensor.
            const Tensor& frame_logits = io.mtp_decode->target_logits;
            validation->after_mtp_round(
                *this, lanes, width, mtp_host_egress->licensed_counts.data(),
                mtp_host_egress->licensed_tokens.data(),
                Tensor(frame_logits.data, frame_logits.dtype,
                       {frame_logits.ne[0], static_cast<std::int32_t>(width),
                        static_cast<std::int32_t>(lanes.size())}));
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = mtp_host_egress->accepted_drafts[row];
            const std::int32_t next_i     = mtp_host_egress->next_extents[row];
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || next_i < 0 ||
                next_i > static_cast<std::int32_t>(mtp_drafts) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("MTP batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(mtp_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            const std::uint32_t pcur =
                static_cast<std::uint32_t>(mtp_host_ingress->current_extents[row]);
            if (validation) { validation->on_mtp_commit(base_E, pcur, accepted_i, seconds); }
            if (policy_round &&
                static_cast<std::uint32_t>(count_i) < budgets[row].generated_tokens_remaining) {
                // The policy learns from every one-row round but a request's last: the window it
                // ran (with the stated probabilities of its drafts, adaptive window), the drafts
                // accepted and, once the next round starts, its time.
                lookup_observation = LookupObservation{
                    .pending  = true,
                    .lookup   = lookup_round,
                    .t        = static_cast<int>(width),
                    .accepted = accepted_i,
                    .match    = lookup_match,
                    .chances  = chances,
                    .chance   = chance,
                    .lane     = lanes[row],
                    .epoch    = lane_epochs[lanes[row]],
                    .started  = round_start,
                    .round_seconds =
                        std::chrono::duration<double>(Clock::now() - round_start).count(),
                    .more  = round_drafts == mtp_drafts && mtp_drafts > mtp_low_drafts,
                    .avail = chances ? policy_avail : 0,
                };
            }
            record_speculative_row(request, speculative_totals_, pcur, accepted_i);
            set_round_pending(request, PendingKind::Speculative, base_E, base_S,
                              static_cast<std::uint32_t>(count_i), seconds);
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            nvtx::ScopedRange wait_range(nvtx::Name::DecodeMtpWait, nvtx::Category::Control,
                                         static_cast<std::uint64_t>(lanes.size()));
            synchronize_devices();
        } catch (...) {}
        timing.end_wait();
        window.reset();
        clear_execution_failure_lanes(lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound
ProgramImpl::decode_raw(std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed_timing) {
    if (speculative_backend == SpeculativeBackend::None) {
        return decode_ordinary_batch(lanes, budgets, failed_timing);
    }
    return decode_mtp_batch(lanes, budgets, failed_timing);
}

} // namespace ninfer::models::mistral5::detail
