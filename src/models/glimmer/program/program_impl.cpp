#include "models/glimmer/program/program_impl.h"

#include "models/glimmer/frontend/prepared_prompt.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer::detail {
namespace {

using Access = RuntimeContractAccess;

[[nodiscard]] double seconds_between(std::chrono::steady_clock::time_point begin,
                                     std::chrono::steady_clock::time_point end) noexcept {
    return std::chrono::duration<double>(end - begin).count();
}

[[nodiscard]] std::uint64_t
nanoseconds_between(std::chrono::steady_clock::time_point begin,
                    std::chrono::steady_clock::time_point end) noexcept {
    const auto count = std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count();
    return count > 0 ? static_cast<std::uint64_t>(count) : 0;
}

// The prefill's images past `reused` tokens, each encoded once.
[[nodiscard]] vision::PrefillVisionWork suffix_vision_work(const std::vector<vision::Item>& items,
                                                           std::uint32_t reused) {
    return vision::suffix_work(items, vision::suffix_uses(items, reused, false));
}

[[nodiscard]] std::uint32_t missing(std::uint64_t needed, std::uint64_t held) noexcept {
    return needed > held ? static_cast<std::uint32_t>(needed - held) : 0U;
}

// On what evidence the common manager may share the prompt's leading block: where the protocol
// leaves the choice to the Engine, or the client marked a point inside the block, whose end is the
// one state of it that is kept. The mark counts as the Engine's own evidence: the credit of a
// client's boundary keeps an idle block from an answer that needs its pages, and with one lane an
// answer always gets them.
[[nodiscard]] SharedCandidateEvidence leading_evidence(const PreparedPromptData& prompt) {
    const auto marks_the_block = [&](const PromptCacheMarker& marker) {
        if (marker.kind != PromptCacheMarkerKind::SharedStablePrefix) { return false; }
        switch (marker.location) {
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
        case PromptCacheMarkerLocation::ToolBoundary:
            return true;
        case PromptCacheMarkerLocation::MessageBoundary: {
            const auto& frontiers = prompt.layout.message_frontiers;
            return marker.after_message_count < frontiers.size() &&
                   frontiers[marker.after_message_count] == prompt.layout.leading_frontier;
        }
        case PromptCacheMarkerLocation::MessagePartBoundary:
            break;
        }
        return false;
    };
    const ContextCacheHints& hints = prompt.context_cache;
    return hints.allow_engine_automatic_shared_prefixes ||
                   std::any_of(hints.markers.begin(), hints.markers.end(), marks_the_block)
               ? SharedCandidateEvidence::EngineStructural
               : SharedCandidateEvidence::None;
}

} // namespace

ProgramImpl::ProgramImpl(SequencePlanImpl plan, std::unique_ptr<ProgramExecution> execution)
    : plan_(plan), execution_(std::move(execution)), lanes_(plan.layout.max_concurrency) {
    if (execution_ == nullptr || plan_.layout.max_concurrency == 0 ||
        plan_.layout.max_concurrency > kMaximumEngineConcurrency ||
        plan_.layout.prefill_chunk == 0) {
        throw std::logic_error("Glimmer Program plan is invalid");
    }
    if (plan_.layout.context_cache && plan_.layout.pool_pages < pages_of(plan_.layout.capacity)) {
        throw std::logic_error(
            "Glimmer Program: the context cache needs a page pool of at least max_context");
    }
    free_images_.reserve(plan_.layout.image_slots);
    for (std::uint32_t image = plan_.layout.image_slots; image > 0; --image) {
        free_images_.push_back(image - 1U);
    }
    transport_ = execution_->tp_transport();
    for (const StartupCost& cost : execution_->startup_costs()) {
        StepCosts& costs = costs_.at(cost.rows - 1U);
        costs.calibrate(StepKind::Round, cost.position, cost.round_ms);
        costs.calibrate(StepKind::Ordinary, cost.position, cost.step_ms);
    }
}

runtime::PrefillWork prompt_work(std::uint32_t from, std::uint32_t to, std::uint32_t cut,
                                 std::uint32_t chunk,
                                 const vision::PrefillVisionWork& vision) noexcept {
    if (cut <= from || cut >= to) {
        return runtime::make_prefill_work(from, to - from, vision.items, vision.patches, chunk);
    }
    runtime::PrefillWork out =
        runtime::make_prefill_work(from, cut - from, vision.items, vision.patches, chunk);
    const runtime::PrefillWork rest = runtime::make_prefill_work(cut, to - cut, 0, 0, chunk);
    out.chunks += rest.chunks;
    out.tokens += rest.tokens;
    out.attention_pairs += rest.attention_pairs;
    return out;
}

void schedule_captures(AdmissionCandidateImpl& admission,
                       std::span<const std::uint32_t> frontiers) {
    if (frontiers.size() > 1 ||
        (!frontiers.empty() && (frontiers.front() != admission.cut ||
                                admission.evidence == SharedCandidateEvidence::None))) {
        throw std::logic_error("Glimmer Program shares a prompt's leading block and nothing else");
    }
    admission.capture = !frontiers.empty();
}

std::uint32_t ProgramImpl::block_limit() const noexcept {
    const SequenceLayout& layout = plan_.layout;
    return layout.context_cache && layout.shared_prefix_tokens != 0 &&
                   layout.image_slots > layout.max_concurrency
               ? layout.image_slots - layout.max_concurrency
               : 0U;
}

std::uint32_t ProgramImpl::cut_of(const PreparedPrompt& prompt) const {
    const PreparedPromptData& data = PreparedPromptAccess::view(prompt);
    const std::uint32_t end        = data.layout.leading_frontier;
    return block_limit() != 0 && data.identity.reusable &&
                   end >= plan_.layout.shared_prefix_tokens && end < data.token_ids.size()
               ? end
               : 0U;
}

std::uint64_t ProgramImpl::service_work(const runtime::RequestPlanSummary& summary,
                                        std::uint32_t cut,
                                        const vision::PrefillVisionWork& vision) const {
    // One scheduler quantum per call over the suffix, at most as many as the narrowest calls make
    // (prompt_call), and per decode round after the prefill's token. A call that reads an image's
    // rows ends where the next image's rows begin (vision::PrefillSession::prepare_chunk), so every
    // image the suffix reads may add one.
    return prompt_work(summary.reusable_prompt_tokens, summary.prompt_tokens, cut,
                       std::min(plan_.layout.prefill_chunk, kSharedPrefillTokens), vision)
               .chunks +
           vision.items +
           (summary.effective_output_tokens == 0 ? 0ULL : summary.effective_output_tokens - 1ULL);
}

RequestBasePlan ProgramImpl::plan_request(const PreparedPrompt& prompt,
                                          const runtime::ResolvedExecutionOptions& options) {
    const std::span<const TokenId> tokens  = prompt.token_ids();
    const std::vector<vision::Item>& items = PreparedPromptAccess::view(prompt).vision_items;
    if (tokens.empty()) { throw std::invalid_argument("prompt must contain tokens"); }
    if (tokens.size() > plan_.layout.capacity) {
        throw std::invalid_argument("prompt exceeds configured context capacity");
    }
    auto base                           = std::make_unique<RequestBasePlanImpl>();
    runtime::RequestPlanSummary& out    = base->summary;
    out.prompt_tokens                   = static_cast<std::uint32_t>(tokens.size());
    out.reusable_prompt_tokens          = 0;
    out.requested_output_tokens         = options.requested_output_tokens;
    const std::uint32_t capacity_output = plan_.layout.capacity - out.prompt_tokens + 1U;
    out.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
    out.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                      ? FinishReason::OutputLimit
                                      : FinishReason::ContextCapacity;
    out.prefix_reuse_path       = PrefixReusePath::Root;
    out.publish_continuation    = plan_.layout.context_cache && options.allow_prefix_reuse &&
                               PreparedPromptAccess::view(prompt).identity.reusable;
    base->cut               = cut_of(prompt);
    base->cut_work          = prompt_work(0, base->cut, 0, plan_.layout.prefill_chunk, {});
    out.service_work_quanta = service_work(out, base->cut, suffix_vision_work(items, 0));
    base->sampling          = options.sampling;
    // A one-token answer is a probe or a warm-up, not a conversation's turn: kept while there is
    // room, it is the first to go.
    if (options.requested_output_tokens <= 1U) {
        base->context_cache.retention = runtime::RetentionClass::Disposable;
    }
    if (plan_.layout.context_cache && options.allow_prefix_reuse &&
        PreparedPromptAccess::view(prompt).identity.reusable) {
        base->digests = vision::prefix_digests(tokens, items);
        const SharedCandidateEvidence evidence =
            leading_evidence(PreparedPromptAccess::view(prompt));
        if (base->cut != 0 && evidence != SharedCandidateEvidence::None) {
            base->context_cache.opportunities.push_back(
                {.kind     = PromptCacheMarkerKind::SharedStablePrefix,
                 .evidence = evidence,
                 .frontier = base->cut});
        }
    }
    return RequestBasePlan(std::move(base));
}

std::vector<float> ProgramImpl::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target) {
    const std::span<const TokenId> tokens = prompt.token_ids();
    if (tokens.size() < 2 || tokens.size() > plan_.layout.capacity || first_target == 0 ||
        first_target >= tokens.size()) {
        throw std::invalid_argument("causal score window is invalid");
    }
    if (!PreparedPromptAccess::view(prompt).vision_items.empty()) {
        throw std::invalid_argument("Glimmer scores text prompts only");
    }
    if (transaction_ ||
        std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& lane) { return lane.occupied; })) {
        throw std::logic_error("causal scoring overlaps an active sequence");
    }
    drop_owners();
    execution_->reset(0);
    // With a page pool lane 0 holds the pages of the scored tokens for the call.
    if (plan_.layout.pool_pages != 0 &&
        !execution_->map_lane(0, static_cast<std::uint32_t>(tokens.size()))) {
        throw std::invalid_argument("causal score window exceeds the KV page pool");
    }
    std::vector<float> out = execution_->score(tokens, first_target);
    if (plan_.layout.pool_pages != 0) { execution_->release(0); }
    return out;
}

runtime::IdentityMaterializationAssessment
ProgramImpl::assessment(const AdmissionCandidateImpl& admission) const {
    const runtime::RequestPlanSummary& summary = admission.summary;
    runtime::IdentityMaterializationAssessment identity;
    identity.physical_status = runtime::MaterializationPhysicalStatus::Feasible;
    // A conversation goes on in the request, a block stays for the next one.
    identity.source_mode = admission.source == AdmissionSource::Block
                               ? runtime::PrivateSourceMode::Retain
                               : runtime::PrivateSourceMode::ConsumeToActive;
    identity.machine_work.remaining_prefill_work =
        prompt_work(summary.reusable_prompt_tokens, summary.prompt_tokens, admission.cut,
                    plan_.layout.prefill_chunk, admission.vision);
    identity.machine_work.reused_prompt_tokens = summary.reusable_prompt_tokens;
    identity.pressure_may_change_machine_work  = false;
    identity.expandable                        = false;
    return identity;
}

const ProgramImpl::Resident*
ProgramImpl::resident_of(const ContinuationHandle& handle) const noexcept {
    return Access::owner(handle) == this && Access::index(handle) == 0
               ? resident_of(Access::epoch(handle))
               : nullptr;
}

const ProgramImpl::Resident* ProgramImpl::resident_of(std::uint64_t generation) const noexcept {
    const auto found =
        std::find_if(residents_.begin(), residents_.end(),
                     [&](const Resident& resident) { return resident.generation == generation; });
    return found != residents_.end() ? &*found : nullptr;
}

ProgramImpl::Resident* ProgramImpl::resident_of(std::uint64_t generation) noexcept {
    return const_cast<Resident*>(std::as_const(*this).resident_of(generation));
}

const ProgramImpl::Resident* ProgramImpl::resident_in(std::uint32_t lane) const noexcept {
    const auto found =
        std::find_if(residents_.begin(), residents_.end(),
                     [&](const Resident& resident) { return resident.lane == lane; });
    return found != residents_.end() ? &*found : nullptr;
}

const ProgramImpl::Block* ProgramImpl::block_of(const SharedPrefixHandle& handle) const noexcept {
    return Access::owner(handle) == this && Access::index(handle) == 0
               ? block_of(Access::epoch(handle))
               : nullptr;
}

const ProgramImpl::Block* ProgramImpl::block_of(std::uint64_t generation) const noexcept {
    const auto found = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& block) {
        return block.generation == generation;
    });
    return found != blocks_.end() ? &*found : nullptr;
}

runtime::LaneId ProgramImpl::admission_lane(const ContinuationHandle* source) const {
    if (const Resident* resumed = source != nullptr ? resident_of(*source) : nullptr;
        resumed != nullptr && resumed->lane) {
        return runtime::LaneId{*resumed->lane};
    }
    // An endpoint in a lane is lost with it, or takes an image: first the lanes without one, then
    // those whose endpoint has an image already, then those whose conversation also has its
    // anchor; the least recent one of a kind.
    std::optional<std::uint32_t> best;
    std::pair<std::uint32_t, std::uint64_t> least;
    for (std::uint32_t lane = 0; lane < lanes_.size(); ++lane) {
        if (lanes_[lane].occupied) { continue; }
        std::pair<std::uint32_t, std::uint64_t> loss{0, 0};
        if (const Resident* resident = resident_in(lane)) {
            loss = {resident->endpoint_image ? 1U : (resident->anchor != 0 ? 2U : 3U),
                    resident->generation};
        }
        if (!best || loss < least) {
            best  = lane;
            least = loss;
        }
    }
    if (!best) { throw std::logic_error("Glimmer Program has no free lane"); }
    return runtime::LaneId{*best};
}

void ProgramImpl::drop_resident(std::uint64_t generation) noexcept {
    Resident* resident = resident_of(generation);
    if (resident == nullptr) { return; }
    execution_->free_pages(std::move(resident->pages));
    free_image(resident->anchor_image);
    free_image(resident->endpoint_image);
    residents_.erase(residents_.begin() + (resident - residents_.data()));
}

void ProgramImpl::drop_block(std::uint64_t generation) noexcept {
    const auto found = std::find_if(blocks_.begin(), blocks_.end(), [&](const Block& block) {
        return block.generation == generation;
    });
    if (found == blocks_.end()) { return; }
    execution_->free_pages(std::move(found->pages));
    free_image(found->image);
    blocks_.erase(found);
}

void ProgramImpl::drop_owners() noexcept {
    while (!residents_.empty()) { drop_resident(residents_.back().generation); }
    while (!blocks_.empty()) { drop_block(blocks_.back().generation); }
}

std::uint32_t ProgramImpl::take_image() {
    if (free_images_.empty()) {
        const auto twice =
            std::find_if(residents_.begin(), residents_.end(), [](const Resident& resident) {
                return resident.lane && resident.endpoint_image;
            });
        if (twice != residents_.end()) { free_image(twice->endpoint_image); }
    }
    if (free_images_.empty()) { throw std::logic_error("Glimmer Program: no free state image"); }
    const std::uint32_t image = free_images_.back();
    free_images_.pop_back();
    return image;
}

void ProgramImpl::free_image(std::optional<std::uint32_t>& image) noexcept {
    if (image) { free_images_.push_back(*image); } // reserved for every image
    image.reset();
}

std::uint32_t ProgramImpl::obtainable_images() const noexcept {
    std::uint32_t running = 0;
    for (const Lane& lane : lanes_) { running += lane.anchor_image ? 1U : 0U; }
    return plan_.layout.image_slots - running;
}

CheckpointSummary ProgramImpl::checkpoint(std::span<const TokenId> tokens,
                                          const std::vector<vision::Item>& items,
                                          runtime::CheckpointKind kind,
                                          std::uint32_t ordinal) const {
    const auto frontier                     = static_cast<std::uint32_t>(tokens.size());
    const vision::PrefillVisionWork rebuilt = vision::rebuild_work(items, frontier);
    CheckpointSummary out;
    out.ref   = runtime::CheckpointRef{.kind = kind, .frontier = frontier, .ordinal = ordinal};
    out.scope = kind == runtime::CheckpointKind::SharedStablePrefix
                    ? runtime::CheckpointScope::Shared
                    : runtime::CheckpointScope::Private;
    out.shortlist_key = PrefixShortlistKey{.digests  = vision::prefix_digests(tokens, items).back(),
                                           .frontier = frontier,
                                           .identity_tag = kPrefixIdentityTag};
    out.state_residency = runtime::ReplicaResidency::DeviceOnly;
    out.required_kv =
        TargetKVRequirement{.main_frontier = frontier, .main_pages = pages_of(frontier)};
    out.rebuild_work = runtime::make_prefill_work(0, frontier, rebuilt.items, rebuilt.patches,
                                                  plan_.layout.prefill_chunk);
    return out;
}

ContinuationSummary ProgramImpl::resident_summary(const Resident& resident) const {
    const std::span<const TokenId> tokens = resident.tokens;
    ContinuationSummary out;
    if (resident.endpoint()) {
        out.endpoint =
            checkpoint(tokens, resident.vision_items, runtime::CheckpointKind::SessionEndpoint, 0);
    }
    if (resident.anchor != 0) {
        out.long_anchors.push_back(checkpoint(tokens.first(resident.anchor), resident.vision_items,
                                              runtime::CheckpointKind::LongAnchor, 1));
    }
    return out;
}

template <class Leaves>
bool ProgramImpl::stays_used(std::uint64_t block, Leaves&& leaves) const {
    return (block_of(block) != nullptr && !leaves(block)) ||
           std::any_of(
               lanes_.begin(), lanes_.end(),
               [&](const Lane& lane) { return lane.occupied && lane.block.block == block; }) ||
           std::any_of(residents_.begin(), residents_.end(), [&](const Resident& resident) {
               return resident.block.block == block && !leaves(resident.generation);
           });
}

template <class Leaves>
std::uint64_t ProgramImpl::freed_pages(Leaves&& leaves) const {
    std::uint64_t out = 0;
    for (const Block& block : blocks_) {
        if (leaves(block.generation) && !stays_used(block.generation, leaves)) {
            out += block.pages.size();
        }
    }
    for (auto resident = residents_.begin(); resident != residents_.end(); ++resident) {
        if (!leaves(resident->generation)) { continue; }
        const BlockUse& use = resident->block;
        out += resident->pages.size() - use.pages;
        // The pages of a block that is gone: once, for the first of the conversations that hold
        // them.
        const bool counted =
            use.block == 0 || block_of(use.block) != nullptr ||
            std::any_of(residents_.begin(), resident, [&](const Resident& earlier) {
                return earlier.block.block == use.block && leaves(earlier.generation);
            });
        if (!counted && !stays_used(use.block, leaves)) { out += use.pages; }
    }
    return out;
}

ProgramImpl::Room ProgramImpl::room(std::span<const ResidentClaim> claims,
                                    std::optional<std::uint32_t> lane, std::uint64_t source) const {
    const auto action_of = [&](std::uint64_t generation) {
        const auto claim =
            std::find_if(claims.begin(), claims.end(),
                         [&](const ResidentClaim& item) { return item.generation == generation; });
        return claim != claims.end() ? claim->action : ResidentAction::Keep;
    };
    const auto leaves = [&](std::uint64_t generation) {
        return action_of(generation) == ResidentAction::Evict;
    };
    Room out{.pages  = execution_->pool_free_pages() + freed_pages(leaves),
             .images = free_images_.size()};
    for (const Resident& resident : residents_) {
        if (resident.generation == source) { continue; }
        // An endpoint in another lane stays there and needs no image; one in the lane that is
        // taken moves to an image.
        const bool stays = resident.lane && resident.lane != lane;
        switch (action_of(resident.generation)) {
        case ResidentAction::Keep:
            if (stays) {
                out.images += resident.endpoint_image ? 1U : 0U;
            } else {
                out.moving += resident.lane && !resident.endpoint_image ? 1U : 0U;
            }
            break;
        case ResidentAction::Reduce:
            out.images += stays ? resident.images() : (resident.endpoint_image ? 1U : 0U);
            break;
        case ResidentAction::Evict:
            out.images += resident.images();
            break;
        }
    }
    for (const Block& block : blocks_) {
        if (leaves(block.generation)) {
            ++out.images;
        } else {
            ++out.blocks;
        }
    }
    return out;
}

AdmissionFit ProgramImpl::fit(const AdmissionCandidateImpl& admission) const {
    AdmissionFit out;
    out.lane_free = !lanes_.at(admission.destination.value).occupied;
    if (plan_.layout.pool_pages == 0) { return out; }
    out.needed_pages = pages_of(admission_positions(admission.summary));
    Room room =
        this->room(admission.claims, admission.destination.value, admission.source_generation);
    // The request takes over the pages and the images of the conversation it continues, and maps
    // the full pages of the block it starts from.
    if (admission.source == AdmissionSource::Block) {
        const Block* source = block_of(admission.source_generation);
        if (source == nullptr) { throw std::logic_error("admission source is stale"); }
        room.pages += source->pages.size();
    } else if (admission.source != AdmissionSource::Root) {
        const Resident* source = resident_of(admission.source_generation);
        if (source == nullptr) { throw std::logic_error("admission source is stale"); }
        room.pages += source->pages.size();
        room.images += source->images();
    }
    // The prompt anchor's image; a request that would wait for another's is admitted without.
    const std::uint32_t anchor =
        admission.summary.publish_continuation && obtainable_images() > 0 ? 1U : 0U;
    out.missing_pages  = missing(out.needed_pages + reserved_pages(), room.pages);
    out.missing_images = missing(anchor + room.moving, room.images);
    return out;
}

AdmissionFit ProgramImpl::fit(const CapturePressureCandidateImpl& capture) const {
    const Lane& lane = lanes_.at(capture.lane);
    AdmissionFit out;
    out.lane_free = lane.occupied && lane.offer != 0 && lane.offer == capture.offer;
    std::vector<ResidentClaim> claims = capture.claims;
    if (capture.replacement != 0) {
        claims.push_back({.generation = capture.replacement, .action = ResidentAction::Evict});
    }
    // One image, and one block more that leaves every lane its own. Its pages are the lane's.
    const Room room    = this->room(claims, std::nullopt, 0);
    out.missing_images = missing(1U, room.images) + missing(room.blocks + 1U, block_limit());
    return out;
}

std::optional<AdmissionCandidate> ProgramImpl::inspect_admission(
    const PreparedPrompt& prompt, const RequestBasePlan& base, runtime::LaneId destination,
    const ContinuationHandle* source, const SharedPrefixHandle* shared_source,
    std::optional<runtime::CheckpointRef> checkpoint, bool retain_source) {
    if (base.impl_ == nullptr || prompt.token_ids().size() != base.summary().prompt_tokens) {
        throw std::logic_error("admission plan does not match its prompt");
    }
    if (destination.value >= lanes_.size()) {
        throw std::logic_error("admission destination lane is out of range");
    }
    auto candidate                         = std::make_unique<AdmissionCandidateImpl>();
    candidate->summary                     = base.summary();
    candidate->destination                 = destination;
    candidate->sampling                    = base.impl_->sampling;
    candidate->cut                         = base.impl_->cut;
    const std::vector<vision::Item>& items = PreparedPromptAccess::view(prompt).vision_items;
    // From `source` of owner `generation`, whose first `frontier` tokens the prompt reuses.
    const auto start_from = [&](AdmissionSource kind, std::uint64_t generation,
                                std::uint32_t frontier, PrefixReusePath path) {
        candidate->source            = kind;
        candidate->source_generation = generation;
        candidate->frontier          = frontier;
        candidate->vision            = suffix_vision_work(items, frontier);
        candidate->summary.reusable_prompt_tokens =
            std::min(frontier, candidate->summary.prompt_tokens - 1U);
        candidate->summary.prefix_reuse_path = path;
        candidate->summary.service_work_quanta =
            service_work(candidate->summary, candidate->cut, candidate->vision);
    };
    if (!base.impl_->context_cache.opportunities.empty()) {
        candidate->evidence = base.impl_->context_cache.opportunities.front().evidence;
    }
    const bool lane_free = !lanes_[destination.value].occupied;
    // What does not fit beside the other conversations and blocks may fit once some of them are
    // reduced or evicted (begin_pressure_planning); without any it waits.
    const auto assess = [&] {
        candidate->identity = assessment(*candidate);
        if (fit(*candidate).feasible()) { return; }
        const auto other = [&](std::uint64_t generation) {
            return generation != candidate->source_generation;
        };
        const bool others =
            std::any_of(residents_.begin(), residents_.end(),
                        [&](const Resident& resident) { return other(resident.generation); }) ||
            std::any_of(blocks_.begin(), blocks_.end(),
                        [&](const Block& block) { return other(block.generation); });
        candidate->identity.physical_status = runtime::MaterializationPhysicalStatus::Infeasible;
        candidate->identity.expandable      = lane_free && others;
    };
    if (source == nullptr && shared_source == nullptr && !checkpoint) {
        candidate->vision = suffix_vision_work(items, 0);
        assess();
        return AdmissionCandidate(std::move(candidate));
    }
    if (retain_source || !checkpoint || base.impl_->digests.empty() || !lane_free) {
        return std::nullopt;
    }
    const std::span<const TokenId> tokens = prompt.token_ids();
    if (shared_source != nullptr) {
        // A block serves the prompts whose own leading block it is: they read on from its end with
        // the chunks they would have from the root.
        const Block* block = block_of(*shared_source);
        if (block == nullptr || candidate->cut == 0 || block->tokens.size() != candidate->cut ||
            checkpoint->kind != runtime::CheckpointKind::SharedStablePrefix ||
            checkpoint->frontier != candidate->cut ||
            !std::equal(block->tokens.begin(), block->tokens.end(), tokens.begin())) {
            return std::nullopt;
        }
        start_from(AdmissionSource::Block, block->generation, candidate->cut,
                   PrefixReusePath::SharedStablePrefix);
        assess();
        return AdmissionCandidate(std::move(candidate));
    }
    // A kept conversation is consumed by the request that continues it.
    const Resident* resident = source != nullptr ? resident_of(*source) : nullptr;
    if (resident == nullptr) { return std::nullopt; }
    const std::uint32_t frontier = checkpoint->frontier;
    AdmissionSource kind         = AdmissionSource::Root;
    if (checkpoint->kind == runtime::CheckpointKind::SessionEndpoint &&
        (resident->lane == destination.value || resident->endpoint_image) &&
        frontier == resident->executed()) {
        kind = AdmissionSource::Endpoint;
    } else if (checkpoint->kind == runtime::CheckpointKind::LongAnchor &&
               checkpoint->ordinal == 1 && resident->anchor != 0 && frontier == resident->anchor) {
        kind = AdmissionSource::Anchor;
    } else {
        return std::nullopt;
    }
    // The whole prompt again needs what followed its last token.
    const bool again =
        frontier == tokens.size() && frontier > 1U && resident->end.frontier == frontier;
    if (frontier == 0 || (frontier >= tokens.size() && !again) ||
        !std::equal(tokens.begin(), tokens.begin() + frontier, resident->tokens.begin()) ||
        !vision::same_covered_items(items, resident->vision_items, frontier)) {
        return std::nullopt;
    }
    start_from(kind, resident->generation, frontier,
               kind == AdmissionSource::Endpoint ? PrefixReusePath::PrivateEndpoint
                                                 : PrefixReusePath::PrivateLongAnchor);
    assess();
    return AdmissionCandidate(std::move(candidate));
}

std::vector<PressurePlanningSessionImpl::Owner>
ProgramImpl::pressure_owners(std::span<const ContinuationHandle* const> private_owners,
                             std::span<const runtime::PlanningOwnerId> private_owner_ids,
                             std::span<const SharedPrefixHandle* const> shared_owners,
                             std::span<const runtime::PlanningOwnerId> shared_owner_ids) const {
    if (private_owners.size() != private_owner_ids.size() ||
        shared_owners.size() != shared_owner_ids.size()) {
        throw std::logic_error("Glimmer pressure planning inputs are invalid");
    }
    using Checkpoint = PressurePlanningSessionImpl::Owner::Checkpoint;
    // The prefill of tokens [from, to), with the images of `items` that end among them.
    const auto prefill = [&](const std::vector<vision::Item>& items, std::uint32_t from,
                             std::uint32_t to) {
        const vision::PrefillVisionWork before = vision::rebuild_work(items, from);
        const vision::PrefillVisionWork all    = vision::rebuild_work(items, to);
        return Checkpoint::Recovery{
            {.prefill = runtime::make_prefill_work(from, to - from, all.items - before.items,
                                                   all.patches - before.patches,
                                                   plan_.layout.prefill_chunk)}};
    };
    const Checkpoint::Recovery kept{{}};
    std::vector<PressurePlanningSessionImpl::Owner> owners;
    owners.reserve(private_owners.size() + shared_owners.size());
    for (std::size_t i = 0; i < private_owners.size(); ++i) {
        const Resident* resident = resident_of(*private_owners[i]);
        if (resident == nullptr) {
            throw std::logic_error("pressure owner is not a kept conversation");
        }
        PressurePlanningSessionImpl::Owner owner;
        owner.id         = private_owner_ids[i];
        owner.generation = resident->generation;
        owner.lane       = resident->lane;
        // The checkpoints of resident_summary(). While the block they start with lives, a lost one
        // is read again from its end.
        const Block* block = block_of(resident->block.block);
        owner.block        = block != nullptr ? block->generation : 0U;
        const auto& items  = resident->vision_items;
        const auto lost    = [&](std::uint32_t to) {
            return prefill(items, block != nullptr ? std::uint32_t(block->tokens.size()) : 0U, to);
        };
        if (resident->endpoint()) {
            owner.checkpoints.push_back(
                {.ref           = {.kind     = runtime::CheckpointKind::SessionEndpoint,
                                   .frontier = resident->executed()},
                 .from_anchor   = prefill(items, resident->anchor, resident->executed()),
                 .from_endpoint = kept,
                 .from_block    = lost(resident->executed()),
                 .from_root     = prefill(items, 0, resident->executed())});
        }
        if (resident->anchor != 0) {
            owner.checkpoints.push_back({.ref = {.kind     = runtime::CheckpointKind::LongAnchor,
                                                 .frontier = resident->anchor,
                                                 .ordinal  = 1},
                                         .from_anchor   = kept,
                                         .from_endpoint = prefill(items, 0, resident->anchor),
                                         .from_block    = lost(resident->anchor),
                                         .from_root     = prefill(items, 0, resident->anchor)});
        }
        owners.push_back(std::move(owner));
    }
    for (std::size_t i = 0; i < shared_owners.size(); ++i) {
        const Block* block = block_of(*shared_owners[i]);
        if (block == nullptr) {
            throw std::logic_error("pressure owner is not a kept shared block");
        }
        const auto end = static_cast<std::uint32_t>(block->tokens.size());
        PressurePlanningSessionImpl::Owner owner;
        owner.id         = shared_owner_ids[i];
        owner.generation = block->generation;
        owner.shared     = true;
        owner.checkpoints.push_back(
            {.ref       = {.kind = runtime::CheckpointKind::SharedStablePrefix, .frontier = end},
             .from_root = prefill({}, 0, end)});
        owners.push_back(std::move(owner));
    }
    return owners;
}

std::unique_ptr<PressurePlanningSessionImpl>
ProgramImpl::begin_pressure_planning(std::span<const AdmissionCandidate* const> candidates,
                                     std::span<const runtime::PlanningCandidateId> candidate_ids,
                                     std::span<const ContinuationHandle* const> private_owners,
                                     std::span<const runtime::PlanningOwnerId> private_owner_ids,
                                     std::span<const SharedPrefixHandle* const> shared_owners,
                                     std::span<const runtime::PlanningOwnerId> shared_owner_ids) {
    if (candidates.size() != candidate_ids.size()) {
        throw std::logic_error("Glimmer pressure planning inputs are invalid");
    }
    return std::make_unique<PressurePlanningSessionImpl>(
        *this, candidates, candidate_ids,
        pressure_owners(private_owners, private_owner_ids, shared_owners, shared_owner_ids));
}

std::vector<runtime::CheckpointRecoveryAlternativeWork>
ProgramImpl::checkpoint_recovery_work(const ContinuationHandle& owner,
                                      runtime::CheckpointRef) const {
    if (resident_of(owner) == nullptr) { throw std::logic_error("checkpoint owner is stale"); }
    // A kept checkpoint resumes with at most a device copy of its image, far below one prefill
    // chunk.
    return {runtime::CheckpointRecoveryAlternativeWork{}};
}

std::vector<runtime::CheckpointRecoveryAlternativeWork>
ProgramImpl::checkpoint_recovery_work(const SharedPrefixHandle& owner) const {
    if (block_of(owner) == nullptr) { throw std::logic_error("checkpoint owner is stale"); }
    return {runtime::CheckpointRecoveryAlternativeWork{}};
}

ReleaseResult ProgramImpl::release_continuation(ContinuationHandle&& continuation) noexcept {
    const Resident* resident = resident_of(continuation);
    if (resident == nullptr) { return {}; }
    drop_resident(resident->generation);
    Access::consume(continuation);
    bump_revision();
    return {.status = runtime::ConsumeStatus::Consumed};
}

ReleaseResult ProgramImpl::release_shared_prefix(SharedPrefixHandle&& shared) noexcept {
    const Block* block = block_of(shared);
    if (block == nullptr) { return {}; }
    drop_block(block->generation);
    Access::consume(shared);
    bump_revision();
    return {.status = runtime::ConsumeStatus::Consumed};
}

std::optional<AdmissionCandidate> ProgramImpl::seal_identity(const AdmissionCandidate& candidate,
                                                             runtime::FinalScheduleIntent intent) {
    if (candidate.impl_ == nullptr) { throw std::logic_error("admission candidate is empty"); }
    if (candidate.impl_->identity.physical_status !=
            runtime::MaterializationPhysicalStatus::Feasible ||
        !fit(*candidate.impl_).feasible()) {
        return std::nullopt;
    }
    auto sealed = std::make_unique<AdmissionCandidateImpl>(*candidate.impl_);
    schedule_captures(*sealed, intent.shared_capture_frontiers);
    return AdmissionCandidate(std::move(sealed));
}

runtime::ContextTransactionReserveStatus
ProgramImpl::start_resource_transaction(AdmissionCandidate&& admission, PreparedPrompt&& prompt,
                                        runtime::CancellationFlagView cancellation) {
    if (has_context_transaction()) {
        throw std::logic_error("Glimmer Program already has a transaction");
    }
    if (admission.impl_ == nullptr || !prompt ||
        prompt.token_ids().size() != admission.impl_->summary.prompt_tokens) {
        throw std::logic_error("resource plan does not match its prompt");
    }
    if (cancellation.requested()) { return runtime::ContextTransactionReserveStatus::Aborted; }
    const AdmissionCandidateImpl& plan = *admission.impl_;
    const runtime::LaneId lane         = plan.destination;
    const bool sourced =
        plan.source == AdmissionSource::Root ||
        (plan.source == AdmissionSource::Block ? block_of(plan.source_generation) != nullptr
                                               : resident_of(plan.source_generation) != nullptr);
    const bool stale = !sourced || !claimable(plan.claims);
    if (lane.value >= lanes_.size() || stale || !fit(plan).feasible()) {
        return runtime::ContextTransactionReserveStatus::Aborted;
    }
    transaction_.emplace(OpenMaterialization{
        .lane      = lane,
        .admission = plan,
        .prompt    = std::move(prompt),
    });
    bump_revision();
    return runtime::ContextTransactionReserveStatus::Reserved;
}

bool ProgramImpl::claimable(std::span<const ResidentClaim> claims) const noexcept {
    return std::all_of(claims.begin(), claims.end(), [&](const ResidentClaim& claim) {
        return resident_of(claim.generation) != nullptr ||
               (claim.action == ResidentAction::Evict && block_of(claim.generation) != nullptr);
    });
}

void ProgramImpl::apply_claims(std::span<const ResidentClaim> claims,
                               std::optional<std::uint32_t> lane, bool commit,
                               std::vector<MaterializationVictimResult>& victims,
                               std::vector<MaterializationSharedVictimResult>& shared_victims) {
    for (const ResidentClaim& claim : claims) {
        if (block_of(claim.generation) != nullptr) {
            MaterializationSharedVictimResult& victim = shared_victims.emplace_back(
                MaterializationSharedVictimResult{.owner = claim.owner});
            if (!commit) { continue; }
            victim.pressure_committed = true;
            victim.disposition        = runtime::VictimDisposition::Evicted;
            drop_block(claim.generation);
            continue;
        }
        MaterializationVictimResult& victim =
            victims.emplace_back(MaterializationVictimResult{.owner = claim.owner});
        if (!commit) { continue; }
        victim.pressure_committed = true;
        if (claim.action == ResidentAction::Evict) {
            victim.disposition = runtime::VictimDisposition::Evicted;
            drop_resident(claim.generation);
            continue;
        }
        Resident& resident = *resident_of(claim.generation);
        if (resident.lane && resident.lane != lane) {
            free_image(resident.anchor_image);
            resident.anchor = 0;
            resident.end    = {};
        } else {
            free_image(resident.endpoint_image);
            resident.lane.reset();
        }
        victim.final_summary = resident_summary(resident);
    }
}

ContextTransactionProgress
ProgramImpl::progress_context_transaction(runtime::CancellationFlagView cancellation) {
    if (capture_ && !capture_->published) { return progress_capture(cancellation); }
    if (!transaction_ || transaction_->published) {
        throw std::logic_error("Glimmer Program has no progressable transaction");
    }
    OpenMaterialization& open          = *transaction_;
    const AdmissionCandidateImpl& plan = open.admission;
    const bool from_block              = plan.source == AdmissionSource::Block;
    MaterializationResult result;
    if (from_block) {
        result.shared_source.emplace(); // the block stays as it is
    } else if (plan.source != AdmissionSource::Root) {
        result.source = MaterializationSourceResult{.mode = runtime::PrivateSourceMode::Retain};
    }
    // The transaction was reserved with everything it needs (fit()): nothing below runs short.
    const std::uint32_t index    = open.lane.value;
    const std::uint32_t frontier = plan.frontier;
    const bool commit            = !cancellation.requested();
    // The images the prefill reads past the reused tokens, encoded as its chunks reach them.
    const PreparedPromptData& data = PreparedPromptAccess::view(open.prompt);
    std::unique_ptr<VisionPrefill> vision_prefill;
    if (std::vector<vision::UseSpan> uses = vision::suffix_uses(data.vision_items, frontier, false);
        commit && !uses.empty()) {
        vision_prefill = std::make_unique<VisionPrefill>(
            VisionPrefill{.items = data.vision_items, .payloads = data.media_payloads});
        vision_prefill->session =
            execution_->start_vision(vision_prefill->items, vision_prefill->payloads,
                                     data.token_ids.size(), std::move(uses));
    }
    apply_claims(plan.claims, index, commit, result.victims, result.shared_victims);
    if (!commit) {
        result.status = runtime::ContextTransactionStatus::Aborted;
        return result;
    }
    const Block* block = from_block ? block_of(plan.source_generation) : nullptr;
    Resident* source =
        plan.source == AdmissionSource::Endpoint || plan.source == AdmissionSource::Anchor
            ? resident_of(plan.source_generation)
            : nullptr;
    // The source resumes from one of its checkpoints, the endpoint in its lane when it is still
    // there; the image of the other is free, and may take the endpoint that another conversation
    // still has in the lane.
    bool in_place = false;
    if (plan.source == AdmissionSource::Endpoint) {
        free_image(source->anchor_image);
        in_place = source->lane == index;
    } else if (plan.source == AdmissionSource::Anchor) {
        free_image(source->endpoint_image);
    }
    if (source != nullptr) { source->lane.reset(); }
    for (Resident& resident : residents_) {
        if (resident.lane != index) { continue; }
        if (!resident.endpoint_image) {
            const std::uint32_t image = take_image();
            execution_->save_image(index, image);
            resident.endpoint_image = image;
        }
        resident.lane.reset();
    }
    const bool takes_anchor = plan.summary.publish_continuation && obtainable_images() > 0;
    BlockUse shared;
    PromptEnd end;
    if (block != nullptr) {
        execution_->restore_image(index, *block->image);
        execution_->attach_shared(index, block->pages);
        shared = block->use();
    } else if (source == nullptr) {
        execution_->reset(index);
    } else {
        shared = source->block;
        if (in_place) {
            execution_->resume(index);
        } else {
            execution_->restore_image(index, plan.source == AdmissionSource::Anchor
                                                 ? *source->anchor_image
                                                 : *source->endpoint_image);
        }
        execution_->attach_pages(index, std::move(source->pages));
        if (frontier == plan.summary.prompt_tokens) { end = std::move(source->end); }
        drop_resident(source->generation);
    }
    std::uint32_t kv_pages = 0;
    if (plan_.layout.pool_pages != 0) {
        const std::uint32_t positions = admission_positions(plan.summary);
        if (!execution_->map_lane(index, positions)) {
            throw std::logic_error("Glimmer Program: an admitted request misses its KV pages");
        }
        kv_pages = pages_of(positions);
    }
    if (block != nullptr && frontier % plan_.layout.page_tokens != 0) {
        execution_->restore_page(index, frontier / plan_.layout.page_tokens, *block->image);
    }
    Lane& lane                            = lanes_.at(index);
    const std::span<const TokenId> prompt = open.prompt.token_ids();
    lane                                  = Lane{};
    lane.occupied                         = true;
    lane.epoch                            = next_epoch_++;
    lane.tokens.assign(prompt.begin(), prompt.end());
    lane.tokens.reserve(prompt.size() + plan.summary.effective_output_tokens);
    lane.prompt_tokens  = static_cast<std::uint32_t>(prompt.size());
    lane.prefilled      = plan.summary.reusable_prompt_tokens;
    lane.executed       = frontier;
    lane.reused         = plan.summary.reusable_prompt_tokens;
    lane.end            = std::move(end);
    lane.path           = plan.summary.prefix_reuse_path;
    lane.summary        = plan.summary;
    lane.sampling       = plan.sampling;
    lane.kv_pages       = kv_pages;
    lane.block          = shared;
    lane.cut            = plan.cut;
    lane.capture        = plan.capture && frontier < plan.cut && shared.block == 0;
    lane.evidence       = plan.evidence;
    lane.vision_items   = data.vision_items;
    lane.vision_prefill = std::move(vision_prefill);
    if (takes_anchor) { lane.anchor_image = take_image(); }
    if (const std::uint32_t K = most_drafts(); K > 0) {
        lane.speculative =
            SpeculativeStats{.backend               = plan_.layout.draft_backend,
                             .enabled               = true,
                             .draft_window          = K,
                             .accepted_per_position = std::vector<std::uint64_t>(K, 0)};
    }
    lane.started     = Clock::now();
    open.published   = true;
    result.status    = runtime::ContextTransactionStatus::Published;
    result.published = StartResult{.sequence = handle_of(index)};
    if (result.source) { result.source->mode = runtime::PrivateSourceMode::ConsumeToActive; }
    bump_revision();
    return result;
}

void ProgramImpl::finalize_context_transaction() noexcept {
    transaction_.reset();
    capture_.reset();
}

bool ProgramImpl::has_context_transaction() const noexcept {
    return transaction_.has_value() || capture_.has_value();
}

const ProgramImpl::Lane* ProgramImpl::lane_of(const CaptureOffer& offer) const noexcept {
    if (Access::owner(offer) != this) { return nullptr; }
    const std::uint32_t index = Access::lane(offer).value;
    if (index >= lanes_.size()) { return nullptr; }
    const Lane& lane = lanes_[index];
    return lane.occupied && lane.epoch == Access::epoch(offer) && lane.offer != 0 &&
                   lane.offer == Access::id(offer)
               ? &lane
               : nullptr;
}

bool ProgramImpl::shared_capture_matches(const CaptureOffer& offer,
                                         const SharedPrefixHandle& shared) const {
    const Lane* lane   = lane_of(offer);
    const Block* block = block_of(shared);
    return lane != nullptr && block != nullptr && block->tokens.size() == lane->prefilled &&
           std::equal(block->tokens.begin(), block->tokens.end(), lane->tokens.begin());
}

CaptureAssessment ProgramImpl::inspect_capture(const CaptureOffer& offer,
                                               const SharedPrefixHandle* exact_shared,
                                               const SharedPrefixHandle* replacement,
                                               bool permit_shared_publication) const {
    const Lane* lane = lane_of(offer);
    if (lane == nullptr) { throw std::logic_error("capture offer is stale"); }
    const Block* replaced = replacement != nullptr ? block_of(*replacement) : nullptr;
    if ((exact_shared != nullptr &&
         (replacement != nullptr || !shared_capture_matches(offer, *exact_shared))) ||
        (replacement != nullptr && replaced == nullptr)) {
        throw std::logic_error("capture sharing or replacement is invalid");
    }
    const CheckpointSummary end =
        checkpoint(std::span<const TokenId>(lane->tokens).first(lane->prefilled), {},
                   runtime::CheckpointKind::SharedStablePrefix, 0);
    auto details       = std::make_shared<CaptureAssessmentImpl>();
    details->candidate = {.lane        = Access::lane(offer).value,
                          .offer       = lane->offer,
                          .replacement = replaced != nullptr ? replaced->generation : 0U};
    CaptureAssessment out;
    out.shortlist_key          = end.shortlist_key;
    out.shared_evidence        = lane->evidence;
    out.protected_rebuild_work = end.rebuild_work;
    // Starting from the block costs a device copy of its image, as a kept checkpoint does.
    out.projected_recovery_work = {runtime::CheckpointRecoveryAlternativeWork{}};
    out.frontier                = lane->prefilled;
    out.publishes_shared        = permit_shared_publication && exact_shared == nullptr;
    out.physically_feasible     = !out.publishes_shared || fit(details->candidate).feasible();
    out.implementation          = std::move(details);
    return out;
}

std::unique_ptr<PressurePlanningSessionImpl> ProgramImpl::begin_capture_pressure_planning(
    const CaptureAssessment& assessment, std::span<const ContinuationHandle* const> private_owners,
    std::span<const runtime::PlanningOwnerId> private_owner_ids,
    std::span<const SharedPrefixHandle* const> shared_owners,
    std::span<const runtime::PlanningOwnerId> shared_owner_ids) {
    if (assessment.implementation == nullptr || !assessment.publishes_shared) {
        throw std::logic_error("Glimmer pressure: the capture publishes nothing");
    }
    return std::make_unique<PressurePlanningSessionImpl>(
        *this, assessment.implementation->candidate,
        pressure_owners(private_owners, private_owner_ids, shared_owners, shared_owner_ids));
}

void ProgramImpl::skip_capture(CaptureOffer&& offer) {
    const Lane* lane = lane_of(offer);
    if (lane == nullptr) { throw std::logic_error("capture offer is stale"); }
    lanes_[std::size_t(lane - lanes_.data())].offer = 0;
    Access::consume(offer);
}

runtime::ContextTransactionReserveStatus
ProgramImpl::reserve_active_capture(CaptureOffer&& offer, const SharedPrefixHandle* replacement,
                                    const CapturePressureCandidateImpl& plan,
                                    runtime::ProgramResourceRevision revision,
                                    runtime::CancellationFlagView cancellation) {
    if (has_context_transaction()) {
        throw std::logic_error("Glimmer Program already has a transaction");
    }
    const Block* replaced = replacement != nullptr ? block_of(*replacement) : nullptr;
    if (lane_of(offer) == nullptr || plan.lane != Access::lane(offer).value ||
        plan.offer != Access::id(offer) || (replacement != nullptr) != (plan.replacement != 0) ||
        (replaced != nullptr ? replaced->generation : 0U) != plan.replacement) {
        throw std::logic_error("capture plan does not match its offer");
    }
    const bool stands = !cancellation.requested() && revision == revision_ &&
                        claimable(plan.claims) && fit(plan).feasible();
    skip_capture(std::move(offer));
    if (!stands) { return runtime::ContextTransactionReserveStatus::Aborted; }
    capture_.emplace(OpenCapture{.plan = plan});
    bump_revision();
    return runtime::ContextTransactionReserveStatus::Reserved;
}

ActiveCaptureResult ProgramImpl::progress_capture(runtime::CancellationFlagView cancellation) {
    const CapturePressureCandidateImpl& plan = capture_->plan;
    ActiveCaptureResult result;
    const bool commit = !cancellation.requested();
    apply_claims(plan.claims, std::nullopt, commit, result.victims, result.shared_victims);
    if (!commit) { return result; } // aborted
    if (plan.replacement != 0) { drop_block(plan.replacement); }
    Lane& lane                  = lanes_.at(plan.lane);
    const std::uint32_t end     = lane.prefilled;
    const std::uint32_t partial = end % plan_.layout.page_tokens;
    const std::uint32_t full    = end / plan_.layout.page_tokens;
    Block block;
    block.generation = next_generation_++;
    block.tokens.assign(lane.tokens.begin(), lane.tokens.begin() + std::ptrdiff_t(end));
    SharedPrefixSummary summary{
        .checkpoint = checkpoint(block.tokens, {}, runtime::CheckpointKind::SharedStablePrefix, 0),
        .active_references = 1};
    blocks_.reserve(blocks_.size() + 1U);
    block.image = take_image();
    execution_->save_image(plan.lane, *block.image);
    if (partial != 0) { execution_->save_page(plan.lane, full, *block.image); }
    block.pages = execution_->share_pages(plan.lane, full);
    lane.block  = block.use();
    result.shared.emplace(
        SharedPrefixPublication{.handle  = Access::make_shared_prefix(this, 0, block.generation),
                                .summary = std::move(summary)});
    blocks_.push_back(std::move(block));
    result.status                         = runtime::ContextTransactionStatus::Published;
    result.capacity_preparation_committed = plan.replacement != 0;
    capture_->published                   = true;
    bump_revision();
    return result;
}

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle sequence,
                                             runtime::ExecutionTiming* failed_timing,
                                             runtime::TokenMaskProvider* masks) {
    constraints_.bind(masks, 1);
    Lane* lane = lane_of(sequence);
    if (lane == nullptr || lane->poisoned || lane->prefilled >= lane->prompt_tokens) {
        throw std::logic_error("prefill sequence is not prefilling");
    }
    const std::uint32_t index = Access::lane(sequence).value;
    // A leading block ends a chunk, whether anybody shares it or not: the request that starts from
    // it reads the rest in the same chunks, and so computes the same bits.
    const bool in_block       = lane->prefilled < lane->cut;
    const std::uint32_t start = in_block ? lane->reused : std::max(lane->reused, lane->cut);
    const std::uint32_t end   = in_block ? lane->cut : lane->prompt_tokens;
    // Wide calls when no other lane is running.
    const bool alone = std::none_of(lanes_.begin(), lanes_.end(), [&](const Lane& other) {
        return &other != lane && other.occupied;
    });
    PromptCall call  = prompt_call(lane->prefilled - start, end - lane->prefilled,
                                   plan_.layout.prefill_chunk, alone);
    if (lane->vision_prefill) {
        // The images cut the calls, and the same ones whatever the other lanes do.
        call.tokens =
            std::min({end - lane->prefilled, plan_.layout.prefill_chunk, kSharedPrefillTokens});
        // Each rank's workspace holds the merged embeddings of one image at a time.
        for (const Lane& other : lanes_) {
            if (&other != lane && other.vision_prefill &&
                other.vision_prefill->session->active_handoff_bytes() != 0) {
                throw std::logic_error("Glimmer prefills the images of one prompt at a time");
            }
        }
    }
    // The prompt asked again: every token has run, and its last one counts as read here.
    const bool again = lane->executed == lane->prompt_tokens;
    const auto begin = Clock::now();
    std::optional<TokenId> selected;
    try {
        // A chunk with an image ends before the next image's rows (PrefillSession::prepare_chunk).
        std::optional<vision::Chunk> images;
        if (lane->vision_prefill) {
            images = lane->vision_prefill->session->prepare_chunk(lane->prefilled, call.tokens);
            call.tokens = call.route_tokens = static_cast<std::uint32_t>(images->length);
        }
        const bool ends = lane->prefilled + call.tokens == lane->prompt_tokens;
        selected =
            again
                ? execution_->choose(lane->end, lane->sampling, constraints_[0])
                : execution_->prefill(
                      index,
                      std::span<const TokenId>(lane->tokens).subspan(lane->prefilled, call.tokens),
                      lane->prefilled, ends ? &lane->sampling : nullptr,
                      images ? &*images : nullptr, constraints_[0],
                      ends && lane->summary.publish_continuation ? &lane->end : nullptr, end,
                      call.route_tokens);
    } catch (...) {
        if (failed_timing != nullptr) {
            failed_timing->device_wait_ns = nanoseconds_between(begin, Clock::now());
        }
        throw;
    }
    const auto finished = Clock::now();
    const bool last     = lane->prefilled + call.tokens == lane->prompt_tokens;
    lane->prefilled += call.tokens;
    lane->executed = lane->prefilled;
    lane->timings.prefill_seconds += seconds_between(begin, finished);
    if (lane->vision_prefill) {
        lane->vision_prefill->session->release_encoded_payloads();
        if (last) {
            // The encode's device time, apart from the prefill's.
            lane->timings.vision_seconds = lane->vision_prefill->session->elapsed_seconds();
            lane->timings.prefill_seconds =
                std::max(0.0, lane->timings.prefill_seconds - lane->timings.vision_seconds);
            lane->vision_prefill.reset();
        }
    }
    if (last && lane->anchor_image) {
        // The prompt anchor: the state after the prompt, before any generated token.
        execution_->save_image(index, *lane->anchor_image);
        lane->anchor = lane->prompt_tokens;
    }

    PrefillProgress progress;
    progress.summary                 = runtime::BeginSummary{.prompt_tokens        = lane->prompt_tokens,
                                                             .reused_prompt_tokens = lane->reused,
                                                             .prefix_reuse_path    = lane->path};
    progress.processed_prompt_tokens = call.tokens;
    progress.complete                = last;
    progress.timing.device_wait_ns   = nanoseconds_between(begin, finished);
    if (lane->capture && lane->prefilled == lane->cut) {
        lane->capture = false;
        lane->offer   = next_offer_++;
        progress.capture.emplace(
            Access::make_capture_offer(this, runtime::LaneId{index}, lane->epoch, lane->offer));
    }
    if (last) {
        if (!selected) { throw std::logic_error("Glimmer prefill selected no token"); }
        pending_                 = Pending{};
        pending_.transaction     = next_transaction_++;
        pending_.tokens[0]       = *selected;
        pending_.row_counts[0]   = 1;
        pending_.prefill[0]      = true;
        const SequenceHandle row = sequence;
        progress.pending.emplace(
            make_pending(std::span<const SequenceHandle>(&row, 1), 1, progress.timing));
    }
    return progress;
}

std::optional<std::uint32_t>
ProgramImpl::speculative_extent(const Lane& lane,
                                const runtime::RoundBudget& budget) const noexcept {
    // A row with forced tokens to execute takes an ordinary step (like the Qwen backends' rows
    // they cannot speculate). Any other row, greedy or sampled, verifies up to K drafts within its
    // token budget (the round licenses at most extent + 1) and with the round's K + 1 positions
    // inside the context. With --adaptive-draft K is the lane's choice of the two blocks, the
    // shorter one near the context's end.
    std::uint32_t K = lane.choice.deep() ? most_drafts() : execution_->draft_tokens();
    if (lane.executed + K + 1U > plan_.layout.capacity) { K = execution_->draft_tokens(); }
    if (K == 0 || !execution_->drafts(std::uint32_t(&lane - lanes_.data()), lane.executed) ||
        lane.tokens.size() != std::size_t(lane.executed) + 1U ||
        lane.executed + K + 1U > plan_.layout.capacity) {
        return std::nullopt;
    }
    return std::min<std::uint32_t>(K, budget.generated_tokens_remaining - 1U);
}

void ProgramImpl::record_round(std::size_t row, Lane& lane, std::uint32_t extent,
                               std::span<const TokenId> licensed) {
    std::copy(licensed.begin(), licensed.end(),
              pending_.tokens.begin() + std::ptrdiff_t(row * pending_.row_stride));
    pending_.row_counts[row]  = static_cast<std::int32_t>(licensed.size());
    pending_.speculative[row] = true;
    pending_.frontier[row]    = lane.executed;
    lane.executed += static_cast<std::uint32_t>(licensed.size());
    SpeculativeStats& stats = lane.speculative;
    const auto accepted     = static_cast<std::uint32_t>(licensed.size()) - 1U;
    stats.rounds += 1;
    stats.drafted_tokens += extent;
    stats.accepted_tokens += accepted;
    speculative_totals_.record(extent, accepted);
    for (std::uint32_t i = 0; i < accepted; ++i) { stats.accepted_per_position[i] += 1; }
}

PendingBatch ProgramImpl::make_pending(std::span<const SequenceHandle> sequences,
                                       std::uint32_t row_stride, runtime::ExecutionTiming timing) {
    PendingBatch batch = Access::make_pending(
        this, pending_.transaction, sequences,
        std::span<const TokenId>(pending_.tokens.data(), sequences.size() * row_stride),
        std::span<const std::int32_t>(pending_.row_counts.data(), sequences.size()), row_stride,
        timing);
    for (std::size_t row = 0; row < sequences.size(); ++row) {
        if (const runtime::RowConstraint* constraint = constraints_[row]) {
            Access::set_constraint_failed(
                batch, row, constraint->dead_end(std::size_t(pending_.row_counts[row])));
        }
    }
    return batch;
}

PendingBatch ProgramImpl::decode(std::span<const SequenceHandle> sequences,
                                 std::span<const runtime::RoundBudget> budgets,
                                 runtime::ExecutionTiming* failed_timing,
                                 runtime::TokenMaskProvider* masks) {
    if (sequences.empty() || sequences.size() != budgets.size() ||
        sequences.size() > kMaximumEngineConcurrency) {
        throw std::logic_error("decode round membership is invalid");
    }
    constraints_.bind(masks, sequences.size());
    pending_              = Pending{};
    pending_.transaction  = next_transaction_++;
    const std::uint32_t K = most_drafts();
    pending_.row_stride   = K + 1U;
    const auto begin      = Clock::now();
    if (sequences.size() > 1) { return decode_rows(sequences, budgets, begin, failed_timing); }
    for (std::size_t row = 0; row < sequences.size(); ++row) {
        Lane* lane = lane_of(sequences[row]);
        if (lane == nullptr || lane->poisoned || lane->prefilled != lane->prompt_tokens ||
            lane->tokens.size() <= lane->prompt_tokens ||
            budgets[row].generated_tokens_remaining == 0) {
            throw std::logic_error("decode sequence is not decodable");
        }
        if (lane->tokens.size() >= plan_.layout.capacity) {
            throw std::logic_error("decode sequence reached its context capacity");
        }
        extend_lane(*lane);
        const auto row_begin = Clock::now();
        TokenId* out         = pending_.tokens.data() + row * pending_.row_stride;
        // --spec auto: the kind of step whose time teaches the step costs; not a round that
        // first catches up after ordinary steps, nor a step over forced tokens.
        const bool chooses = plan_.layout.draft_backend == SpeculativeBackend::Auto;
        // The width of a round, too, is chosen by what the lane's rounds gave and took.
        const bool learns = chooses || plan_.layout.adaptive_drafts > 0;
        std::optional<StepKind> timed;
        const std::uint32_t position = lane->executed;
        try {
            std::optional<std::uint32_t> extent = speculative_extent(*lane, budgets[row]);
            if (extent && chooses && !lane->choice.choose(lane->executed, costs_[0])) {
                extent.reset();
            }
            if (extent) {
                std::uint32_t verified = *extent;
                const RoundRow round{
                    .lane     = Access::lane(sequences[row]).value,
                    .anchor   = lane->tokens.back(),
                    .frontier = lane->executed,
                    .extent   = *extent,
                    .select   = &lane->sampling,
                    .generated =
                        std::span<const TokenId>(lane->tokens).subspan(lane->prompt_tokens),
                    .constraint = constraints_[row],
                    .price      = lane->choice.price(position, costs_[0]),
                    .verified   = &verified};
                const std::vector<TokenId> licensed = execution_->speculate({&round, 1}).front();
                record_round(row, *lane, verified, licensed);
                if (learns) {
                    lane->choice.observe(static_cast<std::uint32_t>(licensed.size()) - 1U);
                    // The cost table's rounds are those of --draft-tokens drafts, all verified.
                    const std::uint32_t full = execution_->draft_tokens();
                    const bool whole =
                        plan_.layout.adaptive_drafts == 0 || (*extent <= full && verified == full);
                    if (!lane->after_steps && whole) { timed = StepKind::Round; }
                    lane->after_steps = false;
                }
            } else {
                if (learns) {
                    if (lane->tokens.size() == std::size_t(lane->executed) + 1U) {
                        timed = StepKind::Ordinary;
                    }
                    lane->after_steps = true;
                }
                out[0] = execution_->decode(
                    Access::lane(sequences[row]).value,
                    std::span<const TokenId>(lane->tokens).subspan(lane->executed), lane->executed,
                    lane->sampling,
                    std::span<const TokenId>(lane->tokens).subspan(lane->prompt_tokens),
                    constraints_[row]);
                lane->executed           = static_cast<std::uint32_t>(lane->tokens.size());
                pending_.row_counts[row] = 1;
                if (K > 0) {
                    lane->speculative.fallback_steps += 1;
                    speculative_totals_.fallback_steps += 1;
                }
            }
        } catch (...) {
            lane->poisoned = true;
            if (failed_timing != nullptr) {
                failed_timing->device_wait_ns = nanoseconds_between(begin, Clock::now());
            }
            throw;
        }
        const double seconds = seconds_between(row_begin, Clock::now());
        lane->timings.decode_seconds += seconds;
        if (timed) { costs_[0].observe(*timed, position, seconds * 1e3); }
    }
    runtime::ExecutionTiming timing;
    timing.device_wait_ns = nanoseconds_between(begin, Clock::now());
    return make_pending(sequences, pending_.row_stride, timing);
}

std::vector<ProgramImpl::StepRow> ProgramImpl::take_round(std::vector<StepRow>& rows) {
    const std::uint32_t most = execution_->draft_tokens();
    const auto drafts        = [&] { return speculative::round_drafts(most, rows.size()); };
    if (drafts() == 0) { return {}; }
    // A row whose context ends within the round's K + 1 positions steps apart; the others may then
    // verify more drafts each, which ends the context of another row sooner.
    std::vector<StepRow> apart;
    const auto ends = [&](const StepRow& row) {
        return row.lane->executed + drafts() + 1U > plan_.layout.capacity;
    };
    for (auto found = std::find_if(rows.begin(), rows.end(), ends); found != rows.end();
         found      = std::find_if(rows.begin(), rows.end(), ends)) {
        apart.push_back(*found);
        rows.erase(found);
    }
    std::uint32_t verified = 0;
    for (StepRow& row : rows) {
        const bool covered = execution_->drafts(row.index, row.lane->executed);
        row.extent         = covered ? std::min(drafts(), row.remaining - 1U) : 0U;
        verified += row.extent;
    }
    bool drafted = verified > 0;
    if (drafted && plan_.layout.draft_backend == SpeculativeBackend::Auto) {
        std::vector<DrafterChoice::Row> choices;
        std::uint64_t positions = 0;
        for (const StepRow& row : rows) {
            choices.push_back({&row.lane->choice, row.extent});
            positions += row.lane->executed;
        }
        drafted = DrafterChoice::choose(choices, std::uint32_t(positions / rows.size()),
                                        costs_.at(rows.size() - 1U));
    }
    std::vector<StepRow> round = drafted ? std::exchange(rows, {}) : std::vector<StepRow>{};
    rows.insert(rows.end(), apart.begin(), apart.end());
    return round;
}

void ProgramImpl::draft_together(std::span<const StepRow> rows) {
    const bool chooses = plan_.layout.draft_backend == SpeculativeBackend::Auto;
    std::vector<RoundRow> round;
    std::uint64_t positions = 0;
    bool timed              = chooses; // not a round that first catches up after ordinary steps
    for (const StepRow& row : rows) {
        const Lane& lane = *row.lane;
        round.push_back({.lane       = row.index,
                         .anchor     = lane.tokens.back(),
                         .frontier   = lane.executed,
                         .extent     = row.extent,
                         .select     = &lane.sampling,
                         .generated  = std::span(lane.tokens).subspan(lane.prompt_tokens),
                         .constraint = constraints_[row.row]});
        positions += lane.executed;
        timed = timed && !lane.after_steps;
    }
    const auto begin                                 = Clock::now();
    const std::vector<std::vector<TokenId>> licensed = execution_->speculate(round);
    const double seconds                             = seconds_between(begin, Clock::now());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        Lane& lane = *rows[i].lane;
        record_round(rows[i].row, lane, rows[i].extent, licensed[i]);
        lane.timings.decode_seconds += seconds;
        if (!chooses) { continue; }
        lane.after_steps = false;
        if (rows[i].extent > 0) {
            lane.choice.observe(static_cast<std::uint32_t>(licensed[i].size()) - 1U,
                                rows[i].extent);
        }
    }
    if (timed) {
        costs_.at(rows.size() - 1U)
            .observe(StepKind::Round, std::uint32_t(positions / rows.size()), seconds * 1e3);
    }
}

void ProgramImpl::step_together(std::span<const StepRow> rows) {
    const bool chooses = plan_.layout.draft_backend == SpeculativeBackend::Auto;
    std::vector<std::uint32_t> lanes, positions;
    std::vector<TokenId> tokens;
    std::vector<const ResolvedSamplingParameters*> select;
    std::vector<std::span<const TokenId>> generated;
    std::vector<runtime::RowConstraint*> constraints;
    std::uint64_t sum = 0;
    for (const StepRow& row : rows) {
        const Lane& lane = *row.lane;
        lanes.push_back(row.index);
        tokens.push_back(lane.tokens.back());
        positions.push_back(lane.executed);
        select.push_back(&lane.sampling);
        generated.push_back(std::span(lane.tokens).subspan(lane.prompt_tokens));
        constraints.push_back(constraints_[row.row]);
        sum += lane.executed;
    }
    const auto begin = Clock::now();
    const std::vector<TokenId> step =
        execution_->decode_rows(lanes, tokens, positions, select, generated, constraints);
    const double seconds = seconds_between(begin, Clock::now());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        Lane& lane = *rows[i].lane;
        record_step(rows[i].row, lane, step[i], seconds);
        if (chooses) { lane.after_steps = true; }
    }
    if (chooses && rows.size() <= costs_.size()) {
        costs_[rows.size() - 1U].observe(StepKind::Ordinary, std::uint32_t(sum / rows.size()),
                                         seconds * 1e3);
    }
}

void ProgramImpl::record_step(std::size_t row, Lane& lane, TokenId token, double seconds) {
    pending_.tokens[row * pending_.row_stride] = token;
    pending_.row_counts[row]                   = 1;
    lane.executed                              = static_cast<std::uint32_t>(lane.tokens.size());
    lane.timings.decode_seconds += seconds;
    if (execution_->draft_tokens() > 0) {
        lane.speculative.fallback_steps += 1;
        speculative_totals_.fallback_steps += 1;
    }
}

PendingBatch ProgramImpl::decode_rows(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      Clock::time_point begin,
                                      runtime::ExecutionTiming* failed_timing) {
    // Several rows: those with only their last token to execute take one step together, a round of
    // drafts or an ordinary one; a row with forced tokens runs them alone first, as a single row's
    // ordinary step does.
    const auto poison = [&] {
        for (const SequenceHandle& sequence : sequences) {
            if (Lane* lane = lane_of(sequence)) { lane->poisoned = true; }
        }
        if (failed_timing != nullptr) {
            failed_timing->device_wait_ns = nanoseconds_between(begin, Clock::now());
        }
    };
    try {
        std::vector<StepRow> rows;
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            Lane* lane = lane_of(sequences[row]);
            if (lane == nullptr || lane->poisoned || lane->prefilled != lane->prompt_tokens ||
                lane->tokens.size() <= lane->prompt_tokens ||
                budgets[row].generated_tokens_remaining == 0) {
                throw std::logic_error("decode sequence is not decodable");
            }
            if (lane->tokens.size() >= plan_.layout.capacity) {
                throw std::logic_error("decode sequence reached its context capacity");
            }
            extend_lane(*lane);
            const std::uint32_t index = Access::lane(sequences[row]).value;
            if (lane->tokens.size() == std::size_t(lane->executed) + 1U) {
                rows.push_back({.row       = row,
                                .index     = index,
                                .lane      = lane,
                                .remaining = budgets[row].generated_tokens_remaining});
                continue;
            }
            const auto row_begin = Clock::now();
            const std::span<const TokenId> tokens(lane->tokens);
            const TokenId token = execution_->decode(
                index, tokens.subspan(lane->executed), lane->executed, lane->sampling,
                tokens.subspan(lane->prompt_tokens), constraints_[row]);
            record_step(row, *lane, token, seconds_between(row_begin, Clock::now()));
        }
        const std::vector<StepRow> round = take_round(rows);
        if (!round.empty()) { draft_together(round); }
        if (!rows.empty()) { step_together(rows); }
    } catch (...) {
        poison();
        throw;
    }
    runtime::ExecutionTiming timing;
    timing.device_wait_ns = nanoseconds_between(begin, Clock::now());
    return make_pending(sequences, pending_.row_stride, timing);
}

runtime::ExecutionTiming ProgramImpl::append_forced_tokens(
    std::span<const SequenceHandle> sequences, std::span<const TokenId> row_major_tokens,
    std::uint32_t row_stride,
    std::span<const std::optional<std::uint32_t>> prefix_execution_splits) {
    if (sequences.empty() || row_stride == 0 ||
        row_major_tokens.size() != sequences.size() * std::size_t(row_stride) ||
        prefix_execution_splits.size() != sequences.size()) {
        throw std::logic_error("forced token rows are invalid");
    }
    for (std::size_t row = 0; row < sequences.size(); ++row) {
        const Lane* lane = lane_of(sequences[row]);
        if (lane == nullptr || lane->poisoned || lane->prefilled != lane->prompt_tokens ||
            lane->tokens.size() + row_stride > plan_.layout.capacity ||
            prefix_execution_splits[row]) {
            throw std::logic_error("forced tokens do not fit their sequence");
        }
    }
    // The forced tokens join the committed sequence; the next decode round executes them with the
    // last generated token (tokens[executed..) in one forward call).
    for (std::size_t row = 0; row < sequences.size(); ++row) {
        Lane& lane       = *lane_of(sequences[row]);
        const auto first = row_major_tokens.begin() + std::ptrdiff_t(row * row_stride);
        lane.tokens.insert(lane.tokens.end(), first, first + std::ptrdiff_t(row_stride));
    }
    return {};
}

CommitResult ProgramImpl::commit(PendingBatch&& pending,
                                 std::span<const runtime::CommitDecision> decisions,
                                 runtime::CommitObservation) {
    if (Access::owner(pending) != this || Access::transaction(pending) != pending_.transaction ||
        pending_.transaction == 0) {
        throw std::logic_error("pending batch does not belong to this Program round");
    }
    const std::span<const SequenceHandle> rows = Access::rows(pending);
    if (decisions.size() != rows.size()) {
        throw std::logic_error("commit decisions are not row aligned");
    }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const Lane* lane             = lane_of(rows[row]);
        const std::uint32_t produced = static_cast<std::uint32_t>(pending_.row_counts[row]);
        if (lane == nullptr || decisions[row].accepted_tokens > produced ||
            (decisions[row].cancelled && !decisions[row].terminal) ||
            (!decisions[row].terminal && decisions[row].accepted_tokens != produced) ||
            decisions[row].prefix_execution_split_after) {
            throw std::logic_error("commit decision is invalid for the round");
        }
    }
    CommitResult result;
    result.row_count = rows.size();
    const auto now   = Clock::now();
    for (std::size_t row = 0; row < rows.size(); ++row) {
        Lane& lane                             = *lane_of(rows[row]);
        const runtime::CommitDecision decision = decisions[row];
        const std::uint32_t produced = static_cast<std::uint32_t>(pending_.row_counts[row]);
        if (decision.accepted_tokens > 0U && !decision.cancelled) {
            if (lane.tokens.size() == lane.prompt_tokens) {
                lane.first_token                 = now;
                lane.timings.first_token_seconds = seconds_between(lane.started, now);
                lane.timings.prompt_wall_seconds = lane.timings.first_token_seconds;
            }
            const TokenId* licensed = pending_.tokens.data() + row * pending_.row_stride;
            lane.tokens.insert(lane.tokens.end(), licensed, licensed + decision.accepted_tokens);
            lane.timings.generation_wall_seconds = seconds_between(lane.first_token, now);
            // A terminal row that keeps fewer licensed tokens than the round executed: the state
            // (and the endpoint of the finished conversation) holds only the kept ones.
            if (pending_.speculative[row] && decision.accepted_tokens < produced) {
                try {
                    execution_->settle(Access::lane(rows[row]).value, decision.accepted_tokens);
                    lane.executed = pending_.frontier[row] + decision.accepted_tokens;
                } catch (...) { lane.poisoned = true; }
            }
        }
        // A round that keeps none of its tokens leaves state the lane cannot describe: the
        // sequence is not catalogued (its output is unaffected).
        if (pending_.speculative[row] && decision.accepted_tokens == 0U) { lane.poisoned = true; }
        lane.timings.total_seconds   = seconds_between(lane.started, now);
        result.rows[row].timings     = lane.timings;
        result.rows[row].speculative = lane.speculative;
        result.rows[row].disposition = decision.cancelled
                                           ? runtime::CommitDisposition::CancelledReleased
                                       : decision.terminal ? runtime::CommitDisposition::Finishable
                                                           : runtime::CommitDisposition::Active;
        if (decision.cancelled) { release_lane(lane); }
    }
    Access::consume(pending);
    pending_ = Pending{};
    return result;
}

DiscardResult ProgramImpl::abort_pending(PendingBatch&& pending) noexcept {
    if (Access::owner(pending) != this || Access::transaction(pending) != pending_.transaction ||
        pending_.transaction == 0) {
        return {};
    }
    const std::span<const SequenceHandle> rows = Access::rows(pending);
    for (const SequenceHandle& row : rows) {
        if (Lane* lane = lane_of(row); lane != nullptr) { release_lane(*lane); }
    }
    DiscardResult result{.status = runtime::ConsumeStatus::Consumed, .row_count = rows.size()};
    Access::consume(pending);
    pending_ = Pending{};
    return result;
}

FinishResult ProgramImpl::finish(SequenceHandle sequence) noexcept {
    Lane* lane = lane_of(sequence);
    if (lane == nullptr) { return {}; }
    FinishResult result;
    result.status      = runtime::ConsumeStatus::Consumed;
    result.disposition = runtime::FinishDisposition::Released;
    result.timings     = lane->timings;
    result.speculative = lane->speculative;
    if (lane->summary.publish_continuation && !lane->poisoned && lane->executed != 0) {
        try {
            Resident resident;
            resident.generation = next_generation_++;
            resident.tokens.assign(lane->tokens.begin(),
                                   lane->tokens.begin() + std::ptrdiff_t(lane->executed));
            resident.lane         = Access::lane(sequence).value;
            resident.anchor       = lane->anchor < lane->executed ? lane->anchor : 0;
            resident.block        = lane->block;
            resident.vision_items = std::move(lane->vision_items);
            if (lane->end.frontier == resident.executed() ||
                (resident.anchor != 0 && lane->end.frontier == resident.anchor)) {
                resident.end = std::move(lane->end);
            }
            result.summary = resident_summary(resident);
            residents_.reserve(residents_.size() + 1U);
            // Nothing below throws. An image taken at the endpoint itself is the endpoint's.
            if (lane->anchor != 0) {
                (resident.anchor != 0 ? resident.anchor_image : resident.endpoint_image) =
                    std::exchange(lane->anchor_image, std::nullopt);
            }
            resident.pages = execution_->detach_pages(Access::lane(sequence).value, lane->executed);
            result.continuation.emplace(Access::make_continuation(this, 0, resident.generation));
            residents_.push_back(std::move(resident));
            result.disposition = runtime::FinishDisposition::Catalogued;
        } catch (...) { result.summary = {}; }
    }
    release_lane(*lane);
    return result;
}

AbortResult ProgramImpl::abort(SequenceHandle sequence) noexcept {
    Lane* lane = lane_of(sequence);
    if (lane == nullptr) { return {}; }
    AbortResult result;
    result.status      = runtime::ConsumeStatus::Consumed;
    result.timings     = lane->timings;
    result.speculative = lane->speculative;
    release_lane(*lane);
    return result;
}

std::optional<DeviceKVLeaseShortfall>
ProgramImpl::device_kv_lease_shortfall(SequenceHandle sequence) const noexcept {
    const Lane* lane = lane_of(sequence);
    if (lane == nullptr || !lane->lease_short) { return std::nullopt; }
    const std::uint32_t reach = lane->kv_pages + execution_->pool_free_pages();
    const auto missing        = [&](std::uint32_t positions) {
        const std::uint32_t pages = pages_of(positions);
        return pages > reach ? pages - reach : 0U;
    };
    return DeviceKVLeaseShortfall{.main_pages         = missing(extended_positions(*lane)),
                                  .minimum_main_pages = missing(secure_positions(*lane))};
}

bool ProgramImpl::resume_device_kv_lease(SequenceHandle sequence) noexcept {
    // The next decode step extends the pages; another lane may take the free ones before it, and
    // then the lease is short again.
    const std::optional<DeviceKVLeaseShortfall> shortfall = device_kv_lease_shortfall(sequence);
    if (!shortfall || shortfall->minimum_main_pages != 0) { return false; }
    lane_of(sequence)->lease_short = false;
    return true;
}

std::optional<std::uint32_t>
ProgramImpl::device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                               std::uint32_t forced_tokens) const noexcept {
    const Lane* lane = lane_of(sequence);
    if (lane == nullptr || !lane->lease_short) { return std::nullopt; }
    // A step from the last token writes the drafts' positions too: the answer may go on for as
    // many tokens as leave the last step inside the pages.
    const std::uint64_t held  = std::uint64_t(lane->kv_pages) * plan_.layout.page_tokens + 1U;
    const std::uint64_t used  = std::uint64_t(lane->tokens.size()) + most_drafts();
    const std::uint32_t slack = held > used ? std::uint32_t(held - used) : 0U;
    const std::uint32_t step  = most_drafts() + 1U;
    const std::uint32_t after = forced_tokens == 0 ? 0U : forced_tokens + 1U;
    // Pages may still come back while one more step fits: the bound, which cannot be lifted, waits.
    if (slack > step + after) { return std::nullopt; }
    return std::max({1U, slack, after});
}

DeviceKVPages
ProgramImpl::retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept {
    const Resident* resident = resident_of(continuation);
    if (resident == nullptr) { return {}; }
    const std::uint64_t alone = resident->generation;
    return {.main = std::uint32_t(
                freed_pages([&](std::uint64_t generation) { return generation == alone; }))};
}

DeviceKVPages
ProgramImpl::retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept {
    const Block* block = block_of(shared);
    if (block == nullptr) { return {}; }
    const std::uint64_t alone = block->generation;
    return {.main = std::uint32_t(
                freed_pages([&](std::uint64_t generation) { return generation == alone; }))};
}

std::vector<DeviceKVPages>
ProgramImpl::releasable_device_kv_pages(std::span<const ContinuationHandle* const> continuations,
                                        std::span<const SharedPrefixHandle* const> shared) const {
    std::vector<std::uint64_t> listed;
    for (const ContinuationHandle* continuation : continuations) {
        const Resident* resident = resident_of(*continuation);
        if (resident != nullptr) { listed.push_back(resident->generation); }
    }
    for (const SharedPrefixHandle* prefix : shared) {
        const Block* block = block_of(*prefix);
        if (block != nullptr) { listed.push_back(block->generation); }
    }
    const auto leaves = [&](std::uint64_t generation) {
        return std::find(listed.begin(), listed.end(), generation) != listed.end();
    };
    // Every holder of a shared page is in the list, or it never comes back with them.
    const auto shared_pages = [&](const BlockUse& use) {
        return use.block != 0 && !stays_used(use.block, leaves) ? use.pages : 0U;
    };
    std::vector<DeviceKVPages> out;
    out.reserve(continuations.size() + shared.size());
    for (const ContinuationHandle* continuation : continuations) {
        const Resident* resident = resident_of(*continuation);
        out.push_back({.main = resident == nullptr
                                   ? 0U
                                   : std::uint32_t(resident->pages.size()) - resident->block.pages +
                                         shared_pages(resident->block)});
    }
    for (const SharedPrefixHandle* prefix : shared) {
        const Block* block = block_of(*prefix);
        out.push_back({.main = block == nullptr ? 0U : shared_pages(block->use())});
    }
    return out;
}

void ProgramImpl::fail_all_cleanup() noexcept {
    // Also what an admission that failed halfway had taken: pages a lane holds without a sequence
    // and images nothing refers to.
    for (Lane& lane : lanes_) { release_lane(lane); }
    finalize_context_transaction();
    drop_owners();
    free_images_.clear();
    for (std::uint32_t image = plan_.layout.image_slots; image > 0; --image) {
        free_images_.push_back(image - 1U);
    }
    pending_ = Pending{};
}

bool ProgramImpl::isolated_request_feasible(const RequestBasePlan& base) const noexcept {
    const runtime::RequestPlanSummary& summary = base.summary();
    return base.impl_ != nullptr && summary.prompt_tokens != 0 &&
           summary.prompt_tokens <= plan_.layout.capacity && summary.effective_output_tokens != 0;
}

std::uint32_t ProgramImpl::pages_of(std::uint32_t positions) const noexcept {
    return std::uint32_t((std::uint64_t(positions) + plan_.layout.page_tokens - 1U) /
                         plan_.layout.page_tokens);
}

std::uint32_t ProgramImpl::request_positions(std::uint32_t prompt_tokens,
                                             std::uint32_t output_tokens) const noexcept {
    const std::uint64_t positions =
        std::uint64_t(prompt_tokens) + output_tokens + most_drafts() + 1U;
    return std::uint32_t(std::min<std::uint64_t>(positions, plan_.layout.capacity));
}

std::uint32_t
ProgramImpl::admission_positions(const runtime::RequestPlanSummary& summary) const noexcept {
    const std::uint32_t window = plan_.layout.kv_lease_window;
    const bool whole           = !plan_.layout.context_cache || window == 0;
    return request_positions(summary.prompt_tokens,
                             whole ? summary.effective_output_tokens
                                   : std::min(window, summary.effective_output_tokens));
}

std::uint32_t ProgramImpl::step_positions(const Lane& lane) const noexcept {
    // The tokens not executed yet, or a round from the last of them.
    const std::uint64_t positions = std::uint64_t(lane.tokens.size()) + most_drafts();
    return std::uint32_t(std::min<std::uint64_t>(positions, plan_.layout.capacity));
}

std::uint32_t ProgramImpl::secure_positions(const Lane& lane) const noexcept {
    const std::uint32_t step = step_positions(lane);
    const std::uint64_t most =
        request_positions(lane.prompt_tokens, lane.summary.effective_output_tokens);
    const std::uint64_t secure =
        std::uint64_t(step) + most_drafts() + 1U + plan_.layout.page_tokens;
    return std::max(step, std::uint32_t(std::min(most, secure)));
}

std::uint32_t ProgramImpl::extended_positions(const Lane& lane) const noexcept {
    const std::uint64_t most =
        request_positions(lane.prompt_tokens, lane.summary.effective_output_tokens);
    const std::uint32_t window = plan_.layout.kv_lease_window;
    const std::uint64_t extended =
        window == 0 ? most : std::min(most, std::uint64_t(step_positions(lane)) + window);
    return std::max(secure_positions(lane), std::uint32_t(extended));
}

void ProgramImpl::extend_lane(Lane& lane) {
    if (!plan_.layout.context_cache) { return; }
    const std::uint32_t secure = pages_of(secure_positions(lane));
    if (secure > lane.kv_pages) {
        const std::uint32_t reach = lane.kv_pages + execution_->pool_free_pages();
        const std::uint32_t whole = pages_of(extended_positions(lane));
        const std::uint32_t pages = whole <= reach ? whole : std::min(secure, reach);
        const auto positions      = std::uint32_t(std::min<std::uint64_t>(
            std::uint64_t(pages) * plan_.layout.page_tokens, plan_.layout.capacity));
        if (pages > lane.kv_pages) {
            if (!execution_->map_lane(std::uint32_t(&lane - lanes_.data()), positions)) {
                throw std::logic_error("Glimmer Program: free KV pages cannot be mapped");
            }
            lane.kv_pages = pages;
        }
    }
    lane.lease_short = secure > lane.kv_pages;
    // The settlement ended the answer before this could happen.
    if (pages_of(step_positions(lane)) > lane.kv_pages) {
        throw std::logic_error("Glimmer Program: no KV page is left for the running request");
    }
}

std::uint64_t ProgramImpl::reserved_pages() const noexcept {
    std::uint64_t out = 0;
    if (!plan_.layout.context_cache) { return out; }
    const std::uint32_t window = pages_of(plan_.layout.kv_lease_window);
    for (const Lane& lane : lanes_) {
        if (!lane.occupied) { continue; }
        const std::uint32_t most =
            pages_of(request_positions(lane.prompt_tokens, lane.summary.effective_output_tokens));
        out += std::min(window, most > lane.kv_pages ? most - lane.kv_pages : 0U);
    }
    return out;
}

PhysicalUsageSnapshot ProgramImpl::physical_usage() const noexcept {
    PhysicalUsageSnapshot out;
    out.resource_revision = revision_;
    // A block's shared pages count once, whoever still uses them.
    std::vector<std::uint64_t> counted;
    const auto add = [&](std::uint64_t pages, const BlockUse& use) {
        out.device_main_kv_pages += std::uint32_t(pages - use.pages);
        if (use.block == 0 ||
            std::find(counted.begin(), counted.end(), use.block) != counted.end()) {
            return;
        }
        counted.push_back(use.block);
        out.device_main_kv_pages += use.pages;
    };
    for (const Lane& lane : lanes_) {
        if (!lane.occupied) { continue; }
        ++out.device_state_slots;
        add(plan_.layout.pool_pages != 0 ? lane.kv_pages : pages_of(plan_.layout.capacity),
            lane.block);
    }
    for (const Resident& resident : residents_) {
        out.device_state_slots += resident.lane ? 1U : 0U;
        add(resident.pages.size(), resident.block);
    }
    for (const Block& block : blocks_) { add(block.pages.size(), block.use()); }
    out.device_state_slots +=
        plan_.layout.image_slots - static_cast<std::uint32_t>(free_images_.size());
    return out;
}

MemorySummary ProgramImpl::memory_summary() const noexcept {
    MemorySummary out;
    try {
        out = execution_->memory_summary();
    } catch (...) {}
    out.max_context             = plan_.layout.capacity;
    out.kv_capacity             = plan_.kv_capacity;
    out.kv_capacity_page_groups = plan_.main_page_groups;
    out.device_state_slots      = plan_.layout.image_slots;
    if (out.vision_workspace) {
        for (const Lane& lane : lanes_) {
            if (lane.vision_prefill) {
                out.vision_workspace->handoff_active_bytes =
                    std::max(out.vision_workspace->handoff_active_bytes,
                             lane.vision_prefill->session->active_handoff_bytes());
            }
        }
    }
    return out;
}

void ProgramImpl::reset_memory_peaks() noexcept { execution_->reset_memory_peaks(); }

DeviceKVPages ProgramImpl::device_kv_available_pages() const noexcept {
    if (plan_.layout.pool_pages != 0) { return {.main = execution_->pool_free_pages()}; }
    // One lane without the context cache owns every page.
    return {.main = lanes_.front().occupied ? 0U : plan_.main_page_groups};
}

ProgramImpl::Lane* ProgramImpl::lane_of(SequenceHandle sequence) noexcept {
    return const_cast<Lane*>(std::as_const(*this).lane_of(sequence));
}

const ProgramImpl::Lane* ProgramImpl::lane_of(SequenceHandle sequence) const noexcept {
    if (Access::owner(sequence) != this) { return nullptr; }
    const std::uint32_t index = Access::lane(sequence).value;
    if (index >= lanes_.size()) { return nullptr; }
    const Lane& lane = lanes_[index];
    return lane.occupied && lane.epoch == Access::epoch(sequence) ? &lane : nullptr;
}

SequenceHandle ProgramImpl::handle_of(std::uint32_t lane) const noexcept {
    return Access::make_sequence(this, runtime::LaneId{lane}, lanes_[lane].epoch);
}

void ProgramImpl::bump_revision() noexcept { ++revision_.value; }

void ProgramImpl::release_lane(Lane& lane) noexcept {
    execution_->release(std::uint32_t(&lane - lanes_.data()));
    free_image(lane.anchor_image);
    lane = Lane{};
    bump_revision();
}

} // namespace ninfer::models::glimmer::detail
