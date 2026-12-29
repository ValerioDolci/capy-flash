#include "models/mistral5/frontend/processor.h"
#include "models/vision/media_cache.h"
#include "models/mistral5/frontend/frontend.h"

#include "models/frontend/prompt_checks.h"
#include "models/mistral5/frontend/chat_template.h"
#include "models/mistral5/frontend/prepared_prompt.h"
#include "models/mistral5/frontend/tokenizer.h"
#include "models/mistral5/frontend/turn.h"
#include "text/script_mask.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::mistral5 {
namespace {

namespace fi = frontend;
using Clock  = std::chrono::steady_clock;

std::optional<std::uint32_t> leading_instruction_boundary(std::span<const ChatRole> roles) {
    std::uint32_t leading = 0;
    while (leading < roles.size() &&
           (roles[leading] == ChatRole::System || roles[leading] == ChatRole::Developer)) {
        ++leading;
    }
    return leading != 0 ? std::optional<std::uint32_t>(leading) : std::nullopt;
}

// The frontier of each rendered marker. The texts of a message tokenize as a whole, so a marker
// inside a text has none; a marker after the last part of a message, or after all the leading
// instruction's bytes, stands at the end of that message, and one after all the tools at
// [/AVAILABLE_TOOLS].
std::vector<std::optional<std::uint32_t>>
marker_frontiers(std::span<const PromptCacheMarker> markers, std::span<const std::size_t> parts,
                 std::optional<std::size_t> leading_bytes, const fi::EncodedChat& encoded,
                 std::size_t tool_count) {
    std::vector<std::optional<std::uint32_t>> out(markers.size());
    const auto& boundaries = encoded.message_boundaries;
    for (std::size_t index = 0; index < markers.size(); ++index) {
        const PromptCacheMarker& marker = markers[index];
        const std::size_t message       = marker.after_message_count;
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (message < boundaries.size()) { out[index] = boundaries[message]; }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (message != 0 && message < boundaries.size() &&
                marker.after_message_part_count == parts[message - 1]) {
                out[index] = boundaries[message];
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (leading_bytes && marker.leading_instruction_bytes == *leading_bytes &&
                boundaries.size() > 1) {
                out[index] = boundaries[1];
            }
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_tool_count == tool_count) { out[index] = encoded.tools_end; }
            break;
        }
    }
    return out;
}

PreparedContextCache
prepare_context_cache(ContextCacheHints hints, std::size_t message_count,
                      std::span<const std::optional<std::uint32_t>> message_boundaries,
                      std::span<const PromptCacheMarker> rendered_markers,
                      std::span<const std::optional<std::uint32_t>> cache_boundaries,
                      std::optional<std::size_t> engine_tool_marker_index,
                      std::optional<std::uint32_t> leading_boundary,
                      const std::vector<bool>& declared_message_ends,
                      std::uint32_t full_prompt_frontier) {
    if (hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    if (cache_boundaries.size() != rendered_markers.size()) {
        throw std::logic_error("rendered cache marker count changed during preparation");
    }

    PreparedContextCache out;
    if (hints.session_key) {
        if (hints.session_key->empty() || hints.session_key->size() > kPreparedSessionKeyCapacity) {
            throw std::invalid_argument("context cache session_key must contain 1 to 256 bytes");
        }
        PreparedSessionKey key;
        key.size = static_cast<std::uint16_t>(hints.session_key->size());
        std::copy(hints.session_key->begin(), hints.session_key->end(), key.bytes.begin());
        out.session_key = key;
    }
    switch (hints.retention) {
    case CacheRetentionHint::Default:
        out.retention = out.session_key ? runtime::RetentionClass::LiveSession
                                        : runtime::RetentionClass::RecentPrivate;
        break;
    case CacheRetentionHint::LiveSession:
        if (!out.session_key) {
            throw std::invalid_argument("LiveSession retention requires a session_key");
        }
        out.retention = runtime::RetentionClass::LiveSession;
        break;
    case CacheRetentionHint::Disposable:
        out.retention = runtime::RetentionClass::Disposable;
        break;
    default:
        throw std::invalid_argument("context cache retention hint is invalid");
    }
    out.update_session_index = hints.update_session_index;

    for (const PromptCacheMarker marker : hints.markers) {
        switch (marker.kind) {
        case PromptCacheMarkerKind::SharedStablePrefix:
        case PromptCacheMarkerKind::PrivateLongAnchor:
            break;
        default:
            throw std::invalid_argument("context cache marker kind is invalid");
        }
        switch (marker.location) {
        case PromptCacheMarkerLocation::MessageBoundary:
            if (marker.after_message_count > message_count ||
                marker.leading_instruction_bytes != 0 || marker.after_tool_count != 0 ||
                marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache message marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::MessagePartBoundary:
            if (marker.after_message_count == 0 || marker.after_message_count > message_count ||
                marker.after_message_part_count == 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count != 0) {
                throw std::invalid_argument("context cache message-part marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::LeadingInstructionBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes == 0 ||
                marker.after_tool_count != 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache leading-instruction marker is invalid");
            }
            break;
        case PromptCacheMarkerLocation::ToolBoundary:
            if (marker.after_message_count != 0 || marker.leading_instruction_bytes != 0 ||
                marker.after_tool_count == 0 || marker.after_message_part_count != 0) {
                throw std::invalid_argument("context cache tool marker is invalid");
            }
            break;
        default:
            throw std::invalid_argument("context cache marker location is invalid");
        }
        if (marker.kind == PromptCacheMarkerKind::SharedStablePrefix &&
            marker.evidence == SharedCandidateEvidence::None) {
            throw std::invalid_argument("shared context cache marker evidence is empty");
        }
    }

    out.opportunities.reserve(kMaximumSharedCacheCandidates);
    const auto shared_count = [&]() {
        return static_cast<std::size_t>(std::count_if(
            out.opportunities.begin(), out.opportunities.end(), [](const auto& opportunity) {
                return opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix;
            }));
    };
    const auto add_opportunity = [&](PromptCacheMarkerKind kind, SharedCandidateEvidence evidence,
                                     std::uint32_t frontier, std::uint32_t input_order) {
        if (frontier == 0) { return; }
        const auto duplicate = std::find_if(
            out.opportunities.begin(), out.opportunities.end(), [&](const auto& existing) {
                return existing.kind == kind && existing.frontier == frontier;
            });
        // The client's markers fit by construction (kMaximumExplicitPromptCacheMarkers); a new
        // Engine candidate past the bound is left out.
        const bool engine_candidate = evidence == SharedCandidateEvidence::EngineStructural ||
                                      evidence == SharedCandidateEvidence::EngineObserved;
        if (duplicate == out.opportunities.end() &&
            kind == PromptCacheMarkerKind::SharedStablePrefix && engine_candidate &&
            shared_count() >= kMaximumSharedCacheCandidates) {
            return;
        }
        if (duplicate == out.opportunities.end()) {
            out.opportunities.push_back(PreparedCacheOpportunity{.kind        = kind,
                                                                 .evidence    = evidence,
                                                                 .frontier    = frontier,
                                                                 .input_order = input_order});
        } else if (kind == PromptCacheMarkerKind::SharedStablePrefix) {
            duplicate->evidence |= evidence;
        }
    };

    for (std::size_t index = 0; index < hints.markers.size(); ++index) {
        const PromptCacheMarker marker = hints.markers[index];
        std::optional<std::uint32_t> resolved;
        if (marker.location == PromptCacheMarkerLocation::MessageBoundary) {
            if (marker.after_message_count < message_boundaries.size()) {
                resolved = message_boundaries[marker.after_message_count];
            }
        } else {
            if (index < cache_boundaries.size()) { resolved = cache_boundaries[index]; }
        }
        if (!resolved) { continue; }
        add_opportunity(marker.kind, marker.evidence, *resolved, static_cast<std::uint32_t>(index));
    }

    std::uint32_t engine_order = static_cast<std::uint32_t>(hints.markers.size());
    if (hints.allow_engine_automatic_shared_prefixes) {
        if (engine_tool_marker_index && *engine_tool_marker_index < cache_boundaries.size() &&
            cache_boundaries[*engine_tool_marker_index]) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural,
                            *cache_boundaries[*engine_tool_marker_index], engine_order++);
        }
        // A protocol automatic candidate already marks the end of the request, and it is captured
        // during the prefill (at the first execution frontier after the last message). The prompt
        // end itself is captured only after the first token: a repeated request would wait there
        // for the capture and its pressure planning, inside the answer.
        const bool protocol_marks_request_end = std::any_of(
            out.opportunities.begin(), out.opportunities.end(), [](const auto& opportunity) {
                return has_shared_candidate_evidence(opportunity.evidence,
                                                     SharedCandidateEvidence::DefaultAutomatic) ||
                       has_shared_candidate_evidence(opportunity.evidence,
                                                     SharedCandidateEvidence::RequestedAutomatic);
            });
        // The end of each leading system/developer message, deepest first: a conversation that
        // keeps the first instructions and changes the next ones resumes after the last message it
        // shares. The end of the leading block is a candidate even when the client declared the end
        // of its last message's text; an earlier message whose end the client declared keeps only
        // the declared candidate, and the shallowest messages go first when the request reaches
        // the context cache's bound.
        const std::size_t room =
            kMaximumSharedCacheCandidates - (protocol_marks_request_end ? 0U : 1U);
        const std::uint32_t leading_count = leading_boundary.value_or(0U);
        for (std::uint32_t count = leading_count; count != 0; --count) {
            if (shared_count() >= room) { break; }
            const bool declared = count != leading_count && count < declared_message_ends.size() &&
                                  declared_message_ends[count];
            if (declared || count >= message_boundaries.size() || !message_boundaries[count]) {
                continue;
            }
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineStructural, *message_boundaries[count],
                            engine_order++);
        }
        if (!protocol_marks_request_end) {
            add_opportunity(PromptCacheMarkerKind::SharedStablePrefix,
                            SharedCandidateEvidence::EngineObserved, full_prompt_frontier,
                            engine_order);
        }
    }
    return out;
}

// Capture points sit on content frontiers, where every prompt that contains them splits its
// prefill, so a request resumed at one runs the passes of its cold prefill. The leading
// instructions (system messages, tools) end on such a frontier for every request that shares
// them, and so does a shared breakpoint the client puts inside a message, before its last part.
// Any other capture point moves to the first execution frontier at or after it (the prefix up to
// there is history in every later turn), or is dropped when the prompt has none, except a private
// anchor marked to stay at its boundary (Frontend::prepare), which becomes no frontier of the
// request. `markers_inside_message` and `anchors_at_boundary` are indexed by the input order of
// the request's markers.
void place_capture_points(PreparedPromptData& prompt, std::optional<std::uint32_t> leading_end,
                          const std::vector<bool>& markers_inside_message,
                          const std::vector<bool>& anchors_at_boundary) {
    auto& frontiers          = prompt.identity.rewrite_execution_frontiers;
    const auto prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
    std::vector<PreparedCacheOpportunity> placed;
    placed.reserve(prompt.context_cache.opportunities.size());
    for (PreparedCacheOpportunity opportunity : prompt.context_cache.opportunities) {
        const bool inside_message =
            opportunity.kind == PromptCacheMarkerKind::SharedStablePrefix &&
            has_shared_candidate_evidence(opportunity.evidence,
                                          SharedCandidateEvidence::ExplicitBoundary) &&
            opportunity.input_order < markers_inside_message.size() &&
            markers_inside_message[opportunity.input_order];
        const bool at_boundary = opportunity.kind == PromptCacheMarkerKind::PrivateLongAnchor &&
                                 opportunity.input_order < anchors_at_boundary.size() &&
                                 anchors_at_boundary[opportunity.input_order];
        if ((leading_end && opportunity.frontier <= *leading_end) || inside_message) {
            const auto at =
                std::lower_bound(frontiers.begin(), frontiers.end(), opportunity.frontier);
            if (opportunity.frontier < prompt_tokens &&
                (at == frontiers.end() || *at != opportunity.frontier)) {
                frontiers.insert(at, opportunity.frontier);
            }
        } else if (!at_boundary && opportunity.frontier != prompt_tokens) {
            const auto at =
                std::lower_bound(frontiers.begin(), frontiers.end(), opportunity.frontier);
            if (at == frontiers.end()) { continue; }
            opportunity.frontier = *at;
        }
        const auto same = std::find_if(placed.begin(), placed.end(), [&](const auto& existing) {
            return existing.kind == opportunity.kind && existing.frontier == opportunity.frontier;
        });
        if (same == placed.end()) {
            placed.push_back(opportunity);
        } else {
            same->evidence |= opportunity.evidence;
            same->input_order = std::min(same->input_order, opportunity.input_order);
        }
    }
    prompt.context_cache.opportunities = std::move(placed);
}

// The prefill splits where every assistant message starts and at the prompt's end, where the reply
// starts: a later turn that rewrites a reply (a client drops its reasoning) resumes at its start.
// A new turn keeps its checkpoint there (TurnClosure); a continuation keeps it where the final
// assistant message starts (ResponseReplay).
void assign_rewrite_identity(PreparedPromptData& prompt, const fi::EncodedChat& encoded) {
    const auto prompt_tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
    std::vector<std::uint32_t> frontiers;
    for (const std::uint32_t begin : encoded.assistant_begins) {
        if (begin != 0 && begin <= prompt_tokens) { frontiers.push_back(begin); }
    }
    frontiers.push_back(prompt_tokens);
    std::sort(frontiers.begin(), frontiers.end());
    frontiers.erase(std::unique(frontiers.begin(), frontiers.end()), frontiers.end());
    prompt.identity.rewrite_execution_frontiers = std::move(frontiers);
    if (prompt.continuation && !encoded.assistant_begins.empty()) {
        prompt.identity.rewrite_checkpoint =
            RewriteCheckpointSpec{.kind     = RewriteCheckpointKind::ResponseReplay,
                                  .frontier = encoded.assistant_begins.back()};
    } else {
        prompt.identity.rewrite_checkpoint = RewriteCheckpointSpec{
            .kind = RewriteCheckpointKind::TurnClosure, .frontier = prompt_tokens};
    }
}

} // namespace

ModelSamplingDefaults default_sampling() {
    const SamplingPreset preset{.temperature = 1.0F, .top_k = 0, .top_p = 1.0F, .min_p = 0.005F};
    return ModelSamplingDefaults{.thinking = preset, .non_thinking = preset};
}

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, const FrontendOptions& options)
        : tokenizer(std::make_shared<const fi::Tokenizer>(resources.tekken_json)),
          sampling(default_sampling()), max_context(options.max_context),
          prefill_splits_at_rewrite_frontiers(options.prefill_splits_at_rewrite_frontiers) {
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        if (!resources.params_json.empty()) {
            const auto params = nlohmann::json::parse(resources.params_json, nullptr, false);
            if (params.is_discarded() || !params.is_object()) {
                throw std::invalid_argument("malformed params.json");
            }
            if (params.contains("vocab_size") &&
                (!params["vocab_size"].is_number_integer() ||
                 params["vocab_size"].get<std::int64_t>() !=
                     static_cast<std::int64_t>(tokenizer->vocab_size()))) {
                throw std::invalid_argument(
                    "params.json vocab_size differs from the tekken.json vocabulary");
            }
        }
        defaults.token_ids = tokenizer->default_stop_token_ids();
        if (options.vision_enabled) {
            media_limits = {
                .decode      = {.max_bytes = kMaximumPromptMediaBytes},
                .item_tokens = options.max_item_vision_tokens,
                .prompt_tokens =
                    std::min<std::uint64_t>(options.max_prompt_vision_tokens, options.max_context),
            };
            media_family = fi::media_family(media_limits.item_tokens);
            media_cache  = std::make_shared<vision::MediaPreprocessCache>(
                options.media_cache_bytes, options.media_live_bytes,
                options.media_preprocess_threads,
                vision::require_live_capacity(fi::kMediaGeometry, media_limits.prompt_tokens,
                                               options.media_live_bytes));
        }
        think_open       = {tokenizer->require_special_token("[THINK]")};
        think_close      = {tokenizer->require_special_token("[/THINK]")};
        thinking_control = std::make_shared<const std::vector<TokenId>>(think_close);
        constraints      = std::make_shared<const ConstraintCompiler>(
            [tokenizer = tokenizer, open = think_open.front(), close = think_close.front()] {
                return constraint_vocabulary(*tokenizer, {}, std::array{open, close});
            },
            defaults.token_ids, options.constraint_limits);
    }

    std::shared_ptr<const fi::Tokenizer> tokenizer;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::vector<TokenId> think_open;
    std::vector<TokenId> think_close;
    // The thinking budget's control: [/THINK], after which the reply goes on as content.
    std::shared_ptr<const std::vector<TokenId>> thinking_control;
    // Structured output: built lazily on the first constrained request.
    std::shared_ptr<const ConstraintCompiler> constraints;
    std::uint32_t max_context                = 0;
    bool prefill_splits_at_rewrite_frontiers = true;
    vision::MediaLimits media_limits;
    vision::MediaFamily media_family;
    std::shared_ptr<vision::MediaPreprocessCache> media_cache;

    // The images of `messages`, checked against the prompt's input limits.
    [[nodiscard]] std::vector<vision::MediaInput>
    media_inputs(std::vector<ChatMessage>& messages) const {
        static constexpr std::array kRoles{ChatRole::User};
        return vision::message_media(messages, kRoles, "Mistral 5",
                                     media_cache ? &media_limits : nullptr);
    }
};

namespace {

std::vector<std::pair<std::uint32_t, std::uint32_t>>
image_grids(std::span<const vision::Item> items) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> out;
    for (const vision::Item& item : items) {
        out.emplace_back(static_cast<std::uint32_t>(item.grid.width / 2),
                         static_cast<std::uint32_t>(item.grid.height / 2));
    }
    return out;
}

// A token prompt carries no state: the empty one.
const ChatPromptState& chat_prompt_state(const PreparedPromptData& prompt) {
    static const ChatPromptState empty;
    return prompt.frontend_state ? static_cast<const ChatPromptState&>(*prompt.frontend_state)
                                 : empty;
}

} // namespace

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, options));
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    vision::check_preparation_control(control);
    const auto start              = Clock::now();
    const PromptOptions& options  = input.options;
    ContextCacheHints cache_hints = std::move(input.context_cache);
    if (cache_hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    std::vector<ChatRole> message_roles;
    std::vector<std::size_t> message_parts;
    message_roles.reserve(input.messages.size());
    message_parts.reserve(input.messages.size());
    for (const ChatMessage& message : input.messages) {
        message_roles.push_back(message.role);
        message_parts.push_back(message.parts.size());
    }
    const std::optional<std::uint32_t> leading_boundary =
        leading_instruction_boundary(message_roles);
    std::optional<std::size_t> leading_bytes;
    if (leading_boundary) {
        leading_bytes = 0;
        for (const MessagePart& part : input.messages.front().parts) {
            *leading_bytes += part.text.size();
        }
    }
    // Shared markers at the end of a message's text (indexed by the messages before the end),
    // markers before a message's last part and private anchors kept at their boundary (indexed by
    // marker).
    std::vector<bool> declared_message_ends(input.messages.size() + 1U, false);
    std::vector<bool> markers_inside_message(cache_hints.markers.size(), false);
    std::vector<bool> anchors_at_boundary(cache_hints.markers.size(), false);
    std::vector<bool> dropped_anchors(cache_hints.markers.size(), false);
    for (std::size_t index = 0; index < cache_hints.markers.size(); ++index) {
        PromptCacheMarker& marker = cache_hints.markers[index];
        // A private anchor past the leading instructions with a whole message after it marks where
        // a later request branches away (a turn anchor before the final messages, which the client
        // may replace). Where the prefill splits at every frontier, it moves to the boundary before
        // the last reply that starts before it, where the turn before the branch closed: a request
        // that only appends resumes right there. With no reply before it, no turn closed there and
        // the marker leaves the request. Where the prefill splits at captures only, it stays at its
        // boundary.
        if (marker.kind == PromptCacheMarkerKind::PrivateLongAnchor &&
            (marker.location == PromptCacheMarkerLocation::MessageBoundary ||
             marker.location == PromptCacheMarkerLocation::MessagePartBoundary) &&
            marker.after_message_count > leading_boundary.value_or(0U) &&
            marker.after_message_count < input.messages.size()) {
            if (!impl_->prefill_splits_at_rewrite_frontiers) {
                anchors_at_boundary[index] = true;
                continue;
            }
            std::size_t reply = marker.after_message_count;
            while (reply != 0 && message_roles[reply - 1] != ChatRole::Assistant) { --reply; }
            if (reply == 0) {
                dropped_anchors[index] = true;
                continue;
            }
            marker.location                 = PromptCacheMarkerLocation::MessageBoundary;
            marker.after_message_part_count = 0;
            marker.after_message_count      = static_cast<std::uint32_t>(reply - 1);
            continue;
        }
        if (marker.kind != PromptCacheMarkerKind::SharedStablePrefix) { continue; }
        if (marker.location == PromptCacheMarkerLocation::LeadingInstructionBoundary &&
            leading_bytes) {
            if (marker.leading_instruction_bytes == *leading_bytes) {
                declared_message_ends[1] = true;
            }
        } else if (marker.location == PromptCacheMarkerLocation::MessagePartBoundary &&
                   marker.after_message_count != 0 &&
                   marker.after_message_count <= input.messages.size()) {
            const std::size_t parts = message_parts[marker.after_message_count - 1U];
            if (marker.after_message_part_count == parts) {
                declared_message_ends[marker.after_message_count] = true;
            } else {
                markers_inside_message[index] = true;
            }
        }
    }
    for (std::size_t index = cache_hints.markers.size(); index-- > 0;) {
        if (!dropped_anchors[index]) { continue; }
        const auto at = static_cast<std::ptrdiff_t>(index);
        cache_hints.markers.erase(cache_hints.markers.begin() + at);
        markers_inside_message.erase(markers_inside_message.begin() + at);
        anchors_at_boundary.erase(anchors_at_boundary.begin() + at);
    }
    std::vector<PromptCacheMarker> rendered_markers = cache_hints.markers;
    std::optional<std::size_t> engine_tool_marker_index;
    if (cache_hints.allow_engine_automatic_shared_prefixes && !options.tool_jsons.empty()) {
        engine_tool_marker_index = rendered_markers.size();
        rendered_markers.push_back(PromptCacheMarker{
            .kind             = PromptCacheMarkerKind::SharedStablePrefix,
            .evidence         = SharedCandidateEvidence::EngineStructural,
            .location         = PromptCacheMarkerLocation::ToolBoundary,
            .after_tool_count = static_cast<std::uint32_t>(options.tool_jsons.size()),
        });
    }

    auto prepared                         = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result            = *prepared;
    result.has_active_tools               = !options.tool_jsons.empty();
    auto chat_state                       = std::make_shared<ChatPromptState>();
    chat_state->chat                      = true;
    std::vector<vision::MediaInput> media = impl_->media_inputs(input.messages);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> grids;
    if (!media.empty()) {
        try {
            vision::PreparedMediaSet set =
                vision::prepare_media(media, fi::kMediaGeometry, impl_->media_limits,
                                      impl_->media_family, *impl_->media_cache, control);
            result.vision_items   = std::move(set.items);
            result.media_payloads = std::move(set.payloads);
            static_cast<PromptPreparationStats&>(result.prepare) =
                vision::preparation_stats(set.stats);
        } catch (const vision::MediaError& error) { vision::throw_request_error(error); }
        grids = image_grids(result.vision_items);
    }
    const PromptContinuationMode continuation =
        fi::resolve_continuation(input.messages, options.continuation);
    result.continuation = continuation == PromptContinuationMode::ContinueFinalAssistant;
    fi::ChatEncodeOptions encode_options{
        .continuation = continuation,
        .reasoning_effort =
            fi::resolve_reasoning_effort(impl_->tokenizer->reasoning_effort(), options),
        .tool_jsons = options.tool_jsons,
        .max_tokens = std::size_t{impl_->max_context} + 1U,
        .images     = grids,
    };
    const auto tokenize_started = Clock::now();
    fi::EncodedChat encoded = fi::encode_chat(*impl_->tokenizer, input.messages, encode_options);
    result.prepare.tokenize_seconds =
        std::chrono::duration<double>(Clock::now() - tokenize_started).count();
    vision::check_preparation_control(control, "tokenization");
    if (encoded.ids.size() > impl_->max_context) {
        // Tokenization stopped past the limit: count on, up to four times it, for the message.
        const std::size_t bound   = std::size_t{impl_->max_context} * 4U;
        encode_options.max_tokens = bound + 1U;
        const std::size_t counted =
            fi::encode_chat(*impl_->tokenizer, input.messages, encode_options).ids.size();
        throw_context_length_exceeded(counted, impl_->max_context, counted > bound);
    }
    result.token_ids.assign(encoded.ids.begin(), encoded.ids.end());
    for (std::size_t index = 0; index < result.vision_items.size(); ++index) {
        result.vision_items[index].token_spans = std::move(encoded.image_spans[index]);
    }
    const std::uint32_t prompt_tokens = checked_token_count(result.token_ids.size());
    result.identity.reusable          = true;
    assign_rewrite_identity(result, encoded);

    const std::vector<std::optional<std::uint32_t>> cache_boundaries = marker_frontiers(
        rendered_markers, message_parts, leading_bytes, encoded, options.tool_jsons.size());
    std::optional<std::uint32_t> leading_end;
    if (leading_boundary && *leading_boundary < encoded.message_boundaries.size() &&
        encoded.message_boundaries[*leading_boundary]) {
        leading_end = *encoded.message_boundaries[*leading_boundary];
    }
    for (std::size_t index = 0; index < rendered_markers.size(); ++index) {
        const auto location = rendered_markers[index].location;
        if ((location == PromptCacheMarkerLocation::ToolBoundary ||
             location == PromptCacheMarkerLocation::LeadingInstructionBoundary) &&
            cache_boundaries[index]) {
            leading_end = std::max(leading_end.value_or(0U), *cache_boundaries[index]);
        }
    }
    result.context_cache = prepare_context_cache(
        std::move(cache_hints), input.messages.size(), encoded.message_boundaries, rendered_markers,
        cache_boundaries, engine_tool_marker_index, leading_boundary, declared_message_ends,
        prompt_tokens);
    place_capture_points(result, leading_end, markers_inside_message, anchors_at_boundary);
    chat_state->filtered_out_tool_names = options.filtered_out_tool_names;
    result.frontend_state               = std::move(chat_state);
    result.may_open_reasoning           = !result.continuation;
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    vision::check_preparation_control(control);
    const PromptOptions& options          = input.options;
    std::vector<vision::MediaInput> media = impl_->media_inputs(input.messages);
    std::vector<std::pair<std::uint32_t, std::uint32_t>> grids;
    if (!media.empty()) {
        try {
            grids = image_grids(vision::inspect_media(media, fi::kMediaGeometry,
                                                      impl_->media_limits, impl_->media_family,
                                                      *impl_->media_cache, control));
        } catch (const vision::MediaError& error) { vision::throw_request_error(error); }
    }
    const fi::ChatEncodeOptions encode_options{
        .continuation = fi::resolve_continuation(input.messages, options.continuation),
        .reasoning_effort =
            fi::resolve_reasoning_effort(impl_->tokenizer->reasoning_effort(), options),
        .tool_jsons = options.tool_jsons,
        .images     = grids,
    };
    const std::uint32_t count = checked_token_count(
        fi::encode_chat(*impl_->tokenizer, input.messages, encode_options).ids.size());
    vision::check_preparation_control(control, "tokenization");
    return count;
}

PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> token_ids,
                                        bool allow_prefix_identity) const {
    const auto start = Clock::now();
    if (token_ids.size() > impl_->max_context) {
        throw_context_length_exceeded(token_ids.size(), impl_->max_context);
    }
    (void)checked_token_count(token_ids.size());
    for (const TokenId token : token_ids) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("prompt token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    auto prepared                                = std::make_unique<PreparedPromptData>();
    prepared->token_ids                          = std::move(token_ids);
    prepared->identity.reusable                  = allow_prefix_identity;
    prepared->context_cache.retention            = runtime::RetentionClass::RecentPrivate;
    prepared->context_cache.update_session_index = false;
    prepared->prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

PreparedPrompt Frontend::prepare_continuation(PromptInput input, std::span<const TokenId> appended,
                                              const PreparationControl& control) const {
    PreparedPrompt prompt    = prepare(std::move(input), control);
    PreparedPromptData& data = PreparedPromptAccess::edit(prompt);
    if (appended.size() > impl_->max_context ||
        data.token_ids.size() > impl_->max_context - appended.size()) {
        throw_context_length_exceeded(appended.size() + data.token_ids.size(), impl_->max_context);
    }
    for (const TokenId token : appended) {
        if (!impl_->tokenizer->is_valid_token(token)) {
            throw std::out_of_range("continuation token is outside the checkpoint vocabulary: " +
                                    std::to_string(token));
        }
    }
    data.token_ids.insert(data.token_ids.end(), appended.begin(), appended.end());
    auto chat_state = std::make_shared<ChatPromptState>(chat_prompt_state(data));
    chat_state->resume_tokens.assign(appended.begin(), appended.end());
    data.frontend_state = std::move(chat_state);
    // The chat prompt's capture points sit mid-conversation here, where a conversation has no
    // sampling hidden: none is offered as a reuse candidate (Qwen 3.5's prepare_continuation).
    data.context_cache.opportunities.clear();
    data.starts_in_reasoning = false;
    data.may_open_reasoning  = false;
    data.continuation        = true;
    return prompt;
}

ReasoningGuardTokens Frontend::reasoning_guard_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return ReasoningGuardTokens{.close_suffix   = impl_->think_close,
                                .stop_token_ids = impl_->defaults.token_ids,
                                .think_close    = impl_->think_close,
                                .think_open     = impl_->think_open};
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->encode(text, {.parse_special_tokens = true});
}

std::string Frontend::detokenize_text(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->decode(token_ids);
}

std::vector<std::uint32_t>
Frontend::script_token_mask(std::span<const MaskedScript> scripts) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    const fi::Tokenizer& tokenizer = *impl_->tokenizer;
    return text::script_token_mask(
        tokenizer.vocab_size(), scripts, [&](std::size_t id) -> std::optional<std::string_view> {
            const auto token = static_cast<int>(id);
            if (!tokenizer.is_valid_token(token)) { return std::nullopt; }
            const text::DecodedTokenView decoded = tokenizer.decoded_token(token);
            if (decoded.special) { return std::nullopt; }
            return decoded.bytes;
        });
}

::ninfer::spec::NumberTokens Frontend::number_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    const fi::Tokenizer& tokenizer = *impl_->tokenizer;
    ::ninfer::spec::NumberTokens numbers(tokenizer.vocab_size());
    for (std::size_t id = 0; id < tokenizer.vocab_size(); ++id) {
        const auto token = static_cast<int>(id);
        if (!tokenizer.is_valid_token(token)) { continue; }
        const text::DecodedTokenView decoded = tokenizer.decoded_token(token);
        if (!decoded.special) { numbers.add(token, decoded.bytes); }
    }
    return numbers;
}

MediaCacheSummary Frontend::media_cache_summary() const {
    return impl_->media_cache ? vision::media_cache_summary(impl_->media_cache->stats())
                              : MediaCacheSummary{};
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    const PreparedPromptData& data = PreparedPromptAccess::view(prompt);
    const ChatPromptState& state   = chat_prompt_state(data);
    validate_tool_choice(tool_choice);
    OutputMatcher matcher;
    if (constraint) {
        require_constrainable(data.has_active_tools, data.continuation, caller_stop, output);
        // [THINK]reasoning[/THINK], if the model reasons, then the content; after a token prompt
        // the content alone.
        text::TurnFrame frame;
        if (state.chat) {
            frame.reasoning_open  = text::control_spelling(0);
            frame.reasoning_close = text::control_spelling(1);
        }
        matcher = OutputMatcher(impl_->constraints->compile(*constraint, frame));
    }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    return OutputSession::begin({.tokenizer = impl_->tokenizer,
                                 .turn = fi::Turn(*impl_->tokenizer, state.filtered_out_tool_names),
                                 .policy                  = std::move(policy),
                                 .raw                     = output.raw,
                                 .thinking_budget         = thinking.budget,
                                 .thinking_control_tokens = impl_->thinking_control,
                                 .resume_tokens           = state.resume_tokens,
                                 .matcher                 = std::move(matcher)});
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

} // namespace ninfer::models::mistral5
