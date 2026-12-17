#include "models/qwen3_5/frontend/frontend.h"

#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/output_constraint.h"
#include "models/qwen3_5/frontend/processor.h"
#include "models/qwen3_5/frontend/test_access.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/vision/media_cache.h"
#include "models/vision/media_preparation.h"
#include "models/vision/prefill_plan.h"
#include "text/grammar.h"
#include "text/script_mask.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen3_5 {
namespace {

using Json   = nlohmann::json;
using Clock  = std::chrono::steady_clock;
namespace fi = frontend;

constexpr std::string_view kThinkClose = "</think>";
// The format's tags. A tokenizer may mark them special (Qwen4's does): the output reading and the
// grammar still see their text, which closes the reasoning and delimits tool calls.
constexpr std::array<std::string_view, 4> kFormatTags = {"<think>", "</think>", "<tool_call>",
                                                         "</tool_call>"};

std::vector<TokenId> format_special_tokens(const fi::Tokenizer& tokenizer) {
    std::vector<TokenId> result;
    for (const std::string_view tag : kFormatTags) {
        const std::vector<TokenId> ids = tokenizer.encode(tag);
        if (ids.size() == 1 && tokenizer.is_special_token(ids.front())) {
            result.push_back(ids.front());
        }
    }
    return result;
}

// The thinking-budget control: this guidance, then the chat format's canonical close.
constexpr std::string_view kThinkingGuidance =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.";
static_assert(kMaximumVisionItemTokens == kMaximumMaxVisionTokens);

constexpr double kRescaleFactor = 1.0 / 255.0;
constexpr double kVideoFps      = 2.0;
constexpr int kVideoMinFrames   = 4;
constexpr int kVideoMaxFrames   = 768;

Json parse_resource_json(std::string_view bytes, std::string_view name) {
    try {
        Json result = Json::parse(bytes);
        if (!result.is_object()) {
            throw std::invalid_argument(std::string(name) + " must contain a JSON object");
        }
        return result;
    } catch (const nlohmann::json::exception& error) {
        throw std::invalid_argument("malformed " + std::string(name) + ": " + error.what());
    }
}

std::int64_t require_integer(const Json& object, std::string_view field,
                             std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an integer");
    }
    return object.at(key).get<std::int64_t>();
}

double require_number(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_number()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be a number");
    }
    return object.at(key).get<double>();
}

double number_or_default(const Json& object, std::string_view field, std::string_view resource,
                         double default_value) {
    const std::string key(field);
    return object.contains(key) ? require_number(object, field, resource) : default_value;
}

std::int64_t integer_or_default(const Json& object, std::string_view field,
                                std::string_view resource, std::int64_t default_value) {
    const std::string key(field);
    return object.contains(key) ? require_integer(object, field, resource) : default_value;
}

const Json& require_object(const Json& object, std::string_view field, std::string_view resource) {
    const std::string key(field);
    if (!object.contains(key) || !object.at(key).is_object()) {
        throw std::invalid_argument(std::string(resource) + "." + key + " must be an object");
    }
    return object.at(key);
}

std::uint64_t positive_u64(std::int64_t value, std::string_view field) {
    if (value <= 0) { throw std::invalid_argument(std::string(field) + " must be positive"); }
    return static_cast<std::uint64_t>(value);
}

void validate_pixel_pipeline(const Json& config, std::string_view resource) {
    for (const char* flag : {"do_resize", "do_rescale", "do_normalize", "do_convert_rgb"}) {
        if (config.contains(flag) && (!config[flag].is_boolean() || !config[flag].get<bool>())) {
            throw std::invalid_argument(std::string(resource) + "." + flag +
                                        " must be enabled for the compiled pixel pipeline");
        }
    }
    if (config.contains("resample") &&
        (!config["resample"].is_number_integer() || config["resample"].get<int>() != 3)) {
        throw std::invalid_argument(std::string(resource) +
                                    ".resample must select bicubic interpolation");
    }
    if (require_integer(config, "patch_size", resource) != 16 ||
        require_integer(config, "temporal_patch_size", resource) != 2 ||
        require_integer(config, "merge_size", resource) != 2) {
        throw std::invalid_argument(std::string(resource) +
                                    " does not match the compiled Vision patch geometry");
    }
    const auto require_half_triplet = [&](std::string_view field) {
        const std::string key(field);
        if (!config.contains(key) || !config.at(key).is_array() || config.at(key).size() != 3) {
            throw std::invalid_argument(std::string(resource) + "." + key +
                                        " must contain three values");
        }
        for (const Json& value : config.at(key)) {
            if (!value.is_number() || value.get<double>() != 0.5) {
                throw std::invalid_argument(std::string(resource) + "." + key +
                                            " does not match the compiled normalization");
            }
        }
    };
    require_half_triplet("image_mean");
    require_half_triplet("image_std");
    if (number_or_default(config, "rescale_factor", resource, kRescaleFactor) != kRescaleFactor) {
        throw std::invalid_argument(std::string(resource) +
                                    ".rescale_factor does not match the compiled normalization");
    }
}

fi::ProcessorOptions processor_options(const FrontendResources& resources) {
    const Json image =
        parse_resource_json(resources.preprocessor_config_json, "preprocessor_config.json");
    const Json video = parse_resource_json(resources.video_preprocessor_config_json,
                                           "video_preprocessor_config.json");
    validate_pixel_pipeline(image, "preprocessor_config.json");
    validate_pixel_pipeline(video, "video_preprocessor_config.json");

    const Json& image_size = require_object(image, "size", "preprocessor_config.json");
    const Json& video_size = require_object(video, "size", "video_preprocessor_config.json");

    fi::ProcessorOptions options;
    options.image_min_pixels =
        positive_u64(require_integer(image_size, "shortest_edge", "preprocessor_config.json.size"),
                     "image shortest_edge");
    options.image_max_pixels =
        positive_u64(require_integer(image_size, "longest_edge", "preprocessor_config.json.size"),
                     "image longest_edge");
    options.video_min_pixels = positive_u64(
        require_integer(video_size, "shortest_edge", "video_preprocessor_config.json.size"),
        "video shortest_edge");
    options.video_max_pixels = positive_u64(
        require_integer(video_size, "longest_edge", "video_preprocessor_config.json.size"),
        "video longest_edge");
    options.video_fps =
        number_or_default(video, "fps", "video_preprocessor_config.json", kVideoFps);
    options.video_min_frames = static_cast<int>(
        integer_or_default(video, "min_frames", "video_preprocessor_config.json", kVideoMinFrames));
    options.video_max_frames = static_cast<int>(
        integer_or_default(video, "max_frames", "video_preprocessor_config.json", kVideoMaxFrames));
    if (options.video_fps != kVideoFps || options.video_min_frames != kVideoMinFrames ||
        options.video_max_frames != kVideoMaxFrames) {
        throw std::invalid_argument(
            "video_preprocessor_config.json does not match registered sampling defaults");
    }

    return options;
}

void validate_tokenizer_config(const FrontendResources& resources) {
    const Json tokenizer_config =
        parse_resource_json(resources.tokenizer_config_json, "tokenizer_config.json");
    if (tokenizer_config.value("add_bos_token", true) ||
        tokenizer_config.value("add_prefix_space", true)) {
        throw std::invalid_argument(
            "tokenizer_config.json does not match Qwen3.5 tokenizer prefix semantics");
    }
    if (!tokenizer_config.contains("pad_token") || !tokenizer_config.at("pad_token").is_string() ||
        tokenizer_config.at("pad_token").get<std::string>() != "<|endoftext|>") {
        throw std::invalid_argument(
            "tokenizer_config.json does not use the official <|endoftext|> pad token");
    }
}

fi::CompiledChatTemplate compile_chat_template(const FrontendResources& resources,
                                               const std::filesystem::path& override_path) {
    validate_tokenizer_config(resources);
    nlohmann::ordered_json tokens = nlohmann::ordered_json::object();
    const auto config             = nlohmann::ordered_json::parse(resources.tokenizer_config_json);
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token",
                            "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) continue;
        const auto& value = config[key];
        if (value.is_string())
            tokens[key] = value;
        else if (value.is_object() && value.contains("content"))
            tokens[key] = value.at("content");
    }
    if (config.contains("additional_special_tokens"))
        tokens["additional_special_tokens"] = config["additional_special_tokens"];
    std::string source(resources.chat_template_jinja);
    std::string name = "artifact:chat_template.jinja";
    if (!override_path.empty()) {
        name = override_path.string();
        std::ifstream file(override_path, std::ios::binary | std::ios::ate);
        if (!file) throw std::invalid_argument("cannot read chat template: " + name);
        const auto size = file.tellg();
        if (size <= 0 || size > 16 * 1024 * 1024) {
            throw std::invalid_argument(
                "chat template must be a nonempty UTF-8 source file up to 16 MiB: " + name);
        }
        source.resize(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(source.data(), static_cast<std::streamsize>(source.size()))) {
            throw std::invalid_argument("cannot read chat template: " + name);
        }
    }
    return fi::CompiledChatTemplate::resolve(source, std::move(name), std::move(tokens));
}

[[noreturn]] void throw_context_length_exceeded(std::size_t prompt_tokens,
                                                std::uint32_t max_context, bool at_least = false) {
    throw RequestError(RequestErrorKind::ContextLengthExceeded,
                       context_length_message(prompt_tokens, max_context, at_least));
}

std::vector<fi::ChatMessage> convert_messages(std::vector<ChatMessage> messages) {
    std::vector<fi::ChatMessage> result;
    result.reserve(messages.size());
    for (ChatMessage& source : messages) {
        fi::ChatMessage target;
        target.role              = source.role;
        target.reasoning_content = std::move(source.reasoning_content);
        target.tool_call_id      = std::move(source.tool_call_id);
        target.tool_calls.reserve(source.tool_calls.size());
        for (ToolCall& call : source.tool_calls) {
            target.tool_calls.push_back(
                fi::ToolCall{.id             = std::move(call.id),
                             .name           = std::move(call.name),
                             .arguments_json = std::move(call.arguments_json)});
        }
        target.parts.reserve(source.parts.size());
        for (MessagePart& part : source.parts) {
            switch (part.kind) {
            case MessagePartKind::Text:
                target.parts.push_back(fi::ChatPart::text_part(std::move(part.text)));
                break;
            case MessagePartKind::Media: {
                if (part.media.bytes.empty()) {
                    throw std::invalid_argument("frontend media input contains no owning bytes");
                }
                fi::MediaData media;
                media.source_name         = std::move(part.media.source_name);
                media.media_type          = std::move(part.media.media_type);
                media.bytes               = std::move(part.media.bytes);
                media.image_resize_policy = part.media.image_resize_policy;
                switch (part.media.kind) {
                case MediaKind::Image:
                    target.parts.push_back(fi::ChatPart::image(std::move(media)));
                    break;
                case MediaKind::Video:
                    target.parts.push_back(fi::ChatPart::video(std::move(media)));
                    break;
                default:
                    throw std::invalid_argument("frontend media kind is invalid");
                }
                break;
            }
            default:
                throw std::invalid_argument("frontend message-part kind is invalid");
            }
        }
        result.push_back(std::move(target));
    }
    return result;
}

fi::ChatRenderOptions render_options(const PromptOptions& options,
                                     std::span<const PromptCacheMarker> cache_markers = {}) {
    fi::ChatRenderOptions rendered{.continuation              = options.continuation,
                                   .enable_thinking           = options.enable_thinking,
                                   .reasoning_effort          = options.reasoning_effort,
                                   .preserve_thinking         = options.preserve_thinking,
                                   .chat_template_kwargs_json = options.chat_template_kwargs_json,
                                   .add_vision_id             = options.add_vision_id,
                                   .tool_jsons                = options.tool_jsons};
    rendered.cache_markers.assign(cache_markers.begin(), cache_markers.end());
    return rendered;
}

std::uint32_t checked_token_count(std::size_t count) {
    if (count == 0) {
        throw std::invalid_argument("prepared prompt must contain at least one token");
    }
    if (count > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("prepared prompt token count exceeds the target domain");
    }
    return static_cast<std::uint32_t>(count);
}

void assign_text_positions(PreparedPromptData& prompt) {
    const std::size_t count = prompt.token_ids.size();
    prompt.token_types.assign(count, 0);
    prompt.positions.resize(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t index = 0; index < count; ++index) {
            if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("prepared prompt position exceeds int32 range");
            }
            prompt.positions[axis * count + index] = static_cast<std::int32_t>(index);
        }
    }
    prompt.rope_delta = 0;
}

// Appends text tokens to a prompt with Vision items. The M-RoPE positions are axis-major
// ([3][length]); a text token after the media sits at index + rope_delta on every axis, exactly
// where decoding would place a generated token, so the continuation reads the same positions the
// first reply was sampled at. The prompt must end with text (the chat template's thinking opener).
void append_text_positions(PreparedPromptData& prompt, std::span<const TokenId> appended) {
    const std::size_t old_count = prompt.token_ids.size();
    if (old_count == 0 || prompt.positions.size() != old_count * 3 ||
        prompt.token_types.size() != old_count) {
        throw std::logic_error("media continuation: prompt positions do not match its tokens");
    }
    const auto last = static_cast<std::int64_t>(old_count - 1) + prompt.rope_delta;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        if (prompt.token_types.back() != 0 ||
            prompt.positions[axis * old_count + old_count - 1] != last) {
            throw std::logic_error("media continuation: the prompt does not end with text");
        }
    }
    const std::size_t count = old_count + appended.size();
    if (static_cast<std::int64_t>(count - 1) + prompt.rope_delta >
        std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("prepared prompt position exceeds int32 range");
    }
    std::vector<std::int32_t> positions(count * 3);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        std::copy_n(prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * old_count),
                    old_count, positions.begin() + static_cast<std::ptrdiff_t>(axis * count));
        for (std::size_t index = old_count; index < count; ++index) {
            positions[axis * count + index] = static_cast<std::int32_t>(index) + prompt.rope_delta;
        }
    }
    prompt.positions = std::move(positions);
    prompt.token_ids.insert(prompt.token_ids.end(), appended.begin(), appended.end());
    prompt.token_types.resize(count, 0);
}

StopPolicy merge_stop_policy(const fi::Tokenizer& tokenizer, const StopPolicy& caller) {
    StopPolicy result;
    result.publish_stop_token = caller.publish_stop_token;
    const auto append_token   = [&](TokenId token) {
        if (!tokenizer.is_valid_token(token)) {
            throw std::invalid_argument("stop token id is outside the checkpoint vocabulary: " +
                                          std::to_string(token));
        }
        if (std::find(result.token_ids.begin(), result.token_ids.end(), token) ==
            result.token_ids.end()) {
            result.token_ids.push_back(token);
        }
    };
    if (caller.include_model_defaults) {
        for (const int token : tokenizer.default_stop_token_ids()) { append_token(token); }
    }
    for (const TokenId token : caller.token_ids) { append_token(token); }

    result.strings.reserve(caller.strings.size());
    for (const StopString& stop : caller.strings) {
        if (stop.text.empty()) { throw std::invalid_argument("stop string must not be empty"); }
        (void)ninfer::text::unicode_internal::utf8_codepoints(stop.text, "stop string");
        const auto duplicate = std::find_if(
            result.strings.begin(), result.strings.end(), [&](const StopString& existing) {
                return existing.text == stop.text && existing.channel == stop.channel &&
                       existing.include_in_output == stop.include_in_output;
            });
        if (duplicate == result.strings.end()) { result.strings.push_back(stop); }
    }
    return result;
}

std::optional<std::uint32_t> leading_instruction_boundary(std::span<const ChatRole> roles) {
    std::uint32_t leading = 0;
    while (leading < roles.size() &&
           (roles[leading] == ChatRole::System || roles[leading] == ChatRole::Developer)) {
        ++leading;
    }
    return leading != 0 ? std::optional<std::uint32_t>(leading) : std::nullopt;
}

PreparedContextCache
prepare_context_cache(ContextCacheHints hints, std::size_t message_count,
                      std::span<const std::optional<std::uint32_t>> message_boundaries,
                      std::span<const PromptCacheMarker> rendered_markers,
                      std::span<const std::optional<std::uint32_t>> cache_boundaries,
                      const std::vector<vision::Item>& vision_items,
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
        if (frontier == 0 || vision::splits_item(vision_items, frontier)) { return; }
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
        // of its last message's text (the declared point sits before the message's closing tokens):
        // a breakpoint adds a point to a request with one leading message and takes none away. An
        // earlier message whose end the client declared keeps only the declared candidate, and the
        // shallowest messages go first when the request reaches the context cache's bound.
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
// them, and so does a shared breakpoint the client puts inside a message, before its last part
// (the text before it is what later requests repeat; the end of the turn would mark the rest of
// the message instead). Any other capture point moves to the first execution frontier at or after
// it (the prefix up to there is history in every later turn), or is dropped when the prompt has
// none, except a private anchor marked to stay at its boundary (Frontend::prepare: a turn anchor
// where the prefill splits at captures only), which becomes no frontier of the request.
// `markers_inside_message` and `anchors_at_boundary` are indexed by the input order of the
// request's markers.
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

} // namespace

ModelSamplingDefaults default_sampling() {
    ModelSamplingDefaults sampling;
    sampling.thinking     = {.temperature       = 1.0F,
                             .top_k             = 20,
                             .top_p             = 0.95F,
                             .min_p             = 0.0F,
                             .presence_penalty  = 0.0F,
                             .frequency_penalty = 0.0F};
    sampling.non_thinking = {.temperature       = 0.7F,
                             .top_k             = 20,
                             .top_p             = 0.80F,
                             .min_p             = 0.0F,
                             .presence_penalty  = 1.5F,
                             .frequency_penalty = 0.0F};
    return sampling;
}

class Frontend::Impl {
public:
    Impl(const FrontendResources& resources, FrontendOptions options)
        : chat_template(compile_chat_template(resources, options.chat_template_path)),
          reasoning(fi::reasoning_serialization(chat_template.format())),
          tokenizer(resources.tokenizer),
          processor(options.vision_enabled ? processor_options(resources) : fi::ProcessorOptions{}),
          vision_enabled(options.vision_enabled), max_context(options.max_context),
          prefill_splits_at_rewrite_frontiers(options.prefill_splits_at_rewrite_frontiers) {
        if (options.max_context == 0) {
            throw std::invalid_argument("frontend max_context must be nonzero");
        }
        if (options.max_prompt_vision_tokens == 0) {
            throw std::invalid_argument("frontend max_prompt_vision_tokens must be nonzero");
        }
        const std::uint64_t vision_tokens =
            std::min<std::uint64_t>(options.max_context, options.max_prompt_vision_tokens);
        processor.max_vision_tokens = vision_tokens;
        if (options.max_item_vision_tokens == 0 ||
            options.max_item_vision_tokens > kMaximumVisionItemTokens) {
            throw std::invalid_argument("frontend max_item_vision_tokens is out of range");
        }
        if (vision_enabled && options.max_item_vision_tokens < kMaximumVisionItemTokens) {
            // Below the execution ceiling, media are resized to the configured item extent.
            fi::limit_item_vision_tokens(processor, options.max_item_vision_tokens);
        }
        if (vision_enabled) {
            const std::size_t minimum_live = vision::require_live_capacity(
                fi::kMediaGeometry, vision_tokens, options.media_live_bytes);
            media_cache = std::make_shared<vision::MediaPreprocessCache>(
                options.media_cache_bytes, options.media_live_bytes,
                options.media_preprocess_threads, minimum_live);
        }
        if (!tokenizer || resources.public_token_count != tokenizer->vocab_size()) {
            throw std::invalid_argument(
                "Frontend requires the parsed model tokenizer and public token domain");
        }
        sampling = default_sampling();
        for (const int token : tokenizer->default_stop_token_ids()) {
            if (!tokenizer->is_valid_token(token)) {
                throw std::invalid_argument(
                    "generation_config.json contains a stop token outside the vocabulary");
            }
            defaults.token_ids.push_back(token);
        }
        const std::string control = std::string(kThinkingGuidance) + std::string(reasoning.close);
        std::vector<TokenId> encoded = tokenizer->encode(control);
        if (encoded.empty()) {
            throw std::invalid_argument(
                "Qwen tokenizer cannot encode the canonical thinking control suffix");
        }
        format_specials = format_special_tokens(*tokenizer);
        const std::string exact =
            tokenizer->decode(encoded, fi::DecodeOptions{.skip_special_tokens = false});
        std::string presented;
        for (const TokenId token : encoded) {
            const fi::DecodedTokenView decoded = tokenizer->decoded_token(token);
            if (!decoded.special || std::find(format_specials.begin(), format_specials.end(),
                                              token) != format_specials.end()) {
                presented += decoded.bytes;
            }
        }
        if (exact != control || presented.find(kThinkClose) == std::string::npos) {
            throw std::invalid_argument(
                "Qwen tokenizer cannot present the canonical thinking control suffix");
        }
        for (const TokenId token : encoded) {
            if (std::find(defaults.token_ids.begin(), defaults.token_ids.end(), token) !=
                defaults.token_ids.end()) {
                throw std::invalid_argument(
                    "canonical thinking control suffix contains a default terminal token");
            }
        }
        thinking_control_tokens = std::make_shared<const std::vector<TokenId>>(std::move(encoded));
        constraints             = std::make_shared<fi::ConstraintCompiler>(
            tokenizer, defaults.token_ids, format_specials, options.grammar_cache_bytes,
            options.constraint_limits);
    }

    fi::CompiledChatTemplate chat_template;
    fi::ReasoningSerialization reasoning;
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    fi::ProcessorOptions processor;
    std::shared_ptr<vision::MediaPreprocessCache> media_cache;
    StopPolicy defaults;
    ModelSamplingDefaults sampling;
    std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens;
    std::vector<TokenId> format_specials;
    // Structured output: built lazily on the first constrained request (output_constraint.h).
    std::shared_ptr<fi::ConstraintCompiler> constraints;
    bool vision_enabled                      = true;
    std::uint32_t max_context                = 0;
    bool prefill_splits_at_rewrite_frontiers = true;
};

std::span<const std::int32_t> PreparedPromptData::position_axis(int axis) const {
    if (axis < 0 || axis >= 3 || positions.size() != token_ids.size() * 3) {
        throw std::out_of_range("invalid prepared-prompt position axis");
    }
    return std::span<const std::int32_t>(positions).subspan(
        static_cast<std::size_t>(axis) * token_ids.size(), token_ids.size());
}

PreparedPrompt::PreparedPrompt() noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<PreparedPromptData> data) noexcept
    : data_(std::move(data)) {}

PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PromptSummary PreparedPrompt::summary() const {
    if (data_ == nullptr) { throw std::logic_error("prepared prompt is empty"); }
    return PromptSummary{.starts_in_reasoning = data_->starts_in_reasoning,
                         .prompt_tokens       = checked_token_count(data_->token_ids.size()),
                         .has_media           = data_->has_media()};
}

PromptPreparationStats PreparedPrompt::preparation_stats() const noexcept {
    if (data_ == nullptr) { return {}; }
    const PrepareStats& stats = data_->prepare;
    return PromptPreparationStats{
        .seconds                       = stats.seconds,
        .media_preprocess_seconds      = stats.media_preprocess_seconds,
        .media_preprocess_work_seconds = stats.media_preprocess_work_seconds,
        .tokenize_seconds              = stats.tokenize_seconds,
        .media_items                   = stats.media_items,
        .media_bytes                   = stats.media_bytes,
        .raw_patches                   = stats.raw_patches,
        .vision_tokens                 = stats.vision_tokens,
        .patch_bytes                   = stats.patch_bytes,
        .media_cache_hits              = stats.media_cache_hits,
        .media_cache_misses            = stats.media_cache_misses,
        .media_singleflight_waits      = stats.media_singleflight_waits,
        .built_patch_bytes             = stats.built_patch_bytes,
        .reused_patch_bytes            = stats.reused_patch_bytes,
    };
}

std::span<const TokenId> PreparedPrompt::token_ids() const noexcept {
    return data_ != nullptr ? std::span<const TokenId>(data_->token_ids)
                            : std::span<const TokenId>{};
}

PreparedPrompt::operator bool() const noexcept { return data_ != nullptr; }

Frontend::Frontend(std::shared_ptr<const Impl> impl) noexcept : impl_(std::move(impl)) {}

Frontend::Frontend(const Frontend&)                = default;
Frontend& Frontend::operator=(const Frontend&)     = default;
Frontend::Frontend(Frontend&&) noexcept            = default;
Frontend& Frontend::operator=(Frontend&&) noexcept = default;
Frontend::~Frontend()                              = default;

const ModelSamplingDefaults& Frontend::sampling_defaults() const noexcept {
    return impl_->sampling;
}

Frontend make_frontend(const FrontendResources& resources, FrontendOptions options) {
    return Frontend(std::make_shared<const Frontend::Impl>(resources, options));
}

const PreparedPromptData& PreparedPromptAccess::view(const PreparedPrompt& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    return *prompt.data_;
}

PreparedPromptData PreparedPromptAccess::take(PreparedPrompt&& prompt) {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    auto data = std::move(prompt.data_);
    return std::move(*data);
}

PreparedPrompt PreparedPromptAccess::wrap(PreparedPromptData&& data) {
    return PreparedPrompt(std::make_unique<PreparedPromptData>(std::move(data)));
}

const PreparedPromptData& FrontendTestAccess::inspect(const PreparedPrompt& prompt) {
    return PreparedPromptAccess::view(prompt);
}

PreparedPrompt Frontend::prepare(PromptInput input, const PreparationControl& control) const {
    vision::check_preparation_control(control);
    const auto start              = Clock::now();
    const PromptOptions options   = input.options;
    ContextCacheHints cache_hints = std::move(input.context_cache);
    if (cache_hints.markers.size() > kMaximumExplicitPromptCacheMarkers) {
        throw std::invalid_argument("PromptInput supports at most four explicit cache markers");
    }
    std::vector<ChatRole> message_roles;
    message_roles.reserve(input.messages.size());
    for (const ChatMessage& message : input.messages) { message_roles.push_back(message.role); }
    const auto tool_call_output = fi::build_tool_call_output_contract(
        options.tool_jsons, options.filtered_out_tool_names, !options.tool_jsons.empty());
    const std::optional<std::uint32_t> leading_boundary =
        leading_instruction_boundary(message_roles);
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
        // may replace); the first execution frontier after it lies past the branch. Where the
        // prefill splits at every frontier, it moves to the boundary before the last reply that
        // starts before it, and from there to that reply's header, where the turn before the branch
        // closed: a request that only appends resumes right there and captures nothing more. With
        // no reply before it, no turn closed there and the marker leaves the request. Where the
        // prefill splits at captures only, no frontier keeps a resumed prefill on the cold passes,
        // and it stays at its boundary.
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
            !input.messages.empty()) {
            std::size_t bytes = 0;
            for (const MessagePart& part : input.messages.front().parts) {
                bytes += part.text.size();
            }
            if (marker.leading_instruction_bytes == bytes) { declared_message_ends[1] = true; }
        } else if (marker.location == PromptCacheMarkerLocation::MessagePartBoundary &&
                   marker.after_message_count != 0 &&
                   marker.after_message_count <= input.messages.size()) {
            const std::size_t parts = input.messages[marker.after_message_count - 1U].parts.size();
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
    const std::size_t message_count       = input.messages.size();
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }

    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.tool_call_output    = tool_call_output;
    result.has_active_tools    = !options.tool_jsons.empty();
    result.continuation = options.continuation == PromptContinuationMode::ContinueFinalAssistant;
    std::vector<std::optional<std::uint32_t>> message_boundaries;
    std::vector<std::optional<std::uint32_t>> cache_boundaries;
    if (has_media) {
        fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                                impl_->media_cache);
        fi::ProcessedInput processed;
        try {
            processed =
                processor.process(std::move(messages), render_options(options, rendered_markers),
                                  control, impl_->max_context);
        } catch (const vision::MediaError& error) { vision::throw_request_error(error); }
        result.token_ids.assign(processed.input_ids.begin(), processed.input_ids.end());
        result.starts_in_reasoning              = processed.starts_in_reasoning;
        result.token_types                      = std::move(processed.token_types);
        result.positions                        = std::move(processed.positions);
        result.rope_delta                       = processed.rope_delta;
        result.media_payloads                   = std::move(processed.media_payloads);
        result.vision_items                     = std::move(processed.vision_items);
        result.prepare.media_items              = processed.stats.media_items;
        result.prepare.media_bytes              = processed.stats.media_bytes;
        result.prepare.raw_patches              = processed.stats.raw_patches;
        result.prepare.vision_tokens            = processed.stats.vision_tokens;
        result.prepare.attention_pairs          = processed.stats.attention_pairs;
        result.prepare.patch_bytes              = processed.stats.patch_bytes;
        result.prepare.media_cache_hits         = processed.stats.media_cache_hits;
        result.prepare.media_cache_misses       = processed.stats.media_cache_misses;
        result.prepare.media_singleflight_waits = processed.stats.media_singleflight_waits;
        result.prepare.built_patch_bytes        = processed.stats.built_patch_bytes;
        result.prepare.reused_patch_bytes       = processed.stats.reused_patch_bytes;
        result.prepare.media_preprocess_seconds = processed.stats.media_preprocess_seconds;
        result.prepare.media_preprocess_work_seconds =
            processed.stats.media_preprocess_work_seconds;
        result.prepare.tokenize_seconds    = processed.tokenize_seconds;
        result.identity.rewrite_checkpoint = processed.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(processed.rewrite_execution_frontiers);
        message_boundaries = std::move(processed.message_boundaries);
        cache_boundaries   = std::move(processed.cache_boundaries);
    } else {
        const fi::RenderedChat rendered = impl_->chat_template.render(
            messages, render_options(options, rendered_markers), control);
        result.starts_in_reasoning  = rendered.starts_in_reasoning;
        const auto tokenize_started = Clock::now();
        fi::EncodedChat encoded     = fi::encode_rendered_chat(
            *impl_->tokenizer, rendered, static_cast<std::size_t>(impl_->max_context) + 1U);
        result.prepare.tokenize_seconds =
            std::chrono::duration<double>(Clock::now() - tokenize_started).count();
        vision::check_preparation_control(control, "tokenization");
        if (encoded.input_ids.size() > impl_->max_context) {
            // Tokenization stopped past the limit: count on, up to four times it, for the message.
            const std::size_t bound = std::size_t{impl_->max_context} * 4U;
            const std::size_t counted =
                fi::encode_rendered_chat(*impl_->tokenizer, rendered, bound + 1U).input_ids.size();
            throw_context_length_exceeded(counted, impl_->max_context, counted > bound);
        }
        result.token_ids                   = std::move(encoded.input_ids);
        result.identity.rewrite_checkpoint = encoded.rewrite_checkpoint;
        result.identity.rewrite_execution_frontiers =
            std::move(encoded.rewrite_execution_frontiers);
        message_boundaries = std::move(encoded.message_boundaries);
        cache_boundaries   = std::move(encoded.cache_boundaries);
        assign_text_positions(result);
    }
    (void)checked_token_count(result.token_ids.size());
    result.identity.reusable = true;
    std::optional<std::uint32_t> leading_end;
    if (leading_boundary && *leading_boundary < message_boundaries.size() &&
        message_boundaries[*leading_boundary]) {
        leading_end = *message_boundaries[*leading_boundary];
    }
    for (std::size_t index = 0; index < rendered_markers.size() && index < cache_boundaries.size();
         ++index) {
        const auto location = rendered_markers[index].location;
        if ((location == PromptCacheMarkerLocation::ToolBoundary ||
             location == PromptCacheMarkerLocation::LeadingInstructionBoundary) &&
            cache_boundaries[index]) {
            leading_end = std::max(leading_end.value_or(0U), *cache_boundaries[index]);
        }
    }
    result.context_cache = prepare_context_cache(
        std::move(cache_hints), message_count, message_boundaries, rendered_markers,
        cache_boundaries, result.vision_items, engine_tool_marker_index, leading_boundary,
        declared_message_ends, checked_token_count(result.token_ids.size()));
    place_capture_points(result, leading_end, markers_inside_message, anchors_at_boundary);
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

std::uint32_t Frontend::count_tokens(PromptInput input, const PreparationControl& control) const {
    vision::check_preparation_control(control);
    const PromptOptions options           = input.options;
    std::vector<fi::ChatMessage> messages = convert_messages(std::move(input.messages));
    const bool has_media =
        std::any_of(messages.begin(), messages.end(),
                    [](const fi::ChatMessage& message) { return message.has_media(); });
    if (has_media && !impl_->vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
    if (!has_media) {
        const fi::RenderedChat rendered =
            impl_->chat_template.render(messages, render_options(options), control);
        const std::uint32_t count = checked_token_count(
            fi::encode_rendered_chat(*impl_->tokenizer, rendered).input_ids.size());
        vision::check_preparation_control(control, "tokenization");
        return count;
    }

    fi::Processor processor(*impl_->tokenizer, impl_->chat_template, impl_->processor,
                            impl_->media_cache);
    try {
        return checked_token_count(
            processor.count_tokens(std::move(messages), render_options(options), control));
    } catch (const vision::MediaError& error) { vision::throw_request_error(error); }
}

MediaCacheSummary Frontend::media_cache_summary() const {
    if (impl_ == nullptr || !impl_->media_cache) { return {}; }
    return vision::media_cache_summary(impl_->media_cache->stats());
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
    auto prepared              = std::make_unique<PreparedPromptData>();
    PreparedPromptData& result = *prepared;
    result.token_ids           = std::move(token_ids);
    assign_text_positions(result);
    result.identity.reusable                  = allow_prefix_identity;
    result.context_cache.retention            = runtime::RetentionClass::RecentPrivate;
    result.context_cache.update_session_index = false;
    result.prepare.seconds = std::chrono::duration<double>(Clock::now() - start).count();
    return PreparedPrompt(std::move(prepared));
}

PreparedPrompt Frontend::prepare_continuation(PromptInput input, std::span<const TokenId> appended,
                                              const PreparationControl& control) const {
    PreparedPrompt prompt    = prepare(std::move(input), control);
    PreparedPromptData& data = *prompt.data_;
    if (!data.starts_in_reasoning) {
        throw std::invalid_argument(
            "reasoning continuation requires a prompt that starts in thinking");
    }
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
    if (data.has_media()) {
        append_text_positions(data, appended);
    } else {
        data.token_ids.insert(data.token_ids.end(), appended.begin(), appended.end());
        assign_text_positions(data);
    }
    (void)checked_token_count(data.token_ids.size());
    // A continuation must not register the chat prompt's capture points as reuse candidates: they
    // sit mid-conversation here, and a conversation has no sampling hidden at a mid-prompt
    // frontier. A later request matching one exactly takes the zero-suffix path and dies on the
    // missing tail hidden (measured: engine-wide FATAL after a close-retry continuation). The
    // conversation's own end state stays publishable.
    data.context_cache.opportunities.clear();
    // The appended tokens are the reply so far plus the closing suffix: decoding resumes in
    // content, where the tool-call contract of the chat prompt still applies.
    data.starts_in_reasoning = false;
    data.continuation        = true;
    return prompt;
}

ReasoningGuardTokens Frontend::reasoning_guard_tokens() const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    ReasoningGuardTokens tokens;
    // The bare canonical close, not the thinking-budget message: the reply chose to stop, it was
    // not cut short.
    tokens.close_suffix   = impl_->tokenizer->encode(impl_->reasoning.close);
    tokens.stop_token_ids = impl_->defaults.token_ids;
    tokens.think_close    = impl_->tokenizer->encode(kThinkClose);
    tokens.think_open     = impl_->tokenizer->encode(impl_->reasoning.open);
    return tokens;
}

std::vector<TokenId> Frontend::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("frontend is empty"); }
    return impl_->tokenizer->encode(text);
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
            const fi::DecodedTokenView decoded = tokenizer.decoded_token(token);
            if (decoded.special) { return std::nullopt; }
            return decoded.bytes;
        });
}

OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,
                                            const StopPolicy& caller_stop,
                                            const OutputOptions& output,
                                            const ThinkingControlOptions& thinking,
                                            const std::optional<OutputConstraint>& constraint,
                                            const ToolChoice& tool_choice) const {
    if (prompt.data_ == nullptr) { throw std::invalid_argument("prepared prompt is empty"); }
    fi::validate_tool_choice(tool_choice);
    std::unique_ptr<text::GrammarSession> grammar;
    if (constraint) {
        grammar = fi::make_constraint_session(*impl_->constraints, *prompt.data_, *constraint,
                                              caller_stop, output, impl_->reasoning.close);
    }
    StopPolicy policy = merge_stop_policy(*impl_->tokenizer, caller_stop);
    if (output.raw) { policy.publish_stop_token = true; }
    return OutputSession(
        impl_->tokenizer, std::move(policy), output, prompt.data_->starts_in_reasoning,
        impl_->reasoning.close, impl_->reasoning.tool_call, impl_->format_specials, thinking,
        impl_->thinking_control_tokens, prompt.data_->tool_call_output, std::move(grammar));
}

const StopPolicy& Frontend::default_stop_policy() const noexcept { return impl_->defaults; }

ChatFormat Frontend::chat_format() const noexcept { return impl_->chat_template.format(); }

} // namespace ninfer::models::qwen3_5
