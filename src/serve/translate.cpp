#include "serve/translate.h"
#include "serve/request_json.h"

#include "runtime/contract/sampling.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::serve {

GenerationRequest media_as_text(GenerationRequest req) {
    for (ChatTurn& message : req.messages) {
        for (ContentPart& part : message.content) {
            if (part.kind != ContentKind::Image && part.kind != ContentKind::Video) { continue; }
            ContentPart text;
            text.kind                 = ContentKind::Text;
            text.type_raw             = "text";
            text.text                 = part.kind == ContentKind::Image
                                            ? "[An image was attached here, but this model cannot see images.]"
                                            : "[A video was attached here, but this model cannot see videos.]";
            text.cache_boundary_after = part.cache_boundary_after;
            part                      = std::move(text);
        }
    }
    return req;
}

namespace {

std::uint64_t random_seed() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    return rng();
}

[[noreturn]] void invalid_sampling(std::string message, std::string param) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    throw ApiException(std::move(error));
}

[[noreturn]] void invalid_prompt_option(std::string message, std::string param, std::string code) {
    ApiError error;
    error.message = std::move(message);
    error.param   = std::move(param);
    error.code    = std::move(code);
    throw ApiException(std::move(error));
}

ninfer::SamplingOverrides resolve_sampling_overrides(const SamplingParams& request,
                                                     const ServeOptions& server) {
    ninfer::SamplingOverrides sampling = server.sampling_overrides;
    if (request.temperature) { sampling.temperature = static_cast<float>(*request.temperature); }
    if (request.top_p) { sampling.top_p = static_cast<float>(*request.top_p); }
    if (request.min_p) { sampling.min_p = static_cast<float>(*request.min_p); }
    if (request.top_k) { sampling.top_k = static_cast<std::int32_t>(*request.top_k); }
    if (request.presence_penalty) {
        sampling.presence_penalty = static_cast<float>(*request.presence_penalty);
    }
    if (request.frequency_penalty) {
        sampling.frequency_penalty = static_cast<float>(*request.frequency_penalty);
    }
    if (request.seed) {
        sampling.seed = *request.seed;
    } else if (server.sampling_overrides.seed) {
        sampling.seed = *server.sampling_overrides.seed;
    } else {
        sampling.seed = random_seed();
    }

    const auto finite = [](const std::optional<float>& value) {
        return !value || std::isfinite(*value);
    };
    if (!finite(sampling.temperature) || !finite(sampling.top_p) || !finite(sampling.min_p) ||
        !finite(sampling.presence_penalty) || !finite(sampling.frequency_penalty)) {
        invalid_sampling("sampling parameters must be finite", "sampling");
    }
    if (sampling.temperature && (*sampling.temperature < 0.0F || *sampling.temperature > 2.0F)) {
        invalid_sampling("temperature must be in [0,2]", "temperature");
    }
    if (sampling.top_p && (*sampling.top_p < 0.0F || *sampling.top_p > 1.0F)) {
        invalid_sampling("top_p must be in [0,1]", "top_p");
    }
    // top_k: the loaded model's sampling contract checks it against its cap when the request is
    // submitted (InvalidSampling, HTTP 400 on the top_k field).
    if (sampling.min_p && (*sampling.min_p < 0.0F || *sampling.min_p > 1.0F)) {
        invalid_sampling("min_p must be in [0,1]", "min_p");
    }
    if (sampling.presence_penalty &&
        (*sampling.presence_penalty < -2.0F || *sampling.presence_penalty > 2.0F)) {
        invalid_sampling("presence_penalty must be in [-2,2]", "presence_penalty");
    }
    if (sampling.frequency_penalty &&
        (*sampling.frequency_penalty < -2.0F || *sampling.frequency_penalty > 2.0F)) {
        invalid_sampling("frequency_penalty must be in [-2,2]", "frequency_penalty");
    }
    if (server.greedy) { sampling.temperature = 0.0F; }
    return sampling;
}

std::vector<const ToolDefinition*> effective_tools(const GenerationRequest& request) {
    std::vector<const ToolDefinition*> tools;
    if (!request.uses_tools()) { return tools; }
    tools.reserve(request.tools.size());
    for (const ToolDefinition& tool : request.tools) { tools.push_back(&tool); }
    return tools;
}

std::string render_tool_definition(const ToolDefinition& tool) {
    using Json  = RequestJson;
    Json schema = Json::parse(tool.input_schema_json);
    Json function{{"name", tool.name}, {"parameters", std::move(schema)}, {"strict", false}};
    if (!tool.description.empty()) { function["description"] = tool.description; }
    if (tool.input_examples_json) {
        function["input_examples"] = Json::parse(*tool.input_examples_json);
    }
    return Json{{"type", "function"}, {"function", std::move(function)}}.dump();
}

// The Qwen3.8 template raises on every effort but xhigh, medium, and low, and it lives in the
// artifact, so the wider OpenAI and Anthropic vocabularies fold onto those tiers here rather than
// in the template: high, max, and adaptive render as xhigh; minimal renders as low. The Qwen3.6
// template ignores the effort.
ninfer::ReasoningEffort qwen_reasoning_effort(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
    case RequestedReasoningEffort::Off:
        return ninfer::ReasoningEffort::None;
    case RequestedReasoningEffort::Minimal:
    case RequestedReasoningEffort::Low:
        return ninfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
        return ninfer::ReasoningEffort::Medium;
    case RequestedReasoningEffort::High:
    case RequestedReasoningEffort::XHigh:
    case RequestedReasoningEffort::Max:
    case RequestedReasoningEffort::Adaptive:
        break;
    }
    return ninfer::ReasoningEffort::XHigh;
}

// The Qwen4 template raises on every effort but xhigh, high, low and off (its default is high).
// The protocol names fold onto those tiers upward, as for Qwen3.8: minimal renders as low, medium
// and adaptive as high, max as xhigh; none and off disable thinking (the frontend renders off).
ninfer::ReasoningEffort qwen4_reasoning_effort(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
    case RequestedReasoningEffort::Off:
        return ninfer::ReasoningEffort::None;
    case RequestedReasoningEffort::Minimal:
    case RequestedReasoningEffort::Low:
        return ninfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
    case RequestedReasoningEffort::High:
    case RequestedReasoningEffort::Adaptive:
        return ninfer::ReasoningEffort::High;
    case RequestedReasoningEffort::XHigh:
    case RequestedReasoningEffort::Max:
        break;
    }
    return ninfer::ReasoningEffort::XHigh;
}

// The Inkling 2 template maps every name to its own level, so the name passes as is. It has no
// adaptive level: adaptive leaves the effort to the template's default (0.9) with thinking on.
std::optional<ninfer::ReasoningEffort>
inkling2_reasoning_effort(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
    case RequestedReasoningEffort::Off:
        return ninfer::ReasoningEffort::None;
    case RequestedReasoningEffort::Minimal:
        return ninfer::ReasoningEffort::Minimal;
    case RequestedReasoningEffort::Low:
        return ninfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
        return ninfer::ReasoningEffort::Medium;
    case RequestedReasoningEffort::High:
        return ninfer::ReasoningEffort::High;
    case RequestedReasoningEffort::XHigh:
        return ninfer::ReasoningEffort::XHigh;
    case RequestedReasoningEffort::Max:
        return ninfer::ReasoningEffort::Max;
    case RequestedReasoningEffort::Adaptive:
        break;
    }
    return std::nullopt;
}

// The Mistral 5 template takes low, high and max: none, minimal and off fold to low, medium to
// high, xhigh to max; adaptive leaves the effort to the template's default.
std::optional<ninfer::ReasoningEffort>
mistral5_reasoning_effort(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
    case RequestedReasoningEffort::Off:
    case RequestedReasoningEffort::Minimal:
    case RequestedReasoningEffort::Low:
        return ninfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
    case RequestedReasoningEffort::High:
        return ninfer::ReasoningEffort::High;
    case RequestedReasoningEffort::XHigh:
    case RequestedReasoningEffort::Max:
        return ninfer::ReasoningEffort::Max;
    case RequestedReasoningEffort::Adaptive:
        break;
    }
    return std::nullopt;
}

// The Muse Glimmer template raises on every effort but low, medium, high and xhigh (its default is
// xhigh): none, off and minimal fold to low (it has no thinking switch), max to xhigh; adaptive
// leaves the effort to the template's default.
std::optional<ninfer::ReasoningEffort>
glimmer_reasoning_effort(RequestedReasoningEffort effort) noexcept {
    switch (effort) {
    case RequestedReasoningEffort::None:
    case RequestedReasoningEffort::Off:
    case RequestedReasoningEffort::Minimal:
    case RequestedReasoningEffort::Low:
        return ninfer::ReasoningEffort::Low;
    case RequestedReasoningEffort::Medium:
        return ninfer::ReasoningEffort::Medium;
    case RequestedReasoningEffort::High:
        return ninfer::ReasoningEffort::High;
    case RequestedReasoningEffort::XHigh:
    case RequestedReasoningEffort::Max:
        return ninfer::ReasoningEffort::XHigh;
    case RequestedReasoningEffort::Adaptive:
        break;
    }
    return std::nullopt;
}

std::optional<ninfer::ReasoningEffort>
family_reasoning_effort(RequestedReasoningEffort effort, ReasoningEffortFamily family) noexcept {
    switch (family) {
    case ReasoningEffortFamily::Qwen:
        break;
    case ReasoningEffortFamily::Qwen4:
        return qwen4_reasoning_effort(effort);
    case ReasoningEffortFamily::Inkling2:
        return inkling2_reasoning_effort(effort);
    case ReasoningEffortFamily::Mistral5:
        return mistral5_reasoning_effort(effort);
    case ReasoningEffortFamily::Glimmer:
        return glimmer_reasoning_effort(effort);
    }
    return qwen_reasoning_effort(effort);
}

} // namespace

ReasoningEffortFamily reasoning_effort_family(ninfer::ChatFormat format) noexcept {
    switch (format) {
    case ninfer::ChatFormat::Qwen3_5:
        break;
    case ninfer::ChatFormat::Qwen4:
        return ReasoningEffortFamily::Qwen4;
    case ninfer::ChatFormat::Inkling2:
        return ReasoningEffortFamily::Inkling2;
    case ninfer::ChatFormat::Mistral5:
        return ReasoningEffortFamily::Mistral5;
    case ninfer::ChatFormat::Glimmer:
        return ReasoningEffortFamily::Glimmer;
    }
    return ReasoningEffortFamily::Qwen;
}

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& request,
                                                 const ServeOptions& server,
                                                 ReasoningEffortFamily family) {
    using Json  = RequestJson;
    Json kwargs = request.chat_template_kwargs_json.empty()
                      ? Json::object()
                      : Json::parse(request.chat_template_kwargs_json);
    if (!kwargs.is_object())
        invalid_prompt_option("chat_template_kwargs must be an object", "chat_template_kwargs",
                              "invalid_template_option");
    auto merge_boolean = [&](const char* key, std::optional<bool> typed) {
        if (!kwargs.contains(key) || kwargs[key].is_null()) {
            kwargs.erase(key);
            return typed;
        }
        if (!kwargs[key].is_boolean())
            invalid_prompt_option(std::string(key) + " must be a boolean", key,
                                  "invalid_template_option");
        const bool nested = kwargs[key].get<bool>();
        if (typed && *typed != nested)
            invalid_prompt_option(std::string("conflicting ") + key + " values", key,
                                  "conflicting_template_option");
        kwargs.erase(key);
        return std::optional<bool>(nested);
    };
    auto thinking = merge_boolean("enable_thinking", request.enable_thinking);
    auto preserve = merge_boolean("preserve_thinking", request.preserve_thinking);
    auto effort   = request.reasoning_effort;
    auto level    = request.reasoning_effort_level;
    if (kwargs.contains("reasoning_effort") && !kwargs["reasoning_effort"].is_null()) {
        const Json& nested = kwargs["reasoning_effort"];
        if (nested.is_number()) {
            const double nested_level = nested.get<double>();
            if (effort || (level && *level != nested_level))
                invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                      "conflicting_template_option");
            level = nested_level;
        } else if (nested.is_string()) {
            const auto nested_effort = parse_requested_reasoning_effort(nested.get<std::string>());
            if (!nested_effort)
                invalid_prompt_option("invalid reasoning_effort", "reasoning_effort",
                                      "invalid_template_option");
            if (level || (effort && effort != nested_effort))
                invalid_prompt_option("conflicting reasoning_effort values", "reasoning_effort",
                                      "conflicting_template_option");
            effort = nested_effort;
        } else {
            invalid_prompt_option("reasoning_effort must be a string or a number",
                                  "reasoning_effort", "invalid_template_option");
        }
    }
    kwargs.erase("reasoning_effort");
    if (level) {
        if (family != ReasoningEffortFamily::Inkling2)
            invalid_prompt_option("this model takes a reasoning effort name, not a number",
                                  "reasoning_effort", "invalid_template_option");
        if (!(*level >= 0.0 && *level <= 0.99))
            invalid_prompt_option("reasoning_effort must be a number in [0, 0.99]",
                                  "reasoning_effort", "invalid_template_option");
    }
    ResolvedPromptSemantics result{
        .enable_thinking   = thinking ? thinking : server.enable_thinking,
        .preserve_thinking = preserve ? preserve : server.preserve_thinking,
    };
    if (effort || level) {
        const bool enables = effort ? *effort != RequestedReasoningEffort::None &&
                                          *effort != RequestedReasoningEffort::Off
                                    : *level != 0.0;
        if (thinking && *thinking != enables)
            invalid_prompt_option("reasoning effort conflicts with enable_thinking",
                                  "reasoning_effort", "conflicting_template_option");
        // A request effort overrides the server's thinking default.
        result.enable_thinking = enables;
    }
    if (level) {
        result.reasoning_effort_level = level;
        kwargs["reasoning_effort"]    = *level;
    } else if (effort) {
        result.reasoning_effort = family_reasoning_effort(*effort, family);
    }
    // --default-reasoning-effort, for a thinking request that names no effort (or Inkling 2's
    // adaptive, which leaves it to the default). It does not turn thinking on: enable_thinking
    // stays as resolved.
    if (!result.reasoning_effort && !result.reasoning_effort_level &&
        result.enable_thinking != false) {
        if (server.default_reasoning_effort_level && family == ReasoningEffortFamily::Inkling2) {
            result.reasoning_effort_level = server.default_reasoning_effort_level;
            kwargs["reasoning_effort"]    = *server.default_reasoning_effort_level;
        } else if (server.default_reasoning_effort) {
            result.reasoning_effort =
                family_reasoning_effort(*server.default_reasoning_effort, family);
        }
    }
    result.chat_template_kwargs_json = kwargs.dump();
    if (request.continuation == ninfer::PromptContinuationMode::ContinueFinalAssistant &&
        result.enable_thinking == true) {
        invalid_prompt_option("assistant prefill cannot be combined with enabled thinking",
                              "messages", "assistant_prefill_not_supported");
    }
    return result;
}

ninfer::PromptInput to_prompt_input(const GenerationRequest& request,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media) {
    ninfer::PromptInput input;
    input.messages.reserve(request.messages.size());
    for (std::size_t turn_index = 0; turn_index < request.messages.size(); ++turn_index) {
        const ChatTurn& turn = request.messages[turn_index];
        ninfer::ChatMessage message;
        message.role              = turn.role;
        message.reasoning_content = turn.reasoning_content;
        message.tool_call_id      = turn.tool_call_id;
        message.tool_calls.reserve(turn.tool_calls.size());
        for (const ToolCall& call : turn.tool_calls) {
            message.tool_calls.push_back(ninfer::ToolCall{call.id, call.name, call.arguments_json});
        }

        if (turn.role == ChatRole::Tool && turn.tool_result_is_error) {
            ninfer::MessagePart error;
            error.text = "[tool_error]\n";
            message.parts.push_back(std::move(error));
        }

        std::uint64_t text_bytes = 0;
        for (std::size_t part_index = 0; part_index < turn.content.size(); ++part_index) {
            const ContentPart& part = turn.content[part_index];
            if (part.kind == ContentKind::Text) {
                ninfer::MessagePart text;
                text.text = part.text;
                message.parts.push_back(std::move(text));
                if (part.text.size() > std::numeric_limits<std::uint32_t>::max() - text_bytes) {
                    throw std::invalid_argument("cacheable instruction text exceeds uint32");
                }
                text_bytes += part.text.size();
            } else if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                if (!acquire_media) {
                    throw std::logic_error("media acquisition callback is not configured");
                }
                ninfer::MessagePart media;
                media.kind  = ninfer::MessagePartKind::Media;
                media.media = acquire_media(part);
                message.parts.push_back(std::move(media));
            } else {
                ApiError error;
                error.message = "content type '" + part.type_raw + "' is not supported";
                error.param   = "messages";
                error.code    = "modality_not_supported";
                throw ApiException(std::move(error));
            }
            if (part.cache_boundary_after) {
                if (turn_index >= std::numeric_limits<std::uint32_t>::max() ||
                    part_index >= std::numeric_limits<std::uint32_t>::max()) {
                    throw std::overflow_error("conversation cache boundary exceeds uint32");
                }
                const bool leading_instruction =
                    turn_index == 0 &&
                    (turn.role == ChatRole::System || turn.role == ChatRole::Developer) &&
                    part.kind == ContentKind::Text;
                if (leading_instruction) {
                    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                        .kind     = part.cache_boundary_after->kind,
                        .evidence = part.cache_boundary_after->evidence,
                        .location = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
                        .leading_instruction_bytes = static_cast<std::uint32_t>(text_bytes),
                    });
                } else {
                    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                        .after_message_count = static_cast<std::uint32_t>(turn_index + 1U),
                        .kind                = part.cache_boundary_after->kind,
                        .evidence            = part.cache_boundary_after->evidence,
                        .location = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                        .after_message_part_count =
                            static_cast<std::uint32_t>(message.parts.size()),
                    });
                }
            }
        }
        input.messages.push_back(std::move(message));
        if (turn.cache_boundary_after) {
            if (input.messages.size() > std::numeric_limits<std::uint32_t>::max()) {
                throw std::overflow_error("conversation cache boundary exceeds uint32");
            }
            input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                .after_message_count = static_cast<std::uint32_t>(input.messages.size()),
                .kind                = turn.cache_boundary_after->kind,
                .evidence            = turn.cache_boundary_after->evidence,
                .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
            });
        }
    }

    input.options.continuation                     = request.continuation;
    input.options.enable_thinking                  = semantics.enable_thinking;
    input.options.reasoning_effort                 = semantics.reasoning_effort;
    input.options.preserve_thinking                = semantics.preserve_thinking;
    input.options.chat_template_kwargs_json        = semantics.chat_template_kwargs_json;
    input.options.add_vision_id                    = false;
    input.options.filtered_out_tool_names          = request.filtered_out_tool_names;
    const std::vector<const ToolDefinition*> tools = effective_tools(request);
    input.options.tool_jsons.reserve(tools.size());
    for (std::size_t index = 0; index < tools.size(); ++index) {
        input.options.tool_jsons.push_back(render_tool_definition(*tools[index]));
        if (tools[index]->cache_boundary_after) {
            input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
                .kind             = tools[index]->cache_boundary_after->kind,
                .evidence         = tools[index]->cache_boundary_after->evidence,
                .location         = ninfer::PromptCacheMarkerLocation::ToolBoundary,
                .after_tool_count = static_cast<std::uint32_t>(index + 1U),
            });
        }
    }
    input.context_cache.allow_engine_automatic_shared_prefixes =
        request.allow_engine_automatic_shared_prefixes;
    return input;
}

ninfer::RequestOptions to_request_options(const GenerationRequest& request,
                                          const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics,
                                          bool allow_prefix_reuse) {
    ninfer::RequestOptions options;
    // Structured output. options.tool_choice stays at its default (Auto,
    // ToolConstraintMode::Automatic): the serve layer rejects required/named choices and
    // constrained requests with active tools.
    options.constraint                        = request.constraint;
    options.execution.requested_output_tokens = static_cast<std::uint32_t>(request.max_tokens);
    options.execution.allow_prefix_reuse      = allow_prefix_reuse;
    if (semantics.enable_thinking != false) {
        options.execution.thinking.budget =
            request.thinking_budget ? request.thinking_budget : server.default_thinking_budget;
        if (server.answer_reserve != 0) {
            options.execution.thinking.answer_reserve = server.answer_reserve;
        }
    }
    options.execution.sampling = resolve_sampling_overrides(request.sampling, server);
    // A constrained request samples without presence penalty unless the client sets one. The
    // grammar narrows the legal tokens; a penalty on the ones already used (quotes, braces, keys)
    // would bias the choice among them. Overrides the server default and the model preset.
    if (request.constraint && !request.sampling.presence_penalty) {
        options.execution.sampling.presence_penalty = 0.0F;
    }
    options.output.raw = false;
    // Constrained output is text only: the grammar never emits the tool-call special tokens.
    options.output.preserve_special_tokens =
        !request.constraint && (request.uses_tools() || request.has_tool_history());
    options.output.tool_name_max_length = static_cast<std::uint32_t>(request.tool_name_max_length);
    options.stop.strings.reserve(request.stop_strings.size() *
                                 (request.stop_strings_apply_to_reasoning ? 2U : 1U));
    for (const std::string& stop : request.stop_strings) {
        if (!stop.empty()) {
            options.stop.strings.push_back(
                ninfer::StopString{.text              = stop,
                                   .channel           = ninfer::OutputChannel::Content,
                                   .include_in_output = false});
            if (request.stop_strings_apply_to_reasoning) {
                options.stop.strings.push_back(
                    ninfer::StopString{.text              = stop,
                                       .channel           = ninfer::OutputChannel::Reasoning,
                                       .include_in_output = false});
            }
        }
    }
    return options;
}

void validate_server_sampling(const ninfer::ModelSamplingDefaults& defaults,
                              const ninfer::SamplingOverrides& overrides) {
    for (const ninfer::SamplingMode mode :
         {ninfer::SamplingMode::Thinking, ninfer::SamplingMode::NonThinking}) {
        try {
            (void)ninfer::runtime::resolve_sampling(defaults, mode, overrides);
        } catch (const ninfer::RequestError& error) {
            throw std::invalid_argument(std::string("server sampling options: ") + error.what());
        }
    }
}

} // namespace ninfer::serve
