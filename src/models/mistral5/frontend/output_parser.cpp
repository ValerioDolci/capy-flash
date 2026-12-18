#include "models/mistral5/frontend/output_parser.h"

#include "models/mistral5/frontend/python_json.h"
#include "text/unicode.h"
#include "text/utf8_stream.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::mistral5::frontend {
namespace {

namespace uni = ninfer::text::unicode_internal;

// Python's str.isspace, which str.strip and str.rstrip remove.
bool python_space(std::int32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 || cp == 0xa0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 ||
           cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

// Byte offsets of `text` without its leading and its trailing whitespace: [begin, end).
std::pair<std::size_t, std::size_t> content_span(std::string_view text) {
    std::size_t begin = text.size();
    std::size_t end   = 0;
    for (const uni::CodepointSpan& cp : uni::utf8_codepoints(text, "Mistral 5 output")) {
        if (python_space(cp.value)) { continue; }
        begin = std::min(begin, cp.offset);
        end   = cp.offset + cp.length;
    }
    return begin < end ? std::pair{begin, end} : std::pair{text.size(), text.size()};
}

std::string valid_utf8(std::string_view bytes) {
    text::Utf8Stream stream;
    std::string out = stream.push(bytes);
    out += stream.finish();
    return out;
}

std::string python_strip(std::string_view text) {
    const auto [begin, end] = content_span(text);
    return std::string(text.substr(begin, end - begin));
}

// The tool-name charset the request parsers accept, so a call can be echoed back next turn.
bool valid_tool_name(std::string_view name) {
    return !name.empty() && std::all_of(name.begin(), name.end(), [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '_' || c == '-';
    });
}

} // namespace

OutputParser::OutputParser(const Tokenizer& tokenizer,
                           std::vector<std::string> filtered_out_tool_names)
    : tokenizer_(&tokenizer), filtered_out_tool_names_(std::move(filtered_out_tool_names)),
      text_(tokenizer) {
    ids_.bos          = tokenizer.bos_id();
    ids_.eos          = tokenizer.eos_id();
    ids_.think        = tokenizer.require_special_token("[THINK]");
    ids_.think_end    = tokenizer.require_special_token("[/THINK]");
    ids_.tool_calls   = tokenizer.require_special_token("[TOOL_CALLS]");
    ids_.args         = tokenizer.require_special_token("[ARGS]");
    ids_.call_id      = tokenizer.require_special_token("[CALL_ID]");
    ids_.inst         = tokenizer.require_special_token("[INST]");
    ids_.tool_results = tokenizer.require_special_token("[TOOL_RESULTS]");
    ids_.system       = tokenizer.require_special_token("[SYSTEM_PROMPT]");
    ids_.tools        = tokenizer.require_special_token("[AVAILABLE_TOOLS]");
    ids_.settings     = tokenizer.require_special_token("[MODEL_SETTINGS]");
}

void OutputParser::append(std::vector<OutputDelta>& deltas, OutputChannel channel,
                          std::string text) {
    if (text.empty()) { return; }
    if (!deltas.empty() && deltas.back().channel == channel) {
        deltas.back().text += text;
    } else {
        deltas.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

void OutputParser::content_text(std::vector<OutputDelta>& deltas, std::string text) {
    if (text.empty()) { return; }
    if (!content_seen_) {
        const auto [begin, end] = content_span(text);
        if (begin == end) {
            held_space_ += text;
            return;
        }
        text          = std::move(held_space_) + text;
        held_space_   = {};
        content_seen_ = true;
    }
    append(deltas, OutputChannel::Content, std::move(text));
}

void OutputParser::reasoning_text(std::vector<OutputDelta>& deltas, std::string text) {
    if (text.empty()) { return; }
    std::string combined    = std::move(reasoning_space_) + text;
    reasoning_space_        = {};
    const auto [begin, end] = content_span(combined);
    const std::size_t cut   = begin == end ? 0 : end;
    reasoning_space_        = combined.substr(cut);
    combined.resize(cut);
    append(deltas, OutputChannel::Reasoning, std::move(combined));
}

void OutputParser::flush_text(std::vector<OutputDelta>& deltas) {
    std::string rest = text_.finish();
    if (state_ == State::Reasoning) {
        reasoning_text(deltas, std::move(rest));
    } else if (state_ == State::Content) {
        content_text(deltas, std::move(rest));
    }
}

void OutputParser::open_call(std::vector<OutputDelta>& deltas) {
    if (in_tool_call()) {
        close_call(deltas, ToolCallRegionEnd::ModelStop);
    } else {
        flush_text(deltas);
    }
    // Content made only of whitespace before the calls is not content.
    held_space_.clear();
    state_ = State::ToolName;
    name_.clear();
    arguments_.clear();
    diagnostics_.marker_seen = true;
}

void OutputParser::close_call(std::vector<OutputDelta>& deltas, ToolCallRegionEnd end) {
    if (!in_tool_call()) { return; }
    state_              = State::Content;
    const auto fallback = [&](ToolCallParseFallbackReason reason) {
        if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
            diagnostics_.fallback_reason = reason;
        }
        std::string text = valid_utf8(name_ + arguments_);
        if (!text.empty()) { content_seen_ = true; }
        append(deltas, OutputChannel::Content, std::move(text));
    };
    if (end == ToolCallRegionEnd::Cut) {
        fallback(ToolCallParseFallbackReason::MalformedStructure);
        return;
    }
    const std::string name      = python_strip(valid_utf8(name_));
    const std::string arguments = python_strip(valid_utf8(arguments_));
    std::string json            = "{}";
    if (!arguments.empty()) {
        const auto decoded = python_json_raw_decode(arguments);
        if (!decoded || decoded->first.kind != PyJson::Kind::Object) {
            fallback(ToolCallParseFallbackReason::MalformedStructure);
            return;
        }
        json = arguments.substr(0, decoded->second);
        diagnostics_.discarded_bytes += static_cast<std::uint32_t>(arguments.size() - json.size());
    }
    if (name.empty()) {
        fallback(ToolCallParseFallbackReason::MalformedStructure);
        return;
    }
    if (!valid_tool_name(name)) {
        fallback(ToolCallParseFallbackReason::InvalidToolName);
        return;
    }
    if (std::find(filtered_out_tool_names_.begin(), filtered_out_tool_names_.end(), name) !=
        filtered_out_tool_names_.end()) {
        fallback(ToolCallParseFallbackReason::FilteredTool);
        return;
    }
    tool_calls_.push_back(GeneratedToolCall{.name = name, .arguments_json = std::move(json)});
    ++diagnostics_.structured_call_count;
}

OutputStep OutputParser::push(int token) {
    if (finished_ || stopped_) {
        throw std::logic_error("Mistral 5 output parser received a token after the turn ended");
    }
    OutputStep step;
    if (token == ids_.eos || token == ids_.bos || token == ids_.inst ||
        token == ids_.tool_results || token == ids_.system || token == ids_.tools ||
        token == ids_.settings) {
        stopped_  = true;
        step.stop = true;
        return step;
    }
    if (token == ids_.think) {
        if (state_ == State::Content) {
            flush_text(step.deltas);
            state_ = State::Reasoning;
        }
        return step;
    }
    if (token == ids_.think_end) {
        if (state_ == State::Reasoning) {
            flush_text(step.deltas);
            state_ = State::Content;
        }
        return step;
    }
    if (token == ids_.tool_calls) {
        open_call(step.deltas);
        return step;
    }
    if (token == ids_.args) {
        if (state_ == State::ToolName || state_ == State::ToolCallId) { state_ = State::ToolArgs; }
        return step;
    }
    if (token == ids_.call_id) {
        if (state_ == State::ToolName) { state_ = State::ToolCallId; }
        return step;
    }
    const DecodedTokenView decoded = tokenizer_->decoded_token(token);
    if (decoded.special) { return step; } // other control tokens carry no text
    switch (state_) {
    case State::Content:
        content_text(step.deltas, text_.push_bytes(decoded.bytes));
        break;
    case State::Reasoning:
        ++reasoning_tokens_;
        reasoning_text(step.deltas, text_.push_bytes(decoded.bytes));
        break;
    case State::ToolName: {
        const std::size_t brace = decoded.bytes.find('{');
        if (brace == std::string_view::npos) {
            name_.append(decoded.bytes);
        } else {
            name_.append(decoded.bytes.substr(0, brace));
            arguments_.append(decoded.bytes.substr(brace));
            state_ = State::ToolArgs;
        }
        break;
    }
    case State::ToolCallId:
        break;
    case State::ToolArgs:
        arguments_.append(decoded.bytes);
        break;
    }
    return step;
}

OutputTerminal OutputParser::finish(ToolCallRegionEnd end) {
    if (finished_) { throw std::logic_error("Mistral 5 output parser finished twice"); }
    finished_ = true;
    OutputTerminal terminal;
    if (in_tool_call()) {
        close_call(terminal.deltas, end);
    } else {
        flush_text(terminal.deltas);
    }
    if (!diagnostics_.marker_seen) {
        append(terminal.deltas, OutputChannel::Content, std::move(held_space_));
    }
    held_space_.clear();
    reasoning_space_.clear();
    terminal.tool_calls  = std::move(tool_calls_);
    terminal.diagnostics = diagnostics_;
    return terminal;
}

} // namespace ninfer::models::mistral5::frontend
