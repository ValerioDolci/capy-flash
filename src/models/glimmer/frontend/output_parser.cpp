#include "models/glimmer/frontend/output_parser.h"

#include "models/glimmer/frontend/python_json.h"

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::glimmer::frontend {
namespace {

constexpr std::string_view kMessage   = "<|message|>";
constexpr std::string_view kStart     = "<|start|>";
constexpr std::string_view kEom       = "<|eom|>";
constexpr std::string_view kEot       = "<|eot|>";
constexpr std::string_view kAssistant = "assistant";
constexpr std::array<std::string_view, 4> kMarkers{kEom, kEot, kStart, kMessage};
constexpr std::string_view kInvokeOpen        = "<atem:invoke";
constexpr std::string_view kInvokeClose       = "</atem:invoke>";
constexpr std::string_view kFunctionCallsOpen = "<atem:function_calls>";
constexpr std::string_view kParameterOpen     = "<atem:parameter";
constexpr std::string_view kParameterClose    = "</atem:parameter>";
constexpr std::string_view kNameAttribute     = "name=\"";
// vLLM holds back at most len(<|message|>) - 1 characters of a possible marker.
constexpr std::size_t kHeldMarkerBytes = kMessage.size() - 1;

struct Codepoint {
    std::int32_t value = -1;
    std::size_t length = 1;
};

// The code point starting at byte `at` of `text`.
Codepoint codepoint_at(std::string_view text, std::size_t at) {
    utf8proc_int32_t value = 0;
    const auto length =
        utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + at),
                         static_cast<utf8proc_ssize_t>(text.size() - at), &value);
    if (length <= 0) { return {}; }
    return {.value = value, .length = static_cast<std::size_t>(length)};
}

// Python's \s (regex module): the Unicode White_Space property.
bool is_white_space(std::int32_t cp) noexcept {
    return (cp >= 0x09 && cp <= 0x0d) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f ||
           cp == 0x205f || cp == 0x3000;
}

// [^\S\n]
bool is_horizontal_space(std::int32_t cp) noexcept { return cp != '\n' && is_white_space(cp); }

// [A-Za-z0-9_.\-], the recipient of a header.
bool is_recipient_char(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '.' || c == '-';
}

// Python's \w: letters, marks, decimal and letter numbers, connector punctuation and the joiners.
bool is_word(std::int32_t cp) noexcept {
    if (cp < 0) { return false; }
    if (cp < 0x80) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || (cp >= '0' && cp <= '9') ||
               cp == '_';
    }
    if (cp == 0x200c || cp == 0x200d) { return true; }
    switch (utf8proc_category(cp)) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_PC:
        return true;
    default:
        return false;
    }
}

// Two adjacent texts read as one, for the tail of a channel (its closed bodies, then the open one).
class Joined {
public:
    Joined(std::string_view first, std::string_view second) : first_(first), second_(second) {}

    [[nodiscard]] std::size_t size() const noexcept { return first_.size() + second_.size(); }

    [[nodiscard]] char at(std::size_t i) const noexcept {
        return i < first_.size() ? first_[i] : second_[i - first_.size()];
    }

    // The code point that ends at byte `end` (> 0).
    [[nodiscard]] Codepoint before(std::size_t end) const {
        std::size_t begin = end - 1;
        while (begin > 0 && end - begin < 4 &&
               (static_cast<unsigned char>(at(begin)) & 0xc0U) == 0x80U) {
            --begin;
        }
        std::string bytes;
        for (std::size_t i = begin; i < end; ++i) { bytes += at(i); }
        const Codepoint cp = codepoint_at(bytes, 0);
        return cp.length == bytes.size() ? cp : Codepoint{.value = -1, .length = 1};
    }

    [[nodiscard]] std::string slice(std::size_t begin, std::size_t end) const {
        std::string out;
        out.reserve(end - begin);
        if (begin < first_.size()) {
            out.append(first_.substr(begin, std::min(end, first_.size()) - begin));
        }
        if (end > first_.size()) {
            const std::size_t from = std::max(begin, first_.size()) - first_.size();
            out.append(second_.substr(from, end - first_.size() - from));
        }
        return out;
    }

private:
    std::string_view first_;
    std::string_view second_;
};

// The bytes vLLM's _safe_open_body holds back at the end of an open channel: a trailing
// "[^\S\n]+to=[A-Za-z0-9_.\-]*", else the longest suffix that begins a structural marker.
// `name` is where the trailing run of [A-Za-z0-9_.\-] begins.
std::size_t held_tail(const Joined& text, std::size_t name) {
    const std::size_t size = text.size();
    if (name >= 3 && text.at(name - 3) == 't' && text.at(name - 2) == 'o' &&
        text.at(name - 1) == '=') {
        std::size_t space = name - 3;
        while (space > 0) {
            const Codepoint cp = text.before(space);
            if (!is_horizontal_space(cp.value)) { break; }
            space -= cp.length;
        }
        if (space < name - 3) { return size - space; }
    }
    for (std::size_t length = std::min(size, kHeldMarkerBytes); length > 0; --length) {
        const std::string suffix = text.slice(size - length, size);
        if (std::any_of(kMarkers.begin(), kMarkers.end(),
                        [&](std::string_view marker) { return marker.starts_with(suffix); })) {
            return length;
        }
    }
    return 0;
}

// \b at byte `at` of `text` (a code point boundary).
bool word_boundary(std::string_view text, std::size_t at) {
    bool before = false;
    if (at > 0) {
        std::size_t begin = at - 1;
        while (begin > 0 && at - begin < 4 &&
               (static_cast<unsigned char>(text[begin]) & 0xc0U) == 0x80U) {
            --begin;
        }
        before = is_word(codepoint_at(text.substr(0, at), begin).value);
    }
    const bool after = at < text.size() && is_word(codepoint_at(text, at).value);
    return before != after;
}

struct Header {
    std::size_t start = 0;
    std::optional<std::string> recipient;
};

// The header whose <|message|> is at `message`, as the leftmost match of vLLM's
// (?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|> that starts
// at or after `lower`.
Header header_at(std::string_view text, std::size_t message, std::size_t lower) {
    const auto before = [&](std::size_t end) {
        std::size_t begin = end - 1;
        while (begin > lower && end - begin < 4 &&
               (static_cast<unsigned char>(text[begin]) & 0xc0U) == 0x80U) {
            --begin;
        }
        const Codepoint cp = codepoint_at(text.substr(0, end), begin);
        return cp.length == end - begin ? cp : Codepoint{.value = -1, .length = 1};
    };
    Header header;
    std::size_t name = message;
    while (name > lower && is_recipient_char(text[name - 1])) { --name; }
    std::size_t to = message;
    if (name < message && name >= lower + 3 && text.substr(name - 3, 3) == "to=") {
        to               = name - 3;
        header.recipient = std::string(text.substr(name, message - name));
    }
    std::size_t space = to;
    while (space > lower) {
        const Codepoint cp = before(space);
        if (!is_horizontal_space(cp.value)) { break; }
        space -= cp.length;
    }
    header.start = space;
    if (space >= lower + kAssistant.size() &&
        text.substr(space - kAssistant.size(), kAssistant.size()) == kAssistant) {
        std::size_t gap = space - kAssistant.size();
        while (gap > lower) {
            const Codepoint cp = before(gap);
            if (!is_white_space(cp.value)) { break; }
            gap -= cp.length;
        }
        if (gap >= lower + kStart.size() &&
            text.substr(gap - kStart.size(), kStart.size()) == kStart) {
            header.start = gap - kStart.size();
        }
    }
    return header;
}

enum class Marker : std::uint8_t { None, End, Message };

struct Found {
    Marker kind    = Marker::None;
    std::size_t at = 0;
    // Where the next scan resumes when nothing was found: a marker may still complete there.
    std::size_t resume = 0;
};

// The first <|message|> (and, inside a body, <|eom|> or <|eot|>) at or after `from`; inside a
// body the first <|start|> passed is recorded in `start`.
Found find_marker(std::string_view text, std::size_t from, bool body,
                  std::optional<std::size_t>& start) {
    for (std::size_t at = from;; ++at) {
        at = text.find('<', at);
        if (at == std::string_view::npos) { return {.resume = text.size()}; }
        const std::string_view rest = text.substr(at);
        if (body && (rest.starts_with(kEom) || rest.starts_with(kEot))) {
            return {.kind = Marker::End, .at = at};
        }
        if (rest.starts_with(kMessage)) { return {.kind = Marker::Message, .at = at}; }
        if (body && !start && rest.starts_with(kStart)) { start = at; }
        if (std::any_of(kMarkers.begin(), kMarkers.end(), [&](std::string_view marker) {
                return rest.size() < marker.size() && marker.starts_with(rest);
            })) {
            return {.resume = at};
        }
    }
}

struct Parameter {
    std::string_view key;
    std::string_view value;
    std::size_t end = 0;
};

// The value of the first \bname="..." of a tag at `from`, scanning [^<>]*? lazily; `rest` is the
// part after the closing quote that must match too.
template <typename Rest>
auto lazy_name(std::string_view text, std::size_t from, Rest rest) -> decltype(rest(0, 0, 0)) {
    for (std::size_t at = from;; ++at) {
        if (text.substr(at).starts_with(kNameAttribute) && word_boundary(text, at)) {
            const std::size_t key   = at + kNameAttribute.size();
            const std::size_t quote = text.find('"', key);
            if (quote != std::string_view::npos && quote > key) {
                if (auto found = rest(key, quote, quote + 1)) { return found; }
            }
        }
        if (at >= text.size() || text[at] == '<' || text[at] == '>') { return {}; }
    }
}

// <atem:invoke\b[^<>]*?\bname="([^"]+)" searched in `invoke`.
std::optional<std::string_view> invoke_name(std::string_view invoke) {
    for (std::size_t at = invoke.find(kInvokeOpen); at != std::string_view::npos;
         at             = invoke.find(kInvokeOpen, at + 1)) {
        const std::size_t tag = at + kInvokeOpen.size();
        if (!word_boundary(invoke, tag)) { continue; }
        auto name = lazy_name(invoke, tag,
                              [&](std::size_t key, std::size_t quote,
                                  std::size_t) -> std::optional<std::string_view> {
                                  return invoke.substr(key, quote - key);
                              });
        if (name) { return name; }
    }
    return std::nullopt;
}

// <atem:parameter\b[^<>]*?\bname="(?P<key>[^"]+)"[^<>]*?>(?P<value>.*?)</atem:parameter> at `at`.
std::optional<Parameter> parameter_at(std::string_view invoke, std::size_t at) {
    const std::size_t tag = at + kParameterOpen.size();
    if (!word_boundary(invoke, tag)) { return std::nullopt; }
    return lazy_name(
        invoke, tag,
        [&](std::size_t key, std::size_t quote, std::size_t after) -> std::optional<Parameter> {
            std::size_t close = after;
            while (close < invoke.size() && invoke[close] != '<' && invoke[close] != '>') {
                ++close;
            }
            if (close >= invoke.size() || invoke[close] != '>') { return std::nullopt; }
            const std::size_t end = invoke.find(kParameterClose, close + 1);
            if (end == std::string_view::npos) { return std::nullopt; }
            return Parameter{.key   = invoke.substr(key, quote - key),
                             .value = invoke.substr(close + 1, end - close - 1),
                             .end   = end + kParameterClose.size()};
        });
}

// vLLM's _normalize_name.
std::string normalize_name(std::string emitted, const std::vector<std::string>& registered) {
    const auto declared = [&](std::string_view name) {
        return std::find(registered.begin(), registered.end(), name) != registered.end();
    };
    if (registered.empty() || declared(emitted)) { return emitted; }
    const std::size_t dot = emitted.find('.');
    if (dot != std::string::npos) {
        const std::string head = emitted.substr(0, dot);
        const std::string tail = emitted.substr(dot + 1);
        const bool sibling =
            std::any_of(registered.begin(), registered.end(),
                        [&](const std::string& name) { return name.starts_with(head + "."); });
        if (declared(head) && (head == tail || !sibling)) { return head; }
    }
    return emitted;
}

struct ParsedCall {
    GeneratedToolCall call;
    std::string_view text;
};

// Every <atem:invoke\b.*?</atem:invoke> of the tool channel, with a name, as one call.
std::vector<ParsedCall> parse_invokes(std::string_view scoped,
                                      const std::vector<std::string>& tool_names) {
    std::vector<ParsedCall> calls;
    for (std::size_t at = scoped.find(kInvokeOpen); at != std::string_view::npos;
         at             = scoped.find(kInvokeOpen, at)) {
        if (!word_boundary(scoped, at + kInvokeOpen.size())) {
            ++at;
            continue;
        }
        const std::size_t close = scoped.find(kInvokeClose, at + kInvokeOpen.size());
        if (close == std::string_view::npos) { break; }
        const std::string_view invoke = scoped.substr(at, close + kInvokeClose.size() - at);
        at                            = close + kInvokeClose.size();
        const auto name               = invoke_name(invoke);
        if (!name) { continue; }
        PyJson arguments = PyJson::object();
        for (std::size_t p = invoke.find(kParameterOpen); p != std::string_view::npos;) {
            if (const auto parameter = parameter_at(invoke, p)) {
                std::optional<PyJson> value = python_json_loads(parameter->value);
                arguments.set(std::string(parameter->key),
                              value ? std::move(*value)
                                    : PyJson::string(std::string(parameter->value)));
                p = invoke.find(kParameterOpen, parameter->end);
            } else {
                p = invoke.find(kParameterOpen, p + 1);
            }
        }
        calls.push_back({.call = {.name           = normalize_name(std::string(*name), tool_names),
                                  .arguments_json = python_json_dumps(arguments)},
                         .text = invoke});
    }
    return calls;
}

bool has_markup(std::string_view text) {
    return text.find(kFunctionCallsOpen) != std::string_view::npos ||
           text.find(kInvokeOpen) != std::string_view::npos;
}

void append(std::vector<OutputDelta>& deltas, OutputChannel channel, std::string text) {
    if (text.empty()) { return; }
    if (!deltas.empty() && deltas.back().channel == channel) {
        deltas.back().text += text;
    } else {
        deltas.push_back(OutputDelta{.channel = channel, .text = std::move(text)});
    }
}

} // namespace

void SharedText::append(std::string_view text) {
    buffer_->resize(size_);
    buffer_->append(text);
    size_ = buffer_->size();
}

OutputParser::OutputParser(std::vector<std::string> tool_names,
                           std::vector<std::string> filtered_out_tool_names)
    : tool_names_(std::move(tool_names)),
      filtered_out_tool_names_(std::move(filtered_out_tool_names)) {}

OutputParser::Channel
OutputParser::channel_of(const std::optional<std::string>& recipient) noexcept {
    if (!recipient || *recipient == "user") { return Channel::Content; }
    return *recipient == "self" ? Channel::Reasoning : Channel::Tool;
}

bool OutputParser::in_reasoning() const noexcept {
    return state_ == State::Body && channel_of(current_.recipient) == Channel::Reasoning;
}

void OutputParser::open_message(std::optional<std::string> recipient, std::size_t body_start) {
    state_   = State::Body;
    current_ = Message{.recipient = std::move(recipient), .begin = body_start, .end = body_start};
    start_cut_.reset();
    scan_        = body_start;
    header_seen_ = true;
}

std::size_t OutputParser::current_end() const noexcept {
    return start_cut_ ? *start_cut_ : text_.size();
}

void OutputParser::finalize(std::size_t body_end, bool closed) {
    ++finalized_;
    current_.end    = start_cut_ && *start_cut_ < body_end ? *start_cut_ : body_end;
    current_.closed = closed;
    const std::string_view body =
        text_.view().substr(current_.begin, current_.end - current_.begin);
    switch (channel_of(current_.recipient)) {
    case Channel::Reasoning:
        reasoning_.text.append(body);
        reasoning_.any    = true;
        reasoning_.closed = closed;
        break;
    case Channel::Content:
        content_.text.append(body);
        content_.any    = true;
        content_.closed = closed;
        break;
    case Channel::Tool:
        if (tool_bodies_ != 0) { tool_text_.append("\n"); }
        tool_text_.append(body);
        ++tool_bodies_;
        break;
    }
    messages_.push_back(current_);
    state_ = State::Between;
    start_cut_.reset();
}

void OutputParser::advance() {
    for (;;) {
        const std::string_view text = text_.view();
        if (state_ == State::Between) {
            std::optional<std::size_t> unused;
            const Found found = find_marker(text, std::max(scan_, pos_), false, unused);
            if (found.kind != Marker::Message) {
                scan_ = found.resume;
                return;
            }
            Header header = header_at(text, found.at, pos_);
            open_message(std::move(header.recipient), found.at + kMessage.size());
            continue;
        }
        const Found found = find_marker(text, scan_, true, start_cut_);
        if (found.kind == Marker::None) {
            scan_ = found.resume;
            return;
        }
        if (found.kind == Marker::End) {
            finalize(found.at, !(start_cut_ && *start_cut_ < found.at));
            pos_  = found.at + kEom.size();
            scan_ = pos_;
            continue;
        }
        Header header = header_at(text, found.at, current_.begin);
        finalize(header.start, false);
        pos_ = header.start;
        open_message(std::move(header.recipient), found.at + kMessage.size());
    }
}

std::size_t OutputParser::visible_size(Channel channel, bool hold) const {
    const Accumulated& done = channel == Channel::Reasoning ? reasoning_ : content_;
    const bool current      = state_ == State::Body && channel_of(current_.recipient) == channel;
    const std::string_view body =
        current ? text_.view().substr(current_.begin, current_end() - current_.begin)
                : std::string_view{};
    const Joined joined(done.text.view(), body);
    const bool open = current || (done.any && !done.closed);
    if (!hold || !open) { return joined.size(); }
    // The trailing name run, extended from the last call while the channel only grows by name
    // characters, so a long run is not scanned again at every step.
    TailCache& cache       = channel == Channel::Reasoning ? reasoning_tail_ : content_tail_;
    const std::size_t size = joined.size();
    std::size_t name       = size;
    if (cache.finalized == finalized_ && cache.size <= size) {
        bool extends = true;
        for (std::size_t i = cache.size; i < size && extends; ++i) {
            extends = is_recipient_char(joined.at(i));
        }
        if (extends) { name = cache.name; }
    }
    if (name == size) {
        while (name > 0 && is_recipient_char(joined.at(name - 1))) { --name; }
    }
    cache = {.finalized = finalized_, .size = size, .name = name};
    return size - held_tail(joined, name);
}

std::string OutputParser::visible(Channel channel, std::size_t from) const {
    const Accumulated& done = channel == Channel::Reasoning ? reasoning_ : content_;
    const bool current      = state_ == State::Body && channel_of(current_.recipient) == channel;
    const std::string_view body =
        current ? text_.view().substr(current_.begin, current_end() - current_.begin)
                : std::string_view{};
    const Joined joined(done.text.view(), body);
    return joined.slice(std::min(from, joined.size()), joined.size());
}

std::string OutputParser::tool_channel_text() const {
    const bool current = state_ == State::Body && channel_of(current_.recipient) == Channel::Tool;
    if (tool_bodies_ != 0 || current) {
        std::string scoped(tool_text_.view());
        if (current) {
            if (tool_bodies_ != 0) { scoped += '\n'; }
            scoped += text_.view().substr(current_.begin, current_end() - current_.begin);
        }
        return scoped;
    }
    // No framing at all: the text reached the parser without its headers; scan all of it.
    if (!header_seen_ && has_markup(text_.view())) { return std::string(text_.view()); }
    return {};
}

void OutputParser::parse_calls(std::vector<OutputDelta>& fallback, bool& emitted) {
    const std::string scoped = tool_channel_text();
    if (has_markup(scoped)) { diagnostics_.marker_seen = true; }
    const std::vector<ParsedCall> calls = parse_invokes(scoped, tool_names_);
    for (std::size_t index = parsed_calls_; index < calls.size(); ++index) {
        emitted                       = true;
        const GeneratedToolCall& call = calls[index].call;
        if (std::find(filtered_out_tool_names_.begin(), filtered_out_tool_names_.end(),
                      call.name) != filtered_out_tool_names_.end()) {
            if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
                diagnostics_.fallback_reason = ToolCallParseFallbackReason::FilteredTool;
            }
            append(fallback, OutputChannel::Content, std::string(calls[index].text));
            continue;
        }
        tool_calls_.push_back(call);
        ++diagnostics_.structured_call_count;
    }
    parsed_calls_ = std::max(parsed_calls_, calls.size());
}

void OutputParser::push(std::string_view text) {
    if (finished_) {
        throw std::logic_error("Muse Glimmer output parser received text after finish");
    }
    if (text.empty()) { return; }
    text_.append(text);
    advance();
}

OutputStep OutputParser::emit() {
    if (finished_) { throw std::logic_error("Muse Glimmer output parser emitted after finish"); }
    OutputStep step;
    // vLLM parses the calls on the delta that completes a </atem:invoke>.
    const std::size_t overlap = kInvokeClose.size() - 1;
    const std::size_t window  = emitted_size_ >= overlap ? emitted_size_ - overlap : 0;
    const bool closes = text_.view().substr(window).find(kInvokeClose) != std::string_view::npos;
    emitted_size_     = text_.size();
    std::vector<OutputDelta> fallback;
    bool emitted = false;
    if (closes) { parse_calls(fallback, emitted); }
    const std::size_t reasoning = visible_size(Channel::Reasoning, true);
    const std::size_t content   = visible_size(Channel::Content, true);
    if (reasoning <= streamed_reasoning_ && content <= streamed_content_ && !emitted) {
        return step;
    }
    if (reasoning > streamed_reasoning_) {
        std::string piece = visible(Channel::Reasoning, streamed_reasoning_);
        piece.resize(reasoning - streamed_reasoning_);
        append(step.deltas, OutputChannel::Reasoning, std::move(piece));
    }
    if (content > streamed_content_) {
        std::string piece = visible(Channel::Content, streamed_content_);
        piece.resize(content - streamed_content_);
        append(step.deltas, OutputChannel::Content, std::move(piece));
    }
    // As vLLM's cursors, these follow the visible text, also back when it shrinks.
    streamed_reasoning_ = reasoning;
    streamed_content_   = content;
    for (OutputDelta& delta : fallback) {
        append(step.deltas, delta.channel, std::move(delta.text));
    }
    return step;
}

OutputTerminal OutputParser::finish() {
    if (finished_) { throw std::logic_error("Muse Glimmer output parser finished twice"); }
    finished_ = true;
    OutputTerminal terminal;
    if (has_markup(tool_channel_text())) { diagnostics_.marker_seen = true; }
    if (diagnostics_.marker_seen && diagnostics_.structured_call_count == 0 &&
        diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
        diagnostics_.fallback_reason = ToolCallParseFallbackReason::MalformedStructure;
    }
    const std::size_t reasoning = visible_size(Channel::Reasoning, false);
    if (reasoning > streamed_reasoning_) {
        append(terminal.deltas, OutputChannel::Reasoning,
               visible(Channel::Reasoning, streamed_reasoning_));
    }
    if (!header_seen_) {
        // Text without any header is content (vLLM's extract_tool_calls).
        append(terminal.deltas, OutputChannel::Content,
               std::string(text_.view().substr(std::min(streamed_content_, text_.size()))));
    } else if (visible_size(Channel::Content, false) > streamed_content_) {
        append(terminal.deltas, OutputChannel::Content,
               visible(Channel::Content, streamed_content_));
    }
    terminal.tool_calls  = std::move(tool_calls_);
    terminal.diagnostics = diagnostics_;
    return terminal;
}

std::vector<SegmentedMessage> OutputParser::messages() const {
    std::vector<SegmentedMessage> out;
    const std::string_view text = text_.view();
    const auto add              = [&](const Message& message, std::size_t end, bool closed) {
        out.push_back({.recipient = message.recipient,
                                    .body      = std::string(text.substr(message.begin, end - message.begin)),
                                    .closed    = closed});
    };
    for (const Message& message : messages_) { add(message, message.end, message.closed); }
    if (state_ == State::Body) { add(current_, current_end(), false); }
    return out;
}

} // namespace ninfer::models::glimmer::frontend
