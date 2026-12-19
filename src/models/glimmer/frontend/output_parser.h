#pragma once

#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::glimmer::frontend {

// Append-only text shared by the copies of one parser: a copy appends after its own length, so a
// preview copy that is dropped leaves nothing behind once the kept copy appends again. Only the
// copy that appended last may be extended.
class SharedText {
public:
    SharedText() : buffer_(std::make_shared<std::string>()) {}

    void append(std::string_view text);

    [[nodiscard]] std::string_view view() const noexcept { return {buffer_->data(), size_}; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    std::shared_ptr<std::string> buffer_;
    std::size_t size_ = 0;
};

// One message of a generated turn as vLLM's MuseToolParser segments it (_iter_messages).
struct SegmentedMessage {
    // Absent for a bare "<|message|>" header.
    std::optional<std::string> recipient;
    std::string body;
    // Ended by <|eom|> or <|eot|>; false for the open last message, for a body ended by the next
    // header, and for a body cut at a <|start|>.
    bool closed = false;
};

struct OutputStep {
    // At most one reasoning delta, then at most one content delta.
    std::vector<OutputDelta> deltas;
};

struct OutputTerminal {
    std::vector<OutputDelta> deltas;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

// The channels of one generated Muse Glimmer turn, with the semantics of vLLM's
// MuseGlimmerToolParser on the text of the turn (special tokens spelled out). The text segments
// into messages, each a header "[<|start|>assistant][ to=RECIPIENT]<|message|>" and a body that
// ends at <|eom|> or <|eot|>, at the next header, or at a <|start|> (text between messages belongs
// to none). By recipient:
//   self: reasoning;
//   user, or a bare header: content;
//   any other (a tool, commentary, developer): the tool channel, never shown. Every complete
//   <atem:invoke name="...">...</atem:invoke> in the tool channel is one call; its
//   <atem:parameter name="k">v</atem:parameter> values are JSON when json.loads takes them, else
//   the text, and the arguments are json.dumps of them. An <atem:invoke> inside reasoning or
//   content is not a call.
// A call is published when its </atem:invoke> arrives; a call naming a tool removed for the turn
// comes back as content. Reasoning and content are published per emit() as vLLM streams them per
// engine step: the open message's tail that could still turn into structure (a prefix of <|eom|>,
// <|eot|>, <|start|> or <|message|>, or a trailing " to=NAME") is held until it resolves, and the
// published length follows the visible text even when a header arriving later shortens it (vLLM's
// cursors), so what a step publishes depends on where the steps end. finish() publishes what is
// held, and a turn without any header as content. The parser is a value: copy it to preview text
// and keep or drop the copy (SharedText).
class OutputParser {
public:
    // `tool_names`: the request's tools; an emitted name that decorates one of them
    // ("get_weather.get_weather", or "get_weather.x" when no declared name starts with
    // "get_weather.") is mapped back to it.
    explicit OutputParser(std::vector<std::string> tool_names              = {},
                          std::vector<std::string> filtered_out_tool_names = {});

    // Appends complete UTF-8 text of the turn.
    void push(std::string_view text);
    // What vLLM's streaming parser publishes for the text pushed since the last emit (one
    // engine step): the calls completed in it, and the reasoning and content that became visible.
    [[nodiscard]] OutputStep emit();
    // Publishes the held text; the turn ends.
    [[nodiscard]] OutputTerminal finish();

    // Inside an open to=self body.
    [[nodiscard]] bool in_reasoning() const noexcept;

    // Inside an open message body of any recipient.
    [[nodiscard]] bool in_body() const noexcept { return state_ == State::Body; }

    // Calls completed so far.
    [[nodiscard]] const std::vector<GeneratedToolCall>& tool_calls() const noexcept {
        return tool_calls_;
    }

    // The messages so far, the open one last.
    [[nodiscard]] std::vector<SegmentedMessage> messages() const;

private:
    enum class State : std::uint8_t { Between, Body };
    enum class Channel : std::uint8_t { Reasoning, Content, Tool };

    struct Message {
        std::optional<std::string> recipient;
        std::size_t begin = 0;
        std::size_t end   = 0;
        bool closed       = false;
    };

    // Where the trailing name run of a channel begins, valid while no message was finalized.
    struct TailCache {
        std::size_t finalized = static_cast<std::size_t>(-1);
        std::size_t size      = 0;
        std::size_t name      = 0;
    };

    struct Accumulated {
        SharedText text;
        bool any    = false;
        bool closed = false;
    };

    [[nodiscard]] static Channel channel_of(const std::optional<std::string>& recipient) noexcept;
    void advance();
    void open_message(std::optional<std::string> recipient, std::size_t body_start);
    void finalize(std::size_t body_end, bool closed);
    [[nodiscard]] std::size_t current_end() const noexcept;
    // A channel's text from byte `from` to its end, and its size with or without the held tail.
    [[nodiscard]] std::string visible(Channel channel, std::size_t from) const;
    [[nodiscard]] std::size_t visible_size(Channel channel, bool hold) const;
    void parse_calls(std::vector<OutputDelta>& fallback, bool& emitted);
    [[nodiscard]] std::string tool_channel_text() const;

    std::vector<std::string> tool_names_;
    std::vector<std::string> filtered_out_tool_names_;
    SharedText text_;
    State state_ = State::Between;
    // Between: where the next header search starts (vLLM's pos). Body: the open message.
    std::size_t pos_ = 0;
    Message current_;
    std::optional<std::size_t> start_cut_;
    // Where the next scan for markers resumes.
    std::size_t scan_ = 0;
    bool header_seen_ = false;
    std::vector<Message> messages_;
    Accumulated reasoning_;
    Accumulated content_;
    SharedText tool_text_;
    std::size_t tool_bodies_        = 0;
    std::size_t streamed_reasoning_ = 0;
    std::size_t streamed_content_   = 0;
    std::size_t parsed_calls_       = 0;
    std::size_t finalized_          = 0;
    mutable TailCache reasoning_tail_;
    mutable TailCache content_tail_;
    // The text size at the last emit (vLLM's previous_text).
    std::size_t emitted_size_ = 0;
    std::vector<GeneratedToolCall> tool_calls_;
    ToolCallParseDiagnostics diagnostics_;
    bool finished_ = false;
};

} // namespace ninfer::models::glimmer::frontend
