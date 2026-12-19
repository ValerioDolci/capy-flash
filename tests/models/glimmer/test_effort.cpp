// The reasoning effort of a Muse Glimmer request (ReasoningEffortFamily::Glimmer): every protocol
// name resolves to one of the template's efforts low, medium, high and xhigh, or to its default
// for adaptive; none and off also turn thinking off (the frontend renders that as low); a number
// is rejected. One row per protocol name. CPU only.

#include "serve/serve_options.h"
#include "serve/translate.h"

#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace ninfer::serve;
using ninfer::ReasoningEffort;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

std::string describe(std::optional<ReasoningEffort> effort) {
    return effort ? std::string(ninfer::reasoning_effort_name(*effort)) : std::string("default");
}

// The code of the ApiException that resolving the request throws, empty if none.
std::string resolution_error(const GenerationRequest& request, const ServeOptions& server) {
    try {
        (void)resolve_prompt_semantics(request, server, ReasoningEffortFamily::Glimmer);
    } catch (const ApiException& error) { return error.error().code; }
    return {};
}

struct Row {
    const char* name;
    RequestedReasoningEffort requested;
    std::optional<ReasoningEffort> effort;
    bool thinking;
};

} // namespace

int main() {
    check(ninfer::chat_format_name(ninfer::ChatFormat::Glimmer) == "glimmer",
          "chat format name is not glimmer");
    check(reasoning_effort_family(ninfer::ChatFormat::Glimmer) == ReasoningEffortFamily::Glimmer,
          "the Glimmer chat format does not select the Glimmer effort family");

    const ServeOptions defaults = parse({"ninfer-serve", "model.ninfer"});
    const std::vector<Row> rows{
        {"none", RequestedReasoningEffort::None, ReasoningEffort::Low, false},
        {"off", RequestedReasoningEffort::Off, ReasoningEffort::Low, false},
        {"minimal", RequestedReasoningEffort::Minimal, ReasoningEffort::Low, true},
        {"low", RequestedReasoningEffort::Low, ReasoningEffort::Low, true},
        {"medium", RequestedReasoningEffort::Medium, ReasoningEffort::Medium, true},
        {"high", RequestedReasoningEffort::High, ReasoningEffort::High, true},
        {"xhigh", RequestedReasoningEffort::XHigh, ReasoningEffort::XHigh, true},
        {"max", RequestedReasoningEffort::Max, ReasoningEffort::XHigh, true},
        {"adaptive", RequestedReasoningEffort::Adaptive, std::nullopt, true},
    };
    for (const Row& row : rows) {
        // The typed field and the same name in chat_template_kwargs resolve alike.
        GenerationRequest typed;
        typed.max_tokens       = 1;
        typed.reasoning_effort = row.requested;
        GenerationRequest nested;
        nested.max_tokens = 1;
        nested.chat_template_kwargs_json =
            std::string(R"({"reasoning_effort":")") + row.name + R"("})";
        for (const auto& [request, how] :
             {std::pair{&typed, "typed"}, std::pair{&nested, "chat_template_kwargs"}}) {
            const auto semantics =
                resolve_prompt_semantics(*request, defaults, ReasoningEffortFamily::Glimmer);
            check(semantics.reasoning_effort == row.effort,
                  std::string(row.name) + " (" + how + ") resolves to " +
                      describe(semantics.reasoning_effort) + ", want " + describe(row.effort));
            check(semantics.enable_thinking == row.thinking,
                  std::string(row.name) + " (" + how + ") enable_thinking");
            check(!semantics.reasoning_effort_level,
                  std::string(row.name) + " (" + how + ") produced a numeric effort");
        }
    }

    // --default-reasoning-effort folds the same way for a request that names no effort.
    {
        GenerationRequest request;
        request.max_tokens   = 1;
        const auto semantics = resolve_prompt_semantics(
            request, parse({"ninfer-serve", "model.ninfer", "--default-reasoning-effort", "max"}),
            ReasoningEffortFamily::Glimmer);
        check(semantics.reasoning_effort == ReasoningEffort::XHigh,
              "--default-reasoning-effort max does not resolve to xhigh");
    }
    // Thinking off without an effort leaves it to the frontend (low).
    {
        GenerationRequest request;
        request.max_tokens      = 1;
        request.enable_thinking = false;
        const auto semantics =
            resolve_prompt_semantics(request, defaults, ReasoningEffortFamily::Glimmer);
        check(!semantics.reasoning_effort && semantics.enable_thinking == false,
              "enable_thinking=false gained an effort");
    }
    // The template takes names only.
    {
        GenerationRequest request;
        request.max_tokens             = 1;
        request.reasoning_effort_level = 0.5;
        check(resolution_error(request, defaults) == "invalid_template_option",
              "a numeric effort is accepted");
        GenerationRequest nested;
        nested.max_tokens                = 1;
        nested.chat_template_kwargs_json = R"({"reasoning_effort":0.5})";
        check(resolution_error(nested, defaults) == "invalid_template_option",
              "a numeric effort in chat_template_kwargs is accepted");
    }

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "glimmer effort: " << rows.size() << " protocol names, default, thinking off and "
              << "numbers passed\n";
    return 0;
}
