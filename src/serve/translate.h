#pragma once

// Adapter between the wire-independent protocol request and the public engine API.

#include "ninfer/types.h"
#include "serve/request.h"
#include "serve/serve_options.h"

#include <cstdint>
#include <functional>
#include <string_view>

namespace ninfer::serve {

// Media acquisition is a product-layer concern. Translation preserves part order
// and asks the caller to turn each wire source into owning bytes before the
// target frontend sees it.
using MediaAcquirer = std::function<ninfer::OwnedMedia(const ContentPart&)>;

struct ResolvedPromptSemantics {
    std::optional<bool> enable_thinking;
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    // A numeric effort (Inkling 2), passed to the template in chat_template_kwargs_json.
    std::optional<double> reasoning_effort_level;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
};

// `efforts`: how the loaded model's template takes a reasoning effort
// (LoadSummary::reasoning_efforts). A number is rejected unless the template takes one.
ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server,
                                                 const ninfer::ReasoningEffortMap& efforts);

// For a server without Vision: the request with every image and video part replaced by a line of
// text for the model, so a conversation that holds one (a pasted screenshot, a picture a tool
// read) still runs instead of failing on every later turn.
GenerationRequest media_as_text(GenerationRequest req);

ninfer::PromptInput to_prompt_input(const GenerationRequest& req,
                                    const ResolvedPromptSemantics& semantics,
                                    const MediaAcquirer& acquire_media);

// Build public request options (output budget, thinking, stop policy, sampler). The
// sampler is resolved from the request's SamplingParams over the server defaults;
// --greedy on the server forces exact argmax regardless of the request. Prefix-reuse
// participation is resolved by GenerationService and supplied explicitly because
// operational requests do not inherit the external-traffic policy.
ninfer::RequestOptions to_request_options(const GenerationRequest& req, const ServeOptions& server,
                                          const ResolvedPromptSemantics& semantics,
                                          bool allow_prefix_reuse);

// The process-level sampling overrides (--temperature, --top-k, ...) resolved in both modes
// through the loaded model's sampling contract, as every request is: a value outside the model's
// domain (a top_k above its sampler's cap) throws std::invalid_argument.
void validate_server_sampling(const ninfer::ModelSamplingDefaults& defaults,
                              const ninfer::SamplingOverrides& overrides);

} // namespace ninfer::serve
