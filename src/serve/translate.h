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

// How a model family reads a reasoning effort.
// - Qwen: the Qwen3.8 template knows low, medium and xhigh only, so the other names fold onto
//   those tiers (Qwen3.6 ignores the effort); a number is rejected.
// - Qwen4: its template knows low, high, xhigh and off (disabled thinking); the other names fold
//   onto those tiers, off is none; a number is rejected.
// - Inkling2: its template maps every name itself (minimal 0.1, low 0.2, medium 0.7, high 0.9,
//   xhigh and max 0.99) and takes a number in [0, 0.99]; both pass through unchanged.
// - Glimmer: its template knows low, medium, high and xhigh only; none, off and minimal fold to
//   low, max to xhigh, adaptive leaves the template's default (xhigh); a number is rejected.
// off is none for every family.
enum class ReasoningEffortFamily : std::uint8_t { Qwen, Qwen4, Inkling2, Mistral5, Glimmer };

// The family of a loaded model, from LoadSummary::chat_format.
[[nodiscard]] ReasoningEffortFamily reasoning_effort_family(ninfer::ChatFormat format) noexcept;

struct ResolvedPromptSemantics {
    std::optional<bool> enable_thinking;
    std::optional<ninfer::ReasoningEffort> reasoning_effort;
    // A numeric effort (Inkling 2), passed to the template in chat_template_kwargs_json.
    std::optional<double> reasoning_effort_level;
    std::optional<bool> preserve_thinking;
    std::string chat_template_kwargs_json;
};

ResolvedPromptSemantics resolve_prompt_semantics(const GenerationRequest& req,
                                                 const ServeOptions& server,
                                                 ReasoningEffortFamily family);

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
