#pragma once

// How the drafter of a verification round draws its proposals when the request samples.
//
// The Host sampler draws the text with a noise keyed by (seed, position, token)
// (core/host_sampler.h), and a draft is kept when it is the token drawn. By default the drafter
// draws with the same noise at the request's temperature; the diagnostic switches of
// docs/capy-flash/diagnostics.md make it propose its most likely token instead, or draw at another
// temperature. None of them changes the text: only how many drafts are kept. A greedy request
// always gets the most likely tokens.

#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"

#include <string>

namespace ninfer::models::glimmer::speculative {

struct DraftDraw {
    bool shared       = true; // the text's noise; false: the drafter's most likely token
    float temperature = 1.0F; // of the drafter, times the request's
};

// NINFER_GLIMMER_DRAFT_DRAW (shared | argmax) and NINFER_GLIMMER_DRAFT_TEMPERATURE (> 0); throws
// std::invalid_argument on any other value.
[[nodiscard]] DraftDraw draft_draw_from_environment();

// The candidate selector's configuration of a round for a request (temperature 0: the argmax).
[[nodiscard]] ops::SamplingConfig proposal_config(const DraftDraw& draw,
                                                  const ResolvedSamplingParameters& request);

// What the server's startup line says of a draw other than the default (empty otherwise).
[[nodiscard]] std::string describe(const DraftDraw& draw);

} // namespace ninfer::models::glimmer::speculative
