#include "models/glimmer/program/speculative/draft_draw.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer::speculative {

DraftDraw draft_draw_from_environment() {
    DraftDraw out;
    const auto read = [](const char* name) {
        const char* value = std::getenv(name);
        return std::string(value != nullptr ? value : "");
    };
    if (const std::string draw = read("NINFER_GLIMMER_DRAFT_DRAW"); !draw.empty()) {
        if (draw != "shared" && draw != "argmax") {
            throw std::invalid_argument("NINFER_GLIMMER_DRAFT_DRAW is shared or argmax, not " +
                                        draw);
        }
        out.shared = draw == "shared";
    }
    if (const std::string factor = read("NINFER_GLIMMER_DRAFT_TEMPERATURE"); !factor.empty()) {
        char* end       = nullptr;
        out.temperature = std::strtof(factor.c_str(), &end);
        if (*end != '\0' || !std::isfinite(out.temperature) || out.temperature <= 0.0F) {
            throw std::invalid_argument(
                "NINFER_GLIMMER_DRAFT_TEMPERATURE is a positive number, not " + factor);
        }
    }
    return out;
}

std::string describe(const DraftDraw& draw) {
    if (!draw.shared) { return ", drafts by argmax"; }
    if (draw.temperature == 1.0F) { return {}; }
    return ", drafts at " + std::to_string(draw.temperature) + " x the request's temperature";
}

ops::SamplingConfig proposal_config(const DraftDraw& draw,
                                    const ResolvedSamplingParameters& request) {
    ops::SamplingConfig out;
    if (draw.shared && request.temperature > 0.0F) {
        out.temperature = request.temperature * draw.temperature;
        out.seed        = request.seed;
    }
    return out;
}

} // namespace ninfer::models::glimmer::speculative
