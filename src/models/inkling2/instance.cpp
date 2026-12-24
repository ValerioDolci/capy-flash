#include "models/inkling2/instance.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "models/inkling2/chat_format.h"
#include "models/inkling2/load.h"
#include "models/lanes/options.h"
#include "models/load_options.h"
#include "models/vision/engine_options.h"
#include "runtime/engine/family_engine.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::models::inkling2 {
namespace {

// The artifact's own limits: the context the checkpoint declares (model_max_length) and the
// stacked attention inputs (one parent per input, tools/convert/inkling2_recipes.py) that the
// forward reads as one Linear.
void validate_artifact(const EngineOptions& options, const Config& config) {
    if (options.max_context > config.text.max_position_embeddings) {
        throw std::invalid_argument("Inkling 2 max_context " + std::to_string(options.max_context) +
                                    " exceeds the model's model_max_length " +
                                    std::to_string(config.text.max_position_embeddings) +
                                    ": lower --max-context");
    }
}

void validate_layout(const Model& model) {
    const AttentionWeights& attention = model.weights().text.layers.front().attention;
    const auto parent                 = [&](WeightId id) {
        const auto& parts = model.weight(id).view.parts;
        return parts.empty() ? nullptr : parts.front().parent;
    };
    if (parent(attention.query) != parent(attention.gate)) {
        throw std::invalid_argument(
            "Inkling 2 artifact has the old layout (separate attention input parents): reconvert "
            "the checkpoint with tools/convert/inkling2.py");
    }
}

// The family's part of lanes::construct_model.
struct Startup {
    using Instance                          = ModelInstance;
    static constexpr const char* kSignature = "inkling2-text";
    static constexpr bool kHintsKvCapacity  = false;

    // What this Program implements: up to kMaximumEngineConcurrency requests at a time, images with
    // --vision (the artifact's vision component), speculative decoding with the artifact's
    // drafters, a device-only context cache at one request.
    static void validate(const EngineOptions& options, const ExecutionContext& execution) {
        if (!options.masked_scripts.empty()) {
            throw std::invalid_argument(
                "masked scripts (--mask-scripts) are not supported on Inkling 2: its sampler "
                "takes no token mask");
        }
        lanes::validate_engine_options(options, execution, "Inkling 2");
        // The context cache keeps the last sequence of the one lane (endpoint and prompt anchor).
        if (options.max_concurrency > 1 && options.context_cache.enabled) {
            throw std::invalid_argument("Inkling 2 with --max-concurrency above 1 has no context "
                                        "cache: pass --no-prefix-reuse");
        }
        // --spec mtp: the artifact's DSpark drafter (component mtp), --spec dflash2: its DFlash2
        // drafter (component dflash2); K drafts per round. An artifact without the component
        // decodes without it.
        if (options.speculative.backend != SpeculativeBackend::None &&
            (options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 7 ||
             options.speculative.proposal_head != ProposalHead::Full)) {
            throw std::invalid_argument(
                "Inkling 2 speculative decoding is --spec mtp|dflash2 --draft-tokens 1..7 (the "
                "artifact's drafter), without --lm-head-draft");
        }
        if (options.speculative.adaptive_drafts != 0) {
            throw std::invalid_argument("Inkling 2 verifies --draft-tokens drafts every round: "
                                        "remove --adaptive-draft");
        }
        vision::validate_engine_options(options, kDefaultMaxVisionTokens);
    }

    static LoadPlan plan(const artifact::Reader& reader, const EngineOptions& options) {
        validate_artifact(options, parse_config(reader.directory(), models::load_options(options)));
        return plan_load(reader, models::load_options(options));
    }

    static std::unique_ptr<Model> materialize(LoadPlan&& plan, ExecutionContext& execution,
                                              const StartupObserver* observer) {
        auto model = materialize_model(std::move(plan), execution, observer);
        validate_layout(*model);
        return model;
    }

    static FrontendResources frontend_resources(const Model& model) {
        const auto& resources = model.resources();
        return {.tokenizer_json         = resources.tokenizer_json,
                .tokenizer_config_json  = resources.tokenizer_config_json,
                .chat_template_jinja    = resources.chat_template_jinja,
                .generation_config_json = resources.generation_config_json,
                .image_token = resources.image_processor ? resources.image_processor->image_token
                                                         : std::string_view()};
    }

    static void describe(const ModelInstance& instance, LoadSummary& summary) {
        const Model& loaded       = *instance.model;
        summary.architecture      = std::string(kTextArchitecture);
        summary.chat_format       = kChatFormat;
        summary.reasoning_efforts = kReasoningEfforts;
        auto formats              = runtime::resident_weight_formats(loaded);
        for (int rank = 0; rank < loaded.device_count(); ++rank) {
            for (std::uint32_t layer = 0; layer < loaded.config().text.num_hidden_layers; ++layer) {
                for (const auto& bank : loaded.expert_banks(layer, rank)) {
                    formats.emplace(artifact::format_name(bank->gate_up_parent.geometry.format));
                }
            }
        }
        summary.weight_formats.assign(formats.begin(), formats.end());
    }
};

} // namespace

std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                    ExecutionContext& execution) {
    return std::make_unique<runtime::FamilyEngine<ModelInstance>>(
        "Inkling 2", options, execution, lanes::construct_model<Startup>(options, execution));
}

} // namespace ninfer::models::inkling2
