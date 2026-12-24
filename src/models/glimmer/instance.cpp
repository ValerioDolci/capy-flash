#include "models/glimmer/instance.h"

#include "artifact/reader.h"
#include "models/glimmer/chat_format.h"
#include "models/glimmer/load.h"
#include "models/glimmer/load/lora.h"
#include "models/lanes/options.h"
#include "models/load_options.h"
#include "models/vision/engine_options.h"
#include "runtime/engine/family_engine.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer {
namespace {

// The artifact's own limits: the context the checkpoint declares (max_position_embeddings).
void validate_artifact(const EngineOptions& options, const Config& config) {
    if (options.max_context > config.text.max_position_embeddings) {
        throw std::invalid_argument("Glimmer max_context " + std::to_string(options.max_context) +
                                    " exceeds the model's max_position_embeddings " +
                                    std::to_string(config.text.max_position_embeddings) +
                                    ": lower --max-context");
    }
}

// The family's part of lanes::construct_model.
struct Startup {
    using Instance                          = ModelInstance;
    static constexpr const char* kSignature = "glimmer-text";
    static constexpr bool kHintsKvCapacity  = true;

    // What this Program implements: up to kMaximumEngineConcurrency requests at a time, a
    // device-only context cache of several conversations, BF16 KV, images with the image tower.
    static void validate(const EngineOptions& options, const ExecutionContext& execution) {
        if (!options.masked_scripts.empty() || options.loop_contrast.mode != LoopContrast::Off) {
            throw std::invalid_argument(
                "masked scripts and loop contrast are not supported on Glimmer");
        }
        lanes::validate_engine_options(options, execution, "Glimmer");
        // --spec dflash2: the artifact's DFlash2 drafter (component dflash2), 1..15 drafts per
        // round;
        // --spec auto: the same drafter, or an ordinary step, chosen for every decode step.
        if (options.speculative.backend != SpeculativeBackend::None &&
            ((options.speculative.backend != SpeculativeBackend::DFlash2 &&
              options.speculative.backend != SpeculativeBackend::Auto) ||
             options.speculative.draft_tokens == 0 || options.speculative.draft_tokens > 15 ||
             options.speculative.proposal_head != ProposalHead::Full)) {
            throw std::invalid_argument(
                "Glimmer speculative decoding is --spec dflash2|auto --draft-tokens 1..15 (the "
                "artifact's drafter), without --lm-head-draft");
        }
        // --adaptive-draft N: a round of one request drafts K or N tokens and verifies as many as
        // pay.
        if (options.speculative.adaptive_drafts > 15) {
            throw std::invalid_argument("Glimmer drafts at most 15 tokens a round: pass "
                                        "--adaptive-draft 1..15");
        }
        vision::validate_engine_options(options, kDefaultMaxVisionTokens);
    }

    static LoadPlan plan(const artifact::Reader& reader, const EngineOptions& options) {
        validate_artifact(options, parse_config(reader.directory(), models::load_options(options)));
        return plan_load(reader, models::load_options(options));
    }

    // The LoRA adapter of --lora, read and checked before the base weights, so a bad one fails at
    // once; empty without the flag.
    static std::optional<loading::Lora> adapter(const artifact::Reader& reader,
                                                const EngineOptions& options) {
        if (options.lora.path.empty()) { return std::nullopt; }
        const Config config = parse_config(reader.directory(), models::load_options(options));
        return loading::load_lora(options.lora, config.text, options.tp);
    }

    static void describe_adapter(const loading::Lora& lora, const EngineOptions& options,
                                 LoadSummary& summary) {
        summary.lora = LoraSummary{.name           = lora.name,
                                   .path           = options.lora.path,
                                   .scale          = lora.scale,
                                   .sites          = lora.sites,
                                   .max_rank       = lora.max_rank,
                                   .bytes_per_rank = lora.rank_bytes(0)};
    }

    static std::unique_ptr<Model> materialize(LoadPlan&& plan, ExecutionContext& execution,
                                              const StartupObserver* observer) {
        return materialize_model(std::move(plan), execution, observer);
    }

    static FrontendResources frontend_resources(const Model& model) {
        return {.tokenizer_json         = model.resources().tokenizer_json,
                .tokenizer_config_json  = model.resources().tokenizer_config_json,
                .chat_template_jinja    = model.resources().chat_template_jinja,
                .generation_config_json = model.resources().generation_config_json};
    }

    static void describe(const ModelInstance& instance, LoadSummary& summary) {
        summary.architecture      = std::string(kTextArchitecture);
        summary.chat_format       = kChatFormat;
        summary.reasoning_efforts = kReasoningEfforts;
        const auto formats        = runtime::resident_weight_formats(*instance.model);
        summary.weight_formats.assign(formats.begin(), formats.end());
        summary.tp_drafter = instance.program->tp_transport().drafter;
    }
};

} // namespace

std::unique_ptr<runtime::EngineFamily> start_engine(const EngineOptions& options,
                                                    ExecutionContext& execution) {
    return std::make_unique<runtime::FamilyEngine<ModelInstance>>(
        "Glimmer", options, execution, lanes::construct_model<Startup>(options, execution));
}

} // namespace ninfer::models::glimmer
