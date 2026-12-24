#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/vision/prefill_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

// A prompt's images and videos: what the Program accepts, the Vision control of its items, and the
// session that encodes those a prefill still needs.

namespace ninfer::models::qwen3_5::detail {
namespace {

struct ControlPlan final : MediaControl {
    explicit ControlPlan(qwen3_5::VisionControlPlan plan_in) : plan(std::move(plan_in)) {}

    qwen3_5::VisionControlPlan plan;
};

} // namespace

void ProgramImpl::validate_prompt(const PreparedPromptData& prompt) const {
    for (const TokenId id : prompt.token_ids) {
        if (id < 0 || id >= execution::dimension(parameters.model.resources().public_token_count)) {
            throw std::invalid_argument("prompt contains token outside the public token domain");
        }
    }
    if (prompt.token_types.size() != prompt.token_ids.size() ||
        prompt.positions.size() != 3ULL * prompt.token_ids.size()) {
        throw std::invalid_argument("prepared prompt token metadata has an invalid shape");
    }
    if (prompt.has_media() != !prompt.media_payloads.empty() ||
        prompt.media_payloads.size() != prompt.vision_items.size()) {
        throw std::invalid_argument("prepared prompt media payload is incomplete");
    }
    for (std::size_t i = 0; i < prompt.media_payloads.size(); ++i) {
        if (!prompt.media_payloads[i] ||
            prompt.media_payloads[i]->patch_elements !=
                prompt.vision_items[i].patch_count * kPreparedVisionPatchFeatures) {
            throw std::invalid_argument("prepared prompt media item payload has an invalid shape");
        }
    }
    if (prompt.has_media() && !vision_enabled) {
        throw std::invalid_argument("Vision is disabled for this Engine");
    }
}

std::shared_ptr<const MediaControl>
ProgramImpl::plan_media(const PreparedPromptData& prompt) const {
    if (!workspace_plan.vision) {
        throw std::logic_error("Vision prompt has no startup workspace plan");
    }
    auto control = std::make_shared<ControlPlan>(
        qwen3_5::plan_vision_control(prompt, *parameters.model.config().vision));
    // Refuses items whose consumers overlap: under MTP an item's first consumer is the column
    // before it.
    (void)vision::suffix_uses(prompt.vision_items, 0,
                              speculative_backend == SpeculativeBackend::Mtp);
    for (std::size_t index = 0; index < control->plan.items.size(); ++index) {
        const qwen3_5::VisionItemControlPlan& item = control->plan.items[index];
        if (item.merged_count > workspace_plan.vision->max_merged_tokens ||
            execution::VisionContext::workspace_bytes(
                *parameters.model.config().vision, *vision_parameters().vision,
                prompt.vision_items[index].patch_count, item.merged_count,
                *workspace_plan.vision) > workspace_plan.vision->encode_peak_bytes) {
            throw std::invalid_argument("vision item exceeds the Program workspace envelope");
        }
    }
    return control;
}

void ProgramImpl::start_media_prefill(RequestControl::Prefill& prefill) {
    PreparedPromptData& prompt = prefill.prompt;
    if (!prefill.media) {
        prompt.release_all_media_payloads();
        return;
    }
    const std::vector<vision::UseSpan>& uses = prefill.media->uses;
    std::vector<bool> used(prompt.media_payloads.size(), false);
    for (const vision::UseSpan& use : uses) {
        if (use.item >= used.size()) {
            throw std::logic_error("Vision plan references a missing media payload");
        }
        used[use.item] = true;
    }
    for (std::size_t index = 0; index < used.size(); ++index) {
        if (!used[index]) { prompt.media_payloads[index].reset(); }
    }
    const auto* planned = dynamic_cast<const ControlPlan*>(prefill.media->control.get());
    if (planned == nullptr) {
        throw std::logic_error("Vision suffix plan has no prepared metadata");
    }
    const std::uint32_t first_item = uses.front().item;
    auto control                   = std::make_shared<qwen3_5::VisionControl>(
        qwen3_5::build_vision_control(prompt, planned->plan, first_item));
    for (const vision::UseSpan& use : uses) {
        if (use.item < first_item) {
            throw std::logic_error("Vision suffix item order changed during admission");
        }
        if (use.item - first_item >= control->items.size()) {
            throw std::logic_error("Vision suffix control does not cover a planned item");
        }
    }
    prefill.media->control.reset();
    if (!workspace_plan.vision) {
        throw std::logic_error("Vision prefill has no startup workspace plan");
    }
    const VisionPrefillPlan plan{.control = std::move(control), .uses = uses};
    const DeviceSpan workspace{workspace_storage.base(), workspace_storage.capacity()};
    if (tensor_parallel()) {
        // The tower's rank encodes each item; the other rank receives the embeddings.
        const std::array<vision::Rank, 2> ranks{
            vision::Rank{&device, workspace, workspace_plan.rank_vision(0, vision_rank)},
            vision::Rank{
                &peer->device,
                DeviceSpan{peer->workspace_storage.base(), peer->workspace_storage.capacity()},
                workspace_plan.rank_vision(1, vision_rank)}};
        prefill.vision = execution::start_vision_prefill(ranks, vision_rank, &vision_parameters(),
                                                         prompt, plan, vision_handoff_peak_bytes);
    } else {
        const std::array<vision::Rank, 1> ranks{
            vision::Rank{&device, workspace, &*workspace_plan.vision}};
        prefill.vision = execution::start_vision_prefill(ranks, 0, &parameters, prompt, plan,
                                                         vision_handoff_peak_bytes);
    }
}

} // namespace ninfer::models::qwen3_5::detail
