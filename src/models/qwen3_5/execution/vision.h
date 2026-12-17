#pragma once

#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/vision/prefill_session.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer::models::qwen3_5::execution {

using detail::VisionPrefillPlan;

struct VisionItemView {
    std::span<const std::uint16_t> patches;
    const qwen3_5::VisionItemControl* control = nullptr;
};

// The Qwen tower: its workspace layout and the encode of one item.
class VisionContext {
public:
    VisionContext(DeviceContext& device, const execution::Parameters& parameters);

    [[nodiscard]] static std::size_t workspace_bytes(const VisionConfig& config,
                                                     const VisionParameters& parameters,
                                                     std::size_t patches, std::size_t merged_tokens,
                                                     const vision::WorkspacePlan& plan);
    // The encoding rank's plan for items of up to `max_merged_tokens` merged tokens: the handoff
    // past the general prefix and the merger hidden, then the tower's encode peak.
    [[nodiscard]] static vision::WorkspacePlan plan_workspace(const VisionConfig& config,
                                                              const VisionParameters& parameters,
                                                              std::uint32_t max_merged_tokens,
                                                              std::size_t general_capacity_bytes);

    void encode(const VisionItemView& item, Tensor& output, DeviceSpan backing,
                const vision::WorkspacePlan& plan) const;

private:
    DeviceContext& ctx_;
    const VisionConfig& config_;
    const VisionParameters& parameters_;
};

// Checks the Qwen control of each suffix item against the prepared item, then starts the prompt's
// Vision prefill session over `ranks` (rank 0 alone at tp 1, ranks 0 and 1 at tp 2), which encodes
// each item with the tower of `encoder_parameters`, the Parameters of rank `vision_rank`.
[[nodiscard]] std::unique_ptr<vision::PrefillSession>
start_vision_prefill(std::span<const vision::Rank> ranks, int vision_rank,
                     const execution::Parameters* encoder_parameters,
                     qwen3_5::PreparedPromptData& prompt, const VisionPrefillPlan& plan,
                     std::size_t& handoff_peak_bytes);

} // namespace ninfer::models::qwen3_5::execution
