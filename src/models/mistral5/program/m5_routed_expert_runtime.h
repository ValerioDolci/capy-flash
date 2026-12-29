#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/elastic_arena.h"
#include "core/tensor.h"
#include "models/mistral5/execution/m5_experts.h"
#include "models/mistral5/execution/program_parameters.h"
#include "models/mistral5/execution/text_context.h"
#include "models/mistral5/program/storage/elastic_index.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::mistral5::detail {

class ProgramImpl;

// The routed experts of a Mistral 5 Program (one device or tp 2): every rank's backend
// (execution/m5_experts.h) over the stored banks of the MoE blocks and of the MTP layer, the device
// memory the backend runs in, its expert windows and its cache counters. Owned by value by the
// Program; empty (the forward's moe_bank_relu2 on the layer banks) until constructed.
class M5RoutedExpertRuntime {
public:
    // The backends of `options` on every rank of `program`. The offload backend's slots per layer
    // (options.slots_per_layer, else as many as `budget_bytes` holds on each GPU, at most the
    // rank's share of a layer's experts) live in memory this runtime allocates; it lends the
    // planned `prompt` workspace (base_chunk 0: none) to the prompt chunks wider than the arenas.
    // With the Program's index arena the pool gets elastic columns (storage/elastic_index.h);
    // `decoder` is its layout.
    // `freeze` fixes the residency for exact comparisons (ValidationOptions::expert_freeze).
    void construct(ProgramImpl& program, const RoutedExpertOptions& options, bool mtp,
                   std::size_t budget_bytes, const execution::PromptWorkspacePlan& prompt,
                   ExpertResidencyFreeze freeze, const DecoderStateLayout& decoder);

    // Rank `rank`'s binding for the forward (null without a backend).
    [[nodiscard]] const execution::RankExperts* rank(int rank) const noexcept;

    // Opens the expert window of one execution over both ranks in `window` (no-op without a
    // backend).
    void open_window(std::optional<execution::ExpertWindow>& window, const ProgramImpl& program,
                     execution::M5Window kind) const;

    // The slot cache's counters (rank 0's offload backend, which holds both GPUs' slots).
    [[nodiscard]] ninfer::ExpertCacheRuntimeStats stats() const noexcept;

    // Elastic indexer keys: the slot pools (base slots, then the elastic columns) apart from
    // memory_, before the backends that use them.
    std::unique_ptr<ElasticArena> slots_arena, peer_slots_arena;
    std::unique_ptr<execution::M5RoutedExperts> experts;
    std::unique_ptr<execution::M5RoutedExperts> peer_experts; // tp 2: rank 1's
    std::unique_ptr<ElasticIndexVram> elastic;                // null without elastic indexer keys
    std::uint32_t expert_slots      = 0;
    std::size_t expert_pool_bytes   = 0;
    std::size_t expert_least_bytes  = 0; // the least pool that holds the device layers
    std::int32_t expert_publish_lag = 0;

private:
    // Stored banks per expert layer (MoeParameters::moe_layer: the MoE blocks, then the MTP layer)
    // of rank 0 and of rank 1.
    std::vector<execution::M5ExpertBank> banks_, peer_banks_;
    std::optional<execution::RankExperts> binding_, peer_binding_;
    execution::PromptWorkspacePlan prompt_; // what the offload backend lends (rank 0's binding)
    std::optional<DeviceArena> memory_, peer_memory_;
};

} // namespace ninfer::models::mistral5::detail
