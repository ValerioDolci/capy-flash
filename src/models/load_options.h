#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string_view>

namespace ninfer::models {

struct LoadOptions {
    EnginePurpose purpose          = EnginePurpose::Generation;
    bool vision                    = false;
    SpeculativeBackend speculative = SpeculativeBackend::None;
    ProposalHead proposal_head     = ProposalHead::Full;
    // Tensor-parallel degree (1 or 2). At 2 the dense Text, MTP and output head are split
    // across both devices of an ExecutionContext; Vision is held whole by `vision_rank` and a
    // masked draft or proposal head by rank 0 (models/qwen3_5/load/sharding.h).
    int tp          = 1;
    int vision_rank = 0;
    // text/token_embedding stays in one mapped page-locked host copy that every rank reads in
    // place (ShardAxis::HostMapped) instead of a device copy per rank.
    bool embedding_host = false;
    // Most bytes of the host-mapped parents to keep page-locked (EngineOptions); 0 = no limit.
    std::uint64_t host_pinned_max_bytes = 0;
    // RoutedExpertOptions::exclusive_layers (models/qwen3_5/qwen4_layer_profile.h,
    // models/mistral5/model.h).
    std::optional<std::uint32_t> exclusive_layers;
    // RoutedExpertBackend::Resident: the routed-expert banks are read into pageable host memory,
    // copied to the GPUs once and freed (MaterializationPlan::host_pageable_ranked).
    bool resident_experts = false;
    // RoutedExpertOptions::host_layers under the resident backend: the banks of N layers stay
    // page-locked instead, for the GPUs to copy the routed experts from
    // (models/qwen3_5/qwen4_layer_profile.h).
    std::uint32_t host_expert_layers = 0;
    // RoutedExpertBackend::Offload: the GPUs hold the routed experts in slots and the CPU computes
    // the ones they miss. Mistral 5 then keeps the experts' down banks in the order its CPU
    // executor reads (models/mistral5/model.h).
    bool offload_experts = false;
    // EngineOptions::loop_contrast (Inkling 2 only).
    LoopContrastOptions loop_contrast;

    bool operator==(const LoadOptions&) const = default;

    [[nodiscard]] bool speculative_enabled() const noexcept {
        return speculative != SpeculativeBackend::None;
    }

    [[nodiscard]] bool mtp() const noexcept { return speculative == SpeculativeBackend::Mtp; }

    [[nodiscard]] bool dflash2() const noexcept {
        return speculative == SpeculativeBackend::DFlash2;
    }

    [[nodiscard]] bool proposal_enabled() const noexcept {
        return purpose == EnginePurpose::Generation && speculative != SpeculativeBackend::None &&
               proposal_head == ProposalHead::Optimized;
    }

    [[nodiscard]] std::string_view speculative_component() const noexcept {
        switch (speculative) {
        case SpeculativeBackend::None:
            return {};
        case SpeculativeBackend::Mtp:
            return "mtp";
        case SpeculativeBackend::DFlash2:
            return "dflash2";
        case SpeculativeBackend::Auto: // both drafters' components (Inkling 2), no single one
            return {};
        }
        return {};
    }
};

// The rank whose device holds the Vision tower: the index of `vision_device` in `devices`, and
// rank 0 when it is unset. Engine validation rejects a `vision_device` outside `devices`.
[[nodiscard]] inline int vision_rank(const EngineOptions& options) noexcept {
    if (!options.vision_device) { return 0; }
    const auto found =
        std::find(options.devices.begin(), options.devices.end(), *options.vision_device);
    return found == options.devices.end() ? 0 : static_cast<int>(found - options.devices.begin());
}

[[nodiscard]] inline LoadOptions load_options(const EngineOptions& options) noexcept {
    return {.purpose               = options.purpose,
            .vision                = options.enable_vision,
            .speculative           = options.speculative.backend,
            .proposal_head         = options.speculative.proposal_head,
            .tp                    = options.tp,
            .vision_rank           = vision_rank(options),
            .embedding_host        = options.embedding_host,
            .host_pinned_max_bytes = options.host_pinned_max_bytes,
            .exclusive_layers      = options.routed_experts.exclusive_layers,
            .resident_experts   = options.routed_experts.backend == RoutedExpertBackend::Resident,
            .host_expert_layers = options.routed_experts.backend == RoutedExpertBackend::Resident
                                      ? options.routed_experts.host_layers
                                      : 0,
            .offload_experts    = options.routed_experts.backend == RoutedExpertBackend::Offload,
            .loop_contrast      = options.loop_contrast};
}

} // namespace ninfer::models
