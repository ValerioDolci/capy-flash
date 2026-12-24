#pragma once

// The token masks a round samples under (rank 0 only: it samples alone).
//
// Structured output: host-side masks of the constrained rows, uploaded before the round's launch.
// The masks are operands at fixed addresses read by the sampler through SamplingConfig::mask, so
// the graph is not split. The fill/bind shape is ported from ninfer (program/grammar_masks.cpp),
// with per-lane slots and a pinned staging area.
//
// Script mask (EngineOptions::masked_scripts): one allowed-token word vector on the device,
// uploaded at startup; the rows without a constraint read it at every position (stride 0), the
// constrained rows read their grammar masks intersected with it on the host. Every sampled
// position therefore goes through the masked sampling routes, and a request is not constrained
// by it (speculative drafting, the reasoning EOS guard, tool calls are unchanged).

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::context {

class GrammarMasks {
public:
    GrammarMasks(DeviceContext& device, std::uint32_t max_concurrency) noexcept
        : device_(device), max_concurrency_(max_concurrency) {}

    // `slots`: [ceil(V/32), positions, max_concurrency] mask words, one slot per lane. Allocates
    // their pinned twin and one staged prefill SamplingConfig per lane.
    void bind_slots(const Tensor& slots);

    // `words`: [ceil(V/32)] words of the script mask; empty until install_script.
    void bind_script(const Tensor& words) { script_device_ = words; }

    // Program::install_script_mask.
    void install_script(std::span<const std::uint32_t> words);

    // The compact row is under a grammar in the current Program call.
    [[nodiscard]] bool constrained(std::size_t row) const noexcept {
        return round_ != nullptr && round_->constrained(row);
    }

    // The mask of a row without a structured-output constraint: the script mask at every
    // position (stride 0), or {} (no mask) when no script is masked.
    [[nodiscard]] ops::SamplingMask script() const noexcept;
    // Fills the lane's slot with the row's masks for (drafts.size() + 1) positions, uploads it on
    // the device stream (before the launch) and returns the row's SamplingMask; an unconstrained
    // row gets script().
    [[nodiscard]] ops::SamplingMask fill(std::size_t row, std::uint32_t lane,
                                         std::span<const TokenId> drafts);
    // Binds the mask of the first token of row 0 into `lane_config`, the lane's column of the
    // device sampling configs, over the request's `config`. Called once, by the prefill step
    // that samples: the matcher does not move during the prompt.
    void bind_prefill(std::uint32_t lane, const ops::SamplingConfig& config,
                      const Tensor& lane_config);

    // The dead-end position bits of the compact row in the current call's round.
    [[nodiscard]] std::uint32_t dead_positions(std::size_t row) const { return dead_.at(row); }

    // Byte offset of the staged prefill configs in the pinned twin: after the mask words, rounded
    // up to alignof(SamplingConfig) (the mask bytes are only a multiple of 4).
    [[nodiscard]] static constexpr std::size_t
    staged_config_offset(std::size_t mask_bytes) noexcept {
        constexpr std::size_t alignment = alignof(ops::SamplingConfig);
        return (mask_bytes + alignment - 1U) / alignment * alignment;
    }

    // The mask provider of one Program call; null when no row is constrained.
    class Round {
    public:
        Round(GrammarMasks& masks, runtime::TokenMaskProvider* provider) noexcept : masks_(masks) {
            masks_.round_ = provider;
            masks_.dead_.fill(0);
        }

        ~Round() {
            masks_.round_ = nullptr;
            masks_.dead_.fill(0);
        }

        Round(const Round&)            = delete;
        Round& operator=(const Round&) = delete;

    private:
        GrammarMasks& masks_;
    };

private:
    DeviceContext& device_;
    const std::uint32_t max_concurrency_;
    runtime::TokenMaskProvider* round_ = nullptr;
    std::array<std::uint32_t, kMaximumConcurrency> dead_{};
    Tensor slots_;
    std::optional<PinnedHostBuffer> slots_host_;
    Tensor script_device_;
    // Host copy of the installed script mask, which a structured-output mask is intersected with.
    std::vector<std::uint32_t> script_host_;
};

} // namespace ninfer::models::context
