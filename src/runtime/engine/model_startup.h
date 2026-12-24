#pragma once

// What every family's construct_model shares: the ranks' free memory, the device drain between the
// startup phases, and the part of LoadSummary that comes from the artifact's materialization.

#include "artifact/formats.h"
#include "artifact/materializer.h"
#include "core/device.h"
#include "ninfer/types.h"
#include "runtime/engine/context_cache/context_cost.h"

#include <chrono>
#include <cstddef>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace ninfer::runtime {

// A loaded model instance with what the Engine publishes about it and the cost model of its
// context cache.
template <class Instance>
struct ConstructedModel {
    std::unique_ptr<Instance> instance;
    LoadSummary load;
    ContextMachineCostModel context_cost;
};

// Each rank's free device bytes, indexed by rank.
[[nodiscard]] std::vector<std::size_t> rank_free_bytes(const ExecutionContext& execution);

// Waits for every rank's device.
void synchronize_ranks(const ExecutionContext& execution);

// The context cache's cost model on the primary device for the model's prefill `signature`
// (LoadSummary::prefill_signature).
[[nodiscard]] ResolvedContextMachineCost
primary_context_machine_cost(const ExecutionContext& execution, const EngineOptions& options,
                             const std::string& signature);

// Names of the weight formats resident on any rank. At tp 2 a component may sit on one rank alone,
// so no single rank's views list them all.
template <class Model>
[[nodiscard]] std::set<std::string> resident_weight_formats(const Model& model) {
    std::set<std::string> formats;
    for (int rank = 0; rank < model.device_count(); ++rank) {
        for (const auto& weight : model.weight_data(rank)) {
            for (const auto& part : weight.view.parts) {
                formats.emplace(artifact::format_name(part.parent->geometry.format));
            }
        }
    }
    return formats;
}

// The LoadSummary fields the materialization measured, with load_seconds counted from `started`.
[[nodiscard]] LoadSummary storage_summary(const artifact::MaterializationStats& stats,
                                          const ExecutionContext& execution,
                                          std::chrono::steady_clock::time_point started);

} // namespace ninfer::runtime
