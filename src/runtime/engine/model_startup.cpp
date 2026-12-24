#include "runtime/engine/model_startup.h"

#include <cuda_runtime.h>

namespace ninfer::runtime {
namespace {

std::size_t free_device_bytes(int device) {
    int previous = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    CUDA_CHECK(cudaSetDevice(device));
    std::size_t free_bytes   = 0;
    std::size_t total_bytes  = 0;
    const cudaError_t status = cudaMemGetInfo(&free_bytes, &total_bytes);
    CUDA_CHECK(cudaSetDevice(previous));
    CUDA_CHECK(status);
    return free_bytes;
}

} // namespace

std::vector<std::size_t> rank_free_bytes(const ExecutionContext& execution) {
    std::vector<std::size_t> free_bytes;
    for (int rank = 0; rank < execution.tp; ++rank) {
        free_bytes.push_back(
            free_device_bytes(execution.dev[static_cast<std::size_t>(rank)]->device));
    }
    return free_bytes;
}

void synchronize_ranks(const ExecutionContext& execution) {
    for (int rank = 0; rank < execution.tp; ++rank) {
        execution.dev[static_cast<std::size_t>(rank)]->synchronize();
    }
}

ResolvedContextMachineCost primary_context_machine_cost(const ExecutionContext& execution,
                                                        const EngineOptions& options,
                                                        const std::string& signature) {
    const auto& props = execution.primary().props;
    return resolve_context_machine_cost(
        {.hardware_class    = context_cost_hardware_class(props.name, props.major, props.minor),
         .prefill_signature = signature},
        options.context_cost.preset_path);
}

LoadSummary storage_summary(const artifact::MaterializationStats& stats,
                            const ExecutionContext& execution,
                            std::chrono::steady_clock::time_point started) {
    LoadSummary summary;
    summary.load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    summary.upload_seconds           = stats.upload_seconds;
    summary.artifact_bytes_read      = stats.read_bytes;
    summary.host_to_device_bytes     = stats.h2d_bytes;
    summary.peak_staging_bytes       = stats.peak_staging_bytes;
    summary.device_object_count      = stats.device_object_count;
    summary.host_object_count        = stats.host_object_count;
    summary.host_mapped_bytes        = stats.host_mapped_bytes;
    summary.host_pageable_bytes      = stats.host_pageable_bytes;
    summary.host_pageable_objects    = stats.host_pageable_objects;
    summary.host_mapped_objects      = stats.host_mapped_objects;
    summary.host_pinned_limit_bytes  = stats.host_pinned_limit_bytes;
    summary.host_pinned_alloc_failed = stats.host_pinned_alloc_failed;
    for (int i = 0; i < stats.device_count; ++i) {
        const auto rank = static_cast<std::size_t>(i);
        summary.devices.push_back({.device               = execution.dev[rank]->device,
                                   .capacity_bytes       = stats.per_device_capacity_bytes[rank],
                                   .host_to_device_bytes = stats.per_device_h2d_bytes[rank],
                                   .sharded_bytes        = stats.sharded_bytes[rank],
                                   .replicated_bytes     = stats.replicated_bytes[rank],
                                   .local_bytes          = stats.local_bytes[rank],
                                   .host_mapped_bytes = stats.per_device_host_mapped_bytes[rank]});
    }
    return summary;
}

} // namespace ninfer::runtime
