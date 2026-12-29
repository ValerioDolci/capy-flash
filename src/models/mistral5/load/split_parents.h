#pragma once

#include "artifact/materializer.h"

#include <memory>
#include <span>
#include <vector>

namespace ninfer::models::mistral5::loading {

// Matrices encoded anew as parents of the same shapes, in one allocation of their size.
struct SplitParents {
    std::unique_ptr<DeviceArena> storage;
    std::vector<WeightParent> parents; // in the order of the matrices
};

// Encodes contiguous [N,K] parents of the current device in fewer bytes, without loss:
// - BF16 as split planes (ninfer/ops/split_bf16.h; K a multiple of 256 up to 8192), which hold any
//   words. A matrix with so many exceptions that its planes would take no less memory than its
//   words stays QType::BF16 and takes the BF16 routes.
// - FP32 as BF16 when BF16 holds every one of its values, as in a matrix widened by the converter.
// The others are copied as they are. Returns once the device is done.
[[nodiscard]] SplitParents split_parents(std::span<const WeightParent> matrices);

// Puts split_parents() of rank `rank`'s staged parents (Bindings::split, Bindings::narrow) in their
// place and frees the staging memory. `device` is the rank's CUDA device.
void split_staged_parents(artifact::MaterializedArtifact& materialized, int rank, int device);

} // namespace ninfer::models::mistral5::loading
