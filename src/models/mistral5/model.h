#pragma once

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "models/mistral5/config.h"
#include "models/mistral5/resources.h"
#include "models/mistral5/weights.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/weight_input.h"

#include <array>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5 {

struct InstanceInfo {
    std::string name;
    std::string metadata_json;
    std::string provenance_json;
    artifact::ArtifactId artifact_id{};
};

class LoadPlan;

// The first expert layers whose every expert lives on the GPUs alone (RoutedExpertOptions::
// exclusive_layers, offload backend). Their banks are mapped from the artifact, copied to the GPUs
// while the Program is built and released: no RAM holds them.
[[nodiscard]] constexpr std::int32_t device_expert_layers(const LoadOptions& options) noexcept {
    return options.offload_experts ? static_cast<std::int32_t>(options.exclusive_layers.value_or(0))
                                   : 0;
}

// How expert layer `layer`'s bank holds W2: NeuronMajor when the CPU computes the experts the
// device slots miss (LoadOptions::offload_experts), RowMajor, the artifact's bytes, for every other
// reader: the kernels that read a bank in place, the copies of whole layers to the GPUs (the
// resident backend, device_expert_layers), the forward drivers.
[[nodiscard]] constexpr ops::Relu2DownLayout expert_down_layout(const LoadOptions& options,
                                                                std::int32_t layer) noexcept {
    return options.offload_experts && layer >= device_expert_layers(options)
               ? ops::Relu2DownLayout::NeuronMajor
               : ops::Relu2DownLayout::RowMajor;
}

// Where one routed expert lives in its layer's MXFP4 banks: the parent, the expert's rows and the
// byte ranges from the parent's first byte that hold its codes and its UE8M0 scales (2 spans per
// bank). An expert slot is up codes, up scales, down codes, down scales in this order, by rows
// (the bytes of a bank's down spans follow Model::expert_down_layout).
struct ExpertBankSpans {
    const WeightParent* parent = nullptr;
    std::uint64_t row_begin    = 0;
    std::uint64_t row_count    = 0;
    std::vector<ByteSpan> spans;
};

struct RoutedExpertSpans {
    ExpertBankSpans up, down;

    [[nodiscard]] std::uint64_t bytes() const noexcept;
};

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }

    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }

    // Tensor-parallel degree of the backing: 1, or 2 with one view set per rank.
    [[nodiscard]] int device_count() const noexcept { return device_count_; }

    // False when `device` holds none of the parameter's parents.
    [[nodiscard]] bool resident(WeightId id, int device = 0) const;

    // The view on `device`: a complete parent, or that rank's Rows/Columns shard with the split
    // axis of its logical shape narrowed. Throws when the parameter is not resident there.
    [[nodiscard]] const BoundWeight& weight(WeightId id, int device = 0) const;

    [[nodiscard]] ops::WeightInput input(WeightUseId id, int device = 0) const;
    [[nodiscard]] ops::WeightInput input(WeightId id, int device = 0) const;

    // Indexed by WeightId; entries not resident on `device` have an empty view.
    [[nodiscard]] std::span<const BoundWeight> weight_data(int device = 0) const {
        return bound_.at(checked_device(device));
    }

    // The order in which the host bank of expert layer `layer` (the MoE blocks, then the MTP
    // layer) holds the experts' W2 planes: the one place that decides it.
    [[nodiscard]] ops::Relu2DownLayout expert_down_layout(std::int32_t layer) const noexcept {
        return mistral5::expert_down_layout(options_, layer);
    }

    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }

    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

    // Unload: the host-mapped weights' bytes, to outlive this Model (MaterializedArtifact).
    [[nodiscard]] std::shared_ptr<artifact::RetainedHostWeights> release_host_weights() {
        return backing_.release_host_weights();
    }

    // Resident experts or device_expert_layers, once every rank holds its device copy: frees the
    // host copy of those routed-expert banks; their bytes.
    std::uint64_t release_pageable_host_weights() {
        return backing_.release_pageable_host_weights();
    }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, ExecutionContext&,
                                                    const StartupObserver*);
    using DeviceWeights = std::array<std::vector<BoundWeight>, artifact::kMaximumDevices>;

    Model(Config config, LoadOptions options, ModelWeights weights, DeviceWeights bound,
          int device_count, FrontendResources resources, InstanceInfo info,
          artifact::MaterializedArtifact backing);

    [[nodiscard]] std::size_t checked_device(int device) const;

    // Destroy all borrowers before backing.
    artifact::MaterializedArtifact backing_;
    Config config_;
    LoadOptions options_;
    ModelWeights weights_;
    DeviceWeights bound_;
    int device_count_ = 1;
    FrontendResources resources_;
    InstanceInfo info_;
};

// Throws unless `expert` of `moe` binds an up and a down matrix that are each a row block of one
// MXFP4 bank parent.
[[nodiscard]] RoutedExpertSpans routed_expert_spans(const Model& model, const MoeWeights& moe,
                                                    std::uint32_t expert, int device = 0);

} // namespace ninfer::models::mistral5
