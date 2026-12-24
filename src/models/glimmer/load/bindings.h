#pragma once

#include "artifact/binder.h"
#include "models/glimmer/config.h"
#include "models/glimmer/model.h"
#include "models/glimmer/weights.h"

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::glimmer::loading {

// The Text component's frontend files; with a vision config, its image processor is checked.
[[nodiscard]] Resources bind_resources(artifact::Binder& binder, const Config& config);

struct PendingWeight {
    artifact::ParameterReference reference;
    std::vector<WeightUse> uses;
    std::vector<std::string> source_objects;
};

class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder(binder) {}

    // A parameter with its linear Uses, each with the artifact's activation policy and, for an
    // A4 Use, its activation divisor.
    [[nodiscard]] WeightId parameter(std::string name, artifact::Shape shape,
                                     std::vector<std::string> inputs   = {},
                                     std::optional<QType> exact_format = {},
                                     artifact::Residency residency = artifact::Residency::Device);
    [[nodiscard]] WeightId direct(std::string name, artifact::Shape shape,
                                  QType format = QType::BF16);

    [[nodiscard]] const PendingWeight& at(WeightId id) const { return weights.at(id.index); }

    [[nodiscard]] WeightUseId use(WeightId id, std::string_view input) const;

    artifact::Binder& binder;
    std::vector<PendingWeight> weights;

private:
    std::map<std::string, WeightId, std::less<>> parameters_;
};

[[nodiscard]] TextWeights bind_text(Bindings& bindings, const TextConfig& config);
[[nodiscard]] VisionWeights bind_vision(Bindings& bindings, const VisionConfig& config);

// The views of one device.
[[nodiscard]] std::vector<BoundWeight>
resolve_weights(std::vector<PendingWeight>&& pending,
                const artifact::MaterializedArtifact& materialized);
// One tensor-parallel rank's views.
[[nodiscard]] std::vector<BoundWeight>
resolve_weights(std::span<const PendingWeight> pending,
                const artifact::MaterializedArtifact& materialized, int device);

} // namespace ninfer::models::glimmer::loading
