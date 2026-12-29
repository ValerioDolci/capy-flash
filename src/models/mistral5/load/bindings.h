#pragma once

#include "artifact/binder.h"
#include "models/mistral5/config.h"
#include "models/mistral5/resources.h"
#include "models/mistral5/weights.h"

#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::mistral5::loading {

[[nodiscard]] FrontendResources bind_resources(artifact::Binder& binder);

struct PendingWeight {
    artifact::ParameterReference reference;
    std::vector<WeightUse> uses;
    std::vector<std::string> source_objects;
};

class Bindings {
public:
    explicit Bindings(artifact::Binder& binder) : binder(binder) {}

    // A parameter read by the Linear Uses `inputs` (every one A16Only in this family).
    [[nodiscard]] WeightId parameter(std::string name, artifact::Shape shape,
                                     std::vector<std::string> inputs   = {},
                                     std::optional<QType> exact_format = {});
    [[nodiscard]] WeightId direct(std::string name, artifact::Shape shape,
                                  QType format = QType::BF16);

    // The parents of a BF16 parameter stay on the devices as split planes (load/split_parents.h).
    void split(WeightId id) { stage(id); }

    // The parents of an FP32 parameter stay on the devices as BF16 if it holds every value (idem).
    void narrow(WeightId id) { stage(id); }

    [[nodiscard]] const PendingWeight& at(WeightId id) const { return weights.at(id.index); }

    [[nodiscard]] WeightUseId use(WeightId id, std::string_view input) const;

    artifact::Binder& binder;
    std::vector<PendingWeight> weights;

private:
    void stage(WeightId id);

    std::map<std::string, WeightId, std::less<>> parameters_;
};

// `mtp`: the output head also has the MTP layer's Use (mtp/final_hidden). `split_head`: the devices
// keep it as split BF16 planes.
[[nodiscard]] TextWeights bind_text(Bindings& bindings, const TextConfig& config, bool mtp,
                                    bool split_head);
[[nodiscard]] VisionWeights bind_vision(Bindings& bindings, const VisionConfig& config);
[[nodiscard]] MtpWeights bind_mtp(Bindings& bindings, const TextConfig& config,
                                  const TextWeights& target);
[[nodiscard]] std::vector<BoundWeight>
resolve_weights(std::vector<PendingWeight>&& pending,
                const artifact::MaterializedArtifact& materialized);
// One tensor-parallel rank's views; a parameter `device` does not hold keeps an empty view.
[[nodiscard]] std::vector<BoundWeight>
resolve_weights(std::span<const PendingWeight> pending,
                const artifact::MaterializedArtifact& materialized, int device);

} // namespace ninfer::models::mistral5::loading
