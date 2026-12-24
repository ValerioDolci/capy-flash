#include "models/glimmer/load.h"

#include "artifact/reader.h"
#include "models/glimmer/load/bindings.h"
#include "models/glimmer/load/draft.h"
#include "models/glimmer/load/sharding.h"

#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::glimmer {

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    ModelWeights weights;
    std::vector<loading::PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    Resources resources;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const ModelWeights& LoadPlan::weights() const { return impl_->weights; }

const Resources& LoadPlan::resources() const { return impl_->resources; }

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

std::size_t LoadPlan::parameter_count() const { return impl_->pending.size(); }

const artifact::ParameterReference& LoadPlan::parameter(WeightId id) const {
    return impl_->pending.at(id.index).reference;
}

std::span<const WeightUse> LoadPlan::uses(WeightId id) const {
    return impl_->pending.at(id.index).uses;
}

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    if (options.tp < 1 || options.tp > static_cast<int>(artifact::kMaximumDevices)) {
        throw std::invalid_argument("tensor parallelism must be 1 or 2");
    }
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    artifact::Binder binder(reader, options.tp);
    out->resources = loading::bind_resources(binder, out->config);
    loading::Bindings bindings(binder);
    out->weights.text = loading::bind_text(bindings, out->config.text);
    if (out->config.vision) {
        out->weights.vision = loading::bind_vision(bindings, *out->config.vision);
    }
    // --spec dflash2 or auto on an artifact without the drafter decodes without it.
    const artifact::Directory& directory = reader.directory();
    if ((options.dflash2() || options.speculative == SpeculativeBackend::Auto) &&
        directory.components.contains("dflash2")) {
        const TextConfig& text = out->config.text;
        const auto config =
            draft::parse_dflash2_config(directory.component("dflash2").config,
                                        {.hidden_size             = text.hidden_size,
                                         .vocab_size              = text.vocab_size,
                                         .num_layers              = text.num_hidden_layers,
                                         .max_position_embeddings = text.max_position_embeddings});
        out->weights.dflash2 = loading::bind_dflash2(bindings, config, text);
    }
    loading::install_shard_resolver(binder, bindings.weights, out->config.text, options);
    out->pending              = std::move(bindings.weights);
    out->materialization      = std::move(binder).finish();
    out->info.name            = reader.directory().metadata.value("name", "glimmer");
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    return LoadPlan(std::move(out));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    if (plan.impl_->options.tp != 1) {
        throw std::invalid_argument("a one-device materialization needs a tp 1 plan");
    }
    auto data    = std::move(plan.impl_);
    auto backing = artifact::materialize(*data->materialization.source,
                                         std::move(data->materialization), device, observer);
    Model::DeviceWeights bound;
    bound[0] = loading::resolve_weights(std::move(data->pending), backing);
    return std::unique_ptr<Model>(
        new Model(std::move(data->config), data->options, std::move(data->weights),
                  std::move(bound), 1, data->resources, std::move(data->info), std::move(backing)));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, ExecutionContext& execution,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    const int tp = plan.impl_->options.tp;
    if (execution.tp != tp) {
        throw std::invalid_argument(
            "ExecutionContext tensor parallelism differs from the load plan");
    }
    if (tp == 1) { return materialize_model(std::move(plan), execution.primary(), observer); }
    auto data    = std::move(plan.impl_);
    auto backing = artifact::materialize(*data->materialization.source,
                                         std::move(data->materialization), execution, observer);
    Model::DeviceWeights bound;
    for (int device = 0; device < tp; ++device) {
        bound[static_cast<std::size_t>(device)] =
            loading::resolve_weights(data->pending, backing, device);
    }
    return std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(bound), tp,
        data->resources, std::move(data->info), std::move(backing)));
}

} // namespace ninfer::models::glimmer
