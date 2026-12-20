#include "models/mistral5/load.h"

#include "artifact/reader.h"
#include "models/mistral5/load/bindings.h"
#include "models/mistral5/load/sharding.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::mistral5 {

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    ModelWeights weights;
    std::vector<loading::PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    FrontendResources resources;
    InstanceInfo info;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const ModelWeights& LoadPlan::weights() const { return impl_->weights; }

const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

void LoadPlan::reserve_host_pinned_bytes(std::uint64_t bytes) {
    impl_->materialization.host_pinned_reserved_bytes = bytes;
}

void LoadPlan::retain_host_weights(std::shared_ptr<artifact::RetainedHostWeights> retained) {
    impl_->materialization.retained_host = std::move(retained);
}

std::size_t LoadPlan::parameter_count() const { return impl_->pending.size(); }

const artifact::ParameterReference& LoadPlan::parameter(WeightId id) const {
    return impl_->pending.at(id.index).reference;
}

std::span<const WeightUse> LoadPlan::uses(WeightId id) const {
    return impl_->pending.at(id.index).uses;
}

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out = std::make_unique<LoadPlan::Impl>();
    loading::validate_tensor_parallel_ranks(options);
    if (options.proposal_enabled()) {
        throw artifact::ArtifactError("Mistral 5 has no proposal head");
    }
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    artifact::Binder binder(reader, options.tp);
    out->resources = loading::bind_resources(binder);
    loading::Bindings bindings(binder);
    const auto& text  = out->config.text;
    out->weights.text = loading::bind_text(bindings, text, out->config.mtp);
    if (out->config.mtp) {
        out->weights.mtp = loading::bind_mtp(bindings, text, out->weights.text);
    }
    if (out->config.vision) {
        out->weights.vision = loading::bind_vision(bindings, *out->config.vision);
    }
    loading::install_shard_resolver(binder, bindings.weights, out->config, options);
    out->pending                                 = std::move(bindings.weights);
    out->materialization                         = std::move(binder).finish();
    out->materialization.host_pinned_limit_bytes = options.host_pinned_max_bytes;
    // Resident experts: the banks are only the source of the startup copy to the GPUs.
    out->materialization.host_pageable_ranked = options.resident_experts;
    out->info.name = reader.directory().metadata.value("name", std::string(kTextArchitecture));
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    return LoadPlan(std::move(out));
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    auto data    = std::move(plan.impl_);
    auto backing = artifact::materialize(*data->materialization.source,
                                         std::move(data->materialization), device, observer);
    Model::DeviceWeights bound;
    bound[0] = loading::resolve_weights(std::move(data->pending), backing);
    return std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(bound), 1,
        std::move(data->resources), std::move(data->info), std::move(backing)));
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
        std::move(data->resources), std::move(data->info), std::move(backing)));
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace ninfer::models::mistral5
