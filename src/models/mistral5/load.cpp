#include "models/mistral5/load.h"

#include "artifact/reader.h"
#include "models/mistral5/load/bindings.h"
#include "models/mistral5/load/sharding.h"
#include "models/mistral5/load/split_parents.h"
#include "ops/moe_relu2/neuron_major.h"
#include "ops/moe_relu2/neuron_major_rows.h"

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

namespace ninfer::models::mistral5 {
namespace {

// How the host holds the routed experts' banks. The CPU executor and the kernels read W2
// neuron-major: every expert's codes and scale words are rearranged in their own place as the bank
// is read. The banks of the first device_expert_layers() layers keep the artifact's bytes and are
// load-only copies (MaterializationPlan::host_pageable_ranked): mapped from the artifact, out of
// the page-locked allocation, until they are on the GPUs.
void place_expert_banks(artifact::MaterializationPlan& plan, const artifact::Reader& reader,
                        std::span<const loading::PendingWeight> pending,
                        const ModelWeights& weights, const LoadOptions& options) {
    using namespace ops::neuron_major;
    std::unordered_set<std::size_t> by_neuron, load_only;
    const auto collect = [&](WeightId id, std::unordered_set<std::size_t>& banks) {
        for (const auto& part : pending[id.index].reference.binding.parts) {
            banks.insert(part.object.index);
        }
    };
    std::int32_t layer = 0; // the MoE blocks in order, then the MTP layer
    const auto place   = [&](const MoeWeights& moe) {
        const bool on_gpus = layer < device_expert_layers(options);
        for (const ExpertWeights& expert : moe.experts) {
            if (on_gpus) { collect(expert.up, load_only); }
            collect(expert.down, on_gpus ? load_only : by_neuron);
        }
        ++layer;
    };
    for (const BlockWeights& block : weights.text.blocks) {
        if (block.moe) { place(*block.moe); }
    }
    if (device_expert_layers(options) > layer) {
        throw artifact::ArtifactError(
            "--expert-exclusive-layers " + std::to_string(device_expert_layers(options)) +
            ": the model has " + std::to_string(layer) + " Text layers with routed experts");
    }
    if (weights.mtp) { place(weights.mtp->moe); }
    if (options.offload_experts) {
        plan.host_pageable_ranked = !load_only.empty();
        plan.host_memory_hint     = ", keep the experts of more layers on the GPUs alone "
                                    "(--expert-exclusive-layers N, 1.6 GiB of RAM less per layer)";
    }
    for (artifact::HostMappedPlacement& placement : plan.host_mapped_objects) {
        if (load_only.contains(placement.object.index)) { placement.pageable_rank = 1; }
        if (!by_neuron.contains(placement.object.index)) { continue; }
        const WeightGeometry& g     = reader.geometry(placement.object);
        const std::uint64_t experts = g.shape.empty() ? 0 : g.shape.front() / kOutputs;
        if (g.format != QType::MXFP4_E2M1_G32_UE8M0 ||
            g.shape != artifact::Shape{experts * kOutputs, kNeurons} ||
            g.code_bytes != experts * kCodeBytes || g.scale_bytes != experts * kScaleBytes) {
            throw artifact::ArtifactError(
                "Mistral 5 routed experts: a down bank is not [E * 768, 4096] in mxfp4");
        }
        placement.rearranged = {
            {.offset = 0, .unit_bytes = kCodeBytes, .units = experts, .apply = codes_from_rows},
            {.offset     = g.scale_offset,
             .unit_bytes = kScaleBytes,
             .units      = experts,
             .apply      = scales_from_rows}};
    }
}

} // namespace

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
    const auto& text = out->config.text;
    // Causal scoring reads the head with the BF16 tensor-core Linear.
    out->weights.text = loading::bind_text(bindings, text, out->config.mtp,
                                           options.purpose == EnginePurpose::Generation);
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
    place_expert_banks(out->materialization, reader, out->pending, out->weights, options);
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
    loading::split_staged_parents(backing, 0, device.device);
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
        const auto rank = static_cast<std::size_t>(device);
        loading::split_staged_parents(backing, device, execution.dev[rank]->device);
        bound[rank] = loading::resolve_weights(data->pending, backing, device);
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
