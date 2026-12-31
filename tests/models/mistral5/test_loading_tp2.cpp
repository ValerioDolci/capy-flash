// Mistral 5 loading at tp 1 and tp 2: plan and materialize an artifact (the synthetic reference
// checkpoint's or the released model's, tools/convert/mistral5.py) with load/sharding.h.
//
// Plan (host only): the Inkling 2 path rejects the artifact; every parameter's parents carry the
// axis of loading::logical_shard (tested against the table in test_shard_map.cpp); the routed
// expert banks, and with --embedding-host the token embedding, are the only HostMapped parents (two
// banks per MoE layer); the per-rank device bytes are printed by class.
// Materialize (tp CUDA devices): the device memory each rank's weights take; every device parent
// byte-identical to the slice of its artifact parent the host applies itself (reader bytes +
// PlaneCopy list), the GDP and latent MoE projections and the output head after unpacking the split
// planes they are kept in and the routers after widening the BF16 copy they are kept in where it is
// exact; every rank's views of a split parameter with the narrowed shape; the expert banks one
// page-locked copy that every rank addresses, the spans of experts 0, E/2-1, E/2, E-1 of the first
// and last MoE layer (routed_expert_spans: codes and scales of each bank, 3 342 336 B for the
// released geometry) equal to the artifact's bytes, W2 by neurons; each rank's Parameters (its GDP
// and query heads, its half of the expert ids).
// Device expert layers (--expert-exclusive-layers 1 with the offload backend): the banks of the
// first MoE layer mapped from the artifact with its bytes, out of the page-locked allocation and
// gone after release_pageable_host_weights(); the later layers' W2 by neurons, as every layer's
// without them.

#include "artifact/fixture.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/slices.h"
#include "core/device.h"
#include "models/inkling2/load.h"
#include "models/mistral5/execution/parameters.h"
#include "models/mistral5/load.h"
#include "models/mistral5/load/sharding.h"
#include "ninfer/ops/split_bf16.h"
#include "ops/common/split_bf16_weight.h"
#include "ops/moe_relu2/neuron_major_rows.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace m5 = ninfer::models::mistral5;
using artifact::ShardAxis;
using ninfer::test::artifact_fixture::require;

std::string kind_of(const std::string& name) {
    for (const char* kind :
         {"/gdp/", "/attention/", "/indexer/", "/moe/experts/", "/moe/shared/", "/moe/", "/ffn/"}) {
        if (name.find(kind) != std::string::npos) { return std::string(kind); }
    }
    return name.starts_with("text/layers/") || name.starts_with("mtp/layers/") ? "norms/conn"
                                                                               : name;
}

std::uint64_t free_bytes(int device) {
    std::size_t free = 0, total = 0;
    if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo failed");
    }
    return free;
}

std::vector<std::byte> download(const std::byte* data, std::uint64_t bytes) {
    std::vector<std::byte> out(bytes);
    if (cudaMemcpy(out.data(), data, bytes, cudaMemcpyDefault) != cudaSuccess) {
        throw std::runtime_error("reading a parent failed");
    }
    return out;
}

// The format a staged parent is kept in, from its `bytes` in the artifact: BF16 matrices as split
// planes, FP32 ones as BF16 where every value is one.
QType kept_format(const std::vector<std::byte>& bytes, std::uint64_t elements) {
    if (bytes.size() == 2 * elements) { return QType::BF16_SPLIT12; }
    std::vector<std::uint32_t> values(static_cast<std::size_t>(elements));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    std::uint32_t seen = 0;
    for (const auto value : values) { seen |= value; }
    return (seen & 0xFFFFU) == 0 ? QType::BF16 : QType::FP32;
}

// The bytes of a parent as the artifact encodes them: split planes give their BF16 words back, the
// BF16 copy of an FP32 matrix its values.
std::vector<std::byte> stored_bytes(const WeightParent& parent, std::size_t bytes) {
    if (parent.geometry.format == QType::BF16 && bytes == 4 * parent.geometry.elements) {
        const auto words = download(parent.data, parent.geometry.bytes);
        std::vector<std::byte> out(bytes, std::byte{0});
        for (std::size_t i = 0; i < words.size() / 2; ++i) {
            std::memcpy(out.data() + 4 * i + 2, words.data() + 2 * i, 2);
        }
        return out;
    }
    if (parent.geometry.layout != QuantLayout::SplitPlanes) {
        return download(parent.data, parent.geometry.bytes);
    }
    const Weight weight = native_weight(
        {parent.geometry.shape, {WeightRegion{&parent, 0, parent.geometry.elements}}});
    const DeviceBuffer back(static_cast<std::size_t>(parent.geometry.elements) * 2);
    Tensor words(back.p, DType::BF16, {weight.k, weight.n});
    ops::split_bf16_unpack(ops::detail::split_bf16_planes(weight), words, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    return download(static_cast<const std::byte*>(back.p), back.bytes);
}

int check_expert_spans(const m5::Model& model, const artifact::Reader& reader, int tp) {
    int failures       = 0;
    const auto& config = model.config().text;
    const auto& blocks = model.weights().text.blocks;
    std::vector<const m5::MoeWeights*> layers;
    for (const auto& block : blocks) {
        if (block.moe) { layers.push_back(&*block.moe); }
    }
    const std::uint32_t E = config.num_experts;
    std::map<std::size_t, std::vector<std::byte>> objects; // artifact parents read once
    for (const auto* moe : {layers.front(), layers.back()}) {
        for (const std::uint32_t expert : {0U, E / 2 - 1, E / 2, E - 1}) {
            const std::byte* first = nullptr;
            for (int device = 0; device < tp; ++device) {
                const auto spans = m5::routed_expert_spans(model, *moe, expert, device);
                if (spans.up.spans.size() != 2 || spans.down.spans.size() != 2) {
                    std::cerr << "expert " << expert << ": a bank is not codes + scales\n";
                    ++failures;
                }
                const std::uint64_t matrix =
                    std::uint64_t(config.expert_intermediate) * config.expert_latent;
                const std::uint64_t expected = 2 * (matrix / 2 + matrix / 32);
                if (spans.bytes() != expected) {
                    std::cerr << "expert " << expert << ": " << spans.bytes() << " B, expected "
                              << expected << '\n';
                    ++failures;
                }
                if (first == nullptr) { first = spans.up.parent->data; }
                if (spans.up.parent->data != first) {
                    std::cerr << "expert " << expert << ": the ranks address different banks\n";
                    ++failures;
                }
            }
            // The artifact's bytes of the expert's spans, from the parameters' own objects; W2's
            // two planes rearranged.
            const auto spans = m5::routed_expert_spans(model, *moe, expert, 0);
            for (const auto& [bank, id] : {std::pair{&spans.up, moe->experts[expert].up},
                                           std::pair{&spans.down, moe->experts[expert].down}}) {
                const auto& name  = model.weight(id, 0).source_objects.at(0);
                const auto handle = reader.directory().object_index.at(name);
                auto& bytes       = objects[handle.index];
                if (bytes.empty()) { bytes = reader.read_object(handle); }
                for (std::size_t plane = 0; plane < bank->spans.size(); ++plane) {
                    const auto& span = bank->spans[plane];
                    const auto got   = download(bank->parent->data + span.offset, span.bytes);
                    std::vector<std::byte> want(bytes.data() + span.offset,
                                                bytes.data() + span.offset + span.bytes);
                    if (bank == &spans.down) {
                        const auto apply = plane == 0 ? ops::neuron_major::codes_from_rows
                                                      : ops::neuron_major::scales_from_rows;
                        apply(bytes.data() + span.offset, want.data());
                    }
                    if (got != want) {
                        std::cerr << name << " expert " << expert << ": bank bytes differ\n";
                        ++failures;
                    }
                }
            }
        }
    }
    std::printf("expert spans: experts 0, E/2-1, E/2, E-1 of two layers checked on %d rank(s)\n",
                tp);
    return failures;
}

// The banks of the first MoE layer when it lives on the GPUs alone.
int check_device_layer(const artifact::Reader& reader, int tp, bool plan_only) {
    int failures        = 0;
    const auto expected = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << "device expert layer: " << what << '\n';
            ++failures;
        }
    };
    LoadOptions options;
    options.tp               = tp;
    options.offload_experts  = true;
    options.exclusive_layers = 1;
    auto plan                = m5::plan_load(reader, options);
    const auto layers        = plan.config().text.count(m5::Ffn::Moe);
    std::set<std::size_t> device_banks, down_banks;
    for (const auto& block : plan.weights().text.blocks) {
        if (!block.moe) { continue; }
        for (const auto& expert : block.moe->experts) {
            for (const auto id : {expert.up, expert.down}) {
                const auto index = plan.parameter(id).binding.parts.front().object.index;
                if (device_banks.size() < 2 || device_banks.contains(index)) {
                    device_banks.insert(index);
                } else if (id == expert.down) {
                    down_banks.insert(index);
                }
            }
        }
    }
    const std::uint64_t host_bytes = plan.materialization().host_mapped_bytes;
    std::uint64_t bytes            = 0;
    bool ranks = true, orders = true;
    for (const auto& item : plan.materialization().host_mapped_objects) {
        const bool device = device_banks.contains(item.object.index);
        if (device) { bytes += item.bytes; }
        ranks  = ranks && item.pageable_rank == (device ? 1U : 0U);
        orders = orders && item.rearranged.empty() != down_banks.contains(item.object.index);
    }
    expected(plan.materialization().host_pageable_ranked && ranks,
             "its two banks are the load-only copies");
    expected(orders, "the later layers' down banks alone are rearranged by neurons");
    options.exclusive_layers = static_cast<std::uint32_t>(layers) + 1;
    try {
        (void)m5::plan_load(reader, options);
        expected(false, "more layers than the model has are refused");
    } catch (const artifact::ArtifactError&) {}
    int devices = 0;
    if (plan_only || cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
        return failures;
    }
    std::vector<int> ids;
    for (int device = 0; device < tp; ++device) { ids.push_back(device); }
    ExecutionContext execution(ids);
    auto model                    = m5::materialize_model(std::move(plan), execution);
    const auto& stats             = model->storage_stats();
    const std::uint64_t load_only = stats.host_pageable_bytes + stats.host_pageable_mapped_bytes;
    std::printf("device expert layer: %llu B load-only (%llu mapped), %llu B page-locked\n",
                static_cast<unsigned long long>(load_only),
                static_cast<unsigned long long>(stats.host_pageable_mapped_bytes),
                static_cast<unsigned long long>(stats.host_mapped_bytes));
    expected(load_only >= bytes && stats.host_mapped_bytes + bytes <= host_bytes,
             "its banks are not page-locked");
    expected(model->expert_down_layout(0) == ops::Relu2DownLayout::RowMajor &&
                 model->expert_down_layout(1) == ops::Relu2DownLayout::NeuronMajor,
             "its W2 stays by rows");
    for (const auto& block : model->weights().text.blocks) {
        if (!block.moe) { continue; }
        for (const auto id : {block.moe->experts.front().up, block.moe->experts.front().down}) {
            const auto weight = model->weight(id, 0);
            const auto stored =
                reader.read_object(reader.directory().object_index.at(weight.source_objects.at(0)));
            const WeightParent& parent = *weight.view.parts.front().parent;
            expected(std::memcmp(parent.data, stored.data(), stored.size()) == 0,
                     "its banks hold the artifact's bytes");
        }
        break;
    }
    expected(model->release_pageable_host_weights() == load_only &&
                 model->release_pageable_host_weights() == 0,
             "its banks go once");
    return failures;
}

int check_parameters(const m5::Model& model, int device, int tp) {
    const auto p        = m5::execution::make_parameters(model, device);
    const auto& config  = model.config().text;
    int failures        = 0;
    const auto expected = [&](bool ok, const char* what) {
        if (!ok) {
            std::cerr << "rank " << device << ": " << what << '\n';
            ++failures;
        }
    };
    for (std::size_t b = 0; b < p.text.blocks.size(); ++b) {
        const auto& block = p.text.blocks[b];
        if (block.gdp) {
            expected(block.gdp->heads == static_cast<std::int32_t>(config.gdp_heads) / tp,
                     "GDP heads");
            expected(block.gdp->conv.ne[0] ==
                         static_cast<std::int32_t>(config.gdp_conv_channels()) / tp,
                     "GDP convolution channels");
        }
        if (block.attention) {
            expected(block.attention->query_heads ==
                         static_cast<std::int32_t>(config.num_attention_heads) / tp,
                     "query heads");
            expected(block.attention->kv_rows == static_cast<std::int32_t>(config.key_width()),
                     "replicated K/V head");
        }
        if (block.moe) {
            const auto share = static_cast<std::int32_t>(config.num_experts) / tp;
            expected(block.moe->bank.experts == share &&
                         block.moe->bank.first_expert == share * device,
                     "the rank's expert ids");
            expected(block.moe->bank.up.shape.at(0) ==
                         std::uint64_t(share) * config.expert_intermediate,
                     "the rank's up bank rows");
        }
    }
    return failures;
}

int run(const std::filesystem::path& path, int tp, bool plan_only, bool embedding_host, bool mtp) {
    artifact::Reader reader(path);
    try {
        (void)inkling2::plan_load(reader, {});
        std::cerr << "the Inkling 2 path accepted a Mistral 5 artifact\n";
        return 1;
    } catch (const artifact::ArtifactError& error) {
        std::printf("Inkling 2 path rejects it: %s\n", error.what());
    }
    LoadOptions options;
    options.tp             = tp;
    options.embedding_host = embedding_host;
    if (mtp) { options.speculative = SpeculativeBackend::Mtp; }
    auto plan          = m5::plan_load(reader, options);
    const auto& config = plan.config();
    const auto& mplan  = plan.materialization();
    require(mplan.device_count == tp, "the plan is not for tp devices");
    require(config.mtp == mtp, "the plan's MTP layer follows --mtp");

    std::map<std::size_t, std::array<const artifact::DevicePlacement*, 2>> placed;
    for (const auto& item : mplan.device_objects) {
        placed[item.object.index][static_cast<std::size_t>(item.device)] = &item;
    }
    int failures = 0;
    std::map<std::string, std::array<std::uint64_t, 2>> by_kind;
    std::array<std::uint64_t, 2> total{};
    std::set<std::size_t> counted, host_objects;
    std::map<std::string, std::vector<std::uint64_t>> shapes;
    for (std::size_t index = 0; index < plan.parameter_count(); ++index) {
        const auto& reference = plan.parameter(m5::WeightId{index});
        const auto& name      = reference.name;
        const auto shard      = m5::loading::logical_shard(name, reference.shape, config, options);
        if (shard.axis == ShardAxis::HostMapped) {
            for (const auto& part : reference.binding.parts) {
                host_objects.insert(part.object.index);
            }
            continue;
        }
        const ShardAxis axis = tp == 1 ? ShardAxis::Replicated : shard.axis;
        for (const auto& part : reference.binding.parts) {
            const auto found = placed.find(part.object.index);
            if (found == placed.end()) {
                std::cerr << name << ": parent has no device placement\n";
                ++failures;
                continue;
            }
            for (int device = 0; device < tp; ++device) {
                const auto* item = found->second[static_cast<std::size_t>(device)];
                if (item == nullptr || item->axis != axis) {
                    std::cerr << name << ": device " << device << " placement differs\n";
                    ++failures;
                    continue;
                }
                if (counted.insert(part.object.index * 2 + static_cast<std::size_t>(device))
                        .second) {
                    by_kind[kind_of(name)][static_cast<std::size_t>(device)] += item->bytes;
                    total[static_cast<std::size_t>(device)] += item->bytes;
                }
            }
        }
        if (artifact::is_sharded(axis)) {
            auto shape = reference.shape;
            shape[axis == ShardAxis::Rows ? 0 : 1] /= static_cast<std::uint64_t>(tp);
            shapes[name] = shape;
        }
    }
    const std::size_t moe_layers = config.text.count(m5::Ffn::Moe) + (mtp ? 1U : 0U);
    std::set<std::size_t> planned_host;
    for (const auto& item : mplan.host_mapped_objects) { planned_host.insert(item.object.index); }
    if (planned_host != host_objects ||
        host_objects.size() != 2 * moe_layers + (embedding_host ? 1U : 0U)) {
        std::cerr << "the host-mapped parents are not the expert banks (" << host_objects.size()
                  << ")\n";
        ++failures;
    }
    std::printf("%s: tp %d, %zu parameters, %zu device parents, %zu host-mapped parents "
                "(%.2f GiB)\n",
                path.filename().c_str(), tp, plan.parameter_count(), mplan.device_objects.size(),
                host_objects.size(), double(mplan.host_mapped_bytes) / (1ULL << 30));
    for (const auto& [kind, bytes] : by_kind) {
        std::printf("  %-22s rank0 %13llu B  rank1 %13llu B\n", kind.c_str(),
                    static_cast<unsigned long long>(bytes[0]),
                    static_cast<unsigned long long>(bytes[1]));
    }
    std::printf("  %-22s rank0 %13llu B  rank1 %13llu B\n", "total",
                static_cast<unsigned long long>(total[0]),
                static_cast<unsigned long long>(total[1]));
    failures += check_device_layer(reader, tp, plan_only);
    if (failures != 0 || plan_only) { return failures; }

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
        std::cout << "SKIP: materialization needs " << tp << " CUDA devices\n";
        return 77;
    }
    const std::vector<artifact::DevicePlacement> placements = mplan.device_objects;
    std::vector<std::optional<std::size_t>> parameter_object(plan.parameter_count());
    for (std::size_t index = 0; index < plan.parameter_count(); ++index) {
        const auto& parts = plan.parameter(m5::WeightId{index}).binding.parts;
        bool one          = !parts.empty();
        for (const auto& part : parts) { one = one && part.object == parts.front().object; }
        if (one) { parameter_object[index] = parts.front().object.index; }
    }
    std::vector<int> ids;
    for (int device = 0; device < tp; ++device) { ids.push_back(device); }
    ExecutionContext execution(ids);
    std::array<std::uint64_t, 2> before{};
    for (int device = 0; device < tp; ++device) {
        before[static_cast<std::size_t>(device)] = free_bytes(device);
    }
    auto model = m5::materialize_model(std::move(plan), execution);
    for (int device = 0; device < tp; ++device) {
        const auto used = before[static_cast<std::size_t>(device)] - free_bytes(device);
        std::printf("  device memory taken by the weights, rank %d: %.2f GiB\n", device,
                    double(used) / (1ULL << 30));
    }
    std::map<std::pair<std::size_t, int>, const WeightParent*> parents;
    std::size_t views_checked = 0;
    for (int device = 0; device < tp; ++device) {
        const auto data = model->weight_data(device);
        for (std::size_t index = 0; index < data.size(); ++index) {
            const auto& bound = data[index];
            if (bound.view.parts.empty()) { continue; }
            if (const auto shape = shapes.find(bound.name); shape != shapes.end()) {
                ++views_checked;
                if (bound.view.shape != shape->second) {
                    std::cerr << bound.name << ": rank " << device << " view shape differs\n";
                    ++failures;
                }
            }
            if (parameter_object[index]) {
                parents[{*parameter_object[index], device}] = bound.view.parts.front().parent;
            }
        }
    }
    std::uint64_t compared       = 0;
    std::size_t parents_compared = 0;
    std::map<QType, std::pair<std::size_t, std::uint64_t>> staged; // parents and bytes
    for (const auto& placement : placements) {
        const auto found = parents.find({placement.object.index, placement.device});
        if (found == parents.end()) {
            std::cerr << "object " << placement.object.index << " device " << placement.device
                      << ": no bound parameter reaches it\n";
            ++failures;
            continue;
        }
        const WeightParent& parent = *found->second;
        auto source                = reader.read_object(placement.object);
        std::vector<std::byte> want;
        if (artifact::is_sharded(placement.axis)) {
            want.assign(placement.bytes, std::byte{0});
            for (const auto& copy : placement.copies) {
                std::memcpy(want.data() + copy.dest_offset, source.data() + copy.source_offset,
                            copy.bytes);
            }
        } else {
            want = std::move(source);
        }
        if (cudaSetDevice(placement.device) != cudaSuccess) {
            throw std::runtime_error("cudaSetDevice failed");
        }
        if (placement.staged) {
            require(parent.geometry.format == kept_format(want, parent.geometry.elements),
                    "a staged parent is kept in the format of fewest bytes");
            auto& [count, bytes] = staged[parent.geometry.format];
            ++count;
            bytes += parent.geometry.bytes;
        } else {
            require(parent.geometry.layout != QuantLayout::SplitPlanes,
                    "only staged parents are kept in split planes");
        }
        if (stored_bytes(parent, want.size()) != want) {
            std::cerr << "object " << placement.object.index << " device " << placement.device
                      << ": bytes differ from the slice\n";
            ++failures;
        }
        compared += want.size();
        ++parents_compared;
    }
    std::printf("materialized: %zu device parents compared byte for byte (%.2f GiB), %zu split "
                "views checked\n",
                parents_compared, double(compared) / (1ULL << 30), views_checked);
    for (const auto& [format, kept] : staged) {
        std::cout << "staged, kept in " << artifact::format_name(format) << ": " << kept.first
                  << " parents, " << kept.second << " B\n";
    }
    // The input parent and the output of a GDP block, the latent projections and the router of a
    // MoE block, the output head.
    const auto ranks   = static_cast<std::size_t>(tp);
    const auto split   = staged[QType::BF16_SPLIT12].first;
    const auto routers = staged[QType::BF16].first + staged[QType::FP32].first;
    if (split != (2 * (model->config().text.count(m5::Mixer::Gdp) + moe_layers) + 1) * ranks ||
        routers != moe_layers * ranks) {
        std::cerr << split << " parents in split planes and " << routers << " staged routers\n";
        ++failures;
    }
    failures += check_expert_spans(*model, reader, tp);
    for (int device = 0; device < tp; ++device) {
        failures += check_parameters(*model, device, tp);
    }
    std::printf("Parameters built and checked on %d rank(s)\n", tp);
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::filesystem::path path;
        int tp              = 2;
        bool plan_only      = false;
        bool embedding_host = false;
        bool mtp            = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--artifact" && i + 1 < argc) {
                path = argv[++i];
            } else if (arg == "--tp" && i + 1 < argc) {
                tp = std::stoi(argv[++i]);
            } else if (arg == "--plan-only") {
                plan_only = true;
            } else if (arg == "--embedding-host") {
                embedding_host = true;
            } else if (arg == "--mtp") {
                mtp = true;
            } else {
                std::cerr << "usage: --artifact PATH [--tp 1|2] [--plan-only] [--embedding-host] "
                             "[--mtp]\n";
                return 2;
            }
        }
        if (path.empty()) {
            std::cout << "SKIP: supply --artifact (a Mistral 5 artifact)\n";
            return 77;
        }
        const int failures = run(path, tp, plan_only, embedding_host, mtp);
        if (failures == 77) { return 77; }
        std::cout << (failures ? "FAIL" : "OK") << " mistral5 loading tp " << tp << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
