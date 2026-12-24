// Glimmer loading at tp 1 and tp 2: plan and materialize an artifact (the synthetic reference
// checkpoint's, or the released model's) with the placement of load/sharding.h.
//
// Plan (host only): the Qwen and Inkling 2 paths reject the artifact; at tp 2 every parameter's
// parent carries the placement of expected_placement.h (heads and FFN width split, output head
// split by its padded rows, the rest replicated) and the per-rank device bytes are printed by
// class.
// Materialize (tp CUDA devices): the device memory each rank's weights take, every device parent
// byte-identical to the slice of its artifact parent the host applies itself (reader bytes +
// PlaneCopy list), each rank's views with the narrowed logical shapes, and each rank's
// Parameters: stacked attention input and gate|up, row-parallel output and down, the head's rows
// and its rows below the vocabulary, the embedding table and its global scale, the rotary table.
// --embedding-host: text/token_embedding and its global scale are the plan's HostMapped parents,
// on no device; once materialized every rank addresses the same page-locked host copies,
// byte-identical to the artifact's parents.
// --vision (an artifact with the vision component): the same for every parent of the image tower,
// and the plan binds exactly the artifact's vision/ parameters.

#include "artifact/binder.h"
#include "artifact/fixture.h"
#include "artifact/reader.h"
#include "artifact/slices.h"
#include "core/device.h"
#include "models/glimmer/execution/parameters.h"
#include "models/glimmer/expected_placement.h"
#include "models/glimmer/load.h"
#include "models/inkling2/load.h"
#include "models/qwen3_5/load.h"

#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
namespace gl = ninfer::models::glimmer;
using artifact::ShardAxis;
using ninfer::test::artifact_fixture::require;
using ninfer::test::glimmer::expected_placement;
using ninfer::test::glimmer::rank_shape;

const char* axis_name(ShardAxis axis) {
    switch (axis) {
    case ShardAxis::Replicated:
        return "replicated";
    case ShardAxis::Rows:
        return "rows";
    case ShardAxis::Columns:
        return "columns";
    case ShardAxis::PrimaryOnly:
        return "primary";
    case ShardAxis::SingleDevice:
        return "single-device";
    case ShardAxis::HostMapped:
        return "host-mapped";
    }
    return "?";
}

std::uint64_t free_bytes(int device) {
    std::size_t free = 0, total = 0;
    if (cudaSetDevice(device) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) {
        throw std::runtime_error("cudaMemGetInfo failed");
    }
    return free;
}

bool is_table(const std::string& name) {
    return name == "text/token_embedding" || name == "text/token_embedding_global_scale";
}

int check_parameters(const gl::Model& model, int device, int tp) {
    const gl::execution::Parameters parameters(model, device);
    const auto& c = model.config().text;
    const auto& t = parameters.text;
    int failures  = 0;
    const auto n  = [](const ops::SingleProjectionWeight& w) { return std::uint64_t(w.weight.n); };
    const auto k  = [](const ops::SingleProjectionWeight& w) { return std::uint64_t(w.weight.k); };
    const std::uint64_t H = c.hidden_size, F = c.intermediate_size / tp;
    const std::uint64_t q = c.query_width() / tp, kv = c.key_width() / tp;
    for (std::size_t layer = 0; layer < t.layers.size(); ++layer) {
        const auto& p = t.layers[layer];
        if (n(p.attention_input) != 2 * q + 2 * kv || k(p.attention_input) != H ||
            n(p.attention_output) != H || k(p.attention_output) != q || n(p.ffn_input) != 2 * F ||
            k(p.ffn_input) != H || n(p.ffn_down) != H || k(p.ffn_down) != F ||
            p.input_norm.ne[0] != std::int32_t(H) || p.post_ffn_norm.ne[0] != std::int32_t(H) ||
            p.attention_input.weight.qtype != QType::NVFP4 ||
            p.attention_input.policy != ops::LinearPolicy::A16Only) {
            std::cerr << "layer " << layer << " rank " << device << ": operand extents differ\n";
            ++failures;
        }
    }
    const auto rows      = std::int32_t(c.padded_vocab_size / tp);
    const auto valid     = std::min<std::int64_t>(std::int64_t(c.vocab_size) - device * rows, rows);
    const auto row_bytes = std::int32_t(H / 2 + H / 16);
    if (t.layers.size() != c.num_hidden_layers || t.output_head.weight.n != rows ||
        t.head_rows != rows || t.valid_rows != valid || t.embedding.table.ne[0] != row_bytes ||
        t.embedding.table.ne[1] != std::int32_t(c.vocab_size) ||
        t.embedding.table.dtype != DType::U8 || !std::isfinite(t.embedding.global_scale) ||
        t.embedding.global_scale <= 0.0F || t.final_norm.ne[0] != std::int32_t(H)) {
        std::cerr << "rank " << device << ": head or embedding operands differ\n";
        ++failures;
    }
    // The rotary table on the rank's device, the host formula's bits.
    const auto expected = gl::execution::rotary_inverse_frequencies(c);
    std::vector<float> got(expected.size());
    if (!expected.empty() && (t.inv_freq.ne[0] != std::int32_t(expected.size()) ||
                              cudaMemcpy(got.data(), t.inv_freq.data, got.size() * 4,
                                         cudaMemcpyDeviceToHost) != cudaSuccess ||
                              std::memcmp(got.data(), expected.data(), got.size() * 4) != 0)) {
        std::cerr << "rank " << device << ": the rotary table differs\n";
        ++failures;
    }
    std::printf("rank %d: head rows %d (%d below the vocabulary), G = %.9g (0x%08x), inv_freq[1] "
                "= %.9g\n",
                device, t.head_rows, t.valid_rows, double(t.embedding.global_scale),
                std::bit_cast<std::uint32_t>(t.embedding.global_scale),
                expected.size() > 1 ? double(expected[1]) : 0.0);
    return failures;
}

int run(const std::filesystem::path& path, int tp, bool plan_only, bool embedding_host,
        bool vision) {
    artifact::Reader reader(path);
    try {
        (void)qwen3_5::plan_load(reader, {});
        std::cerr << "the Qwen path accepted a Glimmer artifact\n";
        return 1;
    } catch (const artifact::ArtifactError& error) {
        std::printf("Qwen path rejects it: %s\n", error.what());
    }
    try {
        (void)inkling2::plan_load(reader, {});
        std::cerr << "the Inkling 2 path accepted a Glimmer artifact\n";
        return 1;
    } catch (const artifact::ArtifactError& error) {
        std::printf("Inkling 2 path rejects it: %s\n", error.what());
    }
    auto plan = gl::plan_load(
        reader, LoadOptions{.vision = vision, .tp = tp, .embedding_host = embedding_host});
    const auto& mplan = plan.materialization();
    require(mplan.device_count == tp, "the plan is not for tp devices");

    std::map<std::size_t, std::array<const artifact::DevicePlacement*, 2>> placed;
    for (const auto& item : mplan.device_objects) {
        placed[item.object.index][static_cast<std::size_t>(item.device)] = &item;
    }
    int failures = 0;
    std::map<std::string, std::array<std::uint64_t, 2>> by_kind;
    std::array<std::uint64_t, 2> total{};
    std::set<std::size_t> counted;
    std::map<std::string, std::vector<std::uint64_t>> shapes; // parameter -> rank shape
    std::set<std::size_t> host_objects;                       // the HostMapped parents
    std::set<std::string> bound_tower;                        // the vision/ parameters
    for (std::size_t index = 0; index < plan.parameter_count(); ++index) {
        const auto& reference = plan.parameter(gl::WeightId{index});
        const auto& name      = reference.name;
        auto expect           = expected_placement(name);
        if (tp == 1) { expect = {ShardAxis::Replicated, expect.kind}; }
        const bool tower = name.starts_with("vision/");
        if (tower) { bound_tower.insert(name); }
        if (tower || (embedding_host && is_table(name))) {
            for (const auto& part : reference.binding.parts) {
                host_objects.insert(part.object.index);
                if (placed.contains(part.object.index)) {
                    std::cerr << name << ": a device holds the host-mapped parent\n";
                    ++failures;
                }
            }
            continue;
        }
        for (const auto& part : reference.binding.parts) {
            const auto object = part.object.index;
            const auto found  = placed.find(object);
            if (found == placed.end()) {
                std::cerr << name << ": parent has no device placement\n";
                ++failures;
                continue;
            }
            for (int device = 0; device < tp; ++device) {
                const auto* item = found->second[static_cast<std::size_t>(device)];
                if (item == nullptr) {
                    std::cerr << name << ": device " << device << " lacks the parent\n";
                    ++failures;
                    continue;
                }
                if (item->axis != expect.axis) {
                    std::cerr << name << ": device " << device << " placement "
                              << axis_name(item->axis) << ", expected " << axis_name(expect.axis)
                              << '\n';
                    ++failures;
                }
                if (counted.insert(object * 2 + static_cast<std::size_t>(device)).second) {
                    by_kind[expect.kind][static_cast<std::size_t>(device)] += item->bytes;
                    total[static_cast<std::size_t>(device)] += item->bytes;
                }
            }
        }
        if (artifact::is_sharded(expect.axis)) {
            shapes[name] = rank_shape(reference.shape, expect.axis);
        }
    }
    std::printf("%s: tp %d, %zu parameters, %zu device parents\n", path.filename().c_str(), tp,
                plan.parameter_count(), mplan.device_objects.size());
    std::set<std::string> stored_tower;
    for (const auto& [name, reference] : reader.directory().bindings) {
        if (vision && name.starts_with("vision/")) { stored_tower.insert(name); }
    }
    if (plan.parameter_count() !=
            4 + 12ULL * plan.config().text.num_hidden_layers + stored_tower.size() ||
        bound_tower != stored_tower || stored_tower.empty() == vision) {
        std::cerr << "the plan does not bind the contract's parameters\n";
        ++failures;
    }
    std::set<std::size_t> planned_host;
    for (const auto& item : mplan.host_mapped_objects) { planned_host.insert(item.object.index); }
    const std::size_t tables = embedding_host ? 2U : 0U;
    if (planned_host != host_objects || host_objects.size() < tables ||
        (!vision && host_objects.size() != tables)) {
        std::cerr << "the host-mapped parents are not the token embedding's, its scale's and the "
                     "image tower's\n";
        ++failures;
    }
    if (!host_objects.empty()) {
        std::printf("  %-12s %llu B in mapped page-locked host memory\n", "host",
                    static_cast<unsigned long long>(mplan.host_mapped_bytes));
    }
    for (const auto& [kind, bytes] : by_kind) {
        std::printf("  %-12s rank0 %13llu B  rank1 %13llu B\n", kind.c_str(),
                    static_cast<unsigned long long>(bytes[0]),
                    static_cast<unsigned long long>(bytes[1]));
    }
    std::printf("  %-12s rank0 %13llu B  rank1 %13llu B\n", "total",
                static_cast<unsigned long long>(total[0]),
                static_cast<unsigned long long>(total[1]));
    if (failures != 0 || plan_only) { return failures; }

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < tp) {
        std::cout << "SKIP: materialization needs " << tp << " CUDA devices\n";
        return 77;
    }
    const std::vector<artifact::DevicePlacement> placements = mplan.device_objects;
    std::vector<std::optional<std::size_t>> parameter_object(plan.parameter_count());
    for (std::size_t index = 0; index < plan.parameter_count(); ++index) {
        const auto& parts = plan.parameter(gl::WeightId{index}).binding.parts;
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
    auto model = gl::materialize_model(std::move(plan), execution);
    for (int device = 0; device < tp; ++device) {
        const auto used = before[static_cast<std::size_t>(device)] - free_bytes(device);
        std::printf("  device memory taken by the weights, rank %d: %llu B (%.2f GiB)\n", device,
                    static_cast<unsigned long long>(used), double(used) / (1ULL << 30));
    }

    std::map<std::pair<std::size_t, int>, const WeightParent*> parents;
    std::size_t views_checked = 0;
    for (int device = 0; device < tp; ++device) {
        const auto data = model->weight_data(device);
        for (std::size_t index = 0; index < data.size(); ++index) {
            const auto& bound = data[index];
            if (bound.view.parts.empty()) {
                std::cerr << bound.name << ": rank " << device << " has no view\n";
                ++failures;
                continue;
            }
            const auto shape = shapes.find(bound.name);
            if (shape != shapes.end()) {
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
        require(parent.geometry.bytes == want.size(), "device parent size");
        std::vector<std::byte> got(want.size());
        if (cudaSetDevice(placement.device) != cudaSuccess ||
            cudaMemcpy(got.data(), parent.data, got.size(), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
            throw std::runtime_error("download of a device parent failed");
        }
        if (got != want) {
            std::cerr << "object " << placement.object.index << " device " << placement.device
                      << " (" << axis_name(placement.axis) << "): bytes differ from the slice\n";
            ++failures;
        }
        compared += got.size();
        ++parents_compared;
    }
    std::printf("materialized: %zu device parents compared byte for byte (%llu B), %zu split views "
                "checked\n",
                parents_compared, static_cast<unsigned long long>(compared), views_checked);
    std::uint64_t host_bytes = 0;
    for (const auto object : host_objects) {
        const auto want        = reader.read_object(artifact::ObjectHandle{object});
        const std::byte* first = nullptr;
        for (int device = 0; device < tp; ++device) {
            const auto found = parents.find({object, device});
            if (found == parents.end()) {
                std::cerr << "rank " << device << ": no view of a host-mapped parent\n";
                ++failures;
                continue;
            }
            const WeightParent& parent = *found->second;
            cudaPointerAttributes attributes{};
            std::vector<std::byte> got(want.size());
            if (cudaSetDevice(device) != cudaSuccess ||
                cudaPointerGetAttributes(&attributes, parent.data) != cudaSuccess ||
                cudaMemcpy(got.data(), parent.data, got.size(), cudaMemcpyDefault) != cudaSuccess) {
                throw std::runtime_error("reading a host-mapped parent failed");
            }
            if (first == nullptr) { first = parent.data; }
            if (attributes.type != cudaMemoryTypeHost || parent.data != first || got != want) {
                std::cerr << "rank " << device
                          << ": a host-mapped parent is not the one host copy of the artifact's "
                             "bytes\n";
                ++failures;
            }
        }
        host_bytes += want.size();
    }
    if (!host_objects.empty()) {
        std::printf("host-mapped: %zu parents, one page-locked copy of each for %d rank(s), %llu B "
                    "compared\n",
                    host_objects.size(), tp, static_cast<unsigned long long>(host_bytes));
    }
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
        bool vision         = false;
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
            } else if (arg == "--vision") {
                vision = true;
            } else {
                std::cerr << "usage: --artifact PATH [--tp 1|2] [--plan-only] [--embedding-host] "
                             "[--vision]\n";
                return 2;
            }
        }
        if (path.empty()) {
            std::cout << "SKIP: supply --artifact (a Glimmer artifact)\n";
            return 77;
        }
        const int failures = run(path, tp, plan_only, embedding_host, vision);
        if (failures == 77) { return 77; }
        std::cout << (failures ? "FAIL" : "OK") << " glimmer loading tp " << tp << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
