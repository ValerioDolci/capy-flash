#include "models/context/decode_graphs.h"
#include "core/device_scope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::context {
namespace {

DecodeGraphProfile& select_graph_profile(DecodeGraphFamily& family, std::uint32_t batch_size,
                                         std::uint32_t frontier, const char* label) {
    const auto it = std::find_if(
        family.profiles.begin(), family.profiles.end(), [&](const DecodeGraphProfile& profile) {
            return profile.batch_size == batch_size && profile.min_execution_frontier <= frontier &&
                   frontier <= profile.max_execution_frontier;
        });
    if (it == family.profiles.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage is incomplete");
    }
    return *it;
}

DecodeGraphTopology& select_graph_topology(DecodeGraphFamily& family, std::uint32_t topology_class,
                                           const char* label) {
    const auto it = std::find_if(family.topologies.begin(), family.topologies.end(),
                                 [topology_class](const DecodeGraphTopology& topology) {
                                     return topology.topology_class == topology_class;
                                 });
    if (it == family.topologies.end()) {
        throw std::logic_error(std::string(label) + " CUDA Graph topology is unavailable");
    }
    return *it;
}

DecodeGraphExecutable& install_graph_profile(DecodeGraphFamily& family, DecodeGraphProfile& profile,
                                             const char* label) {
    DecodeGraphTopology& topology   = select_graph_topology(family, profile.topology_class, label);
    const std::size_t profile_index = static_cast<std::size_t>(&profile - family.profiles.data());
    if (topology.installed_profile != profile_index) {
        install_graph_definition(family, topology, profile_index);
    }
    return topology.executable;
}

// Observation only: the entry is appended within the capacity reserved by install_sampling.
void record_accepted_length(RequestControl& request, std::uint8_t length) noexcept {
    std::vector<std::uint8_t>& lengths = request.speculative_stats.accepted_lengths;
    if (lengths.size() < request.accepted_length_steps) { lengths.push_back(length); }
}

} // namespace

void install_graph_definition(DecodeGraphFamily& family, DecodeGraphTopology& topology,
                              std::size_t profile_index) {
    const DecodeGraphProfile& profile = family.profiles[profile_index];
    const bool same_topology =
        topology.installed_profile &&
        family.profiles[*topology.installed_profile].split_topk == profile.split_topk;
    if (same_topology) {
        topology.executable.update(profile.definition);
    } else {
        topology.executable.instantiate(profile.definition);
    }
    topology.installed_profile = profile_index;
}

std::size_t free_device_bytes(int device) {
    const ScopedCurrentDevice scope(device);
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

void validate_graph_profiles(const std::vector<GraphExecutionProfile>& profiles,
                             std::uint32_t max_frontier, const char* label) {
    if (profiles.empty() || profiles.front().min != 0 || profiles.back().max != max_frontier) {
        throw std::logic_error(std::string(label) + " CUDA Graph coverage has invalid endpoints");
    }
    for (std::size_t i = 0; i < profiles.size(); ++i) {
        if (profiles[i].min > profiles[i].max ||
            (i != 0 && profiles[i].min != profiles[i - 1].max + 1)) {
            throw std::logic_error(std::string(label) + " CUDA Graph coverage has a gap");
        }
    }
}

void instantiate_graph_family(
    DecodeGraphFamily& family, const char* label, DeviceContext& device,
    const std::function<void(std::uint32_t frontier, std::uint32_t batch_size)>& prepare,
    const std::function<void()>& synchronize) {
    if (family.profiles.empty()) {
        throw std::logic_error(std::string(label) + " CUDA Graph family has no profiles");
    }

    for (std::size_t i = 0; i < family.profiles.size(); ++i) {
        DecodeGraphProfile& profile = family.profiles[i];
        if (!profile.definition.ready()) {
            throw std::logic_error(std::string(label) + " CUDA Graph definition is empty");
        }
        const auto existing =
            std::find_if(family.topologies.begin(), family.topologies.end(),
                         [&](const DecodeGraphTopology& topology) {
                             return topology.topology_class == profile.topology_class;
                         });
        if (existing != family.topologies.end()) { continue; }

        family.topologies.emplace_back();
        DecodeGraphTopology& topology = family.topologies.back();
        topology.topology_class       = profile.topology_class;
        topology.executable.instantiate(profile.definition);
        topology.installed_profile = i;
    }

    const auto install_and_upload = [&](DecodeGraphTopology& topology, std::size_t profile_index) {
        if (topology.installed_profile != profile_index) {
            install_graph_definition(family, topology, profile_index);
        }
        topology.executable.upload(device.stream);
        synchronize();
    };

    for (DecodeGraphTopology& topology : family.topologies) {
        std::optional<std::size_t> first_profile;
        for (std::size_t i = 0; i < family.profiles.size(); ++i) {
            if (family.profiles[i].topology_class == topology.topology_class) {
                if (!first_profile) {
                    first_profile = i;
                    install_and_upload(topology, i);

                    DecodeGraphProfile& profile = family.profiles[i];
                    prepare(profile.min_execution_frontier, profile.batch_size);
                    synchronize();
                    topology.executable.launch(device.stream);
                    synchronize();
                    continue;
                }
                install_and_upload(topology, i);
            }
        }
        if (!first_profile) {
            throw std::logic_error(std::string(label) + " CUDA Graph topology has no definitions");
        }
        if (topology.installed_profile != *first_profile) {
            install_and_upload(topology, *first_profile);
        }
    }
}

RoundGraph select_round_graph(DecodeGraphFamily& family, std::size_t batch_size,
                              std::uint32_t frontier, const char* label) {
    DecodeGraphProfile& profile =
        select_graph_profile(family, static_cast<std::uint32_t>(batch_size), frontier, label);
    return {profile, &install_graph_profile(family, profile, label)};
}

void require_round_membership(std::span<const std::uint32_t> lanes,
                              std::span<const runtime::RoundBudget> budgets,
                              std::uint32_t max_concurrency, const char* label) {
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument(std::string(label) + " membership is invalid");
    }
}

void require_round_lane(std::span<const std::uint32_t> lanes, std::size_t row,
                        std::uint32_t max_concurrency, const char* label) {
    const std::uint32_t lane = lanes[row];
    if (lane >= max_concurrency ||
        std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
            lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
        throw std::invalid_argument(std::string(label) + " contains an invalid or duplicate lane");
    }
}

bool ledger_at_decode_frontier(const SequenceState& sequence) {
    return sequence.ledger_frontier == sequence.execution_frontier + 1 &&
           sequence.ledger.size() == sequence.ledger_frontier &&
           sequence.prefix_identity.size() == sequence.ledger_frontier &&
           sequence.prefix_digests.size() == sequence.ledger_frontier;
}

std::uint32_t drafts_within_budget(const runtime::RoundBudget& budget) noexcept {
    return budget.generated_tokens_remaining > 1 ? budget.generated_tokens_remaining - 1U : 0U;
}

void record_speculative_row(RequestControl& request, SpeculativeTotals& totals,
                            std::uint32_t extent, std::int32_t accepted) {
    if (extent == 0) {
        request.speculative_stats.fallback_steps += 1;
        totals.fallback_steps += 1;
    } else {
        request.speculative_stats.rounds += 1;
        request.speculative_stats.drafted_tokens += extent;
        request.speculative_stats.accepted_tokens += static_cast<std::uint32_t>(accepted);
        totals.record(extent, static_cast<std::uint32_t>(accepted));
        for (std::int32_t i = 0; i < accepted; ++i) {
            request.speculative_stats.accepted_per_position[static_cast<std::size_t>(i)] += 1;
        }
    }
    if (request.accepted_length_steps != 0) {
        record_accepted_length(request, extent == 0 ? kSpeculativeFallbackStep
                                                    : static_cast<std::uint8_t>(accepted));
    }
}

void set_round_pending(RequestControl& request, PendingKind kind, std::uint32_t base_E,
                       std::uint32_t base_S, std::uint32_t produced, double seconds) {
    request.pending = PendingCandidate{
        .kind = kind, .base_E = base_E, .base_S = base_S, .prompt_tokens = 0, .produced = produced};
    request.lifecycle = Lifecycle::Pending;
    request.timings.decode_seconds += seconds;
}

} // namespace ninfer::models::context
