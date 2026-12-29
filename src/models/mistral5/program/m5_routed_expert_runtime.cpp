#include "models/mistral5/program/m5_routed_expert_runtime.h"

#include "core/device_scope.h"
#include "core/expert_cache.h"
#include "models/mistral5/program/program_impl.h"
#include "ops/host_moe/host_moe_executor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::mistral5::detail {
namespace {

// One layer's whole stacked bank (up or down) as one row range of its parent, on `device`: every
// rank's backend partitions the experts itself (ID parity), so it takes the whole layer.
WeightView whole_bank(const Model& model, const MoeWeights& moe, bool up, int device) {
    const auto& head = model.weight(up ? moe.experts.front().up : moe.experts.front().down, device);
    const auto& tail = model.weight(up ? moe.experts.back().up : moe.experts.back().down, device);
    if (head.view.parts.size() != 1 || tail.view.parts.size() != 1 ||
        head.view.parts[0].parent != tail.view.parts[0].parent) {
        throw std::invalid_argument("Mistral 5 routed experts: a layer's experts share one bank");
    }
    const auto rows    = head.view.shape.at(0);
    const auto columns = head.view.shape.at(1);
    const auto count   = moe.experts.size();
    if (tail.view.parts[0].end - head.view.parts[0].begin != count * rows * columns) {
        throw std::invalid_argument("Mistral 5 routed experts: a bank's experts are contiguous");
    }
    return WeightView{{count * rows, columns},
                      {WeightRegion{head.view.parts[0].parent, head.view.parts[0].begin,
                                    tail.view.parts[0].end}}};
}

// The stored banks of every expert layer on `device`: the MoE blocks by their MoE ordinal, then
// the MTP layer.
std::vector<execution::M5ExpertBank> expert_banks(const Model& model, bool mtp, int device) {
    const TextConfig& config = model.config().text;
    std::vector<const MoeWeights*> layers(config.count(Ffn::Moe), nullptr);
    for (std::size_t b = 0; b < config.blocks.size(); ++b) {
        if (config.blocks[b].ffn != Ffn::Moe) { continue; }
        const auto& block = model.weights().text.blocks.at(b);
        if (!block.moe) { throw std::logic_error("Mistral 5 MoE block has no expert weights"); }
        layers.at(config.blocks[b].moe) = &*block.moe;
    }
    if (mtp) {
        if (!model.weights().mtp) { throw std::logic_error("Mistral 5 MTP has no MTP layer"); }
        layers.push_back(&model.weights().mtp->moe);
    }
    std::vector<execution::M5ExpertBank> out;
    out.reserve(layers.size());
    for (const MoeWeights* moe : layers) {
        if (moe == nullptr) {
            throw std::logic_error("Mistral 5 expert layers are not contiguous");
        }
        out.push_back(execution::m5_expert_bank(
            whole_bank(model, *moe, true, device), whole_bank(model, *moe, false, device),
            model.expert_down_layout(static_cast<std::int32_t>(out.size()))));
    }
    return out;
}

// The expert -> slot table of an in-place backend: rank r keeps the experts e % ranks == r.
void upload_partition(const Tensor& table, int rank, int ranks, cudaStream_t stream) {
    std::vector<std::int32_t> slots(static_cast<std::size_t>(table.numel()));
    for (std::size_t e = 0; e < slots.size(); ++e) {
        slots[e] = static_cast<int>(e % static_cast<std::size_t>(ranks)) == rank
                       ? static_cast<std::int32_t>(e)
                       : -1;
    }
    CUDA_CHECK(
        cudaMemcpyAsync(table.data, slots.data(), table.bytes(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

template <class T>
T* take(DeviceArena& arena, std::size_t count) {
    return static_cast<T*>(arena.alloc_bytes(count * sizeof(T), 256).data);
}

// Frozen residency (validation, ValidationOptions::expert_freeze, checked against its opt-in by
// the Program): decided by the prompt windows alone, or no insertion at all.
void apply_freeze(execution::M5OffloadOptions& options, ExpertResidencyFreeze freeze) {
    options.freeze_after_prompt = freeze == ExpertResidencyFreeze::FreezeAfterPrompt;
    options.freeze_all          = freeze == ExpertResidencyFreeze::FreezeAll;
}

} // namespace

void M5RoutedExpertRuntime::construct(ProgramImpl& program, const RoutedExpertOptions& options,
                                      bool mtp, std::size_t budget_bytes,
                                      const execution::PromptWorkspacePlan& prompt,
                                      ExpertResidencyFreeze freeze,
                                      const DecoderStateLayout& decoder) {
    const execution::ProgramParameters& parameters = program.parameters;
    DeviceContext& device                          = program.device;
    const int ranks                                = program.peer ? 2 : 1;
    const TextConfig& config                       = parameters.model.config().text;
    const ops::Relu2ExpertGeometry geo             = execution::routed_expert_geometry(config);
    banks_                                         = expert_banks(parameters.model, mtp, 0);
    if (ranks == 2) { peer_banks_ = expert_banks(parameters.model, mtp, 1); }
    const auto layers = static_cast<std::int32_t>(banks_.size());
    if (layers == 0) { return; }

    if (options.backend == RoutedExpertBackend::Offload) {
        execution::M5OffloadOptions offload(options);
        // CPU threads of the missing experts: an explicit value (--expert-cpu-threads) wins, 0 is
        // resolved from this machine (the app's tuning reads this line).
        std::string reason = "set by the caller (--expert-cpu-threads)";
        if (!offload.cpus.empty()) {
            offload.cpu_threads = static_cast<std::int32_t>(offload.cpus.size());
            reason              = "one per CPU of --expert-cpus";
        } else if (offload.cpu_threads == 0) {
            offload.cpu_threads =
                ops::host::auto_relu2_expert_cpu_threads(ops::host::host_cpu_topology(), &reason);
            reason = "auto: " + reason;
        }
        std::fputs(("routed experts: " + std::to_string(offload.cpu_threads) +
                    " CPU threads for the missing experts (" + reason + ")\n")
                       .c_str(),
                   stderr);
        offload.prompt_tokens = static_cast<std::int32_t>(program.prefill_chunk);
        offload.text_layers   = layers - (mtp ? 1 : 0);
        offload.device_layers = device_expert_layers(parameters.model.options());
        if (ranks == 2) { // the chunks whose exchanges have lanes
            offload.prompt_pass_chunks =
                std::min(offload.prompt_pass_chunks,
                         static_cast<std::int32_t>(execution::kPassOverlapChunks));
        }
        if (prompt.base_chunk > 0) {
            // Chunks wider than the base chunk run on slot-pool memory lent for the prompt.
            prompt_            = prompt;
            offload.base_chunk = prompt.base_chunk;
            for (const execution::PromptWorkspacePlan::Step& step : prompt.steps) {
                if (ranks == 2 && step.columns > execution::kPassOverlapColumns) { break; }
                offload.prompt_workspace_steps.push_back(
                    {.columns          = step.columns,
                     .bytes            = static_cast<std::int64_t>(step.bytes),
                     .pass_chunk_bytes = static_cast<std::int64_t>(step.pass_chunk_bytes)});
            }
        }
        apply_freeze(offload, freeze);
        const bool staged       = execution::staged_miss_split(options);
        const std::int64_t slot = execution::M5OffloadExperts::slot_bytes(layers);
        const std::int32_t most = (geo.experts + ranks - 1) / ranks;
        // Prefill streaming: one I32 [512] table per Text layer on each GPU.
        const auto stream_entries = static_cast<std::size_t>(offload.text_layers) * geo.experts;
        // Tables (slot table, mirror, streaming tables), reads and the miss split's scratch slots,
        // then the slots per layer.
        const std::size_t tables =
            sizeof(std::int32_t) *
            (3U * static_cast<std::size_t>(layers) * geo.experts + stream_entries +
             static_cast<std::size_t>(geo.top_k) * 8U + 1024U);
        const std::size_t stage_bytes =
            staged ? static_cast<std::size_t>(geo.expert_bytes()) * execution::kMissSplitSlots +
                         4U * 4096U
                   : 0U;
        const std::size_t fixed = tables + stage_bytes + (std::size_t(8) << 20);
        std::int32_t slots      = static_cast<std::int32_t>(options.slots_per_layer);
        if (slots == 0) {
            slots = budget_bytes > fixed
                        ? static_cast<std::int32_t>(std::min<std::size_t>(
                              (budget_bytes - fixed) / static_cast<std::size_t>(slot),
                              static_cast<std::size_t>(most)))
                        : 0;
        }
        slots = std::min(slots, most);
        // Elastic indexer keys: of the slots that fit now, the columns to give up until the whole
        // KV capacity is backed (at most one granule per plane of rounding).
        std::int32_t columns = 0;
        if (program.index_arena) {
            const ElasticArena& index = *program.index_arena;
            const std::size_t most_bytes =
                index.span().bytes + index.range_count() * index.granule();
            const std::size_t unbacked = most_bytes - std::min(most_bytes, index.physical_bytes());
            columns                    = static_cast<std::int32_t>(std::min<std::size_t>(
                (unbacked + static_cast<std::size_t>(slot) - 1U) / static_cast<std::size_t>(slot),
                static_cast<std::size_t>(std::max(slots, 0))));
            slots -= columns;
        }
        if (slots < 10) {
            throw std::invalid_argument(
                "Mistral 5 offloaded experts: " + std::to_string(budget_bytes) +
                " bytes of device memory left give " + std::to_string(slots) +
                " expert slots per layer (at least 10): lower --max-context or --kv-capacity");
        }
        offload.slots_per_layer = slots;
        offload.elastic_columns = columns;
        if (offload.device_layers > 0) {
            using Experts           = execution::M5OffloadExperts;
            const std::int32_t ring = offload.stream_min_tokens > 0 ? offload.stream_ring_slots : 0;
            const std::int32_t held = Experts::most_device_layers(layers, offload.text_layers,
                                                                  slots, columns, ranks, ring);
            if (offload.device_layers > held) {
                throw std::invalid_argument(
                    "--expert-exclusive-layers " + std::to_string(offload.device_layers) +
                    ": with " + std::to_string(slots) + " expert slots per layer on each GPU at " +
                    "most " + std::to_string(held) +
                    " layers can live on the GPUs alone (lower --max-context for more slots)");
            }
            expert_least_bytes = static_cast<std::size_t>(slot) *
                                 static_cast<std::size_t>(
                                     columns + Experts::least_slots(offload.device_layers, layers,
                                                                    offload.text_layers, slots,
                                                                    columns, ranks, ring));
        }
        const auto pool_bytes = static_cast<std::size_t>(slot) * (slots + columns);
        // The base slots, then the elastic columns, all of them backed at startup.
        const auto make_slots = [&](int device_id) {
            const std::size_t base = static_cast<std::size_t>(slot) * slots;
            const ElasticRangeSpec tail{base, pool_bytes - base, pool_bytes - base};
            return std::make_unique<ElasticArena>(device_id, pool_bytes,
                                                  std::span<const ElasticRangeSpec>(&tail, 1));
        };
        const auto offsets       = execution::M5OffloadExperts::slot_plane_offsets();
        const auto cache_entries = static_cast<std::size_t>(layers) * geo.experts;
        const auto plane_bytes =
            std::array<std::int64_t, 4>{geo.up_code_bytes(), geo.up_scale_bytes(),
                                        geo.down_code_bytes(), geo.down_scale_bytes()};
        const std::size_t arena_bytes = fixed + (columns > 0 ? 0U : pool_bytes);
        const auto allocate_memory    = [&](DeviceArena& arena, const ElasticArena* elastic_slots,
                                         std::array<std::byte*, 4>& pool,
                                         std::array<std::byte*, 4>& staging,
                                         std::int32_t*& stage_table, std::int32_t*& picks) {
            auto* base = static_cast<std::byte*>(elastic_slots != nullptr
                                                        ? elastic_slots->span().data
                                                        : arena.alloc_bytes(pool_bytes, 4096).data);
            for (std::size_t q = 0; q < 4; ++q) { pool[q] = base + offsets[q]; }
            if (staged) {
                for (std::size_t q = 0; q < 4; ++q) {
                    staging[q] = take<std::byte>(arena, static_cast<std::size_t>(plane_bytes[q]) *
                                                               execution::kMissSplitSlots);
                }
                stage_table = take<std::int32_t>(arena, static_cast<std::size_t>(geo.experts));
                picks       = take<std::int32_t>(arena, execution::kMissSplitSlots + 1U);
            }
        };
        execution::M5OffloadExperts::DeviceMemory memory;
        if (columns > 0) { slots_arena = make_slots(device.device); }
        memory_.emplace(arena_bytes);
        allocate_memory(*memory_, slots_arena.get(), memory.pool, memory.staging,
                        memory.stage_table, memory.picks);
        memory.table = take<std::int32_t>(*memory_, cache_entries);
        memory.reads = take<std::int32_t>(*memory_, static_cast<std::size_t>(geo.top_k) * 8U);
        memory.stream_tables = take<std::int32_t>(*memory_, stream_entries);
        std::optional<execution::M5OffloadExperts::Peer> peer;
        if (ranks == 2) {
            memory.mirror        = take<std::int32_t>(*memory_, cache_entries);
            DeviceContext& rank1 = program.peer->device;
            const ScopedCurrentDevice scope(rank1.device);
            if (columns > 0) { peer_slots_arena = make_slots(rank1.device); }
            peer_memory_.emplace(arena_bytes);
            peer.emplace();
            peer->device = rank1.device;
            peer->stream = rank1.stream;
            allocate_memory(*peer_memory_, peer_slots_arena.get(), peer->pool, peer->staging,
                            peer->stage_table, peer->picks);
            peer->table  = take<std::int32_t>(*peer_memory_, cache_entries);
            peer->mirror = take<std::int32_t>(*peer_memory_, cache_entries);
            peer->reads =
                take<std::int32_t>(*peer_memory_, static_cast<std::size_t>(geo.top_k) * 8U);
            peer->stream_tables = take<std::int32_t>(*peer_memory_, stream_entries);
        }
        auto backend = std::make_unique<execution::M5OffloadExperts>(
            banks_, offload, memory, device.device, device.stream, peer ? &*peer : nullptr);
        expert_publish_lag = backend->publish_lag();
        if (ranks == 2) {
            const ScopedCurrentDevice scope(program.peer->device.device);
            peer_experts = std::make_unique<execution::M5OffloadPeerExperts>(
                layers, slots, *peer, backend.get(), offload.elastic_columns);
        }
        if (columns > 0) {
            std::vector<ElasticIndexVram::Rank> owners{{program.index_arena.get(),
                                                        slots_arena.get(), program.decoder.get(),
                                                        device.stream}};
            if (ranks == 2) {
                owners.push_back({program.peer->index_arena.get(), peer_slots_arena.get(),
                                  program.peer->decoder.get(), program.peer->device.stream});
            }
            elastic = std::make_unique<ElasticIndexVram>(std::move(owners), decoder, *backend);
        }
        // The device layers' banks go once the Program is built (construct_model): no reader may
        // find their addresses.
        for (auto* banks : {&banks_, &peer_banks_}) {
            const auto first =
                std::min(banks->size(), static_cast<std::size_t>(offload.device_layers));
            std::fill_n(banks->begin(), first, execution::M5ExpertBank{});
        }
        experts           = std::move(backend);
        expert_slots      = static_cast<std::uint32_t>(slots);
        expert_pool_bytes = pool_bytes;
    } else if (options.backend == RoutedExpertBackend::Resident) {
        const auto planes = execution::M5ResidentExperts::pool_plane_bytes(geo, layers, ranks);
        std::size_t bytes = sizeof(std::int32_t) * static_cast<std::size_t>(geo.experts) + 4096U;
        for (const std::int64_t plane : planes) {
            bytes += static_cast<std::size_t>(plane) + 4096U;
        }
        const auto build = [&](DeviceArena& arena, int rank, const DeviceContext& owner,
                               std::span<const execution::M5ExpertBank> banks) {
            execution::M5ResidentExperts::DeviceMemory memory;
            for (std::size_t q = 0; q < 4; ++q) {
                memory.pool[q] = take<std::byte>(arena, static_cast<std::size_t>(planes[q]));
            }
            memory.table = Tensor(take<std::int32_t>(arena, static_cast<std::size_t>(geo.experts)),
                                  DType::I32, {geo.experts});
            return std::make_unique<execution::M5ResidentExperts>(geo, banks, memory, rank, ranks,
                                                                  owner.stream);
        };
        memory_.emplace(bytes);
        experts = build(*memory_, 0, device, banks_);
        if (ranks == 2) {
            DeviceContext& rank1 = program.peer->device;
            const ScopedCurrentDevice scope(rank1.device);
            peer_memory_.emplace(bytes);
            peer_experts = build(*peer_memory_, 1, rank1, banks_);
        }
        expert_pool_bytes = bytes;
    } else {
        const auto build = [&](DeviceArena& arena, int rank, const DeviceContext& owner) {
            Tensor table(take<std::int32_t>(arena, static_cast<std::size_t>(geo.experts)),
                         DType::I32, {geo.experts});
            upload_partition(table, rank, ranks, owner.stream);
            return std::make_unique<execution::M5MappedExperts>(table);
        };
        memory_.emplace(std::size_t(1) << 20);
        experts = build(*memory_, 0, device);
        if (ranks == 2) {
            DeviceContext& rank1 = program.peer->device;
            const ScopedCurrentDevice scope(rank1.device);
            peer_memory_.emplace(std::size_t(1) << 20);
            peer_experts = build(*peer_memory_, 1, rank1);
        }
    }
    if (program.use_cuda_graph && !experts->graph_capturable()) {
        throw std::logic_error("Mistral 5 expert backend cannot run inside a CUDA Graph");
    }
    binding_.emplace(
        execution::RankExperts{experts.get(), banks_, prompt_.base_chunk > 0 ? &prompt_ : nullptr});
    if (ranks == 2) {
        peer_binding_.emplace(execution::RankExperts{peer_experts.get(), peer_banks_});
    }
}

const execution::RankExperts* M5RoutedExpertRuntime::rank(int rank) const noexcept {
    const auto& binding = rank == 0 ? binding_ : peer_binding_;
    return binding ? &*binding : nullptr;
}

void M5RoutedExpertRuntime::open_window(std::optional<execution::ExpertWindow>& window,
                                        const ProgramImpl& program,
                                        execution::M5Window kind) const {
    const bool two = program.peer != nullptr;
    window.emplace(std::array<const execution::RankExperts*, 2>{rank(0), rank(1)},
                   std::array<cudaStream_t, 2>{program.device.stream,
                                               two ? program.peer->device.stream : nullptr},
                   std::array<int, 2>{program.device.device, two ? program.peer->device.device : 0},
                   kind);
}

ninfer::ExpertCacheRuntimeStats M5RoutedExpertRuntime::stats() const noexcept {
    ninfer::ExpertCacheRuntimeStats out;
    const auto count = [](std::int64_t value) noexcept {
        return value > 0 ? static_cast<std::uint64_t>(value) : 0U;
    };
    const auto* offload = dynamic_cast<const execution::M5OffloadExperts*>(experts.get());
    if (offload == nullptr) { return out; }
    const expert_cache::CacheCounters& cache      = offload->counters();
    const execution::M5OffloadSplitCounters split = offload->split_counters();
    out.present                                   = true;
    out.windows                                   = count(cache.windows);
    out.routes                                    = count(cache.accesses);
    out.device_hits                               = count(cache.device_hits);
    out.missing                                   = count(cache.missing);
    out.inserts                                   = count(cache.inserts);
    out.fills                                     = count(cache.fills_issued);
    out.fill_bytes                                = count(cache.fill_bytes);
    out.shrink_evicted                            = count(cache.shrink_evicted);
    out.decode_routes                             = count(split.accesses);
    out.decode_device_hits                        = count(split.device_hits);
    out.decode_gpu_experts                        = count(split.gpu_experts);
    out.decode_cpu_experts                        = count(split.cpu_experts);
    out.base_slots      = static_cast<std::uint32_t>(std::max(0, offload->base_slots()));
    out.elastic_columns = static_cast<std::uint32_t>(std::max(0, offload->elastic_columns()));
    out.active_columns  = static_cast<std::uint32_t>(std::max(0, offload->active_columns()));
    return out;
}

} // namespace ninfer::models::mistral5::detail
