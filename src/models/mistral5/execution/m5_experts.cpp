#include "models/mistral5/execution/m5_experts.h"
#include "models/mistral5/m5_layer_profile.h"
#include <sstream>
#include <fstream>

#include "core/arena.h"
#include "core/device.h"
#include "core/device_scope.h"
#include "core/settled_copy.h"
#include "ninfer/ops/moe_relu2.h"
#include "ninfer/ops/moe_relu2_stream.h"
#include "ops/host_moe/host_moe_mailbox.h"
#include "ops/host_relu2/host_relu2_service.h"
#include "ops/moe_relu2/neuron_major_rows.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <span>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <thread>
#include <cinttypes>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::mistral5::execution {
namespace {

constexpr std::int32_t kExperts = 512;
constexpr std::int32_t kTopK    = ops::kMoeM5Nano.top_k;
constexpr std::int32_t kHidden  = ops::kMoeM5Nano.hidden;
constexpr std::int32_t kInter   = ops::kMoeM5Nano.intermediate;
// Routing-log room of a later (MTP) layer beyond one call of the widest kind: a prompt window logs
// its chunk's call (<= prompt_tokens columns) and then one column per draft (<= 5); a decode window
// its alignment call ((K+1) x B columns, or a lookup window's) and the AR drafts ((K-1) x B <= 8).
constexpr std::int32_t kExtraLayerLogTokens = kM5WindowMaxTokens + ops::kMoeSlotsMaxTokens;
// Calls of a later (MTP) layer per window: one chunk or alignment call and up to 5 drafts (with
// margin; the expert trace keeps one record per call).
constexpr std::int64_t kExtraLayerCalls = 8;
// Columns of a call the CPU can take at least: every decode round, and the prompt chunks below the
// streaming threshold.
constexpr std::int32_t kHostColumns = 1024;
// Blocks of the miss split's copy: the GPU's share waits for it alone, so it takes the link whole.
constexpr std::int32_t kPickCopyBlocks = 16;

ops::Relu2SlotsLayer slots_layer(const Tensor& table) {
    return ops::Relu2SlotsLayer{.geometry = ops::kMoeM5Nano, .slot_table = table};
}

void require_operands(const Tensor& x, const Tensor& ids, const Tensor& weights,
                      const Tensor& partial) {
    const std::int32_t T = x.ne[1];
    if (x.dtype != DType::BF16 || x.ne[0] != kHidden || ids.dtype != DType::I32 ||
        ids.ne[0] != kTopK || ids.ne[1] != T || weights.dtype != DType::FP32 ||
        weights.ne[0] != kTopK || weights.ne[1] != T || partial.dtype != DType::FP32 ||
        partial.ne[0] != kHidden || partial.ne[1] != T || T <= 0) {
        throw std::invalid_argument("Mistral 5 routed experts: operands must be x [768,T], "
                                    "ids/weights [10,T] and an FP32 [768,T] partial");
    }
}

// The host executor reads the bank in place: per layer the up matrix [512*4096, 768] by rows and
// each expert's down matrix [768, 4096] by neurons, each expert a contiguous block of every plane
// (the bank's plane strides must equal the expert plane sizes).
ops::host::HostRelu2Layer host_layer(const M5ExpertBank& bank) {
    const ops::Relu2SlotPool& b = bank.bank;
    if (b.up_codes.stride != ops::kMoeM5Nano.up_code_bytes() ||
        b.up_scales.stride != ops::kMoeM5Nano.up_scale_bytes() ||
        b.down_codes.stride != ops::kMoeM5Nano.down_code_bytes() ||
        b.down_scales.stride != ops::kMoeM5Nano.down_scale_bytes() || b.slots != kExperts) {
        throw std::invalid_argument("Mistral 5 expert bank is not a contiguous stacked bank");
    }
    if (b.down_layout != ops::Relu2DownLayout::NeuronMajor) {
        throw std::invalid_argument("Mistral 5 offload experts: the host banks must hold W2 "
                                    "neuron-major");
    }
    ops::host::HostRelu2Layer layer;
    layer.up_codes           = static_cast<const std::uint8_t*>(b.up_codes.base);
    layer.up_scales          = static_cast<const std::uint8_t*>(b.up_scales.base);
    layer.down_codes         = static_cast<const std::uint8_t*>(b.down_codes.base);
    layer.down_scales        = static_cast<const std::uint8_t*>(b.down_scales.base);
    layer.up_codes_stride    = b.up_codes.stride;
    layer.up_scales_stride   = b.up_scales.stride;
    layer.down_codes_stride  = b.down_codes.stride;
    layer.down_scales_stride = b.down_scales.stride;
    layer.experts            = kExperts;
    return layer;
}

// ExpertLayout::fill_copy: the four planes of each expert, from its bank into its slot.
void fill_slots(void* const* dst, const void* const* src, std::int32_t experts, std::int32_t blocks,
                cudaStream_t stream) {
    static_assert(expert_cache::ExpertCache::kFillChunkExperts <= ops::kRelu2CopyMaxExperts);
    std::array<ops::Relu2ExpertCopy, expert_cache::ExpertCache::kFillChunkExperts> copies;
    for (std::int32_t i = 0; i < experts; ++i) {
        auto& copy = copies.at(static_cast<std::size_t>(i));
        std::copy_n(src + 4 * i, 4, copy.bank.begin());
        std::copy_n(dst + 4 * i, 4, copy.slot.begin());
    }
    ops::moe_relu2_expert_copy({copies.data(), static_cast<std::size_t>(experts)}, blocks, stream);
}

const char* window_name(M5Window kind) { return kind == M5Window::Decode ? "decode" : "prompt"; }

void add(M5OffloadWindowStats& sum, const M5OffloadWindowStats& w) {
    sum.tokens += w.tokens;
    sum.layers += w.layers;
    sum.accesses += w.accesses;
    sum.device_hits += w.device_hits;
    sum.policy_hits += w.policy_hits;
    sum.missing += w.missing;
    sum.inserts += w.inserts;
    sum.fills_issued += w.fills_issued;
    sum.fill_bytes += w.fill_bytes;
    sum.fills_pending += w.fills_pending;
    sum.publish_waits += w.publish_waits;
    sum.publish_wait_us += w.publish_wait_us;
    sum.wall_us += w.wall_us;
    sum.observe_us += w.observe_us;
    sum.cpu_us += w.cpu_us;
    sum.cpu_experts += w.cpu_experts;
    sum.gpu_resident_us += w.gpu_resident_us;
    sum.gpu_wait_us += w.gpu_wait_us;
    sum.doorbell_us += w.doorbell_us;
    sum.bell_after_flag_us += w.bell_after_flag_us;
    sum.streamed_experts += w.streamed_experts;
    sum.streamed_bytes += w.streamed_bytes;
    sum.streamed_layers += w.streamed_layers;
    sum.gpu_read_experts += w.gpu_read_experts;
    sum.gpu_read_routes += w.gpu_read_routes;
    sum.host_experts += w.host_experts;
}

void write_stats(std::FILE* f, const M5OffloadWindowStats& w, double n) {
    std::fprintf(f,
                 "\"tokens\":%.3f,\"layers\":%.3f,\"accesses\":%.3f,\"device_hits\":%.3f,"
                 "\"policy_hits\":%.3f,\"missing\":%.3f,\"inserts\":%.3f,\"fills_issued\":%.3f,"
                 "\"fill_bytes\":%.1f,\"fills_pending\":%.3f,\"wall_us\":%.2f,\"observe_us\":%.2f,"
                 "\"cpu_us\":%.2f,\"cpu_experts\":%.3f,\"gpu_resident_us\":%.2f,"
                 "\"gpu_wait_us\":%.2f,\"doorbell_us\":%.2f,\"bell_after_flag_us\":%.2f",
                 w.tokens / n, w.layers / n, static_cast<double>(w.accesses) / n,
                 static_cast<double>(w.device_hits) / n, static_cast<double>(w.policy_hits) / n,
                 static_cast<double>(w.missing) / n, static_cast<double>(w.inserts) / n,
                 static_cast<double>(w.fills_issued) / n, static_cast<double>(w.fill_bytes) / n,
                 static_cast<double>(w.fills_pending) / n, w.wall_us / n, w.observe_us / n,
                 w.cpu_us / n, static_cast<double>(w.cpu_experts) / n, w.gpu_resident_us / n,
                 w.gpu_wait_us / n, w.doorbell_us / n, w.bell_after_flag_us / n);
    std::fprintf(f, ",\"gpu_read_experts\":%.3f,\"gpu_read_routes\":%.3f,\"host_experts\":%.3f",
                 static_cast<double>(w.gpu_read_experts) / n,
                 static_cast<double>(w.gpu_read_routes) / n,
                 static_cast<double>(w.host_experts) / n);
    std::fprintf(f, ",\"streamed_experts\":%.3f,\"streamed_bytes\":%.1f,\"streamed_layers\":%.3f",
                 static_cast<double>(w.streamed_experts) / n,
                 static_cast<double>(w.streamed_bytes) / n,
                 static_cast<double>(w.streamed_layers) / n);
    std::fprintf(f, ",\"publish_waits\":%.3f,\"publish_wait_us\":%.2f",
                 static_cast<double>(w.publish_waits) / n, w.publish_wait_us / n);
}

} // namespace

namespace {
// Arena allocations round up to this (core/arena.h kArenaAlign is 256).
constexpr std::size_t kAllocSlack = 256;

std::size_t partial_bytes(const ops::Relu2ExpertGeometry& g, std::int32_t columns) {
    return static_cast<std::size_t>(g.hidden) * static_cast<std::size_t>(columns) * sizeof(float) +
           kAllocSlack;
}
} // namespace

std::size_t M5RoutedExperts::workspace_bytes(const ops::Relu2ExpertGeometry& g,
                                             std::int32_t tokens) {
    const std::int32_t T = std::clamp<std::int32_t>(tokens, 1, ops::kMoeSlotsMaxTokens);
    const std::size_t slots =
        2 * (ops::moe_slots_relu2_workspace_bytes(g, T) + kAllocSlack) + partial_bytes(g, T);
    // Wider calls may run grouped (M5OffloadExperts::stream_call, M5ResidentExperts), a streamed
    // call in copy groups with one more FP32 partial.
    const std::size_t grouped = tokens > ops::kMoeSlotsMaxTokens
                                    ? ops::moe_grouped_relu2_workspace_bytes(g, tokens) +
                                          kAllocSlack + partial_bytes(g, tokens)
                                    : 0;
    return std::max(slots, grouped);
}

std::size_t M5RoutedExperts::routed_workspace_bytes(const ops::Relu2ExpertGeometry& g,
                                                    std::int32_t tokens) {
    if (tokens > ops::kMoeSlotsMaxTokens) { return 0; }
    const std::int32_t T = std::max<std::int32_t>(tokens, 1);
    return ops::moe_slots_relu2_workspace_bytes(g, T) + kAllocSlack + partial_bytes(g, T);
}

// ---- miss split options ------------------------------------------------------------------------

ops::host::HostMoeSplit host_miss_split(const MissSplitOptions& split) noexcept {
    using Mode = ops::host::HostMoeSplit::Mode;
    ops::host::HostMoeSplit h;
    h.mode               = split.mode == MissSplitMode::Auto ? Mode::Cost : Mode::Off;
    h.min_misses         = static_cast<std::int32_t>(split.min_misses);
    h.max_reads          = static_cast<std::int32_t>(split.max_reads);
    h.host_fixed_us      = split.costs.cpu_fixed_us;
    h.host_expert_us     = split.costs.cpu_expert_us;
    h.host_column_us     = split.costs.cpu_column_us;
    h.host_read_slowdown = split.costs.cpu_read_slowdown;
    h.device_fixed_us    = split.costs.gpu_fixed_us;
    h.device_expert_us   = split.costs.gpu_expert_us;
    h.device_column_us   = split.costs.gpu_column_us;
    return h;
}

namespace {

// The GPU expert kernel's time per route in the host share's bound (8192 tokens at tp 2: 11.7 ms
// per layer for ~41 000 routes on each GPU).
constexpr float kM5StreamDeviceRouteUs = 0.28F;

bool engine_default_costs(const RoutedExpertOptions& experts) noexcept {
    const RoutedExpertOptions defaults;
    return experts.stream_cpu_expert_us == defaults.stream_cpu_expert_us &&
           experts.stream_cpu_token_us == defaults.stream_cpu_token_us &&
           experts.stream_link_us == defaults.stream_link_us;
}

} // namespace

M5OffloadOptions::M5OffloadOptions(const RoutedExpertOptions& experts)
    : cpu_threads(static_cast<std::int32_t>(experts.cpu_threads)), cpus(experts.cpus),
      insert_cap(static_cast<std::int32_t>(experts.insert_cap)),
      admit_threshold(experts.admit_threshold), half_life_tokens(experts.half_life_tokens),
      evict_tau_windows(experts.evict_tau_windows), split(host_miss_split(experts.miss_split)),
      split_calibrate(experts.miss_split.mode == MissSplitMode::Auto &&
                      experts.miss_split.calibrate),
      stream_min_tokens(static_cast<std::int32_t>(experts.stream_min_tokens)),
      stream_ring_slots(static_cast<std::int32_t>(experts.stream_ring_slots)),
      stream_cpu_tail(experts.stream_cpu_tail && !engine_default_costs(experts)),
      stream_cpu_expert_us(experts.stream_cpu_expert_us),
      stream_cpu_token_us(experts.stream_cpu_token_us), stream_link_us(experts.stream_link_us),
      stream_device_route_us(kM5StreamDeviceRouteUs),
      prompt_pass_chunks(static_cast<std::int32_t>(experts.prompt_pass_chunks)),
      warm_start(experts.warm_start) {}

bool staged_miss_split(const RoutedExpertOptions& experts) noexcept {
    return experts.miss_split.mode != MissSplitMode::Off;
}

// ---- M5MappedExperts ------------------------------------------------------------------------

void M5MappedExperts::run(std::int32_t, const M5ExpertBank& bank, const Tensor& x,
                          const Tensor& ids, const Tensor& weights, Tensor& partial,
                          WorkspaceArena& work, cudaStream_t stream) {
    require_operands(x, ids, weights, partial);
    const ops::Relu2SlotsLayer layer = slots_layer(table_);
    const std::int32_t T             = x.ne[1];
    // The expert Op's scratch is a sub-arena: its output (in `work`) must not overlap it.
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(workspace_bytes(ops::kMoeM5Nano, T)));
    if (T > ops::kMoeSlotsMaxTokens) {
        ops::moe_grouped_relu2(x, ids, weights, layer, bank.bank, partial, scratch, stream);
        return;
    }
    ops::moe_slots_relu2(x, ids, weights, layer, bank.bank, ops::MoeSlotsOutput::Store, partial,
                         scratch, stream);
}

// ---- banks ------------------------------------------------------------------------------------

namespace {

// Codes, scales and rows of one whole mxfp4 bank view (a complete resident parent).
struct BankPlanes {
    const WeightParent* parent = nullptr;
    const std::byte* codes     = nullptr;
    const std::byte* scales    = nullptr;
};

BankPlanes bank_planes(const WeightView& view, std::uint64_t rows, std::uint64_t columns,
                       const char* label) {
    const WeightRegion region  = contiguous_weight_region(view);
    const WeightParent& parent = *region.parent;
    const WeightGeometry& g    = parent.geometry;
    if (g.format != QType::MXFP4_E2M1_G32_UE8M0 || g.layout != QuantLayout::BlockScaleK32 ||
        view.shape.size() != 2 || view.shape[0] != rows || view.shape[1] != columns ||
        region.begin != 0 || g.shape != view.shape || parent.data == nullptr) {
        throw std::invalid_argument(std::string("Mistral 5 expert bank: ") + label +
                                    " must be a whole resident mxfp4 bank [" +
                                    std::to_string(rows) + ", " + std::to_string(columns) + "]");
    }
    return {&parent, parent.data, parent.data + g.scale_offset};
}

} // namespace

M5ExpertBank m5_expert_bank(const WeightView& up, const WeightView& down,
                            ops::Relu2DownLayout down_layout) {
    const auto& g      = ops::kMoeM5Nano;
    const auto experts = static_cast<std::uint64_t>(g.experts);
    const BankPlanes u = bank_planes(up, experts * g.intermediate, g.hidden, "up");
    const BankPlanes d = bank_planes(down, experts * g.hidden, g.intermediate, "down");
    M5ExpertBank bank;
    bank.bank.up_codes    = {u.codes, g.up_code_bytes()};
    bank.bank.up_scales   = {u.scales, g.up_scale_bytes()};
    bank.bank.down_codes  = {d.codes, g.down_code_bytes()};
    bank.bank.down_scales = {d.scales, g.down_scale_bytes()};
    bank.bank.slots       = g.experts;
    bank.bank.down_layout = down_layout;
    return bank;
}

// ---- M5ResidentExperts ----------------------------------------------------------------------

namespace {

// A wide call whose partial is final when its kernels are done (every expert in a slot, no later
// addend). In column groups when the forward wants them (M5ColumnGroups), each reported as soon as
// its last piece is enqueued: its exchange overlaps the later pieces. Groups are whole pieces of
// moe_grouped_relu2, so the bits are one call's.
void run_grouped(const Tensor& x, const Tensor& ids, const Tensor& weights,
                 const ops::Relu2SlotsLayer& view, const ops::Relu2SlotPool& pool, Tensor& partial,
                 WorkspaceArena& scratch, cudaStream_t stream) {
    const std::int32_t T   = x.ne[1];
    M5ColumnGroups* groups = m5_column_groups;
    const std::int32_t G   = groups != nullptr ? groups->group_columns : 0;
    if (G <= 0 || T <= G || groups->done != 0) {
        ops::moe_grouped_relu2(x, ids, weights, view, pool, partial, scratch, stream);
        return;
    }
    ops::moe_grouped_relu2(x, ids, weights, view, pool, partial, scratch, stream,
                           [&](std::int32_t begin, std::int32_t n) {
                               const std::int32_t end = begin + n;
                               if (end < T && end % G == 0) {
                                   groups->ready(groups->done, end - groups->done);
                                   groups->done = end;
                               }
                           });
}

std::array<std::int64_t, 4> plane_bytes(const ops::Relu2ExpertGeometry& g) {
    return {g.up_code_bytes(), g.up_scale_bytes(), g.down_code_bytes(), g.down_scale_bytes()};
}

} // namespace

std::int32_t M5ResidentExperts::slots_per_layer(const ops::Relu2ExpertGeometry& geometry,
                                                std::int32_t ranks) {
    if (ranks < 1) { throw std::invalid_argument("Mistral 5 resident experts: ranks < 1"); }
    return (geometry.experts + ranks - 1) / ranks;
}

std::array<std::int64_t, 4>
M5ResidentExperts::pool_plane_bytes(const ops::Relu2ExpertGeometry& geometry, std::int32_t layers,
                                    std::int32_t ranks) {
    const std::int64_t slots = static_cast<std::int64_t>(layers) * slots_per_layer(geometry, ranks);
    std::array<std::int64_t, 4> out = plane_bytes(geometry);
    for (auto& bytes : out) { bytes *= slots; }
    return out;
}

M5ResidentExperts::M5ResidentExperts(const ops::Relu2ExpertGeometry& geometry,
                                     std::span<const M5ExpertBank> banks, DeviceMemory memory,
                                     std::int32_t rank, std::int32_t ranks, cudaStream_t stream)
    : geometry_(geometry), memory_(memory), layers_(static_cast<std::int32_t>(banks.size())),
      slots_(slots_per_layer(geometry, ranks)) {
    if (geometry != ops::kMoeM5Nano) {
        throw std::invalid_argument("Mistral 5 resident experts: geometry must be kMoeM5Nano");
    }
    if (rank < 0 || rank >= ranks || layers_ < 1 || memory_.table.dtype != DType::I32 ||
        memory_.table.numel() != geometry.experts ||
        std::any_of(
            memory_.pool.begin(), memory_.pool.end(),
            [](const std::byte* p) { return p == nullptr; })) {
        throw std::invalid_argument("Mistral 5 resident experts: device memory is missing");
    }
    const std::array<std::int64_t, 4> bytes = plane_bytes(geometry);
    const std::int32_t E                    = geometry.experts;
    // This rank's experts e = rank, rank + ranks, ...: one strided copy per plane and layer.
    const auto held = static_cast<std::size_t>((E - rank + ranks - 1) / ranks);
    for (std::int32_t l = 0; l < layers_; ++l) {
        const ops::Relu2SlotPool& b = banks[static_cast<std::size_t>(l)].bank;
        const std::array<const ops::MoeSlotPlane*, 4> source{&b.up_codes, &b.up_scales,
                                                             &b.down_codes, &b.down_scales};
        if (b.slots != E || b.down_layout != ops::Relu2DownLayout::NeuronMajor) {
            throw std::invalid_argument("Mistral 5 resident experts: layer " + std::to_string(l) +
                                        " is not a neuron-major bank of " + std::to_string(E) +
                                        " experts");
        }
        for (std::size_t q = 0; q < 4; ++q) {
            const auto width = static_cast<std::size_t>(bytes[q]);
            if (source[q]->stride != bytes[q]) {
                throw std::invalid_argument("Mistral 5 resident experts: layer " +
                                            std::to_string(l) + " bank is not expert-contiguous");
            }
            std::byte* destination = memory_.pool[q] + static_cast<std::size_t>(l) *
                                                           static_cast<std::size_t>(slots_) * width;
            const auto* from = static_cast<const std::byte*>(source[q]->base) +
                               static_cast<std::size_t>(rank) * width;
            CUDA_CHECK(cudaMemcpy2DAsync(destination, width, from,
                                         static_cast<std::size_t>(ranks) * width, width, held,
                                         cudaMemcpyDefault, stream));
        }
    }
    std::vector<std::int32_t> table(static_cast<std::size_t>(E));
    for (std::int32_t e = 0; e < E; ++e) {
        table[static_cast<std::size_t>(e)] = e % ranks == rank ? e / ranks : -1;
    }
    CUDA_CHECK(cudaMemcpyAsync(memory_.table.data, table.data(), memory_.table.bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void M5ResidentExperts::run(std::int32_t layer, const M5ExpertBank&, const Tensor& x,
                            const Tensor& ids, const Tensor& weights, Tensor& partial,
                            WorkspaceArena& work, cudaStream_t stream) {
    const ops::Relu2ExpertGeometry& g = geometry_;
    const std::int32_t T              = x.ne[1];
    if (x.dtype != DType::BF16 || x.ne[0] != g.hidden || ids.ne[0] != g.top_k || ids.ne[1] != T ||
        weights.ne[0] != g.top_k || weights.ne[1] != T || partial.dtype != DType::FP32 ||
        partial.ne[0] != g.hidden || partial.ne[1] != T || T <= 0) {
        throw std::invalid_argument("Mistral 5 resident experts: operands must be x [H,T], "
                                    "ids/weights [K,T] and an FP32 [H,T] partial");
    }
    if (layer < 0 || layer >= layers_) {
        throw std::out_of_range("Mistral 5 resident experts: layer out of range");
    }
    const std::array<std::int64_t, 4> bytes = plane_bytes(g);
    const auto first                        = static_cast<std::int64_t>(layer) * slots_;
    const ops::Relu2SlotPool pool{
        .up_codes    = {memory_.pool[0] + first * bytes[0], bytes[0]},
        .up_scales   = {memory_.pool[1] + first * bytes[1], bytes[1]},
        .down_codes  = {memory_.pool[2] + first * bytes[2], bytes[2]},
        .down_scales = {memory_.pool[3] + first * bytes[3], bytes[3]},
        .slots       = slots_,
    };
    const ops::Relu2SlotsLayer view{.geometry = g, .slot_table = memory_.table};
    auto scope = work.scope();
    if (T < kM5ResidentGroupedColumns) {
        WorkspaceArena scratch(work.alloc_bytes(
            ops::moe_slots_relu2_workspace_bytes(g, std::min(T, ops::kMoeSlotsMaxTokens))));
        for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
            const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
            Tensor out               = partial.slice(1, begin, count);
            ops::moe_slots_relu2(x.slice(1, begin, count), ids.slice(1, begin, count),
                                 weights.slice(1, begin, count), view, pool,
                                 ops::MoeSlotsOutput::Store, out, scratch, stream);
        }
        return;
    }
    WorkspaceArena scratch(work.alloc_bytes(ops::moe_grouped_relu2_workspace_bytes(g, T)));
    run_grouped(x, ids, weights, view, pool, partial, scratch, stream);
}

// ---- M5OffloadExperts -----------------------------------------------------------------------

namespace {

std::array<std::int64_t, 4> planar_strides() {
    return {ops::kMoeM5Nano.up_code_bytes(), ops::kMoeM5Nano.up_scale_bytes(),
            ops::kMoeM5Nano.down_code_bytes(), ops::kMoeM5Nano.down_scale_bytes()};
}

ops::Relu2SlotPool slot_pool(const std::array<std::byte*, 4>& base,
                             const std::array<std::int64_t, 4>& stride, std::int32_t slots) {
    return ops::Relu2SlotPool{
        .up_codes    = {base[0], stride[0]},
        .up_scales   = {base[1], stride[1]},
        .down_codes  = {base[2], stride[2]},
        .down_scales = {base[3], stride[3]},
        .slots       = slots,
    };
}

} // namespace

std::array<std::int64_t, 4> M5OffloadExperts::pool_plane_bytes(std::int32_t layers,
                                                               std::int32_t slots_per_layer) {
    const std::int64_t slots = static_cast<std::int64_t>(layers) * slots_per_layer;
    return {slots * ops::kMoeM5Nano.up_code_bytes(), slots * ops::kMoeM5Nano.up_scale_bytes(),
            slots * ops::kMoeM5Nano.down_code_bytes(), slots * ops::kMoeM5Nano.down_scale_bytes()};
}

std::array<std::int64_t, 4> M5OffloadExperts::slot_plane_offsets() noexcept {
    const auto p = planar_strides();
    return {0, p[0], p[0] + p[1], p[0] + p[1] + p[2]};
}

std::array<std::int64_t, 4> M5OffloadExperts::pool_strides() noexcept {
    return {kSlotBytes, kSlotBytes, kSlotBytes, kSlotBytes};
}

std::int64_t M5OffloadExperts::region_slot_bytes(std::int32_t plane) {
    if (plane < 0 || plane >= 4) {
        throw std::out_of_range("Mistral 5 offload experts: plane out of range");
    }
    return plane == 0 ? kSlotBytes : 0;
}

std::int64_t M5OffloadExperts::elastic_column_bytes(std::int32_t plane) const {
    return static_cast<std::int64_t>(layers_) * region_slot_bytes(plane);
}

void M5OffloadExperts::set_active_columns(std::int32_t columns) {
    if (open_) {
        throw std::logic_error("Mistral 5 offload experts: elastic resize inside a window");
    }
    // The ring's columns that stay backed: those past the cache's.
    std::int32_t ring = 0;
    if (ring_columns_ > 0) {
        ring = ring_columns(options_.stream_ring_slots, layers_,
                            columns - std::min(cache_->active_columns(), columns));
    }
    ring_columns_ = ring;
    cache_->set_active_columns(columns - ring, window_streams(streams_[0]));
}

std::int64_t M5OffloadExperts::slot_bytes(std::int32_t layers) {
    return static_cast<std::int64_t>(layers) * kSlotBytes;
}

M5OffloadExperts::M5OffloadExperts(std::span<const M5ExpertBank> banks,
                                   const M5OffloadOptions& options, DeviceMemory memory, int device,
                                   cudaStream_t stream, const Peer* peer)
    : layers_(static_cast<std::int32_t>(banks.size())), partitions_(peer != nullptr ? 2 : 1),
      streams_{stream, peer != nullptr ? peer->stream : nullptr},
      peer_stream_(peer != nullptr ? peer->stream : nullptr),
      text_layers_(options.text_layers > 0 ? options.text_layers
                                           : static_cast<std::int32_t>(banks.size())),
      options_(options), memory_(memory) {
    if (text_layers_ > layers_) {
        throw std::invalid_argument("Mistral 5 offload experts: more Text layers than banks");
    }
    extra_offset_.assign(static_cast<std::size_t>(layers_ - text_layers_), 0);
    if (layers_ <= 0 || options_.slots_per_layer < 1 || options_.slots_per_layer > kExperts ||
        options_.elastic_columns < 0 ||
        options_.slots_per_layer + options_.elastic_columns > kExperts ||
        options_.device_layers < 0 || options_.device_layers > text_layers_ ||
        options_.cpu_threads < 1 || options_.insert_cap < 0 || options_.admit_threshold < 0.0 ||
        !(options_.half_life_tokens > 0.0) || !(options_.evict_tau_windows >= 0.0) ||
        options_.prompt_tokens < 1 || options_.stream_min_tokens < 0 ||
        options_.stream_ring_slots < kExperts) {
        throw std::invalid_argument("Mistral 5 offload experts: invalid options");
    }
    layer_base_ = layer_slot_profile(layers_, text_layers_, options_.slots_per_layer,
                                     options_.elastic_columns, partitions_, options_.device_layers);
    layer_offset_.assign(static_cast<std::size_t>(layers_) + 1, 0);
    for (std::int32_t l = 0; l < layers_; ++l) {
        layer_offset_[static_cast<std::size_t>(l) + 1] =
            layer_offset_[static_cast<std::size_t>(l)] + layer_base_[static_cast<std::size_t>(l)];
    }
    pool_slots_ = layers_ * (options_.slots_per_layer + options_.elastic_columns);
    {
        using Mode        = ops::host::HostMoeSplit::Mode;
        const auto& sp    = options_.split;
        const auto finite = [](float v) { return std::isfinite(v) && v >= 0.0F; };
        if ((sp.mode != Mode::Off && sp.mode != Mode::Cost) || sp.max_reads < 0 ||
            sp.max_reads > ops::host::HostMoeSplit::kMaxReads || sp.min_misses < 0 ||
            !(sp.host_read_slowdown >= 1.0F) || !finite(sp.host_fixed_us) ||
            !finite(sp.host_expert_us) || !finite(sp.host_column_us) ||
            !finite(sp.device_fixed_us) || !finite(sp.device_expert_us) ||
            !finite(sp.device_column_us)) {
            throw std::invalid_argument("Mistral 5 offload experts: invalid miss split");
        }
    }
    if (memory_.table == nullptr || memory_.reads == nullptr ||
        (options_.stream_min_tokens > 0 && memory_.stream_tables == nullptr) ||
        std::any_of(memory_.pool.begin(), memory_.pool.end(),
                    [](const std::byte* p) { return p == nullptr; })) {
        throw std::invalid_argument("Mistral 5 offload experts: device memory is missing");
    }
    if (peer != nullptr && (memory_.mirror == nullptr || peer->table == nullptr ||
                            peer->stream == nullptr || peer->device == device ||
                            std::any_of(peer->pool.begin(), peer->pool.end(),
                                        [](const std::byte* p) { return p == nullptr; }))) {
        throw std::invalid_argument("Mistral 5 offload experts: rank 1 memory is missing");
    }
    // Pinned fallback: banks beyond the page-locked limit live in pageable host memory. Only
    // the CPU and the expert cache (through pinned staging) read them; every path that has a
    // kernel read a bank in place or copies a whole layer is kept off them.
    pageable_.assign(static_cast<std::size_t>(layers_), 0);
    for (std::int32_t l = options_.device_layers; l < layers_; ++l) {
        const ops::Relu2SlotPool& b = banks[static_cast<std::size_t>(l)].bank;
        const std::array<const void*, 4> bases{b.up_codes.base, b.up_scales.base, b.down_codes.base,
                                               b.down_scales.base};
        for (const void* base : bases) {
            if (!expert_cache::pinned_host_memory(base)) {
                pageable_[static_cast<std::size_t>(l)] = 1;
            }
        }
        if (pageable_[static_cast<std::size_t>(l)] != 0) { ++pageable_layers_; }
    }
    if (pageable_layers_ > 0) {
        if (splitting()) { options_.split.mode = ops::host::HostMoeSplit::Mode::Off; }
    }
    if (splitting() && (memory_.stage_table == nullptr || memory_.picks == nullptr ||
                        std::any_of(memory_.staging.begin(), memory_.staging.end(),
                                    [](const std::byte* p) { return p == nullptr; }))) {
        throw std::invalid_argument(
            "Mistral 5 offload experts: the miss split needs scratch slots");
    }
    device_ids_[0] = device;
    // The device layers' banks are read by load_device_layers() alone.
    banks_.assign(banks.begin(), banks.end());
    std::fill_n(banks_.begin(), options_.device_layers, M5ExpertBank{});
    split_on_peer_ = peer != nullptr && splitting();
    if (split_on_peer_ && (peer->mirror == nullptr || peer->reads == nullptr ||
                           peer->stage_table == nullptr || peer->picks == nullptr ||
                           std::any_of(peer->staging.begin(), peer->staging.end(),
                                       [](const std::byte* p) { return p == nullptr; }))) {
        throw std::invalid_argument(
            "Mistral 5 offload experts: rank 1 miss-split memory is missing");
    }
    if (peer != nullptr) {
        peer_          = *peer;
        peer_pool_     = peer->pool;
        device_ids_[1] = peer->device;
    }
    (void)ops::host::host_relu2_isa(); // throws when the CPU runs neither ISA of the executor
    std::vector<ops::host::HostRelu2Layer> host_layers;
    host_layers.reserve(banks.size());
    for (std::int32_t l = 0; l < layers_; ++l) {
        host_layers.push_back(on_device(l) ? ops::host::HostRelu2Layer{}
                                           : host_layer(banks_[static_cast<std::size_t>(l)]));
    }

    expert_cache::PolicyConfig policy;
    policy.layers  = layers_;
    policy.experts = kExperts;
    // Partition p (GPU p) holds the experts e % partitions == p in its own slots_per_layer slots.
    policy.partitions      = partitions_;
    policy.slots_per_layer = options_.slots_per_layer * partitions_;
    // Every GPU holds the same base slots per layer (layer_slot_profile).
    for (const std::int32_t base : layer_base_) {
        policy.layer_slots.push_back(base * partitions_);
    }
    policy.admission                = options_.admit_threshold > 0.0;
    policy.admit_threshold          = options_.admit_threshold;
    policy.half_life_tokens         = options_.half_life_tokens;
    policy.evict_tau_windows        = options_.evict_tau_windows;
    policy.recency_weighted_prompts = true;
    // The cap is per GPU (each fills over its own link).
    policy.insert_cap      = options_.insert_cap * partitions_;
    policy.rule            = expert_cache::Rule::kEngine;
    policy.elastic_columns = options_.elastic_columns;

    expert_cache::ExpertLayout layout;
    {
        layout.planes      = 4;
        layout.plane_bytes = {ops::kMoeM5Nano.up_code_bytes(), ops::kMoeM5Nano.up_scale_bytes(),
                              ops::kMoeM5Nano.down_code_bytes(),
                              ops::kMoeM5Nano.down_scale_bytes()};
        layout.bank_stride = layout.plane_bytes;
        const auto strides = pool_strides();
        std::copy(strides.begin(), strides.end(), layout.pool_stride.begin());
        // The banks hold W2 by neurons, the slots by rows. Five blocks have 30 KiB of the bank in
        // flight, what fills an x8 link and no more: the small reads that share it, the exchanges
        // and the host partials, wait behind little else.
        layout.fill_copy     = fill_slots;
        layout.fill_blocks   = 5;
        layout.device_layers = options_.device_layers;
        layout.bank_base.reserve(static_cast<std::size_t>(layers_) * 4);
        for (const M5ExpertBank& bank : banks_) {
            for (const ops::MoeSlotPlane* plane : {&bank.bank.up_codes, &bank.bank.up_scales,
                                                   &bank.bank.down_codes, &bank.bank.down_scales}) {
                layout.bank_base.push_back(static_cast<const std::byte*>(plane->base));
            }
        }
    }
    if (options_.warm_start) {
        prompt_rank_.assign(static_cast<std::size_t>(layers_) * kExperts, kExperts);
    }
    std::array<expert_cache::GpuBinding, 2> bindings;
    bindings[0].device = device;
    for (std::size_t q = 0; q < 4; ++q) { bindings[0].pool_base[q] = memory_.pool[q]; }
    bindings[0].table  = memory_.table;
    bindings[0].mirror = peer != nullptr ? memory_.mirror : nullptr;
    if (peer != nullptr) {
        bindings[1].device = peer->device;
        for (std::size_t q = 0; q < 4; ++q) { bindings[1].pool_base[q] = peer->pool[q]; }
        bindings[1].table = peer->table;
        if (split_on_peer_) { bindings[1].mirror = peer->mirror; }
    }
    cache_ = std::make_unique<expert_cache::ExpertCache>(
        policy, std::move(layout),
        std::span<const expert_cache::GpuBinding>(bindings.data(),
                                                  static_cast<std::size_t>(partitions_)));
    if (!options_.snapshot_load.empty()) {
        // Residency snapshots, one block per request (see M5OffloadOptions).
        std::ifstream in(options_.snapshot_load);
        if (!in) {
            throw std::invalid_argument("NINFER_QWEN4_EXPERT_SNAPSHOT: cannot read " +
                                        options_.snapshot_load);
        }
        for (std::string line; std::getline(in, line);) {
            std::istringstream row(line);
            std::string first;
            if (!(row >> first)) { continue; }
            if (first == "snap" || snapshot_blocks_.empty()) {
                snapshot_blocks_.emplace_back(static_cast<std::size_t>(layers_));
                if (first == "snap") { continue; }
            }
            const std::int32_t layer = std::stoi(first);
            if (layer < 0 || layer >= layers_) {
                throw std::invalid_argument("NINFER_QWEN4_EXPERT_SNAPSHOT: layer out of range");
            }
            auto& list = snapshot_blocks_.back()[static_cast<std::size_t>(layer)];
            for (std::int32_t e = 0; row >> e;) { list.push_back(e); }
        }
        if (snapshot_blocks_.empty()) {
            throw std::invalid_argument("NINFER_QWEN4_EXPERT_SNAPSHOT: empty file");
        }
        cache_->initialize(snapshot_blocks_.front());
        std::int64_t listed = 0;
        for (const auto& l : snapshot_blocks_.front()) {
            listed += static_cast<std::int64_t>(l.size());
        }
    } else {
        cache_->initialize({});
    }
    if (!options_.snapshot_save.empty()) {
        if (std::FILE* f = std::fopen(options_.snapshot_save.c_str(), "w")) { std::fclose(f); }
    }
    cache_->set_frozen(options_.freeze_all);
    load_device_layers(banks);
    // The tables were reset outside the compute streams.
    CUDA_CHECK(cudaDeviceSynchronize());
    if (peer != nullptr) {
        const ScopedCurrentDevice rank1(peer->device);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // The validation aid decides the residency by the prompt windows.
    if (options_.freeze_after_prompt) { options_.keep_decode_residency = false; }
    served_at_begin_.assign(static_cast<std::size_t>(layers_), 0);
    pending_counts_.assign(static_cast<std::size_t>(layers_),
                           std::vector<std::int32_t>(kExperts, 0));
    pending_tokens_.assign(static_cast<std::size_t>(layers_), 0);
    // Prefill streaming: the ring is the slots of the last Text layers' cache rows (whole layers,
    // so lending empties them in the policy); at least half the Text layers keep their residents.
    // At tp 2 each GPU streams its partition (e % 2) into its own ring over its own link.
    // The borrowed prompt workspace takes the layers just below the ring.
    if (options_.stream_min_tokens > 0) {
        // At tp 2 a GPU streams only its partition (<= 256 experts a layer), so its ring
        // needs half the slots: fewer lent layers keep their residents during the prompt.
        lend_count_ =
            ring_layers(options_.stream_ring_slots, layer_base_, text_layers_, partitions_);
        lend_first_ = text_layers_ - lend_count_;
        // The ring may take elastic columns instead (ring_columns): one GPU, every bank page-locked
        // (a pageable layer among the many the workspace then takes would run on the CPU).
        column_ring_ =
            partitions_ == 1 && pageable_layers_ == 0 &&
            ring_columns(options_.stream_ring_slots, layers_, options_.elastic_columns) > 0;
        if (options_.base_chunk > 0) {
            pass_widths_[0] = planned_pass_widths(false);
            if (column_ring_) { pass_widths_[1] = planned_pass_widths(true); }
        }
        const auto any_pageable = [&](std::int32_t first, std::int32_t end) {
            for (std::int32_t l = std::max(first, 0); l < end; ++l) {
                if (pageable_[static_cast<std::size_t>(l)] != 0) { return true; }
            }
            return false;
        };
        // Pinned fallback: the ring may be lent mid-window (open_stream), when the device
        // tables of its layers still name their slots: a ring layer must stream, so it must be
        // page-locked. The prompt workspace is lent at begin_window only, before the tables are
        // published: a pageable workspace layer then has no resident and runs all its routed
        // experts on the CPU during the chunk (correct, slower), its slots serving as workspace.
        const bool ring_pageable = any_pageable(lend_first_, text_layers_);
        if (lend_count_ > text_layers_ / 2 || lend_first_ < options_.device_layers) {
            // No ring, no streaming.
        } else if (ring_pageable) {
            // Turning streaming off here would also drop the lent workspace the Program's prompt
            // arena was planned with: refuse instead (the pin order keeps the top layers pinned
            // models/mistral5/m5_layer_profile.h).
            throw std::invalid_argument("Mistral 5 offload experts: the streaming ring layers " +
                                        std::to_string(lend_first_) + ".." +
                                        std::to_string(text_layers_ - 1) +
                                        " have pageable expert banks; raise --host-pinned-max-gib");
        } else if (peer != nullptr && peer->stream_tables == nullptr) {
            throw std::invalid_argument(
                "Mistral 5 offload experts: rank 1 streaming tables are missing");
        } else {
            const auto make_stream = [&](int rank) {
                M5ExpertStream::Config sc;
                sc.device  = rank == 0 ? device : peer->device;
                sc.layers  = text_layers_;
                sc.experts = kExperts;
                sc.banks.reserve(static_cast<std::size_t>(text_layers_));
                for (std::int32_t l = 0; l < text_layers_; ++l) {
                    sc.banks.push_back(banks_[static_cast<std::size_t>(l)].bank);
                }
                sc.pool =
                    slot_pool(rank == 0 ? memory_.pool : peer->pool, pool_strides(),
                              layers_ * (options_.slots_per_layer + options_.elastic_columns));
                sc.tables      = rank == 0 ? memory_.stream_tables : peer->stream_tables;
                sc.partitions  = partitions_;
                sc.partition   = rank;
                sc.copy_blocks = options_.stream_copy_blocks;
                sc.groups      = options_.stream_copy_groups;
                if (pageable_layers_ > 0) {
                    sc.streamable.resize(static_cast<std::size_t>(text_layers_));
                    for (std::int32_t l = 0; l < text_layers_; ++l) {
                        sc.streamable[static_cast<std::size_t>(l)] =
                            pageable_[static_cast<std::size_t>(l)] != 0 ? 0 : 1;
                    }
                }
                return std::make_unique<M5ExpertStream>(std::move(sc));
            };
            stream_ = make_stream(0);
            if (peer != nullptr) { peer_stream_obj_ = make_stream(1); }
            // One per cache layer: the ring in elastic columns saves the later layers' too.
            lent_profile_.assign(static_cast<std::size_t>(layers_), {});
        }
        if (stream_ == nullptr) {
            column_ring_ = false;
            pass_widths_ = {};
        }
    }
    // The mailbox, now that the prompt's chunks are chosen. Its routing log holds a whole pass of
    // them. Its operands go to the CPU with a call that does not stream: a whole chunk only where
    // some Text layer's calls never stream or leave the host a share.
    const std::int32_t pass = std::max(widest_pass(pass_widths_[0]), widest_pass(pass_widths_[1]));
    const std::int32_t wide = std::max(pass_widths_[0][0], pass_widths_[1][0]);
    const std::int32_t chunk =
        wide > 0 ? std::max(wide, options_.base_chunk) : options_.prompt_tokens;
    log_tokens_ = std::max({chunk, pass, kM5WindowMaxTokens}) +
                  (text_layers_ < layers_ ? kExtraLayerLogTokens : 0);
    const bool streamed = stream_ != nullptr && pageable_layers_ == 0 && !options_.stream_cpu_tail;
    const std::int32_t host_columns =
        streamed ? std::min(chunk, std::max(options_.stream_min_tokens, kHostColumns)) : chunk;

    const bool tracing = !options_.trace_path.empty();
    ops::host::HostMoeMailboxConfig config;
    config.device       = device;
    config.layers       = layers_;
    config.first_layer  = options_.device_layers;
    config.max_tokens   = std::max(host_columns, kM5WindowMaxTokens);
    config.top_k        = kTopK;
    config.hidden       = kHidden;
    config.intermediate = kInter;
    config.cpus =
        options_.cpus.empty() ? ops::host::spread_cpus(options_.cpu_threads) : options_.cpus;
    config.cpus_explicit    = !options_.cpus.empty();
    config.route_log_tokens = log_tokens_;
    config.gpu_stamps       = tracing;
    config.kernel_wait      = true;
    // One record per publish: the Text layers once per window, every later (MTP) layer once per
    // call (a prompt chunk and its drafts, or an alignment and the AR drafts of a round).
    config.trace_capacity =
        tracing ? static_cast<std::int64_t>(text_layers_) +
                      static_cast<std::int64_t>(layers_ - text_layers_) * kExtraLayerCalls
                : 0;
    mailbox_ = std::make_unique<ops::host::HostMoeMailbox>(
        std::move(config), ops::host::host_relu2_service(std::move(host_layers)));
    CUDA_CHECK(cudaEventCreateWithFlags(&enqueued_, cudaEventDisableTiming));
    CUDA_CHECK(cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&join_, cudaEventDisableTiming));
    if (peer != nullptr) { // tp 2: the hyper-connection block's wait prefetch (set_wait_prefetch)
        const ScopedCurrentDevice scope(device); // rank 0's, as the compute stream it forks from
        CUDA_CHECK(cudaStreamCreateWithFlags(&prefetch_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_fork_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&prefetch_join_, cudaEventDisableTiming));
    }
    if (!options_.routing_path.empty()) {
        routing_ = std::fopen(options_.routing_path.c_str(), "wb");
        if (routing_ == nullptr) {
            throw std::runtime_error("Mistral 5 routing dump: cannot write " +
                                     options_.routing_path);
        }
    }
    if (tracing) {
        trace_ = std::fopen(options_.trace_path.c_str(), "w");
        if (trace_ == nullptr) {
            throw std::runtime_error("Mistral 5 expert trace: cannot write " + options_.trace_path);
        }
        clock_offset_ = mailbox_->calibrate_clock(stream);
        std::fprintf(
            trace_,
            "{\"config\":{\"layers\":%d,\"slots_per_layer\":%d,\"cpu_threads\":%d,"
            "\"insert_cap\":%d,\"admit_threshold\":%g,\"half_life_tokens\":%g,"
            "\"evict_tau_windows\":%g,"
            "\"prompt_tokens\":%d,\"slot_pool_bytes\":%" PRId64 ","
            "\"warm_start\":%d,\"prompt_keep\":%d,\"stream_min_tokens\":%d,\"split\":{\"mode\":%d,"
            "\"staged\":%d,\"min_misses\":%d,\"max_reads\":%d,"
            "\"host_us\":[%g,%g,%g,%g],\"device_us\":[%g,%g,%g]}}}\n",
            layers_, options_.slots_per_layer, options_.cpu_threads, options_.insert_cap,
            options_.admit_threshold, options_.half_life_tokens, options_.evict_tau_windows,
            options_.prompt_tokens, slot_bytes(layers_) * options_.slots_per_layer,
            options_.warm_start ? 1 : 0, options_.keep_decode_residency ? 1 : 0,
            options_.stream_min_tokens, static_cast<int>(options_.split.mode), splitting() ? 1 : 0,
            options_.split.min_misses, options_.split.max_reads, options_.split.host_fixed_us,
            options_.split.host_expert_us, options_.split.host_column_us,
            options_.split.host_read_slowdown, options_.split.device_fixed_us,
            options_.split.device_expert_us, options_.split.device_column_us);
        std::fflush(trace_);
    }
    if (options_.split_calibrate) { setup_split_calibration(); }
}

namespace {

// The startup copy of a device layer's W2 planes, by rows in the bank (mapped from the artifact),
// by neurons in the slots: a few threads read and turn kAtOnce experts at a time into page-locked
// staging.
class StoredDownCopy {
public:
    // The experts first, first + step, ... of `bank` into consecutive slots, `stride` bytes apart
    // in both planes. Waits for `stream`, on the current device.
    void run(const ops::Relu2SlotPool& bank, std::int32_t first, std::int32_t step,
             std::byte* codes, std::byte* scales, std::size_t stride, cudaStream_t stream) {
        using namespace ops::neuron_major;
        if (!staging_) {
            staging_.emplace(static_cast<std::size_t>(kAtOnce * (kCodeBytes + kScaleBytes)));
        }
        auto* const held_codes       = static_cast<std::byte*>(staging_->data());
        std::byte* const held_scales = held_codes + kAtOnce * kCodeBytes;
        const auto* const code_rows  = static_cast<const std::byte*>(bank.down_codes.base);
        const auto* const scale_rows = static_cast<const std::byte*>(bank.down_scales.base);
        const std::int32_t count     = kExperts / step;
        for (std::int32_t begin = 0; begin < count; begin += kAtOnce) {
            const std::int32_t n = std::min(kAtOnce, count - begin);
            std::atomic<std::int32_t> next{0};
            const auto turn = [&] {
                for (std::int32_t i = next++; i < n; i = next++) {
                    const std::int64_t e = first + std::int64_t{begin + i} * step;
                    codes_from_rows(code_rows + e * bank.down_codes.stride,
                                    held_codes + i * kCodeBytes);
                    scales_from_rows(scale_rows + e * bank.down_scales.stride,
                                     held_scales + i * kScaleBytes);
                }
            };
            {
                std::vector<std::jthread> workers;
                for (unsigned t = 1; t < threads_; ++t) { workers.emplace_back(turn); }
                turn();
            }
            const auto rows = static_cast<std::size_t>(n);
            const auto at   = static_cast<std::size_t>(begin) * stride;
            CUDA_CHECK(cudaMemcpy2DAsync(codes + at, stride, held_codes, kCodeBytes, kCodeBytes,
                                         rows, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpy2DAsync(scales + at, stride, held_scales, kScaleBytes, kScaleBytes,
                                         rows, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream)); // the staging is written again
        }
    }

private:
    static constexpr std::int32_t kAtOnce = 64;
    std::optional<PinnedHostBuffer> staging_;
    unsigned threads_ = std::clamp(std::thread::hardware_concurrency() / 2, 1U, 8U);
};

} // namespace

void M5OffloadExperts::load_device_layers(std::span<const M5ExpertBank> banks) {
    const std::array<std::int64_t, 4> bytes   = planar_strides();
    const std::array<std::int64_t, 4> offsets = slot_plane_offsets();
    StoredDownCopy down;
    // Layer by layer, each to every GPU: a bank mapped from the artifact is read from the page
    // cache once, whatever the RAM holds of the next ones.
    for (std::int32_t l = 0; l < options_.device_layers; ++l) {
        const ops::Relu2SlotPool& b = banks[static_cast<std::size_t>(l)].bank;
        const std::array<const ops::MoeSlotPlane*, 4> source{&b.up_codes, &b.up_scales,
                                                             &b.down_codes, &b.down_scales};
        if (b.slots != kExperts || b.down_layout != ops::Relu2DownLayout::RowMajor) {
            throw std::invalid_argument("Mistral 5 offload experts: device layer " +
                                        std::to_string(l) + " is not a bank of " +
                                        std::to_string(kExperts) + " experts by rows");
        }
        for (std::int32_t p = 0; p < partitions_; ++p) {
            const auto pi = static_cast<std::size_t>(p);
            const ScopedCurrentDevice on(device_ids_[pi]);
            std::byte* const pool = (p == 0 ? memory_.pool : peer_pool_)[0];
            // The GPU's experts e = p, p + partitions, ... in the layer's base slots in order
            // (ExpertLayout::device_layers): one strided copy per up plane, then W2.
            for (std::size_t q = 0; q < 4; ++q) {
                const auto width = static_cast<std::size_t>(bytes[q]);
                if (source[q]->base == nullptr || source[q]->stride != bytes[q]) {
                    throw std::invalid_argument("Mistral 5 offload experts: device layer " +
                                                std::to_string(l) +
                                                " bank is not expert-contiguous");
                }
                if (q >= 2) { continue; }
                CUDA_CHECK(
                    cudaMemcpy2DAsync(pool + base_offset(l) * kSlotBytes + offsets[q],
                                      static_cast<std::size_t>(kSlotBytes),
                                      static_cast<const std::byte*>(source[q]->base) + pi * width,
                                      static_cast<std::size_t>(partitions_) * width, width,
                                      static_cast<std::size_t>(kExperts / partitions_),
                                      cudaMemcpyHostToDevice, streams_[pi]));
            }
            std::byte* const slots = pool + base_offset(l) * kSlotBytes;
            down.run(b, p, partitions_, slots + offsets[2], slots + offsets[3],
                     static_cast<std::size_t>(kSlotBytes), streams_[pi]);
        }
    }
    for (std::int32_t p = 0; p < partitions_; ++p) {
        const auto pi = static_cast<std::size_t>(p);
        const ScopedCurrentDevice on(device_ids_[pi]);
        CUDA_CHECK(cudaStreamSynchronize(streams_[pi]));
    }
}

// ---- --miss-split calibrate ---------------------------------------------------------------------

// The GPU share's cost per expert = the staged copy measured on this machine + the expert kernel
// on the copied slots at decode widths, which does not depend on the link: 140 us per staged
// expert on the RTX 5070 Ti (PCIe 5.0 x8) minus the copy measured there (102.7 us, 26.9 GB/s).
constexpr float kShareComputeUs = 37.0F;

void M5OffloadExperts::setup_split_calibration() {
    if (options_.split.mode != ops::host::HostMoeSplit::Mode::Cost) { return; }
    // The share runs on rank 1 at tp 2 (its own link), else on this GPU. Every bank the host holds
    // is page-locked whenever the split is on, so the first one stands for all.
    const int rank                        = split_on_peer_ ? 1 : 0;
    std::int32_t* picks                   = rank == 1 ? peer_.picks : memory_.picks;
    const std::array<std::byte*, 4> stage = rank == 1 ? peer_.staging : memory_.staging;
    const ops::Relu2SlotPool& b = banks_.at(static_cast<std::size_t>(options_.device_layers)).bank;
    const ops::Relu2SlotPool scratch = slot_pool(stage, planar_strides(), kMissSplitSlots);
    {
        const ScopedCurrentDevice on(device_ids_[static_cast<std::size_t>(rank)]);
        cudaStream_t s = nullptr;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        std::array<std::int32_t, kMissSplitSlots + 1> host_picks{};
        for (std::int32_t k = 0; k < kMissSplitSlots; ++k) { host_picks[k] = (k * 37) % kExperts; }
        const auto time_copy = [&](std::int32_t n) {
            host_picks[kMissSplitSlots] = n;
            copy_to_device(picks, host_picks.data(), sizeof host_picks);
            float best = std::numeric_limits<float>::max();
            for (int rep = 0; rep < 14; ++rep) {
                CUDA_CHECK(cudaEventRecord(e0, s));
                ops::moe_relu2_pick_copy(picks, picks + kMissSplitSlots, b, scratch,
                                         kPickCopyBlocks, s);
                CUDA_CHECK(cudaEventRecord(e1, s));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0F;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                if (rep >= 4) { best = std::min(best, 1e3F * ms); }
            }
            return best;
        };
        const float t16      = time_copy(kMissSplitSlots);
        const float t4       = time_copy(4);
        share_copy_us_       = std::max((t16 - t4) / static_cast<float>(kMissSplitSlots - 4), 0.0F);
        share_copy_fixed_us_ = std::max(t4 - 4.0F * share_copy_us_, 0.0F);
        host_picks[kMissSplitSlots] = 0;
        copy_to_device(picks, host_picks.data(), sizeof host_picks);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaStreamDestroy(s));
    }
    // Until the CPU is measured the publishes read a rule with no GPU share (max_reads 0).
    ops::host::HostMoeSplit measuring = options_.split;
    measuring.max_reads               = 0;
    for (int r = 0; r < (split_on_peer_ ? 2 : 1); ++r) {
        const ScopedCurrentDevice on(device_ids_[static_cast<std::size_t>(r)]);
        CUDA_CHECK(cudaMalloc(&split_live_[static_cast<std::size_t>(r)], sizeof measuring));
        copy_to_device(split_live_[static_cast<std::size_t>(r)], &measuring, sizeof measuring);
    }
    mailbox_->collect_cost_samples(kSplitCalibrationCalls);
}

void M5OffloadExperts::finish_split_calibration(cudaStream_t stream) {
    const std::vector<ops::host::HostMoeCostSample> samples = mailbox_->cost_samples();
    if (static_cast<std::int64_t>(samples.size()) < kSplitCalibrationCalls) { return; }
    mailbox_->collect_cost_samples(0);
    split_calibrated_ = true;
    const ops::host::HostMoeCostFit fit =
        ops::host::fit_host_costs(samples, options_.split.host_column_us);
    ops::host::HostMoeSplit rule = options_.split;
    if (fit.samples > 0 && fit.expert_us > 0.0F) {
        rule.host_fixed_us  = fit.fixed_us;
        rule.host_expert_us = fit.expert_us;
        rule.host_column_us = fit.column_us;
    }
    rule.device_expert_us = share_copy_us_ + kShareComputeUs;
    rule.device_fixed_us  = std::max(options_.split.device_fixed_us, share_copy_fixed_us_);
    split_measured_       = rule;
    // Stream order on both ranks: this window's publish (rank 0) and share selection (rank 1) read
    // the same rule, so the two sides never disagree on which experts the GPU takes.
    for (int r = 0; r < (split_on_peer_ ? 2 : 1); ++r) {
        const ScopedCurrentDevice on(device_ids_[static_cast<std::size_t>(r)]);
        CUDA_CHECK(cudaMemcpyAsync(split_live_[static_cast<std::size_t>(r)], &split_measured_,
                                   sizeof split_measured_, cudaMemcpyHostToDevice,
                                   r == 0 ? stream : peer_stream_));
        CUDA_CHECK(cudaStreamSynchronize(r == 0 ? stream : peer_stream_));
    }
    options_.split = rule; // the exit line and the trace report the rule in use
}

M5OffloadSplitCounters M5OffloadExperts::split_counters() const noexcept { return split_totals_; }

bool M5OffloadExperts::early_reclaim_waits() const noexcept {
    // Deterministic publication waits for the refill: while it overlaps the chunk, the residency
    // the next windows see depends on how fast its copies run, and the text after a 200k-token
    // prompt changes between runs.
    return cache_->publish_lag() > 0;
}

void M5OffloadExperts::snapshot_save_block() {
    cache_->flush(); // the residency the policy decided, landed
    std::FILE* f = std::fopen(options_.snapshot_save.c_str(), "a");
    if (f == nullptr) {
        throw std::runtime_error("NINFER_QWEN4_EXPERT_SNAPSHOT_SAVE: cannot open " +
                                 options_.snapshot_save);
    }
    std::fprintf(f, "snap %" PRId64 "\n", snapshot_saved_++);
    for (std::int32_t layer = 0; layer < layers_; ++layer) {
        std::fprintf(f, "%d", layer);
        for (const std::int32_t e : cache_->resident_experts(layer)) { std::fprintf(f, " %d", e); }
        std::fprintf(f, "\n");
    }
    std::fclose(f);
}

M5OffloadExperts::~M5OffloadExperts() {
    for (std::size_t r = 0; r < split_live_.size(); ++r) {
        if (split_live_[r] == nullptr) { continue; }
        const ScopedCurrentDevice on(device_ids_[r]);
        (void)cudaFree(split_live_[r]);
    }
    if (trace_ != nullptr) {
        if (decode_windows_ > 0) {
            std::fprintf(trace_, "{\"summary\":\"decode\",\"windows\":%" PRId64 ",",
                         decode_windows_);
            write_stats(trace_, decode_sum_, static_cast<double>(decode_windows_));
            const auto& c = cache_->counters();
            std::fprintf(trace_,
                         ",\"cache\":{\"windows\":%" PRId64 ",\"accesses\":%" PRId64
                         ",\"device_hits\":%" PRId64 ",\"policy_hits\":%" PRId64
                         ",\"fills_issued\":%" PRId64 ",\"fills_dropped\":%" PRId64 "}}\n",
                         c.windows, c.accesses, c.device_hits, c.policy_hits, c.fills_issued,
                         c.fills_dropped);
            std::fprintf(trace_, "{\"summary\":\"columns\",\"layer_windows\":[");
            for (std::size_t i = 0; i < column_layers_.size(); ++i) {
                std::fprintf(trace_, "%s%" PRId64, i ? "," : "", column_layers_[i]);
            }
            std::fprintf(trace_, "],\"distinct\":[");
            for (std::size_t i = 0; i < column_distinct_.size(); ++i) {
                std::fprintf(trace_, "%s%" PRId64, i ? "," : "", column_distinct_[i]);
            }
            std::fprintf(trace_, "],\"missing\":[");
            for (std::size_t i = 0; i < column_missing_.size(); ++i) {
                std::fprintf(trace_, "%s%" PRId64, i ? "," : "", column_missing_[i]);
            }
            std::fprintf(trace_, "]}\n");
        }
        std::fclose(trace_);
    }
    if (routing_ != nullptr) { std::fclose(routing_); }
    close_stream();
    stream_.reset();
    mailbox_.reset();
    if (side_ != nullptr) { (void)cudaStreamSynchronize(side_); }
    if (prefetch_stream_ != nullptr) { (void)cudaStreamSynchronize(prefetch_stream_); }
    for (cudaEvent_t e : {enqueued_, fork_, join_, prefetch_fork_, prefetch_join_}) {
        if (e != nullptr) { (void)cudaEventDestroy(e); }
    }
    if (side_ != nullptr) { (void)cudaStreamDestroy(side_); }
    if (prefetch_stream_ != nullptr) { (void)cudaStreamDestroy(prefetch_stream_); }
}

Tensor M5OffloadExperts::layer_table(std::int32_t layer) const {
    return Tensor(memory_.table + static_cast<std::size_t>(layer) * kExperts, DType::I32,
                  {kExperts});
}

const std::int32_t* M5OffloadExperts::residency_table(std::int32_t layer) const {
    if (partitions_ == 1) { return static_cast<const std::int32_t*>(layer_table(layer).data); }
    return memory_.mirror + static_cast<std::size_t>(layer) * kExperts;
}

std::span<const cudaStream_t> M5OffloadExperts::window_streams(cudaStream_t stream) {
    streams_[0] = stream;
    return std::span<const cudaStream_t>(streams_.data(), static_cast<std::size_t>(partitions_));
}

void M5OffloadExperts::fork_device_reads(std::int32_t layer, const M5ExpertBank& bank,
                                         const Tensor& x, const Tensor& weights, const Tensor& out,
                                         WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    const Tensor table(memory_.stage_table, DType::I32, {kExperts});
    const ops::Relu2SlotsLayer view = slots_layer(table);
    const Tensor reads(memory_.reads, DType::I32, {kTopK, T});
    WorkspaceArena scratch(
        work.alloc_bytes(ops::moe_slots_relu2_workspace_bytes(ops::kMoeM5Nano, T)));
    Tensor partial = out;
    CUDA_CHECK(cudaEventRecord(fork_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side_, fork_, 0));
    // Every byte of the picked experts crosses the link once, into VRAM scratch slots; the expert
    // kernel then reads them there (scratch table: picked id -> slot, else -1).
    const ops::Relu2SlotPool pool = slot_pool(memory_.staging, planar_strides(), kMissSplitSlots);
    ops::moe_relu2_pick_copy(memory_.picks, memory_.picks + kMissSplitSlots, bank.bank, pool,
                             kPickCopyBlocks, side_);
    ops::moe_slots_relu2(x, reads, weights, view, pool, ops::MoeSlotsOutput::Store, partial,
                         scratch, side_);
    CUDA_CHECK(cudaEventRecord(join_, side_));
}

void M5OffloadExperts::routed(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                              const Tensor& ids, const Tensor& weights, WorkspaceArena& work,
                              cudaStream_t stream) {
    if (layer < 0 || layer >= layers_) {
        throw std::invalid_argument("Mistral 5 offload experts: layer out of range");
    }
    const std::int32_t T = x.ne[1];
    published_layer_     = -1;
    side_partial_        = Tensor{};
    // A Text forward begins: the later layers' routing logs restart (the offsets are fixed when a
    // round is captured, so they must follow the forward, not the window).
    if (layer == 0) { std::fill(extra_offset_.begin(), extra_offset_.end(), 0); }
    if (on_device(layer)) { return; } // the host computes none of its experts
    if (T > kM5WindowMaxTokens || streams_call(layer, T)) { return; } // run() publishes
    // At tp 2 the publish reads rank 0's residency mirror of both GPUs.
    const std::int32_t* row = residency_table(layer);
    if (T > ops::kMoeSlotsMaxTokens) {
        // A lookup window: no miss split.
        mailbox_->publish_table(stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                                static_cast<const std::int32_t*>(ids.data),
                                static_cast<const float*>(weights.data), row, kExperts,
                                log_offset(layer, T));
        published_layer_ = layer;
        return;
    }
    // The doorbell rings before the shared expert, so the host starts while the GPU works.
    mailbox_->publish_table(
        stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
        static_cast<const std::int32_t*>(ids.data), static_cast<const float*>(weights.data), row,
        kExperts, log_offset(layer, T), options_.split,
        ops::host::HostMoeDeviceShare{.reads       = memory_.reads,
                                      .picks       = splitting() ? memory_.picks : nullptr,
                                      .stage_table = splitting() ? memory_.stage_table : nullptr,
                                      .live        = split_live_[0]});
    published_layer_ = layer;
    if (splitting() && !split_on_peer_) {
        side_partial_ = work.alloc(DType::FP32, {kHidden, T});
        fork_device_reads(layer, bank, x, weights, side_partial_, work, stream);
    }
}

static unsigned long long m5_capture_id(cudaStream_t stream);

void M5OffloadExperts::run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                           const Tensor& ids, const Tensor& weights, Tensor& partial,
                           WorkspaceArena& work, cudaStream_t stream) {
    require_operands(x, ids, weights, partial);
    if (layer < 0 || layer >= layers_) {
        throw std::invalid_argument("Mistral 5 offload experts: layer out of range");
    }
    const std::int32_t T = x.ne[1];

    // set_wait_prefetch() covers this call alone, whichever path it takes.
    struct ClearOnExit {
        std::vector<ops::PeerL2Range>& v;

        ~ClearOnExit() { v.clear(); }
    } clear_wait_prefetch{wait_prefetch_};

    if (streams_call(layer, T)) {
        stream_call(0, layer, bank, x, ids, weights, partial, work, stream);
        return;
    }
    const Tensor table              = layer_table(layer);
    const ops::Relu2SlotsLayer view = slots_layer(table);
    const ops::Relu2SlotPool pool =
        slot_pool(memory_.pool, pool_strides(),
                  layers_ * (options_.slots_per_layer + options_.elastic_columns));
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(ops::moe_slots_relu2_workspace_bytes(
        ops::kMoeM5Nano, std::min<std::int32_t>(T, ops::kMoeSlotsMaxTokens))));
    const bool on_host = !on_device(layer); // the CPU computes the experts the slots miss
    if (on_host && T <= ops::kMoeSlotsMaxTokens) {
        if (published_layer_ != layer) {
            throw std::logic_error(
                "Mistral 5 offload experts: run() without routed() of the layer");
        }
        published_layer_ = -1;
        ops::moe_slots_relu2(x, ids, weights, view, pool, ops::MoeSlotsOutput::Store, partial,
                             scratch, stream);
        mailbox_->stamp(stream, layer, ops::host::kStampDevice);
        const float* side = nullptr;
        if (side_partial_.data != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, join_, 0));
            side          = static_cast<const float*>(side_partial_.data);
            side_partial_ = Tensor{};
        }
        mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data), side);
        return;
    }
    // Wider calls (lookup windows, prefill chunks): one handshake for the whole call (the host
    // reads each missing expert once for all its columns), the resident experts in calls of <= 8
    // columns.
    if (on_host && published_layer_ != layer) {
        mailbox_->publish_table(stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                                static_cast<const std::int32_t*>(ids.data),
                                static_cast<const float*>(weights.data), residency_table(layer),
                                kExperts, log_offset(layer, T));
    }
    published_layer_ = -1;
    for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
        const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
        Tensor out               = partial.slice(1, begin, count);
        ops::moe_slots_relu2(x.slice(1, begin, count), ids.slice(1, begin, count),
                             weights.slice(1, begin, count), view, pool, ops::MoeSlotsOutput::Store,
                             out, scratch, stream);
    }
    if (on_host) { mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data)); }
}

// A wide prefill call of a Text layer: every routed expert on the GPU, the non-resident ones
// streamed into the lent ring (M5ExpertStream); the routing goes to the policy's log only.
bool M5OffloadExperts::streams_call(std::int32_t layer, std::int32_t columns) const noexcept {
    return stream_ != nullptr && open_ && kind_ == M5Window::Prompt &&
           columns > ops::kMoeSlotsMaxTokens && columns >= options_.stream_min_tokens &&
           layer < text_layers_ && pageable_[static_cast<std::size_t>(layer)] == 0;
}

void M5OffloadExperts::open_stream() {
    // The first streamed call of the window: lend the ring when the prompt has not lent it yet
    // (mid-window: no kernel of this window reads the lent layers through the cache table, every
    // Text layer of a chunk takes this path), then open each GPU's stream window.
    // With the ring in elastic columns (placed by begin_window) nothing is lent for it.
    std::int32_t ring_first = static_cast<std::int32_t>(base_offset(lend_first_));
    std::int32_t ring_slots =
        static_cast<std::int32_t>(base_offset(text_layers_) - base_offset(lend_first_));
    if (ring_columns_ > 0) {
        // Column-major after every layer's base slots (ExpertCachePolicy::pool_slot).
        ring_first =
            static_cast<std::int32_t>(base_offset(layers_)) + cache_->active_columns() * layers_;
        ring_slots = ring_columns_ * layers_;
    } else if (!cache_->lending()) {
        save_lent_residency(lend_first_, lend_count_);
        (void)cache_->lend_layers(lend_first_, lend_count_, /*keep_elastic=*/true);
        lent_for_column_ring_ = false;
    } else if (lent_for_column_ring_) {
        throw std::logic_error("Mistral 5 offload experts: the lent layers hold a workspace where "
                               "the ring goes (prepare_prompt before begin_window)");
    }
    // The copies into the ring wait for every fill issued before the lend (begin_window may have
    // lent the layers already, for this chunk or an earlier one of the prompt).
    std::array<cudaEvent_t, 2> wait{};
    const auto events = cache_->lend_events();
    for (std::size_t p = 0; p < events.size(); ++p) { wait[p] = events[p]; }
    stream_->begin_window(wait[0], ring_first, ring_slots);
    if (peer_stream_obj_) { peer_stream_obj_->begin_window(wait[1], ring_first, ring_slots); }
    streaming_ = true;
}

void M5OffloadExperts::run_peer_streamed(std::int32_t layer, const M5ExpertBank& bank,
                                         const Tensor& x, const Tensor& ids, const Tensor& weights,
                                         Tensor& partial, WorkspaceArena& work,
                                         cudaStream_t stream) {
    if (!peer_stream_obj_) {
        throw std::logic_error("Mistral 5 offload experts: rank 1 does not stream");
    }
    stream_call(1, layer, bank, x, ids, weights, partial, work, stream);
}

void M5OffloadExperts::stream_call(int rank, std::int32_t layer, const M5ExpertBank& bank,
                                   const Tensor& x, const Tensor& ids, const Tensor& weights,
                                   Tensor& partial, WorkspaceArena& work, cudaStream_t stream) {
    if (!open_ || kind_ != M5Window::Prompt) {
        throw std::logic_error(
            "Mistral 5 offload experts: a streamed call needs an open prompt window");
    }
    const std::int32_t T = x.ne[1];
    if (!streaming_) { open_stream(); }
    M5ExpertStream& s = rank == 0 ? *stream_ : *peer_stream_obj_;
    LayerCalls& calls =
        pass_calls_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer)];
    const bool last_call = calls.calls + 1 >= pass_chunks_;
    const ops::Relu2SlotPool pool =
        slot_pool(rank == 0 ? memory_.pool : peer_pool_, pool_strides(),
                  layers_ * (options_.slots_per_layer + options_.elastic_columns));
    if (on_device(layer)) {
        // Every expert in its slot: nothing to plan, to copy or to log.
        ++calls.calls;
        calls.columns += T;
        auto scope = work.scope();
        WorkspaceArena scratch(
            work.alloc_bytes(ops::moe_grouped_relu2_workspace_bytes(ops::kMoeM5Nano, T)));
        const Tensor table((rank == 0 ? memory_.table : peer_.table) +
                               static_cast<std::size_t>(layer) * kExperts,
                           DType::I32, {kExperts});
        run_grouped(x, ids, weights, slots_layer(table), pool, partial, scratch, stream);
        if (last_call) { stream_ahead(rank, layer, T, stream); }
        return;
    }
    // The plan from the call's routing (every GPU plans the same routing, so the host share is
    // the same on both at tp 2), then the copies of its routed non-resident experts. A lent layer
    // holds no residents (its table may still name the slots the ring or the workspace took).
    const std::int32_t* resident = cache_->lent(layer)
                                       ? nullptr
                                       : (rank == 0 ? memory_.table : peer_.table) +
                                             static_cast<std::size_t>(layer) * kExperts;
    const ops::Relu2StreamCost cost{
        .host_expert  = static_cast<float>(options_.stream_cpu_expert_us),
        .host_token   = static_cast<float>(options_.stream_cpu_token_us),
        .link         = static_cast<float>(options_.stream_link_us),
        .device_route = static_cast<float>(options_.stream_device_route_us),
    };
    const bool host_share   = options_.stream_cpu_tail;
    const bool host_experts = host_share && rank == 0; // this rank's partial takes the host's
    // The later chunks of a pass read the experts the first one's plan put in the ring, unless that
    // plan followed the first chunk's routing (the first streamed layer): then each plans its own.
    if (calls.calls == 0 || !s.holds_partition(layer)) {
        s.plan(layer, ids, resident, host_share ? &cost : nullptr, host_experts, stream);
    }
    const std::int32_t log_at = pass_chunks_ > 1 ? calls.columns : log_offset(layer, T);
    ++calls.calls;
    calls.columns += T;
    if (rank == 0) {
        if (host_experts) {
            // The host computes the share of both GPUs' partitions while the experts copy; its
            // partial joins this rank's, so the all-reduce sums device and host experts.
            mailbox_->publish_table(stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const std::int32_t*>(ids.data),
                                    static_cast<const float*>(weights.data), s.host_table(layer),
                                    kExperts, log_at);
        } else {
            // The routing still reaches the cache policy (the prompt warms the decode cache).
            mailbox_->log_routes(stream, layer, T, static_cast<const std::int32_t*>(ids.data),
                                 log_at);
        }
    }
    auto scope = work.scope();
    // One expert kernel per copy group, each as soon as its group has landed (the next group
    // copies meanwhile); the later groups' partials are added to the first's.
    const std::int32_t copy_groups = s.config().groups;
    Tensor part;
    if (copy_groups > 1) { part = work.alloc(DType::FP32, {kHidden, T}); }
    WorkspaceArena scratch(
        work.alloc_bytes(ops::moe_grouped_relu2_workspace_bytes(ops::kMoeM5Nano, T)));
    for (std::int32_t g = 1; g < copy_groups; ++g) {
        s.acquire(layer, g - 1, stream);
        const Tensor table(const_cast<std::int32_t*>(s.table(layer, g - 1)), DType::I32,
                           {kExperts});
        ops::moe_grouped_relu2(x, ids, weights, slots_layer(table), pool, g == 1 ? partial : part,
                               scratch, stream);
        if (g > 1) { ops::moe_relu2_stream_merge(partial, part, stream); }
    }
    const std::int32_t last = copy_groups - 1;
    s.acquire(layer, last, stream);
    const Tensor table(const_cast<std::int32_t*>(s.table(layer, last)), DType::I32, {kExperts});
    const ops::Relu2SlotsLayer view = slots_layer(table);
    if (last == 0 && !host_experts) {
        run_grouped(x, ids, weights, view, pool, partial, scratch, stream);
    } else {
        ops::moe_grouped_relu2(x, ids, weights, view, pool, last == 0 ? partial : part, scratch,
                               stream);
    }
    if (last > 0) { ops::moe_relu2_stream_merge(partial, part, stream); }
    if (host_experts) { mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data)); }
    if (last_call) { stream_ahead(rank, layer, T, stream); }
}

void M5OffloadExperts::stream_ahead(int rank, std::int32_t layer, std::int32_t columns,
                                    cudaStream_t stream) {
    // After this layer's expert kernels on the same stream, so the copies overwrite no ring slot
    // those kernels read. In a pass, after its last chunk's.
    M5ExpertStream& s       = rank == 0 ? *stream_ : *peer_stream_obj_;
    const std::int32_t next = layer + 1;
    if (columns < kM5StreamAheadColumns || options_.stream_cpu_tail || next >= s.config().layers ||
        on_device(next) || !s.streams(next)) {
        return;
    }
    s.plan_ahead(next,
                 cache_->lent(next) ? nullptr
                                    : (rank == 0 ? memory_.table : peer_.table) +
                                          static_cast<std::size_t>(next) * kExperts,
                 stream);
}

// The id of the capture `stream` takes part in, 0 when it is not capturing.
static unsigned long long m5_capture_id(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id          = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id));
    return status == cudaStreamCaptureStatusActive ? id : 0;
}

void M5OffloadExperts::exchanged(std::int32_t layer, cudaStream_t stream) {
    if (prefetch_pending_) {
        // A fork of the same capture (or of the same eager round) is joined; one left by a
        // capture that failed before reaching here is dropped: waiting for an event recorded in
        // another capture would invalidate this one.
        prefetch_pending_ = false;
        if (m5_capture_id(stream) == prefetch_capture_) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, prefetch_join_, 0));
        }
    }
    (void)layer;
}

void M5OffloadExperts::close_stream() noexcept {
    if (!streaming_) { return; }
    stream_->end_window();
    if (peer_stream_obj_) { peer_stream_obj_->end_window(); }
    streaming_ = false;
    if (trace_ == nullptr) { return; }
    // The trace's counters: the planned layers' headers, read once the window is done.
    try {
        auto s = stream_->read_stats();
        if (peer_stream_obj_) {
            const auto p = peer_stream_obj_->read_stats();
            s.streamed += p.streamed;
            s.bytes += p.bytes;
        }
        window_.streamed_experts = s.streamed;
        window_.streamed_bytes   = s.bytes;
        window_.streamed_layers  = s.layers;
    } catch (...) {
        // Trace only: a failed read leaves the window's streaming counters at 0.
    }
}

std::int32_t M5OffloadExperts::log_offset(std::int32_t layer, std::int32_t tokens) {
    if (layer < text_layers_) { return 0; }
    std::int32_t& next = extra_offset_[static_cast<std::size_t>(layer - text_layers_)];
    if (next + tokens > log_tokens_) { next = 0; }
    const std::int32_t at = next;
    next += tokens;
    return at;
}

void M5OffloadExperts::require_executor() const {
    // A failed executor answers every doorbell with no partial (HostMoeMailbox), so every
    // non-resident expert would silently contribute nothing: fail the execution instead.
    if (mailbox_->failed()) {
        throw std::runtime_error("Mistral 5 offload experts: the host expert executor failed: " +
                                 mailbox_->error());
    }
}

void M5OffloadExperts::reclaim_lent(std::int32_t layers) {
    const auto first = static_cast<std::size_t>(cache_->lent_first());
    const auto count = static_cast<std::size_t>(layers);
    refill_lent(layers);
    if (options_.keep_decode_residency) {
        // The saved residency is spent; the next lending saves the layers' new one.
        for (std::size_t i = first; i < first + count; ++i) { lent_profile_[i].clear(); }
    }
}

void M5OffloadExperts::refill_lent(std::int32_t layers) {
    const auto first = static_cast<std::size_t>(cache_->lent_first());
    const auto count = static_cast<std::size_t>(layers);
    // The refill profile of each lent layer: with keep_decode_residency the residency it held
    // when lent, most recently used first; otherwise the last prompt window's routing, hottest
    // first.
    const std::span<const std::vector<std::int32_t>> lent(lent_profile_.data() + first, count);
    bool profiled = true;
    for (const auto& p : lent) { profiled = profiled && !p.empty(); }
    // A frozen cache (NINFER_QWEN4_EXPERT_FREEZE=all, validation) refills nothing either, so its
    // residency does not depend on how many elastic columns are active when the prompt ends.
    if (!profiled || cache_->frozen()) {
        cache_->reclaim_front(layers, {});
        return;
    }
    // The refill goes hottest first across the reclaimed layers (rank of the expert in its
    // layer's profile), interleaved with the prompt's pending warm-start fills (their rank in the
    // targets), instead of layer by layer coldest first: the first decode windows find every
    // layer's hottest experts early.
    refill_rank_.assign(static_cast<std::size_t>(layers_) * kExperts, kExperts);
    if (options_.warm_start && !options_.keep_decode_residency &&
        prompt_rank_.size() == refill_rank_.size()) {
        refill_rank_ = prompt_rank_;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto& profile = lent[i];
        std::int32_t* rank  = refill_rank_.data() + (first + i) * kExperts;
        std::fill(rank, rank + kExperts, kExperts);
        for (std::size_t r = 0; r < profile.size(); ++r) {
            rank[profile[r]] = static_cast<std::int32_t>(r);
        }
    }
    cache_->reclaim_front(layers, lent, refill_rank_);
}

std::int32_t M5OffloadExperts::ring_slots_for(std::int32_t ring_slots, std::int32_t partitions) {
    return partitions == 2 ? (ring_slots + 1) / 2 : ring_slots;
}

std::int32_t M5OffloadExperts::ring_layers(std::int32_t ring_slots,
                                           std::span<const std::int32_t> layer_base,
                                           std::int32_t text_layers, std::int32_t partitions) {
    return layers_below(layer_base, text_layers, ring_slots_for(ring_slots, partitions));
}

std::int32_t M5OffloadExperts::layers_below(std::span<const std::int32_t> layer_base,
                                            std::int32_t end, std::int64_t slots) {
    std::int64_t held = 0;
    std::int32_t n    = 0;
    while (held < slots) {
        // `end` <= 0 (a ring that takes every Text layer) leaves nothing below it.
        if (n >= end) { return std::max(end, 0) + 1; }
        ++n;
        held += layer_base[static_cast<std::size_t>(end - n)];
    }
    return n;
}

std::int32_t M5OffloadExperts::ring_columns(std::int32_t ring_slots, std::int32_t layers,
                                            std::int32_t columns) {
    if (layers < 1) { return 0; }
    const std::int32_t least  = (kExperts + layers - 1) / layers;
    const std::int32_t wanted = (kExperts + std::max(ring_slots, kExperts) + layers - 1) / layers;
    return columns < least ? 0 : std::min(columns, wanted);
}

std::int32_t M5OffloadExperts::workspace_layers(std::span<const std::int32_t> layer_base,
                                                std::int32_t text_layers, std::int32_t ring_layers,
                                                std::int64_t slots, std::int32_t partitions,
                                                bool column_ring, std::int32_t device_layers) {
    if (slots < 1) { return 0; }
    if (column_ring) {
        const std::int32_t layers = layers_below(layer_base, text_layers, slots);
        return layers <= text_layers - device_layers ? layers : 0;
    }
    const std::int32_t layers = layers_below(layer_base, text_layers - ring_layers, slots);
    return ring_layers + layers <= text_layers - device_layers &&
                   may_lend(layer_base, text_layers, ring_layers + layers, partitions)
               ? layers
               : 0;
}

bool M5OffloadExperts::may_lend(std::span<const std::int32_t> layer_base, std::int32_t text_layers,
                                std::int32_t layers, std::int32_t partitions) {
    if (layers < 0 || layers > text_layers) { return false; }
    std::int64_t lent  = 0;
    std::int64_t total = 0;
    for (std::int32_t l = 0; l < text_layers; ++l) {
        total += layer_base[static_cast<std::size_t>(l)];
        if (l >= text_layers - layers) { lent += layer_base[static_cast<std::size_t>(l)]; }
    }
    // One GPU: 0.9 (room for an 8192-column prompt chunk next to the ring); tp 2: 0.75 (16384
    // columns fit already).
    const double fraction = partitions == 1 ? 0.9 : 0.75;
    return static_cast<double>(lent) <= fraction * static_cast<double>(total);
}

std::vector<std::int32_t>
M5OffloadExperts::layer_slot_profile(std::int32_t layers, std::int32_t text_layers,
                                     std::int32_t slots_per_layer, std::int32_t elastic_columns,
                                     std::int32_t partitions, std::int32_t device_layers) {
    std::vector<std::int32_t> base(static_cast<std::size_t>(std::max(layers, 0)), slots_per_layer);
    const std::int64_t total = static_cast<std::int64_t>(layers) * slots_per_layer;
    const std::int32_t least = std::min(kM5MinBaseSlots, slots_per_layer);
    const std::int32_t whole = kExperts / std::max(partitions, 1);
    if (device_layers > 0) {
        const std::int32_t others = layers - device_layers;
        const std::int64_t left   = total - static_cast<std::int64_t>(device_layers) * whole;
        if (others < 1 || left < static_cast<std::int64_t>(others) * least) {
            throw std::invalid_argument(
                "Mistral 5 offload experts: " + std::to_string(device_layers) +
                " layers do not fit whole in " + std::to_string(total) + " slots");
        }
        for (std::int32_t l = 0; l < layers; ++l) {
            const std::int32_t i = l - device_layers;
            base[static_cast<std::size_t>(l)] =
                i < 0 ? whole : static_cast<std::int32_t>(left / others + (i < left % others));
        }
    }
    const auto cap = static_cast<std::int64_t>(whole) - elastic_columns;
    if (partitions != 2 || text_layers != kM5CurveTextLayers ||
        (layers != kM5CurveTextLayers && layers != kM5CurveTextLayers + 1) || slots_per_layer < 1 ||
        cap < slots_per_layer) {
        return base;
    }
    // The slot demand curves (models/mistral5/m5_slot_curves.h): one base slot at a time to the
    // layer whose modelled GPU wait per decode window drops most (ties: the layer with fewer slots,
    // then the lower layer), each layer from min(kM5MinBaseSlots, slots_per_layer) and within
    // `cap`, until the pool (layers * slots_per_layer) is spent. A layer's curve is read at its
    // base slots plus the elastic columns (its resident experts on one GPU). A device layer starts
    // at its experts and takes no more.
    const auto& grid = kM5SlotCurveSlots;
    auto wait        = [&](std::size_t l, std::int64_t slots) {
        const auto& c = kM5LayerSlotCurves[l];
        const auto x  = static_cast<double>(slots);
        if (x >= grid.back()) { return static_cast<double>(c.back()); }
        // Segment [grid[k], grid[k + 1]] holding x; the first one extends below the grid.
        const auto it  = std::lower_bound(grid.begin() + 1, grid.end() - 1, x,
                                                 [](std::int16_t g, double v) { return g < v; });
        const auto k   = static_cast<std::size_t>(it - grid.begin()) - 1;
        const double a = grid[k], b = grid[k + 1];
        return c[k] + (static_cast<double>(c[k + 1]) - c[k]) * (x - a) / (b - a);
    };
    auto allocate = [&](std::span<const std::int32_t> floors) {
        std::vector<std::int32_t> out(floors.begin(), floors.end());
        std::int64_t left = total;
        for (const std::int32_t f : out) { left -= f; }
        for (; left > 0; --left) {
            std::size_t best = out.size();
            double gain      = 0.0;
            for (std::size_t l = 0; l < out.size(); ++l) {
                if (out[l] + 1 > cap) { continue; }
                const double g =
                    wait(l, out[l] + elastic_columns) - wait(l, out[l] + 1 + elastic_columns);
                if (best == out.size() || g > gain || (g == gain && out[l] < out[best])) {
                    best = l;
                    gain = g;
                }
            }
            ++out[best];
        }
        return out;
    };
    std::vector<std::int32_t> plain(base.size(), least);
    std::fill_n(plain.begin(), device_layers, whole);
    base = allocate(plain);
    return base;
}

bool M5OffloadExperts::holds_device_layers(std::int32_t device_layers, std::int32_t layers,
                                           std::int32_t text_layers, std::int32_t slots_per_layer,
                                           std::int32_t elastic_columns, std::int32_t partitions,
                                           std::int32_t ring_slots) {
    const std::int64_t whole = kExperts / std::max(partitions, 1);
    const std::int64_t least = std::min(kM5MinBaseSlots, slots_per_layer);
    if (device_layers > text_layers || device_layers >= layers ||
        device_layers * whole + (layers - device_layers) * least >
            static_cast<std::int64_t>(layers) * slots_per_layer) {
        return false;
    }
    if (ring_slots == 0) { return true; }
    const std::int32_t ring =
        ring_layers(ring_slots,
                    layer_slot_profile(layers, text_layers, slots_per_layer, elastic_columns,
                                       partitions, device_layers),
                    text_layers, partitions);
    return ring <= std::min(text_layers / 2, text_layers - device_layers);
}

std::int32_t M5OffloadExperts::most_device_layers(std::int32_t layers, std::int32_t text_layers,
                                                  std::int32_t slots_per_layer,
                                                  std::int32_t elastic_columns,
                                                  std::int32_t partitions,
                                                  std::int32_t ring_slots) {
    std::int32_t most = 0;
    while (holds_device_layers(most + 1, layers, text_layers, slots_per_layer, elastic_columns,
                               partitions, ring_slots)) {
        ++most;
    }
    return most;
}

std::int32_t M5OffloadExperts::least_slots(std::int32_t device_layers, std::int32_t layers,
                                           std::int32_t text_layers, std::int32_t slots_per_layer,
                                           std::int32_t elastic_columns, std::int32_t partitions,
                                           std::int32_t ring_slots) {
    std::int32_t low = 1, high = slots_per_layer;
    while (low < high) {
        const std::int32_t slots = std::midpoint(low, high);
        if (holds_device_layers(device_layers, layers, text_layers, slots, elastic_columns,
                                partitions, ring_slots)) {
            high = slots;
        } else {
            low = slots + 1;
        }
    }
    return high;
}

std::int32_t M5OffloadExperts::workspace_layers_for(std::int32_t columns, std::int32_t chunks,
                                                    bool column_ring) const noexcept {
    // 0 for a chunk wider than that placement of the ring lends (prompt_chunk_columns).
    for (const auto& [width, first, more] : options_.prompt_workspace_steps) {
        if (columns <= width) {
            const std::int64_t bytes = first + (chunks - 1) * more;
            return workspace_layers(layer_base_, text_layers_, lend_count_,
                                    (bytes + kLendSlotBytes - 1) / kLendSlotBytes, partitions_,
                                    column_ring, options_.device_layers);
        }
    }
    return 0;
}

PassWidths M5OffloadExperts::planned_pass_widths(bool column_ring) const noexcept {
    // Every chunk of a pass of several streams every Text layer without a host share, and the
    // layers after the first are planned whole (kM5StreamAheadColumns), so one copy serves all the
    // chunks. With a streaming threshold above their least width one could take the slot path on
    // lent layers.
    const bool shared = !options_.stream_cpu_tail && pageable_layers_ == 0 &&
                        options_.stream_min_tokens <= kPassChunkColumns;
    const std::int32_t most =
        shared ? std::clamp(options_.prompt_pass_chunks, 1, kMaxPassChunks) : 1;
    PassWidths widths{};
    for (std::int32_t chunks = 1; chunks <= most; ++chunks) {
        std::int32_t width = 0;
        for (const auto& step : options_.prompt_workspace_steps) {
            if (workspace_layers_for(step.columns, chunks, column_ring) == 0) { break; }
            width = step.columns;
        }
        if (chunks > 1 && width < kPassChunkColumns) { break; }
        widths[static_cast<std::size_t>(chunks - 1)] = width;
    }
    // The exchange buffers of tp 2 are page-locked and sized for the widest chunk: one alone is no
    // wider than two of a pass, or than what is too short for two.
    if (partitions_ == 2 && widths[1] > 0) {
        widths[0] = std::min(widths[0], std::max(widths[1], 2 * kPassChunkColumns));
    }
    return widths;
}

PassWidths M5OffloadExperts::prompt_pass_widths() const noexcept {
    PassWidths widths = pass_widths_[ring_columns_now() > 0 ? 1 : 0];
    widths[0]         = prompt_chunk_columns();
    return widths;
}

std::int32_t M5OffloadExperts::ring_columns_now() const noexcept {
    return column_ring_ ? ring_columns(options_.stream_ring_slots, layers_, active_columns()) : 0;
}

void M5OffloadExperts::place_ring(std::int32_t columns) {
    if (cache_->lending() && lent_for_column_ring_ != (columns > 0)) {
        reclaim_lent(cache_->lent_count());
    }
    if (columns == ring_columns_) { return; }
    if (columns == 0) {
        release_ring_columns();
        return;
    }
    if (!column_residency_saved_) {
        save_residency(0, layers_);
        column_residency_saved_ = true;
    }
    const std::int32_t backed = active_columns();
    ring_columns_             = columns;
    cache_->set_active_columns(backed - columns, window_streams(streams_[0]));
}

void M5OffloadExperts::release_ring_columns() {
    if (ring_columns_ > 0) {
        const std::int32_t backed = active_columns();
        ring_columns_             = 0;
        cache_->set_active_columns(backed, window_streams(streams_[0]));
    }
    if (!column_residency_saved_) { return; }
    column_residency_saved_ = false;
    for (std::int32_t l = 0; l < layers_; ++l) {
        if (cache_->lent(l)) { continue; }
        auto& profile = lent_profile_[static_cast<std::size_t>(l)];
        cache_->top_up(l, profile);
        profile.clear();
    }
    if (!cache_->lending()) { cache_->submit_fills(); }
}

void M5OffloadExperts::lend_prompt_layers(std::int32_t first) {
    if (cache_->lending() && cache_->lent_first() <= first) { return; }
    if (cache_->lending()) {
        // A wider chunk than the prompt's first: the lent layers are empty (their refill profile
        // comes from the last prompt window), so the lending restarts lower.
        cache_->reclaim_layers({});
    }
    if (options_.keep_decode_residency) {
        // The layers lent earlier in this prompt keep the residency saved when they were
        // first lent; the newly lent ones save theirs now.
        save_lent_residency(first, text_layers_ - first);
    } else {
        for (auto& profile : lent_profile_) { profile.clear(); }
    }
    const auto events = cache_->lend_layers(first, text_layers_ - first, /*keep_elastic=*/true);
    for (std::size_t p = 0; p < events.size(); ++p) { lend_waited_[p] = false; }
    lent_for_column_ring_ = ring_columns_ > 0;
}

void M5OffloadExperts::save_lent_residency(std::int32_t first, std::int32_t count) {
    if (!options_.keep_decode_residency) { return; }
    prompt_lent_from_ = std::min(prompt_lent_from_, first);
    save_residency(first, count);
}

void M5OffloadExperts::save_residency(std::int32_t first, std::int32_t count) {
    if (!options_.keep_decode_residency) { return; }
    const expert_cache::ExpertCachePolicy& policy = cache_->policy();
    for (std::int32_t l = first; l < first + count; ++l) {
        auto& profile = lent_profile_[static_cast<std::size_t>(l)];
        if (!profile.empty()) { continue; }
        // Most recently used first, the partitions interleaved (each GPU's refill queue then
        // ranks its experts by their own recency).
        std::array<std::vector<std::int32_t>, 2> lru;
        std::size_t longest = 0;
        for (std::int32_t p = 0; p < partitions_; ++p) {
            lru[static_cast<std::size_t>(p)] = policy.recency(l, p);
            longest = std::max(longest, lru[static_cast<std::size_t>(p)].size());
        }
        for (std::size_t r = 0; r < longest; ++r) {
            for (std::int32_t p = 0; p < partitions_; ++p) {
                const auto& v = lru[static_cast<std::size_t>(p)];
                if (r < v.size()) { profile.push_back(v[v.size() - 1 - r]); }
            }
        }
    }
}

void M5OffloadExperts::prepare_prompt(std::int32_t columns, std::int64_t begin,
                                      std::int64_t prompt_tokens) {
    prompt_columns_ = columns;
    pass_chunks_    = 1;
    pass_columns_   = columns;
    if (!text_prompt_seen_ || begin < prompt_next_begin_) {
        // The request's first text chunk (the first after a decode window, or one that
        // starts before the previous chunk ended: a request without a decode window came first)
        // decides how its prompt windows treat the cache. The update a request without a decode
        // window left pending is dropped.
        text_prompt_seen_ = true;
        prompt_new_       = options_.keep_decode_residency && prompt_tokens > 0 &&
                      static_cast<double>(begin) <
                          options_.keep_min_cached * static_cast<double>(prompt_tokens);
        pending_prompt_   = false;
        prompt_lent_from_ = std::numeric_limits<std::int32_t>::max();
        std::fill(pending_tokens_.begin(), pending_tokens_.end(), 0);
        for (auto& c : pending_counts_) { std::fill(c.begin(), c.end(), 0); }
    }
    prompt_next_begin_ = begin + columns;
}

void M5OffloadExperts::prepare_pass(std::span<const std::int32_t> columns, std::int64_t begin,
                                    std::int64_t prompt_tokens) {
    if (columns.empty()) {
        throw std::invalid_argument("Mistral 5 offload experts: a pass needs its chunks");
    }
    prepare_prompt(*std::max_element(columns.begin(), columns.end()), begin, prompt_tokens);
    pass_chunks_       = static_cast<std::int32_t>(columns.size());
    pass_columns_      = std::accumulate(columns.begin(), columns.end(), std::int32_t{0});
    prompt_next_begin_ = begin + pass_columns_;
}

void M5OffloadExperts::apply_pending_prompt() {
    pending_prompt_ = false;
    for (std::int32_t l = 0; l < layers_; ++l) {
        auto& tokens = pending_tokens_[static_cast<std::size_t>(l)];
        auto& counts = pending_counts_[static_cast<std::size_t>(l)];
        if (tokens > 0 && (l >= text_layers_ || l < prompt_lent_from_)) {
            routed_.clear();
            for (std::int32_t e = 0; e < kExperts; ++e) {
                const std::int32_t c = counts[static_cast<std::size_t>(e)];
                if (c > 0) { routed_.push_back(expert_cache::Routed{e, c}); }
            }
            cache_->apply_prompt(l, routed_, tokens, options_.new_prompt_cap);
        }
        tokens = 0;
        std::fill(counts.begin(), counts.end(), 0);
    }
}

std::int32_t M5OffloadExperts::prompt_arena_columns() const noexcept {
    return pass_widths_[0][0] > 0 || pass_widths_[1][0] > 0
               ? options_.base_chunk
               : std::numeric_limits<std::int32_t>::max();
}

std::int32_t M5OffloadExperts::prompt_chunk_columns() const noexcept {
    if (pass_widths_[0][0] == 0 && pass_widths_[1][0] == 0) {
        return std::numeric_limits<std::int32_t>::max();
    }
    return std::max(options_.base_chunk, pass_widths_[ring_columns_now() > 0 ? 1 : 0][0]);
}

std::array<DeviceSpan, 2>
M5OffloadExperts::prompt_workspace(std::span<const cudaStream_t> streams) {
    if (!open_ || kind_ != M5Window::Prompt ||
        (pass_widths_[0][0] == 0 && pass_widths_[1][0] == 0)) {
        throw std::logic_error("Mistral 5 offload experts: no prompt workspace to lend");
    }
    const std::int32_t first = workspace_end() - chunk_workspace_layers_;
    if (chunk_workspace_layers_ == 0 || !cache_->lending() || cache_->lent_first() > first) {
        throw std::logic_error("Mistral 5 offload experts: the prompt workspace is not lent "
                               "(prepare_prompt before begin_window)");
    }
    if (streams.size() != static_cast<std::size_t>(partitions_)) {
        throw std::invalid_argument("Mistral 5 offload experts: one compute stream per GPU");
    }
    // The workspace: the base slots of layers [first, workspace_end()) of each GPU's slot-major
    // pool (one contiguous region of whole slots), the lent layers below the ring.
    const std::int64_t begin = base_offset(first) * kLendSlotBytes;
    const std::int64_t end   = base_offset(workspace_end()) * kLendSlotBytes;
    const auto events        = cache_->lend_events();
    std::array<DeviceSpan, 2> spans{};
    for (std::int32_t p = 0; p < partitions_; ++p) {
        const auto pi = static_cast<std::size_t>(p);
        // The compute stream's first write waits for every fill issued before the lend.
        if (!lend_waited_[pi]) {
            const ScopedCurrentDevice scope(device_ids_[pi]);
            CUDA_CHECK(cudaStreamWaitEvent(streams[pi], events[pi], 0));
            lend_waited_[pi] = true;
        }
        std::byte* base = (p == 0 ? memory_.pool : peer_pool_)[0];
        spans[pi]       = DeviceSpan{base + begin, static_cast<std::size_t>(end - begin)};
    }
    return spans;
}

void M5OffloadExperts::begin_window(cudaStream_t stream, M5Window kind) {
    if (open_) { throw std::logic_error("Mistral 5 offload experts: window already open"); }
    require_executor();
    if (split_live_[0] != nullptr && !split_calibrated_ && kind == M5Window::Decode) {
        finish_split_calibration(stream);
    }
    if (kind == M5Window::Prompt &&
        (!snapshot_any_window_ || snapshot_last_kind_ == M5Window::Decode)) {
        // A request begins (its first prompt window).
        if (!snapshot_blocks_.empty() && !cache_->lending()) {
            cache_->restore(snapshot_blocks_[static_cast<std::size_t>(
                snapshot_request_ % static_cast<std::int64_t>(snapshot_blocks_.size()))]);
        }
        ++snapshot_request_;
    }
    if (kind == M5Window::Decode && snapshot_any_window_ &&
        snapshot_last_kind_ == M5Window::Prompt && !options_.snapshot_save.empty()) {
        snapshot_save_block();
    }
    snapshot_any_window_ = true;
    snapshot_last_kind_  = kind;
    if (kind == M5Window::Decode && after_prompt_ && options_.boost_windows > 0 &&
        options_.insert_cap > 0) {
        // The decode after a prompt refills the cache with its own experts faster.
        boost_left_ = options_.boost_windows;
        cache_->set_insert_cap(options_.boost_cap * partitions_);
    } else if (kind == M5Window::Decode && boost_left_ > 0 && --boost_left_ == 0) {
        cache_->set_insert_cap(options_.insert_cap * partitions_);
    } else if (kind == M5Window::Prompt && boost_left_ > 0) {
        boost_left_ = 0;
        cache_->set_insert_cap(options_.insert_cap * partitions_);
    }
    after_prompt_ = kind == M5Window::Prompt;
    if (kind == M5Window::Decode) {
        text_prompt_seen_ = false;
        prompt_new_       = false;
    }
    // The prompt is over: the ring's elastic columns go back to the cache first, so the lent
    // layers refill to their whole capacity.
    if (kind == M5Window::Decode) { release_ring_columns(); }
    if (kind == M5Window::Decode && cache_->lending()) {
        // The ring (and the borrowed workspace) goes back to the cache, its
        // layers refilled with the last prompt window's most routed experts.
        reclaim_lent(cache_->lent_count());
    }
    if (kind == M5Window::Decode && pending_prompt_) {
        // The new conversation's prompt updates the residency now that it is over (its
        // lent layers were just restored).
        apply_pending_prompt();
    }
    chunk_workspace_layers_ = 0;
    if (kind == M5Window::Prompt && stream_ != nullptr && prompt_columns_ > 0) {
        // A chunk wider than the Program's arena borrows the layers below the ring as its
        // workspace; a streamed chunk lends at least the ring. Lending now (between windows)
        // lets a later, wider chunk of the same prompt grow it. The workspace is sized for
        // the chunk's width; `needed` = the first layer this chunk needs lent.
        const bool wide     = prompt_columns_ > prompt_arena_columns();
        const bool streamed = prompt_columns_ >= options_.stream_min_tokens &&
                              prompt_columns_ > ops::kMoeSlotsMaxTokens;
        // A chunk that borrows a workspace moves the ring to the elastic columns the KV leaves
        // it (else to the last Text layers); a narrower streamed chunk keeps the ring where the
        // prompt has it, so a prompt of narrow chunks alone lends the last Text layers only.
        place_ring(wide || (streamed && ring_columns_ > 0) ? ring_columns_now() : 0);
        if (wide) {
            chunk_workspace_layers_ =
                workspace_layers_for(prompt_columns_, pass_chunks_, ring_columns_ > 0);
            if (chunk_workspace_layers_ == 0) {
                throw std::logic_error("Mistral 5 offload experts: a prompt chunk of " +
                                       std::to_string(prompt_columns_) +
                                       " columns is wider than the workspace the cache lends now "
                                       "(prompt_chunk_columns)");
            }
        }
        const std::int32_t needed = wide       ? workspace_end() - chunk_workspace_layers_
                                    : streamed ? workspace_end()
                                               : text_layers_;
        if (cache_->lending() && cache_->lent_first() < needed) {
            // Layers lent for an earlier, wider chunk that this one does not need (e.g. the
            // short tail of a prompt) go back now, so their refill overlaps this chunk instead of
            // the first decode windows. With deterministic publication the chunk waits for the
            // refill first, so it finds the layers filled (published below).
            reclaim_lent(std::min(needed, text_layers_) - cache_->lent_first());
            if (early_reclaim_waits()) { cache_->flush(); }
        }
        if (wide) {
            lend_prompt_layers(needed);
        } else if (streamed && ring_columns_ == 0 && !cache_->lending()) {
            lend_prompt_layers(lend_first_);
        }
    }
    if (kind != M5Window::Prompt || prompt_columns_ == 0) { pass_chunks_ = 1; }
    for (auto& calls : pass_calls_) {
        calls.assign(static_cast<std::size_t>(text_layers_), LayerCalls{});
    }
    prompt_columns_                                = 0;
    const expert_cache::CacheCounters before_begin = cache_->counters();
    cache_->begin_window(window_streams(stream));
    mailbox_->clear_route_flags();
    if (trace_ != nullptr) {
        mailbox_->clear_trace();
        flag_seen_ns_.assign(static_cast<std::size_t>(layers_), 0);
    }
    // The later layers' routing logs restart with the window (a window may run the MTP layer
    // alone, without a Text forward: the prefix-reuse bridge); end_window observes [0, end).
    std::fill(extra_offset_.begin(), extra_offset_.end(), 0);
    for (std::int32_t l = 0; l < layers_; ++l) {
        served_at_begin_[static_cast<std::size_t>(l)] = mailbox_->served(l);
    }
    open_                 = true;
    kind_                 = kind;
    observed_             = options_.device_layers; // their routing is not logged
    begin_ns_             = ops::host::HostMoeMailbox::now_ns();
    host_served_at_begin_ = mailbox_->host_experts_served();
    // From before the cache's begin_window: its fills (and publication waits) count to this window.
    at_begin_               = before_begin;
    window_                 = M5OffloadWindowStats{};
    window_.kind            = kind;
    window_.publish_waits   = cache_->counters().publish_waits - before_begin.publish_waits;
    window_.publish_wait_us = cache_->counters().publish_wait_us - before_begin.publish_wait_us;
}

void M5OffloadExperts::observe_layer(std::int32_t layer) {
    const ops::host::HostMoeRouteLog log = mailbox_->route_log(layer);
    const std::int32_t tokens            = static_cast<std::int32_t>(*log.tokens);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (tokens < 1 || tokens > log_tokens_) {
        throw std::logic_error("Mistral 5 offload experts: routing log of layer " +
                               std::to_string(layer) + " holds " + std::to_string(tokens) +
                               " tokens");
    }
    expert_cache::count_routed(
        std::span<const std::int32_t>(log.ids, static_cast<std::size_t>(tokens) * kTopK), kExperts,
        routed_);
    if (routing_ != nullptr) {
        const std::int32_t header[4] = {static_cast<std::int32_t>(routing_windows_),
                                        kind_ == M5Window::Prompt ? 1 : 0, layer, tokens};
        std::fwrite(header, sizeof(header), 1, routing_);
        std::fwrite(log.ids, sizeof(std::int32_t), static_cast<std::size_t>(tokens) * kTopK,
                    routing_);
    }
    // Columns that route nothing (ids -1: the verify and MTP columns past a lane's valid count,
    // moe_route) are not tokens of the window for the policy.
    std::int32_t routed_tokens = 0;
    for (std::int32_t t = 0; t < tokens; ++t) {
        routed_tokens += log.ids[static_cast<std::size_t>(t) * kTopK] >= 0 ? 1 : 0;
    }
    if (trace_ != nullptr && kind_ == M5Window::Decode && layer < text_layers_) {
        // Marginal experts and misses of each verification column (routed columns first).
        std::array<bool, kExperts> seen{};
        std::int64_t distinct = 0;
        std::int64_t missing  = 0;
        const auto columns    = static_cast<std::int32_t>(column_layers_.size());
        for (std::int32_t t = 0; t < tokens && t < columns; ++t) {
            const std::int32_t* row = log.ids + static_cast<std::size_t>(t) * kTopK;
            if (row[0] < 0) { break; }
            for (std::int32_t k = 0; k < kTopK; ++k) {
                const std::int32_t id = row[k];
                if (id < 0 || id >= kExperts || seen[static_cast<std::size_t>(id)]) { continue; }
                seen[static_cast<std::size_t>(id)] = true;
                ++distinct;
                if (cache_->published_slot(layer, id) < 0) { ++missing; }
            }
            const auto c = static_cast<std::size_t>(t);
            ++column_layers_[c];
            column_distinct_[c] += distinct;
            column_missing_[c] += missing;
        }
    }
    if (kind_ == M5Window::Prompt) {
        if (!options_.keep_decode_residency && cache_->lent(layer) &&
            layer < static_cast<std::int32_t>(lent_profile_.size())) {
            std::vector<expert_cache::Routed> hot(routed_.begin(), routed_.end());
            std::stable_sort(hot.begin(), hot.end(),
                             [](const auto& a, const auto& b) { return a.count > b.count; });
            auto& profile = lent_profile_[static_cast<std::size_t>(layer)];
            profile.clear();
            for (const auto& r : hot) { profile.push_back(r.expert); }
        }
    }
    if (kind_ == M5Window::Prompt) {
        if (options_.warm_start) {
            // Rank of each routed expert in the chunk's targets (count descending, ties to the
            // lower id, as decide_prompt): the fill priority of its insertion.
            std::vector<expert_cache::Routed> order(routed_.begin(), routed_.end());
            std::stable_sort(order.begin(), order.end(),
                             [](const expert_cache::Routed& a, const expert_cache::Routed& b) {
                                 return a.count > b.count;
                             });
            std::int32_t* rank = prompt_rank_.data() + static_cast<std::size_t>(layer) * kExperts;
            std::fill(rank, rank + kExperts, kExperts);
            for (std::size_t r = 0; r < order.size(); ++r) {
                rank[order[r].expert] = static_cast<std::int32_t>(r);
            }
        }
        // With keep_decode_residency a prompt window inserts nothing (the decode after it routes
        // much more like the decode before it than like the prompt); a new conversation's prompt
        // (prompt_new_) is counted and applied when its first decode window begins
        // (apply_pending_prompt).
        if (prompt_new_ && layer < static_cast<std::int32_t>(pending_counts_.size())) {
            auto& counts = pending_counts_[static_cast<std::size_t>(layer)];
            for (const auto& r : routed_) { counts[static_cast<std::size_t>(r.expert)] += r.count; }
            pending_tokens_[static_cast<std::size_t>(layer)] += routed_tokens;
            pending_prompt_ = true;
        }
        (void)cache_->observe_prompt(layer, routed_, routed_tokens,
                                     !options_.keep_decode_residency);
    } else if (!options_.freeze_after_prompt) {
        (void)cache_->observe(layer, routed_, routed_tokens);
    }
    window_.tokens = std::max(window_.tokens, routed_tokens);
    ++window_.layers;
    observed_ = layer + 1;
}

void M5OffloadExperts::observe_window(cudaStream_t stream) {
    if (!open_) { throw std::logic_error("Mistral 5 offload experts: no open window"); }
    if (kind_ == M5Window::Prompt && cache_->publish_lag() > 0) {
        // Deterministic publication retires nothing mid-window, so a chunk would issue no more
        // than the in-flight limit while timed fills keep the queue moving for its whole run
        // (e.g. the refill of layers reclaimed early). Draining the queue now, while the
        // device runs the chunk (seconds), lands the same backlog at a point fixed by the calls;
        // flush stops at fills that wait for a window.
        cache_->flush();
    }
    if (kind_ == M5Window::Prompt && options_.warm_start) {
        observe_prompt_layers(stream);
        return;
    }
    if (kind_ == M5Window::Prompt) {
        // A prefill chunk runs for seconds: keep the fill queue moving meanwhile (the policy acts
        // on the chunk's routing only once it completed), without competing with the host
        // executor's threads.
        CUDA_CHECK(cudaEventRecord(enqueued_, stream));
        for (;;) {
            cache_->poll();
            const cudaError_t status = cudaEventQuery(enqueued_);
            if (status == cudaSuccess) { return; }
            if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
            std::this_thread::sleep_for(std::chrono::microseconds(500));
        }
    }
    // Every layer's routing is read while the GPU works on the following ones; the insertions of
    // the layers before it are copied as soon as a layer's routing is published (the GPU has left
    // those layers: their slots are no longer read by this window).
    CUDA_CHECK(cudaEventRecord(enqueued_, stream));
    // The Text layers only: a later layer (MTP) may publish again in this window, end_window
    // observes its whole log.
    for (std::int32_t layer = observed_; layer < text_layers_; ++layer) {
        const ops::host::HostMoeRouteLog log = mailbox_->route_log(layer);
        for (std::uint32_t spins = 1; *log.published == 0; ++spins) {
            if ((spins & 1023U) == 0) {
                const cudaError_t status = cudaEventQuery(enqueued_);
                if (status == cudaSuccess) {
                    if (*log.published != 0) { break; }
                    return; // the execution ended without this layer: end_window finishes
                }
                if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
            }
            _mm_pause();
        }
        std::int64_t t0 = ops::host::HostMoeMailbox::now_ns();
        if (trace_ != nullptr) { flag_seen_ns_[static_cast<std::size_t>(layer)] = t0; }
        if (layer > 0) {
            // The doorbell of this layer has rung: hold the copies until the host executor has
            // served it (or the execution ended, or the mailbox failed), so the fill DMA does not
            // take DRAM bandwidth from the CPU's missing experts.
            const std::uint32_t before = served_at_begin_[static_cast<std::size_t>(layer)];
            for (std::uint32_t spins = 1; mailbox_->served(layer) == before; ++spins) {
                if ((spins & 1023U) == 0) {
                    if (mailbox_->failed()) { break; }
                    const cudaError_t status = cudaEventQuery(enqueued_);
                    if (status == cudaSuccess) { break; }
                    if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
                }
                _mm_pause();
            }
            t0 = ops::host::HostMoeMailbox::now_ns(); // observe_us: policy work only
            cache_->submit_fills_unfenced();
        }
        observe_layer(layer);
        window_.observe_us += 1e-3 * static_cast<double>(ops::host::HostMoeMailbox::now_ns() - t0);
    }
}

bool M5OffloadExperts::layer_logged(std::int32_t layer) const {
    const ops::host::HostMoeRouteLog log = mailbox_->route_log(layer);
    if (*log.published == 0) { return false; }
    // The calls of a pass append to the layer's log, whose length each publishes after its rows.
    return pass_chunks_ <= 1 || static_cast<std::int32_t>(*log.tokens) >= pass_columns_;
}

void M5OffloadExperts::observe_prompt_layers(cudaStream_t stream) {
    // Warm start: each Text layer's prompt routing as soon as the chunk has published it; its
    // insertions are copied once the chunk has published a later layer (the GPU has left the
    // layer: its victims' slots are no longer read by this chunk), so the residency of the
    // prompt fills during the prefill. Between polls the fill queue keeps moving.
    CUDA_CHECK(cudaEventRecord(enqueued_, stream));
    // Deterministic publication: every layer is observed here. Layers left to end_window would
    // issue their fills between windows, one window later, depending on how fast the chunk ran.
    const bool observe_all = cache_->publish_lag() > 0;
    for (;;) {
        cache_->poll();
        bool done = false;
        if (observe_all) {
            // Once the chunk has completed its flags are final: take the status before reading
            // them.
            const cudaError_t status = cudaEventQuery(enqueued_);
            if (status != cudaSuccess && status != cudaErrorNotReady) { CUDA_CHECK(status); }
            done = status == cudaSuccess;
        }
        while (observed_ < text_layers_ && layer_logged(observed_)) {
            const std::int64_t t0 = ops::host::HostMoeMailbox::now_ns();
            if (observed_ > 0) {
                cache_->submit_fills_unfenced();
                // keep_decode_residency: no prompt fills to rank; the queue holds the lent
                // layers' restore.
                if (!options_.keep_decode_residency) { cache_->prioritize_queue(prompt_rank_); }
            }
            observe_layer(observed_);
            window_.observe_us +=
                1e-3 * static_cast<double>(ops::host::HostMoeMailbox::now_ns() - t0);
        }
        if (observe_all) {
            if (done) { return; } // every layer the chunk published has been observed
        } else {
            const cudaError_t status = cudaEventQuery(enqueued_);
            if (status == cudaSuccess) { return; } // end_window observes what is left
            if (status != cudaErrorNotReady) { CUDA_CHECK(status); }
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

void M5OffloadExperts::end_window(cudaStream_t stream) {
    if (!open_) { throw std::logic_error("Mistral 5 offload experts: no open window"); }
    open_ = false;
    close_stream();
    cache_->end_window(window_streams(stream));
    for (std::int32_t layer = observed_; layer < layers_; ++layer) {
        if (*mailbox_->route_log(layer).published != 0) { observe_layer(layer); }
    }
    cache_->submit_fills();
    if (options_.warm_start && kind_ == M5Window::Prompt && !options_.keep_decode_residency) {
        cache_->prioritize_queue(prompt_rank_);
    }
    cache_->poll();
    if (options_.freeze_after_prompt && kind_ == M5Window::Prompt) {
        // Validation: the prompt's residency lands before the next window begins (which
        // publishes it), whatever the copy timing. flush, not a poll() loop: with deterministic
        // publication poll() does nothing. With the exclusive tier a fill whose victim is still
        // published lands only after the next begin_window: flush stops there.
        cache_->flush();
    }
    window_.fill_wait_us = 0;
    if (options_.sync_fills) {
        // The window's fills land before the next window begins (deterministic residency).
        // flush, not a poll() loop: with deterministic publication poll() does nothing.
        const std::int64_t t0 = ops::host::HostMoeMailbox::now_ns();
        cache_->flush();
        window_.fill_wait_us = 1e-3 * static_cast<double>(ops::host::HostMoeMailbox::now_ns() - t0);
    }

    const auto& c    = cache_->counters();
    window_.wall_us  = 1e-3 * static_cast<double>(ops::host::HostMoeMailbox::now_ns() - begin_ns_);
    window_.accesses = c.accesses - at_begin_.accesses;
    window_.device_hits   = c.device_hits - at_begin_.device_hits;
    window_.policy_hits   = c.policy_hits - at_begin_.policy_hits;
    window_.missing       = c.missing - at_begin_.missing;
    window_.inserts       = c.inserts - at_begin_.inserts;
    window_.fills_issued  = c.fills_issued - at_begin_.fills_issued;
    window_.fill_bytes    = c.fill_bytes - at_begin_.fill_bytes;
    window_.fills_pending = cache_->fills_pending();
    // The service thread finished every doorbell of this window before the device completed it.
    window_.host_experts = mailbox_->host_experts_served() - host_served_at_begin_;
    if (kind_ == M5Window::Decode) {
        split_totals_.cpu_experts += window_.host_experts;
        if (splitting()) {
            for (std::int32_t layer = 0; layer < layers_; ++layer) {
                window_.gpu_read_experts += mailbox_->device_share_experts(layer);
                window_.gpu_read_routes += mailbox_->device_share_routes(layer);
            }
        }
        ++split_totals_.decode_windows;
        split_totals_.accesses += window_.accesses;
        split_totals_.device_hits += window_.device_hits;
        split_totals_.missing += window_.missing;
        split_totals_.gpu_experts += window_.gpu_read_experts;
        split_totals_.gpu_routes += window_.gpu_read_routes;
    }
    ++routing_windows_;
    if (trace_ != nullptr) {
        finish_trace();
        // The device timer drifts against the host clock (tens of ppm): re-tie them after every
        // window while the device is idle (trace only; ~50 us).
        clock_offset_ = mailbox_->calibrate_clock(stream, 4);
    }
    // The window is closed; its outputs are wrong if the executor failed during it.
    require_executor();
}

void M5OffloadExperts::abandon_window(cudaStream_t stream) noexcept {
    if (!open_) { return; }
    try {
        end_window(stream);
    } catch (...) {
        close_stream();
        open_ = false;
    }
}

void M5OffloadExperts::run_peer_share(std::int32_t layer, const Tensor& x, const Tensor& ids,
                                      const Tensor& weights, Tensor& partial, WorkspaceArena& work,
                                      cudaStream_t stream) {
    if (!split_on_peer_ || layer < 0 || layer >= layers_) {
        throw std::logic_error("Mistral 5 offload experts: no rank 1 miss-split share");
    }
    const std::int32_t T = x.ne[1];
    // The same rule on the same routing and residency as rank 0's publish (both mirrors take the
    // same updates at every begin_window), so rank 1 computes exactly the experts the host skips.
    ops::host::select_device_share(stream, T, kTopK, static_cast<const std::int32_t*>(ids.data),
                                   peer_.mirror + static_cast<std::size_t>(layer) * kExperts,
                                   kExperts, options_.split,
                                   ops::host::HostMoeDeviceShare{.reads       = peer_.reads,
                                                                 .picks       = peer_.picks,
                                                                 .stage_table = peer_.stage_table,
                                                                 .live        = split_live_[1]});
    const ops::Relu2SlotPool pool = slot_pool(peer_.staging, planar_strides(), kMissSplitSlots);
    ops::moe_relu2_pick_copy(peer_.picks, peer_.picks + kMissSplitSlots,
                             banks_[static_cast<std::size_t>(layer)].bank, pool, kPickCopyBlocks,
                             stream);
    const Tensor table(peer_.stage_table, DType::I32, {kExperts});
    const ops::Relu2SlotsLayer view = slots_layer(table);
    const Tensor reads(peer_.reads, DType::I32, {kTopK, T});
    auto scope = work.scope();
    WorkspaceArena scratch(
        work.alloc_bytes(ops::moe_slots_relu2_workspace_bytes(ops::kMoeM5Nano, T)));
    ops::moe_slots_relu2(x, reads, weights, view, pool, ops::MoeSlotsOutput::Accumulate, partial,
                         scratch, stream);
}

// ---- M5OffloadPeerExperts ------------------------------------------------------------------

void M5OffloadPeerExperts::run(std::int32_t layer, const M5ExpertBank& bank, const Tensor& x,
                               const Tensor& ids, const Tensor& weights, Tensor& partial,
                               WorkspaceArena& work, cudaStream_t stream) {
    require_operands(x, ids, weights, partial);
    if (layer < 0 || layer >= layers_) {
        throw std::invalid_argument("Mistral 5 offload experts (rank 1): layer out of range");
    }
    const Tensor table(memory_.table + static_cast<std::size_t>(layer) * kExperts, DType::I32,
                       {kExperts});
    const ops::Relu2SlotsLayer view = slots_layer(table);
    const std::int32_t T            = x.ne[1];
    if (owner_ != nullptr && owner_->streams_call(layer, T)) {
        // A wide prefill call: rank 1 streams its partition into its own ring.
        owner_->run_peer_streamed(layer, bank, x, ids, weights, partial, work, stream);
        return;
    }
    const ops::Relu2SlotPool pool =
        slot_pool(memory_.pool, M5OffloadExperts::pool_strides(), layers_ * slots_per_layer_);
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(ops::moe_slots_relu2_workspace_bytes(
        ops::kMoeM5Nano, std::min<std::int32_t>(T, ops::kMoeSlotsMaxTokens))));
    for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
        const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
        Tensor out               = partial.slice(1, begin, count);
        ops::moe_slots_relu2(x.slice(1, begin, count), ids.slice(1, begin, count),
                             weights.slice(1, begin, count), view, pool, ops::MoeSlotsOutput::Store,
                             out, scratch, stream);
    }
    // A decode call's miss-split share computed here instead of rank 0 (rank balance).
    if (owner_ != nullptr && owner_->peer_shares() && !owner_->on_device(layer) &&
        T <= ops::kMoeSlotsMaxTokens) {
        owner_->run_peer_share(layer, x, ids, weights, partial, work, stream);
    }
}

void M5OffloadExperts::finish_trace() {
    const auto records = mailbox_->trace();
    std::vector<std::int64_t> seen(static_cast<std::size_t>(layers_), 0);
    for (const auto& r : records) {
        window_.cpu_us += 1e-3 * static_cast<double>(r.done_ns - r.seen_ns);
        window_.cpu_experts += r.experts;
        if (r.layer >= 0 && r.layer < layers_ && seen[static_cast<std::size_t>(r.layer)] == 0) {
            seen[static_cast<std::size_t>(r.layer)] = r.seen_ns;
        }
    }
    if (kind_ == M5Window::Decode) {
        for (std::int32_t l = 0; l < layers_; ++l) {
            const volatile std::uint64_t* s = mailbox_->gpu_stamps(l);
            const auto pub = static_cast<std::int64_t>(s[ops::host::kStampPublish]);
            const auto dev = static_cast<std::int64_t>(s[ops::host::kStampDevice]);
            const auto acc = static_cast<std::int64_t>(s[ops::host::kStampAccumulate]);
            if (pub == 0 || dev < pub || acc < dev) { continue; }
            window_.gpu_resident_us += 1e-3 * static_cast<double>(dev - pub);
            window_.gpu_wait_us += 1e-3 * static_cast<double>(acc - dev);
            if (seen[static_cast<std::size_t>(l)] != 0) {
                window_.doorbell_us +=
                    1e-3 *
                    static_cast<double>(seen[static_cast<std::size_t>(l)] - (pub + clock_offset_));
                if (flag_seen_ns_[static_cast<std::size_t>(l)] != 0) {
                    window_.bell_after_flag_us +=
                        1e-3 * static_cast<double>(seen[static_cast<std::size_t>(l)] -
                                                   flag_seen_ns_[static_cast<std::size_t>(l)]);
                }
            }
        }
    }
    std::fprintf(trace_, "{\"window\":%" PRId64 ",\"kind\":\"%s\",", windows_++,
                 window_name(window_.kind));
    write_stats(trace_, window_, 1.0);
    std::fprintf(trace_, "}\n");
    if (kind_ == M5Window::Decode) {
        add(decode_sum_, window_);
        ++decode_windows_;
    }
    if ((windows_ & 63) == 0) { std::fflush(trace_); }
}

} // namespace ninfer::models::mistral5::execution
