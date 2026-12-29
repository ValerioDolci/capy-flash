#include "models/qwen3_5/execution/qwen4_experts.h"
#include "artifact/materializer.h"
#include "models/qwen3_5/qwen4_layer_profile.h"
#include <sstream>
#include <fstream>

#include "core/device.h"
#include "core/device_scope.h"
#include "core/settled_copy.h"
#include "ninfer/ops/moe_bank.h"
#include "ninfer/ops/moe_grouped.h"
#include "ninfer/ops/moe_slots.h"
#include "ops/moe_slots_gguf/launch.h"
#include "ops/host_moe/host_moe_mailbox.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <span>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <numeric>
#include <thread>
#include <cinttypes>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5::execution {
namespace {

constexpr std::int32_t kExperts        = 512;
constexpr std::int32_t kTopK           = ops::kMoeFlashNext.top_k;
constexpr std::int32_t kHidden         = ops::kMoeFlashNext.hidden;
constexpr std::int32_t kInter          = ops::kMoeFlashNext.intermediate;
constexpr std::int32_t kGateUpDivisors = 2 * kExperts;
// Routing-log room of a later (MTP) layer beyond one call of the widest kind: a prompt window logs
// its chunk's call (<= prompt_tokens columns) and then one column per draft (<= 5); a decode window
// its alignment call ((K+1) x B <= 8 columns) and the AR drafts ((K-1) x B <= 8).
constexpr std::int32_t kExtraLayerLogTokens = 2 * ops::kMoeSlotsMaxTokens;
// Calls of a later (MTP) layer per window: one chunk or alignment call and up to 5 drafts (with
// margin; the expert trace keeps one record per call).
constexpr std::int64_t kExtraLayerCalls = 8;
// Exclusive tier: a decode swap into a full lane can cost a write-back as well as a fill, so a
// candidate's decayed frequency must reach ratio x the victim's score + gain
// (PolicyConfig::hysteresis_ratio / hysteresis_gain): the two ends of the ranking do not trade
// places on noise.
constexpr double kExclusiveHysteresisRatio = 1.25;
constexpr double kExclusiveHysteresisGain  = 1.5;
// moe_bank_capped_swiglu switches its accumulation order at 48 tokens (include/ninfer/ops/
// moe_bank.h): calls of up to 47 tokens take the narrow route, whose bits differ from a wider
// call's. A column group narrower than that would compute different bits than one whole call.
constexpr std::int32_t kA16WideMinColumns = 48;

Tensor divisor_tensor(const float* data, std::int32_t count) {
    return Tensor(const_cast<float*>(data), DType::FP32, {count});
}

ops::MoeSlotsLayer slots_layer(const Qwen4ExpertBank& bank, const float* gate_up_divisors,
                               const float* down_divisors, const Tensor& table) {
    return ops::MoeSlotsLayer{.geometry         = ops::kMoeFlashNext,
                              .slot_table       = table,
                              .gate_up_divisors = divisor_tensor(gate_up_divisors, kGateUpDivisors),
                              .down_divisors    = divisor_tensor(down_divisors, kExperts),
                              .gate_up_input_divisor = bank.gate_up_input_divisor,
                              .down_input_divisor    = bank.down_input_divisor};
}

void require_operands(const Tensor& x, const Tensor& ids, const Tensor& weights,
                      const Tensor& partial) {
    const std::int32_t T = x.ne[1];
    if (x.dtype != DType::BF16 || x.ne[0] != kHidden || ids.dtype != DType::I32 ||
        ids.ne[0] != kTopK || ids.ne[1] != T || weights.dtype != DType::FP32 ||
        weights.ne[0] != kTopK || weights.ne[1] != T || partial.dtype != DType::FP32 ||
        partial.ne[0] != kHidden || partial.ne[1] != T || T <= 0) {
        throw std::invalid_argument("Qwen4Exp routed experts: operands must be x [2560,T], "
                                    "ids/weights [10,T] and an FP32 [2560,T] partial");
    }
}

// The host executor reads the bank in place: per layer the gate|up matrix [512*1280, 2560] and
// the down matrix [512*2560, 640], each expert a contiguous row block (the bank's plane strides
// must equal the expert plane sizes).
ops::host::HostExpertLayer host_layer(const Qwen4ExpertBank& bank) {
    const ops::MoeSlotPool& b = bank.bank;
    if (b.gate_up_codes.stride != ops::kMoeFlashNext.gate_up_code_bytes() ||
        b.gate_up_scales.stride != ops::kMoeFlashNext.gate_up_scale_bytes() ||
        b.down_codes.stride != ops::kMoeFlashNext.down_code_bytes() ||
        b.down_scales.stride != ops::kMoeFlashNext.down_scale_bytes() || b.slots != kExperts) {
        throw std::invalid_argument("Qwen4Exp expert bank is not a contiguous stacked bank");
    }
    ops::host::HostExpertLayer layer;
    layer.gate_up = ops::host::Nvfp4Plane{
        .codes            = static_cast<const std::uint8_t*>(b.gate_up_codes.base),
        .scales           = static_cast<const std::uint8_t*>(b.gate_up_scales.base),
        .divisors         = bank.gate_up_divisors,
        .rows             = static_cast<std::int64_t>(kExperts) * 2 * kInter,
        .k                = kHidden,
        .rows_per_divisor = kInter,
    };
    layer.down = ops::host::Nvfp4Plane{
        .codes            = static_cast<const std::uint8_t*>(b.down_codes.base),
        .scales           = static_cast<const std::uint8_t*>(b.down_scales.base),
        .divisors         = bank.down_divisors,
        .rows             = static_cast<std::int64_t>(kExperts) * kHidden,
        .k                = kInter,
        .rows_per_divisor = kHidden,
    };
    layer.experts               = kExperts;
    layer.hidden                = kHidden;
    layer.intermediate          = kInter;
    layer.gate_up_input_divisor = bank.gate_up_input_divisor; // W4A4 emulation only
    layer.down_input_divisor    = bank.down_input_divisor;
    return layer;
}

// A ggml block bank for the host executor (formats share the ggml type ids).
ops::host::HostExpertLayer host_gguf_layer(const Qwen4ExpertBank& bank) {
    ops::host::HostExpertLayer layer;
    layer.format                 = ops::host::HostExpertFormat::Gguf;
    layer.gguf.gate_up           = static_cast<ops::host::gguf::WeightFormat>(bank.gguf_gate_up);
    layer.gguf.down              = static_cast<ops::host::gguf::WeightFormat>(bank.gguf_down);
    layer.gguf.gate_up_rows      = reinterpret_cast<const std::uint8_t*>(bank.gguf_gate_up_rows);
    layer.gguf.down_rows         = reinterpret_cast<const std::uint8_t*>(bank.gguf_down_rows);
    layer.gguf.gate_up_row_bytes = static_cast<std::size_t>(bank.gguf_gate_up_row_bytes);
    layer.gguf.down_row_bytes    = static_cast<std::size_t>(bank.gguf_down_row_bytes);
    layer.experts                = kExperts;
    layer.hidden                 = kHidden;
    layer.intermediate           = kInter;
    return layer;
}

// The GGUF Op view of a layer: device slots (blob form) or the host bank read in place (planar).
ops::MoeGgufLayer gguf_view(const Tensor& table, const Qwen4ExpertBank& bank, std::int32_t slots,
                            const std::int64_t* slot_offset, const std::byte* base) {
    ops::MoeGgufLayer v;
    v.slot_table     = table;
    v.slots          = slots;
    v.slot_offset    = slot_offset;
    v.base           = base;
    v.gate_up_base   = bank.gguf_gate_up_rows;
    v.down_base      = bank.gguf_down_rows;
    v.gate_up_format = bank.gguf_gate_up;
    v.down_format    = bank.gguf_down;
    return v;
}

// Partial of the experts `view` holds, for any T: decode widths through moe_slots_gguf, wider
// calls grouped by expert (moe_grouped_gguf).
void gguf_partial(const Tensor& x, const Tensor& ids, const Tensor& weights,
                  const ops::MoeGgufLayer& view, Tensor& partial, WorkspaceArena& work,
                  cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    auto scope           = work.scope();
    if (T <= ops::kMoeSlotsMaxTokens) {
        WorkspaceArena scratch(work.alloc_bytes(ops::moe_slots_gguf_workspace_bytes(T)));
        ops::moe_slots_gguf(x, ids, weights, view, ops::MoeSlotsOutput::Store, partial, scratch,
                            stream);
    } else {
        WorkspaceArena scratch(work.alloc_bytes(ops::moe_grouped_gguf_workspace_bytes(T)));
        ops::moe_grouped_gguf(x, ids, weights, view, partial, scratch, stream);
    }
}

// T62 for ggml block banks: a prompt chunk's partial in the published column groups, each reported
// as soon as it is enqueued so that its exchange overlaps the next group's experts (as run_nvfp4
// does). A group is rounded up to whole pieces of moe_grouped_gguf, which are independent: the same
// bits as one call. Without it the whole partial leaves after the last group, and at every MoE
// layer of the chunk both GPUs wait for the exchange. A tail too short for the grouped kernel
// joins the group before it.
void gguf_partial_grouped(const Tensor& x, const Tensor& ids, const Tensor& weights,
                          const ops::MoeGgufLayer& view, Tensor& partial, WorkspaceArena& work,
                          cudaStream_t stream) {
    Qwen4ColumnGroups* groups = qwen4_column_groups;
    const std::int32_t T      = x.ne[1];
    const std::int32_t unit   = ops::detail::kGgufGroupedChunkColumns;
    const std::int32_t G      = groups != nullptr && groups->group_columns > 0
                                    ? (groups->group_columns + unit - 1) / unit * unit
                                    : 0;
    if (G <= 0 || T <= G || T <= ops::kMoeSlotsMaxTokens || groups->done != 0) {
        gguf_partial(x, ids, weights, view, partial, work, stream);
        return;
    }
    for (std::int32_t first = 0; first < T;) {
        std::int32_t n = std::min(G, T - first);
        if (T - first - n <= ops::kMoeSlotsMaxTokens) { n = T - first; }
        Tensor out = partial.slice(1, first, n);
        gguf_partial(x.slice(1, first, n), ids.slice(1, first, n), weights.slice(1, first, n), view,
                     out, work, stream);
        first += n;
        if (first < T) {
            groups->ready(first - n, n);
            groups->done = first;
        }
    }
}

const char* window_name(Qwen4Window kind) {
    return kind == Qwen4Window::Decode ? "decode" : "prompt";
}

void add(Qwen4OffloadWindowStats& sum, const Qwen4OffloadWindowStats& w) {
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

void write_stats(std::FILE* f, const Qwen4OffloadWindowStats& w, double n) {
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

std::size_t partial_bytes(const ops::MoeGeometry& g, std::int32_t columns) {
    return static_cast<std::size_t>(g.hidden) * static_cast<std::size_t>(columns) * sizeof(float) +
           kAllocSlack;
}
} // namespace

std::size_t Qwen4RoutedExperts::workspace_bytes(const ops::MoeGeometry& g, std::int32_t tokens,
                                                bool a16) {
    if (a16) {
        return ops::moe_bank_capped_swiglu_workspace_bytes(g.top_k, g.intermediate, g.hidden,
                                                           std::max<std::int32_t>(tokens, 1)) +
               kAllocSlack;
    }
    const std::int32_t T = std::clamp<std::int32_t>(tokens, 1, ops::kMoeSlotsMaxTokens);
    const std::size_t slots =
        2 * (ops::moe_slots_nvfp4_workspace_bytes(g, T) + kAllocSlack) + partial_bytes(g, T);
    // Wider calls may run grouped (Qwen4OffloadExperts::stream_call, Qwen4ResidentExperts).
    const std::size_t grouped =
        tokens > ops::kMoeSlotsMaxTokens
            ? ops::moe_grouped_nvfp4_workspace_bytes(g, tokens) + kAllocSlack
            : 0;
    if (g != ops::kMoeFlashNext) { return std::max(slots, grouped); }
    // ggml block banks (Flash-Next only): the GGUF Ops of the same widths.
    const std::size_t gguf_slots =
        ops::moe_slots_gguf_workspace_bytes(T) + kAllocSlack + partial_bytes(g, T);
    if (tokens <= ops::kMoeSlotsMaxTokens) { return std::max(slots, gguf_slots); }
    return std::max(
        {slots, gguf_slots, grouped, ops::moe_grouped_gguf_workspace_bytes(tokens) + kAllocSlack});
}

std::size_t Qwen4RoutedExperts::routed_workspace_bytes(const ops::MoeGeometry& g,
                                                       std::int32_t tokens) {
    if (tokens > ops::kMoeSlotsMaxTokens) { return 0; }
    const std::int32_t T = std::max<std::int32_t>(tokens, 1);
    return ops::moe_slots_nvfp4_workspace_bytes(g, T) + kAllocSlack + partial_bytes(g, T);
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

Qwen4OffloadOptions::Qwen4OffloadOptions(const RoutedExpertOptions& experts)
    : cpu_threads(static_cast<std::int32_t>(experts.cpu_threads)), cpus(experts.cpus),
      exclusive_layers(experts.exclusive_layers), gguf_hybrid_cost(experts.gguf_hybrid_cost),
      insert_cap(static_cast<std::int32_t>(experts.insert_cap)),
      admit_threshold(experts.admit_threshold), half_life_tokens(experts.half_life_tokens),
      evict_tau_windows(experts.evict_tau_windows), split(host_miss_split(experts.miss_split)),
      split_calibrate(experts.miss_split.mode == MissSplitMode::Auto &&
                      experts.miss_split.calibrate),
      stream_min_tokens(static_cast<std::int32_t>(experts.stream_min_tokens)),
      stream_ring_slots(static_cast<std::int32_t>(experts.stream_ring_slots)),
      gguf_stream_min_tokens(static_cast<std::int32_t>(experts.gguf_stream_min_tokens)),
      stream_cpu_tail(experts.stream_cpu_tail), stream_cpu_expert_us(experts.stream_cpu_expert_us),
      stream_cpu_token_us(experts.stream_cpu_token_us), stream_link_us(experts.stream_link_us),
      stream_cpu_max_tokens(static_cast<std::int32_t>(experts.stream_cpu_max_tokens)),
      warm_start(experts.warm_start) {}

bool staged_miss_split(const RoutedExpertOptions& experts) noexcept {
    return experts.miss_split.mode != MissSplitMode::Off;
}

// ---- Qwen4MappedExperts ------------------------------------------------------------------------

void Qwen4MappedExperts::run(std::int32_t, const Qwen4ExpertBank& bank, const Tensor& x,
                             const Tensor& ids, const Tensor& weights, Tensor& partial,
                             WorkspaceArena& work, cudaStream_t stream) {
    require_operands(x, ids, weights, partial);
    if (bank.gguf) {
        // The host bank read in place (planar form, slot = expert through the table).
        gguf_partial(x, ids, weights, gguf_view(table_, bank, kExperts, nullptr, nullptr), partial,
                     work, stream);
        return;
    }
    // The stacked divisor planes live in the host-mapped bank; the expert kernel reads the words
    // of the experts it runs in place (a few bytes per expert over PCIe).
    const ops::MoeSlotsLayer layer =
        slots_layer(bank, bank.gate_up_divisors, bank.down_divisors, table_);
    const std::int32_t T = x.ne[1];
    // The expert Op's scratch is a sub-arena: its output (in `work`) must not overlap it.
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(workspace_bytes(ops::kMoeFlashNext, T)));
    for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
        const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
        Tensor out               = partial.slice(1, begin, count);
        ops::moe_slots_nvfp4(x.slice(1, begin, count), ids.slice(1, begin, count),
                             weights.slice(1, begin, count), layer, bank.bank,
                             ops::MoeSlotsOutput::Store, out, scratch, stream);
    }
}

// ---- Qwen4ResidentExperts ----------------------------------------------------------------------

namespace {

std::array<std::int64_t, 4> plane_bytes(const ops::MoeGeometry& g) {
    return {g.gate_up_code_bytes(), g.gate_up_scale_bytes(), g.down_code_bytes(),
            g.down_scale_bytes()};
}

constexpr std::uint64_t align256(std::uint64_t value) { return (value + 255) / 256 * 256; }

// The stacked NVFP4 parents of `held` experts: gate|up [held * 2I, H] with one divisor per gate and
// per up, down [held * H, I] with one per expert (the bank layout of the converter's recipes).
std::array<WeightGeometry, 2> a16_geometries(const ops::MoeGeometry& g, std::uint64_t held) {
    const std::uint64_t h = static_cast<std::uint64_t>(g.hidden);
    const std::uint64_t i = static_cast<std::uint64_t>(g.intermediate);
    const std::array<std::uint64_t, 2> gate_up{held * 2 * i, h}, down{held * h, i};
    return {weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, gate_up, 2 * held),
            weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, down, held)};
}

// Copies rows [first_row, first_row + rows) of the stacked parent `from` (their codes, swizzled
// scales and divisor words) into the complete parent `to` of `rows` rows, on `stream`.
void copy_row_block(const WeightParent& from, std::uint64_t first_row, const WeightParent& to,
                    cudaStream_t stream) {
    const WeightGeometry& a  = from.geometry;
    const WeightGeometry& b  = to.geometry;
    const std::uint64_t rows = b.shape.front();
    if (a.format != QType::NVFP4 || a.layout != QuantLayout::BlockScaleK16M128x4 ||
        a.shape.size() != 2 || a.shape[1] != b.shape[1] ||
        a.rows_per_divisor() != b.rows_per_divisor() || first_row + rows > a.shape.front() ||
        a.code_bytes_per_row != b.code_bytes_per_row ||
        a.scale_bytes_per_row != b.scale_bytes_per_row || first_row % 128 ||
        first_row % a.rows_per_divisor()) {
        throw std::invalid_argument(
            "Qwen4Exp resident experts: an A16 bank is not a stacked NVFP4 parent of the geometry");
    }
    const auto copy = [&](std::uint64_t to_offset, std::uint64_t from_offset, std::uint64_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(const_cast<std::byte*>(to.data) + to_offset,
                                   from.data + from_offset, bytes, cudaMemcpyDefault, stream));
    };
    copy(0, first_row * a.code_bytes_per_row, rows * a.code_bytes_per_row);
    copy(b.scale_offset, a.scale_offset + first_row * a.scale_bytes_per_row,
         rows * a.scale_bytes_per_row);
    copy(b.divisor_offset, a.divisor_offset + first_row / a.rows_per_divisor() * 4,
         rows / a.rows_per_divisor() * 4);
}

} // namespace

std::uint64_t Qwen4ResidentExperts::a16_bytes(const ops::MoeGeometry& geometry,
                                              std::int32_t ranks) {
    if (ranks < 1 || geometry.experts % ranks != 0) {
        throw std::invalid_argument(
            "Qwen4Exp resident experts: A16 banks split the experts evenly between the GPUs");
    }
    const auto parents =
        a16_geometries(geometry, static_cast<std::uint64_t>(geometry.experts / ranks));
    return align256(parents[0].bytes) + parents[1].bytes;
}

std::int32_t Qwen4ResidentExperts::slots_per_layer(const ops::MoeGeometry& geometry,
                                                   std::int32_t ranks) {
    if (ranks < 1) { throw std::invalid_argument("Qwen4Exp resident experts: ranks < 1"); }
    return (geometry.experts + ranks - 1) / ranks;
}

std::array<std::int64_t, 4> Qwen4ResidentExperts::pool_plane_bytes(const ops::MoeGeometry& geometry,
                                                                   std::int32_t layers,
                                                                   std::int32_t ranks) {
    const std::int64_t slots = static_cast<std::int64_t>(layers) * slots_per_layer(geometry, ranks);
    std::array<std::int64_t, 4> out = plane_bytes(geometry);
    for (auto& bytes : out) { bytes *= slots; }
    return out;
}

Qwen4ResidentExperts::Qwen4ResidentExperts(const ops::MoeGeometry& geometry,
                                           std::span<const Qwen4ExpertBank> banks,
                                           DeviceMemory memory, Qwen4HostLayers host_layers,
                                           std::int32_t rank, std::int32_t ranks,
                                           cudaStream_t stream)
    : geometry_(geometry), memory_(memory), layers_(static_cast<std::int32_t>(banks.size())),
      slots_(slots_per_layer(geometry, ranks)) {
    if (!ops::moe_geometry_registered(geometry)) {
        throw std::invalid_argument("Qwen4Exp resident experts: unregistered expert geometry");
    }
    if (rank < 0 || rank >= ranks || layers_ < 1 || memory_.divisors == nullptr ||
        memory_.table.dtype != DType::I32 || memory_.table.numel() != geometry.experts ||
        std::any_of(
            memory_.pool.begin(), memory_.pool.end(),
            [](const std::byte* p) { return p == nullptr; })) {
        throw std::invalid_argument("Qwen4Exp resident experts: device memory is missing");
    }
    const std::array<std::int64_t, 4> bytes = plane_bytes(geometry);
    const std::int32_t E                    = geometry.experts;
    // This rank's experts e = rank, rank + ranks, ...: one strided copy per plane and layer.
    const auto held          = static_cast<std::size_t>((E - rank + ranks - 1) / ranks);
    std::int32_t pool_layers = 0;
    std::size_t a16_regions  = 0;
    pool_index_.assign(static_cast<std::size_t>(layers_), -1);
    a16_.resize(static_cast<std::size_t>(layers_));
    for (std::int32_t l = 0; l < layers_; ++l) {
        const Qwen4ExpertBank& bank = banks[static_cast<std::size_t>(l)];
        const bool host             = host_layers.contains(l);
        if (host && !bank.a16) {
            throw std::invalid_argument("Qwen4Exp resident experts: host layer " +
                                        std::to_string(l) + " is not an A16 bank");
        }
        if (bank.a16) {
            // This rank's contiguous experts: two complete parents in the layer's region, which the
            // host layers share.
            if (!host || l == host_layers.first) { ++a16_regions; }
            const std::size_t index = a16_regions - 1;
            if (bank.gguf || bank.gate_up_parent == nullptr || bank.down_parent == nullptr ||
                index >= memory_.a16.size() || memory_.a16[index] == nullptr) {
                throw std::invalid_argument("Qwen4Exp resident experts: A16 layer " +
                                            std::to_string(l) + " has no bank or device region");
            }
            const std::uint64_t share = static_cast<std::uint64_t>(E / ranks);
            (void)a16_bytes(geometry, ranks); // E divisible by ranks
            const auto parents  = a16_geometries(geometry, share);
            auto layer          = std::make_unique<A16Layer>();
            layer->first_expert = rank * (E / ranks);
            // The first rows of this rank's experts in the stored parents.
            const auto first = static_cast<std::uint64_t>(layer->first_expert);
            const std::uint64_t gate_up_at =
                first * 2 * static_cast<std::uint64_t>(geometry.intermediate);
            const std::uint64_t down_at = first * static_cast<std::uint64_t>(geometry.hidden);
            // Views this rank's experts from these rows of the bank's parents.
            const auto view = [&](A16Bank& b, std::uint64_t gate_up_row, std::uint64_t down_row) {
                const auto rows = [](const WeightParent& parent, const auto& shape,
                                     std::uint64_t row) {
                    return WeightView{
                        shape,
                        {WeightRegion{&parent, row * shape[1], (row + shape[0]) * shape[1]}}};
                };
                b.gate_up_view = rows(b.gate_up, parents[0].shape, gate_up_row);
                b.down_view    = rows(b.down, parents[1].shape, down_row);
            };
            A16Bank& device = layer->device;
            device.gate_up  = WeightParent{.geometry = parents[0], .data = memory_.a16[index]};
            device.down     = WeightParent{.geometry = parents[1],
                                           .data     = memory_.a16[index] + align256(parents[0].bytes)};
            view(device, 0, 0);
            if (host) {
                A16Bank& stored = layer->host.emplace();
                stored.gate_up  = *bank.gate_up_parent;
                stored.down     = *bank.down_parent;
                if (!expert_cache::pinned_host_memory(stored.gate_up.data) ||
                    !expert_cache::pinned_host_memory(stored.down.data)) {
                    throw std::invalid_argument(
                        "Qwen4Exp resident experts: the bank of host layer " + std::to_string(l) +
                        " is not page-locked");
                }
                view(stored, gate_up_at, down_at);
            } else {
                copy_row_block(*bank.gate_up_parent, gate_up_at, device.gate_up, stream);
                copy_row_block(*bank.down_parent, down_at, device.down, stream);
            }
            a16_[static_cast<std::size_t>(l)] = std::move(layer);
            continue;
        }
        pool_index_[static_cast<std::size_t>(l)] = pool_layers;
        const ops::MoeSlotPool& b                = bank.bank;
        const std::array<const ops::MoeSlotPlane*, 4> source{&b.gate_up_codes, &b.gate_up_scales,
                                                             &b.down_codes, &b.down_scales};
        if (bank.gguf || b.slots != E || bank.gate_up_divisors == nullptr ||
            bank.down_divisors == nullptr) {
            throw std::invalid_argument("Qwen4Exp resident experts: layer " + std::to_string(l) +
                                        " is not an NVFP4 bank of " + std::to_string(E) +
                                        " experts with weight divisors");
        }
        for (std::size_t q = 0; q < 4; ++q) {
            const auto width = static_cast<std::size_t>(bytes[q]);
            if (source[q]->stride != bytes[q]) {
                throw std::invalid_argument("Qwen4Exp resident experts: layer " +
                                            std::to_string(l) + " bank is not expert-contiguous");
            }
            std::byte* destination = memory_.pool[q] + static_cast<std::size_t>(pool_layers) *
                                                           static_cast<std::size_t>(slots_) * width;
            const auto* from = static_cast<const std::byte*>(source[q]->base) +
                               static_cast<std::size_t>(rank) * width;
            CUDA_CHECK(cudaMemcpy2DAsync(destination, width, from,
                                         static_cast<std::size_t>(ranks) * width, width, held,
                                         cudaMemcpyDefault, stream));
        }
        float* divisors = memory_.divisors + static_cast<std::size_t>(l) * 3 * E;
        CUDA_CHECK(cudaMemcpyAsync(divisors, bank.gate_up_divisors, sizeof(float) * 2 * E,
                                   cudaMemcpyDefault, stream));
        CUDA_CHECK(cudaMemcpyAsync(divisors + 2 * E, bank.down_divisors, sizeof(float) * E,
                                   cudaMemcpyDefault, stream));
        ++pool_layers;
    }
    std::vector<std::int32_t> table(static_cast<std::size_t>(E));
    for (std::int32_t e = 0; e < E; ++e) {
        table[static_cast<std::size_t>(e)] = e % ranks == rank ? e / ranks : -1;
    }
    CUDA_CHECK(cudaMemcpyAsync(memory_.table.data, table.data(), memory_.table.bytes(),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4ResidentExperts::run(std::int32_t layer, const Qwen4ExpertBank& bank, const Tensor& x,
                               const Tensor& ids, const Tensor& weights, Tensor& partial,
                               WorkspaceArena& work, cudaStream_t stream) {
    const ops::MoeGeometry& g = geometry_;
    const std::int32_t T      = x.ne[1];
    if (x.dtype != DType::BF16 || x.ne[0] != g.hidden || ids.ne[0] != g.top_k || ids.ne[1] != T ||
        weights.ne[0] != g.top_k || weights.ne[1] != T || partial.dtype != DType::FP32 ||
        partial.ne[0] != g.hidden || partial.ne[1] != T || T <= 0) {
        throw std::invalid_argument("Qwen4Exp resident experts: operands must be x [H,T], "
                                    "ids/weights [K,T] and an FP32 [H,T] partial");
    }
    if (layer < 0 || layer >= layers_) {
        throw std::out_of_range("Qwen4Exp resident experts: layer out of range");
    }
    if (const A16Layer* a16 = a16_[static_cast<std::size_t>(layer)].get()) {
        auto scope = work.scope();
        WorkspaceArena scratch(work.alloc_bytes(
            ops::moe_bank_capped_swiglu_workspace_bytes(g.top_k, g.intermediate, g.hidden, T)));
        const ops::MoeBank bank{a16->device.gate_up_view, a16->device.down_view, a16->first_expert};
        if (a16->host) {
            ops::moe_bank_copy_routed(
                ids, {a16->host->gate_up_view, a16->host->down_view, a16->first_expert}, bank,
                stream);
        }
        Qwen4ColumnGroups* groups = qwen4_column_groups;
        const std::int32_t G      = groups != nullptr ? groups->group_columns : 0;
        if (G >= kA16WideMinColumns && T > G && groups->done == 0 &&
            (T % G == 0 || T % G >= kA16WideMinColumns)) {
            // In column groups, each reported as soon as its call is enqueued (its exchange
            // overlaps the later groups' compute); a group's columns keep one whole call's bits
            // (the op's wide route splits its tokens into independent passes, and a tail narrower
            // than the route's 48-token minimum would take the narrow route and change bits, so
            // such a chunk stays one call and reports nothing).
            for (std::int32_t begin = 0; begin < T; begin += G) {
                const std::int32_t count = std::min(G, T - begin);
                Tensor out               = partial.slice(1, begin, count);
                ops::moe_bank_capped_swiglu(x.slice(1, begin, count), ids.slice(1, begin, count),
                                            weights.slice(1, begin, count), bank,
                                            ops::CappedSwiglu{kQwen4SwigluCap, kQwen4SwigluCap},
                                            ops::MoeBankOutput::Store, out, scratch, stream);
                const std::int32_t end = begin + count;
                if (end < T) {
                    groups->ready(groups->done, end - groups->done);
                    groups->done = end;
                }
            }
            return;
        }
        ops::moe_bank_capped_swiglu(x, ids, weights, bank,
                                    ops::CappedSwiglu{kQwen4SwigluCap, kQwen4SwigluCap},
                                    ops::MoeBankOutput::Store, partial, scratch, stream);
        return;
    }
    const std::array<std::int64_t, 4> bytes = plane_bytes(g);
    const auto first =
        static_cast<std::int64_t>(pool_index_[static_cast<std::size_t>(layer)]) * slots_;
    const ops::MoeSlotPool pool{
        .gate_up_codes  = {memory_.pool[0] + first * bytes[0], bytes[0]},
        .gate_up_scales = {memory_.pool[1] + first * bytes[1], bytes[1]},
        .down_codes     = {memory_.pool[2] + first * bytes[2], bytes[2]},
        .down_scales    = {memory_.pool[3] + first * bytes[3], bytes[3]},
        .slots          = slots_,
    };
    float* divisors = memory_.divisors + static_cast<std::size_t>(layer) * 3 * g.experts;
    const ops::MoeSlotsLayer view{.geometry         = g,
                                  .slot_table       = memory_.table,
                                  .gate_up_divisors = divisor_tensor(divisors, 2 * g.experts),
                                  .down_divisors =
                                      divisor_tensor(divisors + 2 * g.experts, g.experts),
                                  .gate_up_input_divisor = bank.gate_up_input_divisor,
                                  .down_input_divisor    = bank.down_input_divisor};
    auto scope = work.scope();
    if (T < kQwen4ResidentGroupedColumns) {
        WorkspaceArena scratch(work.alloc_bytes(
            ops::moe_slots_nvfp4_workspace_bytes(g, std::min(T, ops::kMoeSlotsMaxTokens))));
        for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
            const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
            Tensor out               = partial.slice(1, begin, count);
            ops::moe_slots_nvfp4(x.slice(1, begin, count), ids.slice(1, begin, count),
                                 weights.slice(1, begin, count), view, pool,
                                 ops::MoeSlotsOutput::Store, out, scratch, stream);
        }
        return;
    }
    WorkspaceArena scratch(work.alloc_bytes(ops::moe_grouped_nvfp4_workspace_bytes(g, T)));
    Qwen4ColumnGroups* groups = qwen4_column_groups;
    const std::int32_t G      = groups != nullptr ? groups->group_columns : 0;
    if (G > 0 && T > G && groups->done == 0) {
        // In column groups, each reported as soon as its last piece is enqueued (its exchange
        // overlaps the later pieces); groups are whole pieces: the same bits as one call.
        ops::moe_grouped_nvfp4(x, ids, weights, view, pool, partial, scratch, stream,
                               [&](std::int32_t begin, std::int32_t n) {
                                   const std::int32_t end = begin + n;
                                   if (end < T && end % G == 0) {
                                       groups->ready(groups->done, end - groups->done);
                                       groups->done = end;
                                   }
                               });
        return;
    }
    ops::moe_grouped_nvfp4(x, ids, weights, view, pool, partial, scratch, stream);
}

// ---- Qwen4OffloadExperts -----------------------------------------------------------------------

namespace {

std::array<std::int64_t, 4> planar_strides() {
    return {ops::kMoeFlashNext.gate_up_code_bytes(), ops::kMoeFlashNext.gate_up_scale_bytes(),
            ops::kMoeFlashNext.down_code_bytes(), ops::kMoeFlashNext.down_scale_bytes()};
}

ops::MoeSlotPool slot_pool(const std::array<std::byte*, 4>& base,
                           const std::array<std::int64_t, 4>& stride, std::int32_t slots) {
    return ops::MoeSlotPool{
        .gate_up_codes  = {base[0], stride[0]},
        .gate_up_scales = {base[1], stride[1]},
        .down_codes     = {base[2], stride[2]},
        .down_scales    = {base[3], stride[3]},
        .slots          = slots,
    };
}

struct CpuShareCandidate {
    double key;
    double routes;
    std::int32_t e;
};

// The CPU's share of one layer's non-resident experts (`resident(e)` false) in a prompt chunk of
// `tokens` columns: the candidates by predicted routes ascending (`counts` of the previous prompt
// window of `previous` tokens scaled to this width; uniform routing unless `fresh`), taken while
// the CPU's estimated time (`a` per expert routed at all + `b` per route) stays within the
// transfer time (`link` per expert) of the experts left to the GPU. Calls take(e) for each.
template <class Resident, class Take>
void cpu_share(std::span<const std::int32_t> counts, std::int32_t previous, bool fresh,
               std::int32_t tokens, double a, double b, double link,
               std::vector<CpuShareCandidate>& order, Resident&& resident, Take&& take) {
    const double uniform = static_cast<double>(tokens) * kTopK / kExperts;
    const double scale   = previous > 0 ? static_cast<double>(tokens) / previous : 0.0;
    fresh                = fresh && previous > 0;
    order.clear();
    for (std::int32_t e = 0; e < kExperts; ++e) {
        if (resident(e)) { continue; }
        const double key = scale * counts[static_cast<std::size_t>(e)];
        order.push_back({key, fresh ? key : uniform, e});
    }
    std::stable_sort(
        order.begin(), order.end(),
        [](const CpuShareCandidate& x, const CpuShareCandidate& y) { return x.key < y.key; });
    double cpu  = 0.0;
    auto on_gpu = static_cast<double>(order.size());
    for (const auto& c : order) {
        const double cost = a * std::min(1.0, c.routes) + b * c.routes;
        if (cpu + cost > (on_gpu - 1.0) * link) { break; }
        cpu += cost;
        on_gpu -= 1.0;
        take(c.e);
    }
}

} // namespace

std::array<std::int64_t, 4> Qwen4OffloadExperts::pool_plane_bytes(std::int32_t layers,
                                                                  std::int32_t slots_per_layer) {
    const std::int64_t slots = static_cast<std::int64_t>(layers) * slots_per_layer;
    return {slots * ops::kMoeFlashNext.gate_up_code_bytes(),
            slots * ops::kMoeFlashNext.gate_up_scale_bytes(),
            slots * ops::kMoeFlashNext.down_code_bytes(),
            slots * ops::kMoeFlashNext.down_scale_bytes()};
}

std::array<std::int64_t, 4> Qwen4OffloadExperts::slot_plane_offsets() noexcept {
    const auto p = planar_strides();
    return {0, p[0], p[0] + p[1], p[0] + p[1] + p[2]};
}

std::array<std::int64_t, 4> Qwen4OffloadExperts::pool_strides() noexcept {
    return {kSlotBytes, kSlotBytes, kSlotBytes, kSlotBytes};
}

std::int64_t Qwen4OffloadExperts::region_slot_bytes(std::int32_t plane) {
    if (plane < 0 || plane >= 4) {
        throw std::out_of_range("Qwen4Exp offload experts: plane out of range");
    }
    return plane == 0 ? kSlotBytes : 0;
}

bool Qwen4OffloadExperts::gguf_banks(std::span<const Qwen4ExpertBank> banks) {
    const auto n =
        std::count_if(banks.begin(), banks.end(), [](const Qwen4ExpertBank& b) { return b.gguf; });
    if (n != 0 && n != static_cast<std::ptrdiff_t>(banks.size())) {
        throw std::invalid_argument(
            "Qwen4Exp offload experts: every routed-expert layer (the MTP layer included) must be "
            "NVFP4, or every one ggml blocks");
    }
    return n != 0;
}

std::int64_t Qwen4OffloadExperts::gguf_slot_bytes(const Qwen4ExpertBank& bank) noexcept {
    return (bank.gguf_expert_bytes() + 255) / 256 * 256;
}

Qwen4OffloadExperts::GgufPool
Qwen4OffloadExperts::gguf_pool(std::span<const std::int64_t> layer_slot_bytes,
                               std::span<const std::int32_t> layer_base,
                               std::int32_t elastic_columns) {
    if (layer_slot_bytes.size() != layer_base.size() || elastic_columns < 0) {
        throw std::invalid_argument("Qwen4Exp GGUF pool: one slot size and base count per layer");
    }
    const auto L = layer_base.size();
    GgufPool out;
    for (std::size_t l = 0; l < L; ++l) {
        for (std::int32_t s = 0; s < layer_base[l]; ++s) {
            out.slot_offset.push_back(out.base_bytes);
            out.base_bytes += layer_slot_bytes[l];
        }
        out.column_bytes += layer_slot_bytes[l];
    }
    for (std::int32_t c = 0; c < elastic_columns; ++c) {
        std::int64_t at = out.base_bytes + static_cast<std::int64_t>(c) * out.column_bytes;
        for (std::size_t l = 0; l < L; ++l) {
            out.slot_offset.push_back(at);
            at += layer_slot_bytes[l];
        }
    }
    out.total_bytes =
        out.base_bytes + static_cast<std::int64_t>(elastic_columns) * out.column_bytes;
    return out;
}

std::int64_t Qwen4OffloadExperts::elastic_column_bytes(std::int32_t plane) const {
    if (gguf_) { return plane == 0 ? gguf_pool_.column_bytes : 0; }
    return static_cast<std::int64_t>(layers_) * region_slot_bytes(plane);
}

void Qwen4OffloadExperts::set_active_columns(std::int32_t columns) {
    if (open_) {
        throw std::logic_error("Qwen4Exp offload experts: elastic resize inside a window");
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

std::int64_t Qwen4OffloadExperts::slot_bytes(std::int32_t layers) {
    return static_cast<std::int64_t>(layers) * kSlotBytes;
}

Qwen4OffloadExperts::Qwen4OffloadExperts(std::span<const Qwen4ExpertBank> banks,
                                         const Qwen4OffloadOptions& options, DeviceMemory memory,
                                         int device, cudaStream_t stream, const Peer* peer,
                                         artifact::HostTails* host_tails)
    : layers_(static_cast<std::int32_t>(banks.size())), partitions_(peer != nullptr ? 2 : 1),
      streams_{stream, peer != nullptr ? peer->stream : nullptr},
      peer_stream_(peer != nullptr ? peer->stream : nullptr),
      text_layers_(options.text_layers > 0 ? options.text_layers
                                           : static_cast<std::int32_t>(banks.size())),
      log_tokens_(
          std::max(options.prompt_tokens, ops::kMoeSlotsMaxTokens) +
          (options.text_layers > 0 && options.text_layers < static_cast<std::int32_t>(banks.size())
               ? kExtraLayerLogTokens
               : 0)),
      options_(options), memory_(memory) {
    if (text_layers_ > layers_) {
        throw std::invalid_argument("Qwen4Exp offload experts: more Text layers than banks");
    }
    extra_offset_.assign(static_cast<std::size_t>(layers_ - text_layers_), 0);
    if (layers_ <= 0 || options_.slots_per_layer < 1 || options_.slots_per_layer > kExperts ||
        options_.elastic_columns < 0 ||
        options_.slots_per_layer + options_.elastic_columns > kExperts ||
        options_.cpu_threads < 1 || options_.insert_cap < 0 || options_.admit_threshold < 0.0 ||
        !(options_.half_life_tokens > 0.0) || !(options_.evict_tau_windows >= 0.0) ||
        options_.prompt_tokens < 1 || options_.stream_min_tokens < 0 ||
        options_.stream_ring_slots < kExperts) {
        throw std::invalid_argument("Qwen4Exp offload experts: invalid options");
    }
    const std::int32_t exclusive = qwen4_exclusive_layers(options_.exclusive_layers);
    layer_base_ = layer_slot_profile(layers_, text_layers_, options_.slots_per_layer,
                                     options_.elastic_columns, partitions_, exclusive);
    layer_offset_.assign(static_cast<std::size_t>(layers_) + 1, 0);
    for (std::int32_t l = 0; l < layers_; ++l) {
        layer_offset_[static_cast<std::size_t>(l) + 1] =
            layer_offset_[static_cast<std::size_t>(l)] + layer_base_[static_cast<std::size_t>(l)];
    }
    gguf_       = gguf_banks(banks);
    pool_slots_ = layers_ * (options_.slots_per_layer + options_.elastic_columns);
    if (!gguf_ && exclusive > 0) {
        throw std::invalid_argument(
            "Qwen4Exp offload experts: exclusive layers (--expert-exclusive-layers, "
            "NINFER_QWEN4_EXCLUSIVE_LAYERS) need ggml block banks (the "
            "64 GB edition)");
    }
    if (gguf_) {
        if (options_.split.mode != ops::host::HostMoeSplit::Mode::Off ||
            options_.stream_min_tokens > 0 || options_.base_chunk > 0) {
            std::fprintf(stderr,
                         "Qwen4Exp offload experts: ggml block banks: the NVFP4 prefill ring and "
                         "the miss split are off (GGUF ring instead)\n");
        }
        options_.split.mode        = ops::host::HostMoeSplit::Mode::Off;
        options_.stream_min_tokens = 0; // the NVFP4 ring; GGUF: gguf_stream_min_tokens
        if (memory_.slot_offsets == nullptr || (peer != nullptr && peer->slot_offsets == nullptr)) {
            throw std::invalid_argument("Qwen4Exp offload experts: GGUF slot offsets are missing");
        }
        std::vector<std::int64_t> bytes;
        for (const Qwen4ExpertBank& b : banks) { bytes.push_back(gguf_slot_bytes(b)); }
        gguf_pool_       = gguf_pool(bytes, layer_base_, options_.elastic_columns);
        gguf_slot_bytes_ = bytes;
        // Without a prompt workspace (causal scoring) the ring alone.
        if (options_.gguf_stream_min_tokens > 0 && options_.base_chunk > 0) {
            // The prefill ring: the last Text layers (as the NVFP4 ring), the borrowed workspace
            // below it; the planner lends with the same rule (startup.cpp).
            const std::int64_t ring_bytes = gguf_ring_bytes(bytes, text_layers_, partitions_);
            lend_count_ = gguf_layers_below(layer_base_, bytes, text_layers_, ring_bytes);
            lend_first_ = text_layers_ - lend_count_;
            workspace_layers_ =
                gguf_layers_below(layer_base_, bytes, lend_first_, options_.prompt_workspace_bytes);
            if (lend_count_ > text_layers_ ||
                !may_lend(layer_base_, text_layers_, lend_count_ + workspace_layers_,
                          partitions_)) {
                std::fprintf(stderr,
                             "Qwen4Exp offload experts: ggml block banks: no room for the "
                             "prefill ring and workspace; zero-copy prefill, base chunks\n");
                lend_count_       = 0;
                lend_first_       = text_layers_;
                workspace_layers_ = 0;
            } else {
                gguf_ring_slots_  = gguf_ring_slots(partitions_);
                gguf_ring_base_   = gguf_pool_.slot_offset[static_cast<std::size_t>(
                    layer_offset_[static_cast<std::size_t>(lend_first_)])];
                gguf_ring_stride_ = (ring_bytes / gguf_ring_slots_) / 256 * 256;
                for (std::int32_t k = 0; k < gguf_ring_slots_; ++k) {
                    gguf_pool_.slot_offset.push_back(gguf_ring_base_ + k * gguf_ring_stride_);
                }
            }
        }
        if (exclusive > 0) {
            // The ring's layers drop their slots at once: their experts keep a host copy, and so
            // do the layers below the ring that the prefill workspace borrows.
            const std::int32_t limit = lend_first_ - workspace_layers_;
            if (exclusive > limit) {
                throw std::invalid_argument(
                    "Qwen4Exp offload experts: exclusive layers (--expert-exclusive-layers, "
                    "NINFER_QWEN4_EXCLUSIVE_LAYERS) reach the layers "
                    "the prefill lends, at most " +
                    std::to_string(limit));
            }
            std::vector<std::int32_t> slots(static_cast<std::size_t>(layers_), kExperts);
            std::int64_t saved = 0;
            for (std::int32_t l = 0; l < exclusive; ++l) {
                const auto li        = static_cast<std::size_t>(l);
                const std::int32_t t = qwen4_exclusive_tail(l, exclusive);
                if (t / partitions_ > layer_base_[li]) {
                    throw std::invalid_argument(
                        "Qwen4Exp offload experts: exclusive tail of layer " + std::to_string(l) +
                        " exceeds its " + std::to_string(layer_base_[li]) + " base slots");
                }
                slots[li] = kExperts - t + kQwen4ExclusiveSpare;
                saved += (t - kQwen4ExclusiveSpare) * bytes[li];
            }
            host_pool_ = std::make_unique<expert_cache::ExpertHostPool>(layers_, kExperts, slots);
            for (std::int32_t l = 0; l < layers_; ++l) {
                const std::int32_t held = kExperts - qwen4_exclusive_tail(l, exclusive);
                for (std::int32_t e = 0; e < held; ++e) { (void)host_pool_->reserve(l, e); }
            }
            std::fprintf(stderr,
                         "Qwen4Exp offload experts: exclusive tier on %d layers, %.2f GiB of host "
                         "memory saved\n",
                         exclusive, static_cast<double>(saved) / (1 << 30));
        }
        if (static_cast<std::int64_t>(gguf_pool_.slot_offset.size()) !=
            pool_slots_ + gguf_ring_slots_) {
            throw std::logic_error("Qwen4Exp offload experts: GGUF pool slot count");
        }
        std::fprintf(stderr,
                     "Qwen4Exp offload experts: ggml block banks, %d slots per GPU in %.2f GiB "
                     "(%.0f KB per slot on average)\n",
                     pool_slots_, static_cast<double>(gguf_pool_.total_bytes) / (1 << 30),
                     static_cast<double>(gguf_pool_.total_bytes) / std::max(pool_slots_, 1) /
                         1024.0);
    }
    if (layer_base_ != std::vector<std::int32_t>(layer_base_.size(), options_.slots_per_layer)) {
        const auto [lo, hi] = std::minmax_element(layer_base_.begin(), layer_base_.end());
        std::fprintf(stderr,
                     "Qwen4Exp offload experts: per-layer slot profile, %d..%d base slots per "
                     "layer (mean %d) + %d elastic\n",
                     *lo, *hi, options_.slots_per_layer, options_.elastic_columns);
    }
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
            throw std::invalid_argument("Qwen4Exp offload experts: invalid miss split");
        }
    }
    if (memory_.table == nullptr || memory_.divisors == nullptr || memory_.reads == nullptr ||
        (options_.stream_min_tokens > 0 && memory_.stream_tables == nullptr) ||
        std::any_of(memory_.pool.begin(), memory_.pool.end(),
                    [](const std::byte* p) { return p == nullptr; })) {
        throw std::invalid_argument("Qwen4Exp offload experts: device memory is missing");
    }
    if (peer != nullptr &&
        (memory_.mirror == nullptr || peer->table == nullptr || peer->divisors == nullptr ||
         peer->stream == nullptr || peer->device == device ||
         std::any_of(peer->pool.begin(), peer->pool.end(),
                     [](const std::byte* p) { return p == nullptr; }))) {
        throw std::invalid_argument("Qwen4Exp offload experts: rank 1 memory is missing");
    }
    // Pinned fallback: banks beyond the page-locked limit live in pageable host memory. Only
    // the CPU and the expert cache (through pinned staging) read them; every path that has a
    // kernel read a bank in place or copies a whole layer is kept off them.
    pageable_.assign(static_cast<std::size_t>(layers_), 0);
    std::string pageable_list;
    for (std::int32_t l = 0; l < layers_; ++l) {
        const Qwen4ExpertBank& bank = banks[static_cast<std::size_t>(l)];
        const ops::MoeSlotPool& b   = bank.bank;
        // ggml block banks keep their rows outside the NVFP4 planes, which stay null: test the
        // rows, not the planes.
        const std::array<const void*, 4> bases =
            bank.gguf ? std::array<const void*, 4>{bank.gguf_gate_up_rows, bank.gguf_down_rows}
                      : std::array<const void*, 4>{b.gate_up_codes.base, b.gate_up_scales.base,
                                                   b.down_codes.base, b.down_scales.base};
        for (const void* base : std::span(bases).first(bank.gguf ? 2 : 4)) {
            if (!expert_cache::pinned_host_memory(base)) {
                pageable_[static_cast<std::size_t>(l)] = 1;
            }
        }
        if (pageable_[static_cast<std::size_t>(l)] != 0) {
            ++pageable_layers_;
            pageable_list += (pageable_list.empty() ? "" : ",") + std::to_string(l);
        }
    }
    if (pageable_layers_ > 0) {
        if (splitting()) {
            std::fprintf(stderr,
                         "Qwen4Exp offload experts: miss split off (the GPU would read pageable "
                         "expert banks)\n");
            options_.split.mode = ops::host::HostMoeSplit::Mode::Off;
        }
        std::fprintf(stderr,
                     "Qwen4Exp offload experts: %d of %d expert layers in pageable host memory "
                     "(layers %s): the CPU reads them in place, slot fills go through pinned "
                     "staging, no prefill streaming on them\n",
                     pageable_layers_, layers_, pageable_list.c_str());
    }
    if (splitting() && (memory_.stage_table == nullptr || memory_.picks == nullptr ||
                        std::any_of(memory_.staging.begin(), memory_.staging.end(),
                                    [](const std::byte* p) { return p == nullptr; }))) {
        throw std::invalid_argument("Qwen4Exp offload experts: the miss split needs scratch slots");
    }
    device_ids_[0] = device;
    banks_.assign(banks.begin(), banks.end());
    split_on_peer_ = peer != nullptr && splitting();
    if (split_on_peer_ && (peer->mirror == nullptr || peer->reads == nullptr ||
                           peer->stage_table == nullptr || peer->picks == nullptr ||
                           std::any_of(peer->staging.begin(), peer->staging.end(),
                                       [](const std::byte* p) { return p == nullptr; }))) {
        throw std::invalid_argument(
            "Qwen4Exp offload experts: rank 1 miss-split memory is missing");
    }
    if (peer != nullptr) {
        peer_          = *peer;
        peer_pool_     = peer->pool;
        peer_divisors_ = peer->divisors;
        device_ids_[1] = peer->device;
    }
    if (!ops::host::host_experts_supported()) {
        throw std::runtime_error(
            "Qwen4Exp offload experts compute missing experts with AVX2 + FMA + F16C or AVX-512 "
            "VNNI, which this CPU lacks; use the mapped expert backend");
    }
    {
        const ops::host::HostIsa isa = ops::host::host_isa(); // throws on a bad NINFER_HOST_ISA
        const char* forced           = std::getenv("NINFER_HOST_ISA");
        std::fprintf(stderr, "qwen4 experts: host expert kernels %s%s\n",
                     ops::host::host_isa_name(isa),
                     forced != nullptr && *forced != '\0' ? " (NINFER_HOST_ISA)" : "");
    }

    // Divisors by expert id, once, on the device (the bank copy is host memory).
    std::vector<ops::host::HostExpertLayer> host_layers;
    host_layers.reserve(banks.size());
    for (std::int32_t l = 0; l < layers_; ++l) {
        const Qwen4ExpertBank& bank = banks[static_cast<std::size_t>(l)];
        if (gguf_) {
            host_layers.push_back(host_gguf_layer(bank));
            if (host_pool_) {
                host_layers.back().gguf.host_slots =
                    host_pool_->layer_slots(static_cast<std::int32_t>(host_layers.size()) - 1);
            }
            continue;
        }
        float* d = memory_.divisors + static_cast<std::size_t>(l) * kDivisorsPerLayer;
        CUDA_CHECK(cudaMemcpyAsync(d, bank.gate_up_divisors, sizeof(float) * kGateUpDivisors,
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d + kGateUpDivisors, bank.down_divisors,
                                   sizeof(float) * kExperts, cudaMemcpyHostToDevice, stream));
        host_layers.push_back(host_layer(bank));
    }
    if (gguf_) {
        // One GPU's slot offsets, the same on both GPUs (same base slots and columns per layer).
        CUDA_CHECK(cudaMemcpyAsync(memory_.slot_offsets, gguf_pool_.slot_offset.data(),
                                   sizeof(std::int64_t) * gguf_pool_.slot_offset.size(),
                                   cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (peer != nullptr && gguf_) {
        const ScopedCurrentDevice rank1(peer->device);
        CUDA_CHECK(cudaMemcpyAsync(peer->slot_offsets, gguf_pool_.slot_offset.data(),
                                   sizeof(std::int64_t) * gguf_pool_.slot_offset.size(),
                                   cudaMemcpyHostToDevice, peer->stream));
        CUDA_CHECK(cudaStreamSynchronize(peer->stream));
    } else if (peer != nullptr) {
        // Rank 1's copy of the divisors: its expert kernel reads them from its own memory.
        const ScopedCurrentDevice rank1(peer->device);
        CUDA_CHECK(
            cudaMemcpyAsync(peer->divisors, memory_.divisors,
                            sizeof(float) * kDivisorsPerLayer * static_cast<std::size_t>(layers_),
                            cudaMemcpyDefault, peer->stream));
        CUDA_CHECK(cudaStreamSynchronize(peer->stream));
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
    policy.insert_cap = options_.insert_cap * partitions_;
    if (host_pool_) {
        policy.hysteresis_ratio = kExclusiveHysteresisRatio;
        policy.hysteresis_gain  = kExclusiveHysteresisGain;
    }
    policy.rule            = expert_cache::Rule::kEngine;
    policy.elastic_columns = options_.elastic_columns;

    expert_cache::ExpertLayout layout;
    if (gguf_) {
        // Two planes per expert (the gate|up rows and the down rows of the two host banks), back to
        // back in one slot of the arena: plane 0 at the slot's offset, plane 1 after it.
        layout.planes = 2;
        for (const Qwen4ExpertBank& bank : banks) {
            const std::int64_t gu = 1280 * bank.gguf_gate_up_row_bytes;
            const std::int64_t dn = 2560 * bank.gguf_down_row_bytes;
            layout.bank_base.push_back(bank.gguf_gate_up_rows);
            layout.bank_base.push_back(bank.gguf_down_rows);
            layout.layer_plane_bytes.insert(layout.layer_plane_bytes.end(), {gu, dn});
            layout.layer_bank_stride.insert(layout.layer_bank_stride.end(), {gu, dn});
            layout.layer_plane_offset.insert(layout.layer_plane_offset.end(), {0, gu});
        }
        layout.slot_offset = gguf_pool_.slot_offset;
        if (host_pool_) {
            layout.host_pool = host_pool_.get();
            for (std::int32_t l = 0; l < layers_; ++l) {
                const auto& bank     = banks[static_cast<std::size_t>(l)];
                const std::int32_t t = qwen4_exclusive_tail(l, exclusive);
                layout.exclusive_layer.push_back(t > 0 ? 1 : 0);
                layout.tail_first.push_back(kExperts - t);
                layout.tail_base.push_back(
                    host_tails != nullptr ? host_tails->tail_of(bank.gguf_gate_up_rows) : nullptr);
                layout.tail_base.push_back(
                    host_tails != nullptr ? host_tails->tail_of(bank.gguf_down_rows) : nullptr);
                if (t > 0 && (layout.tail_base[layout.tail_base.size() - 1] == nullptr ||
                              layout.tail_base[layout.tail_base.size() - 2] == nullptr)) {
                    throw std::invalid_argument(
                        "Qwen4Exp offload experts: exclusive tier without a loaded tail");
                }
            }
        }
    } else {
        layout.planes      = 4;
        layout.plane_bytes = {
            ops::kMoeFlashNext.gate_up_code_bytes(), ops::kMoeFlashNext.gate_up_scale_bytes(),
            ops::kMoeFlashNext.down_code_bytes(), ops::kMoeFlashNext.down_scale_bytes()};
        layout.bank_stride = layout.plane_bytes;
        const auto strides = pool_strides();
        std::copy(strides.begin(), strides.end(), layout.pool_stride.begin());
        layout.bank_base.reserve(static_cast<std::size_t>(layers_) * 4);
        for (const Qwen4ExpertBank& bank : banks) {
            for (const ops::MoeSlotPlane* plane :
                 {&bank.bank.gate_up_codes, &bank.bank.gate_up_scales, &bank.bank.down_codes,
                  &bank.bank.down_scales}) {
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
    if (gguf_) { bindings[0].pool_base[1] = memory_.pool[0]; } // both planes in the arena
    bindings[0].table  = memory_.table;
    bindings[0].mirror = peer != nullptr ? memory_.mirror : nullptr;
    if (peer != nullptr) {
        bindings[1].device = peer->device;
        for (std::size_t q = 0; q < 4; ++q) { bindings[1].pool_base[q] = peer->pool[q]; }
        if (gguf_) { bindings[1].pool_base[1] = peer->pool[0]; }
        bindings[1].table = peer->table;
        if (split_on_peer_) { bindings[1].mirror = peer->mirror; }
    }
    cache_ = std::make_unique<expert_cache::ExpertCache>(
        policy, std::move(layout),
        std::span<const expert_cache::GpuBinding>(bindings.data(),
                                                  static_cast<std::size_t>(partitions_)));
    if (!options_.snapshot_load.empty()) {
        // Residency snapshots, one block per request (see Qwen4OffloadOptions).
        if (host_pool_) {
            throw std::invalid_argument(
                "NINFER_QWEN4_EXPERT_SNAPSHOT is not available with the exclusive tier");
        }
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
        std::fprintf(stderr,
                     "qwen4 experts: snapshot %s, %zu blocks, block 0: %" PRId64
                     " experts listed, %" PRId64 " inserted\n",
                     options_.snapshot_load.c_str(), snapshot_blocks_.size(), listed,
                     cache_->counters().inserts);
    } else if (host_pool_) {
        // The tails have no host slot: they start in the base slots, then swap by heat.
        std::vector<std::vector<std::int32_t>> profile(static_cast<std::size_t>(layers_));
        for (std::int32_t l = 0; l < layers_; ++l) {
            for (std::int32_t e = kExperts - qwen4_exclusive_tail(l, exclusive); e < kExperts;
                 ++e) {
                profile[static_cast<std::size_t>(l)].push_back(e);
            }
        }
        cache_->initialize(profile);
        cache_->release_tails();
        host_tails->release();
    } else {
        cache_->initialize({});
    }
    if (!options_.snapshot_save.empty()) {
        if (std::FILE* f = std::fopen(options_.snapshot_save.c_str(), "w")) { std::fclose(f); }
    }
    cache_->set_frozen(options_.freeze_all);
    // The tables were reset outside the compute streams.
    CUDA_CHECK(cudaDeviceSynchronize());
    if (peer != nullptr) {
        const ScopedCurrentDevice rank1(peer->device);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    const bool tracing = !options_.trace_path.empty();
    ops::host::HostMoeMailboxConfig config;
    config.device = device;
    config.layers = layers_;
    // Decode calls hand over <= 8 columns, prefill chunks their whole width in one call.
    config.max_tokens   = std::max(options_.prompt_tokens, ops::kMoeSlotsMaxTokens);
    config.top_k        = kTopK;
    config.hidden       = kHidden;
    config.intermediate = kInter;
    config.cpus =
        options_.cpus.empty() ? ops::host::spread_cpus(options_.cpu_threads) : options_.cpus;
    config.cpus_explicit    = !options_.cpus.empty();
    config.route_log_tokens = log_tokens_;
    // At tp 2 the cache holds twice the slots, so a decode call leaves the host few experts, often
    // one or two. On a hybrid CPU a small core's slice item takes about three times a big core's,
    // and the phase waits for the slowest: the chunk-sized gate/up items keep the big cores busy
    // until it ends (HostMoeExecutor::Options::gguf_fine). With equal cores the slice items
    // already spread evenly, and the finer items only add claims. The mailbox decides on its final
    // cpu list (after NINFER_HOST_MOE_CPUS).
    config.gguf_fine_on_hybrid = partitions_ == 2;
    config.gpu_stamps          = tracing;
    // One record per publish: the Text layers once per window, every later (MTP) layer once per
    // call (a prompt chunk and its drafts, or an alignment and the AR drafts of a round).
    config.trace_capacity =
        tracing ? static_cast<std::int64_t>(text_layers_) +
                      static_cast<std::int64_t>(layers_ - text_layers_) * kExtraLayerCalls
                : 0;
    mailbox_ = std::make_unique<ops::host::HostMoeMailbox>(
        std::move(config), ops::host::host_moe_service(std::move(host_layers)));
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
        const std::int32_t K = options_.slots_per_layer;
        // At tp 2 a GPU streams only its partition (<= 256 experts a layer), so its ring
        // needs half the slots: fewer lent layers keep their residents during the prompt.
        const std::int32_t ring = ring_slots_for(options_.stream_ring_slots, partitions_);
        lend_count_ =
            ring_layers(options_.stream_ring_slots, layer_base_, text_layers_, partitions_);
        lend_first_ = text_layers_ - lend_count_;
        // The ring may take elastic columns instead (ring_columns): one GPU without the exclusive
        // tier (whose shrinks write experts back to the host), every bank page-locked (a
        // pageable layer among the many the workspace then takes would run on the CPU).
        column_ring_ =
            partitions_ == 1 && exclusive == 0 && pageable_layers_ == 0 &&
            ring_columns(options_.stream_ring_slots, layers_, options_.elastic_columns) > 0;
        if (options_.base_chunk > 0 && options_.prompt_workspace_bytes > 0) {
            // Per planned width, where its workspace fits (workspace_layers: the planner's rule).
            for (const auto& [width, bytes] : options_.prompt_workspace_steps) {
                const std::int64_t slots = (bytes + kLendSlotBytes - 1) / kLendSlotBytes;
                const std::int32_t below = workspace_layers(layer_base_, text_layers_, lend_count_,
                                                            slots, partitions_, false);
                if (below > 0) {
                    wide_columns_[0]  = width;
                    workspace_layers_ = below;
                }
                if (column_ring_ && workspace_layers(layer_base_, text_layers_, lend_count_, slots,
                                                     partitions_, true) > 0) {
                    wide_columns_[1] = width;
                }
            }
            if (wide_columns_[0] == 0 && wide_columns_[1] == 0) {
                std::fprintf(stderr,
                             "Qwen4Exp offload experts: no room to lend a %lld-byte prompt "
                             "workspace (%d slots per layer); prompt chunks "
                             "stay at %d columns\n",
                             static_cast<long long>(options_.prompt_workspace_bytes), K,
                             options_.base_chunk);
            } else {
                std::fprintf(stderr,
                             "Qwen4Exp offload experts: prompt chunks up to %d columns, lending "
                             "%d workspace + %d ring layers of %d slots on average\n",
                             std::max(wide_columns_[0], options_.base_chunk), workspace_layers_,
                             lend_count_, K);
            }
            if (wide_columns_[1] > wide_columns_[0]) {
                std::fprintf(
                    stderr,
                    "Qwen4Exp offload experts: prompt chunks up to %d columns while the "
                    "KV leaves the ring %d of the %d elastic columns or more (the ring "
                    "takes up to %d)\n",
                    wide_columns_[1], (kExperts + layers_ - 1) / layers_, options_.elastic_columns,
                    ring_columns(options_.stream_ring_slots, layers_, options_.elastic_columns));
            }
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
        if (!ring_pageable && workspace_layers_ > 0 &&
            any_pageable(lend_first_ - workspace_layers_, lend_first_)) {
            std::fprintf(stderr,
                         "Qwen4Exp offload experts: the prompt workspace lends layers with "
                         "pageable banks; their routed experts run on the CPU in wide prompt "
                         "chunks\n");
        }
        if (lend_count_ > text_layers_ / 2) {
            std::fprintf(stderr,
                         "Qwen4Exp offload experts: %d slots per layer are too few to lend a "
                         "%d-slot streaming ring; prefill streaming is off\n",
                         K, ring);
            workspace_layers_ = 0;
        } else if (ring_pageable) {
            // Turning streaming off here would also drop the lent workspace the Program's prompt
            // arena was planned with: refuse instead (the pin order keeps the top layers pinned
            // down to ~18 GiB, models/qwen3_5/qwen4_layer_profile.h).
            throw std::invalid_argument("Qwen4Exp offload experts: the streaming ring layers " +
                                        std::to_string(lend_first_) + ".." +
                                        std::to_string(text_layers_ - 1) +
                                        " have pageable expert banks; raise --host-pinned-max-gib");
        } else if (peer != nullptr && peer->stream_tables == nullptr) {
            throw std::invalid_argument(
                "Qwen4Exp offload experts: rank 1 streaming tables are missing");
        } else {
            const auto make_stream = [&](int rank) {
                Qwen4ExpertStream::Config sc;
                sc.device      = rank == 0 ? device : peer->device;
                sc.layers      = text_layers_;
                sc.experts     = kExperts;
                sc.plane_bytes = planar_strides();
                sc.bank_base.reserve(static_cast<std::size_t>(text_layers_) * 4);
                for (std::int32_t l = 0; l < text_layers_; ++l) {
                    const Qwen4ExpertBank& bank = banks[static_cast<std::size_t>(l)];
                    for (const ops::MoeSlotPlane* plane :
                         {&bank.bank.gate_up_codes, &bank.bank.gate_up_scales,
                          &bank.bank.down_codes, &bank.bank.down_scales}) {
                        sc.bank_base.push_back(static_cast<const std::byte*>(plane->base));
                    }
                }
                sc.pool_base   = rank == 0 ? memory_.pool : peer->pool;
                sc.pool_stride = pool_strides();
                sc.tables      = rank == 0 ? memory_.stream_tables : peer->stream_tables;
                sc.partitions  = partitions_;
                sc.partition   = rank;
                if (pageable_layers_ > 0) {
                    sc.streamable.resize(static_cast<std::size_t>(text_layers_));
                    for (std::int32_t l = 0; l < text_layers_; ++l) {
                        sc.streamable[static_cast<std::size_t>(l)] =
                            pageable_[static_cast<std::size_t>(l)] != 0 ? 0 : 1;
                    }
                }
                return std::make_unique<Qwen4ExpertStream>(std::move(sc));
            };
            stream_ = make_stream(0);
            if (peer != nullptr) {
                peer_stream_obj_ = make_stream(1);
                // At tp 2 the next layer's copies wait for this layer's MoE all-reduce
                // (Qwen4ExpertStream::set_defer_to_exchange).
                stream_->set_defer_to_exchange(true);
                peer_stream_obj_->set_defer_to_exchange(true);
                // The host computes nothing of a streamed chunk at tp 2: no CPU tail (its partial
                // would have to cover both GPUs' tables).
                options_.stream_cpu_tail = false;
            }
            // One per cache layer: the ring in elastic columns saves the later layers' too.
            lent_profile_.assign(static_cast<std::size_t>(layers_), {});
            prompt_counts_.assign(static_cast<std::size_t>(text_layers_),
                                  std::vector<std::int32_t>(kExperts, 0));
            prompt_counts_tokens_.assign(static_cast<std::size_t>(text_layers_), 0);
            stream_select_.assign(static_cast<std::size_t>(text_layers_),
                                  std::vector<std::uint8_t>(kExperts, 1));
        }
        if (stream_ == nullptr) {
            column_ring_      = false;
            workspace_layers_ = 0;
            wide_columns_     = {};
        }
    }
    if (gguf_ && gguf_ring_slots_ > 0) {
        gguf_ring_gate_ = partitions_ > 1;
        for (std::int32_t r = 0; r < partitions_; ++r) {
            const ScopedCurrentDevice scope(r == 0 ? device : peer->device);
            CUDA_CHECK(cudaStreamCreateWithFlags(&gguf_copy_stream_[static_cast<std::size_t>(r)],
                                                 cudaStreamNonBlocking));
            for (std::size_t h = 0; h < 2; ++h) {
                CUDA_CHECK(cudaEventCreateWithFlags(&gguf_ready_[static_cast<std::size_t>(r)][h],
                                                    cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&gguf_free_[static_cast<std::size_t>(r)][h],
                                                    cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventCreateWithFlags(&gguf_moe_start_[static_cast<std::size_t>(r)],
                                                cudaEventDisableTiming));
        }
        std::fprintf(stderr,
                     "Qwen4Exp offload experts: ggml block banks: prefill ring of %d slots (%d "
                     "layers), prompt chunks up to %d columns on %d workspace layers\n",
                     gguf_ring_slots_, lend_count_,
                     options_.prompt_workspace_steps.empty()
                         ? options_.base_chunk
                         : options_.prompt_workspace_steps.back().first,
                     workspace_layers_);
        lent_profile_.assign(static_cast<std::size_t>(text_layers_), {});
    }
    if (gguf_ && partitions_ == 1 && options_.gguf_stream_min_tokens > 0) {
        // Hybrid prefill (Qwen4OffloadOptions::gguf_cpu_expert_us).
        const char* cost = std::getenv("NINFER_GGUF_HYBRID_COST");
        if (options_.gguf_hybrid_cost) {
            const auto& c               = *options_.gguf_hybrid_cost;
            options_.gguf_cpu_expert_us = c[0];
            options_.gguf_cpu_route_us  = c[1];
            options_.gguf_link_us       = c[2];
        } else if (cost != nullptr && *cost != 0) {
            // The same rule as --gguf-hybrid-cost: a malformed value is an error, not ignored.
            double a = 0.0, b = 0.0, link = 0.0;
            char tail = 0;
            if (std::sscanf(cost, "%lf,%lf,%lf%c", &a, &b, &link, &tail) != 3 || !(a >= 0.0) ||
                !(b >= 0.0) || !(link > 0.0) || !std::isfinite(a) || !std::isfinite(b) ||
                !std::isfinite(link)) {
                throw std::invalid_argument("NINFER_GGUF_HYBRID_COST must be A,B,C microseconds "
                                            "(A, B >= 0, C > 0)");
            }
            options_.gguf_cpu_expert_us = a;
            options_.gguf_cpu_route_us  = b;
            options_.gguf_link_us       = link;
        }
        const ScopedCurrentDevice scope(device);
        const std::size_t cells = static_cast<std::size_t>(text_layers_) * kExperts;
        CUDA_CHECK(cudaMalloc(&gguf_cpu_tables_, sizeof(std::int32_t) * cells));
        gguf_cpu_rows_.assign(cells, 0);
        gguf_cpu_layers_.assign(static_cast<std::size_t>(text_layers_), 0);
        if (prompt_counts_.empty()) {
            prompt_counts_.assign(static_cast<std::size_t>(text_layers_),
                                  std::vector<std::int32_t>(kExperts, 0));
            prompt_counts_tokens_.assign(static_cast<std::size_t>(text_layers_), 0);
        }
        gguf_hybrid_ = true;
        std::fprintf(stderr,
                     "Qwen4Exp offload experts: ggml block banks: hybrid prefill (CPU share "
                     "of each layer: %.1f + %.2f us per route, PCIe %.1f us per expert)\n",
                     options_.gguf_cpu_expert_us, options_.gguf_cpu_route_us,
                     options_.gguf_link_us);
    }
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
            throw std::runtime_error("Qwen4Exp routing dump: cannot write " +
                                     options_.routing_path);
        }
    }
    if (tracing) {
        trace_ = std::fopen(options_.trace_path.c_str(), "w");
        if (trace_ == nullptr) {
            throw std::runtime_error("Qwen4Exp expert trace: cannot write " + options_.trace_path);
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

// ---- --miss-split calibrate ---------------------------------------------------------------------

// The GPU share's cost per expert = the staged copy measured on this machine + the expert kernel
// on the copied slots at decode widths, which does not depend on the link: 140 us per staged
// expert on the RTX 5070 Ti (PCIe 5.0 x8) minus the copy measured there (102.7 us, 26.9 GB/s).
constexpr float kShareComputeUs = 37.0F;

void Qwen4OffloadExperts::setup_split_calibration() {
    if (options_.split.mode != ops::host::HostMoeSplit::Mode::Cost) {
        std::fprintf(stderr, "qwen4 experts: --miss-split calibrate needs the staged auto split "
                             "(off here); costs left as given\n");
        return;
    }
    // The share runs on rank 1 at tp 2 (its own link), else on this GPU. Every bank is page-locked
    // whenever the split is on, so layer 0's bank stands for all.
    const int rank                         = split_on_peer_ ? 1 : 0;
    std::int32_t* picks                    = rank == 1 ? peer_.picks : memory_.picks;
    const std::array<std::byte*, 4> stage  = rank == 1 ? peer_.staging : memory_.staging;
    const ops::MoeSlotPool& b              = banks_.front().bank;
    const std::array<std::int64_t, 4> unit = planar_strides();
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
                ops::host::stage_device_share(s, picks,
                                              {static_cast<const std::byte*>(b.gate_up_codes.base),
                                               static_cast<const std::byte*>(b.gate_up_scales.base),
                                               static_cast<const std::byte*>(b.down_codes.base),
                                               static_cast<const std::byte*>(b.down_scales.base)},
                                              stage, {unit[0], unit[1], unit[2], unit[3]});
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
    const double bytes = static_cast<double>(unit[0] + unit[1] + unit[2] + unit[3]);
    std::fprintf(stderr,
                 "qwen4 experts: miss split calibrate: GPU %d copies an expert in %.1f us "
                 "(%.1f GB/s, + %.1f us per copy); the first %" PRId64
                 " decode calls keep every miss on the CPU and time it\n",
                 device_ids_[static_cast<std::size_t>(rank)], share_copy_us_,
                 share_copy_us_ > 0.0F ? bytes / (1e3 * share_copy_us_) : 0.0, share_copy_fixed_us_,
                 kSplitCalibrationCalls);
}

void Qwen4OffloadExperts::finish_split_calibration(cudaStream_t stream) {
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
    std::fprintf(stderr,
                 "qwen4 experts: miss split calibrated on %zu decode calls (%d kept, rms %.1f us): "
                 "CPU %.1f us + %.1f us per expert + %.1f us per extra column, GPU %.1f us + "
                 "%.1f us per expert%s\n",
                 samples.size(), fit.samples, fit.rms_us, rule.host_fixed_us, rule.host_expert_us,
                 rule.host_column_us, rule.device_fixed_us, rule.device_expert_us,
                 fit.samples > 0 && fit.expert_us > 0.0F ? ""
                                                         : " (CPU fit failed: CPU costs as given)");
}

Qwen4OffloadSplitCounters Qwen4OffloadExperts::split_counters() const noexcept {
    return split_totals_;
}

bool Qwen4OffloadExperts::early_reclaim_waits() const noexcept {
    // Deterministic publication waits for the refill: with the refill overlapping the chunk and
    // copies slowed down (NINFER_QWEN4_FILL_SM=2), the text of a 200k-token prompt still changed
    // between runs; waiting first made it reproducible.
    return cache_->publish_lag() > 0;
}

void Qwen4OffloadExperts::snapshot_save_block() {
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

Qwen4OffloadExperts::~Qwen4OffloadExperts() {
    if (gguf_cpu_tables_ != nullptr) {
        const ScopedCurrentDevice on(device_ids_[0]);
        (void)cudaFree(gguf_cpu_tables_);
    }
    for (std::size_t r = 0; r < split_live_.size(); ++r) {
        if (split_live_[r] == nullptr) { continue; }
        const ScopedCurrentDevice on(device_ids_[r]);
        (void)cudaFree(split_live_[r]);
    }
    for (std::size_t r = 0; r < 2; ++r) {
        if (gguf_copy_stream_[r] != nullptr) { (void)cudaStreamDestroy(gguf_copy_stream_[r]); }
        for (std::size_t h = 0; h < 2; ++h) {
            if (gguf_ready_[r][h] != nullptr) { (void)cudaEventDestroy(gguf_ready_[r][h]); }
            if (gguf_free_[r][h] != nullptr) { (void)cudaEventDestroy(gguf_free_[r][h]); }
            if (h == 0 && gguf_moe_start_[r] != nullptr) {
                (void)cudaEventDestroy(gguf_moe_start_[r]);
            }
        }
    }
    if (split_totals_.decode_windows > 0) {
        // One line per backend (stderr): the experts each side computed over the decode windows.
        const Qwen4OffloadSplitCounters c = split_counters();
        const double w                    = static_cast<double>(c.decode_windows);
        std::fprintf(
            stderr,
            "qwen4 experts: %" PRId64 " decode windows, per window %.1f routes, device hit "
            "%.4f, missing %.1f, GPU share %.1f experts (%.1f routes), CPU %.1f experts; "
            "split mode %d%s\n",
            c.decode_windows, static_cast<double>(c.accesses) / w,
            c.accesses ? static_cast<double>(c.device_hits) / static_cast<double>(c.accesses) : 0.0,
            static_cast<double>(c.missing) / w, static_cast<double>(c.gpu_experts) / w,
            static_cast<double>(c.gpu_routes) / w, static_cast<double>(c.cpu_experts) / w,
            static_cast<int>(options_.split.mode), splitting() ? " staged" : "");
    }
    if (host_pool_ && cache_) {
        const auto& t = cache_->counters();
        std::fprintf(stderr,
                     "qwen4 cache: %" PRId64 " windows, fills %" PRId64 ", write-backs %" PRId64
                     ", device moves %" PRId64 ", refound %" PRId64 ", %.2f fills/window\n",
                     t.windows, t.fills_issued, t.writebacks, t.device_moves, t.refound,
                     static_cast<double>(t.fills_issued) / std::max<std::int64_t>(t.windows, 1));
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

Tensor Qwen4OffloadExperts::layer_table(std::int32_t layer) const {
    return Tensor(memory_.table + static_cast<std::size_t>(layer) * kExperts, DType::I32,
                  {kExperts});
}

const std::int32_t* Qwen4OffloadExperts::residency_table(std::int32_t layer) const {
    if (partitions_ == 1) { return static_cast<const std::int32_t*>(layer_table(layer).data); }
    return memory_.mirror + static_cast<std::size_t>(layer) * kExperts;
}

std::span<const cudaStream_t> Qwen4OffloadExperts::window_streams(cudaStream_t stream) {
    streams_[0] = stream;
    return std::span<const cudaStream_t>(streams_.data(), static_cast<std::size_t>(partitions_));
}

void Qwen4OffloadExperts::fork_device_reads(std::int32_t layer, const Qwen4ExpertBank& bank,
                                            const Tensor& x, const Tensor& weights,
                                            const Tensor& out, WorkspaceArena& work,
                                            cudaStream_t stream) {
    // The divisors are the device copy.
    const std::int32_t T  = x.ne[1];
    const float* divisors = memory_.divisors + static_cast<std::size_t>(layer) * kDivisorsPerLayer;
    const Tensor table(memory_.stage_table, DType::I32, {kExperts});
    const ops::MoeSlotsLayer view = slots_layer(bank, divisors, divisors + kGateUpDivisors, table);
    const Tensor reads(memory_.reads, DType::I32, {kTopK, T});
    WorkspaceArena scratch(
        work.alloc_bytes(ops::moe_slots_nvfp4_workspace_bytes(ops::kMoeFlashNext, T)));
    Tensor partial = out;
    CUDA_CHECK(cudaEventRecord(fork_, stream));
    CUDA_CHECK(cudaStreamWaitEvent(side_, fork_, 0));
    // Every byte of the picked experts crosses the link once, into VRAM scratch slots; the expert
    // kernel then reads them there (scratch table: picked id -> slot, else -1).
    const ops::MoeSlotPool& b = bank.bank;
    ops::host::stage_device_share(side_, memory_.picks,
                                  {static_cast<const std::byte*>(b.gate_up_codes.base),
                                   static_cast<const std::byte*>(b.gate_up_scales.base),
                                   static_cast<const std::byte*>(b.down_codes.base),
                                   static_cast<const std::byte*>(b.down_scales.base)},
                                  memory_.staging, planar_strides());
    const ops::MoeSlotPool pool =
        slot_pool(memory_.staging, planar_strides(), ops::host::HostMoeSplit::kMaxReads);
    ops::moe_slots_nvfp4(x, reads, weights, view, pool, ops::MoeSlotsOutput::Store, partial,
                         scratch, side_);
    CUDA_CHECK(cudaEventRecord(join_, side_));
}

void Qwen4OffloadExperts::routed(std::int32_t layer, const Qwen4ExpertBank& bank, const Tensor& x,
                                 const Tensor& ids, const Tensor& weights, WorkspaceArena& work,
                                 cudaStream_t stream) {
    if (layer < 0 || layer >= layers_) {
        throw std::invalid_argument("Qwen4Exp offload experts: layer out of range");
    }
    const std::int32_t T = x.ne[1];
    published_layer_     = -1;
    side_partial_        = Tensor{};
    // A Text forward begins: the later layers' routing logs restart (the offsets are fixed when a
    // round is captured, so they must follow the forward, not the window).
    if (layer == 0) { std::fill(extra_offset_.begin(), extra_offset_.end(), 0); }
    if (T > ops::kMoeSlotsMaxTokens) { return; } // run() publishes slice by slice
    // At tp 2 the publish reads rank 0's residency mirror of both GPUs.
    const std::int32_t* row = residency_table(layer);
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

static unsigned long long qwen4_capture_id(cudaStream_t stream);

void Qwen4OffloadExperts::run(std::int32_t layer, const Qwen4ExpertBank& bank, const Tensor& x,
                              const Tensor& ids, const Tensor& weights, Tensor& partial,
                              WorkspaceArena& work, cudaStream_t stream) {
    require_operands(x, ids, weights, partial);
    if (layer < 0 || layer >= layers_) {
        throw std::invalid_argument("Qwen4Exp offload experts: layer out of range");
    }
    const std::int32_t T = x.ne[1];

    // set_wait_prefetch() covers this call alone, whichever path it takes.
    struct ClearOnExit {
        std::vector<ops::PeerL2Range>& v;

        ~ClearOnExit() { v.clear(); }
    } clear_wait_prefetch{wait_prefetch_};

    if (gguf_) {
        run_gguf(layer, bank, x, ids, weights, partial, work, stream);
        return;
    }
    if (streams_call(layer, T)) {
        stream_call(0, layer, bank, x, ids, weights, partial, work, stream);
        return;
    }
    const Tensor table    = layer_table(layer);
    const float* divisors = memory_.divisors + static_cast<std::size_t>(layer) * kDivisorsPerLayer;
    const ops::MoeSlotsLayer view = slots_layer(bank, divisors, divisors + kGateUpDivisors, table);
    const ops::MoeSlotPool pool =
        slot_pool(memory_.pool, pool_strides(),
                  layers_ * (options_.slots_per_layer + options_.elastic_columns));
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(ops::moe_slots_nvfp4_workspace_bytes(
        ops::kMoeFlashNext, std::min<std::int32_t>(T, ops::kMoeSlotsMaxTokens))));
    if (T <= ops::kMoeSlotsMaxTokens) {
        if (published_layer_ != layer) {
            throw std::logic_error("Qwen4Exp offload experts: run() without routed() of the layer");
        }
        published_layer_ = -1;
        ops::moe_slots_nvfp4(x, ids, weights, view, pool, ops::MoeSlotsOutput::Store, partial,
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
    // Wider calls (prefill chunks): one handshake for the whole call (the host reads each
    // missing expert once for all its columns), the resident experts in calls of <= 8 columns.
    mailbox_->publish_table(stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                            static_cast<const std::int32_t*>(ids.data),
                            static_cast<const float*>(weights.data), residency_table(layer),
                            kExperts, log_offset(layer, T));
    for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
        const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
        Tensor out               = partial.slice(1, begin, count);
        ops::moe_slots_nvfp4(x.slice(1, begin, count), ids.slice(1, begin, count),
                             weights.slice(1, begin, count), view, pool, ops::MoeSlotsOutput::Store,
                             out, scratch, stream);
    }
    mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data));
}

void Qwen4OffloadExperts::upload_gguf_host_rows(cudaStream_t stream, std::int32_t tokens) {
    const auto cells = static_cast<std::size_t>(text_layers_) * kExperts;
    const bool ring  = gguf_ring_ready();
    // Hybrid prefill: the experts left to the CPU are neither copied nor read by the GPU (host
    // row -1: the grouped call skips a non-resident expert without one). Chunks of at most
    // stream_cpu_max_tokens only, as the NVFP4 tail: on wider chunks the CPU share made the
    // prefill slower.
    const bool hybrid = gguf_hybrid_ && tokens > ops::kMoeSlotsMaxTokens &&
                        tokens >= options_.gguf_stream_min_tokens &&
                        tokens <= std::min(options_.prompt_tokens, options_.stream_cpu_max_tokens);
    if (hybrid) {
        select_gguf_cpu(tokens);
    } else if (gguf_hybrid_) {
        std::fill(gguf_cpu_layers_.begin(), gguf_cpu_layers_.end(), 0);
    }
    // The bank row of a non-resident expert; with the exclusive tier its host slot, which it must
    // have (a row of -1 would be skipped, or read before the bank).
    const auto host_row = [&](std::int32_t l, std::int32_t e) {
        if (!host_pool_) { return e; }
        const std::int32_t row = host_pool_->slot(l, e);
        if (row == expert_cache::ExpertHostPool::kNoSlot) {
            throw std::logic_error("Qwen4Exp offload experts: expert " + std::to_string(e) +
                                   " of layer " + std::to_string(l) +
                                   " has neither a device slot nor a host slot");
        }
        return row;
    };
    for (std::int32_t r = 0; r < partitions_; ++r) {
        auto& rows   = gguf_host_rows_[static_cast<std::size_t>(r)];
        auto& copies = gguf_ring_copies_[static_cast<std::size_t>(r)];
        rows.assign(cells, -1);
        copies.assign(static_cast<std::size_t>(text_layers_), {});
        gguf_issued_[static_cast<std::size_t>(r)].assign(static_cast<std::size_t>(text_layers_), 0);
        for (std::int32_t l = 0; l < text_layers_; ++l) {
            const Qwen4ExpertBank& bank = banks_[static_cast<std::size_t>(l)];
            const std::int64_t gu       = 1280 * bank.gguf_gate_up_row_bytes;
            const std::int64_t dn       = 2560 * bank.gguf_down_row_bytes;
            std::int32_t k              = 0;
            for (std::int32_t e = r; e < kExperts; e += partitions_) {
                const std::int32_t slot = cache_->published_slot(l, e);
                auto& cell =
                    rows[static_cast<std::size_t>(l) * kExperts + static_cast<std::size_t>(e)];
                if (hybrid && slot < 0 &&
                    gguf_cpu_rows_[static_cast<std::size_t>(l) * kExperts +
                                   static_cast<std::size_t>(e)] < 0) {
                    continue; // the CPU's (cell stays -1)
                }
                if (!ring) {
                    // Zero-copy: host_table row of a non-resident expert.
                    if (slot < 0) { cell = host_row(l, e); }
                    continue;
                }
                // Ring: the stream table holds the resident slot or the ring slot.
                if (slot >= 0) {
                    cell = slot;
                    continue;
                }
                const std::int32_t j  = (l % 2) * (gguf_ring_slots_ / 2) + k; // half l % 2
                cell                  = pool_slots_ + j;
                const std::int64_t at = gguf_ring_base_ + j * gguf_ring_stride_;
                auto& c               = copies[static_cast<std::size_t>(l)];
                c.dst.insert(c.dst.end(), {at, at + gu});
                const std::int64_t row = host_row(l, e);
                c.src.insert(c.src.end(),
                             {bank.gguf_gate_up_rows + row * gu, bank.gguf_down_rows + row * dn});
                c.bytes.insert(c.bytes.end(),
                               {static_cast<std::size_t>(gu), static_cast<std::size_t>(dn)});
                ++k;
            }
        }
    }
    // Stream-ordered before the window's chunk on each rank's compute stream.
    CUDA_CHECK(cudaMemcpyAsync(memory_.stream_tables, gguf_host_rows_[0].data(),
                               sizeof(std::int32_t) * cells, cudaMemcpyHostToDevice, stream));
    if (partitions_ == 2) {
        const ScopedCurrentDevice rank1(peer_.device);
        CUDA_CHECK(cudaMemcpyAsync(peer_.stream_tables, gguf_host_rows_[1].data(),
                                   sizeof(std::int32_t) * cells, cudaMemcpyHostToDevice,
                                   peer_.stream));
    }
    if (hybrid) {
        CUDA_CHECK(cudaMemcpyAsync(gguf_cpu_tables_, gguf_cpu_rows_.data(),
                                   sizeof(std::int32_t) * cells, cudaMemcpyHostToDevice, stream));
    }
}

void Qwen4OffloadExperts::gguf_issue_copies(int rank, std::int32_t layer, cudaEvent_t after) {
    auto& issued = gguf_issued_[static_cast<std::size_t>(rank)];
    if (layer >= text_layers_ || issued[static_cast<std::size_t>(layer)]) { return; }
    issued[static_cast<std::size_t>(layer)] = 1;
    const auto r                            = static_cast<std::size_t>(rank);
    const auto half                         = static_cast<std::size_t>(layer % 2);
    cudaStream_t copy                       = gguf_copy_stream_[r];
    // The ring's slots held lent experts: their fills issued before the lend must have landed;
    // the half must be free again (the grouped call of layer - 2 has read it).
    CUDA_CHECK(cudaStreamWaitEvent(copy, cache_->lend_events()[r], 0));
    CUDA_CHECK(cudaStreamWaitEvent(copy, gguf_free_[r][half], 0));
    if (after != nullptr) { CUDA_CHECK(cudaStreamWaitEvent(copy, after, 0)); }
    const auto& c = gguf_ring_copies_[r][static_cast<std::size_t>(layer)];
    if (!c.dst.empty()) {
        std::byte* arena = (rank == 0 ? memory_.pool : peer_pool_)[0];
        ring_dst_.clear();
        ring_src_.clear();
        ring_bytes_.clear();
        for (std::size_t i = 0; i < c.dst.size(); ++i) {
            ring_dst_.push_back(arena + c.dst[i]);
            ring_src_.push_back(c.src[i]);
            ring_bytes_.push_back(c.bytes[i]);
        }
        cudaMemcpyAttributes attr{};
        attr.srcAccessOrder    = cudaMemcpySrcAccessOrderStream;
        attr.flags             = cudaMemcpyFlagPreferOverlapWithCompute;
        std::size_t attr_index = 0;
        CUDA_CHECK(cudaMemcpyBatchAsync(ring_dst_.data(), ring_src_.data(), ring_bytes_.data(),
                                        ring_dst_.size(), &attr, &attr_index, 1, copy));
    }
    CUDA_CHECK(cudaEventRecord(gguf_ready_[r][half], copy));
}

bool Qwen4OffloadExperts::gguf_ring_copy(int rank, std::int32_t layer, cudaStream_t stream) {
    if (!gguf_ring_ready() || !open_ || kind_ != Qwen4Window::Prompt) { return false; }
    // This layer's copies (normally issued while the previous layer computed), then the next
    // layer's into the other half, overlapping this layer's work; the compute waits for its own.
    gguf_issue_copies(rank, layer);
    cudaEvent_t gate = nullptr;
    if (gguf_ring_gate_) {
        gate = gguf_moe_start_[static_cast<std::size_t>(rank)];
        CUDA_CHECK(cudaEventRecord(gate, stream));
    }
    gguf_issue_copies(rank, layer + 1, gate);
    CUDA_CHECK(cudaStreamWaitEvent(
        stream, gguf_ready_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer % 2)],
        0));
    return true;
}

void Qwen4OffloadExperts::gguf_ring_done(int rank, std::int32_t layer, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(
        gguf_free_[static_cast<std::size_t>(rank)][static_cast<std::size_t>(layer % 2)], stream));
}

void Qwen4OffloadExperts::run_gguf(std::int32_t layer, const Qwen4ExpertBank& bank, const Tensor& x,
                                   const Tensor& ids, const Tensor& weights, Tensor& partial,
                                   WorkspaceArena& work, cudaStream_t stream) {
    const std::int32_t T = x.ne[1];
    ops::MoeGgufLayer view =
        gguf_view(layer_table(layer), bank, pool_slots_, memory_.slot_offsets, memory_.pool[0]);
    if (gguf_streams(layer, T)) {
        // Prefill chunk on the GPU: the policy sees the routing; the experts of this GPU's
        // partition not resident come from the host bank (ring or in place), except, with the
        // hybrid prefill, the layer's CPU share (gguf_cpu_tables_), computed by the host
        // executor while the GPU runs the rest and added after it.
        const bool cpu_share =
            gguf_hybrid_ && gguf_cpu_layers_[static_cast<std::size_t>(layer)] != 0;
        if (cpu_share) {
            mailbox_->publish_table(stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                                    static_cast<const std::int32_t*>(ids.data),
                                    static_cast<const float*>(weights.data),
                                    gguf_cpu_tables_ + static_cast<std::size_t>(layer) * kExperts,
                                    kExperts, log_offset(layer, T));
        } else {
            mailbox_->log_routes(stream, layer, T, static_cast<const std::int32_t*>(ids.data),
                                 log_offset(layer, T));
        }
        const std::int32_t* row =
            memory_.stream_tables + static_cast<std::size_t>(layer) * kExperts;
        const bool ring = gguf_ring_copy(0, layer, stream);
        if (ring) {
            // Ring: the layer's streamed experts copied into the ring (DMA), every expert of this
            // GPU's partition then read from VRAM through the stream table.
            view.slot_table = Tensor(const_cast<std::int32_t*>(row), DType::I32, {kExperts});
            view.slots      = gguf_stream_slots();
        } else {
            view.host_table = row; // zero-copy
        }
        if (cpu_share) { // the CPU share is added after the whole partial: one call
            gguf_partial(x, ids, weights, view, partial, work, stream);
        } else {
            gguf_partial_grouped(x, ids, weights, view, partial, work, stream);
        }
        if (ring) { gguf_ring_done(0, layer, stream); }
        if (cpu_share) {
            mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data));
        }
        return;
    }
    if (T <= ops::kMoeSlotsMaxTokens) {
        if (published_layer_ != layer) {
            throw std::logic_error("Qwen4Exp offload experts: run() without routed() of the layer");
        }
        published_layer_ = -1;
        gguf_partial(x, ids, weights, view, partial, work, stream);
        mailbox_->stamp(stream, layer, ops::host::kStampDevice);
        if (!wait_prefetch_.empty() && prefetch_stream_ != nullptr) {
            CUDA_CHECK(cudaEventRecord(prefetch_fork_, stream));
            CUDA_CHECK(cudaStreamWaitEvent(prefetch_stream_, prefetch_fork_, 0));
            ops::l2_prefetch(wait_prefetch_, prefetch_stream_);
            CUDA_CHECK(cudaEventRecord(prefetch_join_, prefetch_stream_));
            prefetch_pending_ = true; // joined by exchanged(), after the MoE exchange
            prefetch_capture_ = qwen4_capture_id(stream);
        }
        mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data), nullptr);
        return;
    }
    // Prefill chunks: one handshake for the whole call (the CPU reads each missing expert once
    // for all its columns), the resident experts grouped by expert on the GPU.
    mailbox_->publish_table(stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                            static_cast<const std::int32_t*>(ids.data),
                            static_cast<const float*>(weights.data), residency_table(layer),
                            kExperts, log_offset(layer, T));
    gguf_partial(x, ids, weights, view, partial, work, stream);
    mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data));
}

// A wide prefill call of a Text layer: every routed expert on the GPU, the non-resident ones
// streamed into the lent ring (Qwen4ExpertStream); the routing goes to the policy's log only.
bool Qwen4OffloadExperts::streams_call(std::int32_t layer, std::int32_t columns) const noexcept {
    return stream_ != nullptr && columns > ops::kMoeSlotsMaxTokens &&
           columns >= options_.stream_min_tokens && layer < text_layers_ &&
           pageable_[static_cast<std::size_t>(layer)] == 0;
}

void Qwen4OffloadExperts::open_stream(std::int32_t tokens) {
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
        throw std::logic_error("Qwen4Exp offload experts: the lent layers hold a workspace where "
                               "the ring goes (prepare_prompt before begin_window)");
    }
    // The copies into the ring wait for every fill issued before the lend (begin_window may have
    // lent the layers already, for this chunk or an earlier one of the prompt).
    std::array<cudaEvent_t, 2> wait{};
    const auto events = cache_->lend_events();
    for (std::size_t p = 0; p < events.size(); ++p) { wait[p] = events[p]; }
    stream_->begin_window(cache_.get(), wait[0], ring_first, ring_slots);
    if (peer_stream_obj_) {
        peer_stream_obj_->begin_window(cache_.get(), wait[1], ring_first, ring_slots);
    }
    streaming_ = true;
    if (options_.stream_cpu_tail && tokens <= options_.stream_cpu_max_tokens) {
        select_cpu_tail(tokens);
    }
}

void Qwen4OffloadExperts::run_peer_streamed(std::int32_t layer, const Qwen4ExpertBank& bank,
                                            const Tensor& x, const Tensor& ids,
                                            const Tensor& weights, Tensor& partial,
                                            WorkspaceArena& work, cudaStream_t stream) {
    if (!peer_stream_obj_) {
        throw std::logic_error("Qwen4Exp offload experts: rank 1 does not stream");
    }
    stream_call(1, layer, bank, x, ids, weights, partial, work, stream);
}

void Qwen4OffloadExperts::stream_call(int rank, std::int32_t layer, const Qwen4ExpertBank& bank,
                                      const Tensor& x, const Tensor& ids, const Tensor& weights,
                                      Tensor& partial, WorkspaceArena& work, cudaStream_t stream) {
    if (!open_ || kind_ != Qwen4Window::Prompt) {
        throw std::logic_error(
            "Qwen4Exp offload experts: a streamed call needs an open prompt window");
    }
    const std::int32_t T = x.ne[1];
    if (!streaming_) { open_stream(T); }
    Qwen4ExpertStream& s = rank == 0 ? *stream_ : *peer_stream_obj_;
    s.acquire(layer, stream);
    // Experts of this GPU's partition the layer leaves to the host executor (table -1), counted
    // when the copies were issued; the host computes the routed ones among them in parallel with
    // the device (rank 0 only: at tp 2 there is no CPU tail).
    bool host_experts = false;
    if (rank == 0) {
        const std::int32_t* t = s.host_table(layer);
        for (std::int32_t e = 0; e < kExperts && !host_experts; e += partitions_) {
            host_experts = t[e] < 0;
        }
    }
    const Tensor table(const_cast<std::int32_t*>(s.table(layer)), DType::I32, {kExperts});
    const float* divisor_base = rank == 0 ? memory_.divisors : peer_divisors_;
    const float* divisors     = divisor_base + static_cast<std::size_t>(layer) * kDivisorsPerLayer;
    const ops::MoeSlotsLayer view = slots_layer(bank, divisors, divisors + kGateUpDivisors, table);
    const ops::MoeSlotPool pool =
        slot_pool(rank == 0 ? memory_.pool : peer_pool_, pool_strides(),
                  layers_ * (options_.slots_per_layer + options_.elastic_columns));
    if (rank == 0) {
        if (host_experts) {
            mailbox_->publish_table(
                stream, layer, T, static_cast<const __nv_bfloat16*>(x.data),
                static_cast<const std::int32_t*>(ids.data), static_cast<const float*>(weights.data),
                static_cast<const std::int32_t*>(table.data), kExperts, log_offset(layer, T));
        } else {
            // The routing still reaches the cache policy (the prompt warms the decode cache).
            mailbox_->log_routes(stream, layer, T, static_cast<const std::int32_t*>(ids.data),
                                 log_offset(layer, T));
        }
    }
    auto scope = work.scope();
    WorkspaceArena scratch(
        work.alloc_bytes(ops::moe_grouped_nvfp4_workspace_bytes(ops::kMoeFlashNext, T)));
    Qwen4ColumnGroups* groups = qwen4_column_groups;
    const std::int32_t G      = groups != nullptr ? groups->group_columns : 0;
    if (G > 0 && !host_experts && T > G && groups->done == 0) {
        // In column groups, each reported as soon as its last piece is enqueued (its exchange
        // overlaps the later pieces). gate/up runs once over the whole call (each expert's
        // weights read once, not once per group); groups are whole pieces: the same bits.
        ops::moe_grouped_nvfp4(x, ids, weights, view, pool, partial, scratch, stream,
                               [&](std::int32_t first, std::int32_t n) {
                                   const std::int32_t end = first + n;
                                   if (end < T && end % G == 0) {
                                       groups->ready(groups->done, end - groups->done);
                                       groups->done = end;
                                   }
                               });
    } else {
        ops::moe_grouped_nvfp4(x, ids, weights, view, pool, partial, scratch, stream);
    }
    s.release(layer, stream);
    if (host_experts) { mailbox_->accumulate(stream, layer, T, static_cast<float*>(partial.data)); }
}

void Qwen4OffloadExperts::mixer_exchanged(std::int32_t layer, cudaStream_t stream) {
    if (streaming_ && layer < text_layers_) { stream_->mixer_exchanged(layer, stream); }
}

void Qwen4OffloadExperts::mixer_exchanged_peer(std::int32_t layer, cudaStream_t stream) {
    if (streaming_ && peer_stream_obj_ && layer < text_layers_) {
        peer_stream_obj_->mixer_exchanged(layer, stream);
    }
}

// The id of the capture `stream` takes part in, 0 when it is not capturing.
static unsigned long long qwen4_capture_id(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id          = 0;
    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id));
    return status == cudaStreamCaptureStatusActive ? id : 0;
}

void Qwen4OffloadExperts::exchanged(std::int32_t layer, cudaStream_t stream) {
    if (prefetch_pending_) {
        // A fork of the same capture (or of the same eager round) is joined; one left by a
        // capture that failed before reaching here is dropped: waiting for an event recorded in
        // another capture would invalidate this one.
        prefetch_pending_ = false;
        if (qwen4_capture_id(stream) == prefetch_capture_) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, prefetch_join_, 0));
        }
    }
    if (streaming_ && layer < text_layers_) { stream_->exchanged(layer, stream); }
}

void Qwen4OffloadExperts::exchanged_peer(std::int32_t layer, cudaStream_t stream) {
    if (streaming_ && peer_stream_obj_ && layer < text_layers_) {
        peer_stream_obj_->exchanged(layer, stream);
    }
}

void Qwen4OffloadExperts::select_cpu_tail(std::int32_t tokens) {
    // Per layer: the non-resident experts by predicted routes ascending (the previous prompt
    // window's counts scaled to this width); the CPU takes them in that order while its
    // estimated time (fixed cost weighted by the chance the expert is routed at all, plus a cost
    // per routed token) stays within the copy time of the experts still streamed.
    // The predicted routes come from the previous chunk only when it was a chunk of
    // this prompt (prompt_counts_fresh_); a new prompt assumes uniform routing (tokens * top-k /
    // experts per expert), taking first the experts the last prompt routed least.
    std::vector<CpuShareCandidate> order;
    for (std::int32_t l = 0; l < text_layers_; ++l) {
        auto& select = stream_select_[static_cast<std::size_t>(l)];
        std::fill(select.begin(), select.end(), 1);
        const bool lent = cache_->lent(l);
        cpu_share(
            prompt_counts_[static_cast<std::size_t>(l)],
            prompt_counts_tokens_[static_cast<std::size_t>(l)], prompt_counts_fresh_, tokens,
            options_.stream_cpu_expert_us, options_.stream_cpu_token_us, options_.stream_link_us,
            order, [&](std::int32_t e) { return !lent && cache_->published_slot(l, e) >= 0; },
            [&](std::int32_t e) { select[static_cast<std::size_t>(e)] = 0; });
        stream_->set_selection(l, select.data());
    }
}

void Qwen4OffloadExperts::select_gguf_cpu(std::int32_t tokens) {
    // ggml block banks at one GPU: per Text layer the non-resident experts (those the
    // window would read over PCIe) by predicted routes ascending, the CPU taking them while its
    // estimated time stays within the reads of the experts left to the GPU (select_cpu_tail's
    // rule with the GGUF costs).
    std::vector<CpuShareCandidate> order;
    for (std::int32_t l = 0; l < text_layers_; ++l) {
        std::int32_t* row = gguf_cpu_rows_.data() + static_cast<std::size_t>(l) * kExperts;
        std::fill(row, row + kExperts, 0);
        gguf_cpu_layers_[static_cast<std::size_t>(l)] = 0;
        cpu_share(
            prompt_counts_[static_cast<std::size_t>(l)],
            prompt_counts_tokens_[static_cast<std::size_t>(l)], prompt_counts_fresh_, tokens,
            options_.gguf_cpu_expert_us, options_.gguf_cpu_route_us, options_.gguf_link_us, order,
            // resident (upload_gguf_host_rows)
            [&](std::int32_t e) { return cache_->published_slot(l, e) >= 0; },
            [&](std::int32_t e) {
                row[e]                                        = -1;
                gguf_cpu_layers_[static_cast<std::size_t>(l)] = 1;
            });
    }
}

void Qwen4OffloadExperts::close_stream() noexcept {
    if (!streaming_) { return; }
    stream_->end_window();
    auto s = stream_->stats();
    if (peer_stream_obj_) {
        peer_stream_obj_->end_window();
        const auto& p = peer_stream_obj_->stats();
        s.streamed += p.streamed;
        s.bytes += p.bytes;
    }
    window_.streamed_experts = s.streamed;
    window_.streamed_bytes   = s.bytes;
    window_.streamed_layers  = s.layers;
    streaming_               = false;
}

std::int32_t Qwen4OffloadExperts::log_offset(std::int32_t layer, std::int32_t tokens) {
    if (layer < text_layers_) { return 0; }
    std::int32_t& next = extra_offset_[static_cast<std::size_t>(layer - text_layers_)];
    if (next + tokens > log_tokens_) { next = 0; }
    const std::int32_t at = next;
    next += tokens;
    return at;
}

void Qwen4OffloadExperts::require_executor() const {
    // A failed executor answers every doorbell with no partial (HostMoeMailbox), so every
    // non-resident expert would silently contribute nothing: fail the execution instead.
    if (mailbox_->failed()) {
        throw std::runtime_error("Qwen4Exp offload experts: the host expert executor failed: " +
                                 mailbox_->error());
    }
}

void Qwen4OffloadExperts::reclaim_lent(std::int32_t layers) {
    const auto first = static_cast<std::size_t>(cache_->lent_first());
    const auto count = static_cast<std::size_t>(layers);
    refill_lent(layers);
    if (options_.keep_decode_residency) {
        // The saved residency is spent; the next lending saves the layers' new one.
        for (std::size_t i = first; i < first + count; ++i) { lent_profile_[i].clear(); }
    }
}

void Qwen4OffloadExperts::refill_lent(std::int32_t layers) {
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

std::int32_t Qwen4OffloadExperts::ring_slots_for(std::int32_t ring_slots, std::int32_t partitions) {
    return partitions == 2 ? (ring_slots + 1) / 2 : ring_slots;
}

std::int32_t Qwen4OffloadExperts::ring_layers(std::int32_t ring_slots,
                                              std::span<const std::int32_t> layer_base,
                                              std::int32_t text_layers, std::int32_t partitions) {
    return layers_below(layer_base, text_layers, ring_slots_for(ring_slots, partitions));
}

std::int32_t Qwen4OffloadExperts::layers_below(std::span<const std::int32_t> layer_base,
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

std::int32_t Qwen4OffloadExperts::ring_columns(std::int32_t ring_slots, std::int32_t layers,
                                               std::int32_t columns) {
    if (layers < 1) { return 0; }
    const std::int32_t least  = (kExperts + layers - 1) / layers;
    const std::int32_t wanted = (kExperts + std::max(ring_slots, kExperts) + layers - 1) / layers;
    return columns < least ? 0 : std::min(columns, wanted);
}

std::int32_t Qwen4OffloadExperts::workspace_layers(std::span<const std::int32_t> layer_base,
                                                   std::int32_t text_layers,
                                                   std::int32_t ring_layers, std::int64_t slots,
                                                   std::int32_t partitions, bool column_ring) {
    if (slots < 1) { return 0; }
    if (column_ring) {
        const std::int32_t layers = layers_below(layer_base, text_layers, slots);
        return layers <= text_layers ? layers : 0;
    }
    const std::int32_t layers = layers_below(layer_base, text_layers - ring_layers, slots);
    return may_lend(layer_base, text_layers, ring_layers + layers, partitions) ? layers : 0;
}

std::int64_t Qwen4OffloadExperts::gguf_ring_bytes(std::span<const std::int64_t> slot_bytes,
                                                  std::int32_t text_layers,
                                                  std::int32_t partitions) {
    std::int64_t largest = 0;
    for (std::int32_t l = 0; l < text_layers && l < static_cast<std::int32_t>(slot_bytes.size());
         ++l) {
        largest = std::max(largest, slot_bytes[static_cast<std::size_t>(l)]);
    }
    return static_cast<std::int64_t>(gguf_ring_slots(partitions)) * largest;
}

std::int32_t Qwen4OffloadExperts::gguf_layers_below(std::span<const std::int32_t> layer_base,
                                                    std::span<const std::int64_t> slot_bytes,
                                                    std::int32_t end, std::int64_t bytes) {
    std::int64_t held = 0;
    std::int32_t n    = 0;
    while (held < bytes) {
        if (n >= end) { return std::max(end, 0) + 1; }
        ++n;
        const auto l = static_cast<std::size_t>(end - n);
        held += static_cast<std::int64_t>(layer_base[l]) * slot_bytes[l];
    }
    return n;
}

bool Qwen4OffloadExperts::may_lend(std::span<const std::int32_t> layer_base,
                                   std::int32_t text_layers, std::int32_t layers,
                                   std::int32_t partitions) {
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
Qwen4OffloadExperts::layer_slot_profile(std::int32_t layers, std::int32_t text_layers,
                                        std::int32_t slots_per_layer, std::int32_t elastic_columns,
                                        std::int32_t partitions, std::int32_t exclusive_layers) {
    std::vector<std::int32_t> base(static_cast<std::size_t>(std::max(layers, 0)), slots_per_layer);
    const auto cap =
        static_cast<std::int64_t>(kExperts / std::max(partitions, 1)) - elastic_columns;
    if (partitions != 2 || text_layers != 48 || (layers != 48 && layers != 49) ||
        slots_per_layer < 1 || cap < slots_per_layer) {
        return base;
    }
    // The slot demand curves (models/qwen3_5/qwen4_slot_curves.h): one base slot at a time to the
    // layer whose modelled GPU wait per decode window drops most (ties: the layer with fewer slots,
    // then the lower layer), each layer from min(kQwen4MinBaseSlots, slots_per_layer) and within
    // `cap`, until the pool (layers * slots_per_layer) is spent. A layer's curve is read at its
    // base slots plus the elastic columns (its resident experts on one GPU).
    const std::int64_t total = static_cast<std::int64_t>(layers) * slots_per_layer;
    const std::int32_t least = std::min(kQwen4MinBaseSlots, slots_per_layer);
    const auto& grid         = kQwen4SlotCurveSlots;
    auto wait                = [&](std::size_t l, std::int64_t slots) {
        const auto& c = kQwen4LayerSlotCurves[l];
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
    const std::vector<std::int32_t> plain(base.size(), least);
    base = allocate(plain);
    // The exclusive tier keeps tail / 2 experts per GPU in its layers' base slots (they have no
    // host copy): floors taken from the other layers when the allocation falls short, so a
    // smaller pool (less free VRAM) costs those layers slots instead of refusing the start.
    // Floors that do not fit the pool are left to the startup check, which names the layer.
    std::vector<std::int32_t> floors(base.size(), least);
    std::int64_t sum = 0;
    bool within      = true;
    bool short_of    = false;
    for (std::size_t l = 0; l < base.size(); ++l) {
        const std::int32_t f =
            qwen4_exclusive_tail(static_cast<std::int32_t>(l), exclusive_layers) / 2;
        floors[l] = std::max(least, f);
        sum += floors[l];
        within   = within && f <= cap;
        short_of = short_of || base[l] < f;
    }
    if (short_of && within && sum <= total) { base = allocate(floors); }
    return base;
}

std::int32_t Qwen4OffloadExperts::workspace_layers_for(std::int32_t columns) const noexcept {
    if (!gguf_) {
        // Where the ring is now; 0 for a chunk wider than that placement lends
        // (prompt_chunk_columns).
        for (const auto& [width, bytes] : options_.prompt_workspace_steps) {
            if (columns <= width) {
                return workspace_layers(layer_base_, text_layers_, lend_count_,
                                        (bytes + kLendSlotBytes - 1) / kLendSlotBytes, partitions_,
                                        ring_columns_ > 0);
            }
        }
        return 0;
    }
    if (workspace_layers_ == 0) { return workspace_layers_; }
    for (const auto& [width, bytes] : options_.prompt_workspace_steps) {
        if (columns <= width) {
            return std::min(workspace_layers_,
                            gguf_layers_below(layer_base_, gguf_slot_bytes_, lend_first_, bytes));
        }
    }
    return workspace_layers_;
}

std::int32_t Qwen4OffloadExperts::ring_columns_now() const noexcept {
    return column_ring_ ? ring_columns(options_.stream_ring_slots, layers_, active_columns()) : 0;
}

void Qwen4OffloadExperts::place_ring(std::int32_t columns) {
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

void Qwen4OffloadExperts::release_ring_columns() {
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

void Qwen4OffloadExperts::lend_prompt_layers(std::int32_t first) {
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

void Qwen4OffloadExperts::save_lent_residency(std::int32_t first, std::int32_t count) {
    if (!options_.keep_decode_residency) { return; }
    prompt_lent_from_ = std::min(prompt_lent_from_, first);
    save_residency(first, count);
}

void Qwen4OffloadExperts::save_residency(std::int32_t first, std::int32_t count) {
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

void Qwen4OffloadExperts::prepare_prompt(std::int32_t columns, std::int64_t begin,
                                         std::int64_t prompt_tokens) {
    prompt_columns_ = columns;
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

void Qwen4OffloadExperts::apply_pending_prompt() {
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

std::int32_t Qwen4OffloadExperts::prompt_arena_columns() const noexcept {
    return workspace_layers_ > 0 || wide_columns_[1] > 0 ? options_.base_chunk
                                                         : std::numeric_limits<std::int32_t>::max();
}

std::int32_t Qwen4OffloadExperts::prompt_chunk_columns() const noexcept {
    // ggml block banks lend every planned width next to their ring.
    if (gguf_ || (wide_columns_[0] == 0 && wide_columns_[1] == 0)) {
        return std::numeric_limits<std::int32_t>::max();
    }
    return std::max(options_.base_chunk, wide_columns_[ring_columns_now() > 0 ? 1 : 0]);
}

std::array<DeviceSpan, 2>
Qwen4OffloadExperts::prompt_workspace(std::span<const cudaStream_t> streams) {
    if (!open_ || kind_ != Qwen4Window::Prompt ||
        (workspace_layers_ == 0 && wide_columns_[1] == 0)) {
        throw std::logic_error("Qwen4Exp offload experts: no prompt workspace to lend");
    }
    const std::int32_t first = workspace_end() - chunk_workspace_layers_;
    if (chunk_workspace_layers_ == 0 || !cache_->lending() || cache_->lent_first() > first) {
        throw std::logic_error("Qwen4Exp offload experts: the prompt workspace is not lent "
                               "(prepare_prompt before begin_window)");
    }
    if (streams.size() != static_cast<std::size_t>(partitions_)) {
        throw std::invalid_argument("Qwen4Exp offload experts: one compute stream per GPU");
    }
    // The workspace: the base slots of layers [first, workspace_end()) of each GPU's slot-major
    // pool (one contiguous region of whole slots), the lent layers below the ring.
    std::int64_t begin = base_offset(first) * kLendSlotBytes;
    std::int64_t end   = base_offset(workspace_end()) * kLendSlotBytes;
    if (gguf_) {
        // ggml block banks: the arena bytes of those base slots (base slots are layer-ordered).
        const auto at = [&](std::int32_t layer) {
            const auto slot = static_cast<std::size_t>(base_offset(layer));
            return slot < gguf_pool_.slot_offset.size() && layer < layers_
                       ? gguf_pool_.slot_offset[slot]
                       : gguf_pool_.base_bytes;
        };
        begin = at(first);
        end   = at(lend_first_);
    }
    const auto events = cache_->lend_events();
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

void Qwen4OffloadExperts::begin_window(cudaStream_t stream, Qwen4Window kind) {
    if (open_) { throw std::logic_error("Qwen4Exp offload experts: window already open"); }
    require_executor();
    if (split_live_[0] != nullptr && !split_calibrated_ && kind == Qwen4Window::Decode) {
        finish_split_calibration(stream);
    }
    if (kind == Qwen4Window::Prompt &&
        (!snapshot_any_window_ || snapshot_last_kind_ == Qwen4Window::Decode)) {
        // A request begins (its first prompt window).
        if (!snapshot_blocks_.empty() && !cache_->lending()) {
            cache_->restore(snapshot_blocks_[static_cast<std::size_t>(
                snapshot_request_ % static_cast<std::int64_t>(snapshot_blocks_.size()))]);
        }
        ++snapshot_request_;
    }
    if (kind == Qwen4Window::Decode && snapshot_any_window_ &&
        snapshot_last_kind_ == Qwen4Window::Prompt && !options_.snapshot_save.empty()) {
        snapshot_save_block();
    }
    snapshot_any_window_ = true;
    snapshot_last_kind_  = kind;
    if (kind == Qwen4Window::Decode && after_prompt_ && options_.boost_windows > 0 &&
        options_.insert_cap > 0) {
        // The decode after a prompt refills the cache with its own experts faster.
        boost_left_ = options_.boost_windows;
        cache_->set_insert_cap(options_.boost_cap * partitions_);
    } else if (kind == Qwen4Window::Decode && boost_left_ > 0 && --boost_left_ == 0) {
        cache_->set_insert_cap(options_.insert_cap * partitions_);
    } else if (kind == Qwen4Window::Prompt && boost_left_ > 0) {
        boost_left_ = 0;
        cache_->set_insert_cap(options_.insert_cap * partitions_);
    }
    after_prompt_ = kind == Qwen4Window::Prompt;
    if (kind == Qwen4Window::Decode) {
        text_prompt_seen_ = false;
        prompt_new_       = false;
    }
    // The prompt is over: the ring's elastic columns go back to the cache first, so the lent
    // layers refill to their whole capacity.
    if (kind == Qwen4Window::Decode) { release_ring_columns(); }
    if (kind == Qwen4Window::Decode && cache_->lending()) {
        // The ring (and the borrowed workspace) goes back to the cache, its
        // layers refilled with the last prompt window's most routed experts.
        reclaim_lent(cache_->lent_count());
        // Validation: under NINFER_QWEN4_EXPERT_FREEZE=1 the refill lands before the first
        // decode window, so the decode residency no longer depends on copy timing.
        if (cache_->frozen() && std::getenv("NINFER_QWEN4_FREEZE_FLUSH") != nullptr) {
            cache_->flush();
        }
    }
    if (kind == Qwen4Window::Decode) {
        prompt_counts_fresh_ = false; // the next prompt chunk starts another prompt
    }
    if (kind == Qwen4Window::Decode && pending_prompt_) {
        // The new conversation's prompt updates the residency now that it is over (its
        // lent layers were just restored).
        apply_pending_prompt();
    }
    chunk_workspace_layers_ = 0;
    if (kind == Qwen4Window::Prompt && stream_ != nullptr && prompt_columns_ > 0) {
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
            chunk_workspace_layers_ = workspace_layers_for(prompt_columns_);
            if (chunk_workspace_layers_ == 0) {
                throw std::logic_error("Qwen4Exp offload experts: a prompt chunk of " +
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
    if (kind == Qwen4Window::Prompt && gguf_ && (workspace_layers_ > 0 || gguf_ring_slots_ > 0) &&
        prompt_columns_ > 0) {
        // ggml block banks: only the borrowed workspace (the zero-copy prefill has no
        // ring); the same early reclaim of layers a narrower chunk does not need.
        const bool wide = prompt_columns_ > prompt_arena_columns();
        if (wide) { chunk_workspace_layers_ = workspace_layers_for(prompt_columns_); }
        const std::int32_t needed = wide ? lend_first_ - chunk_workspace_layers_ : text_layers_;
        if (cache_->lending() && cache_->lent_first() < needed) {
            reclaim_lent(std::min(needed, text_layers_) - cache_->lent_first());
            if (early_reclaim_waits()) { cache_->flush(); }
        }
        if (wide) {
            lend_prompt_layers(needed);
        } else if (gguf_ring_slots_ > 0 && prompt_columns_ >= options_.gguf_stream_min_tokens &&
                   prompt_columns_ > ops::kMoeSlotsMaxTokens && !cache_->lending()) {
            lend_prompt_layers(lend_first_); // the ring alone
        }
    }
    const std::int32_t chunk_columns               = prompt_columns_;
    prompt_columns_                                = 0;
    const expert_cache::CacheCounters before_begin = cache_->counters();
    cache_->begin_window(window_streams(stream));
    if (kind == Qwen4Window::Prompt && gguf_ && options_.gguf_stream_min_tokens > 0) {
        upload_gguf_host_rows(stream, chunk_columns);
    }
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
    observed_             = 0;
    begin_ns_             = ops::host::HostMoeMailbox::now_ns();
    host_served_at_begin_ = mailbox_->host_experts_served();
    // From before the cache's begin_window: its fills (and publication waits) count to this window.
    at_begin_               = before_begin;
    window_                 = Qwen4OffloadWindowStats{};
    window_.kind            = kind;
    window_.publish_waits   = cache_->counters().publish_waits - before_begin.publish_waits;
    window_.publish_wait_us = cache_->counters().publish_wait_us - before_begin.publish_wait_us;
}

void Qwen4OffloadExperts::observe_layer(std::int32_t layer) {
    const ops::host::HostMoeRouteLog log = mailbox_->route_log(layer);
    const std::int32_t tokens            = static_cast<std::int32_t>(*log.tokens);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (tokens < 1 || tokens > log_tokens_) {
        throw std::logic_error("Qwen4Exp offload experts: routing log of layer " +
                               std::to_string(layer) + " holds " + std::to_string(tokens) +
                               " tokens");
    }
    expert_cache::count_routed(
        std::span<const std::int32_t>(log.ids, static_cast<std::size_t>(tokens) * kTopK), kExperts,
        routed_);
    if (routing_ != nullptr) {
        const std::int32_t header[4] = {static_cast<std::int32_t>(routing_windows_),
                                        kind_ == Qwen4Window::Prompt ? 1 : 0, layer, tokens};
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
    if (trace_ != nullptr && kind_ == Qwen4Window::Decode && layer < text_layers_) {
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
    if (kind_ == Qwen4Window::Prompt) {
        if (!options_.keep_decode_residency && cache_->lent(layer) &&
            layer < static_cast<std::int32_t>(lent_profile_.size())) {
            std::vector<expert_cache::Routed> hot(routed_.begin(), routed_.end());
            std::stable_sort(hot.begin(), hot.end(),
                             [](const auto& a, const auto& b) { return a.count > b.count; });
            auto& profile = lent_profile_[static_cast<std::size_t>(layer)];
            profile.clear();
            for (const auto& r : hot) { profile.push_back(r.expert); }
        }
        if (layer < static_cast<std::int32_t>(prompt_counts_.size())) {
            auto& counts = prompt_counts_[static_cast<std::size_t>(layer)];
            std::fill(counts.begin(), counts.end(), 0);
            for (const auto& r : routed_) { counts[static_cast<std::size_t>(r.expert)] = r.count; }
            prompt_counts_tokens_[static_cast<std::size_t>(layer)] = tokens;
            prompt_counts_fresh_                                   = true;
        }
    }
    if (kind_ == Qwen4Window::Prompt) {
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

void Qwen4OffloadExperts::observe_window(cudaStream_t stream) {
    if (!open_) { throw std::logic_error("Qwen4Exp offload experts: no open window"); }
    if (kind_ == Qwen4Window::Prompt && cache_->publish_lag() > 0) {
        // Deterministic publication retires nothing mid-window, so a chunk would issue no more
        // than the in-flight limit while timed fills keep the queue moving for its whole run
        // (e.g. the refill of layers reclaimed early). Draining the queue now, while the
        // device runs the chunk (seconds), lands the same backlog at a point fixed by the calls;
        // flush stops at fills that wait for a window.
        cache_->flush();
    }
    if (kind_ == Qwen4Window::Prompt && options_.warm_start) {
        observe_prompt_layers(stream);
        return;
    }
    if (kind_ == Qwen4Window::Prompt) {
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

void Qwen4OffloadExperts::observe_prompt_layers(cudaStream_t stream) {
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
        while (observed_ < text_layers_ && *mailbox_->route_log(observed_).published != 0) {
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

void Qwen4OffloadExperts::end_window(cudaStream_t stream) {
    if (!open_) { throw std::logic_error("Qwen4Exp offload experts: no open window"); }
    open_ = false;
    close_stream();
    cache_->end_window(window_streams(stream));
    for (std::int32_t layer = observed_; layer < layers_; ++layer) {
        if (*mailbox_->route_log(layer).published != 0) { observe_layer(layer); }
    }
    cache_->submit_fills();
    if (options_.warm_start && kind_ == Qwen4Window::Prompt && !options_.keep_decode_residency) {
        cache_->prioritize_queue(prompt_rank_);
    }
    cache_->poll();
    if (options_.freeze_after_prompt && kind_ == Qwen4Window::Prompt) {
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
    if (kind_ == Qwen4Window::Decode) {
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

void Qwen4OffloadExperts::abandon_window(cudaStream_t stream) noexcept {
    if (!open_) { return; }
    try {
        end_window(stream);
    } catch (...) {
        close_stream();
        open_ = false;
    }
}

void Qwen4OffloadExperts::run_peer_share(std::int32_t layer, const Tensor& x, const Tensor& ids,
                                         const Tensor& weights, Tensor& partial,
                                         WorkspaceArena& work, cudaStream_t stream) {
    if (!split_on_peer_ || layer < 0 || layer >= layers_) {
        throw std::logic_error("Qwen4Exp offload experts: no rank 1 miss-split share");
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
    const Qwen4ExpertBank& bank = banks_[static_cast<std::size_t>(layer)];
    const ops::MoeSlotPool& b   = bank.bank;
    ops::host::stage_device_share(stream, peer_.picks,
                                  {static_cast<const std::byte*>(b.gate_up_codes.base),
                                   static_cast<const std::byte*>(b.gate_up_scales.base),
                                   static_cast<const std::byte*>(b.down_codes.base),
                                   static_cast<const std::byte*>(b.down_scales.base)},
                                  peer_.staging, planar_strides());
    const float* divisors = peer_divisors_ + static_cast<std::size_t>(layer) * kDivisorsPerLayer;
    const Tensor table(peer_.stage_table, DType::I32, {kExperts});
    const ops::MoeSlotsLayer view = slots_layer(bank, divisors, divisors + kGateUpDivisors, table);
    const Tensor reads(peer_.reads, DType::I32, {kTopK, T});
    const ops::MoeSlotPool pool =
        slot_pool(peer_.staging, planar_strides(), ops::host::HostMoeSplit::kMaxReads);
    auto scope = work.scope();
    WorkspaceArena scratch(
        work.alloc_bytes(ops::moe_slots_nvfp4_workspace_bytes(ops::kMoeFlashNext, T)));
    ops::moe_slots_nvfp4(x, reads, weights, view, pool, ops::MoeSlotsOutput::Accumulate, partial,
                         scratch, stream);
}

// ---- Qwen4OffloadPeerExperts ------------------------------------------------------------------

void Qwen4OffloadPeerExperts::run(std::int32_t layer, const Qwen4ExpertBank& bank, const Tensor& x,
                                  const Tensor& ids, const Tensor& weights, Tensor& partial,
                                  WorkspaceArena& work, cudaStream_t stream) {
    require_operands(x, ids, weights, partial);
    if (layer < 0 || layer >= layers_) {
        throw std::invalid_argument("Qwen4Exp offload experts (rank 1): layer out of range");
    }
    const Tensor table(memory_.table + static_cast<std::size_t>(layer) * kExperts, DType::I32,
                       {kExperts});
    if (bank.gguf) {
        // ggml block banks: rank 1's resident experts of its partition, plus (zero-copy prefill
        // chunks) the rest of its partition read in place from the host bank.
        ops::MoeGgufLayer view = gguf_view(table, bank, layers_ * slots_per_layer_,
                                           memory_.slot_offsets, memory_.pool[0]);
        if (owner_ != nullptr && owner_->gguf_streams(layer, x.ne[1])) {
            const std::int32_t* row =
                memory_.stream_tables + static_cast<std::size_t>(layer) * kExperts;
            if (owner_->gguf_ring_copy(1, layer, stream)) {
                view.slot_table = Tensor(const_cast<std::int32_t*>(row), DType::I32, {kExperts});
                view.slots      = owner_->gguf_stream_slots();
                gguf_partial_grouped(x, ids, weights, view, partial, work, stream);
                owner_->gguf_ring_done(1, layer, stream);
                return;
            }
            view.host_table = row;
        }
        gguf_partial_grouped(x, ids, weights, view, partial, work, stream);
        return;
    }
    const float* divisors =
        memory_.divisors + static_cast<std::size_t>(layer) * Qwen4OffloadExperts::kDivisorsPerLayer;
    const ops::MoeSlotsLayer view = slots_layer(bank, divisors, divisors + kGateUpDivisors, table);
    const std::int32_t T          = x.ne[1];
    if (owner_ != nullptr && owner_->streams_call(layer, T)) {
        // A wide prefill call: rank 1 streams its partition into its own ring.
        owner_->run_peer_streamed(layer, bank, x, ids, weights, partial, work, stream);
        return;
    }
    const ops::MoeSlotPool pool =
        slot_pool(memory_.pool, Qwen4OffloadExperts::pool_strides(), layers_ * slots_per_layer_);
    auto scope = work.scope();
    WorkspaceArena scratch(work.alloc_bytes(ops::moe_slots_nvfp4_workspace_bytes(
        ops::kMoeFlashNext, std::min<std::int32_t>(T, ops::kMoeSlotsMaxTokens))));
    for (std::int32_t begin = 0; begin < T; begin += ops::kMoeSlotsMaxTokens) {
        const std::int32_t count = std::min(ops::kMoeSlotsMaxTokens, T - begin);
        Tensor out               = partial.slice(1, begin, count);
        ops::moe_slots_nvfp4(x.slice(1, begin, count), ids.slice(1, begin, count),
                             weights.slice(1, begin, count), view, pool, ops::MoeSlotsOutput::Store,
                             out, scratch, stream);
    }
    // A decode call's miss-split share computed here instead of rank 0 (rank balance).
    if (owner_ != nullptr && owner_->peer_shares() && T <= ops::kMoeSlotsMaxTokens) {
        owner_->run_peer_share(layer, x, ids, weights, partial, work, stream);
    }
}

void Qwen4OffloadExperts::finish_trace() {
    const auto records = mailbox_->trace();
    std::vector<std::int64_t> seen(static_cast<std::size_t>(layers_), 0);
    for (const auto& r : records) {
        window_.cpu_us += 1e-3 * static_cast<double>(r.done_ns - r.seen_ns);
        window_.cpu_experts += r.experts;
        if (r.layer >= 0 && r.layer < layers_ && seen[static_cast<std::size_t>(r.layer)] == 0) {
            seen[static_cast<std::size_t>(r.layer)] = r.seen_ns;
        }
    }
    if (kind_ == Qwen4Window::Decode) {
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
    if (kind_ == Qwen4Window::Decode) {
        add(decode_sum_, window_);
        ++decode_windows_;
    }
    if ((windows_ & 63) == 0) { std::fflush(trace_); }
}

} // namespace ninfer::models::qwen3_5::execution
