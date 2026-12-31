// ninfer::ops - relu² routed experts (moe_relu2.h): validate the public contract, describe where
// the experts are (bank rows or slot planes), carve the workspace, launch. Every Op runs the same
// two routes (launch.h) over passes of tokens: passes of at most kMoeSlotsMaxTokens tokens the
// decode kernels (decode.cu: the distinct experts of the pass, their tokens as the columns of the
// products), wider passes the tile kernels (wide.cu: columns grouped by expert, the up and down
// tiles, the merge). Both compute each (row, column) with the same chains, so a column's result
// does not depend on the call, the route or the pass.
#include "ninfer/ops/moe_relu2.h"

#include "ops/moe_relu2/launch.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

constexpr std::int32_t kMaxTopK = 64;
// Columns of one pass (bounds the workspace of wide calls).
constexpr std::int64_t kMaxColumns = 65535;

static_assert(kMoeM5Nano.hidden == detail::kRelu2Hidden &&
              kMoeM5Nano.intermediate == detail::kRelu2Intermediate &&
              kMoeSlotsMaxTokens == detail::kRelu2DecodeTokens &&
              kMaxTopK == detail::kRelu2MaxTopK);

void require(bool condition, const char* op, const std::string& message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

void require_dense(const Tensor& t, DType dtype, const char* op, const char* label) {
    require(t.dtype == dtype && t.data != nullptr && t.is_contiguous() && t.numel() > 0, op,
            std::string(label) + " must be contiguous and non-empty with the expected dtype");
}

bool matrix(const Tensor& t, std::int64_t rows, std::int64_t columns) {
    return t.ne[0] == rows && t.ne[1] == columns && t.ne[2] == 1 && t.ne[3] == 1;
}

constexpr std::size_t align256(std::size_t value) { return (value + 255) / 256 * 256; }

std::size_t hidden_bytes(std::int64_t columns) {
    return static_cast<std::size_t>(columns) * kMoeM5Nano.intermediate * sizeof(std::uint16_t);
}

// Workspace of passes of at most `tokens` tokens: the decode route's, or the wide route's h, o and
// plan for `keys` keys and no less than the decode route's, which a last pass of few tokens takes
// (its o is larger per column). Never decreasing in `tokens`.
std::size_t pass_bytes(std::int64_t tokens, std::int32_t top_k, std::int32_t keys) {
    const std::int64_t narrow = std::min<std::int64_t>(tokens, kMoeSlotsMaxTokens);
    const std::size_t decode  = detail::relu2_decode_bytes(static_cast<int>(narrow), top_k);
    if (tokens == narrow) { return decode; }
    const std::int64_t columns = tokens * top_k;
    return std::max(
        decode,
        align256(hidden_bytes(columns)) +
            align256(static_cast<std::size_t>(columns) * kMoeM5Nano.hidden * sizeof(float)) +
            align256(detail::relu2_plan_bytes(keys, static_cast<int>(columns))));
}

// x [H,T], ids and weights [k,T], out FP32 [H,T]: returns T and k.
std::pair<std::int32_t, std::int32_t> check_io(const Tensor& x, const Tensor& ids,
                                               const Tensor& weights, const Tensor& out,
                                               const char* op) {
    require_dense(x, DType::BF16, op, "x");
    require_dense(ids, DType::I32, op, "ids");
    require_dense(weights, DType::FP32, op, "weights");
    require_dense(out, DType::FP32, op, "out");
    const std::int32_t tokens = x.ne[1], top_k = ids.ne[0];
    require(matrix(x, kMoeM5Nano.hidden, tokens), op, "x must be [768,T]");
    require(top_k >= 1 && top_k <= kMaxTopK, op, "k outside [1, 64]");
    require(matrix(ids, top_k, tokens) && matrix(weights, top_k, tokens), op,
            "ids and weights must be [k,T]");
    require(matrix(out, kMoeM5Nano.hidden, tokens), op, "out must be [768,T]");
    require(reinterpret_cast<std::uintptr_t>(x.data) % 16 == 0, op, "x must be 16-byte aligned");
    return {tokens, top_k};
}

// The codes and scales of one bank view: whole rows of a resident mxfp4 parent.
struct BankPlane {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* scales = nullptr;
    std::uint64_t first_row    = 0; // in the parent
    std::uint64_t rows         = 0;
};

BankPlane resolve_plane(const WeightView& view, std::uint64_t columns, const char* op,
                        const char* label) {
    const std::string name(label);
    require(view.shape.size() == 2 && view.shape[1] == columns, op,
            name + " must be a matrix of " + std::to_string(columns) + " columns");
    const WeightRegion region  = contiguous_weight_region(view);
    const WeightParent& parent = *region.parent;
    const WeightGeometry& g    = parent.geometry;
    require(parent.data != nullptr, op, name + " parent is not resident");
    require(g.format == QType::MXFP4_E2M1_G32_UE8M0 && g.layout == QuantLayout::BlockScaleK32, op,
            name + " must be mxfp4_e2m1_g32_ue8m0 block_scale_k32_v1");
    require(g.shape.size() == 2 && g.shape[1] == columns && region.begin % columns == 0, op,
            name + " must be whole rows of a matrix parent");
    const std::uint64_t row_begin = region.begin / columns;
    const auto* data              = reinterpret_cast<const std::uint8_t*>(parent.data);
    BankPlane plane;
    plane.codes     = data + row_begin * g.code_bytes_per_row;
    plane.scales    = data + g.scale_offset + row_begin * g.scale_bytes_per_row;
    plane.first_row = row_begin;
    plane.rows      = view.shape[0];
    require(reinterpret_cast<std::uintptr_t>(plane.codes) % 16 == 0, op,
            name + " codes must be 16-byte aligned");
    return plane;
}

// The routes over passes of at most `pass` tokens (`keys`: the plan's key count); `pieces`
// reports each pass when set. The caller checked that the workspace holds
// pass_bytes(pass, top_k, keys).
void run(const detail::Relu2Source& source, std::int32_t keys, const Tensor& x, const Tensor& ids,
         const Tensor& weights, std::int32_t tokens, std::int32_t top_k, std::int32_t pass,
         bool accumulate, Tensor& out, WorkspaceArena& workspace, cudaStream_t stream,
         const MoeGroupedPieceDone* pieces) {
    auto scope              = workspace.scope();
    const std::int64_t cols = static_cast<std::int64_t>(pass) * top_k;
    auto* work =
        static_cast<std::uint8_t*>(workspace.alloc_bytes(pass_bytes(pass, top_k, keys)).data);
    detail::Relu2WideWork wide;
    if (pass > kMoeSlotsMaxTokens) {
        wide.hidden = reinterpret_cast<std::uint16_t*>(work);
        wide.o      = reinterpret_cast<float*>(work + align256(hidden_bytes(cols)));
        wide.plan   = reinterpret_cast<std::int32_t*>(
            work + align256(hidden_bytes(cols)) +
            align256(static_cast<std::size_t>(cols) * kMoeM5Nano.hidden * sizeof(float)));
    }
    const auto* xs = static_cast<const std::uint16_t*>(x.data);
    const auto* is = static_cast<const std::int32_t*>(ids.data);
    const auto* ws = static_cast<const float*>(weights.data);
    auto* os       = static_cast<float*>(out.data);
    for (std::int32_t first = 0; first < tokens; first += pass) {
        const std::int32_t count = std::min(pass, tokens - first);
        const std::int64_t at    = static_cast<std::int64_t>(first) * top_k;
        const std::int64_t row   = static_cast<std::int64_t>(first) * kMoeM5Nano.hidden;
        if (count <= kMoeSlotsMaxTokens) {
            detail::relu2_decode_launch(source, xs + row, is + at, ws + at, count, top_k,
                                        accumulate, work, os + row, stream);
        } else {
            detail::relu2_wide_launch(source, keys, xs + row, is + at, ws + at, count, top_k,
                                      accumulate, wide, os + row, stream);
        }
        if (pieces != nullptr) { (*pieces)(first, count); }
    }
}

std::int32_t max_pass(std::int32_t top_k) { return static_cast<std::int32_t>(kMaxColumns / top_k); }

detail::Relu2Source pool_source(const Relu2SlotsLayer& layer, const Relu2SlotPool& pool,
                                const char* op) {
    require(layer.geometry == kMoeM5Nano, op, "geometry must be kMoeM5Nano");
    require(pool.slots >= 1, op, "the pool needs at least one slot");
    require(pool.down_layout == Relu2DownLayout::NeuronMajor, op,
            "the down planes must be neuron-major");
    const auto& g = layer.geometry;
    require(layer.slot_table.dtype == DType::I32 && layer.slot_table.data != nullptr &&
                layer.slot_table.is_contiguous() && layer.slot_table.numel() >= 1 &&
                layer.slot_table.numel() <= (1LL << 30),
            op, "slot_table must be a non-empty contiguous I32 vector");
    const auto plane = [&](const MoeSlotPlane& p, std::int64_t bytes, std::int64_t align,
                           const char* label) {
        require(p.base != nullptr && p.stride >= bytes &&
                    reinterpret_cast<std::uintptr_t>(p.base) % align == 0 && p.stride % align == 0,
                op, std::string(label) + " plane: base, stride and alignment");
        return static_cast<const std::uint8_t*>(p.base);
    };
    detail::Relu2Source s;
    s.up_codes           = plane(pool.up_codes, g.up_code_bytes(), 16, "up_codes");
    s.up_scales          = plane(pool.up_scales, g.up_scale_bytes(), 4, "up_scales");
    s.down_codes         = plane(pool.down_codes, g.down_code_bytes(), 16, "down_codes");
    s.down_scales        = plane(pool.down_scales, g.down_scale_bytes(), 4, "down_scales");
    s.up_codes_stride    = pool.up_codes.stride;
    s.up_scales_stride   = pool.up_scales.stride;
    s.down_codes_stride  = pool.down_codes.stride;
    s.down_scales_stride = pool.down_scales.stride;
    s.slot_table         = static_cast<const std::int32_t*>(layer.slot_table.data);
    s.count              = static_cast<std::int32_t>(layer.slot_table.numel());
    s.slots              = pool.slots;
    return s;
}

} // namespace

std::size_t moe_bank_relu2_workspace_bytes(std::int32_t top_k, std::int32_t intermediate,
                                           std::int32_t max_tokens) {
    constexpr const char* op = "moe_bank_relu2_workspace_bytes";
    require(top_k >= 1 && top_k <= kMaxTopK && intermediate == kMoeM5Nano.intermediate &&
                max_tokens >= 1,
            op, "k in [1, 64], I = 4096 and T >= 1");
    return pass_bytes(std::min(max_tokens, max_pass(top_k)), top_k, detail::kRelu2PlanKeys);
}

void moe_bank_relu2(const Tensor& x, const Tensor& ids, const Tensor& weights,
                    const MoeBankRelu2& bank, MoeBankOutput mode, Tensor& partial,
                    WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op         = "moe_bank_relu2";
    const auto [tokens, top_k]       = check_io(x, ids, weights, partial, op);
    const std::uint64_t hidden       = kMoeM5Nano.hidden;
    const std::uint64_t intermediate = kMoeM5Nano.intermediate;
    require(bank.first_expert >= 0, op, "first_expert must be non-negative");
    require(bank.down_layout == Relu2DownLayout::NeuronMajor, op,
            "the down bank must be neuron-major");
    const BankPlane up   = resolve_plane(bank.up, hidden, op, "up");
    const BankPlane down = resolve_plane(bank.down, intermediate, op, "down");
    require(down.first_row % hidden == 0 && down.rows % hidden == 0, op,
            "down must be the rows of whole experts, E' * H");
    const std::uint64_t experts = down.rows / hidden;
    require(experts >= 1 &&
                experts <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max() -
                                                      bank.first_expert),
            op, "E' outside the id range");
    require(up.rows == experts * intermediate, op, "up rows must be E' * I");

    detail::Relu2Source s;
    s.up_codes           = up.codes;
    s.up_scales          = up.scales;
    s.down_codes         = down.codes;
    s.down_scales        = down.scales;
    s.up_codes_stride    = kMoeM5Nano.up_code_bytes();
    s.up_scales_stride   = kMoeM5Nano.up_scale_bytes();
    s.down_codes_stride  = kMoeM5Nano.down_code_bytes();
    s.down_scales_stride = kMoeM5Nano.down_scale_bytes();
    s.first_expert       = bank.first_expert;
    s.count              = static_cast<std::int32_t>(experts);

    // Tokens per pass: as many as the workspace holds (all of them up to max_pass when E' is at
    // most kRelu2PlanKeys); fewer passes read the weights fewer times. A column's bits depend on
    // its pass only through its being narrow or wide.
    const std::size_t start = (workspace.used() + 255) / 256 * 256;
    const std::size_t room  = workspace.capacity() > start ? workspace.capacity() - start : 0;
    std::int32_t pass       = std::min(tokens, max_pass(top_k));
    while (pass > 1 && pass_bytes(pass, top_k, s.count) > room) { --pass; }
    require(pass_bytes(pass, top_k, s.count) <= room, op,
            "workspace below moe_bank_relu2_workspace_bytes(k, I, T)");
    run(s, s.count, x, ids, weights, tokens, top_k, pass, mode == MoeBankOutput::Accumulate,
        partial, workspace, stream, nullptr);
}

std::size_t moe_slots_relu2_workspace_bytes(const Relu2ExpertGeometry& geometry,
                                            std::int32_t max_tokens) {
    constexpr const char* op = "moe_slots_relu2_workspace_bytes";
    require(geometry == kMoeM5Nano && max_tokens >= 1 && max_tokens <= kMoeSlotsMaxTokens, op,
            "kMoeM5Nano and T in [1, 8]");
    return pass_bytes(max_tokens, geometry.top_k, 0);
}

void moe_slots_relu2(const Tensor& x, const Tensor& routed_ids, const Tensor& routed_weights,
                     const Relu2SlotsLayer& layer, const Relu2SlotPool& pool, MoeSlotsOutput mode,
                     Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op   = "moe_slots_relu2";
    const auto [tokens, top_k] = check_io(x, routed_ids, routed_weights, out, op);
    require(tokens <= kMoeSlotsMaxTokens, op, "T must be at most 8");
    const auto s = pool_source(layer, pool, op);
    require(top_k == layer.geometry.top_k, op, "ids must be [K,T]");
    run(s, s.count, x, routed_ids, routed_weights, tokens, top_k, tokens,
        mode == MoeSlotsOutput::Accumulate, out, workspace, stream, nullptr);
}

std::size_t moe_grouped_relu2_workspace_bytes(const Relu2ExpertGeometry& geometry,
                                              std::int32_t max_tokens) {
    constexpr const char* op = "moe_grouped_relu2_workspace_bytes";
    require(geometry == kMoeM5Nano && max_tokens >= 1, op, "kMoeM5Nano and T >= 1");
    return pass_bytes(std::min(max_tokens, kMoeGroupedRelu2Columns), geometry.top_k,
                      geometry.experts);
}

void moe_grouped_relu2(const Tensor& x, const Tensor& routed_ids, const Tensor& routed_weights,
                       const Relu2SlotsLayer& layer, const Relu2SlotPool& pool, Tensor& out,
                       WorkspaceArena& workspace, cudaStream_t stream) {
    moe_grouped_relu2(x, routed_ids, routed_weights, layer, pool, out, workspace, stream,
                      MoeGroupedPieceDone{});
}

void moe_grouped_relu2(const Tensor& x, const Tensor& routed_ids, const Tensor& routed_weights,
                       const Relu2SlotsLayer& layer, const Relu2SlotPool& pool, Tensor& out,
                       WorkspaceArena& workspace, cudaStream_t stream,
                       const MoeGroupedPieceDone& piece_done) {
    constexpr const char* op   = "moe_grouped_relu2";
    const auto [tokens, top_k] = check_io(x, routed_ids, routed_weights, out, op);
    const auto s               = pool_source(layer, pool, op);
    require(top_k == layer.geometry.top_k, op, "ids must be [K,T]");
    require(s.count == layer.geometry.experts, op, "slot_table must have E entries");
    require(static_cast<std::int64_t>(pool.slots) * kMoeM5Nano.hidden <
                std::numeric_limits<std::int32_t>::max(),
            op, "pool.slots * H must stay below 2^31");
    const std::int32_t pass = std::min(tokens, kMoeGroupedRelu2Columns);
    if (piece_done) {
        // One report per piece of kMoeGroupedRelu2Columns columns; a narrower call reports [0, T).
        run(s, s.count, x, routed_ids, routed_weights, tokens, top_k, pass, false, out, workspace,
            stream, &piece_done);
    } else {
        run(s, s.count, x, routed_ids, routed_weights, tokens, top_k, pass, false, out, workspace,
            stream, nullptr);
    }
}

} // namespace ninfer::ops
