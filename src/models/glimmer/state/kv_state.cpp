#include "models/glimmer/state/kv_state.h"

#include "core/device.h"
#include "core/settled_copy.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer {
namespace {

constexpr std::size_t kAlign = 256;

std::int32_t extent(std::uint64_t value, const char* what) {
    if (value == 0 || value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Glimmer KV state: ") + what + " is out of range");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

KvStateLayout plan_kv_state(LayoutBuilder& builder, const TextConfig& config,
                            std::uint32_t max_context, std::uint32_t lanes,
                            std::uint32_t pool_pages) {
    if (max_context == 0 || config.layer_types.empty() || lanes == 0) {
        throw std::invalid_argument("Glimmer KV state needs layers, a context and a lane");
    }
    const std::size_t layers = config.layer_types.size();
    KvStateLayout out;
    out.max_context = max_context;
    out.lanes       = lanes;
    out.pages       = (max_context + kKvStatePageTokens - 1) / kKvStatePageTokens;
    out.pool_pages  = pool_pages;
    out.kinds       = config.layer_types;
    out.index.assign(layers, 0);
    std::uint32_t locals = 0, globals = 0;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        out.index[layer] = out.kinds[layer] == LayerKind::Global ? globals++ : locals++;
    }

    const std::int32_t D   = extent(config.head_dim, "head dimension");
    const std::int32_t Hkv = extent(config.num_key_value_heads, "KV heads");
    const std::int32_t P   = extent(out.pages, "page count");
    const std::int32_t L   = extent(lanes, "lane count");
    const std::int32_t PL =
        extent(pool_pages != 0 ? pool_pages : std::uint64_t(out.pages) * lanes, "page count");
    if (locals > 0) {
        out.ring = plan_ring_kv(builder, locals, ring_capacity(config.sliding_window), Hkv, D, L);
    }
    for (std::uint32_t g = 0; g < globals; ++g) {
        const std::string label = "Glimmer global layer " + std::to_string(g);
        out.global_k.push_back(builder.add_tensor(DType::BF16, {D, kKvStatePageTokens, Hkv, PL},
                                                  kAlign, label + " K pages"));
        out.global_v.push_back(builder.add_tensor(DType::BF16, {D, kKvStatePageTokens, Hkv, PL},
                                                  kAlign, label + " V pages"));
    }
    out.table = builder.add_tensor(DType::I32, {P, L}, kAlign, "Glimmer block table");
    out.row   = builder.add_tensor(DType::I32, {L}, kAlign, "Glimmer batch rows");
    // One word per (column, KV head) of the widest decode-route call.
    const std::int32_t columns = 16 * std::min<std::int32_t>(L, 8);
    out.arrivals =
        builder.add_tensor(DType::I32, {columns * Hkv}, kAlign, "Glimmer attention arrivals");
    out.bytes = builder.finish(kAlign, "Glimmer KV state");
    return out;
}

std::vector<ByteRange> lane_rings(const KvStateLayout& layout, std::uint32_t lane) {
    if (lane >= layout.lanes) { throw std::logic_error("Glimmer KV state has no such lane"); }
    std::vector<ByteRange> out;
    const auto add = [&](const TensorRegion& plane) {
        const std::size_t bytes  = plane.region.bytes / layout.lanes;
        const std::size_t offset = plane.region.offset + lane * bytes;
        if (!out.empty() && out.back().offset + out.back().bytes == offset) {
            out.back().bytes += bytes;
        } else {
            out.push_back({.offset = offset, .bytes = bytes});
        }
    };
    for (std::size_t layer = 0; layer < layout.ring.k.size(); ++layer) {
        add(layout.ring.k[layer]);
        add(layout.ring.v[layer]);
    }
    return out;
}

std::vector<ByteRange> page_ranges(const KvStateLayout& layout, std::uint32_t page) {
    std::vector<ByteRange> out;
    out.reserve(2U * layout.global_k.size());
    const auto add = [&](const TensorRegion& plane) {
        const auto pages = std::uint32_t(plane.shape[3]);
        if (page >= pages) { throw std::logic_error("Glimmer KV state has no such page"); }
        const std::size_t bytes = plane.region.bytes / pages;
        out.push_back({.offset = plane.region.offset + page * bytes, .bytes = bytes});
    };
    for (std::size_t layer = 0; layer < layout.global_k.size(); ++layer) {
        add(layout.global_k[layer]);
        add(layout.global_v[layer]);
    }
    return out;
}

KvState::KvState(DeviceSpan backing, const KvStateLayout& layout)
    : layout_(layout), backing_(backing) {
    if (backing.data == nullptr || backing.bytes < layout.bytes) {
        throw std::invalid_argument("Glimmer KV state backing is smaller than its layout");
    }
    if (!layout_.ring.k.empty()) { ring_ = std::make_unique<RingKv>(backing, layout_.ring); }
    table_    = layout_.table.bind(backing);
    rows_     = layout_.row.bind(backing);
    arrivals_ = layout_.arrivals.bind(backing);
    CUDA_CHECK(cudaMemset(arrivals_.data, 0, layout_.arrivals.region.bytes));
    row_ = Tensor(rows_.data, DType::I32, {1});
    // Without a pool lane l's row maps page p to l * pages + p; with one, every entry starts at
    // pool page 0 until map_pages.
    std::vector<std::int32_t> identity(std::size_t(layout_.pages) * layout_.lanes, 0);
    if (layout_.pool_pages == 0) { std::iota(identity.begin(), identity.end(), 0); }
    copy_to_device(table_.data, identity.data(), identity.size() * sizeof(std::int32_t));
    CUDA_CHECK(cudaDeviceSynchronize());
}

KvState::~KvState() = default;

void KvState::reset(cudaStream_t stream) const {
    if (layout_.lanes != 1) {
        throw std::logic_error("Glimmer KV state: reset() clears the only lane");
    }
    CUDA_CHECK(cudaMemsetAsync(rows_.data, 0, layout_.row.region.bytes, stream));
}

void KvState::map_pages(std::uint32_t lane, std::uint32_t first,
                        std::span<const std::int32_t> pages) const {
    if (layout_.pool_pages == 0 || lane >= layout_.lanes || first > layout_.pages ||
        pages.size() > layout_.pages - first ||
        std::any_of(pages.begin(), pages.end(), [&](std::int32_t page) {
            return page < 0 || std::uint32_t(page) >= layout_.pool_pages;
        })) {
        throw std::logic_error("Glimmer KV state: pages outside the pool or the lane");
    }
    if (pages.empty()) { return; }
    copy_to_device(static_cast<std::int32_t*>(table_.data) + std::size_t(lane) * layout_.pages +
                       first,
                   pages.data(), pages.size() * sizeof(std::int32_t));
}

Tensor KvState::rows(std::int32_t count) const {
    if (count < 1 || std::uint32_t(count) > layout_.lanes) {
        throw std::logic_error("Glimmer KV state: more batch rows than lanes");
    }
    return Tensor(rows_.data, DType::I32, {count});
}

bool KvState::global(std::uint32_t layer) const {
    return layout_.kinds.at(layer) == LayerKind::Global;
}

ops::GlimmerRingView KvState::ring(std::uint32_t layer) const {
    if (global(layer)) { throw std::logic_error("Glimmer KV state: a global layer has no ring"); }
    ops::GlimmerRingView view = ring_->layer_view(layout_.index[layer]);
    view.arrivals             = arrivals_;
    return view;
}

ops::GlimmerPagedView KvState::pages(std::uint32_t layer) const {
    if (!global(layer)) { throw std::logic_error("Glimmer KV state: a local layer has no pages"); }
    const std::uint32_t g = layout_.index[layer];
    return {.k_pages      = layout_.global_k.at(g).bind(backing_),
            .v_pages      = layout_.global_v.at(g).bind(backing_),
            .block_tables = table_,
            .arrivals     = arrivals_};
}

} // namespace ninfer::models::glimmer
