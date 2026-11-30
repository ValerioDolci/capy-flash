#include "models/inkling2/state/visit_state.h"

#include "core/device.h"
#include "ninfer/ops/short_conv.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

constexpr std::size_t kAlign = 256;

std::int32_t extent(std::uint64_t value, const char* what) {
    if (value == 0 || value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string("Inkling 2 visit state: ") + what +
                                    " is out of range");
    }
    return static_cast<std::int32_t>(value);
}

} // namespace

VisitStateLayout plan_visit_state(LayoutBuilder& builder, const TextConfig& config,
                                  std::uint32_t max_context, std::uint32_t lanes,
                                  std::uint32_t pool_pages) {
    if (max_context == 0 || config.visits.empty() || lanes == 0 ||
        (pool_pages != 0 && lanes == 1)) {
        throw std::invalid_argument("Inkling 2 visit state needs a schedule, a context and a lane");
    }
    const std::size_t slots = config.visits.size();
    VisitStateLayout out;
    out.max_context = max_context;
    out.lanes       = lanes;
    out.pages       = (max_context + kVisitStatePageTokens - 1) / kVisitStatePageTokens;
    out.pool_pages  = pool_pages;
    out.kinds.assign(slots, LayerKind::Local);
    out.index.assign(slots, 0);
    std::vector<bool> seen(slots, false);
    for (const Visit& visit : config.visits) {
        if (visit.slot >= slots || seen[visit.slot]) {
            throw std::invalid_argument("Inkling 2 visit slots are not a permutation");
        }
        seen[visit.slot]      = true;
        out.kinds[visit.slot] = visit.kind;
    }
    std::uint32_t locals = 0, globals = 0;
    for (std::size_t slot = 0; slot < slots; ++slot) {
        out.index[slot] = out.kinds[slot] == LayerKind::Global ? globals++ : locals++;
    }

    const std::int32_t D   = extent(config.head_dim, "head dimension");
    const std::int32_t Hkv = extent(config.num_key_value_heads, "KV heads");
    const std::int32_t C   = extent(config.key_width(), "KV channels");
    const std::int32_t H   = extent(config.hidden_size, "hidden size");
    const std::int32_t P   = extent(out.pages, "page count");
    const std::int32_t L   = extent(lanes, "lane count");
    const std::int32_t PL =
        extent(pool_pages != 0 ? pool_pages : std::uint64_t(out.pages) * lanes, "page count");
    if (locals > 0) {
        out.ring = plan_cyclic_kv_cache(builder, locals,
                                        config.sliding_window + kVisitStateMaxDrafts, Hkv, D, L);
    }
    for (std::uint32_t g = 0; g < globals; ++g) {
        const std::string label = "Inkling 2 global visit " + std::to_string(g);
        out.global_k.push_back(builder.add_tensor(DType::BF16, {D, kVisitStatePageTokens, Hkv, PL},
                                                  kAlign, label + " K pages"));
        out.global_v.push_back(builder.add_tensor(DType::FP16, {D, kVisitStatePageTokens, Hkv, PL},
                                                  kAlign, label + " V pages"));
    }
    out.table = builder.add_tensor(DType::I32, {P, L}, kAlign, "Inkling 2 block table");
    const std::int32_t taps = ops::kShortConvTaps - 1;
    const auto add_tails    = [&](const std::string& label) {
        return std::array<TensorRegion, 4>{
            builder.add_tensor(DType::BF16, {C, taps}, kAlign, label + " K tail"),
            builder.add_tensor(DType::BF16, {C, taps}, kAlign, label + " V tail"),
            builder.add_tensor(DType::BF16, {H, taps}, kAlign, label + " attention tail"),
            builder.add_tensor(DType::BF16, {H, taps}, kAlign, label + " ffn tail")};
    };
    out.tails.reserve(slots);
    for (std::size_t slot = 0; slot < slots; ++slot) {
        out.tails.push_back(add_tails("Inkling 2 visit slot " + std::to_string(slot)));
    }
    const std::size_t first = out.tails.front()[0].region.offset;
    const auto end_of       = [](const std::array<TensorRegion, 4>& t) {
        return t[3].region.offset + t[3].region.bytes;
    };
    out.row_bytes = end_of(out.tails.back()) - first;
    if (lanes > 1) {
        // Working rows 1.. and the parked blocks repeat row 0's block at the same alignment.
        for (std::uint32_t block = 1; block < 2 * lanes; ++block) {
            const std::string label = "Inkling 2 tails block " + std::to_string(block);
            std::size_t begin = 0, end = 0;
            for (std::size_t slot = 0; slot < slots; ++slot) {
                const std::array<TensorRegion, 4> t = add_tails(label);
                if (slot == 0) { begin = t[0].region.offset; }
                end = end_of(t);
            }
            if (block == 1) { out.row_stride = begin - first; }
            if (end - begin != out.row_bytes || out.row_stride < out.row_bytes ||
                begin != first + std::size_t(block) * out.row_stride) {
                throw std::logic_error("Inkling 2 visit state tails blocks are not evenly spaced");
            }
            if (block >= lanes) { out.parked.push_back(begin); }
        }
    }
    out.row        = builder.add_tensor(DType::I32, {L}, kAlign, "Inkling 2 batch row");
    out.zero_begin = out.tails.front()[0].region.offset;
    out.zero_end   = out.row.region.offset + out.row.region.bytes;
    out.bytes      = builder.finish(kAlign, "Inkling 2 visit state");
    return out;
}

VisitState::VisitState(DeviceSpan backing, const VisitStateLayout& layout)
    : layout_(layout), backing_(backing) {
    if (backing.data == nullptr || backing.bytes < layout.bytes) {
        throw std::invalid_argument("Inkling 2 visit state backing is smaller than its layout");
    }
    if (!layout_.ring.k.empty()) { ring_ = std::make_unique<CyclicKVCache>(backing, layout_.ring); }
    table_ = layout_.table.bind(backing);
    rows_  = layout_.row.bind(backing);
    row_   = Tensor(rows_.data, DType::I32, {1});
    // Without a pool lane l's row maps page p to l * pages + p; with one, every entry starts at
    // pool page 0 until map_pages.
    std::vector<std::int32_t> identity(std::size_t(layout_.pages) * layout_.lanes, 0);
    if (layout_.pool_pages == 0) { std::iota(identity.begin(), identity.end(), 0); }
    CUDA_CHECK(cudaMemcpy(table_.data, identity.data(), identity.size() * sizeof(std::int32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
}

VisitState::~VisitState() = default;

void VisitState::reset(cudaStream_t stream) const {
    if (layout_.lanes != 1) {
        throw std::logic_error("Inkling 2 visit state: reset() clears the only lane");
    }
    CUDA_CHECK(cudaMemsetAsync(static_cast<unsigned char*>(backing_.data) + layout_.zero_begin, 0,
                               layout_.zero_end - layout_.zero_begin, stream));
}

namespace {

void require_lanes(const VisitStateLayout& layout, std::uint32_t row, std::uint32_t lane) {
    if (layout.lanes < 2 || row >= layout.lanes || lane >= layout.lanes) {
        throw std::logic_error("Inkling 2 visit state: no such working row or lane");
    }
}

} // namespace

void VisitState::reset_row(std::uint32_t row, cudaStream_t stream) const {
    require_lanes(layout_, row, 0);
    CUDA_CHECK(cudaMemsetAsync(static_cast<unsigned char*>(backing_.data) + layout_.zero_begin +
                                   std::size_t(row) * layout_.row_stride,
                               0, layout_.row_bytes, stream));
}

void VisitState::reset_parked(std::uint32_t lane, cudaStream_t stream) const {
    require_lanes(layout_, 0, lane);
    CUDA_CHECK(cudaMemsetAsync(static_cast<unsigned char*>(backing_.data) + layout_.parked[lane], 0,
                               layout_.row_bytes, stream));
}

void VisitState::park(std::uint32_t row, std::uint32_t lane, cudaStream_t stream) const {
    require_lanes(layout_, row, lane);
    auto* base = static_cast<unsigned char*>(backing_.data);
    CUDA_CHECK(cudaMemcpyAsync(base + layout_.parked[lane],
                               base + layout_.zero_begin + std::size_t(row) * layout_.row_stride,
                               layout_.row_bytes, cudaMemcpyDeviceToDevice, stream));
}

void VisitState::unpark(std::uint32_t lane, std::uint32_t row, cudaStream_t stream) const {
    require_lanes(layout_, row, lane);
    auto* base = static_cast<unsigned char*>(backing_.data);
    CUDA_CHECK(cudaMemcpyAsync(base + layout_.zero_begin + std::size_t(row) * layout_.row_stride,
                               base + layout_.parked[lane], layout_.row_bytes,
                               cudaMemcpyDeviceToDevice, stream));
}

void VisitState::map_pages(std::uint32_t lane, std::span<const std::int32_t> pages) const {
    if (layout_.pool_pages == 0 || lane >= layout_.lanes || pages.size() > layout_.pages ||
        std::any_of(pages.begin(), pages.end(), [&](std::int32_t page) {
            return page < 0 || std::uint32_t(page) >= layout_.pool_pages;
        })) {
        throw std::logic_error("Inkling 2 visit state: pages outside the pool or the lane");
    }
    if (pages.empty()) { return; }
    CUDA_CHECK(
        cudaMemcpy(static_cast<std::int32_t*>(table_.data) + std::size_t(lane) * layout_.pages,
                   pages.data(), pages.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
}

Tensor VisitState::rows(std::int32_t count) const {
    if (count < 1 || std::uint32_t(count) > layout_.lanes) {
        throw std::logic_error("Inkling 2 visit state: more batch rows than lanes");
    }
    return Tensor(rows_.data, DType::I32, {count});
}

bool VisitState::global(std::uint32_t slot) const {
    return layout_.kinds.at(slot) == LayerKind::Global;
}

VisitState::ConvTails VisitState::tails(std::uint32_t slot, std::uint32_t row) const {
    const auto& t = layout_.tails.at(slot);
    if (row >= layout_.lanes) {
        throw std::logic_error("Inkling 2 visit state: no such working row");
    }
    const std::size_t shift = std::size_t(row) * layout_.row_stride;
    const auto bind         = [&](const TensorRegion& region) {
        Tensor out = region.bind(backing_);
        out.data   = static_cast<unsigned char*>(out.data) + shift;
        return out;
    };
    return {bind(t[0]), bind(t[1]), bind(t[2]), bind(t[3])};
}

VisitState::ConvTails VisitState::row_tails(std::uint32_t slot, std::int32_t count) const {
    if (count < 1 || std::uint32_t(count) > layout_.lanes) {
        throw std::logic_error("Inkling 2 visit state: more working rows than lanes");
    }
    ConvTails out = tails(slot, 0);
    for (Tensor* t : {&out.key, &out.value, &out.attention, &out.ffn}) {
        t->ne[2] = count;
        t->nb[2] = std::int64_t(layout_.row_stride);
        t->nb[3] = std::int64_t(layout_.row_stride) * count;
    }
    return out;
}

CyclicKVCacheLayerView VisitState::ring(std::uint32_t slot) const {
    if (global(slot)) {
        throw std::logic_error("Inkling 2 visit state: a global slot has no ring");
    }
    return ring_->layer_view(layout_.index[slot]);
}

PagedKVBatchLayerView VisitState::pages(std::uint32_t slot) const {
    if (!global(slot)) {
        throw std::logic_error("Inkling 2 visit state: a local slot has no pages");
    }
    const std::uint32_t g = layout_.index[slot];
    PagedKVBatchLayerView view;
    view.k_pages      = layout_.global_k.at(g).bind(backing_);
    view.v_pages      = layout_.global_v.at(g).bind(backing_);
    view.block_tables = table_;
    view.head_dim     = view.k_pages.ne[0];
    view.num_kv_heads = view.k_pages.ne[2];
    view.storage      = KvCacheStorage::BFloat16;
    return view;
}

} // namespace ninfer::models::inkling2
