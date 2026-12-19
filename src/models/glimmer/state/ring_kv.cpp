#include "models/glimmer/state/ring_kv.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::glimmer {
namespace {

constexpr std::size_t kArenaAlign = 256;

std::uint32_t align_up_u32(std::uint32_t value, std::uint32_t alignment) {
    const std::uint64_t mask    = static_cast<std::uint64_t>(alignment) - 1U;
    const std::uint64_t aligned = (static_cast<std::uint64_t>(value) + mask) & ~mask;
    if (aligned > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Glimmer ring padded capacity is out of range");
    }
    return static_cast<std::uint32_t>(aligned);
}

} // namespace

RingKvLayout plan_ring_kv(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                          std::int32_t num_kv_heads, std::int32_t head_dim, std::int32_t lanes) {
    if (layers == 0 || capacity == 0 ||
        capacity > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        num_kv_heads <= 0 || head_dim <= 0 || lanes <= 0) {
        throw std::invalid_argument("Glimmer ring geometry is invalid");
    }
    RingKvLayout layout;
    layout.capacity        = capacity;
    layout.padded_capacity = align_up_u32(capacity, 128);
    layout.num_kv_heads    = num_kv_heads;
    layout.head_dim        = head_dim;
    layout.lanes           = lanes;
    layout.k.reserve(layers);
    layout.v.reserve(layers);
    const auto padded = static_cast<std::int32_t>(layout.padded_capacity);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        const std::string prefix = "Glimmer ring layer " + std::to_string(layer);
        layout.k.push_back(builder.add_tensor(DType::BF16, {head_dim, padded, num_kv_heads, lanes},
                                              kArenaAlign, prefix + " K"));
        layout.v.push_back(builder.add_tensor(DType::BF16, {head_dim, padded, num_kv_heads, lanes},
                                              kArenaAlign, prefix + " V"));
    }
    return layout;
}

std::size_t RingKvLayout::payload_bytes() const noexcept {
    std::size_t total = 0;
    for (const TensorRegion& region : k) { total += region.region.bytes; }
    for (const TensorRegion& region : v) { total += region.region.bytes; }
    return total;
}

RingKv::RingKv(DeviceSpan backing, const RingKvLayout& layout) : capacity_(layout.capacity) {
    if (layout.k.empty() || layout.v.size() != layout.k.size() || layout.capacity == 0 ||
        layout.padded_capacity < layout.capacity || layout.num_kv_heads <= 0 ||
        layout.head_dim <= 0 || layout.lanes <= 0) {
        throw std::invalid_argument("Glimmer ring layout is inconsistent");
    }
    const std::array<std::int32_t, 4> expected{layout.head_dim,
                                               static_cast<std::int32_t>(layout.padded_capacity),
                                               layout.num_kv_heads, layout.lanes};
    k_.reserve(layout.k.size());
    v_.reserve(layout.v.size());
    for (std::size_t layer = 0; layer < layout.k.size(); ++layer) {
        if (layout.k[layer].dtype != DType::BF16 || layout.v[layer].dtype != DType::BF16 ||
            layout.k[layer].shape != expected || layout.v[layer].shape != expected) {
            throw std::invalid_argument("Glimmer ring layer layout is inconsistent");
        }
        k_.push_back(layout.k[layer].bind(backing));
        v_.push_back(layout.v[layer].bind(backing));
    }
}

ops::GlimmerRingView RingKv::layer_view(std::uint32_t layer) const {
    if (layer >= layer_count()) { throw std::out_of_range("Glimmer ring layer is out of range"); }
    return {.k = k_[layer], .v = v_[layer], .capacity = capacity_};
}

} // namespace ninfer::models::glimmer
