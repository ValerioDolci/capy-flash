#pragma once

// Fixed cyclic BF16 K and V of the local layers, with absolute-position addressing: position x of
// lane l lives in slot x mod capacity of that lane. The planes carry no frontier: the attention Op
// receives the live positions. V is BF16 like K: the values are not normalized, so an FP16 plane
// would leave their range.

#include "core/layout.h"
#include "core/tensor.h"
#include "ninfer/ops/glimmer_attention.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::glimmer {

struct RingKvLayout {
    std::uint32_t capacity        = 0; // positions per lane
    std::uint32_t padded_capacity = 0; // capacity rounded up to 128 rows
    std::int32_t num_kv_heads     = 0;
    std::int32_t head_dim         = 0;
    std::int32_t lanes            = 0;
    // Per ring layer, K and V planes BF16 [D, padded_capacity, Hkv, lanes], K then V for each
    // layer one after the other.
    std::vector<TensorRegion> k, v;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
};

[[nodiscard]] RingKvLayout plan_ring_kv(LayoutBuilder& builder, std::uint32_t layers,
                                        std::uint32_t capacity, std::int32_t num_kv_heads,
                                        std::int32_t head_dim, std::int32_t lanes);

class RingKv {
public:
    RingKv(DeviceSpan backing, const RingKvLayout& layout);

    RingKv(const RingKv&)            = delete;
    RingKv& operator=(const RingKv&) = delete;
    RingKv(RingKv&&)                 = delete;
    RingKv& operator=(RingKv&&)      = delete;

    [[nodiscard]] std::uint32_t layer_count() const noexcept {
        return static_cast<std::uint32_t>(k_.size());
    }

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }

    // The planes of ring layer `layer` as the local attention Op reads and appends them.
    [[nodiscard]] ops::GlimmerRingView layer_view(std::uint32_t layer) const;

private:
    std::vector<Tensor> k_, v_;
    std::uint32_t capacity_ = 0;
};

} // namespace ninfer::models::glimmer
