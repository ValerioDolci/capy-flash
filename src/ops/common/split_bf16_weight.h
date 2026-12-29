#pragma once

#include "core/weight.h"
#include "ninfer/ops/split_bf16.h"

namespace ninfer::ops::detail {

// The planes of a QType::BF16_SPLIT12 weight (QuantLayout::SplitPlanes).
[[nodiscard]] inline SplitBf16 split_bf16_planes(const Weight& w) noexcept {
    return {static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.qhigh),
            static_cast<const SplitBf16Row*>(w.scales),
            static_cast<const std::uint32_t*>(w.exceptions),
            w.n,
            w.k};
}

} // namespace ninfer::ops::detail
