#pragma once

// Per-layer routed-expert usage profile of Mistral 5 Nano (28 Text MoE layers + the MTP layer),
// shared by the offload backend's slot profile and the load plan's pinned-fallback order. Adapted
// from src/models/qwen3_5/qwen4_layer_profile.h; the weights are flat until routing
// dumps of the real model exist (no exclusive tier: that is a GGUF-bank feature).

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

#include "models/mistral5/m5_slot_curves.h"

namespace ninfer::models::mistral5 {

// Base slots every layer keeps in the curve allocation (M5OffloadExperts::layer_slot_profile), or
// slots_per_layer when that is smaller.
inline constexpr std::int32_t kM5MinBaseSlots = 16;

// The layers' usage ranking (the pinned fallback order below). A higher weight is a layer whose
// routing spreads over more experts; flat until measured.
inline constexpr std::array<std::int16_t, kM5CurveTextLayers + 1> kM5LayerSlotWeights = [] {
    std::array<std::int16_t, kM5CurveTextLayers + 1> out{};
    out.fill(64);
    return out;
}();

// Text layers the prefill may lend (streaming ring + borrowed prompt workspace: the last Text
// layers, M5OffloadExperts::ring_layers / layers_below), kept page-locked first.
inline constexpr std::int32_t kM5PinnedTopLayers = 8;

// Pinned fallback: the order in which the expert banks of the expert layers [0, layers)
// (Text layers [0, text_layers), then the MTP layer(s)) stay page-locked when not all fit, most
// important first: (1) the last kM5PinnedTopLayers Text layers, top down (a lent layer has no
// resident experts during a prompt and its slots are the streaming ring: it must stream);
// (2) the MTP layer(s) (called several times per decode round); (3) the other Text layers by
// kM5LayerSlotWeights descending, ties low first.
[[nodiscard]] inline std::vector<std::int32_t> m5_host_pin_order(std::int32_t layers,
                                                                 std::int32_t text_layers) {
    std::vector<std::int32_t> order;
    if (layers <= 0 || text_layers < 0 || text_layers > layers) { return order; }
    const std::int32_t top = std::min(kM5PinnedTopLayers, text_layers);
    for (std::int32_t l = text_layers - 1; l >= text_layers - top; --l) { order.push_back(l); }
    for (std::int32_t l = text_layers; l < layers; ++l) { order.push_back(l); }
    std::vector<std::int32_t> rest(static_cast<std::size_t>(text_layers - top));
    std::iota(rest.begin(), rest.end(), 0);
    const auto weight = [](std::int32_t l) {
        return l < static_cast<std::int32_t>(kM5LayerSlotWeights.size())
                   ? kM5LayerSlotWeights[static_cast<std::size_t>(l)]
                   : std::int16_t{0};
    };
    std::stable_sort(rest.begin(), rest.end(),
                     [&](std::int32_t a, std::int32_t b) { return weight(a) > weight(b); });
    order.insert(order.end(), rest.begin(), rest.end());
    return order;
}

} // namespace ninfer::models::mistral5
