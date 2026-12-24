#pragma once

// The head widths packed_softmax_attention registers, one per image tower.

#include <cstdint>

namespace ninfer::ops {

inline constexpr int kPackedAttentionHeads = 16; // query heads, and as many K/V heads

// The kernel's parameters for one head width: the BF16 elements of a shared-memory row (D, or 128
// with a zero-filled tail) and the score scale 1 / sqrt(D). Only the registered widths have one.
template <int D>
struct PackedAttentionHead;

template <>
struct PackedAttentionHead<64> { // Inkling 2's image tower
    static constexpr int kRow     = 64;
    static constexpr float kScale = 0.125f;
};

template <>
struct PackedAttentionHead<72> { // Qwen's image tower
    static constexpr int kRow     = 128;
    static constexpr float kScale = 0.11785113019775792073f;
};

template <>
struct PackedAttentionHead<96> { // Muse Glimmer's image tower
    static constexpr int kRow     = 128;
    static constexpr float kScale = 0.10206207261596575409f;
};

template <>
struct PackedAttentionHead<128> { // Pixtral's tower (Mistral 5)
    static constexpr int kRow     = 128;
    static constexpr float kScale = 0.08838834764831844055f;
};

// Calls f.operator()<D>() for the registered width `head_dim`; false when there is none.
template <class F>
bool dispatch_packed_attention_head(std::int32_t head_dim, F&& f) {
    switch (head_dim) {
    case 64:
        f.template operator()<64>();
        return true;
    case 72:
        f.template operator()<72>();
        return true;
    case 96:
        f.template operator()<96>();
        return true;
    case 128:
        f.template operator()<128>();
        return true;
    default:
        return false;
    }
}

} // namespace ninfer::ops
