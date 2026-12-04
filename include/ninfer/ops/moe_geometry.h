#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace ninfer::ops {

// The geometry of a routed-expert MoE block: hidden width H, routed-expert intermediate width I,
// routed experts E and experts selected per token K (top-k). The routed-expert Ops (moe_route,
// moe_slots_nvfp4, moe_grouped_nvfp4) are compiled for the geometries of kMoeGeometries; a
// checkpoint at another geometry needs one more entry there (one more instance of each kernel).
struct MoeGeometry {
    std::int32_t hidden       = 0;
    std::int32_t intermediate = 0;
    std::int32_t experts      = 0;
    std::int32_t top_k        = 0;

    // Bytes of one expert's planes in the block_scale_k16_m128x4_v1 layout: the gate|up rows
    // [2I, H] (gate first) and the down rows [H, I], E2M1 codes and E4M3FN scales of 16 values,
    // without the divisor words.
    [[nodiscard]] constexpr std::int64_t gate_up_code_bytes() const noexcept {
        return 2LL * intermediate * hidden / 2;
    }

    [[nodiscard]] constexpr std::int64_t gate_up_scale_bytes() const noexcept {
        return 2LL * intermediate * hidden / 16;
    }

    [[nodiscard]] constexpr std::int64_t down_code_bytes() const noexcept {
        return static_cast<std::int64_t>(hidden) * intermediate / 2;
    }

    [[nodiscard]] constexpr std::int64_t down_scale_bytes() const noexcept {
        return static_cast<std::int64_t>(hidden) * intermediate / 16;
    }

    [[nodiscard]] constexpr std::int64_t expert_bytes() const noexcept {
        return gate_up_code_bytes() + gate_up_scale_bytes() + down_code_bytes() +
               down_scale_bytes();
    }

    friend constexpr bool operator==(const MoeGeometry&, const MoeGeometry&) = default;
};

// Qwen3.8-Flash-Next: hidden 2560, 512 experts of width 640, top-10.
inline constexpr MoeGeometry kMoeFlashNext{2560, 640, 512, 10};
// Qwen4-35B-A3B: hidden 2048, 256 experts of width 512, top-8.
inline constexpr MoeGeometry kMoeQwen4_35B{2048, 512, 256, 8};

inline constexpr std::array<MoeGeometry, 2> kMoeGeometries{kMoeFlashNext, kMoeQwen4_35B};

[[nodiscard]] constexpr bool moe_geometry_registered(const MoeGeometry& geometry) noexcept {
    return std::find(kMoeGeometries.begin(), kMoeGeometries.end(), geometry) !=
           kMoeGeometries.end();
}

} // namespace ninfer::ops
