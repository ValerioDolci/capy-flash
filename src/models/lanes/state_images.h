#pragma once

#include "ninfer/types.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::lanes {

// Device memory per rank that the context cache's state images and a drafter's screen of the output
// head leave free, and what the first image may leave when there is no more: without any image a
// conversation is kept only until another request takes its lane.
inline constexpr std::size_t kStateImageHeadroomBytes      = std::size_t{192} << 20;
inline constexpr std::size_t kFirstStateImageHeadroomBytes = std::size_t{64} << 20;

// The startup's memory: the KV pool and beside it the context cache's state images and the
// drafter's screen of the output head. The pool's reservation holds them.
struct ContextMemory {
    runtime::KvCapacityResolution pool;
    std::uint32_t images = 0;
    bool head_screen     = false;
};

// Resolves the KV pool, as many of the `asked` images of `image_bytes` per rank as fit and then a
// screen of `screen_bytes` per rank (0: there is none) if it fits too: beside an explicit pool in
// the memory it leaves; before an automatic one, which would leave none, in what its smallest size
// leaves. A pool that fits alone is never refused for them: there are fewer images, down to none,
// and no screen. The images do not depend on the screen.
[[nodiscard]] inline ContextMemory
resolve_context_memory(const KvCapacityPolicy& policy, const runtime::SequenceCapacityCurve& curve,
                       std::span<const std::size_t> available_bytes_per_rank,
                       std::size_t image_bytes, std::uint32_t asked, std::size_t screen_bytes) {
    ContextMemory out{
        .pool = runtime::resolve_kv_capacity_symmetric(policy, curve, available_bytes_per_rank)};
    const std::size_t spare =
        policy.mode == KvCapacityMode::Automatic
            ? out.pool.available_after_weights_bytes - out.pool.minimum_runtime_reservation_bytes
            : out.pool.planned_slack_bytes;
    const auto beside = [&](std::size_t headroom) {
        const std::size_t kept = std::max(headroom, out.pool.automatic_headroom_bytes);
        return spare > kept ? spare - kept : 0U;
    };
    if (image_bytes != 0) {
        const std::size_t first =
            std::min<std::size_t>(beside(kFirstStateImageHeadroomBytes) / image_bytes, 1U);
        out.images = static_cast<std::uint32_t>(std::min<std::size_t>(
            asked, std::max(first, beside(kStateImageHeadroomBytes) / image_bytes)));
    }
    std::size_t bytes = out.images * image_bytes;
    if (screen_bytes != 0 && bytes + screen_bytes <= beside(kStateImageHeadroomBytes)) {
        out.head_screen = true;
        bytes += screen_bytes;
    }
    if (bytes == 0) { return out; }
    std::vector<std::size_t> left(available_bytes_per_rank.begin(), available_bytes_per_rank.end());
    for (std::size_t& rank : left) { rank -= bytes; }
    out.pool = runtime::resolve_kv_capacity_symmetric(policy, curve, left);
    out.pool.available_after_weights_bytes += bytes;
    out.pool.runtime_reservation_bytes += bytes;
    return out;
}

} // namespace ninfer::models::lanes
