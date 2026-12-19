// Glimmer per-rank KV state (models/glimmer/state/kv_state.h), host only.
//
// 1. The plan of one lane at tp 2 and tp 1 for the released geometry: 39 rings of capacity 2063
//    padded to 2176 rows, K and V BF16, 1 114 112 B a ring layer and lane at tp 2 (43 450 368 B a
//    lane, one contiguous range planned first), 13 global layers of BF16 pages taking 6 656 B a
//    token at tp 2, the block table and the batch row; every byte of the layout accounted for.
// 2. The draft margin and the ring's wrap, simulated on the host over the planned capacity: rounds
//    that write an anchor and 15 drafts and keep any prefix of them, between prefill blocks wider
//    and narrower than the ring; every key a later query reads from the ring holds its own
//    position. A ring two slots short of the margin breaks the same schedule (the check sees it).
// 3. A pool shared by four lanes: one ring lane each, the pool's pages for every global layer, a
//    table row per lane; the rejections (a pool at one lane, no context, no lanes).

#include "artifact/fixture.h"
#include "core/layout.h"
#include "models/glimmer/config.h"
#include "models/glimmer/execution/tp.h"
#include "models/glimmer/state/kv_state.h"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using artifact::Json;
using ninfer::test::artifact_fixture::rejects;
using ninfer::test::artifact_fixture::require;

glimmer::TextConfig released() {
    std::ifstream stream(NINFER_SOURCE_DIR "/tests/models/glimmer/config_real.json");
    auto text             = Json::parse(stream).at("text_config");
    text["architectures"] = Json::array({"MuseGlimmerForCausalLM"});
    return glimmer::parse_text_config(text);
}

std::size_t aligned(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

void plan_one_lane(const glimmer::TextConfig& logical, int tp) {
    const auto c         = tp == 2 ? glimmer::execution::shard_text_config(logical, 2) : logical;
    const std::size_t kv = c.num_key_value_heads;
    constexpr std::uint32_t context = 131072;
    LayoutBuilder builder;
    const auto layout = glimmer::plan_kv_state(builder, c, context);
    require(glimmer::ring_capacity(c.sliding_window) == 2063, "ring capacity window + 15");
    require(layout.ring.capacity == 2063 && layout.ring.padded_capacity == 2176,
            "ring capacity padded to 2176");
    require(layout.ring.k.size() == 39 && layout.global_k.size() == 13 && layout.pages == 2048,
            "39 rings, 13 global layers, 2048 pages of 64");
    const std::size_t ring_layer = std::size_t(128) * 2176 * kv * 2 * 2;
    require(layout.ring.payload_bytes() == 39 * ring_layer &&
                layout.ring_end - layout.ring_begin == 39 * ring_layer && layout.ring_begin == 0,
            "the rings are one contiguous range at the front");
    const std::size_t token = 13 * 128 * kv * 2 * 2;
    std::size_t pages_bytes = 0;
    for (std::size_t g = 0; g < 13; ++g) {
        pages_bytes += layout.global_k[g].region.bytes + layout.global_v[g].region.bytes;
        require(layout.global_k[g].dtype == DType::BF16 && layout.global_v[g].dtype == DType::BF16,
                "BF16 K and V pages");
    }
    require(pages_bytes == token * context, "global pages per token");
    // Block table, batch row, then the attention arrival words (16 columns per KV head).
    require(layout.arrivals.dtype == DType::I32 && layout.arrivals.region.bytes == 16 * kv * 4,
            "attention arrival words");
    require(layout.bytes == aligned(39 * ring_layer + pages_bytes + aligned(2048 * 4) + aligned(4) +
                                    16 * kv * 4),
            "every byte of the layout");
    for (std::uint32_t l = 0; l < 52; ++l) {
        require(layout.kinds[l] == c.layer_types[l] &&
                    layout.index[l] == (l % 4 == 3 ? l / 4 : l - l / 4),
                "per-layer ring or plane index");
    }
    if (tp == 2) {
        require(ring_layer == 1114112 && 39 * ring_layer == 43450368 && token == 6656,
                "the contract's bytes at tp 2");
    }
    std::printf("tp %d: rings %zu B (%zu B a layer), pages %zu B a token, %u-token lane %zu B\n",
                tp, 39 * ring_layer, ring_layer, token, context, layout.bytes);
}

// The host model of one lane's ring: slot x mod capacity holds the last position written there.
// A call at frontier L of T columns reads, for each of its queries q = L..L+T-1, the visible keys
// [max(0, q - window + 1), L - 1] from the ring, then writes its positions (the last `capacity`
// of them). Returns the first stale read, or nothing.
class RingModel {
public:
    RingModel(std::uint32_t capacity, std::uint32_t window)
        : capacity_(capacity), window_(window), slots_(capacity, -1) {}

    [[nodiscard]] std::optional<std::string> call(std::int64_t frontier, std::int64_t width) {
        const std::int64_t first = std::max<std::int64_t>(0, frontier - window_ + 1);
        for (std::int64_t s = first; s < frontier; ++s) {
            if (slots_[std::size_t(s % capacity_)] != s) {
                return "frontier " + std::to_string(frontier) + " reads position " +
                       std::to_string(s) + " from a slot holding " +
                       std::to_string(slots_[std::size_t(s % capacity_)]);
            }
        }
        for (std::int64_t x = std::max(frontier, frontier + width - capacity_);
             x < frontier + width; ++x) {
            slots_[std::size_t(x % capacity_)] = x;
        }
        return std::nullopt;
    }

private:
    std::int64_t capacity_, window_;
    std::vector<std::int64_t> slots_;
};

// Prefill blocks, then speculative rounds (anchor + 15 drafts, any prefix kept) and decode steps,
// then another prefill: the first stale read of the schedule over a ring of `capacity`.
std::optional<std::string> schedule(std::uint32_t capacity, std::uint32_t window,
                                    std::uint64_t seed) {
    RingModel ring(capacity, window);
    std::mt19937_64 random(seed);
    std::int64_t frontier = 0;
    for (const std::int64_t block : {1, 7, 4096, 16, 2047, 2048, 2049, 3000}) {
        if (auto stale = ring.call(frontier, block)) { return stale; }
        frontier += block;
    }
    for (int round = 0; round < 4000; ++round) {
        if (random() % 5 == 0) {
            if (auto stale = ring.call(frontier, 1)) { return stale; }
            frontier += 1;
            continue;
        }
        const std::int64_t width = 1 + std::int64_t(glimmer::kKvStateMaxDrafts);
        if (auto stale = ring.call(frontier, width)) { return stale; }
        // Every round keeps at least its anchor; a third of them only the anchor.
        frontier += random() % 3 == 0 ? 1 : 1 + std::int64_t(random() % std::uint64_t(width));
    }
    if (auto stale = ring.call(frontier, 5000)) { return stale; }
    return std::nullopt;
}

void margin(const glimmer::TextConfig& c) {
    const std::uint32_t window   = c.sliding_window;
    const std::uint32_t capacity = glimmer::ring_capacity(window);
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
        if (const auto stale = schedule(capacity, window, seed)) {
            throw std::runtime_error("ring of " + std::to_string(capacity) + ": " + *stale);
        }
    }
    // One slot short of the ring capacity the schedule still holds (a call reads before it
    // writes); two slots short break it.
    require(!schedule(window - 1 + glimmer::kKvStateMaxDrafts, window, 1),
            "one slot short of the ring capacity");
    const auto broken = schedule(window - 2 + glimmer::kKvStateMaxDrafts, window, 1);
    require(broken.has_value(), "a ring two slots short of the margin goes unnoticed");
    std::printf("margin: 8 schedules of 4000 rounds hold on %u slots; %u slots: %s\n", capacity,
                window - 2 + glimmer::kKvStateMaxDrafts, broken->c_str());
}

void pool(const glimmer::TextConfig& logical) {
    const auto c                       = glimmer::execution::shard_text_config(logical, 2);
    constexpr std::uint32_t context    = 32768;
    constexpr std::uint32_t lanes      = 4;
    constexpr std::uint32_t pool_pages = 1500;
    LayoutBuilder builder;
    const auto layout = glimmer::plan_kv_state(builder, c, context, lanes, pool_pages);
    require(layout.lanes == lanes && layout.pool_pages == pool_pages && layout.pages == 512,
            "pool geometry");
    require(layout.ring.lanes == 4 &&
                layout.ring.payload_bytes() == std::size_t(39) * 1114112 * lanes,
            "one ring lane per request");
    require(layout.global_k[0].shape == std::array<std::int32_t, 4>{128, 64, 1, 1500} &&
                layout.table.shape == std::array<std::int32_t, 4>{512, 4, 1, 1} &&
                layout.row.shape == std::array<std::int32_t, 4>{4, 1, 1, 1},
            "pool pages, table rows and batch rows");
    LayoutBuilder other;
    rejects<std::invalid_argument>([&] { (void)glimmer::plan_kv_state(other, c, context, 1, 64); },
                                   "a pool at one lane");
    rejects<std::invalid_argument>([&] { (void)glimmer::plan_kv_state(other, c, 0); },
                                   "no context");
    rejects<std::invalid_argument>([&] { (void)glimmer::plan_kv_state(other, c, context, 0); },
                                   "no lanes");
    std::printf("pool: %u lanes over %u pages, %zu B\n", lanes, pool_pages, layout.bytes);
}

} // namespace

int main() {
    try {
        const auto c = released();
        plan_one_lane(c, 2);
        plan_one_lane(c, 1);
        margin(c);
        pool(c);
        std::cout << "OK glimmer kv state\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
