#pragma once

// Elastic VRAM between the indexer keys of the attention KV and the routed-expert slots.
//
// With active KV in RAM the only KV planes left in VRAM are the indexer planes of the DSA pools:
// dsa_select reads all of them, so they cannot leave the GPU, and at --max-context 1M they reserve
// about 1.2 GiB per GPU whatever the conversation uses. Here they are backed only up to the pages
// in use, in steps of kActiveKvHostStepPages, and the rest of their memory holds expert slots: the
// elastic columns of the slot pool, one slot of every expert layer each
// (M5OffloadOptions::elastic_columns), all of them active at startup.
//
// The K/V planes of the pools' staging regions lie in the same arena. A prompt chunk stages every
// visible page of a layer when the region holds them, and otherwise the union of the selections of
// kStagingUnionColumns columns at a time, which is several times slower. The Main region reaches
// the whole capacity: the part --kv-ram-region-tokens asks for is always backed, the pages after it
// follow the pages in use.
//
// Every rank holds two ElasticArenas, the indexer and staging planes' and the slot pool's; both
// ranks back the same pages and columns. A rank's two arenas never hold more physical bytes than at
// startup. rebalance() sizes the backing for a request's prompt and gives the rest to the cache;
// a pool that is about to hand out a page past its backed ones calls grow()
// (DeviceKVPagePool::set_backing), which takes the cache's last columns back (each layer keeps its
// hottest experts) until the pages fit.
//
// The residency of an expert decides where it is computed, never which one. Execution thread only,
// between expert windows.

#include "core/elastic_arena.h"
#include "models/mistral5/execution/m5_experts.h"
#include "models/mistral5/state/decoder_state.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::models::mistral5::detail {

// The elastic ranges of one rank's index arena: the Main pool's indexer planes (the first step
// backed) and staging planes (the fixed region backed), then the MTP pool's.
[[nodiscard]] std::vector<ElasticRangeSpec> elastic_index_ranges(const DecoderStateLayout& layout);

class ElasticIndexVram {
public:
    struct Rank {
        ElasticArena* index = nullptr; // elastic_index_ranges()
        ElasticArena* slots = nullptr; // one range: the elastic columns
        DecoderState* state = nullptr;
        cudaStream_t stream = nullptr;
    };

    ElasticIndexVram(std::vector<Rank> ranks, const DecoderStateLayout& layout,
                     execution::M5OffloadExperts& experts);
    ElasticIndexVram(const ElasticIndexVram&)            = delete;
    ElasticIndexVram& operator=(const ElasticIndexVram&) = delete;

    // Backs the live pages and a prompt of `text_tokens` (`mtp_tokens` in the MTP pool), and
    // activates every column the rest of the budget holds.
    void rebalance(std::uint32_t text_tokens, std::uint32_t mtp_tokens);

private:
    struct Plane {
        std::size_t page_bytes = 0;
        std::uint32_t fixed    = 0; // pages always backed
        std::uint32_t pages    = 0; // the plane's extent
        bool mtp               = false;
    };

    void grow(bool mtp, std::uint32_t pages);
    // Backs `text` and `mtp` pages with the most columns that fit, at most `most`.
    void resize(std::uint32_t text, std::uint32_t mtp, std::int32_t most);
    [[nodiscard]] std::vector<std::size_t> index_bytes(std::uint32_t text, std::uint32_t mtp) const;
    [[nodiscard]] bool fits(std::uint32_t text, std::uint32_t mtp, std::int32_t columns) const;
    void map_columns(std::int32_t columns);

    std::vector<Rank> ranks_;
    std::vector<std::size_t> budget_; // per rank
    std::vector<Plane> planes_;       // the index arena's ranges
    execution::M5OffloadExperts& experts_;
    std::size_t column_bytes_ = 0;
    std::uint32_t text_pages_ = 0;
    std::uint32_t mtp_pages_  = 0;
};

} // namespace ninfer::models::mistral5::detail
