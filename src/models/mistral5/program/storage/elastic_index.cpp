#include "models/mistral5/program/storage/elastic_index.h"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::models::mistral5::detail {
namespace {

template <class Visit>
void each_index_plane(const DecoderStateLayout& layout, Visit&& visit) {
    const auto pool = [&](const DsaKvCacheLayout& cache, bool mtp) {
        const std::uint32_t pages = cache.pages.spec.page_group_count;
        for (const DeviceKVPlaneLayout& plane : cache.pages.planes) {
            if (plane.geometry.host) { continue; }
            const LayoutRegion& region = plane.storage.region;
            if (pages == 0 || region.bytes % pages != 0) {
                throw std::logic_error("elastic indexer keys: a plane is not page-major");
            }
            visit(region, region.bytes / pages, 0U, pages, mtp);
        }
        if (!cache.staging) { throw std::logic_error("elastic indexer keys: no staging region"); }
        const DsaStagingLayout& staging = *cache.staging;
        const auto total                = static_cast<std::uint32_t>(staging.state.total_pages());
        const auto fixed                = static_cast<std::uint32_t>(staging.state.fixed_pages());
        const auto staged               = [&](const TensorRegion& plane) {
            if (plane.region.bytes % total != 0) {
                throw std::logic_error("elastic indexer keys: a staging plane is not page-major");
            }
            visit(plane.region, plane.region.bytes / total, fixed, total, mtp);
        };
        staged(staging.k_codes);
        staged(staging.v_codes);
        if (staging.k_scales) { staged(*staging.k_scales); }
        if (staging.v_scales) { staged(*staging.v_scales); }
    };
    pool(layout.text_kv, false);
    if (layout.mtp_kv) { pool(*layout.mtp_kv, true); }
}

// Pages of a plane to back when the pool has `backed` pages.
std::uint32_t plane_pages(std::uint32_t fixed, std::uint32_t pages, std::uint32_t backed) {
    return std::min(std::max(fixed, backed), pages);
}

// Pages to back for `pages` of `pool`: whole steps, at least one.
std::uint32_t stepped(std::uint32_t pages, const DeviceKVPagePool& pool) {
    const std::uint32_t steps =
        (std::max(pages, 1U) + kActiveKvHostStepPages - 1U) / kActiveKvHostStepPages;
    return std::min(steps * kActiveKvHostStepPages, pool.capacity_pages());
}

} // namespace

std::vector<ElasticRangeSpec> elastic_index_ranges(const DecoderStateLayout& layout) {
    std::vector<ElasticRangeSpec> out;
    each_index_plane(layout, [&](const LayoutRegion& region, std::size_t page_bytes,
                                 std::uint32_t fixed, std::uint32_t pages, bool) {
        out.push_back({region.offset, region.bytes,
                       page_bytes * plane_pages(fixed, pages, kActiveKvHostStepPages)});
    });
    return out;
}

ElasticIndexVram::ElasticIndexVram(std::vector<Rank> ranks, const DecoderStateLayout& layout,
                                   execution::M5OffloadExperts& experts)
    : ranks_(std::move(ranks)), experts_(experts),
      column_bytes_(static_cast<std::size_t>(experts.elastic_column_bytes(0))) {
    each_index_plane(layout, [&](const LayoutRegion&, std::size_t page_bytes, std::uint32_t fixed,
                                 std::uint32_t pages,
                                 bool mtp) { planes_.push_back({page_bytes, fixed, pages, mtp}); });
    if (ranks_.empty() || ranks_[0].state == nullptr) {
        throw std::invalid_argument("elastic indexer keys: no rank");
    }
    text_pages_ = stepped(0, ranks_[0].state->text_kv.page_pool());
    mtp_pages_  = ranks_[0].state->mtp_kv ? stepped(0, ranks_[0].state->mtp_kv->page_pool()) : 0U;
    const auto initial = index_bytes(text_pages_, mtp_pages_);
    for (const Rank& rank : ranks_) {
        if (rank.index == nullptr || rank.slots == nullptr || rank.state == nullptr ||
            rank.index->range_count() != planes_.size() || rank.slots->range_count() != 1 ||
            rank.index->physical_delta(initial) != 0) {
            throw std::logic_error("elastic indexer keys: the arenas do not match the layout");
        }
        budget_.push_back(rank.index->physical_bytes() + rank.slots->physical_bytes());
    }
    // Rank 0's pools hand out the pages of both ranks.
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        const auto back = [&](DeviceKVPagePool& pool, std::uint32_t pages, bool mtp) {
            pool.set_backing(pages, [this, r, mtp](std::uint32_t needed) {
                if (r != 0) {
                    throw std::logic_error("elastic indexer keys: a mirror pool handed out a page");
                }
                grow(mtp, needed);
            });
        };
        DecoderState& state = *ranks_[r].state;
        back(state.text_kv.page_pool(), text_pages_, false);
        if (state.mtp_kv) { back(state.mtp_kv->page_pool(), mtp_pages_, true); }
    }
}

std::vector<std::size_t> ElasticIndexVram::index_bytes(std::uint32_t text,
                                                       std::uint32_t mtp) const {
    std::vector<std::size_t> out;
    out.reserve(planes_.size());
    for (const Plane& p : planes_) {
        out.push_back(p.page_bytes * plane_pages(p.fixed, p.pages, p.mtp ? mtp : text));
    }
    return out;
}

bool ElasticIndexVram::fits(std::uint32_t text, std::uint32_t mtp, std::int32_t columns) const {
    const auto index        = index_bytes(text, mtp);
    const std::size_t slots = column_bytes_ * static_cast<std::size_t>(columns);
    for (std::size_t r = 0; r < ranks_.size(); ++r) {
        const Rank& rank = ranks_[r];
        const std::int64_t after =
            static_cast<std::int64_t>(rank.index->physical_bytes() + rank.slots->physical_bytes()) +
            rank.index->physical_delta(index) +
            rank.slots->physical_delta(std::span<const std::size_t>(&slots, 1));
        if (after > static_cast<std::int64_t>(budget_[r])) { return false; }
    }
    return true;
}

void ElasticIndexVram::map_columns(std::int32_t columns) {
    const std::size_t bytes = column_bytes_ * static_cast<std::size_t>(columns);
    for (const Rank& rank : ranks_) {
        rank.slots->set_mapped(std::span<const std::size_t>(&bytes, 1), rank.stream);
    }
}

void ElasticIndexVram::resize(std::uint32_t text, std::uint32_t mtp, std::int32_t most) {
    const std::int32_t before = experts_.active_columns();
    std::int32_t columns      = most;
    while (columns > 0 && !fits(text, mtp, columns)) { --columns; }
    if (!fits(text, mtp, columns)) {
        throw std::runtime_error("elastic indexer keys: device memory exhausted at " +
                                 std::to_string(text) + " + " + std::to_string(mtp) + " KV pages");
    }
    // The cache leaves the columns before they lose their memory.
    if (columns < before) { experts_.set_active_columns(columns); }
    // Also takes back what a resize that threw left mapped on one rank.
    map_columns(std::min(columns, before));
    // A mapping may throw on either rank: the pools claim only pages that every rank keeps until
    // both have the new ones.
    const auto claim = [&](std::uint32_t text_pages, std::uint32_t mtp_pages) {
        for (const Rank& rank : ranks_) {
            rank.state->text_kv.page_pool().set_backed_pages(text_pages);
            if (rank.state->mtp_kv) { rank.state->mtp_kv->page_pool().set_backed_pages(mtp_pages); }
        }
        text_pages_ = text_pages;
        mtp_pages_  = mtp_pages;
    };
    claim(std::min(text, text_pages_), std::min(mtp, mtp_pages_));
    const auto index = index_bytes(text, mtp);
    for (const Rank& rank : ranks_) { rank.index->set_mapped(index, rank.stream); }
    claim(text, mtp);
    if (columns > before) {
        map_columns(columns);
        experts_.set_active_columns(columns);
    }
}

void ElasticIndexVram::grow(bool mtp, std::uint32_t pages) {
    DecoderState& state      = *ranks_[0].state;
    const std::uint32_t text = mtp ? text_pages_ : stepped(pages, state.text_kv.page_pool());
    const std::uint32_t own  = mtp ? stepped(pages, state.mtp_kv->page_pool()) : mtp_pages_;
    // In the middle of a request: the cache gives columns, it gets none.
    resize(std::max(text, text_pages_), std::max(own, mtp_pages_), experts_.active_columns());
}

void ElasticIndexVram::rebalance(std::uint32_t text_tokens, std::uint32_t mtp_tokens) {
    const auto wanted = [](const DeviceKVPagePool& pool, std::uint32_t tokens) {
        return stepped(std::max(pool.allocated_extent(), kv_pages_for_tokens(tokens)), pool);
    };
    DecoderState& state     = *ranks_[0].state;
    const std::uint32_t mtp = state.mtp_kv ? wanted(state.mtp_kv->page_pool(), mtp_tokens) : 0U;
    resize(wanted(state.text_kv.page_pool(), text_tokens), mtp, experts_.elastic_columns());
}

} // namespace ninfer::models::mistral5::detail
