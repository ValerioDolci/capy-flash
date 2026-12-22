#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::detail {

// The pool of global K/V pages: which pages each lane reads through its table row, and how many
// users every page has. A user is a lane that maps the page or a caller that holds it in a list
// (detach, share). A page returns to the pool when its last user gives it up, and is written only
// by a lane that is its one user (writable).
class PagePool {
public:
    PagePool() = default;

    PagePool(std::uint32_t pages, std::uint32_t lanes) : users_(pages, 0), lanes_(lanes) {
        free_.reserve(pages);
        for (std::uint32_t page = pages; page > 0; --page) {
            free_.push_back(std::int32_t(page - 1U));
        }
    }

    [[nodiscard]] std::uint32_t free_pages() const noexcept { return std::uint32_t(free_.size()); }

    // The lane's pages, in position order.
    [[nodiscard]] std::span<const std::int32_t> lane(std::uint32_t lane) const {
        return lanes_.at(lane);
    }

    // The lane holds exactly `pages` pages: it gives up the last ones, or takes free ones, the
    // lowest index first. False: there are not enough, and nothing changes.
    [[nodiscard]] bool map(std::uint32_t lane, std::uint32_t pages) {
        std::vector<std::int32_t>& held = lanes_.at(lane);
        if (pages <= held.size()) {
            give_up(std::span<const std::int32_t>(held).subspan(pages));
            held.resize(pages);
            return true;
        }
        const std::size_t added = pages - held.size();
        if (added > free_.size()) { return false; }
        held.insert(held.end(), free_.rbegin(), free_.rbegin() + std::ptrdiff_t(added));
        free_.resize(free_.size() - added);
        for (const std::int32_t page : std::span<const std::int32_t>(held).last(added)) {
            users_[std::size_t(page)] = 1;
        }
        return true;
    }

    // The lane's first `pages` pages, now the caller's; the lane gives up the others.
    [[nodiscard]] std::vector<std::int32_t> detach(std::uint32_t lane,
                                                   std::uint32_t pages) noexcept {
        if (lane >= lanes_.size()) { return {}; }
        std::vector<std::int32_t> held = std::exchange(lanes_[lane], {});
        const std::size_t kept         = std::min<std::size_t>(pages, held.size());
        give_up(std::span<const std::int32_t>(held).subspan(kept));
        held.resize(kept);
        return held;
    }

    // The caller's pages, now those of a lane that holds none.
    void attach(std::uint32_t lane, std::vector<std::int32_t>&& pages) {
        if (!lanes_.at(lane).empty()) {
            throw std::logic_error("Glimmer page pool: the lane already holds pages");
        }
        lanes_[lane] = std::move(pages);
    }

    // The lane's first `pages` pages, the caller's from now on as well.
    [[nodiscard]] std::vector<std::int32_t> share(std::uint32_t lane, std::uint32_t pages) {
        const std::vector<std::int32_t>& held = lanes_.at(lane);
        if (pages > held.size()) {
            throw std::logic_error("Glimmer page pool: the lane does not hold the shared pages");
        }
        return shared(std::span<const std::int32_t>(held).first(pages));
    }

    // The caller's pages, those of a lane that holds none from now on as well.
    void attach_shared(std::uint32_t lane, std::span<const std::int32_t> pages) {
        if (!lanes_.at(lane).empty()) {
            throw std::logic_error("Glimmer page pool: the lane already holds pages");
        }
        lanes_[lane] = shared(pages);
    }

    // One user less for each of `pages`; those without another one are free.
    void give_up(std::span<const std::int32_t> pages) noexcept {
        const std::size_t before = free_.size();
        for (const std::int32_t page : pages) {
            if (--users_[std::size_t(page)] == 0) { free_.push_back(page); } // reserved for all
        }
        if (free_.size() != before) { std::sort(free_.begin(), free_.end(), std::greater<>()); }
    }

    void release(std::uint32_t lane) noexcept {
        if (lane >= lanes_.size()) { return; }
        give_up(lanes_[lane]);
        lanes_[lane].clear();
    }

    // Whether the lane holds its pages [first, end) and is the one user of each.
    [[nodiscard]] bool writable(std::uint32_t lane, std::size_t first,
                                std::size_t end) const noexcept {
        const std::vector<std::int32_t>& held = lanes_[lane];
        return end <= held.size() &&
               (first >= end || std::all_of(held.begin() + std::ptrdiff_t(first),
                                            held.begin() + std::ptrdiff_t(end),
                                            [&](std::int32_t page) { return users(page) == 1U; }));
    }

    [[nodiscard]] std::uint32_t users(std::int32_t page) const noexcept {
        return users_[std::size_t(page)];
    }

private:
    [[nodiscard]] std::vector<std::int32_t> shared(std::span<const std::int32_t> pages) {
        std::vector<std::int32_t> out(pages.begin(), pages.end());
        for (const std::int32_t page : out) { ++users_[std::size_t(page)]; }
        return out;
    }

    std::vector<std::uint32_t> users_;             // per page; 0: free
    std::vector<std::int32_t> free_;               // the lowest index last
    std::vector<std::vector<std::int32_t>> lanes_; // per lane, in position order
};

} // namespace ninfer::models::glimmer::detail
