#include "models/vision/prefill_plan.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::models::vision {
namespace {

// The word that announces an item in a prefix digest: above every token id.
constexpr std::uint64_t kVisionItemWord = 0x766973696f6e0001ULL;

bool same_grid(const Grid& left, const Grid& right) {
    return left.temporal == right.temporal && left.height == right.height &&
           left.width == right.width;
}

bool same_spans(const std::vector<TokenSpan>& left, const std::vector<TokenSpan>& right) {
    return left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin(),
                                                     [](const TokenSpan& a, const TokenSpan& b) {
                                                         return a.begin == b.begin &&
                                                                a.count == b.count;
                                                     });
}

} // namespace

std::size_t merged_tokens(const Item& item) noexcept {
    std::size_t tokens = 0;
    for (const TokenSpan& span : item.token_spans) { tokens += span.count; }
    return tokens;
}

std::vector<UseSpan> suffix_uses(const std::vector<Item>& items, std::uint32_t reuse_base,
                                 bool shifted_consumer) {
    if (items.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("Vision item count exceeds uint32");
    }
    std::vector<UseSpan> uses;
    uses.reserve(items.size());
    std::uint32_t previous_end = 0;
    for (std::size_t index = 0; index < items.size(); ++index) {
        const Item& item = items[index];
        if (item.token_spans.empty()) {
            throw std::invalid_argument("Vision item has no token span");
        }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (last.begin > std::numeric_limits<std::uint32_t>::max() ||
            last.count > std::numeric_limits<std::uint32_t>::max() - last.begin) {
            throw std::overflow_error("Vision item token frontier exceeds uint32");
        }
        const auto token_begin = static_cast<std::uint32_t>(first.begin);
        const auto token_end   = static_cast<std::uint32_t>(last.begin + last.count);
        const std::uint32_t begin =
            shifted_consumer && token_begin != 0 ? token_begin - 1 : token_begin;
        if (begin < previous_end) {
            throw std::invalid_argument("vision item consumer spans overlap");
        }
        previous_end = token_end;
        if (token_end <= reuse_base) { continue; }
        uses.push_back(UseSpan{
            .begin = begin,
            .end   = token_end,
            .item  = static_cast<std::uint32_t>(index),
        });
    }
    return uses;
}

PrefillVisionWork suffix_work(const std::vector<Item>& items, std::span<const UseSpan> uses) {
    PrefillVisionWork work;
    std::vector<bool> counted(items.size(), false);
    for (const UseSpan& use : uses) {
        if (use.item >= counted.size()) {
            throw std::logic_error("Vision cost input references a missing item");
        }
        if (counted[use.item]) { continue; }
        counted[use.item] = true;
        if (work.items == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("Vision prefill item count exceeds uint64");
        }
        ++work.items;
        const std::size_t patches = items[use.item].patch_count;
        if (patches > std::numeric_limits<std::uint64_t>::max() - work.patches) {
            throw std::overflow_error("Vision prefill cost input exceeds uint64");
        }
        work.patches += static_cast<std::uint64_t>(patches);
    }
    return work;
}

PrefillVisionWork rebuild_work(const std::vector<Item>& items, std::uint32_t frontier) {
    PrefillVisionWork work;
    for (const Item& item : items) {
        bool fully_consumed = !item.token_spans.empty();
        for (const TokenSpan& span : item.token_spans) {
            if (span.begin > std::numeric_limits<std::size_t>::max() - span.count ||
                span.begin + span.count > frontier) {
                fully_consumed = false;
                break;
            }
        }
        if (!fully_consumed) { continue; }
        if (work.items == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("Vision rebuild item count exceeds uint64");
        }
        ++work.items;
        if (item.patch_count > std::numeric_limits<std::uint64_t>::max() - work.patches) {
            throw std::overflow_error("Vision rebuild work exceeds uint64");
        }
        work.patches += static_cast<std::uint64_t>(item.patch_count);
    }
    return work;
}

bool splits_item(const std::vector<Item>& items, std::size_t frontier) {
    for (const Item& item : items) {
        if (item.token_spans.empty()) { return true; }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (last.count > std::numeric_limits<std::size_t>::max() - last.begin) { return true; }
        const std::size_t end = last.begin + last.count;
        if (first.begin < frontier && frontier < end) { return true; }
    }
    return false;
}

std::optional<std::size_t> covered_items(const std::vector<Item>& items, std::size_t tokens) {
    std::size_t count = 0;
    bool saw_suffix   = false;
    for (const Item& item : items) {
        if (item.token_spans.empty()) { return std::nullopt; }
        const TokenSpan& first = item.token_spans.front();
        const TokenSpan& last  = item.token_spans.back();
        if (first.count == 0 || last.count == 0 ||
            last.begin > std::numeric_limits<std::size_t>::max() - last.count) {
            return std::nullopt;
        }
        const std::size_t end = last.begin + last.count;
        if (end <= tokens) {
            if (saw_suffix) { return std::nullopt; }
            ++count;
        } else if (first.begin >= tokens) {
            saw_suffix = true;
        } else {
            return std::nullopt;
        }
    }
    return count;
}

bool same_item(const Item& left, const Item& right) {
    return left.modality == right.modality && same_grid(left.grid, right.grid) &&
           left.patch_begin == right.patch_begin && left.patch_count == right.patch_count &&
           left.content_digest == right.content_digest && left.timestamps == right.timestamps &&
           same_spans(left.token_spans, right.token_spans);
}

bool same_covered_items(const std::vector<Item>& left, const std::vector<Item>& right,
                        std::size_t frontier) {
    const std::optional<std::size_t> count = covered_items(left, frontier);
    if (!count || count != covered_items(right, frontier)) { return false; }
    for (std::size_t i = 0; i < *count; ++i) {
        if (!same_item(left[i], right[i])) { return false; }
    }
    return true;
}

std::vector<PrefixDigest> prefix_digests(std::span<const TokenId> tokens,
                                         std::span<const Item> items) {
    std::vector<PrefixDigest> out(tokens.size() + 1U);
    PrefixDigest digest{0x6a09e667f3bcc909ULL, 0xbb67ae8584caa73bULL};
    const auto mix = [&digest](std::uint64_t word) {
        digest[0] = digest[0] * 0x100000001b3ULL + word + 1U;
        digest[1] = (digest[1] ^ (word + 0x9e3779b97f4a7c15ULL)) * 0xff51afd7ed558ccdULL;
    };
    out[0]           = digest;
    std::size_t item = 0;
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        mix(static_cast<std::uint64_t>(static_cast<std::uint32_t>(tokens[i])));
        for (; item < items.size() && !items[item].token_spans.empty() &&
               items[item].token_spans.back().begin + items[item].token_spans.back().count == i + 1;
             ++item) {
            mix(kVisionItemWord);
            for_each_identity_word(items[item], mix);
        }
        out[i + 1] = digest;
    }
    return out;
}

} // namespace ninfer::models::vision
