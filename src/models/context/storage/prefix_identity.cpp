#include "models/context/storage/prefix_identity.h"

#include "models/vision/prefill_plan.h"

#include <algorithm>
#include <bit>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::models::context {
namespace {

using DigestPair = std::array<std::uint64_t, 2>;

constexpr DigestPair kDigestOffset{1469598103934665603ULL, 7809847782465536322ULL};
constexpr DigestPair kDigestPrime{1099511628211ULL, 14029467366897019727ULL};
constexpr std::uint64_t kTokenDigestDomain   = 0x6e696e6665722d74ULL;
constexpr std::uint64_t kRewriteDigestDomain = 0x6e696e6665722d72ULL;
constexpr std::uint64_t kVisionDigestDomain  = 0x6e696e6665722d76ULL;

void mix_digest(DigestPair& digest, std::uint64_t value) noexcept {
    for (std::size_t lane = 0; lane < digest.size(); ++lane) {
        const std::uint64_t lane_value =
            lane == 0 ? value : std::rotl(value ^ 0x9e3779b97f4a7c15ULL, 29);
        for (std::uint32_t byte = 0; byte < 8; ++byte) {
            digest[lane] ^= static_cast<std::uint8_t>(lane_value >> (8U * byte));
            digest[lane] *= kDigestPrime[lane];
        }
    }
}

void mix_vision_item(DigestPair& digest, const vision::Item& item) noexcept {
    mix_digest(digest, kVisionDigestDomain);
    vision::for_each_identity_word(item,
                                   [&digest](std::uint64_t word) { mix_digest(digest, word); });
}

// What the digest of an M-RoPE row covers beyond its token.
struct RowPlacement {
    std::uint8_t token_type = 0;
    std::array<std::int32_t, 3> positions{};
};

void append_digest(std::vector<DigestPair>& digests, TokenId token,
                   const std::optional<RowPlacement>& placement,
                   std::span<const std::uint32_t> rewrite_frontiers, std::size_t& next_rewrite) {
    DigestPair digest = digests.back();
    mix_digest(digest, kTokenDigestDomain);
    mix_digest(digest, static_cast<std::uint32_t>(token));
    if (placement) {
        mix_digest(digest, placement->token_type);
        for (const std::int32_t position : placement->positions) {
            mix_digest(digest, static_cast<std::uint32_t>(position));
        }
    }
    const std::size_t frontier = digests.size();
    while (next_rewrite < rewrite_frontiers.size() && rewrite_frontiers[next_rewrite] == frontier) {
        mix_digest(digest, kRewriteDigestDomain);
        mix_digest(digest, rewrite_frontiers[next_rewrite]);
        ++next_rewrite;
    }
    for (std::uint64_t& lane : digest) {
        if (lane == 0) { lane = 1; }
    }
    digests.push_back(digest);
}

std::size_t checked_vision_end(const vision::Item& item, std::size_t prompt_tokens) {
    if (item.token_spans.empty()) {
        throw std::invalid_argument("Vision shortlist item has no token spans");
    }
    std::size_t previous_end = 0;
    for (const vision::TokenSpan& span : item.token_spans) {
        if (span.count == 0 || span.begin > prompt_tokens ||
            span.count > prompt_tokens - span.begin || span.begin < previous_end) {
            throw std::invalid_argument("Vision shortlist item has invalid token spans");
        }
        previous_end = span.begin + span.count;
    }
    return previous_end;
}

// The items (in prompt order) that belong to the first `tokens` rows. M-RoPE: those the prefix
// covers, or nothing when it divides one. Sequential: those whose rows start in it.
std::optional<std::size_t>
prefix_items(PromptGeometry geometry, const std::vector<vision::Item>& items, std::size_t tokens) {
    if (geometry == PromptGeometry::MRoPE) { return vision::covered_items(items, tokens); }
    std::size_t count = 0;
    while (count < items.size() && !items[count].token_spans.empty() &&
           items[count].token_spans.front().begin < tokens) {
        ++count;
    }
    return count;
}

// Both prefixes of `tokens` rows hold the same items.
bool same_prefix_items(PromptGeometry geometry, const std::vector<vision::Item>& left,
                       const std::vector<vision::Item>& right, std::size_t tokens) {
    const std::optional<std::size_t> left_items  = prefix_items(geometry, left, tokens);
    const std::optional<std::size_t> right_items = prefix_items(geometry, right, tokens);
    if (!left_items || !right_items || *left_items != *right_items) { return false; }
    for (std::size_t index = 0; index < *left_items; ++index) {
        if (!vision::same_item(left[index], right[index])) { return false; }
    }
    return true;
}

// Both prefixes of `tokens` rows split at the same rewrite execution frontiers.
bool same_prefix_frontiers(const std::vector<std::uint32_t>& left,
                           const std::vector<std::uint32_t>& right, std::size_t tokens) {
    const auto left_end  = std::upper_bound(left.begin(), left.end(), tokens);
    const auto right_end = std::upper_bound(right.begin(), right.end(), tokens);
    return std::distance(left.begin(), left_end) == std::distance(right.begin(), right_end) &&
           std::equal(left.begin(), left_end, right.begin());
}

} // namespace

void ResidentPrefixIdentity::reserve(std::size_t tokens, PromptGeometry geometry) {
    geometry_ = geometry;
    if (geometry != PromptGeometry::MRoPE) { return; }
    token_types_.reserve(tokens);
    for (auto& axis : positions_) { axis.reserve(tokens); }
}

void ResidentPrefixIdentity::clear() noexcept {
    tokens_ = 0;
    token_types_.clear();
    for (auto& axis : positions_) { axis.clear(); }
    vision_items_.clear();
    rewrite_execution_frontiers_.clear();
}

void ResidentPrefixIdentity::assign(const PreparedPromptData& prompt) {
    const std::size_t tokens = prompt.token_ids.size();
    if (!prompt.well_formed()) {
        throw std::invalid_argument("prepared prompt identity metadata has an invalid shape");
    }
    geometry_ = prompt.geometry;
    tokens_   = tokens;
    if (geometry_ == PromptGeometry::MRoPE) {
        token_types_ = prompt.token_types;
        for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
            const auto begin =
                prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * tokens);
            positions_[axis].assign(begin, begin + static_cast<std::ptrdiff_t>(tokens));
        }
    }
    vision_items_                = prompt.vision_items;
    rewrite_execution_frontiers_ = prompt.identity.rewrite_execution_frontiers;
}

void ResidentPrefixIdentity::swap(ResidentPrefixIdentity& other) noexcept {
    std::swap(geometry_, other.geometry_);
    std::swap(tokens_, other.tokens_);
    token_types_.swap(other.token_types_);
    positions_.swap(other.positions_);
    vision_items_.swap(other.vision_items_);
    rewrite_execution_frontiers_.swap(other.rewrite_execution_frontiers_);
}

void ResidentPrefixIdentity::append_generated(std::size_t count, std::int32_t rope_delta,
                                              std::optional<std::uint32_t> execution_split_after) {
    const std::size_t begin = size();
    if (count > std::numeric_limits<std::size_t>::max() - begin) {
        throw std::overflow_error("generated prefix identity length overflows size_t");
    }
    std::optional<std::uint32_t> execution_frontier;
    if (execution_split_after) {
        if (*execution_split_after == 0 || *execution_split_after > count ||
            begin > std::numeric_limits<std::uint32_t>::max() - *execution_split_after) {
            throw std::invalid_argument("generated execution split is outside the appended span");
        }
        execution_frontier = static_cast<std::uint32_t>(begin) + *execution_split_after;
        if (!rewrite_execution_frontiers_.empty() &&
            rewrite_execution_frontiers_.back() >= *execution_frontier) {
            throw std::logic_error("generated execution split is not a new ordered frontier");
        }
    }
    for (std::size_t offset = 0; offset < count; ++offset) {
        const std::size_t index = begin + offset;
        if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error("generated prefix position exceeds int32");
        }
        const std::int64_t position = static_cast<std::int64_t>(index) + rope_delta;
        if (position < std::numeric_limits<std::int32_t>::min() ||
            position > std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error("generated MRoPE position exceeds int32");
        }
        if (geometry_ == PromptGeometry::MRoPE) {
            token_types_.push_back(0);
            for (auto& axis : positions_) { axis.push_back(static_cast<std::int32_t>(position)); }
        }
        ++tokens_;
    }
    if (execution_frontier) { rewrite_execution_frontiers_.push_back(*execution_frontier); }
}

void ResidentPrefixIdentity::truncate(std::size_t tokens) {
    if (tokens > size()) {
        throw std::out_of_range("cannot extend resident prefix identity by truncation");
    }
    const std::optional<std::size_t> retained_items =
        prefix_items(geometry_, vision_items_, tokens);
    if (!retained_items) {
        throw std::logic_error("resident prefix truncation divides a Vision item");
    }
    tokens_ = tokens;
    if (geometry_ == PromptGeometry::MRoPE) {
        token_types_.resize(tokens);
        for (auto& axis : positions_) { axis.resize(tokens); }
    }
    vision_items_.resize(*retained_items);
    rewrite_execution_frontiers_.erase(std::upper_bound(rewrite_execution_frontiers_.begin(),
                                                        rewrite_execution_frontiers_.end(), tokens),
                                       rewrite_execution_frontiers_.end());
}

bool ResidentPrefixIdentity::matches(const PreparedPromptData& prompt, std::size_t count) const {
    const std::size_t prompt_tokens = prompt.token_ids.size();
    if (count > prompt_tokens || count > size() || !prompt.well_formed() ||
        (count != 0 && prompt.geometry != geometry_)) {
        return false;
    }
    if (geometry_ == PromptGeometry::MRoPE) {
        if (!std::equal(prompt.token_types.begin(),
                        prompt.token_types.begin() + static_cast<std::ptrdiff_t>(count),
                        token_types_.begin())) {
            return false;
        }
        for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
            const auto begin =
                prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * prompt_tokens);
            if (!std::equal(begin, begin + static_cast<std::ptrdiff_t>(count),
                            positions_[axis].begin())) {
                return false;
            }
        }
    }
    return same_prefix_items(geometry_, prompt.vision_items, vision_items_, count) &&
           same_prefix_frontiers(prompt.identity.rewrite_execution_frontiers,
                                 rewrite_execution_frontiers_, count);
}

bool ResidentPrefixIdentity::equals(const ResidentPrefixIdentity& other) const {
    return size() == other.size() && prefix_equals(other, size());
}

bool ResidentPrefixIdentity::prefix_equals(const ResidentPrefixIdentity& other,
                                           std::size_t count) const {
    if (count > size() || count > other.size() || (count != 0 && geometry_ != other.geometry_)) {
        return false;
    }
    if (geometry_ == PromptGeometry::MRoPE) {
        if (!std::equal(token_types_.begin(),
                        token_types_.begin() + static_cast<std::ptrdiff_t>(count),
                        other.token_types_.begin())) {
            return false;
        }
        for (std::size_t axis = 0; axis < positions_.size(); ++axis) {
            if (!std::equal(positions_[axis].begin(),
                            positions_[axis].begin() + static_cast<std::ptrdiff_t>(count),
                            other.positions_[axis].begin())) {
                return false;
            }
        }
    }
    return same_prefix_items(geometry_, vision_items_, other.vision_items_, count) &&
           same_prefix_frontiers(rewrite_execution_frontiers_, other.rewrite_execution_frontiers_,
                                 count);
}

void PrefixShortlistDigests::reserve(std::size_t tokens) {
    if (tokens == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("prefix shortlist capacity overflows size_t");
    }
    digests_.reserve(tokens + 1U);
}

void PrefixShortlistDigests::clear() noexcept { digests_.clear(); }

void PrefixShortlistDigests::assign(const PreparedPromptData& prompt) {
    const std::size_t tokens = prompt.token_ids.size();
    if (!prompt.well_formed()) {
        throw std::invalid_argument("prepared prompt shortlist metadata has an invalid shape");
    }
    std::uint32_t previous_rewrite = 0;
    for (const std::uint32_t frontier : prompt.identity.rewrite_execution_frontiers) {
        if (frontier == 0 || frontier > tokens || frontier <= previous_rewrite) {
            throw std::invalid_argument(
                "rewrite execution frontiers must be ordered unique prompt positions");
        }
        previous_rewrite = frontier;
    }
    geometry_ = prompt.geometry;
    digests_.clear();
    reserve(tokens);
    digests_.push_back(kDigestOffset);
    std::size_t next_rewrite = 0;
    std::size_t next_vision  = 0;
    std::size_t next_vision_end =
        prompt.vision_items.empty() ? 0 : checked_vision_end(prompt.vision_items.front(), tokens);
    for (std::size_t index = 0; index < tokens; ++index) {
        std::optional<RowPlacement> placement;
        if (geometry_ == PromptGeometry::MRoPE) {
            placement = RowPlacement{
                .token_type = prompt.token_types[index],
                .positions  = {prompt.positions[index], prompt.positions[tokens + index],
                               prompt.positions[2U * tokens + index]},
            };
        }
        append_digest(digests_, prompt.token_ids[index], placement,
                      prompt.identity.rewrite_execution_frontiers, next_rewrite);
        const std::size_t frontier = index + 1U;
        while (next_vision < prompt.vision_items.size() && next_vision_end == frontier) {
            mix_vision_item(digests_.back(), prompt.vision_items[next_vision]);
            ++next_vision;
            if (next_vision < prompt.vision_items.size()) {
                next_vision_end = checked_vision_end(prompt.vision_items[next_vision], tokens);
                if (next_vision_end < frontier) {
                    throw std::invalid_argument("Vision shortlist items are not prefix ordered");
                }
            }
        }
    }
    if (next_rewrite != prompt.identity.rewrite_execution_frontiers.size()) {
        throw std::invalid_argument("rewrite execution frontier exceeds the prompt");
    }
    if (next_vision != prompt.vision_items.size()) {
        throw std::invalid_argument("Vision shortlist item exceeds the prompt");
    }
}

void PrefixShortlistDigests::swap(PrefixShortlistDigests& other) noexcept {
    std::swap(geometry_, other.geometry_);
    digests_.swap(other.digests_);
}

void PrefixShortlistDigests::append_generated(std::span<const TokenId> tokens,
                                              std::int32_t rope_delta,
                                              std::optional<std::uint32_t> execution_split_after) {
    if (digests_.empty()) {
        throw std::logic_error("generated shortlist append has no resident prefix");
    }
    const std::size_t begin = size();
    if (tokens.size() > std::numeric_limits<std::size_t>::max() - begin) {
        throw std::overflow_error("generated shortlist length overflows size_t");
    }
    std::array<std::uint32_t, 1> execution_frontier{};
    std::span<const std::uint32_t> rewrite_frontiers;
    if (execution_split_after) {
        if (*execution_split_after == 0 || *execution_split_after > tokens.size() ||
            begin > std::numeric_limits<std::uint32_t>::max() - *execution_split_after) {
            throw std::invalid_argument("generated shortlist split is outside the appended span");
        }
        execution_frontier[0] = static_cast<std::uint32_t>(begin) + *execution_split_after;
        rewrite_frontiers     = execution_frontier;
    }
    std::size_t next_rewrite = 0;
    for (std::size_t offset = 0; offset < tokens.size(); ++offset) {
        const std::size_t index = begin + offset;
        if (index > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::overflow_error("generated shortlist position exceeds int32");
        }
        const std::int64_t position = static_cast<std::int64_t>(index) + rope_delta;
        if (position < std::numeric_limits<std::int32_t>::min() ||
            position > std::numeric_limits<std::int32_t>::max()) {
            throw std::overflow_error("generated shortlist MRoPE position exceeds int32");
        }
        std::optional<RowPlacement> placement;
        if (geometry_ == PromptGeometry::MRoPE) {
            const std::int32_t value = static_cast<std::int32_t>(position);
            placement                = RowPlacement{.positions = {value, value, value}};
        }
        append_digest(digests_, tokens[offset], placement, rewrite_frontiers, next_rewrite);
    }
    if (next_rewrite != rewrite_frontiers.size()) {
        throw std::logic_error("generated shortlist did not commit its execution split");
    }
}

void PrefixShortlistDigests::truncate(std::size_t tokens) {
    if (digests_.empty() || tokens > size()) {
        throw std::out_of_range("cannot extend prefix shortlist by truncation");
    }
    digests_.resize(tokens + 1U);
}

std::array<std::uint64_t, 2> PrefixShortlistDigests::at(std::size_t frontier) const {
    if (digests_.empty() || frontier > size()) {
        throw std::out_of_range("prefix shortlist frontier exceeds resident identity");
    }
    return digests_[frontier];
}

bool prefix_matches(const PreparedPromptData& prompt, std::span<const TokenId> resident_tokens,
                    const ResidentPrefixIdentity& resident_identity, std::size_t count) {
    if (count > prompt.token_ids.size() || count > resident_tokens.size()) { return false; }
    return std::equal(prompt.token_ids.begin(),
                      prompt.token_ids.begin() + static_cast<std::ptrdiff_t>(count),
                      resident_tokens.begin()) &&
           resident_identity.matches(prompt, count);
}

} // namespace ninfer::models::context
