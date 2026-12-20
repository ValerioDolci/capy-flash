#include "models/mistral5/program/prefix_identity.h"

#include "models/vision/prefill_plan.h"

#include <algorithm>
#include <bit>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ninfer::models::mistral5::detail {
namespace {

using DigestPair = std::array<std::uint64_t, 2>;

constexpr DigestPair kDigestOffset{1469598103934665603ULL, 7809847782465536322ULL};
constexpr DigestPair kDigestPrime{1099511628211ULL, 14029467366897019727ULL};
constexpr std::uint64_t kTokenDigestDomain   = 0x6e696e6665722d74ULL;
constexpr std::uint64_t kRewriteDigestDomain = 0x6e696e6665722d72ULL;

constexpr std::uint64_t kVisionItemWord = 0x766973696f6e0001ULL;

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

void append_digest(std::vector<DigestPair>& digests, TokenId token,
                   std::span<const std::uint32_t> rewrite_frontiers, std::size_t& next_rewrite) {
    DigestPair digest = digests.back();
    mix_digest(digest, kTokenDigestDomain);
    mix_digest(digest, static_cast<std::uint32_t>(token));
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

} // namespace

namespace {

// The items (in prompt order) whose rows start before `tokens`.
std::size_t items_started(const std::vector<vision::Item>& items, std::size_t tokens) {
    std::size_t count = 0;
    while (count < items.size() && !items[count].token_spans.empty() &&
           items[count].token_spans.front().begin < tokens) {
        ++count;
    }
    return count;
}

// The images that start in the first `tokens` tokens are the same in both.
bool same_items(const std::vector<vision::Item>& left, const std::vector<vision::Item>& right,
                std::size_t tokens) {
    const std::size_t count = items_started(left, tokens);
    if (count != items_started(right, tokens)) { return false; }
    for (std::size_t index = 0; index < count; ++index) {
        if (!vision::same_item(left[index], right[index])) { return false; }
    }
    return true;
}

} // namespace

void ResidentPrefixIdentity::reserve(std::size_t tokens) { (void)tokens; }

void ResidentPrefixIdentity::clear() noexcept {
    tokens_ = 0;
    rewrite_execution_frontiers_.clear();
    vision_items_.clear();
}

void ResidentPrefixIdentity::assign(const PreparedPromptData& prompt) {
    tokens_                      = prompt.token_ids.size();
    rewrite_execution_frontiers_ = prompt.identity.rewrite_execution_frontiers;
    vision_items_                = prompt.vision_items;
}

void ResidentPrefixIdentity::swap(ResidentPrefixIdentity& other) noexcept {
    std::swap(tokens_, other.tokens_);
    rewrite_execution_frontiers_.swap(other.rewrite_execution_frontiers_);
    vision_items_.swap(other.vision_items_);
}

void ResidentPrefixIdentity::append_generated(std::size_t count,
                                              std::optional<std::uint32_t> execution_split_after) {
    const std::size_t begin = size();
    if (count > std::numeric_limits<std::size_t>::max() - begin) {
        throw std::overflow_error("generated prefix identity length overflows size_t");
    }
    if (begin + count > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("generated prefix position exceeds int32");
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
    tokens_ = begin + count;
    if (execution_frontier) { rewrite_execution_frontiers_.push_back(*execution_frontier); }
}

void ResidentPrefixIdentity::truncate(std::size_t tokens) {
    if (tokens > size()) {
        throw std::out_of_range("cannot extend resident prefix identity by truncation");
    }
    tokens_ = tokens;
    rewrite_execution_frontiers_.erase(std::upper_bound(rewrite_execution_frontiers_.begin(),
                                                        rewrite_execution_frontiers_.end(), tokens),
                                       rewrite_execution_frontiers_.end());
    vision_items_.resize(items_started(vision_items_, tokens));
}

bool ResidentPrefixIdentity::matches(const PreparedPromptData& prompt, std::size_t count) const {
    if (count > prompt.token_ids.size() || count > size()) { return false; }
    const auto incoming_end =
        std::upper_bound(prompt.identity.rewrite_execution_frontiers.begin(),
                         prompt.identity.rewrite_execution_frontiers.end(), count);
    const auto resident_end = std::upper_bound(rewrite_execution_frontiers_.begin(),
                                               rewrite_execution_frontiers_.end(), count);
    return std::distance(prompt.identity.rewrite_execution_frontiers.begin(), incoming_end) ==
               std::distance(rewrite_execution_frontiers_.begin(), resident_end) &&
           std::equal(prompt.identity.rewrite_execution_frontiers.begin(), incoming_end,
                      rewrite_execution_frontiers_.begin()) &&
           same_items(prompt.vision_items, vision_items_, count);
}

bool ResidentPrefixIdentity::equals(const ResidentPrefixIdentity& other) const {
    return size() == other.size() && prefix_equals(other, size());
}

bool ResidentPrefixIdentity::prefix_equals(const ResidentPrefixIdentity& other,
                                           std::size_t count) const {
    if (count > size() || count > other.size()) { return false; }
    const auto left_end  = std::upper_bound(rewrite_execution_frontiers_.begin(),
                                            rewrite_execution_frontiers_.end(), count);
    const auto right_end = std::upper_bound(other.rewrite_execution_frontiers_.begin(),
                                            other.rewrite_execution_frontiers_.end(), count);
    return std::distance(rewrite_execution_frontiers_.begin(), left_end) ==
               std::distance(other.rewrite_execution_frontiers_.begin(), right_end) &&
           std::equal(rewrite_execution_frontiers_.begin(), left_end,
                      other.rewrite_execution_frontiers_.begin()) &&
           same_items(vision_items_, other.vision_items_, count);
}

void PrefixShortlistDigests::reserve(std::size_t tokens) {
    if (tokens == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("prefix shortlist capacity overflows size_t");
    }
    digests_.reserve(tokens + 1U);
}

void PrefixShortlistDigests::clear() noexcept { digests_.clear(); }

void PrefixShortlistDigests::assign(const PreparedPromptData& prompt) {
    const std::size_t tokens       = prompt.token_ids.size();
    std::uint32_t previous_rewrite = 0;
    for (const std::uint32_t frontier : prompt.identity.rewrite_execution_frontiers) {
        if (frontier == 0 || frontier > tokens || frontier <= previous_rewrite) {
            throw std::invalid_argument(
                "rewrite execution frontiers must be ordered unique prompt positions");
        }
        previous_rewrite = frontier;
    }
    digests_.clear();
    reserve(tokens);
    digests_.push_back(kDigestOffset);
    std::size_t next_rewrite = 0;
    std::size_t next_item    = 0;
    for (std::size_t index = 0; index < tokens; ++index) {
        append_digest(digests_, prompt.token_ids[index],
                      prompt.identity.rewrite_execution_frontiers, next_rewrite);
        // After an image's last row its identity joins the digest: images that tokenize alike
        // differ from there on.
        while (next_item < prompt.vision_items.size() &&
               !prompt.vision_items[next_item].token_spans.empty() &&
               prompt.vision_items[next_item].token_spans.back().begin +
                       prompt.vision_items[next_item].token_spans.back().count ==
                   index + 1) {
            mix_digest(digests_.back(), kVisionItemWord);
            vision::for_each_identity_word(prompt.vision_items[next_item],
                                           [&](std::uint64_t word) { mix_digest(digests_.back(), word); });
            ++next_item;
        }
    }
    if (next_rewrite != prompt.identity.rewrite_execution_frontiers.size()) {
        throw std::invalid_argument("rewrite execution frontier exceeds the prompt");
    }
}

void PrefixShortlistDigests::swap(PrefixShortlistDigests& other) noexcept {
    digests_.swap(other.digests_);
}

void PrefixShortlistDigests::append_generated(std::span<const TokenId> tokens,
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
    if (begin + tokens.size() >
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("generated shortlist position exceeds int32");
    }
    std::size_t next_rewrite = 0;
    for (const TokenId token : tokens) {
        append_digest(digests_, token, rewrite_frontiers, next_rewrite);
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

} // namespace ninfer::models::mistral5::detail
