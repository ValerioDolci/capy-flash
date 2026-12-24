#pragma once

// Compact host identity for the model inputs licensed by the resident KV and recurrent state.

#include "models/context/prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::context {

// The identity of a resident token sequence beyond its tokens: its length, the rewrite execution
// frontiers its prefill split at, its media items and, for an M-RoPE prompt, each row's type and
// positions. The geometry is the assigned prompt's.
class ResidentPrefixIdentity {
public:
    // Room for a sequence of `tokens` rows in the family's geometry.
    void reserve(std::size_t tokens, PromptGeometry geometry);
    void clear() noexcept;
    void assign(const PreparedPromptData& prompt);
    void swap(ResidentPrefixIdentity& other) noexcept;
    void append_generated(std::size_t count, std::int32_t rope_delta,
                          std::optional<std::uint32_t> execution_split_after = std::nullopt);
    void truncate(std::size_t tokens);

    [[nodiscard]] std::size_t size() const noexcept { return tokens_; }

    // The disk tier derives the identity of the Vision placeholders from these
    // (storage/disk_kv.cpp). Empty for a Sequential prompt.
    [[nodiscard]] std::span<const std::uint8_t> token_types() const noexcept {
        return token_types_;
    }

    [[nodiscard]] const std::vector<vision::Item>& vision_items() const noexcept {
        return vision_items_;
    }

    [[nodiscard]] bool matches(const PreparedPromptData& prompt, std::size_t count) const;
    [[nodiscard]] bool equals(const ResidentPrefixIdentity& other) const;
    [[nodiscard]] bool prefix_equals(const ResidentPrefixIdentity& other, std::size_t count) const;

private:
    PromptGeometry geometry_ = PromptGeometry::Sequential;
    std::size_t tokens_      = 0;
    std::vector<std::uint8_t> token_types_;              // M-RoPE only
    std::array<std::vector<std::int32_t>, 3> positions_; // M-RoPE only
    std::vector<vision::Item> vision_items_;
    std::vector<std::uint32_t> rewrite_execution_frontiers_;
};

// One rolling digest per token frontier. This is only a content shortlist: exact token and
// ResidentPrefixIdentity comparison remains authoritative for reuse. Keeping it separate from the
// exact identity avoids retaining hash-only state in immutable capture backings.
class PrefixShortlistDigests {
public:
    void reserve(std::size_t tokens);
    void clear() noexcept;
    void assign(const PreparedPromptData& prompt);
    void swap(PrefixShortlistDigests& other) noexcept;
    void append_generated(std::span<const TokenId> tokens, std::int32_t rope_delta,
                          std::optional<std::uint32_t> execution_split_after = std::nullopt);
    void truncate(std::size_t tokens);

    [[nodiscard]] std::size_t size() const noexcept {
        return digests_.empty() ? 0 : digests_.size() - 1U;
    }

    [[nodiscard]] std::array<std::uint64_t, 2> at(std::size_t frontier) const;

private:
    PromptGeometry geometry_ = PromptGeometry::Sequential;
    std::vector<std::array<std::uint64_t, 2>> digests_;
};

[[nodiscard]] bool prefix_matches(const PreparedPromptData& prompt,
                                  std::span<const TokenId> resident_tokens,
                                  const ResidentPrefixIdentity& resident_identity,
                                  std::size_t count);

} // namespace ninfer::models::context
