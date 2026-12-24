#pragma once

// The prefill of a prompt's media items, as plain functions on the items, shared by the families
// with a Vision tower: which tokens read which item, the items a prefill encodes, and the items a
// reusable prefix covers.

#include "models/vision/prompt_media.h"
#include "ninfer/types.h"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::models::vision {

// The prompt tokens [begin, end) whose forward reads the merged embeddings of item `item`.
struct UseSpan {
    std::uint32_t begin = 0;
    std::uint32_t end   = 0;
    std::uint32_t item  = 0;
};

// The Vision part of a prefill's work (runtime::make_prefill_work): the items it encodes and their
// patches.
struct PrefillVisionWork {
    std::uint64_t items   = 0;
    std::uint64_t patches = 0;
};

// The prompt rows an item fills, one per merged token: the tokens of its spans.
[[nodiscard]] std::size_t merged_tokens(const Item& item) noexcept;

// The use spans of the items that end past `reuse_base`, in item order, each from the item's first
// token to the end of its last. With `shifted_consumer` (an MTP head, whose column p takes the
// embedding of token p + 1) a span starts one token earlier. Throws std::invalid_argument when two
// items' use spans overlap.
[[nodiscard]] std::vector<UseSpan> suffix_uses(const std::vector<Item>& items,
                                               std::uint32_t reuse_base, bool shifted_consumer);

// Each item of `uses` once, with its patches.
[[nodiscard]] PrefillVisionWork suffix_work(const std::vector<Item>& items,
                                            std::span<const UseSpan> uses);

// The items whose spans all end at or before `frontier` (those a prefill of the first `frontier`
// tokens encodes), with their patches.
[[nodiscard]] PrefillVisionWork rebuild_work(const std::vector<Item>& items,
                                             std::uint32_t frontier);

// True when `frontier` falls strictly inside the token spans of an item, or an item has none: a
// prefix ending there would hold part of an item, which no cache can resume from.
[[nodiscard]] bool splits_item(const std::vector<Item>& items, std::size_t frontier);

// The number of items inside the first `tokens` tokens; empty when `tokens` divides an item, an
// item has no span, or an item inside follows one past it.
[[nodiscard]] std::optional<std::size_t> covered_items(const std::vector<Item>& items,
                                                       std::size_t tokens);

// Modality, grid, patch range, content digest, timestamps and token spans are all equal.
[[nodiscard]] bool same_item(const Item& left, const Item& right);

// Whether the items inside the first `frontier` tokens are the same in both lists, and neither
// list has an item across the frontier.
[[nodiscard]] bool same_covered_items(const std::vector<Item>& left, const std::vector<Item>& right,
                                      std::size_t frontier);

// Passes the 64-bit words of an item's identity in a prefix digest to `mix`, in this order:
// modality, grid (temporal, height, width), patch begin and count, the content digest byte by byte,
// the timestamps and the token spans (begin, count), each sequence after its length.
template <class Mix>
void for_each_identity_word(const Item& item, Mix&& mix) {
    mix(std::uint64_t{static_cast<std::uint8_t>(item.modality)});
    mix(std::uint64_t{static_cast<std::uint32_t>(item.grid.temporal)});
    mix(std::uint64_t{static_cast<std::uint32_t>(item.grid.height)});
    mix(std::uint64_t{static_cast<std::uint32_t>(item.grid.width)});
    mix(std::uint64_t{item.patch_begin});
    mix(std::uint64_t{item.patch_count});
    for (const std::uint8_t byte : item.content_digest) { mix(std::uint64_t{byte}); }
    mix(std::uint64_t{item.timestamps.size()});
    for (const double timestamp : item.timestamps) { mix(std::bit_cast<std::uint64_t>(timestamp)); }
    mix(std::uint64_t{item.token_spans.size()});
    for (const TokenSpan& span : item.token_spans) {
        mix(std::uint64_t{span.begin});
        mix(std::uint64_t{span.count});
    }
}

// Prefix identity of a token sequence and its items: two independent 64-bit polynomial hashes.
using PrefixDigest = std::array<std::uint64_t, 2>;

// digests[f] = digest of tokens[0..f) and of the items among them: an item enters after its last
// row, so the digest of a frontier inside an item holds its rows but not the item.
[[nodiscard]] std::vector<PrefixDigest> prefix_digests(std::span<const TokenId> tokens,
                                                       std::span<const Item> items);

} // namespace ninfer::models::vision
