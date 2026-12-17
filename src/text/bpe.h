#pragma once

// Byte-level BPE of a Hugging Face tokenizer.json (model.type BPE over the GPT-2 byte-level
// alphabet): the merge table, the merges of one pre-tokenized word and the alphabet. The
// normalizer, the pre-tokenization and the added tokens belong to each family's tokenizer.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::text {

struct BpeMergeRule {
    int rank   = 0;
    int result = -1;
};

struct BpeMergeEntry {
    std::uint64_t key = 0;
    int rank          = 0;
    int result        = -1;
};

// Merge table of the BPE encoder, open addressed with linear probing.
//
// Every adjacent symbol pair of every word is looked up here, and the lookup dominates encoding,
// so the table is stored flat: one power-of-two array of 16-byte entries instead of a bucket
// array plus one heap node per rule. A hit reads a single cache line rather than following a
// pointer chase, and the whole structure is smaller than the equivalent std::unordered_map even
// at a load factor below one half.
//
// The invariant that makes an empty slot recognisable is result < 0. Token ids are never
// negative, so a stored rule always has result >= 0.
class BpeMergeTable {
public:
    // Sizes the table for rule_count rules. Capacity is the smallest power of two above
    // twice that count, so at least half of the slots stay empty and every probe chain ends.
    void reset(std::size_t rule_count) {
        std::size_t capacity = 1;
        while (capacity < rule_count * 2U) { capacity <<= 1U; }
        slots_.assign(capacity, BpeMergeEntry{});
        mask_ = capacity - 1U;
    }

    // Returns false when the key is already present, which is how the loader detects a
    // duplicate pair in model.merges.
    bool insert(std::uint64_t key, BpeMergeRule rule) {
        std::uint64_t index = mix(key) & mask_;
        while (slots_[index].result >= 0) {
            if (slots_[index].key == key) { return false; }
            index = (index + 1U) & mask_;
        }
        slots_[index] = BpeMergeEntry{.key = key, .rank = rule.rank, .result = rule.result};
        return true;
    }

    [[nodiscard]] const BpeMergeEntry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = mix(key) & mask_;
        while (true) {
            const BpeMergeEntry& entry = slots_[index];
            if (entry.result < 0) { return nullptr; }
            if (entry.key == key) { return &entry; }
            index = (index + 1U) & mask_;
        }
    }

private:
    // splitmix64 finalizer. A key is two token ids packed into one word, so its low bits
    // alone would cluster badly across a power-of-two slot count.
    static std::uint64_t mix(std::uint64_t key) noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31U);
    }

    // One empty slot by default, so find() on a default-constructed table terminates.
    std::vector<BpeMergeEntry> slots_ = std::vector<BpeMergeEntry>(1);
    std::uint64_t mask_               = 0;
};

struct BpeToken {
    int id          = -1;
    std::size_t end = 0; // Byte offset in the word just after the token.
};

// Appends the tokens of one pre-tokenized word: every byte's symbol, then the merges, the lowest
// rank first and the leftmost on equal rank, until no adjacent pair has a rule. Throws
// std::invalid_argument for a byte without a symbol (-1 in byte_token_ids).
void append_bpe_word(std::vector<BpeToken>& out, std::string_view word, const BpeMergeTable& merges,
                     const std::array<int, 256>& byte_token_ids);

// The vocabulary's token for each byte's byte-level symbol; -1 where the vocabulary has none.
[[nodiscard]] std::array<int, 256>
byte_level_token_ids(const std::unordered_map<std::string, int>& token_to_id);

// The bytes a byte-level vocabulary entry stands for. Throws std::invalid_argument for invalid
// UTF-8 or a character outside the alphabet; `context` names the entry.
[[nodiscard]] std::string decode_byte_level_token(std::string_view token,
                                                  const std::string& context);

} // namespace ninfer::text
