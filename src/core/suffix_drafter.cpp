// Ported from Strata (engine/src/spec/suffix_drafter.cpp), MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors; growing tables, long keys and cursor
// after Basalt (src/spec/suffix_drafter.cpp), MIT License, Copyright (c) 2026 Jesús Gulfo. See
// suffix_drafter.h.
#include "core/suffix_drafter.h"

#include <algorithm>
#include <utility>

namespace ninfer::spec {

namespace {
std::uint64_t mix(std::uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    return x ^ (x >> 33);
}
} // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, std::size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    // Load factor <= 0.5 at the nominal capacity.
    while (max_slots_ < capacity_tokens * 2) { max_slots_ <<= 1; }
    short_.slots.assign(std::min(max_slots_, kFirstSlots), Slot{});
    long_.slots.assign(short_.slots.size(), Slot{});
}

void SuffixDrafter::reset() {
    hist_.clear();
    older_.clear();
    for (Table* table : {&short_, &long_}) {
        for (const std::uint32_t i : table->used) { table->slots[i] = Slot{}; }
        table->used.clear();
    }
    last_match_ = 0;
    cursor_     = 0;
}

SuffixDrafter::Slot* SuffixDrafter::Table::find(std::uint64_t key, bool insert) {
    const std::size_t mask = slots.size() - 1;
    for (std::size_t i = key & mask, probes = 0; probes <= mask; i = (i + 1) & mask, ++probes) {
        Slot& s = slots[i];
        if (s.key == key) { return &s; }
        if (s.key == 0) {
            if (!insert) { return nullptr; }
            s.key = key;
            used.push_back(static_cast<std::uint32_t>(i));
            return &s;
        }
    }
    return nullptr; // table full: the history outgrew its capacity
}

void SuffixDrafter::reserve(std::size_t tokens) {
    std::size_t slots = short_.slots.size();
    while (slots < max_slots_ && slots < tokens * 2) { slots *= 2; }
    if (slots != short_.slots.size()) { widen(slots); }
}

void SuffixDrafter::widen(std::size_t slots) {
    for (Table* table : {&short_, &long_}) {
        Table wider;
        wider.slots.assign(slots, Slot{});
        wider.used.reserve(table->used.size());
        for (const std::uint32_t i : table->used) {
            const Slot& s            = table->slots[i];
            *wider.find(s.key, true) = s;
        }
        *table = std::move(wider);
    }
}

std::uint64_t SuffixDrafter::key_at(std::size_t end) const {
    const std::uint64_t a = static_cast<std::uint32_t>(hist_[end - 2]);
    const std::uint64_t b = static_cast<std::uint32_t>(hist_[end - 1]);
    const std::uint64_t c = static_cast<std::uint32_t>(hist_[end]);
    return mix(a * 0x9E3779B97F4A7C15ULL ^ mix(b + 0x632BE59BD9B4E019ULL) ^ (c << 1)) | 1ULL;
}

std::uint64_t SuffixDrafter::long_key_at(std::size_t end) const {
    // A polynomial over the tokens, mixed once: a prompt indexes one key per token.
    std::uint64_t h = 0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(kLongOrder); ++i) {
        h = (h + static_cast<std::uint32_t>(hist_[end - i]) + 1ULL) * 0x9E3779B97F4A7C15ULL;
    }
    return mix(h) | 1ULL;
}

void SuffixDrafter::push(Slot* s, std::size_t end) {
    if (s == nullptr) { return; }
    if (s->latest != 0) {
        if (s->older == 0) {
            older_.emplace_back();
            s->older = static_cast<std::uint32_t>(older_.size());
        }
        Older& older = older_[s->older - 1];
        std::copy_backward(older.begin(), older.end() - 1, older.end());
        older[0] = s->latest;
    }
    s->latest = static_cast<std::uint32_t>(end);
}

void SuffixDrafter::advance(std::int32_t token) {
    if (cursor_ == 0) { return; }
    cursor_ = cursor_ < hist_.size() && hist_[cursor_] == token ? cursor_ + 1 : 0;
}

void SuffixDrafter::append(const std::int32_t* tokens, std::size_t n) {
    // Entries never outnumber tokens. A prompt sizes the tables at once; tokens that arrive one by
    // one double them.
    if (hist_.size() + n > short_.slots.size() / 2) { reserve(hist_.size() + n); }
    for (std::size_t i = 0; i < n; ++i) {
        advance(tokens[i]);
        hist_.push_back(tokens[i]);
        const std::size_t end = hist_.size() - 1;
        if (end < 2) { continue; }
        push(short_.find(key_at(end), true), end);
        if (end + 1 >= static_cast<std::size_t>(kLongOrder)) {
            push(long_.find(long_key_at(end), true), end);
        }
    }
}

int SuffixDrafter::read(std::size_t next, int match, int max_k, std::int32_t* out) const {
    const std::size_t n      = hist_.size();
    const std::size_t period = n - next;
    const bool periodic      = static_cast<std::size_t>(match) >= period;
    int k                    = 0;
    // The continuation may run into the current suffix.
    for (std::size_t q = next; k < max_k; ++q) {
        if (q >= n && !periodic) { break; }
        out[k] = q < n ? hist_[q] : out[q - n];
        ++k;
    }
    return k;
}

int SuffixDrafter::propose(int max_k, std::int32_t* out) {
    last_match_         = 0;
    const std::size_t n = hist_.size();
    if (n < 4 || max_k <= 0) { return 0; }
    const std::size_t cur = n - 1;
    // The tokens before `end` (inclusive) that equal the history's last.
    const auto match = [&](std::size_t end) {
        int len = 0;
        while (len < max_match_ && static_cast<std::size_t>(len) <= end &&
               hist_[end - static_cast<std::size_t>(len)] ==
                   hist_[cur - static_cast<std::size_t>(len)]) {
            ++len;
        }
        return len;
    };
    if (cursor_ != 0 && cursor_ <= cur) {
        const int len = match(cursor_ - 1);
        if (len >= std::max(min_match_, kQuote)) {
            last_match_ = len;
            return read(cursor_, len, max_k, out);
        }
    }
    cursor_              = 0;
    std::size_t best_end = 0;
    int best_len         = 0;
    const auto search    = [&](const Slot* s) {
        if (s == nullptr) { return; }
        const auto candidate = [&](std::size_t p) {
            if (p == 0 || p >= cur) { return; } // none, or the current suffix itself
            const int len = match(p);
            if (len < min_match_) { return; }
            if (rank(len) > rank(best_len) || (rank(len) == rank(best_len) && p > best_end)) {
                best_len = len;
                best_end = p;
            }
        };
        candidate(s->latest);
        if (s->older == 0) { return; }
        for (const std::uint32_t p : older_[s->older - 1]) { candidate(p); }
    };
    if (n >= static_cast<std::size_t>(kLongOrder)) { search(long_.find(long_key_at(cur), false)); }
    search(short_.find(key_at(cur), false));
    if (best_len == 0) { return 0; }
    last_match_ = best_len;
    cursor_     = best_end + 1;
    return read(cursor_, best_len, max_k, out);
}

int SuffixDrafter::propose_after(const std::int32_t* extra, int n_extra, int max_k,
                                 std::int32_t* out) {
    if (n_extra <= 0) { return propose(max_k, out); }
    // The index holds the history's n-grams only: appended without indexing, the extra tokens just
    // form the suffix.
    const std::size_t n0     = hist_.size();
    const std::size_t cursor = cursor_;
    for (int i = 0; i < n_extra; ++i) {
        advance(extra[i]);
        hist_.push_back(extra[i]);
    }
    const int k = propose(max_k, out);
    hist_.resize(n0);
    cursor_ = cursor;
    return k;
}

} // namespace ninfer::spec
