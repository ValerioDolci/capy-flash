// The suffix-lookup drafter (prompt lookup): no weights, no GPU.
//
// Ported from Strata (engine/include/strata/spec/suffix_drafter.hpp), MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors.
//
// Proposes the tokens that followed the longest earlier occurrence of the sequence's current
// suffix: when the output quotes its input (edits, refactors, repeated code) the continuation is
// usually exact, and one verify window accepts many tokens at once.
//
// The tables that grow, the long keys and the cursor are Basalt's (include/basalt/spec/
// suffix_drafter.hpp, MIT License, Copyright (c) 2026 Jesús Gulfo).
//
// Index: every trigram of the history (prompt + accepted output) maps to its kWays most recent end
// positions in an open-addressing table, and so does every kLongOrder-gram in a second one: a
// common trigram's few entries fill with recent repeats, the longer key still finds an old source
// of the text being quoted. The tables double with the history up to its nominal capacity, and a
// reset clears the entries in use only. A proposal checks the candidates of both and extends each
// match backwards up to `max_match`; matches shorter than `min_match` propose nothing. A quote
// (kQuote tokens or more) comes first, then a match of kEnough or more, then the longest, and the
// most recent on ties: the row of a table just written predicts the next one better than an old
// row that happens to share a few digits more.
//
// Output that quotes its input follows one source for hundreds of tokens, so the drafter keeps the
// position its last proposal read from and, once that is a quote, reads on from there while the
// history reproduces it: no search, and no jump to another occurrence of the same suffix.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::spec {

class SuffixDrafter {
public:
    static constexpr int kWays      = 8;
    static constexpr int kLongOrder = 8;
    static constexpr int kEnough    = 4;  // tokens in common: more of them say little more ...
    static constexpr int kQuote     = 16; // ... until the text is a quote of its source

    explicit SuffixDrafter(int min_match = 3, int max_match = 32,
                           std::size_t capacity_tokens = std::size_t{1} << 19);

    void reset();
    // Adds tokens to the history (the prompt, then every accepted token).
    void append(const std::int32_t* tokens, std::size_t n);

    void append(std::int32_t token) { append(&token, 1); }

    // Writes up to `max_k` proposed next tokens to `out`; returns how many (0 = no match of at
    // least min_match).
    int propose(int max_k, std::int32_t* out);

    // As propose(), for the history followed by `extra` (tokens not yet verified): the lookup
    // continues where they end. The history itself is unchanged.
    int propose_after(const std::int32_t* extra, int n_extra, int max_k, std::int32_t* out);

    // Length of the match behind the last proposal (0 if none).
    [[nodiscard]] int last_match() const { return last_match_; }

    [[nodiscard]] std::size_t size() const { return hist_.size(); }

    [[nodiscard]] const std::vector<std::int32_t>& history() const { return hist_; }

private:
    struct Slot {
        std::uint64_t key    = 0; // the n-gram's hash (0 = empty)
        std::uint32_t latest = 0; // its most recent end position
        std::uint32_t older  = 0; // index + 1 into older_ (0 = seen once)
    };

    using Older = std::array<std::uint32_t, kWays - 1>; // the positions before, most recent first

    static constexpr std::size_t kFirstSlots = std::size_t{1} << 13;

    struct Table {
        std::vector<Slot> slots;
        std::vector<std::uint32_t> used; // the slots in use, in the order they were filled

        [[nodiscard]] Slot* find(std::uint64_t key, bool insert);
    };

    void reserve(std::size_t tokens); // the tables for a history of that many
    void widen(std::size_t slots);
    void push(Slot* s, std::size_t end);
    void advance(std::int32_t token); // the cursor over a token that joins the history

    // How well a match of `len` tokens recommends its source.
    [[nodiscard]] static constexpr int rank(int len) {
        if (len >= kQuote) { return kEnough + 1; }
        return len < kEnough ? len : kEnough;
    }

    [[nodiscard]] std::uint64_t key_at(std::size_t end) const;
    [[nodiscard]] std::uint64_t long_key_at(std::size_t end) const;
    // The tokens from `next` on; past the history's end the text repeats when its period is no
    // longer than the match.
    int read(std::size_t next, int match, int max_k, std::int32_t* out) const;

    int min_match_, max_match_;
    std::vector<std::int32_t> hist_;
    Table short_, long_;
    std::vector<Older> older_;
    std::size_t max_slots_ = 1;
    int last_match_        = 0;
    std::size_t cursor_    = 0; // the position of the next expected token (0 = none)
};

} // namespace ninfer::spec
