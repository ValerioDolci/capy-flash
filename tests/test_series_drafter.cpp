// SeriesDrafter (core/series_drafter.h): the next rows of generated tables. The text is split as
// the tekken expression does, one token per other character: digits in groups of three from the
// right.
#include "core/series_drafter.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using ninfer::spec::NumberTokens;
using ninfer::spec::SeriesDrafter;

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

constexpr int kDigitBase = 256; // characters are their own ids; then 0..9, 00..99, 000..999

NumberTokens numbers() {
    NumberTokens table(kDigitBase + 1110);
    int id = kDigitBase;
    for (int digits = 1, count = 10; digits <= 3; ++digits, count *= 10) {
        for (int v = 0; v < count; ++v) {
            std::string text = std::to_string(v);
            text.insert(0, static_cast<std::size_t>(digits) - text.size(), '0');
            table.add(id++, text);
        }
    }
    table.add(65, "A");
    table.add(66, "1234");
    table.add(67, "1a");
    table.add(68, "");
    return table;
}

std::vector<std::int32_t> encode(const NumberTokens& table, const std::string& text) {
    std::vector<std::int32_t> out;
    for (std::size_t i = 0; i < text.size();) {
        std::size_t end = i;
        while (end < text.size() && text[end] >= '0' && text[end] <= '9') { ++end; }
        if (end == i) {
            out.push_back(static_cast<unsigned char>(text[i++]));
            continue;
        }
        while (i < end) {
            const std::size_t n = (end - i - 1) % 3 + 1;
            out.push_back(table.token(static_cast<int>(n), std::stoi(text.substr(i, n))));
            i += n;
        }
    }
    return out;
}

// Proposals at every token of rows [from, to) of the text are its continuation; returns the share
// of tokens at which there was one.
double follow(const NumberTokens& table, const std::vector<std::string>& rows, std::size_t from,
              const char* what) {
    SeriesDrafter d(table);
    std::string head;
    std::string all;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i < from) { head += rows[i]; }
        all += rows[i];
    }
    const std::vector<std::int32_t> text = encode(table, all);
    const std::size_t begin              = encode(table, head).size();
    d.append(text.data(), begin);
    int proposed = 0, wrong = 0, asked = 0;
    for (std::size_t at = begin; at + 31 < text.size(); ++at) {
        std::int32_t out[31];
        const int k = d.propose(31, out);
        ++asked;
        if (k > 0) {
            ++proposed;
            for (int i = 0; i < k; ++i) {
                if (out[i] != text[at + static_cast<std::size_t>(i)]) {
                    ++wrong;
                    break;
                }
            }
        }
        d.append(&text[at], 1);
    }
    check(wrong == 0, std::string(what) + ": " + std::to_string(wrong) + " wrong of " +
                          std::to_string(proposed));
    return asked > 0 ? static_cast<double>(proposed) / asked : 0.0;
}

void tables() {
    const NumberTokens table = numbers();
    const char* category[]   = {"alpha", "beta", "gamma", "delta"};
    std::vector<std::string> json, csv, padded, down;
    for (int i = 1; i <= 200; ++i) {
        json.push_back("  {\"id\": " + std::to_string(i) + ", \"name\": \"item_" +
                       std::to_string(i) + "\", \"value\": " + std::to_string(i * 7) +
                       ", \"active\": " + (i % 2 != 0 ? "true" : "false") + "},\n");
        csv.push_back(std::to_string(990 + i) + ";" + std::to_string(1000 * i) + ";x;y;z;w\n");
        std::string three = std::to_string(i);
        three.insert(0, 3 - three.size(), '0');
        padded.push_back("| row " + three + " | done |\n");
        down.push_back("step " + std::to_string(500 - 2 * i) + " left, ok\n");
    }
    check(follow(table, csv, 5, "csv") > 0.95, "csv coverage");
    check(follow(table, padded, 5, "padded") > 0.95, "padded coverage");
    check(follow(table, down, 5, "down") > 0.95, "down coverage");
    // Rows of two alternating lengths ("true", "false") are one layout of two rows.
    check(follow(table, json, 12, "json") > 0.95, "json coverage");
    // A cycle of four fields of one token each.
    std::vector<std::string> cycle;
    for (int i = 0; i < 60; ++i) {
        cycle.push_back("{" + std::to_string(i) + ": " + std::string(1, category[i % 4][0]) +
                        ", tags, on},\n");
    }
    check(follow(table, cycle, 9, "cycle") > 0.95, "cycle coverage");
}

void refusals() {
    const NumberTokens table = numbers();
    check(table.digits(65) == 0 && table.digits(66) == 0 && table.digits(67) == 0 &&
              table.digits(68) == 0 && table.digits(-1) == 0 && table.digits(1 << 20) == 0,
          "only one to three digits are number tokens");
    SeriesDrafter d(table);
    std::int32_t out[31];
    check(d.propose(31, out) == 0, "no text");
    const auto say = [&](const std::string& text) {
        d.reset();
        const std::vector<std::int32_t> ids = encode(table, text);
        d.append(ids.data(), ids.size());
        return d.propose(31, out);
    };
    check(say("row 1 is x\nrow 2 is x\n") == 0, "two rows are no layout");
    check(say("row 1 is x\nrow 2 is x\nrow 3 is x\n") == 31, "three rows are");
    check(say("row 1 is x\nrow 2 is x\nrow 5 is x\n") == 0, "no step");
    check(say("row 1 is x\nrow 2 is x\nrow 3 is x\n7") == 0, "another row begins");
    check(say("once upon a time there was a cat that sat on 3 mats") == 0, "prose");
    check(d.propose(7, out) == 0, "a short window");
    check(say("a 123456789012345678 b\na 123456789012345678 b\na 123456789012345678 b\n") == 31,
          "a long digit run repeats as text");
}

void random_text() {
    // Any text: the bounds hold and every proposed token exists.
    const NumberTokens table = numbers();
    std::uint64_t rng        = 0x9E3779B97F4A7C15ULL;
    const auto next          = [&rng] {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    int bad = 0, proposals = 0;
    for (int round = 0; round < 200; ++round) {
        SeriesDrafter d(table);
        const auto period = 2 + next() % 12;
        std::vector<std::int32_t> text;
        for (std::size_t i = 0; i < 20000 / (1 + next() % 40); ++i) {
            std::int32_t t = next() % 3 == 0 ? kDigitBase + static_cast<std::int32_t>(next() % 1110)
                                             : static_cast<std::int32_t>('a' + next() % 4);
            if (text.size() > period && next() % 16 != 0) { t = text[text.size() - period]; }
            text.push_back(t);
            d.append(&t, 1);
            std::int32_t out[32];
            out[31]     = -7;
            const int k = d.propose(31, out);
            if (k < 0 || k > 31 || (k > 0 && k < SeriesDrafter::kMinTokens) || out[31] != -7) {
                ++bad;
            }
            for (int j = 0; j < k; ++j) {
                bad += out[j] < 0 || out[j] >= kDigitBase + 1110 ? 1 : 0;
            }
            proposals += k > 0 ? 1 : 0;
        }
    }
    check(bad == 0, "bounds");
    check(proposals > 1000, "random text exercised proposals");
}

} // namespace

int main() {
    tables();
    refusals();
    random_text();
    std::printf("series_drafter: %s\n", g_fail != 0 ? "FAILED" : "PASS");
    return g_fail != 0 ? 1 : 0;
}
