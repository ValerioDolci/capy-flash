// The prefill plan of a prompt's media items (models/vision/prefill_plan.h), host only, on three
// items: an image at tokens [2, 6), one at [10, 14) and a video with spans [20, 22) and [24, 26).
//
// 1. Use spans: the items that end past the reuse base, a span one token earlier for a shifted
//    (MTP) consumer, overlapping or empty spans refused.
// 2. Work: each item of the uses once (suffix), the items whole below a frontier (rebuild).
// 3. Prefixes: the items a prefix covers, none when it ends inside an item (also between a video's
//    spans), splits_item; same_item and the order of an item's identity words.

#include "models/vision/prefill_plan.h"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using namespace ninfer::models::vision;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

Item item(std::vector<TokenSpan> spans, std::size_t patch_begin, std::size_t patch_count) {
    Item out;
    out.grid           = {1, 2, static_cast<std::int32_t>(patch_count / 2)};
    out.patch_begin    = patch_begin;
    out.patch_count    = patch_count;
    out.token_spans    = std::move(spans);
    out.content_digest = {static_cast<std::uint8_t>(patch_begin + 1)};
    return out;
}

std::vector<Item> items() {
    auto video       = item({{20, 2}, {24, 2}}, 32, 16);
    video.modality   = Modality::Video;
    video.timestamps = {0.0, 0.5};
    return {item({{2, 4}}, 0, 16), item({{10, 4}}, 16, 16), video};
}

bool same(const std::vector<UseSpan>& uses, const std::vector<UseSpan>& expected) {
    if (uses.size() != expected.size()) { return false; }
    for (std::size_t i = 0; i < uses.size(); ++i) {
        if (uses[i].begin != expected[i].begin || uses[i].end != expected[i].end ||
            uses[i].item != expected[i].item) {
            return false;
        }
    }
    return true;
}

template <class Call>
void refuses(Call&& call, const char* message) {
    try {
        call();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error(message);
}

void uses() {
    const auto all = items();
    require(same(suffix_uses(all, 0, false), {{2, 6, 0}, {10, 14, 1}, {20, 26, 2}}), "all uses");
    require(same(suffix_uses(all, 0, true), {{1, 6, 0}, {9, 14, 1}, {19, 26, 2}}),
            "a shifted consumer starts one token earlier");
    require(same(suffix_uses(all, 6, false), {{10, 14, 1}, {20, 26, 2}}),
            "an item ending at the reuse base is reused");
    require(same(suffix_uses(all, 22, true), {{19, 26, 2}}),
            "an item crossing the reuse base is used whole");
    require(suffix_uses(all, 26, false).empty(), "nothing past the end");
    require(same(suffix_uses({item({{0, 2}}, 0, 8)}, 0, true), {{0, 2, 0}}),
            "an item at token 0 has no earlier token");
    const std::vector adjacent{item({{2, 4}}, 0, 16), item({{6, 2}}, 16, 8)};
    require(suffix_uses(adjacent, 0, false).size() == 2, "adjacent items");
    refuses([&] { (void)suffix_uses(adjacent, 0, true); }, "overlapping shifted uses accepted");
    refuses([&] { (void)suffix_uses({item({}, 0, 8)}, 0, false); }, "an item without spans");
    require(merged_tokens(all[2]) == 4, "a video's merged tokens");
}

void work() {
    const auto all = items();
    const std::vector<UseSpan> repeated{{10, 14, 1}, {10, 14, 1}, {20, 26, 2}};
    const auto suffix = suffix_work(all, repeated);
    require(suffix.items == 2 && suffix.patches == 32, "each item once");
    const auto at = [&](std::uint32_t frontier) { return rebuild_work(all, frontier); };
    require(at(5).items == 0 && at(6).items == 1 && at(6).patches == 16, "whole items below");
    require(at(22).items == 2 && at(22).patches == 32, "a video is whole after its last span");
    require(at(26).items == 3 && at(26).patches == 48, "every item");
}

void prefixes() {
    const auto all     = items();
    const auto covered = [&](std::size_t tokens) { return covered_items(all, tokens); };
    require(covered(0) == 0U && covered(2) == 0U && covered(6) == 1U && covered(9) == 1U &&
                covered(14) == 2U && covered(26) == 3U && covered(40) == 3U,
            "covered items");
    require(!covered(4) && !covered(11) && !covered(22) && !covered(25),
            "a prefix ending inside an item covers none");
    require(splits_item(all, 4) && splits_item(all, 22) && !splits_item(all, 2) &&
                !splits_item(all, 6) && !splits_item(all, 26),
            "splits_item");

    auto other = all[0];
    require(same_item(all[0], other), "an item is itself");
    other.content_digest[31] = 1;
    require(!same_item(all[0], other), "other bytes, same grid");
    other            = all[0];
    other.grid.width = 4;
    require(!same_item(all[0], other), "another grid");
    other                      = all[2];
    other.token_spans[1].begin = 23;
    require(!same_item(all[2], other), "another span");

    std::vector<std::uint64_t> words;
    for_each_identity_word(all[2], [&](std::uint64_t word) { words.push_back(word); });
    std::vector<std::uint64_t> expected{2, 1, 2, 8, 32, 16, 33};
    expected.resize(6 + 32, 0);
    expected.insert(expected.end(), {2, 0, std::bit_cast<std::uint64_t>(0.5), 2, 20, 2, 24, 2});
    require(words == expected, "identity words: modality, grid, patches, digest, times, spans");
}

} // namespace

int main() {
    try {
        uses();
        work();
        prefixes();
        std::printf("OK vision prefill plan\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
