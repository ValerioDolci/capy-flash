#include "text/bpe.h"
#include "text/bpe_merges.h"

#include "text/unicode.h"

#include <limits>
#include <queue>
#include <stdexcept>

namespace ninfer::text {
namespace {

namespace uni = unicode_internal;

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

// GPT-2 byte-level alphabet: printable Latin-1 bytes map to themselves, the others to U+0100+.
std::array<std::uint32_t, 256> byte_level_codepoints() {
    std::array<std::uint32_t, 256> codepoints{};
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        codepoints[static_cast<std::size_t>(byte)] =
            visible ? static_cast<std::uint32_t>(byte) : next++;
    }
    return codepoints;
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

} // namespace

BpeMergeTable load_bpe_merges(const nlohmann::json& merges, std::string_view label,
                              const std::unordered_map<std::string, int>& token_to_id) {
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (const nlohmann::json& item : merges) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item[0].is_string() && item[1].is_string()) {
            left  = item[0].get<std::string>();
            right = item[1].get<std::string>();
        } else if (item.is_string()) {
            const std::string pair  = item.get<std::string>();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

void append_bpe_word(std::vector<BpeToken>& out, std::string_view word, const BpeMergeTable& merges,
                     const std::array<int, 256>& byte_token_ids) {
    std::vector<BpeNode> nodes(word.size());
    for (std::size_t index = 0; index < word.size(); ++index) {
        const int symbol = byte_token_ids[static_cast<unsigned char>(word[index])];
        if (symbol < 0) {
            throw std::invalid_argument(
                "Tokenizer::encode produced byte symbol outside vocabulary");
        }
        nodes[index] = BpeNode{.symbol   = symbol,
                               .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                               .next = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                               .end  = index + 1};
    }
    std::priority_queue<BpeCandidate, std::vector<BpeCandidate>, LaterBpeCandidate> queue;
    const auto push_candidate = [&](int left) {
        if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
        const int right = nodes[static_cast<std::size_t>(left)].next;
        if (right < 0) { return; }
        const BpeMergeEntry* rule =
            merges.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                       nodes[static_cast<std::size_t>(right)].symbol));
        if (rule == nullptr) { return; }
        queue.push(BpeCandidate{
            .rank             = rule->rank,
            .left             = left,
            .right            = right,
            .result           = rule->result,
            .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
            .right_generation = nodes[static_cast<std::size_t>(right)].generation,
        });
    };
    for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
        push_candidate(static_cast<int>(index));
    }
    while (!queue.empty()) {
        const BpeCandidate candidate = queue.top();
        queue.pop();
        BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
        BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
        if (!left.live || !right.live || left.next != candidate.right ||
            left.generation != candidate.left_generation ||
            right.generation != candidate.right_generation) {
            continue;
        }
        left.symbol = candidate.result;
        left.end    = right.end;
        ++left.generation;
        left.next  = right.next;
        right.live = false;
        ++right.generation;
        if (left.next >= 0) {
            nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
        }
        push_candidate(left.previous);
        push_candidate(candidate.left);
    }
    for (int node = nodes.empty() ? -1 : 0; node >= 0;
         node     = nodes[static_cast<std::size_t>(node)].next) {
        const BpeNode& merged = nodes[static_cast<std::size_t>(node)];
        out.push_back(BpeToken{.id = merged.symbol, .end = merged.end});
    }
}

std::array<int, 256> byte_level_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    const auto codepoints = byte_level_codepoints();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token =
            token_to_id.find(uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoints[byte])));
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

std::string decode_byte_level_token(std::string_view token, const std::string& context) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = [] {
        std::unordered_map<std::uint32_t, char> decoder;
        const auto codepoints = byte_level_codepoints();
        for (std::size_t byte = 0; byte < codepoints.size(); ++byte) {
            decoder.emplace(codepoints[byte], static_cast<char>(static_cast<unsigned char>(byte)));
        }
        return decoder;
    }();
    const std::vector<uni::CodepointSpan> codepoints = uni::utf8_codepoints(token, context);
    std::string bytes;
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument(context +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

} // namespace ninfer::text
