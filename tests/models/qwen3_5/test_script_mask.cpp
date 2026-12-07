// Script mask (serve --mask-scripts, text/script_mask.h) on the real Qwen tokenizer: the tokenizer
// files of a Qwen3.8 checkpoint (tokenizer.json, tokenizer_config.json, generation_config.json) in
// NINFER_TEST_TOKENIZER_DIR; skips (77) without them. CPU only. For every group alone and for the
// non-latin preset, through Frontend::script_token_mask:
//  - closure, exhaustively: no sequence of allowed tokens writes a masked character. The output's
//    strict UTF-8 decoding is re-implemented below as a byte-at-a-time decoder, run from every
//    pending-byte state that the allowed tokens reach;
//  - necessity: every masked token writes a masked character alone or followed by allowed one-byte
//    continuation tokens, so allowing any masked token again breaks closure;
//  - special tokens stay allowed; the masked-token counts of the 248 077-token Qwen vocabulary;
//  - Latin, Vietnamese, Greek, math, symbols and emoji keep their canonical tokenization.
// A negative control re-allows one masked lead-byte token: the exploration must then find a
// masked character.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/tokenizer.h"
#include "text/script_mask.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

namespace q35 = ninfer::models::qwen3_5;
namespace fi  = ninfer::models::qwen3_5::frontend;
using ninfer::MaskedScript;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::string read_file(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error("cannot open " + path); }
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

constexpr char32_t kReplacement = 0xFFFD;

// Strict UTF-8 decoding one byte at a time, as the output decoder publishes it: a byte that cannot
// continue the pending sequence ends it with one U+FFFD and is decoded again; a byte that starts
// no character is one U+FFFD. `pending` holds the bytes of an incomplete character.
class Utf8Decoder {
public:
    explicit Utf8Decoder(std::string_view pending = {}) {
        for (const char byte : pending) {
            feed(static_cast<unsigned char>(byte),
                 [](char32_t) { throw std::logic_error("a pending state emitted a character"); });
        }
    }

    template <class Emit>
    void feed(unsigned char byte, Emit&& emit) {
        while (true) {
            if (need_ == 0) {
                start(byte, emit);
                return;
            }
            if (byte >= low_ && byte <= high_) {
                value_ = (value_ << 6U) | (byte & 0x3FU);
                pending_.push_back(static_cast<char>(byte));
                low_  = 0x80;
                high_ = 0xBF;
                if (--need_ == 0) {
                    emit(value_);
                    pending_.clear();
                }
                return;
            }
            emit(kReplacement);
            need_ = 0;
            pending_.clear();
        }
    }

    [[nodiscard]] const std::string& pending() const noexcept { return pending_; }

private:
    template <class Emit>
    void start(unsigned char byte, Emit&& emit) {
        if (byte < 0x80) {
            emit(static_cast<char32_t>(byte));
            return;
        }
        low_  = 0x80;
        high_ = 0xBF;
        if (byte >= 0xC2 && byte <= 0xDF) {
            need_  = 1;
            value_ = byte & 0x1FU;
        } else if (byte >= 0xE0 && byte <= 0xEF) {
            need_  = 2;
            value_ = byte & 0x0FU;
            if (byte == 0xE0) { low_ = 0xA0; }
            if (byte == 0xED) { high_ = 0x9F; }
        } else if (byte >= 0xF0 && byte <= 0xF4) {
            need_  = 3;
            value_ = byte & 0x07U;
            if (byte == 0xF0) { low_ = 0x90; }
            if (byte == 0xF4) { high_ = 0x8F; }
        } else {
            emit(kReplacement);
            return;
        }
        pending_.assign(1, static_cast<char>(byte));
    }

    int need_       = 0;
    char32_t value_ = 0;
    unsigned low_   = 0x80;
    unsigned high_  = 0xBF;
    std::string pending_;
};

bool is_continuation(char byte) {
    const auto value = static_cast<unsigned char>(byte);
    return value >= 0x80 && value <= 0xBF;
}

struct Excluded {
    std::vector<ninfer::text::CodePointRange> ranges;

    explicit Excluded(std::span<const MaskedScript> scripts) {
        for (const MaskedScript script : scripts) {
            const auto group = ninfer::text::masked_script_ranges(script);
            ranges.insert(ranges.end(), group.begin(), group.end());
        }
    }

    [[nodiscard]] bool contains(char32_t cp) const {
        return std::any_of(ranges.begin(), ranges.end(), [&](const auto& range) {
            return range.first <= cp && cp <= range.last;
        });
    }
};

bool allowed(std::span<const std::uint32_t> mask, std::size_t token) {
    return (mask[token / 32] >> (token % 32)) & 1U;
}

struct Vocabulary {
    std::shared_ptr<const fi::Tokenizer> tokenizer;
    std::vector<std::optional<std::string>> text; // nullopt: special or invalid (writes no text)
    std::array<int, 256> byte_token{};
};

// Decodes `state` + `token` and reports the first masked character, if any.
std::optional<char32_t> masked_character(const Excluded& excluded, std::string_view state,
                                         std::string_view token, std::string* next_state) {
    Utf8Decoder decoder(state);
    std::optional<char32_t> found;
    for (const char byte : token) {
        decoder.feed(static_cast<unsigned char>(byte), [&](char32_t cp) {
            if (!found && excluded.contains(cp)) { found = cp; }
        });
    }
    if (next_state != nullptr) { *next_state = decoder.pending(); }
    return found;
}

// Every pending state reachable with allowed tokens, from the empty one. Returns the number of
// (state, token) pairs that write a masked character, printing the first few.
std::size_t closure_violations(const Vocabulary& vocabulary, std::span<const std::uint32_t> mask,
                               const Excluded& excluded, std::size_t* states_seen) {
    std::vector<std::size_t> all, continuation_led;
    for (std::size_t id = 0; id < vocabulary.text.size(); ++id) {
        if (!allowed(mask, id) || !vocabulary.text[id] || vocabulary.text[id]->empty()) {
            continue;
        }
        all.push_back(id);
        if (is_continuation((*vocabulary.text[id])[0])) { continuation_led.push_back(id); }
    }
    std::unordered_set<std::string> seen{""};
    std::vector<std::string> work{""};
    std::size_t violations = 0;
    while (!work.empty()) {
        const std::string state = std::move(work.back());
        work.pop_back();
        // From a pending state, a token whose first byte continues nothing ends the pending
        // sequence there (one U+FFFD) and then decodes exactly as from the empty state, which
        // explores every token: only the tokens that start with a continuation byte are new.
        for (const std::size_t id : state.empty() ? all : continuation_led) {
            std::string next;
            if (const auto cp = masked_character(excluded, state, *vocabulary.text[id], &next)) {
                if (++violations <= 5) {
                    std::cerr << "  closure: state of " << state.size() << " bytes + token " << id
                              << " writes U+" << std::hex << static_cast<std::uint32_t>(*cp)
                              << std::dec << '\n';
                }
            }
            if (seen.insert(next).second) { work.push_back(next); }
        }
    }
    *states_seen = seen.size();
    return violations;
}

// A masked token writes a masked character alone or followed by one-byte continuation tokens.
bool necessary(const Vocabulary& vocabulary, std::span<const std::uint32_t> mask,
               const Excluded& excluded, const std::string& token) {
    std::string pending;
    if (masked_character(excluded, "", token, &pending)) { return true; }
    if (pending.empty()) { return false; }
    std::vector<std::string> frontier{pending};
    for (int depth = 0; depth < 3 && !frontier.empty(); ++depth) {
        std::vector<std::string> next_frontier;
        for (const std::string& state : frontier) {
            for (unsigned byte = 0x80; byte <= 0xBF; ++byte) {
                const int id = vocabulary.byte_token[byte];
                if (id < 0 || !allowed(mask, static_cast<std::size_t>(id))) { continue; }
                std::string next;
                if (masked_character(excluded, state, std::string(1, static_cast<char>(byte)),
                                     &next)) {
                    return true;
                }
                if (!next.empty()) { next_frontier.push_back(next); }
            }
        }
        frontier = std::move(next_frontier);
    }
    return false;
}

// Masked tokens of the 248 077-token Qwen3.8 / Qwen4 vocabulary.
const std::map<std::string, std::size_t> kQwenMaskedCounts{
    {"cjk", 66'549},   {"cyrillic", 18'587}, {"armenian", 92},    {"hebrew", 523},
    {"arabic", 8'878}, {"indic", 2'673},     {"thai-lao", 5'784}, {"non-latin", 103'078},
};

// Text whose canonical tokenization must stay entirely allowed.
const std::array kMustStayCanonical{
    "Città, perché, già, più: l'«euro» costa 3,50 €; naïve café, Über, Straße, señor, ação, Łódź, "
    "Ærø, œuvre, ø, å.",
    "Tiếng Việt: Hà Nội là thủ đô. Người ta thường nói rằng học, học nữa, học mãi. ạ ả ấ ầ ẩ ẫ ậ ắ "
    "ằ ẳ ẵ ặ ẹ ẻ ẽ ế ề ể ễ ệ ỉ ị ọ ỏ ố ồ ổ ỗ ộ ớ ờ ở ỡ ợ ụ ủ ứ ừ ử ữ ự ỳ ỵ ỷ ỹ đ Đ ư ơ",
    "Ἐν ἀρχῇ ἦν ὁ λόγος. αβγδεζηθικλμνξοπρστυφχψω ΑΒΓΔΘΛΞΠΣΦΨΩ",
    "Siano A ⊂ B ⊆ C, x ∈ A ∪ B, ⌊x⌋ ≤ ⌈x⌉, f: ℝ → ℝ, ∀ε > 0 ∃δ, A ⊕ B, u ⊗ v, a ⊥ b, ⟨u, v⟩, "
    "∑ᵢ xᵢ² ≥ 0, Aᵀ, n ≡ 1 (mod 4), ⇒ ⇔ ∞ √2 ≈ 1.414, ½ ¼ ¾ ° ± × ÷ ∫₀¹ ∂f/∂x ∇·F",
    "Attenzione ⚠️ ⭐ ✅ ❌ ✔ ✓ ➜ → ← ↑ ↓ ★ ☆ ♥",
    "⚡ ⏳ ☕ ♻ ⚙ 😀 🚀 👍 🔥 📌 🇮🇹 👨‍💻 🤖",
    "™ © ® • … – « » “ ” ‘ ’",
    "```python\nfor i in range(10):\n    print(f\"{i:>3} -> {i**2}\")  # ok ✓\n```",
};

void check_group(const q35::Frontend& frontend, const Vocabulary& vocabulary, std::string name,
                 const std::vector<MaskedScript>& scripts) {
    const std::vector<std::uint32_t> mask = frontend.script_token_mask(scripts);
    const std::size_t domain              = vocabulary.text.size();
    check(mask.size() == (domain + 31) / 32, name + ": mask has the wrong size");
    const Excluded excluded(scripts);
    std::size_t masked = 0, unnecessary = 0;
    for (std::size_t id = 0; id < domain; ++id) {
        if (allowed(mask, id)) { continue; }
        ++masked;
        if (!vocabulary.text[id]) {
            check(false,
                  name + ": a token that writes no text is masked (" + std::to_string(id) + ")");
            continue;
        }
        if (!necessary(vocabulary, mask, excluded, *vocabulary.text[id])) {
            if (++unnecessary <= 5) {
                std::cerr << "  " << name << ": token " << id << " is masked but writes no "
                          << "masked character\n";
            }
        }
    }
    for (std::size_t bit = domain; bit < mask.size() * 32; ++bit) {
        check(!allowed(mask, bit), name + ": a bit above the token domain is set");
    }
    std::size_t states    = 0;
    const auto violations = closure_violations(vocabulary, mask, excluded, &states);
    std::cout << name << ": " << masked << " of " << domain << " tokens masked, " << states
              << " decoder states explored, " << violations << " closure violations, "
              << unnecessary << " masked tokens without a masked character\n";
    check(violations == 0, name + ": allowed tokens write a masked character");
    check(unnecessary == 0, name + ": masked tokens that write no masked character");
    if (domain == 248'077) {
        check(masked == kQwenMaskedCounts.at(name), name + ": " + std::to_string(masked) +
                                                        " masked tokens, recorded " +
                                                        std::to_string(kQwenMaskedCounts.at(name)));
    }
    for (const char* text : kMustStayCanonical) {
        for (const int id : vocabulary.tokenizer->encode(text)) {
            if (!allowed(mask, static_cast<std::size_t>(id))) {
                check(false, name + ": canonical token " + std::to_string(id) + " of '" + text +
                                 "' is masked");
            }
        }
    }
    if (name == "cjk") {
        // Negative control: allowing the bare lead byte E4 (U+4000-U+4FFF) again breaks closure.
        const int lead = vocabulary.byte_token[0xE4];
        check(lead >= 0 && !allowed(mask, static_cast<std::size_t>(lead)),
              "cjk: the one-byte token E4 is not masked");
        if (lead >= 0) {
            std::vector<std::uint32_t> weakened = mask;
            weakened[static_cast<std::size_t>(lead) / 32] |= 1U << (lead % 32);
            std::size_t ignored = 0;
            check(closure_violations(vocabulary, weakened, excluded, &ignored) > 0,
                  "cjk: closure does not see the one-byte token E4 allowed again");
        }
        // Some Chinese text: every canonical token masked.
        for (const int id : vocabulary.tokenizer->encode("人工智能是计算机科学的一个分支")) {
            check(!allowed(mask, static_cast<std::size_t>(id)),
                  "cjk: a canonical token of Chinese text is allowed");
        }
    }
}

} // namespace

int main() {
    const char* directory = std::getenv("NINFER_TEST_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: NINFER_TEST_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::string dir                    = directory;
        const std::string tokenizer_json         = read_file(dir + "/tokenizer.json");
        const std::string tokenizer_config_json  = read_file(dir + "/tokenizer_config.json");
        const std::string generation_config_json = read_file(dir + "/generation_config.json");
        const std::string chat_template =
            read_file(NINFER_SOURCE_DIR "/tools/chat_templates/qwen3_8.jinja");
        Vocabulary vocabulary;
        vocabulary.tokenizer = std::make_shared<const fi::Tokenizer>(
            fi::TokenizerResources{tokenizer_json, tokenizer_config_json, generation_config_json});
        q35::FrontendResources resources{tokenizer_json, tokenizer_config_json, chat_template,
                                         generation_config_json};
        resources.tokenizer = vocabulary.tokenizer;
        resources.public_token_count =
            static_cast<std::uint32_t>(vocabulary.tokenizer->vocab_size());
        q35::FrontendOptions options;
        options.vision_enabled       = false;
        const q35::Frontend frontend = q35::make_frontend(resources, options);

        vocabulary.byte_token.fill(-1);
        vocabulary.text.resize(vocabulary.tokenizer->vocab_size());
        std::size_t specials = 0;
        for (std::size_t id = 0; id < vocabulary.text.size(); ++id) {
            const auto token = static_cast<int>(id);
            if (!vocabulary.tokenizer->is_valid_token(token)) { continue; }
            const auto decoded = vocabulary.tokenizer->decoded_token(token);
            if (decoded.special) {
                ++specials;
                continue;
            }
            vocabulary.text[id] = std::string(decoded.bytes);
            if (decoded.bytes.size() == 1) {
                vocabulary.byte_token[static_cast<unsigned char>(decoded.bytes[0])] = token;
            }
        }
        std::cout << "vocabulary " << vocabulary.text.size() << " tokens, " << specials
                  << " special\n";
        check(specials > 0, "the tokenizer has no special token");
        for (unsigned byte = 0x80; byte <= 0xBF; ++byte) {
            check(vocabulary.byte_token[byte] >= 0, "a one-byte continuation token is missing");
        }
        {
            const std::vector<std::uint32_t> none = frontend.script_token_mask({});
            std::size_t open                      = 0;
            for (std::size_t id = 0; id < vocabulary.text.size(); ++id) {
                open += allowed(none, id) ? 1U : 0U;
            }
            check(open == vocabulary.text.size(), "no group: a token is masked");
        }
        for (const char* name :
             {"cjk", "cyrillic", "armenian", "hebrew", "arabic", "indic", "thai-lao"}) {
            check_group(frontend, vocabulary, name, ninfer::text::parse_masked_scripts(name));
        }
        check_group(frontend, vocabulary, "non-latin",
                    ninfer::text::parse_masked_scripts("non-latin"));
    } catch (const std::exception& error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}
