#include "models/mistral5/frontend/python_json.h"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <system_error>

namespace ninfer::models::mistral5::frontend {
namespace {

// Python raises RecursionError near its default limit; deeper input is refused here.
constexpr std::size_t kMaximumDepth = 512;

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    } else {
        out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
        out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
    }
}

// Length of the well-formed UTF-8 sequence at `pos`, or 0.
std::size_t utf8_sequence(std::string_view text, std::size_t pos) {
    const auto byte          = [&](std::size_t i) { return static_cast<unsigned char>(text[i]); };
    const unsigned char lead = byte(pos);
    std::size_t length       = 0;
    std::uint32_t minimum    = 0;
    std::uint32_t cp         = 0;
    if (lead < 0x80) { return 1; }
    if (lead >= 0xC2 && lead <= 0xDF) {
        length  = 2;
        minimum = 0x80;
        cp      = lead & 0x1FU;
    } else if (lead >= 0xE0 && lead <= 0xEF) {
        length  = 3;
        minimum = 0x800;
        cp      = lead & 0x0FU;
    } else if (lead >= 0xF0 && lead <= 0xF4) {
        length  = 4;
        minimum = 0x10000;
        cp      = lead & 0x07U;
    } else {
        return 0;
    }
    if (pos + length > text.size()) { return 0; }
    for (std::size_t i = 1; i < length; ++i) {
        if ((byte(pos + i) & 0xC0U) != 0x80U) { return 0; }
        cp = (cp << 6U) | (byte(pos + i) & 0x3FU);
    }
    if (cp < minimum || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) { return 0; }
    return length;
}

class Parser {
public:
    explicit Parser(std::string_view text) : text_(text) {}

    std::optional<std::pair<PyJson, std::size_t>> prefix() {
        PyJson value;
        if (!parse_value(value, 0)) { return std::nullopt; }
        return std::pair<PyJson, std::size_t>(std::move(value), pos_);
    }

    std::optional<PyJson> document() {
        skip_whitespace();
        PyJson value;
        if (!parse_value(value, 0)) { return std::nullopt; }
        skip_whitespace();
        if (pos_ != text_.size()) { return std::nullopt; }
        return value;
    }

private:
    void skip_whitespace() {
        while (pos_ < text_.size() && (text_[pos_] == ' ' || text_[pos_] == '\t' ||
                                       text_[pos_] == '\n' || text_[pos_] == '\r')) {
            ++pos_;
        }
    }

    bool literal(std::string_view word) {
        if (text_.substr(pos_, word.size()) != word) { return false; }
        pos_ += word.size();
        return true;
    }

    static bool digit(char c) { return c >= '0' && c <= '9'; }

    bool parse_value(PyJson& out, std::size_t depth) {
        if (pos_ >= text_.size() || depth > kMaximumDepth) { return false; }
        const char c = text_[pos_];
        if (c == '"') {
            out.kind = PyJson::Kind::String;
            return parse_string(out.text);
        }
        if (c == '{') { return parse_object(out, depth); }
        if (c == '[') { return parse_array(out, depth); }
        if (literal("null")) {
            out.kind = PyJson::Kind::Null;
            return true;
        }
        if (literal("true")) {
            out.kind = PyJson::Kind::True;
            return true;
        }
        if (literal("false")) {
            out.kind = PyJson::Kind::False;
            return true;
        }
        if (parse_number(out)) { return true; }
        const auto special = [&](std::string_view word, double value) {
            if (!literal(word)) { return false; }
            out.kind   = PyJson::Kind::Float;
            out.number = value;
            return true;
        };
        return special("NaN", std::nan("")) || special("Infinity", HUGE_VAL) ||
               special("-Infinity", -HUGE_VAL);
    }

    // (-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?
    bool parse_number(PyJson& out) {
        std::size_t p           = pos_;
        const std::size_t begin = p;
        if (p < text_.size() && text_[p] == '-') { ++p; }
        if (p >= text_.size() || !digit(text_[p])) { return false; }
        if (text_[p] == '0') {
            ++p;
        } else {
            while (p < text_.size() && digit(text_[p])) { ++p; }
        }
        bool is_float = false;
        if (p + 1 < text_.size() && text_[p] == '.' && digit(text_[p + 1])) {
            p += 2;
            while (p < text_.size() && digit(text_[p])) { ++p; }
            is_float = true;
        }
        if (p < text_.size() && (text_[p] == 'e' || text_[p] == 'E')) {
            std::size_t q = p + 1;
            if (q < text_.size() && (text_[q] == '+' || text_[q] == '-')) { ++q; }
            if (q < text_.size() && digit(text_[q])) {
                while (q < text_.size() && digit(text_[q])) { ++q; }
                p        = q;
                is_float = true;
            }
        }
        const std::string lexeme(text_.substr(begin, p - begin));
        if (is_float) {
            out.kind   = PyJson::Kind::Float;
            out.number = std::strtod(lexeme.c_str(), nullptr);
        } else {
            out.kind = PyJson::Kind::Integer;
            out.text = lexeme == "-0" ? "0" : lexeme;
        }
        pos_ = p;
        return true;
    }

    bool hex4(std::uint32_t& value) {
        if (pos_ + 4 > text_.size()) { return false; }
        value = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            const char c = text_[pos_ + i];
            value <<= 4U;
            if (c >= '0' && c <= '9') {
                value |= static_cast<std::uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                value |= static_cast<std::uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                value |= static_cast<std::uint32_t>(c - 'A' + 10);
            } else {
                return false;
            }
        }
        pos_ += 4;
        return true;
    }

    bool parse_string(std::string& out) {
        ++pos_; // opening quote
        out.clear();
        while (pos_ < text_.size()) {
            const auto c = static_cast<unsigned char>(text_[pos_]);
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (c < 0x20) { return false; }
            if (c != '\\') {
                const std::size_t length = utf8_sequence(text_, pos_);
                if (length == 0) { return false; }
                out.append(text_.substr(pos_, length));
                pos_ += length;
                continue;
            }
            if (++pos_ >= text_.size()) { return false; }
            const char escape = text_[pos_++];
            switch (escape) {
            case '"':
                out.push_back('"');
                break;
            case '\\':
                out.push_back('\\');
                break;
            case '/':
                out.push_back('/');
                break;
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u': {
                std::uint32_t cp = 0;
                if (!hex4(cp)) { return false; }
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    std::uint32_t low = 0;
                    if (text_.substr(pos_, 2) != "\\u") { return false; }
                    pos_ += 2;
                    if (!hex4(low) || low < 0xDC00 || low > 0xDFFF) { return false; }
                    cp = 0x10000 + ((cp - 0xD800) << 10U) + (low - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    return false;
                }
                append_utf8(out, cp);
                break;
            }
            default:
                return false;
            }
        }
        return false;
    }

    bool parse_array(PyJson& out, std::size_t depth) {
        ++pos_;
        out.kind = PyJson::Kind::Array;
        skip_whitespace();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            ++pos_;
            return true;
        }
        while (true) {
            PyJson item;
            skip_whitespace();
            if (!parse_value(item, depth + 1)) { return false; }
            out.items.push_back(std::move(item));
            skip_whitespace();
            if (pos_ >= text_.size()) { return false; }
            if (text_[pos_] == ']') {
                ++pos_;
                return true;
            }
            if (text_[pos_++] != ',') { return false; }
        }
    }

    bool parse_object(PyJson& out, std::size_t depth) {
        ++pos_;
        out.kind = PyJson::Kind::Object;
        skip_whitespace();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            ++pos_;
            return true;
        }
        while (true) {
            skip_whitespace();
            if (pos_ >= text_.size() || text_[pos_] != '"') { return false; }
            std::string key;
            if (!parse_string(key)) { return false; }
            skip_whitespace();
            if (pos_ >= text_.size() || text_[pos_++] != ':') { return false; }
            skip_whitespace();
            PyJson value;
            if (!parse_value(value, depth + 1)) { return false; }
            out.set(std::move(key), std::move(value));
            skip_whitespace();
            if (pos_ >= text_.size()) { return false; }
            if (text_[pos_] == '}') {
                ++pos_;
                return true;
            }
            if (text_[pos_++] != ',') { return false; }
        }
    }

    std::string_view text_;
    std::size_t pos_ = 0;
};

void dump_string(std::string& out, std::string_view text) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (const char ch : text) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                out += "\\u00";
                out.push_back(kHex[c >> 4U]);
                out.push_back(kHex[c & 0xFU]);
            } else {
                out.push_back(ch);
            }
        }
    }
    out.push_back('"');
}

void dump(std::string& out, const PyJson& value) {
    switch (value.kind) {
    case PyJson::Kind::Null:
        out += "null";
        return;
    case PyJson::Kind::True:
        out += "true";
        return;
    case PyJson::Kind::False:
        out += "false";
        return;
    case PyJson::Kind::Integer:
        out += value.text;
        return;
    case PyJson::Kind::Float:
        if (std::isnan(value.number)) {
            out += "NaN";
        } else if (std::isinf(value.number)) {
            out += value.number > 0 ? "Infinity" : "-Infinity";
        } else {
            out += python_float_repr(value.number);
        }
        return;
    case PyJson::Kind::String:
        dump_string(out, value.text);
        return;
    case PyJson::Kind::Array:
        out.push_back('[');
        for (std::size_t i = 0; i < value.items.size(); ++i) {
            if (i != 0) { out += ", "; }
            dump(out, value.items[i]);
        }
        out.push_back(']');
        return;
    case PyJson::Kind::Object:
        out.push_back('{');
        for (std::size_t i = 0; i < value.members.size(); ++i) {
            if (i != 0) { out += ", "; }
            dump_string(out, value.members[i].first);
            out += ": ";
            dump(out, value.members[i].second);
        }
        out.push_back('}');
        return;
    }
}

} // namespace

void PyJson::set(std::string key, PyJson value) {
    for (auto& member : members) {
        if (member.first == key) {
            member.second = std::move(value);
            return;
        }
    }
    members.emplace_back(std::move(key), std::move(value));
}

const PyJson* PyJson::find(std::string_view key) const noexcept {
    for (const auto& member : members) {
        if (member.first == key) { return &member.second; }
    }
    return nullptr;
}

std::optional<PyJson> python_json_loads(std::string_view text) { return Parser(text).document(); }

std::optional<std::pair<PyJson, std::size_t>> python_json_raw_decode(std::string_view text) {
    return Parser(text).prefix();
}

std::string python_json_dumps(const PyJson& value) {
    std::string out;
    dump(out, value);
    return out;
}

std::string python_float_repr(double value) {
    // The shortest round-trip digits, then Python's layout: positional when the decimal point
    // falls within [-4, 16) of the first digit, else d.ddde+XX.
    char buffer[64];
    const auto result =
        std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::scientific);
    if (result.ec != std::errc{}) { throw std::logic_error("float formatting failed"); }
    const std::string_view sci(buffer, static_cast<std::size_t>(result.ptr - buffer));
    const std::size_t e_pos   = sci.find('e');
    std::string_view mantissa = sci.substr(0, e_pos);
    std::string sign;
    if (!mantissa.empty() && mantissa.front() == '-') {
        sign = "-";
        mantissa.remove_prefix(1);
    }
    std::string digits;
    for (const char c : mantissa) {
        if (c != '.') { digits.push_back(c); }
    }
    int exponent = 0;
    (void)std::from_chars(sci.data() + e_pos + 1 + (sci[e_pos + 1] == '+' ? 1 : 0),
                          sci.data() + sci.size(), exponent);
    const int decpt = exponent + 1;
    const auto n    = static_cast<int>(digits.size());
    std::string out = sign;
    if (decpt <= -4 || decpt > 16) {
        out.push_back(digits[0]);
        if (n > 1) {
            out.push_back('.');
            out.append(digits, 1);
        }
        const int e = decpt - 1;
        out.push_back('e');
        out.push_back(e < 0 ? '-' : '+');
        const std::string magnitude = std::to_string(e < 0 ? -e : e);
        if (magnitude.size() < 2) { out.push_back('0'); }
        out += magnitude;
    } else if (decpt <= 0) {
        out += "0.";
        out.append(static_cast<std::size_t>(-decpt), '0');
        out += digits;
    } else if (decpt >= n) {
        out += digits;
        out.append(static_cast<std::size_t>(decpt - n), '0');
        out += ".0";
    } else {
        out.append(digits, 0, static_cast<std::size_t>(decpt));
        out.push_back('.');
        out.append(digits, static_cast<std::size_t>(decpt));
    }
    return out;
}

} // namespace ninfer::models::mistral5::frontend
