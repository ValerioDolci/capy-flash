#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::glimmer::frontend {

// A JSON value as Python's json.loads builds it, kept in the form json.dumps writes it back:
// integers exact (any size), floats as the IEEE double of their spelling, objects in first-key
// order with the last value of a repeated key. vLLM's Muse tool parser decodes every tool-call
// parameter with json.loads (the text itself when that raises) and writes the arguments with
// json.dumps(..., ensure_ascii=False); the output parser reproduces those bytes.
struct PyJson {
    enum class Kind : unsigned char { Null, True, False, Integer, Float, String, Array, Object };

    Kind kind = Kind::Null;
    // Integer: canonical decimal; Float: the value; String: UTF-8 text.
    std::string text;
    double number = 0.0;
    std::vector<PyJson> items;
    std::vector<std::pair<std::string, PyJson>> members;

    static PyJson string(std::string value) {
        PyJson out;
        out.kind = Kind::String;
        out.text = std::move(value);
        return out;
    }

    static PyJson object() {
        PyJson out;
        out.kind = Kind::Object;
        return out;
    }

    // Replaces the value of `key` in place, or appends it.
    void set(std::string key, PyJson value);
    [[nodiscard]] const PyJson* find(std::string_view key) const noexcept;
};

// json.loads(text) with the standard library's defaults (NaN, Infinity and -Infinity accepted,
// control characters inside strings rejected); nullopt where json.loads raises. A string escape
// that leaves a lone surrogate is refused too: it has no UTF-8 form.
[[nodiscard]] std::optional<PyJson> python_json_loads(std::string_view text);

// json.dumps(value, ensure_ascii=False): ", " and ": " separators, floats as Python's repr.
[[nodiscard]] std::string python_json_dumps(const PyJson& value);

// repr(float(value)).
[[nodiscard]] std::string python_float_repr(double value);

} // namespace ninfer::models::glimmer::frontend
