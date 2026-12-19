"""Reference ids, renderings and parsed outputs for the Muse Glimmer frontend.

Runs the Hugging Face tokenizer and chat template of a Muse Glimmer checkpoint directory and vLLM's
MuseGlimmerToolParser on a fixed set of inputs, and writes the expected results as one JSON file.
The C++ frontend tests (tests/models/glimmer/) read that file and require identical results.

- texts: ids of `tokenizer.encode(text, add_special_tokens=False)`; with add_special_tokens=True
  the TemplateProcessing post-processor only prepends <|begin_of_text|> (checked).
- conversations: `apply_chat_template(..., add_generation_prompt=True, tokenize=False)` with
  `strftime_now` fixed at --timestamp, and the ids of the rendering encoded without added special
  tokens (the template writes the bos itself), which must equal `tokenize=True`. `effort` names
  the typed reasoning effort the C++ test passes; the other kwargs go through
  chat_template_kwargs. `rejections` hold the template's own error for an effort it refuses.
- outputs: generated turns (what follows the prompt's "<|start|>assistant"), their ids, and what
  the parser makes of the text vLLM would hold (the ids without a final stop token): the
  segmented messages, the channels and the tool calls (`extract_tool_calls`), and the deltas of
  `extract_tool_calls_streaming` fed 1 and 7 tokens at a time.
- random (--random-out): --random-count seeded random strings and their ids, kept out of the
  repository (NINFER_TEST_GLIMMER_TOKENIZER_RANDOM).

The parser is the vLLM source tree's vllm/tool_parsers/muse_tool_parser.py and
muse_glimmer_tool_parser.py (--vllm-ref), loaded with stand-ins for the serving-side modules it
imports: their protocol objects only carry fields, and MuseGlimmerToolParser never consults
parameter schemas, so `convert_value(raw, None, decode)` is `decode(raw)`.

Usage: python -I frontend_fixtures.py <checkpoint dir> <fixture.json> [--random-out R.json]
       [--vllm-ref DIR] [--timestamp EPOCH]
"""

from __future__ import annotations

import argparse
import datetime as datetime_module
import importlib.util
import json
import logging
import random
import sys
import types
from pathlib import Path

DEFAULT_TIMESTAMP = 1797681600  # 2026-12-19 12:00 UTC: the same date in every time zone within 11 h

LONG_PARAGRAPH = (
    "Il motore legge il prompt, lo divide in token e lo passa al modello; the model answers in "
    "English when asked, e poi torna all'italiano. Numbers like 1234567 and 3.14159 split in "
    "groups of three, CamelCaseIdentifiers and snake_case_names split differently.\n\n"
)

TEXTS: list[tuple[str, str]] = [
    ("empty", ""),
    (
        "italian",
        "Perché l'università è così? Città, caffè, più — però «virgolette» e l’apostrofo "
        "tipografico. È già l'ora: perciò andiamo!",
    ),
    (
        "english",
        "Hello, world! It's a beautiful day; we're testing the tokenizer's behaviour "
        "(don't stop). I'LL SHOUT, YOU'D WHISPER, they've gone.",
    ),
    (
        "cpp",
        "#include <vector>\n\nint main() {\n    std::vector<int> v{1, 2, 3};\n"
        "\tfor (auto& x : v) { x *= 2; }  // double\n    return v[0] != 2;\n}\n",
    ),
    (
        "python",
        'def f(xs: list[int]) -> int:\n    """Sum."""\n    return sum(x ** 2 for x in '
        'xs if x % 2 == 0)\n\n\nif __name__ == "__main__":\n    print(f([1, 2, 3]))\n',
    ),
    (
        "json",
        '{"name":"get_weather","args":{"city":"Roma","days":[1,2,3],"ok":true,'
        '"nested":{"a":null,"b":-1.5e-3}}}\n[ {"k": "v"} ]',
    ),
    ("whitespace", "a  b   c\n\n\nd \n \t\te\r\n\r\nf   g\t\t\n    \n\n   "),
    ("only_newlines", "\n\n\n"),
    ("only_spaces", "     "),
    ("emoji_cjk", "👍🏽 👨‍👩‍👧 Привет мир 你好，世界！ こんにちは 한국어 é Ω ﬁ Straße ΣΑΣ"),
    (
        "special_in_text",
        "ciao <|eot|>x<|eom|><|start|>assistant to=user<|message|> <|unused|> "
        "<|begin_of_text|>fine <|reserved_special_token_77|><|eot|",
    ),
    (
        "atem",
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
        '<atem:parameter name="city">Roma</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',
    ),
    ("numbers", "1234567 3.14159 1,000,000 ٣٤٥ ⅫⅩ 2026-11-20 0x1F 1e-7"),
    ("odd_whitespace", "\u0085x y z　w\x1cq​p   end"),
    ("contractions", "'s 'S 'll 'LL 'Re it'sok 'Ve 'm 'D won't ſ 'ſ"),
    ("marks", "́abc ́̂ x́y ÁB"),
    ("urls_paths", "https://example.com/a/b?c=d&e=f /usr/local/bin//\nC:\\Users\\x\\file.txt"),
    ("mixed_case", "CamelCaseWord HTTPServer iPhone XMLHttpRequest ǅungla ǈ"),
    ("long", LONG_PARAGRAPH * 24),
]

GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer", "minimum": 1},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

SEARCH = {
    "type": "function",
    "function": {
        "name": "search_docs",
        "description": "Search the documentation. Returns «snippets».",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "filters": {"type": "object", "properties": {"lang": {"type": "string"}}},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}

NOW = {"type": "function", "function": {"name": "now"}}

TOOL_SEARCH = {
    "type": "function",
    "function": {
        "name": "tool_search",
        "description": "Load the full schema of deferred tools.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
}

DEFERRED_FETCH = {
    "type": "function",
    "function": {
        "name": "fetch_url",
        "description": "Fetch a web page.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}},
        "defer_loading": True,
    },
}

NAMESPACE_DEFERRED = {
    "type": "namespace",
    "name": "github",
    "description": "GitHub repositories.",
    "defer_loading": True,
    "tools": [
        {"name": "list_issues", "description": "List issues.", "parameters": {"type": "object", "properties": {}}},
        {
            "name": "get_file",
            "description": "Read one file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            "defer_loading": False,
        },
        {"name": "create_pr", "description": "Open a pull request.", "defer_loading": True},
    ],
}

NAMESPACE_EAGER = {
    "type": "namespace",
    "name": "calendar",
    "tools": [
        {"name": "get", "description": "Get events.", "parameters": {"type": "object", "properties": {}}},
        {"name": "add", "description": "Add an event.", "defer_loading": True},
    ],
}

# A second namespace with the same name, and one that differs only in case: the template's
# recipient list keeps one "calendar.*" (unique(case_sensitive=true)) and a separate "Calendar.*".
NAMESPACE_TWIN = {
    "type": "namespace",
    "name": "calendar",
    "description": "Second calendar.",
    "tools": [{"name": "remove", "description": "Remove an event."}],
}

NAMESPACE_CASE = {
    "type": "namespace",
    "name": "Calendar",
    "tools": [{"name": "list", "description": "List calendars."}],
}


def call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


SYSTEM_USER = [
    {"role": "system", "content": "Sei un assistente conciso. Rispondi in italiano."},
    {"role": "user", "content": "Qual è la capitale della Francia?"},
]

CONVERSATIONS: list[dict] = [
    # current_date from strftime_now; the default effort (xhigh).
    {"name": "user_only", "messages": [{"role": "user", "content": "Ciao, come stai?"}]},
    {"name": "effort_low", "messages": SYSTEM_USER, "effort": "low"},
    {"name": "effort_medium", "messages": SYSTEM_USER, "effort": "medium"},
    {"name": "effort_high", "messages": SYSTEM_USER, "effort": "high"},
    {"name": "effort_xhigh", "messages": SYSTEM_USER, "effort": "xhigh", "kwargs": {"current_date": "2026-12-01"}},
    {
        "name": "tools_full_turn",
        "tools": [GET_WEATHER, SEARCH, NOW],
        "kwargs": {"current_date": "2026-12-01"},
        "messages": [
            {"role": "system", "content": "Use tools when useful."},
            {"role": "user", "content": "Che tempo fa a Roma?"},
            {
                "role": "assistant",
                "reasoning_content": "I should call get_weather for Roma.",
                "content": "",
                "tool_calls": [call("call_1", "get_weather", {"city": "Roma", "days": 2})],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 18, "sky": "sereno"}'},
            {
                "role": "assistant",
                "reasoning_content": "18 gradi, sereno.",
                "content": "A Roma ci sono 18 °C e cielo sereno.",
            },
            {"role": "user", "content": "E a Milano?"},
        ],
    },
    {
        "name": "tools_consecutive_calls",
        "tools": [GET_WEATHER, SEARCH],
        "effort": "medium",
        "kwargs": {"current_date": "2026-12-01"},
        "messages": [
            {"role": "user", "content": "Weather in Oslo and docs about 'tokenizer'?"},
            {
                "role": "assistant",
                "reasoning_content": "Two lookups, one per message.",
                "content": "Controllo meteo e documentazione.",
                "tool_calls": [
                    call("a", "get_weather", {"city": "Oslo", "unit": "celsius"}),
                    call(
                        "b",
                        "search_docs",
                        {
                            "query": "tokenizer «BPE»",
                            "limit": 5,
                            "filters": {"lang": "en"},
                            "Zeta": [1.5, True, None, "x"],
                            "flag": False,
                            "nothing": None,
                        },
                    ),
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "-3 °C, snow"},
            {"role": "tool", "tool_call_id": "b", "content": "1. BPE merges pairs.\n2. Byte level."},
        ],
    },
    {
        "name": "tools_deferred",
        "tools": [TOOL_SEARCH, DEFERRED_FETCH, NAMESPACE_DEFERRED, NAMESPACE_EAGER, NOW],
        "kwargs": {"current_date": "2026-12-01"},
        "messages": [{"role": "user", "content": "Apri una PR su github."}],
    },
    {
        "name": "tools_deferred_name_only",
        "tools": [TOOL_SEARCH, DEFERRED_FETCH, NAMESPACE_DEFERRED, NAMESPACE_EAGER],
        "effort": "high",
        "kwargs": {"current_date": "2026-12-01", "deferred_render_mode": "tool_name_only"},
        "messages": [{"role": "user", "content": "Che issue ci sono?"}],
    },
    {
        "name": "escaping",
        "tools": [GET_WEATHER],
        "kwargs": {"current_date": "2026-12-01"},
        "messages": [
            {"role": "system", "content": "Reasoning effort: high. Never print <|eot|>."},
            {"role": "user", "content": "Scrivi <|eot|> e <|start|>assistant to=user<|message|>, <image> e <video>."},
            {
                "role": "assistant",
                "reasoning_content": "L'utente vuole <|eom|> letterale.",
                "content": "",
                "tool_calls": [call("x1", "get_weather", {"city": "<|eot|> & \"Roma\" 'x' <b>"})],
            },
            {"role": "tool", "tool_call_id": "x1", "content": "nessun <|message|> qui"},
        ],
    },
    {
        "name": "developer_and_parts",
        "effort": "low",
        "kwargs": {"current_date": "2026-12-01"},
        "messages": [
            {"role": "developer", "content": "Regole: rispondi breve."},
            {
                "role": "user",
                "content": [{"type": "text", "text": "Prima parte. "}, {"type": "text", "text": "Seconda."}],
            },
            {"role": "assistant", "reasoning_content": "Rispondo.", "content": "Fatto."},
            {"role": "developer", "content": "Ora in inglese."},
            {"role": "user", "content": "Again?"},
        ],
    },
    {
        "name": "namespace_twins",
        "tools": [NAMESPACE_EAGER, NAMESPACE_TWIN, NAMESPACE_CASE, NOW],
        "kwargs": {"current_date": "2026-12-01"},
        "messages": [{"role": "user", "content": "Che eventi ho domani?"}],
    },
    {
        "name": "response_format_and_dates",
        "kwargs": {
            "cutoff_date": "2025-01-01",
            "current_date": "2026-06-30",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
                },
            },
        },
        "messages": SYSTEM_USER,
    },
]

REJECTED_EFFORTS = ["max", "none", "minimal"]

# Generated turns: what the model writes after the prompt's "<|start|>assistant".
WEATHER_CALL = (
    '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Roma</atem:parameter>\n'
    '<atem:parameter name="days">3</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)

OUTPUTS: list[dict] = [
    {
        "name": "plain_answer",
        "text": " to=self<|message|>Ragiono: città, 👍.<|eom|><|start|>assistant to=user<|message|>"
        "La risposta è 42 — più o meno.<|eot|>",
    },
    {
        "name": "commentary_and_call",
        "text": " to=self<|message|>Serve il meteo.<|eom|><|start|>assistant to=commentary<|message|>"
        "Controllo il meteo.<|eom|><|start|>assistant to=get_weather<|message|>" + WEATHER_CALL + "<|eot|>",
    },
    {
        "name": "consecutive_calls",
        "text": " to=self<|message|>Due chiamate, una per messaggio.<|eom|>"
        "<|start|>assistant to=get_weather<|message|>" + WEATHER_CALL + "<|eom|>"
        "<|start|>assistant to=search_docs<|message|><atem:function_calls>\n"
        '<atem:invoke name="search_docs">\n'
        '<atem:parameter name="query">tokenizer "BPE"\nsu più righe\n</atem:parameter>\n'
        '<atem:parameter name="limit">5</atem:parameter>\n'
        '<atem:parameter name="filters">{"lang": "en", "years": [2025, 2026]}</atem:parameter>\n'
        '<atem:parameter name="exact">true</atem:parameter>\n'
        '<atem:parameter name="cursor">null</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>",
    },
    {
        "name": "invoke_inside_self_and_user",
        "text": " to=self<|message|>Esempio, non una chiamata: " + WEATHER_CALL + "<|eom|>"
        "<|start|>assistant to=user<|message|>Si scrive così: " + WEATHER_CALL + " e basta.<|eot|>",
    },
    {
        "name": "truncated_mid_invoke",
        "finish": "length",
        "text": " to=self<|message|>Chiamo.<|eom|><|start|>assistant to=get_weather<|message|>"
        '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Ro',
    },
    {
        "name": "reasoning_without_eom",
        "text": " to=self<|message|>Il blocco di ragionamento non si chiude"
        "<|start|>assistant to=get_weather<|message|>" + WEATHER_CALL + "<|eot|>",
    },
    {
        "name": "normalized_names",
        "tools": ["get_weather", "calendar.get"],
        "text": " to=self<|message|>Nomi decorati.<|eom|>"
        '<|start|>assistant to=get_weather.get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather.get_weather">\n'
        '<atem:parameter name="city">Pisa</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eom|>'
        '<|start|>assistant to=get_weather.fetch<|message|><atem:function_calls>\n<atem:invoke name="get_weather.fetch">\n'
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        '<|start|>assistant to=calendar.add<|message|><atem:function_calls>\n<atem:invoke name="calendar.add">\n'
        '<atem:parameter name="title">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>',
    },
    {
        "name": "parameter_values",
        "text": " to=self<|message|>Valori.<|eom|><|start|>assistant to=probe<|message|>"
        '<atem:function_calls>\n<atem:invoke name="probe">\n'
        '<atem:parameter name="float">1.0</atem:parameter>\n'
        '<atem:parameter name="exp">1e5</atem:parameter>\n'
        '<atem:parameter name="small">2.5e-7</atem:parameter>\n'
        '<atem:parameter name="spaced"> 7 </atem:parameter>\n'
        '<atem:parameter name="broken">[1, 2</atem:parameter>\n'
        '<atem:parameter name="quoted">"citato"</atem:parameter>\n'
        '<atem:parameter name="big">123456789012345678901234567890</atem:parameter>\n'
        '<atem:parameter name="nan">NaN</atem:parameter>\n'
        '<atem:parameter name="dup">first</atem:parameter>\n'
        '<atem:parameter name="empty"></atem:parameter>\n'
        '<atem:parameter name="dup">second</atem:parameter>\n'
        '<atem:parameter name="unicode">"caff\\u00e8" e più</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eot|>",
    },
    {"name": "bare_message", "text": "<|message|>Senza destinatario.<|eot|>"},
    {"name": "unframed", "text": "Nessun header: solo testo e " + WEATHER_CALL},
    {
        "name": "held_tails",
        "text": " to=self<|message|>Pensiero con a < b e un finale <<|eom|>"
        "<|start|>assistant to=user<|message|>Vale x <| y e anche to=fine to=<|eot|>",
    },
    {
        "name": "end_of_text_stop",
        "text": " to=self<|message|>Ok, fatto.<|eom|><|start|>assistant to=user<|message|>Ciao!<|end_of_text|>",
    },
    {
        "name": "truncated_reasoning",
        "finish": "length",
        "text": " to=self<|message|>Ragionamento lungo che viene tagliato a metà paro",
    },
]


def chat_ids(result) -> list[int]:
    if hasattr(result, "keys"):
        result = result["input_ids"]
    if result and isinstance(result[0], list):
        assert len(result) == 1
        result = result[0]
    return [int(token) for token in result]


def random_text(rng: random.Random) -> str:
    def cp_range(lo: int, hi: int) -> str:
        return chr(rng.randint(lo, hi))

    def any_cp() -> str:
        while True:
            c = rng.randint(0x20, 0x10FFFF)
            if not 0xD800 <= c <= 0xDFFF:
                return chr(c)

    ranges = [
        (0x00C0, 0x024F),  # Latin-1 letters, Latin Extended-A/B
        (0x0250, 0x02FF),  # IPA, modifier letters
        (0x0300, 0x036F),  # combining diacritics
        (0x0370, 0x03FF),  # Greek
        (0x0400, 0x04FF),  # Cyrillic
        (0x0590, 0x05FF),  # Hebrew
        (0x0600, 0x06FF),  # Arabic (with Arabic-Indic digits)
        (0x0900, 0x097F),  # Devanagari
        (0x0E00, 0x0E7F),  # Thai
        (0x10A0, 0x10FF),  # Georgian
        (0x1E00, 0x1EFF),  # Latin Extended Additional
        (0x2000, 0x206F),  # general punctuation, spaces
        (0x2070, 0x209F),  # superscripts, subscripts
        (0x2150, 0x218F),  # number forms (roman numerals)
        (0x2460, 0x24FF),  # enclosed alphanumerics
        (0x2200, 0x22FF),  # mathematical operators
        (0x3040, 0x30FF),  # Hiragana, Katakana
        (0x4E00, 0x9FFF),  # CJK
        (0xAC00, 0xD7A3),  # Hangul syllables
        (0xFF00, 0xFFEF),  # fullwidth forms
        (0x1D400, 0x1D7FF),  # mathematical alphanumerics
        (0x1F300, 0x1FAFF),  # emoji
    ]
    code = [
        "def ",
        "return ",
        "    ",
        "\t",
        "{",
        "}",
        "();",
        "std::vector<int>",
        "#include <",
        "x->y",
        "a == b",
        "/* */",
        "// ",
        "::",
        "=>",
        "\\n",
        "${HOME}",
        "0x7f",
    ]
    specials = [
        "<|eot|>",
        "<|eom|>",
        "<|start|>",
        "<|message|>",
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|reserved_special_token_3|>",
        "<|eo",
        "|>",
        "<|",
        " to=user",
        "<atem:invoke",
        "</atem:parameter>",
    ]
    pieces = []
    for _ in range(rng.randint(1, 24)):
        kind = rng.random()
        if kind < 0.20:
            word = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(1, 10)))
            if rng.random() < 0.3:
                word = word.capitalize() if rng.random() < 0.5 else word.upper()
            pieces.append(word)
        elif kind < 0.30:
            pieces.append("".join(rng.choice("0123456789") for _ in range(rng.randint(1, 14))))
        elif kind < 0.42:
            ws = [" ", "  ", "\n", "\r\n", "\t", " ", "　", " ", "\u0085", "\x0b", "\x0c", "\r", "\n\n"]
            pieces.append("".join(rng.choice(ws) for _ in range(rng.randint(1, 4))))
        elif kind < 0.52:
            punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~«»—…“”‘’·¿¡"
            pieces.append("".join(rng.choice(punct) for _ in range(rng.randint(1, 4))))
        elif kind < 0.60:
            pieces.append(rng.choice(code))
        elif kind < 0.82:
            lo, hi = rng.choice(ranges)
            pieces.append("".join(cp_range(lo, hi) for _ in range(rng.randint(1, 6))))
        elif kind < 0.92:
            pieces.append(rng.choice(specials))
        elif kind < 0.96:
            pieces.append(rng.choice(["'s", "'LL", "'re", "‍", "️", "👨‍👩‍👧"]))
        else:
            pieces.append("".join(any_cp() for _ in range(rng.randint(1, 3))))
    return "".join(pieces)


def load_glimmer_parser(vllm_ref: Path):
    """MuseGlimmerToolParser from the vLLM source tree, with stand-ins for its serving imports."""

    def module(name: str, **attributes) -> types.ModuleType:
        mod = sys.modules.get(name) or types.ModuleType(name)
        mod.__path__ = []  # a package, so that submodules resolve through sys.modules
        for key, value in attributes.items():
            setattr(mod, key, value)
        sys.modules[name] = mod
        return mod

    class Fields:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

        def model_dump(self, exclude_none: bool = False) -> dict:
            return {k: v for k, v in self.__dict__.items() if not (exclude_none and v is None)}

    class DeltaMessage(Fields):
        def __init__(self, **kwargs):
            super().__init__(content=None, reasoning=None, tool_calls=[], **kwargs)

    class ToolParser:
        def __init__(self, tokenizer, tools=None):
            self.model_tokenizer = tokenizer
            self.tools = tools

        def adjust_request(self, request):
            return request

    def convert_value(raw, allowed, decode):
        if allowed is not None:
            raise AssertionError("MuseGlimmerToolParser passed parameter types")
        return decode(raw)

    class ParameterTypesCache:
        def for_tools(self, tools):
            raise AssertionError("MuseGlimmerToolParser walked parameter schemas")

    counter = iter(range(1, 1 << 30))
    for name in [
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.generate",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.entrypoints.openai.responses",
        "vllm.renderers",
        "vllm.tool_parsers",
        "openai",
        "openai.types",
    ]:
        module(name)
    module(
        "vllm.entrypoints.generate.base.protocol",
        DeltaFunctionCall=Fields,
        DeltaMessage=DeltaMessage,
        DeltaToolCall=Fields,
        ExtractedToolCallInformation=Fields,
        FunctionCall=Fields,
        ToolCall=Fields,
    )
    module("vllm.entrypoints.generate.base")
    module(
        "vllm.entrypoints.openai.chat_completion.protocol",
        ChatCompletionNamedToolChoiceParam=type("Named", (), {}),
        ChatCompletionRequest=Fields,
    )
    module("vllm.entrypoints.openai.responses.protocol", ResponsesRequest=Fields)
    module("vllm.logger", init_logger=lambda name: logging.getLogger("muse"))
    module("vllm.renderers.chat_utils", make_tool_call_id=lambda: f"call_{next(counter)}")
    module("vllm.tool_parsers.abstract_tool_parser", Tool=object, ToolParser=ToolParser)
    module(
        "vllm.tool_parsers.schema_types",
        ParameterTypes=tuple,
        ParameterTypesCache=ParameterTypesCache,
        convert_value=convert_value,
    )
    module(
        "openai.types.responses", ToolChoiceCustom=type("Custom", (), {}), ToolChoiceFunction=type("Function", (), {})
    )
    logging.getLogger("muse").setLevel(logging.ERROR)

    def load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    base = load("vllm.tool_parsers.muse_tool_parser", vllm_ref / "vllm/tool_parsers/muse_tool_parser.py")
    glimmer = load(
        "vllm.tool_parsers.muse_glimmer_tool_parser", vllm_ref / "vllm/tool_parsers/muse_glimmer_tool_parser.py"
    )
    return base, glimmer.MuseGlimmerToolParser


def byte_decoder() -> dict[str, int]:
    """The inverse of the GPT-2 byte-to-unicode alphabet of a ByteLevel vocabulary."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def complete_utf8(data: bytes) -> str:
    """The longest prefix of `data` that is complete UTF-8, decoded."""
    for cut in range(len(data), max(-1, len(data) - 4), -1):
        try:
            return data[:cut].decode("utf-8")
        except UnicodeDecodeError:
            continue
    raise ValueError("invalid UTF-8 inside a generated turn")


def call_json(tool_call) -> dict:
    return {"name": tool_call.function.name, "arguments": tool_call.function.arguments}


def output_case(tokenizer, base, parser_class, case: dict) -> dict:
    ids = tokenizer.encode(case["text"], add_special_tokens=False)
    stop = bool(ids) and ids[-1] in (200001, 200008)
    held = ids[:-1] if stop else ids
    if any(token in (200001, 200008) for token in held):
        raise SystemExit(f"{case['name']}: a stop token before the end of the turn")
    decoder = byte_decoder()
    added = {t.content for t in tokenizer.backend_tokenizer.get_added_tokens_decoder().values()}
    pieces = []
    for token in tokenizer.convert_ids_to_tokens(held):
        pieces.append(token.encode("utf-8") if token in added else bytes(decoder[c] for c in token))
    text = b"".join(pieces).decode("utf-8")
    if text != tokenizer.decode(held, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        raise SystemExit(f"{case['name']}: byte-level decode differs from tokenizer.decode")
    registered = case.get("tools", ["get_weather", "search_docs"])
    request = types.SimpleNamespace(
        tools=[types.SimpleNamespace(function=types.SimpleNamespace(name=name)) for name in registered],
        tool_choice="auto",
    )
    parser = parser_class(tokenizer, None)
    extracted = parser.extract_tool_calls(text, request)
    content, reasoning, content_open, reasoning_open = parser_class._visible_channels(text)
    entry = {
        "name": case["name"],
        "text": case["text"],
        "ids": ids,
        "stop": stop,
        "finish": case.get("finish", "stop"),
        "tools": registered,
        "held_text": text,
        "messages": [
            {"recipient": rcpt, "body": body, "closed": closed} for rcpt, body, closed in base._iter_messages(text)
        ],
        "reasoning": reasoning,
        "visible_content": content,
        "content_open": content_open,
        "reasoning_open": reasoning_open,
        "content": extracted.content,
        "tools_called": extracted.tools_called,
        "tool_calls": [call_json(c) for c in extracted.tool_calls],
        "streaming": {},
    }
    for chunk in (1, 7):
        parser = parser_class(tokenizer, None)
        previous = ""
        steps = []
        data = b""
        for begin in range(0, len(held), chunk):
            end = min(len(held), begin + chunk)
            data = b"".join(pieces[:end])
            current = complete_utf8(data)
            delta = parser.extract_tool_calls_streaming(
                previous, current, current[len(previous) :], held[:begin], held[:end], held[begin:end], request
            )
            step = {"tokens": end, "content": "", "reasoning": "", "tool_calls": []}
            if delta is not None:
                step["content"] = delta.content or ""
                step["reasoning"] = delta.reasoning or ""
                for tool in delta.tool_calls or []:
                    step["tool_calls"].append(
                        {"index": tool.index, "name": tool.function["name"], "arguments": tool.function["arguments"]}
                    )
            steps.append(step)
            previous = current
        entry["streaming"][str(chunk)] = steps
    return entry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("output")
    parser.add_argument("--random-out")
    parser.add_argument("--random-count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--vllm-ref", default="/home/feyd/capy-flash/dev/gl/vllm-ref")
    parser.add_argument("--timestamp", type=int, default=DEFAULT_TIMESTAMP)
    args = parser.parse_args()

    import jinja2
    import tokenizers
    import transformers
    import transformers.utils.chat_template_utils as chat_template_utils
    from transformers import AutoTokenizer

    fixed = datetime_module.datetime.fromtimestamp(args.timestamp)

    class FixedDatetime(datetime_module.datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed

    chat_template_utils.datetime = FixedDatetime

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    bos = tokenizer.bos_token_id

    texts = []
    for name, text in TEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.encode(text, add_special_tokens=True) != [bos] + ids:
            raise SystemExit(f"{name}: add_special_tokens does more than prepend the bos")
        decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        texts.append({"name": name, "text": text, "ids": ids, "decode_roundtrip": decoded == text})

    conversations = []
    for case in CONVERSATIONS:
        kwargs = dict(case.get("kwargs", {}))
        if "effort" in case:
            kwargs["reasoning_effort"] = case["effort"]
        tools = case.get("tools")
        rendered = tokenizer.apply_chat_template(
            case["messages"], tools=tools, add_generation_prompt=True, tokenize=False, **kwargs
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if (
            chat_ids(
                tokenizer.apply_chat_template(
                    case["messages"], tools=tools, add_generation_prompt=True, tokenize=True, **kwargs
                )
            )
            != ids
        ):
            raise SystemExit(f"{case['name']}: tokenize=True differs from encoding the rendering")
        if ids[0] != bos or ids[1] == bos:
            raise SystemExit(f"{case['name']}: the rendering does not start with exactly one bos")
        entry = {"name": case["name"], "messages": case["messages"]}
        if tools:
            entry["tools"] = tools
        if "effort" in case:
            entry["effort"] = case["effort"]
        if case.get("kwargs"):
            entry["kwargs"] = case["kwargs"]
        entry["text"] = rendered
        entry["ids"] = ids
        conversations.append(entry)

    rejections = []
    for effort in REJECTED_EFFORTS:
        try:
            tokenizer.apply_chat_template(
                SYSTEM_USER, add_generation_prompt=True, tokenize=False, reasoning_effort=effort
            )
        except jinja2.exceptions.TemplateError as error:
            rejections.append({"effort": effort, "message": str(error)})
            continue
        raise SystemExit(f"effort {effort} is accepted by the template")

    base, parser_class = load_glimmer_parser(Path(args.vllm_ref))
    outputs = [output_case(tokenizer, base, parser_class, case) for case in OUTPUTS]

    fixture = {
        "source": {
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "jinja2": jinja2.__version__,
            "tokenizer_class": type(tokenizer).__name__,
            "vllm_parser": str(Path(args.vllm_ref) / "vllm/tool_parsers/muse_glimmer_tool_parser.py"),
            "vocab_size": len(tokenizer),
            "bos_token_id": bos,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        },
        "timestamp": args.timestamp,
        "texts": texts,
        "conversations": conversations,
        "rejections": rejections,
        "outputs": outputs,
    }
    Path(args.output).write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"{len(texts)} texts, {len(conversations)} conversations, {len(outputs)} outputs -> {args.output}",
        file=sys.stderr,
    )

    if args.random_out:
        rng = random.Random(args.seed)
        items = []
        for _ in range(args.random_count):
            text = random_text(rng)
            items.append({"text": text, "ids": tokenizer.encode(text, add_special_tokens=False)})
        Path(args.random_out).write_text(json.dumps(items, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{len(items)} random strings -> {args.random_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
