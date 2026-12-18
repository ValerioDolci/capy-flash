"""Reference ids of the Mistral 5 (NemoChonk Nano) tokenizer, chat template v15 and output parser.

The C++ frontend tests (tests/models/mistral5/test_frontend.cpp) read the files written here and require
identical ids and messages.

- texts: mistral_common's Tekkenizer.encode (no BOS/EOS; text spelling a control token stays text).
- random (--random-out): --random-count seeded random strings (letters, digit runs, whitespace,
  punctuation, many scripts, combining marks, emoji, astral and unassigned code points) and their ids.
- conversations: mistral_common's MistralTokenizer (InstructTokenizerV15 after the V15 normalizer) on
  OpenAI-format requests; the rendered text and the ids, or the error mistral_common raises.
  mistral_common rejects this tekken.json's model_settings_builder (efforts low/max, json_schema): it is
  loaded with the efforts restricted to the default "high" and without json_schema. The other efforts
  ("derived" cases) are the "high" ids with the settings JSON re-encoded for that effort.
- parser (--parser): vLLM's MistralParser on generated token ids, finished output and token by token
  (streaming); reasoning, content and tool calls.

Usage: python -I tokenizer_fixtures.py <tekken.json> <fixture.json> [--random-out R.json] [--parser]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

# typos: off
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
        "ciao [INST]x[/INST]</s><s> [TOOL_CALLS]name[ARGS]{} [THINK]r[/THINK] [MODEL_SETTINGS] <SPECIAL_20> <unk>",
    ),
    ("numbers", "1234567 3.14159 1,000,000 ٣٤٥ ⅫⅩ 2026-11-20 0x1F 1e-7 12 123 1234 12345 123456"),
    ("digit_runs", "1 22 333 4444 55555 666666 7777777 88888888 999999999 0123456789012 ٠١٢٣٤٥٦٧ １２３４"),
    ("odd_whitespace", "\u0085x y z　w\x1cq​p  end    \x0b\x0c"),
    ("contractions", "'s 'S 'll 'LL 'Re it'sok 'Ve 'm 'D won't ſ 'ſ"),
    ("marks", "́abc ́̂ x́y ÁB"),
    ("urls_paths", "https://example.com/a/b?c=d&e=f /usr/local/bin//\nC:\\Users\\x\\file.txt"),
    ("mixed_case", "CamelCaseWord HTTPServer iPhone XMLHttpRequest ǅungla ǈ"),
    ("long", LONG_PARAGRAPH * 24),
]
# typos: on

GET_WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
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
                "limit": {"type": "integer", "minimum": 1, "maximum": 1e16, "default": 0.5},
                "eps": {"type": "number", "minimum": 1e-7, "exclusiveMaximum": 1.0e300},
                "filters": {
                    "type": "object",
                    "properties": {"lang": {"type": "string"}, "Year": {"type": "integer"}},
                },
            },
            "required": ["query"],
        },
        "strict": True,
    },
}

NO_DESCRIPTION = {"type": "function", "function": {"name": "now", "parameters": {}}}


def call(call_id: str, name: str, arguments) -> dict:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


# typos: off
CONVERSATIONS: list[dict] = [
    {"name": "user_only", "messages": [{"role": "user", "content": "Ciao, come stai?"}]},
    {
        "name": "system_user",
        "messages": [
            {"role": "system", "content": "Sei un assistente conciso. Rispondi in italiano."},
            {"role": "user", "content": "Qual è la capitale della Francia?"},
        ],
    },
    {"name": "system_only", "messages": [{"role": "system", "content": "Only a system prompt."}]},
    {"name": "empty_user", "messages": [{"role": "user", "content": ""}]},
    {
        "name": "multi_turn_thinking",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "reasoning_content": "Simple arithmetic: 2+2=4.", "content": "4."},
            {"role": "user", "content": "And times 3?"},
            {"role": "assistant", "reasoning_content": "4*3 = 12.\nDouble-check: 12.  ", "content": "12.  "},
            {"role": "user", "content": "Grazie!\n\nAncora una: 7×8?"},
        ],
    },
    {
        "name": "assistant_trailing_spaces",
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello there.   "},
            {"role": "user", "content": "Again"},
        ],
    },
    {
        "name": "tools_full_turn",
        "tools": [GET_WEATHER, SEARCH],
        "messages": [
            {"role": "system", "content": "Use tools when useful."},
            {"role": "user", "content": "Che tempo fa a Roma?"},
            {
                "role": "assistant",
                "reasoning_content": "I should call get_weather for Roma.",
                "content": "",
                "tool_calls": [call("call00001", "get_weather", {"city": "Roma", "unit": "celsius"})],
            },
            {"role": "tool", "tool_call_id": "call00001", "content": '{"temp": 18, "sky": "sereno"}'},
            {"role": "assistant", "content": "A Roma ci sono 18 °C e cielo sereno."},
            {"role": "user", "content": "E a Milano?"},
        ],
    },
    {
        "name": "tools_parallel_calls",
        "tools": [GET_WEATHER, SEARCH, NO_DESCRIPTION],
        "messages": [
            {"role": "user", "content": "Weather in Oslo and docs about 'tokenizer'?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("aaaaaaaaa", "get_weather", {"city": "Oslo"}),
                    call(
                        "bbbbbbbbb",
                        "search_docs",
                        {
                            "query": "tokenizer «BPE»",
                            "limit": 5,
                            "filters": {"lang": "en", "Year": 2026},
                            "Zeta": [1.5, True, None, "x", 1e-7, 2.50, 1e16, 123456789012345678901234567890],
                            "alpha": {"z": 1, "a": 2},
                        },
                    ),
                ],
            },
            {"role": "tool", "tool_call_id": "bbbbbbbbb", "content": "1. BPE merges pairs.\n2. Byte level."},
            {"role": "tool", "tool_call_id": "aaaaaaaaa", "content": "-3 °C, snow"},
        ],
    },
    {
        "name": "tool_args_text",
        "tools": [NO_DESCRIPTION],
        "messages": [
            {"role": "user", "content": "Now?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    call("ccccccccc", "now", ""),
                    call("ddddddddd", "now", "not json {"),
                    call("eeeeeeeee", "now", '{"tz":"Europe/Rome",  "list" : [1,2.0 ,3e2]}'),
                ],
            },
            {"role": "tool", "tool_call_id": "ccccccccc", "content": "12:00"},
            {"role": "tool", "tool_call_id": "ddddddddd", "content": "error"},
            {"role": "tool", "tool_call_id": "eeeeeeeee", "content": "12:00 CET"},
        ],
    },
    {
        "name": "tools_declared_only",
        "tools": [NO_DESCRIPTION],
        "messages": [{"role": "system", "content": "S."}, {"role": "user", "content": "Che ore sono?"}],
    },
    {
        "name": "multipart_user",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Prima parte."}, {"type": "text", "text": "Seconda."}],
            }
        ],
    },
    {
        "name": "consecutive_users",
        "messages": [
            {"role": "user", "content": "Primo."},
            {"role": "user", "content": [{"type": "text", "text": "Secondo"}, {"type": "text", "text": " e terzo."}]},
            {"role": "user", "content": ""},
            {"role": "user", "content": "Quarto."},
        ],
    },
    {
        "name": "consecutive_systems",
        "messages": [
            {"role": "system", "content": "First."},
            {"role": "system", "content": [{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}]},
            {"role": "user", "content": "Go."},
        ],
    },
    {
        "name": "system_after_user",
        "messages": [
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "B"},
            {"role": "system", "content": "Now be brief."},
            {"role": "user", "content": "C"},
        ],
    },
    {
        "name": "special_tokens_in_user_text",
        "messages": [{"role": "user", "content": "Scrivi [INST] e </s> e [TOOL_CALLS] letteralmente."}],
    },
    {
        "name": "continue_final",
        "continue_final_message": True,
        "messages": [
            {"role": "user", "content": "Count to five."},
            {"role": "assistant", "content": "One, two, "},
        ],
    },
    {
        "name": "continue_final_thinking",
        "continue_final_message": True,
        "messages": [
            {"role": "user", "content": "Count to five."},
            {"role": "assistant", "reasoning_content": "Easy.", "content": "One, two, "},
        ],
    },
    {
        "name": "assistant_last_no_continue",
        "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
    },
    {
        "name": "tool_result_last_after_reasoning_call",
        "tools": [GET_WEATHER],
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {
                "role": "assistant",
                "reasoning_content": "Call the tool.",
                "tool_calls": [call("fffffffff", "get_weather", {"city": "Paris"})],
            },
            {"role": "tool", "tool_call_id": "fffffffff", "content": "rain"},
        ],
    },
    {
        "name": "long_user",
        "messages": [{"role": "system", "content": "Riassumi."}, {"role": "user", "content": LONG_PARAGRAPH * 6}],
    },
]
# typos: on

DERIVED_EFFORTS = ["low", "max"]


def tekken_copy(path: str, efforts: list[str] | None) -> Path:
    """tekken.json without json_schema and, with `efforts`, with the reasoning efforts restricted."""
    d = json.loads(Path(path).read_text())
    msb = d.get("model_settings_builder")
    if msb is not None:
        msb.pop("json_schema", None)
        if efforts is not None and "reasoning_effort" in msb:
            msb["reasoning_effort"]["values"] = efforts
    tmp = Path(tempfile.mkdtemp()) / "tekken.json"
    tmp.write_text(json.dumps(d))
    return tmp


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
    pieces = []
    for _ in range(rng.randint(1, 24)):
        kind = rng.random()
        if kind < 0.22:
            word = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(1, 10)))
            if rng.random() < 0.3:
                word = word.capitalize() if rng.random() < 0.5 else word.upper()
            pieces.append(word)
        elif kind < 0.34:
            pieces.append("".join(rng.choice("0123456789") for _ in range(rng.randint(1, 14))))
        elif kind < 0.48:
            ws = [" ", "  ", "\n", "\r\n", "\t", " ", "　", " ", "\u0085", "\x0b", "\x0c", "\r", "\n\n"]
            pieces.append("".join(rng.choice(ws) for _ in range(rng.randint(1, 4))))
        elif kind < 0.60:
            punct = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~«»—…“”‘’·¿¡"
            pieces.append("".join(rng.choice(punct) for _ in range(rng.randint(1, 4))))
        elif kind < 0.86:
            lo, hi = rng.choice(ranges)
            pieces.append("".join(cp_range(lo, hi) for _ in range(rng.randint(1, 6))))
        elif kind < 0.93:
            pieces.append(rng.choice(["'s", "'LL", "'re", "‍", "️", "👨‍👩‍👧", "[INST]", "</s>", "<s>", "[THINK]"]))
        else:
            pieces.append("".join(any_cp() for _ in range(rng.randint(1, 3))))
    return "".join(pieces)


def conversation_case(tok, case: dict, effort: str | None = None) -> dict:
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    kwargs = {}
    if case.get("continue_final_message"):
        kwargs["continue_final_message"] = True
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    entry = {"name": case["name"] + (f"_effort_{effort}" if effort else ""), "messages": case["messages"]}
    if case.get("tools"):
        entry["tools"] = case["tools"]
    if kwargs:
        entry["kwargs"] = kwargs
    try:
        request = ChatCompletionRequest.from_openai(case["messages"], tools=case.get("tools"), **kwargs)
        out = tok.encode_chat_completion(request)
        entry["text"] = out.text
        entry["ids"] = [int(t) for t in out.tokens]
    except Exception as error:  # noqa: BLE001 - the oracle's rejection is the expectation
        entry["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"
    return entry


def derived_effort(tekkenizer, entry: dict, effort: str) -> dict:
    """The "high" ids with the [MODEL_SETTINGS] JSON re-encoded for `effort`."""
    ids = entry["ids"]
    begin, end = ids.index(36), ids.index(37)  # [MODEL_SETTINGS], [/MODEL_SETTINGS]
    settings = json.dumps({"reasoning_effort": effort}, ensure_ascii=False, sort_keys=True)
    out = dict(entry)
    out["name"] = entry["name"] + f"_effort_{effort}"
    out["kwargs"] = {**entry.get("kwargs", {}), "reasoning_effort": effort}
    out["ids"] = ids[: begin + 1] + tekkenizer.encode(settings, bos=False, eos=False) + ids[end:]
    out["text"] = entry["text"].replace('{"reasoning_effort": "high"}', settings)
    out["derived"] = True
    return out


# typos: off
PARSER_CASES: list[tuple[str, list]] = [
    ("content_only", ["La risposta è 4."]),
    ("reasoning_content", [34, "Let me think.\n2+2 = 4.", 35, "The answer is 4."]),
    ("reasoning_trailing_ws", [34, "Thinking...  \n\n", 35, "\n\nAnswer."]),
    ("reasoning_tool_call", [34, "Call the tool.", 35, 9, "get_weather", 32, '{"city": "Roma", "unit": "celsius"}']),
    ("ws_before_tool_call", [34, "Need data.", 35, "\n\n", 9, "get_weather", 32, '{"city": "Oslo"}']),
    (
        "parallel_calls",
        [
            34,
            "Two calls.",
            35,
            9,
            "get_weather",
            32,
            '{"city": "Oslo"}',
            9,
            "search_docs",
            32,
            '{"query": "tokenizer «BPE»", "limit": 5, "filters": {"lang": "en"}}',
        ],
    ),
    ("content_then_call", ["Sure, let me check.", 9, "get_weather", 32, '{"city": "Paris"}']),
    ("call_from_reasoning", [34, "No close, straight to the tool.", 9, "now", 32, "{}"]),
    ("args_trailing_text", [9, "get_weather", 32, '{"city": "Rome"} and some trailing words']),
    ("name_brace_fallback", [9, 'get_weather{"city": "Berlin"}']),
    ("empty_args", [9, "now", 32]),
    ("args_whitespace", [9, " now ", 32, '  {"a": [1, 2.5, null, true], "b": "x\\ny"}  ']),
    ("unicode_args", [34, "Ragiono…", 35, 9, "search_docs", 32, '{"query": "città più calda 🌡️"}']),
    ("stray_close_and_reopen", [35, "Prima.", 34, "Pensiero", 34, " doppio.", 35, "Dopo."]),
    ("no_close_reasoning", [34, "Still thinking when the turn ends"]),
    ("reasoning_only_ws_content", [34, "Done.", 35, "   "]),
    ("multibyte_split", [34, "日本語の思考", 35, "Ответ: да ✓"]),
]
# typos: on


def parser_outputs(tok_dir: Path, tekkenizer) -> list[dict]:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.mistral import MistralParser
    from vllm.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_pretrained(str(tok_dir))
    tools = [GET_WEATHER, SEARCH, NO_DESCRIPTION]
    request = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "x"}], tools=tools)
    cases = []
    for name, segments in PARSER_CASES:
        ids: list[int] = []
        for segment in segments:
            ids += [segment] if isinstance(segment, int) else tekkenizer.encode(segment, bos=False, eos=False)
        text = tok.decode(ids, skip_special_tokens=False)
        reasoning, content, calls = MistralParser(tok).parse(text, request, True, ids)
        streamed = {"reasoning": "", "content": "", "calls": {}}
        parser = MistralParser(tok)
        previous = ""
        for i, token in enumerate(ids):
            current = tok.decode(ids[: i + 1], skip_special_tokens=False)
            delta = parser.parse_delta(current[len(previous) :], [token], request, None, finished=i + 1 == len(ids))
            previous = current
            if delta is None:
                continue
            streamed["reasoning"] += delta.reasoning or ""
            streamed["content"] += delta.content or ""
            for call in delta.tool_calls or []:
                slot = streamed["calls"].setdefault(call.index, {"name": "", "arguments": ""})
                if call.function is not None:
                    slot["name"] += call.function.name or ""
                    slot["arguments"] += call.function.arguments or ""
        cases.append(
            {
                "name": name,
                "ids": ids,
                "text": text,
                "reasoning": reasoning,
                "content": content,
                "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in calls or []],
                "streaming": {
                    "reasoning": streamed["reasoning"] or None,
                    "content": streamed["content"] or None,
                    "tool_calls": [streamed["calls"][k] for k in sorted(streamed["calls"])],
                },
            }
        )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tekken")
    parser.add_argument("output")
    parser.add_argument("--random-out")
    parser.add_argument("--random-count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--parser", action="store_true")
    args = parser.parse_args()

    import mistral_common
    import tiktoken
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    restricted = tekken_copy(args.tekken, ["high"])
    tok = MistralTokenizer.from_file(str(restricted))
    tekkenizer = Tekkenizer.from_file(str(tekken_copy(args.tekken, ["high"])))
    if type(tok.instruct_tokenizer).__name__ != "InstructTokenizerV15":
        raise SystemExit(f"unexpected instruct tokenizer {type(tok.instruct_tokenizer).__name__}")

    texts = []
    for name, text in TEXTS:
        ids = tekkenizer.encode(text, bos=False, eos=False)
        decoded = tekkenizer.decode(ids)
        texts.append({"name": name, "text": text, "ids": ids, "decode_roundtrip": decoded == text})

    conversations = []
    for case in CONVERSATIONS:
        entry = conversation_case(tok, case)
        conversations.append(entry)
        if case["name"] in ("system_user", "tools_full_turn") and "ids" in entry:
            conversations.append(conversation_case(tok, case, "high"))
            for effort in DERIVED_EFFORTS:
                conversations.append(derived_effort(tekkenizer, entry, effort))

    fixture = {
        "source": {
            "mistral_common": mistral_common.__version__,
            "tiktoken": tiktoken.__version__,
            "instruct_tokenizer": type(tok.instruct_tokenizer).__name__,
            "num_special_tokens": tekkenizer.num_special_tokens,
            "vocab_size": tekkenizer.n_words,
            "bos_id": tekkenizer.bos_id,
            "eos_id": tekkenizer.eos_id,
            "model_settings": "efforts restricted to high, json_schema dropped (mistral_common rejects them)",
        },
        "texts": texts,
        "conversations": conversations,
    }
    if args.parser:
        import vllm

        fixture["source"]["vllm"] = vllm.__version__
        fixture["parser"] = parser_outputs(restricted.parent, tekkenizer)
    Path(args.output).write_text(json.dumps(fixture, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"{len(texts)} texts, {len(conversations)} conversations, {len(fixture.get('parser', []))} parser cases "
        f"-> {args.output}",
        file=sys.stderr,
    )

    if args.random_out:
        rng = random.Random(args.seed)
        items = []
        for _ in range(args.random_count):
            text = random_text(rng)
            items.append({"text": text, "ids": tekkenizer.encode(text, bos=False, eos=False)})
        Path(args.random_out).write_text(
            json.dumps({"seed": args.seed, "count": len(items), "items": items}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"{len(items)} random strings -> {args.random_out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
