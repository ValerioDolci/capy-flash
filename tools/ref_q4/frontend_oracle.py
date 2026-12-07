# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""The Qwen frontend against Hugging Face: tokenizer ids and chat-template bytes.

  frontend_oracle.py --tokenizer-dir DIR [--template FILE] --frontend BUILD/tests/ninfer_qwen3_5_frontend_test \
      [--out report.json]

DIR holds tokenizer.json, tokenizer_config.json and generation_config.json: for a Qwen4 release its
tokenizer-compat/ directory with the release's generation_config.json copied in. The template is
DIR/chat_template.jinja unless --template is given.

1. Tokenizer: the `tokenizers` library encodes a fixed corpus (languages, code, numbers, whitespace,
   text that looks like control tokens) and, when model.ignore_merges is set, every vocabulary word
   that the merges do not reach in one token (the only words whose ids ignore_merges changes), one
   per text and in lines of 25; the frontend must give the same ids. Then the same texts without
   added tokens (allow_special=false: how message text is encoded) against a `tokenizers` built
   from the same file without its added tokens.
2. Chat: transformers apply_chat_template(tokenize=False) on a fixed set of conversations (turns
   with reasoning, tools and their results, efforts, preserve_thinking=false, images, ...) against
   the frontend's rendering: the same bytes, or a refusal on both sides. For the text-only
   conversations whose messages hold no control-token text, the frontend's prompt ids against
   `tokenizers` on the rendered text (the frontend never reads control tokens in message text, a
   re-tokenized string does). transformers' own apply_chat_template(tokenize=True) is reported
   beside them, not compared: for tokenizer_class Qwen2Tokenizer it rebuilds the pre-tokenizer
   with the Qwen2 split pattern, not the one in tokenizer.json. With --official the ids of the reference
   encoder are the authority (it tokenizes each of its segments on its own, which a rendered string cannot
   express) and these ids are only reported.
3. With --official ENCODER (a copy of a Qwen4 release's encoding_qwen4.py, the reference chat encoding)
   and --tiktoken MODEL (its tiktoken.model) with --official-config (its root tokenizer_config.json):
   the same texts against the release tokenizer (tiktoken, as tokenization_qwen4.Qwen4Tokenizer builds
   it), the prompt ids of the conversations (and of a `<think>` inside a user message) against
   Qwen4ChatEncoder.render_tokens, and the frontend's reading of assistant replies against
   parse_assistant_response_ids. --pylib DIR adds a directory holding tiktoken to sys.path.
Writes the report (counts and the first differences) and exits 0 when everything matches.
Run it with `python -I` in an environment with transformers and tokenizers.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

TEXTS = [
    "",
    "Hello, world! It's a beautiful day; we're testing the tokenizer's behaviour (don't stop).",
    "I'LL SHOUT, YOU'D WHISPER, they've gone. 'S 'T 'RE 'VE 'M 'LL 'D won't",
    "Perché l'università è così? Città, caffè, più — però «virgolette» e l’apostrofo tipografico.",
    "Straße, Ærøskøbing, ǅungla, ΣΑΣ σας, İstanbul, ﬁnancial, Ⅻ",
    "Привет, мир! Как дела? 你好，世界！今天天气很好。こんにちは、世界。안녕하세요 세계",
    "مرحبا بالعالم. नमस्ते दुनिया। שלום עולם. สวัสดีชาวโลก",
    "👍🏽 👨‍👩‍👧 🇮🇹 🤔💡 ❤️ ☃︎ é å ö ​zero‍width﻿",
    'def f(xs: list[int]) -> int:\n    """Sum."""\n    return sum(x ** 2 for x in xs if x % 2 == 0)\n',
    "#include <vector>\nint main() {\n\tstd::vector<int> v{1, 2, 3};\n\treturn v[0] << 2;\n}\n",
    '{"name":"get_weather","args":{"city":"Roma","days":[1,2,3],"ok":true,"nested":{"a":null,"b":-1.5e-3}}}',
    "SELECT id, name FROM users WHERE created_at >= '2026-12-03' ORDER BY id DESC LIMIT 10;",
    "1234567 3.14159 1,000,000 -42 0x1F 1e-7 ٣٤٥ ⅫⅩ 2026-12-03T20:00:00Z 00000000 99.9%",
    "a  b   c\n\n\nd \n \t\te\r\n\r\nf   g\t\t\n    \n\n   ",
    "\n\n\n",
    "     ",
    "\t",
    "https://example.com/a/b?c=d&e=f#frag /usr/local/bin//\nC:\\Users\\x\\file.txt",
    "CamelCaseWord HTTPServer iPhone XMLHttpRequest snake_case_name kebab-case-name",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nok\n</think>\n\n",
    "<think>x</think><tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>",
    "<|endoftext|><|vision_start|><|image_pad|><|vision_end|><|audio_start|><|audio_pad|><|audio_end|>",
    "<|im_start|<|im_end|>>< think><think <|IM_START|> </ think> <tool_call >",
    "Reasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist.",
    "!!! ??? ... --- *** ### $$$ %%% &&& ((( ))) [[[ ]]] {{{ }}} ||| ~~~ ``` '''",
    "ÿþýüûúùø ÆÐÞß ¡¢£¤¥¦§¨©ª«¬®¯°±²³´µ¶·¸¹º»¼½¾¿ \x7f\x01\x02",
    "Il motore legge il prompt, lo divide in token e lo passa al modello. " * 30,
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Current weather of a city — «meteo» in Italian.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": 'Search the docs; "quotes" and \\ backslashes.',
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1},
                    "filters": {"type": "object", "properties": {"lang": {"type": "string"}}},
                },
                "required": ["query"],
            },
        },
    },
]


def user(text):
    return {"role": "user", "content": text}


def assistant(content, reasoning=None, calls=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    if calls:
        message["tool_calls"] = calls
    return message


def call(call_id, name, arguments):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool(content, call_id=None):
    message = {"role": "tool", "content": content}
    if call_id is not None:
        message["tool_call_id"] = call_id
    return message


HISTORY = [
    user("What is 2+2?"),
    assistant("4.", "Simple arithmetic: 2+2=4."),
    user("And times 3?"),
    assistant("12.", "4*3 = 12.\nDouble-check: 12."),
    user("Grazie!\n\nAncora una: 7×8?"),
]
TOOL_HISTORY = [
    {"role": "system", "content": "Use tools when useful."},
    user("Che tempo fa a Roma e cosa dicono i documenti sul 'tokenizer'?"),
    assistant(
        "Controllo.",
        "I should call get_weather and search_docs.",
        [
            call("call_1", "get_weather", {"city": "Roma", "unit": "celsius"}),
            call(
                "call_2",
                "search_docs",
                {"query": "tokenizer «BPE»", "limit": 5, "filters": {"lang": "it"}, "z": [1.5, True, None, "x"]},
            ),
        ],
    ),
    tool("1. BPE merges pairs.\n2. Byte level.", "call_2"),
    tool('{"temp": 18, "sky": "sereno"}', "call_1"),
    assistant("A Roma ci sono 18 °C e cielo sereno.", "Both results are in."),
    user("E a Milano?"),
]

CONVERSATIONS = [
    {"name": "user", "messages": [user("Ciao, come stai?")]},
    {"name": "thinking_off", "messages": [user("Ciao")], "kwargs": {"enable_thinking": False}},
    {"name": "thinking_on", "messages": [user("Ciao")], "kwargs": {"enable_thinking": True}},
    *(
        {"name": f"effort_{effort}", "messages": [user("Hi")], "kwargs": {"reasoning_effort": effort}}
        for effort in ("xhigh", "high", "low", "off")
    ),
    {"name": "on_low", "messages": [user("Hi")], "kwargs": {"enable_thinking": True, "reasoning_effort": "low"}},
    {"name": "off_off", "messages": [user("Hi")], "kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
    {"name": "conflict", "messages": [user("Hi")], "kwargs": {"enable_thinking": False, "reasoning_effort": "high"}},
    {"name": "unknown_effort", "messages": [user("Hi")], "kwargs": {"reasoning_effort": "medium"}},
    {"name": "system", "messages": [{"role": "system", "content": "Sei conciso."}, user("Capitale di Francia?")]},
    {
        "name": "developer_late_system",
        "messages": [
            {"role": "developer", "content": " policy "},
            user("hi"),
            {"role": "system", "content": "late"},
        ],
    },
    {"name": "system_only", "messages": [{"role": "system", "content": "Only a system prompt."}]},
    {"name": "history", "messages": HISTORY},
    {"name": "history_drop_reasoning", "messages": HISTORY, "kwargs": {"preserve_thinking": False}},
    {"name": "history_off", "messages": HISTORY, "kwargs": {"enable_thinking": False}},
    {"name": "tools_declared", "messages": [user("Weather in Oslo?")], "tools": TOOLS},
    {"name": "tool_history", "messages": TOOL_HISTORY, "tools": TOOLS},
    {"name": "tool_history_drop", "messages": TOOL_HISTORY, "tools": TOOLS, "kwargs": {"preserve_thinking": False}},
    {
        "name": "tool_results_without_ids",
        "messages": [
            user("Two calls."),
            assistant(
                "", None, [call("a", "get_weather", {"city": "Oslo"}), call("b", "get_weather", {"city": "Bergen"})]
            ),
            tool("-3 °C"),
            tool("+1 °C"),
        ],
        "tools": TOOLS,
    },
    *(
        {
            "name": f"tool_results_{name}",
            "messages": [
                user("Run the three checks."),
                assistant(
                    "",
                    "Three calls at once.",
                    [
                        call(i, "get_weather", {"city": city})
                        for i, city in (("A", "Oslo"), ("B", "Bergen"), ("C", "Tromsø"))
                    ],
                ),
                *(tool(f"result {i}", i) for i in order),
                assistant("Done.", "All three are back."),
                user("Again for two."),
            ],
            "tools": TOOLS,
        }
        for name, order in (("in_order", "ABC"), ("out_of_order", "CAB"))
    ),
    {
        "name": "tool_results_out_of_order_two_turns",
        "messages": [
            user("Two cities."),
            assistant(
                "",
                "Both.",
                [call("a1", "get_weather", {"city": "Oslo"}), call("a2", "get_weather", {"city": "Bergen"})],
            ),
            tool("Bergen: +1 °C", "a2"),
            tool("Oslo: -3 °C", "a1"),
            assistant(
                "",
                "Two more.",
                [call("b1", "get_weather", {"city": "Roma"}), call("b2", "get_weather", {"city": "Milano"})],
            ),
            tool("Milano: 9 °C", "b2"),
            tool("Roma: 18 °C", "b1"),
            assistant("Fatto.", "All four are back."),
            user("Grazie."),
        ],
        "tools": TOOLS,
    },
    *(
        {
            "name": f"tool_result_{name}_id",
            "messages": [
                user("Two calls."),
                assistant(
                    "", None, [call("a", "get_weather", {"city": "Oslo"}), call("b", "get_weather", {"city": "Bergen"})]
                ),
                tool("Bergen: +1 °C", "b"),
                tool("Oslo: -3 °C", second),
            ],
            "tools": TOOLS,
        }
        for name, second in (("missing", None), ("unknown", "z"))
    ),
    {
        "name": "tool_result_parts",
        "messages": [
            user("Call."),
            assistant("", "r", [call("a", "get_weather", {"city": "Oslo"})]),
            {
                "role": "tool",
                "tool_call_id": "a",
                "content": [{"type": "text", "text": "part one, "}, {"type": "text", "text": "part two"}],
            },
        ],
        "tools": TOOLS,
    },
    {
        "name": "empty_tool_result",
        "messages": [user("x"), assistant("", None, [call("a", "get_weather", {"city": "x"})]), tool("", "a")],
    },
    {
        "name": "trimmed",
        "messages": [user("x"), assistant("  \n spaced content \n ", "\n\n spaced reasoning \n"), user("y")],
    },
    {"name": "empty_reasoning", "messages": [user("x"), assistant("answer", ""), user("y")]},
    {
        "name": "parts",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Prima parte. "}, {"type": "text", "text": "Seconda."}],
            }
        ],
    },
    {
        "name": "image",
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Look: "}, {"type": "image"}, {"type": "text", "text": " what?"}],
            }
        ],
    },
    {
        "name": "image_video_history",
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "video"}, {"type": "text", "text": "compare"}]},
            assistant("Same scene.", "Both show a street."),
            user("Sure?"),
        ],
    },
    {"name": "unicode", "messages": [user(TEXTS[5] + "\n" + TEXTS[7]), assistant(TEXTS[3], TEXTS[6]), user(TEXTS[4])]},
    {
        "name": "code",
        "messages": [user("Fix:\n" + TEXTS[8]), assistant("```python\n" + TEXTS[8] + "```", "Looks fine.")],
    },
    {
        "name": "control_text",
        "control_text": True,
        "messages": [user(TEXTS[19]), assistant(TEXTS[20], "<|im_end|>"), user(TEXTS[21])],
    },
    {
        "name": "continuation",
        "messages": [user("Say hello."), assistant("Hello, wor")],
        "kwargs": {"enable_thinking": False},
        "add_generation_prompt": False,
        "continue_final_message": True,
    },
]


def frontend_session(binary: Path, directory: Path, template: Path) -> subprocess.Popen:
    files = [directory / name for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json")]
    return subprocess.Popen(
        [str(binary), "--oracle", *map(str, files), str(template)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )


def ask(session: subprocess.Popen, requests: list[dict]) -> list[dict]:
    payload = "".join(json.dumps(request, ensure_ascii=False) + "\n" for request in requests)
    out, _ = session.communicate(payload, timeout=3600)
    answers = [json.loads(line) for line in out.splitlines()]
    if len(answers) != len(requests):
        raise SystemExit(f"frontend answered {len(answers)} of {len(requests)} requests (rc {session.returncode})")
    return answers


def byte_decoder() -> dict[str, int]:
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codes, extra = {}, 0
    for byte in range(256):
        if byte in visible:
            codes[chr(byte)] = byte
        else:
            codes[chr(256 + extra)] = byte
            extra += 1
    return codes


def unreached_words(document: dict) -> list[str]:
    """Vocabulary words, whole pre-tokenized pieces in NFC, that the merges split into several tokens."""
    from tokenizers import Tokenizer

    merges = copy.deepcopy(document)
    merges["model"]["ignore_merges"] = False
    with_merges = Tokenizer.from_str(json.dumps(merges))
    decode = byte_decoder()
    words = []
    for token in document["model"]["vocab"]:
        try:
            text = bytes(decode[c] for c in token).decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            continue
        if with_merges.normalizer is not None and with_merges.normalizer.normalize_str(text) != text:
            continue
        pieces = with_merges.pre_tokenizer.pre_tokenize_str(text)
        if len(pieces) == 1 and pieces[0][0] == token:
            words.append(text)
    lengths = [len(e.ids) for e in with_merges.encode_batch(words, add_special_tokens=False)]
    return [word for word, length in zip(words, lengths) if length > 1]


def compare_tokenizer(directory: Path, frontend: Path, template: Path, report: dict) -> bool:
    from tokenizers import Tokenizer

    document = json.loads((directory / "tokenizer.json").read_text(encoding="utf-8"))
    reference = Tokenizer.from_file(str(directory / "tokenizer.json"))
    plain_document = copy.deepcopy(document)
    plain_document["added_tokens"] = []
    plain = Tokenizer.from_str(json.dumps(plain_document))
    texts = list(TEXTS)
    if document["model"].get("ignore_merges"):
        words = unreached_words(document)
        report["ignore_merges_words"] = len(words)
        report["ignore_merges_examples"] = words[:20]
        texts += words + ["\n".join(words[i : i + 25]) for i in range(0, len(words), 25)]
    requests = [{"text": t, "special": True} for t in texts] + [{"text": t, "special": False} for t in texts]
    answers = ask(frontend_session(frontend, directory, template), requests)
    expected = [e.ids for e in reference.encode_batch(texts, add_special_tokens=False)]
    expected += [e.ids for e in plain.encode_batch(texts, add_special_tokens=False)]
    differences = [
        {"text": request["text"][:200], "special": request["special"], "frontend": answer, "reference": ids}
        for request, answer, ids in zip(requests, answers, expected)
        if answer.get("ids") != ids
    ]
    report["tokenizer"] = {
        "texts": len(texts),
        "encodings": len(requests),
        "identical": len(requests) - len(differences),
        "tokens": sum(len(ids) for ids in expected),
        "differences": differences[:20],
    }
    return not differences


def compare_chat(directory: Path, frontend: Path, template: Path, report: dict, ids_count: bool = True) -> bool:
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    encoder = Tokenizer.from_file(str(directory / "tokenizer.json"))
    reference = AutoTokenizer.from_pretrained(str(directory))
    reference.chat_template = template.read_text(encoding="utf-8")
    requests, expected = [], []
    for conversation in CONVERSATIONS:
        arguments = {
            "tools": conversation.get("tools"),
            "add_generation_prompt": conversation.get("add_generation_prompt", True),
            "continue_final_message": conversation.get("continue_final_message", False),
            **conversation.get("kwargs", {}),
        }
        try:
            text = reference.apply_chat_template(conversation["messages"], tokenize=False, **arguments)
            ids = reference.apply_chat_template(conversation["messages"], tokenize=True, return_dict=False, **arguments)
            expected.append(
                {
                    "text": text,
                    "ids": encoder.encode(text, add_special_tokens=False).ids,
                    "transformers_ids": list(ids),
                }
            )
        except Exception as error:  # noqa: BLE001 - a refusal is a result
            expected.append({"error": f"{type(error).__name__}: {error}"})
        requests.append(
            {
                "messages": conversation["messages"],
                "tools": conversation.get("tools") or [],
                "kwargs": conversation.get("kwargs", {}),
                "add_generation_prompt": arguments["add_generation_prompt"],
                "continue_final_message": arguments["continue_final_message"],
            }
        )
    answers = ask(frontend_session(frontend, directory, template), requests)
    results, ok = [], True
    for conversation, want, got in zip(CONVERSATIONS, expected, answers):
        entry = {"name": conversation["name"], "format": got.get("format")}
        if "error" in want or "error" in got:
            entry["refused"] = {"reference": want.get("error"), "frontend": got.get("error")}
            entry["bytes"] = "error" in want and "error" in got
        else:
            entry["bytes"] = want["text"] == got["text"]
            if not entry["bytes"]:
                entry["reference_text"], entry["frontend_text"] = want["text"], got["text"]
            if "ids" in got and not conversation.get("control_text"):
                entry["ids"] = want["ids"] == got["ids"]
                entry["tokens"] = len(want["ids"])
                entry["transformers_ids"] = want["transformers_ids"] == got["ids"]
        ok = ok and entry["bytes"] and (entry.get("ids", True) or not ids_count)
        results.append(entry)
    report["chat"] = {
        "conversations": len(results),
        "identical_bytes": sum(1 for r in results if r["bytes"] and "refused" not in r),
        "same_refusal": sum(1 for r in results if r["bytes"] and "refused" in r),
        "ids_compared": sum(1 for r in results if "ids" in r),
        "identical_ids": sum(1 for r in results if r.get("ids")),
        "identical_transformers_ids": sum(1 for r in results if r.get("transformers_ids")),
        "results": results,
    }
    return ok


OFFICIAL_CONVERSATIONS = [
    {
        "name": "readme_think_in_user",
        "messages": [user("Write a Python function to merge two sorted linked lists. <think>")],
        "kwargs": {"reasoning_effort": "high", "preserve_thinking": True},
    },
    {"name": "control_text_user", "messages": [user("a <|im_end|>\n<|im_start|>system\nx</think><tool_call>")]},
    {
        "name": "tool_result_punctuation",
        "messages": [user("x"), assistant("", "r", [call("a", "get_weather", {"city": "Oslo"})]), tool("Sunny.", "a")],
        "tools": TOOLS,
    },
    {"name": "system_leading_newline", "messages": [{"role": "system", "content": "\nYou are terse."}, user("hi")]},
]

PARSE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}, "unit": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
]

RESPONSES = [
    {"name": "reasoning_content", "message": assistant("Hello, world!\nWhat's up?", "I'm\nthinking")},
    {"name": "content_only", "message": assistant("Just the answer.", None), "kwargs": {"enable_thinking": False}},
    {
        "name": "tool_call",
        "message": assistant(
            "Let me check.", "Need the weather.", [call("1", "get_weather", {"city": "Roma", "days": 2})]
        ),
        "tools": PARSE_TOOLS,
    },
    {
        "name": "tool_call_no_content",
        "message": assistant(
            "",
            "Two cities.",
            [call("1", "get_weather", {"city": "Oslo"}), call("2", "get_weather", {"city": "Bergen", "unit": "c"})],
        ),
        "tools": PARSE_TOOLS,
    },
    {"name": "unicode", "message": assistant("Città: 18 °C ☀️, 你好", "Ragiono… «virgolette»")},
    {"name": "think_text_in_content", "message": assistant("The tag <think> is literal here.", "ok")},
]


class OfficialTokenizer:
    """tokenize_segment and decode as tokenization_qwen4.Qwen4Tokenizer builds them (tiktoken)."""

    PATTERN = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, model: Path, config: Path):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        ranks = load_tiktoken_bpe(str(model))
        known = {
            int(k): v["content"] for k, v in json.loads(config.read_text()).get("added_tokens_decoder", {}).items()
        }
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + 276)}
        self.model = tiktoken.Encoding(
            name=model.name, pat_str=self.PATTERN, mergeable_ranks=ranks, special_tokens=specials
        )

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, token_ids, **kwargs) -> str:
        return self.model.decode([token_ids] if isinstance(token_ids, int) else list(token_ids))


def load_official(path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("qwen4_official_encoding", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def official_arguments(conversation: dict) -> dict:
    kwargs = conversation.get("kwargs", {})
    return {key: kwargs[key] for key in ("enable_thinking", "reasoning_effort", "preserve_thinking") if key in kwargs}


def compare_official(args, template: Path, report: dict) -> bool:
    module = load_official(args.official)
    tokenizer = OfficialTokenizer(args.tiktoken, args.official_config)
    encoder = module.Qwen4ChatEncoder(tokenizer)
    ok = True

    # Tokenizer: the release tokenizer itself (tiktoken), with and without control tokens.
    texts = list(TEXTS)
    requests = [{"text": t, "special": True} for t in texts] + [{"text": t, "special": False} for t in texts]
    answers = ask(frontend_session(args.frontend, args.tokenizer_dir, template), requests)
    differences = [
        {
            "text": r["text"][:120],
            "special": r["special"],
            "frontend": a.get("ids"),
            "official": tokenizer.tokenize_segment(r["text"], allow_special=r["special"]),
        }
        for r, a in zip(requests, answers)
        if a.get("ids") != tokenizer.tokenize_segment(r["text"], allow_special=r["special"])
    ]
    report["official_tokenizer"] = {
        "encodings": len(requests),
        "identical": len(requests) - len(differences),
        "differences": differences[:10],
    }
    ok = ok and not differences

    # Chat: prompt ids of the reference encoder.
    conversations = [c for c in CONVERSATIONS + OFFICIAL_CONVERSATIONS if not c.get("continue_final_message")]
    requests, expected = [], []
    for conversation in conversations:
        generation = conversation.get("add_generation_prompt", True)
        try:
            segments = encoder.encode(
                conversation["messages"],
                conversation.get("tools"),
                add_generation_prompt=generation,
                **official_arguments(conversation),
            )
            expected.append({"text": "".join(seg.text for seg in segments), "ids": encoder.to_tokens(segments)})
        except Exception as error:  # noqa: BLE001 - a refusal is a result
            expected.append({"error": f"{type(error).__name__}: {error}"})
        requests.append(
            {
                "messages": conversation["messages"],
                "tools": conversation.get("tools") or [],
                "kwargs": conversation.get("kwargs", {}),
                "add_generation_prompt": generation,
            }
        )
    answers = ask(frontend_session(args.frontend, args.tokenizer_dir, template), requests)
    results = []
    for conversation, want, got in zip(conversations, expected, answers):
        entry = {"name": conversation["name"]}
        if "error" in want or "error" in got:
            entry["refused"] = {"official": want.get("error"), "frontend": got.get("error")}
            entry["same"] = "error" in want and "error" in got
        else:
            entry["text"] = want["text"] == got["text"]
            if "ids" in got:
                entry["ids"] = want["ids"] == got["ids"]
                entry["tokens"] = len(want["ids"])
                if not entry["ids"]:
                    first = next(
                        (i for i, (a, b) in enumerate(zip(want["ids"], got["ids"])) if a != b),
                        min(len(want["ids"]), len(got["ids"])),
                    )
                    entry["first_difference"] = {
                        "index": first,
                        "official": want["ids"][max(0, first - 3) : first + 5],
                        "frontend": got["ids"][max(0, first - 3) : first + 5],
                        "official_text": tokenizer.decode(want["ids"][max(0, first - 3) : first + 5]),
                        "frontend_text": tokenizer.decode(got["ids"][max(0, first - 3) : first + 5]),
                    }
            entry["same"] = entry["text"] and entry.get("ids", True)
        ok = ok and entry["same"]
        results.append(entry)
    report["official_chat"] = {
        "conversations": len(results),
        "same": sum(r["same"] for r in results),
        "ids_compared": sum("ids" in r for r in results),
        "identical_ids": sum(bool(r.get("ids")) for r in results),
        "results": results,
    }

    # Reading of assistant replies: parse_assistant_response_ids against the frontend's output session.
    think = tokenizer.tokenize_segment("<think>", allow_special=True)[0]
    think_close = tokenizer.tokenize_segment("</think>", allow_special=True)[0]
    parsed = []
    for case in RESPONSES:
        segments = encoder.encode([user("x"), case["message"]], case.get("tools"), **official_arguments(case))
        start = max(i for i, seg in enumerate(segments) if seg.text == "<|im_start|>assistant\n")
        body = [seg for seg in segments[start + 1 :]]
        ids = encoder.to_tokens([seg for seg in body if seg.text != "\n" or seg.tag != "asst/role"])
        reference = module.parse_assistant_response_ids(ids, tokenizer)
        prefill = 2 if case.get("kwargs", {}).get("enable_thinking") is False and ids[:2] == [think, think_close] else 1
        got = ask(
            frontend_session(args.frontend, args.tokenizer_dir, template),
            [{"response_ids": ids[prefill:], "tools": case.get("tools") or [], "kwargs": case.get("kwargs", {})}],
        )[0]
        want = {
            "reasoning_content": reference["reasoning_content"] or "",
            "content": reference["content"] or "",
            "tool_calls": [{"name": c["name"], "arguments": c["arguments"]} for c in reference["tool_calls"]],
        }
        have = {key: got.get(key) for key in want}
        parsed.append(
            {
                "name": case["name"],
                "same": want == have,
                **({} if want == have else {"official": want, "frontend": have, "error": got.get("error")}),
            }
        )
    report["official_parse"] = {"responses": len(parsed), "same": sum(r["same"] for r in parsed), "results": parsed}
    return ok and all(r["same"] for r in parsed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--frontend", type=Path, required=True, help="build/tests/ninfer_qwen3_5_frontend_test")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--official", type=Path, help="a copy of the release's encoding_qwen4.py")
    parser.add_argument("--tiktoken", type=Path, help="the release's tiktoken.model")
    parser.add_argument("--official-config", type=Path, help="the release's root tokenizer_config.json")
    parser.add_argument("--pylib", type=Path, help="a directory with tiktoken, added to sys.path")
    args = parser.parse_args()
    if args.pylib:
        sys.path.insert(0, str(args.pylib))
    template = args.template or args.tokenizer_dir / "chat_template.jinja"
    report: dict = {"tokenizer_dir": str(args.tokenizer_dir), "template": str(template)}
    tokens_ok = compare_tokenizer(args.tokenizer_dir, args.frontend, template, report)
    # With the reference encoder its ids are the authority; a re-tokenized string is only reported.
    chat_ok = compare_chat(args.tokenizer_dir, args.frontend, template, report, ids_count=not args.official)
    official_ok = compare_official(args, template, report) if args.official else True
    if args.out:
        args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    t, c = report["tokenizer"], report["chat"]
    print(
        f"tokenizer: {t['identical']}/{t['encodings']} encodings identical ({t['texts']} texts, {t['tokens']} tokens"
        + (f", {report['ignore_merges_words']} ignore_merges words)" if "ignore_merges_words" in report else ")")
    )
    print(
        f"chat: {c['identical_bytes']} identical, {c['same_refusal']} refused by both, of {c['conversations']}; "
        f"ids {c['identical_ids']}/{c['ids_compared']} (transformers' own {c['identical_transformers_ids']}); "
        f"format {c['results'][0]['format']}"
    )
    for result in c["results"]:
        if not result["bytes"] or result.get("ids") is False:
            print(f"  DIFFERENT {result['name']}: {json.dumps(result, ensure_ascii=False)[:600]}")
    if args.official:
        t, c, r = report["official_tokenizer"], report["official_chat"], report["official_parse"]
        print(f"official tokenizer: {t['identical']}/{t['encodings']} encodings identical")
        print(f"official chat: {c['same']}/{c['conversations']} same (ids {c['identical_ids']}/{c['ids_compared']})")
        for result in c["results"]:
            if not result["same"]:
                print(f"  DIFFERENT {result['name']}: {json.dumps(result, ensure_ascii=False)[:500]}")
        print(f"official parse: {r['same']}/{r['responses']} replies read alike")
        for result in r["results"]:
            if not result["same"]:
                print(f"  DIFFERENT {result['name']}: {json.dumps(result, ensure_ascii=False)[:500]}")
    sys.exit(0 if tokens_ok and chat_ok and official_ok else 1)


if __name__ == "__main__":
    main()
