# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Greedy cases of Inkling 2 Mini for the Engine test with images, from the greedy reference runs.

Reads the outputs of tools/ref_ink/greedy.py (one <name>.json per prompt: prompt ids, generated ids and the reference's
top-1/top-2 margin at every step) and the prompts it ran (prompts.json, whose image parts name files next to it), and
writes per selected prompt the messages, the effort, the prompt ids, the first --tokens generated ids with their margins,
whether the reference stopped on the end-of-turn token there and the prompt's "expect" (words its answer must hold),
with the margin limit of rule (c) (docs/maintainer/inkling2-model.md, Verification). The images go next to the
output.
tests/models/inkling2/test_engine_vision.cpp --cases reads it.

Usage: python3 engine_greedy_fixture.py <greedy dir> <prompts.json> <output json> --names disk,en1 [--tokens 64]
       [--margin-limit 1.31]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("greedy_dir")
    parser.add_argument("prompts")
    parser.add_argument("output")
    parser.add_argument("--names", required=True, help="comma list of prompt names")
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--margin-limit", type=float, default=1.31)
    args = parser.parse_args()

    source = Path(args.prompts).resolve().parent
    output = Path(args.output)
    prompts = {p["name"]: p for p in json.loads(Path(args.prompts).read_text(encoding="utf-8"))}
    cases = []
    for name in args.names.split(","):
        run = json.loads((Path(args.greedy_dir) / f"{name}.json").read_text(encoding="utf-8"))
        prompt = prompts[name]
        for message in prompt["messages"]:
            if isinstance(message["content"], list):
                for part in message["content"]:
                    if part["type"] == "image" and not (output.parent / part["path"]).exists():
                        shutil.copyfile(source / part["path"], output.parent / part["path"])
        generated = run["generated_ids"][: args.tokens]
        cases.append(
            {
                "name": name,
                "messages": prompt["messages"],
                "effort": run["effort"],
                "prompt_ids": run["prompt_ids"],
                "generated_ids": generated,
                "margins": [step["margin"] for step in run["steps"][: len(generated)]],
                "stopped_on_eos": run["stopped_on_eos"] and len(generated) == len(run["generated_ids"]),
            }
        )
        if "expect" in prompt:
            cases[-1]["expect"] = prompt["expect"]
    fixture = {
        "source": "tools/ref_ink/greedy.py --impl native (transformers, CPU, greedy)",
        "margin_limit": args.margin_limit,
        "cases": cases,
    }
    output.write_text(json.dumps(fixture, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases -> {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
