#!/usr/bin/env python3
"""Sends one part of the slot-curve workload to a server, one request at a time.

Parts:
  replay  the 53-turn agentic replay of bench/capy_flash (sessions.json), 256 output tokens a turn
  agent   a recorded coding-agent session (requests/agent_session.json): each turn sends the recorded history
          up to that turn and lets the model write as many tokens as it wrote when recorded
  en, cs, it, math, code   the prompt sets in requests/PART.jsonl (make_requests.py)

Usage: run.py URL PART [--model capy-flash]"""

import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def post(url, body):
    req = urllib.request.Request(
        url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)["usage"]


def bodies(part, model):
    if part == "replay":
        s = json.load(open(HERE.parent / "capy_flash" / "sessions.json"))
        for sess in s["sessions"]:
            msgs = [{"role": "system", "content": s["system"]}, {"role": "user", "content": sess["task"]}]
            for t in sess["turns"]:
                msgs = msgs + [{"role": "assistant", "content": t["assistant"]}, {"role": "user", "content": t["tool"]}]
                yield {"model": model, "messages": msgs, "max_tokens": 256, "temperature": 0}
    elif part == "agent":
        s = json.load(open(HERE / "requests" / "agent_session.json"))
        for t in s["turns"]:
            yield {
                **s["params"],
                "model": model,
                "messages": s["messages"][: t["messages"]],
                "max_tokens": t["max_tokens"],
            }
    else:
        for line in open(HERE / "requests" / f"{part}.jsonl", encoding="utf-8"):
            yield {**json.loads(line)["body"], "model": model}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    url, part = sys.argv[1].rstrip("/"), sys.argv[2]
    model = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "capy-flash"
    n = prompt = gen = 0
    t0 = time.time()
    for b in bodies(part, model):
        u = post(url, b)
        n += 1
        prompt += u["prompt_tokens"]
        gen += u["completion_tokens"]
    print(f"{part}: {n} requests, {prompt} prompt tokens, {gen} generated tokens, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
