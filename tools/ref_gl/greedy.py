# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Greedy references of Muse Glimmer 1.5 with the CPU reference (glref.py), all prompts decoded together.

  greedy.py --checkpoint DIR --mode ideal|floor --prompts prompts/corto.json prompts/tool.json ... --out greedy/
            [--max-new-tokens 256] [--threads N] [--tokenizer DIR]

The prompts are prefilled together (one segment each, every sequence with its own KV cache), then decoded one token
per sequence and step, greedy (argmax of the logits after the softcap; ties go to the lowest id), until a stop id
(200001, 200008) or --max-new-tokens. Per prompt, OUT/<id>.json holds one entry per mode (the file is updated, so the
floor and the ideal of a case live together): prompt ids, generated ids, decoded text (special tokens kept), stop
reason, per step the top-1 id and logit, the top-2 id and logit and their margin (near-ties tell where an engine may
legitimately diverge), timings and the producer.

Copied from tools/ref_ink/greedy.py @ 6c17e8fbb (record layout, margins, timings). What changes: glref.Model with
its own batched KV-cache decode instead of transformers generate(); no images; one file per case with a key per mode.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glref  # noqa: E402


def top2(row):
    v, i = torch.topk(row, 2)
    return int(i[0]), float(v[0]), int(i[1]), float(v[1])


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", required=True, choices=["ideal", "floor"])
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--tokenizer", help="directory with tokenizer.json (default: the checkpoint)")
    a = p.parse_args()
    threads = glref.set_threads(a.threads)
    ck = glref.Checkpoint(a.checkpoint)
    tok = glref.tokenizer(a.tokenizer or a.checkpoint)
    model = glref.Model(ck, a.mode)
    cases = []
    for path in a.prompts:
        pid, ids = glref.load_prompt(path)
        cases.append({"id": pid, "prompt_ids": ids, "seq": glref.Seq(), "gen": [], "steps": [], "stop": None})
    t0 = time.time()
    segs = [
        {"seq": c["seq"], "ids": torch.tensor(c["prompt_ids"]), "pos": torch.arange(len(c["prompt_ids"]))}
        for c in cases
    ]
    res = model.forward(segs)
    prefill_s = time.time() - t0
    active = list(range(len(cases)))
    logits = {i: res["logits"][j] for j, i in enumerate(active)}
    step_s = []
    while active:
        for i in active:
            c = cases[i]
            t1, v1, t2, v2 = top2(logits[i])
            c["gen"].append(t1)
            c["steps"].append({"id": t1, "logit": v1, "top2_id": t2, "top2_logit": v2, "margin": v1 - v2})
            if t1 in glref.STOP_IDS:
                c["stop"] = "stop_id"
            elif len(c["gen"]) >= a.max_new_tokens:
                c["stop"] = "max_new_tokens"
        active = [i for i in active if cases[i]["stop"] is None]
        if not active:
            break
        t1 = time.time()
        segs = []
        for i in active:
            c = cases[i]
            n = len(c["prompt_ids"]) + len(c["gen"]) - 1
            segs.append({"seq": c["seq"], "ids": torch.tensor([c["gen"][-1]]), "pos": torch.tensor([n])})
        res = model.forward(segs)
        logits = {i: res["logits"][j] for j, i in enumerate(active)}
        step_s.append(time.time() - t1)
        print(f"step {len(step_s)} active {len(active)} {step_s[-1]:.1f} s", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in cases:
        f = out / f"{c['id']}.json"
        rec = json.loads(f.read_text()) if f.exists() else {"id": c["id"]}
        rec[a.mode] = {
            "producer": f"gl-{a.mode}",
            "model": ck.model_id,
            "checkpoint": str(ck.path),
            "script": "tools/ref_gl/greedy.py @ " + glref.git_commit(),
            "prompt_ids": c["prompt_ids"],
            "generated_ids": c["gen"],
            "text": tok.decode(c["gen"], skip_special_tokens=False),
            "stop": c["stop"],
            "steps": c["steps"],
            "min_margin": min(s["margin"] for s in c["steps"]),
            "prefill_s": round(prefill_s, 1),
            "decode_s_mean": round(sum(step_s) / max(len(step_s), 1), 2),
            "threads": threads,
            "env": glref.env_info(),
        }
        f.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
        print(c["id"], a.mode, len(c["gen"]), c["stop"], repr(rec[a.mode]["text"][:300]))


if __name__ == "__main__":
    main()
