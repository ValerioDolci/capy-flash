# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Teacher-forcing dump (tfdump/1) of the Muse Glimmer 1.5 CPU reference (glref.py) on one prompt.

  ref_dump.py --checkpoint DIR --mode ideal|floor|floor-a16|fp64 --prompt prompts/corto.json --out DUMP_DIR
              [--rows auto|all|SPEC] [--window 2048] [--rope neox|gptj] [--max-tokens N] [--threads N]

One forward over the whole sequence (layer by layer, weights streamed from the mmap). The output is a tfdump/1
directory (tools/ref_q4/tfdump.py), compared as is by tools/ref_q4/tf_compare.py:
  tokens.npy              int64 [T]
  logits.npy, rows.npy    FP32 [R, V] logits after x output_multiplier and the softcap, at the --rows positions
  token_logprobs.npy      FP32 [T-1] log p(tokens[t+1] | ..t), from the logits of every position
  hidden/embed.npy        FP32 [R, H] after the embedding norm
  hidden/L<ll>.npy        FP32 [R, H] output of block ll (the residual after the FFN), ll = 00 .. L-1
  hidden/final.npy        FP32 [R, H] after the final norm (input of the head)
  every hidden file has its <name>.rows.npy
  meta.json               format, producer (gl-ideal | gl-floor | gl-floor-a16 | gl-fp64), vllm, model, mode, prompt, window,
                          rope, v_absmax per layer, ppl, timings, environment, script commit
Row specs: "auto" (the last 512 positions and one every 64), "all", "a-b,c,..." (inclusive, a single c may be
negative = from the end), "last:N".
--window: keys a query sees on the sliding layers, itself included (2048 = vLLM; 2049 tests the other convention).
--rope gptj: interleaved pairs instead of NEOX halves (a check of the weight layout only).
--lora PEFT_DIR: with that adapter on the text layers (glref Lora), producer gl-<mode>+lora.
--gpu-noise TABLE --noise-seed N: a noise realization of the mode (glref gpu_noise), producer gl-<mode>+noise<N>.

Copied from tools/ref_ink/ref_dump.py @ 6c17e8fbb (row specs, one-forward dump, meta). What changes: the model is
glref.Model (no transformers, no hooks), per-block taps instead of per-visit ones, no routing, a prompt file input.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "ref_q4"))
import glref  # noqa: E402
import tfdump  # noqa: E402

PRODUCERS = {"ideal": "gl-ideal", "floor": "gl-floor", "floor-a16": "gl-floor-a16", "fp64": "gl-fp64"}


def parse_rows(spec, n):
    if spec == "auto":
        return glref.auto_rows(n)
    if spec == "all":
        return list(range(n))
    if spec.startswith("last:"):
        return list(range(max(0, n - int(spec[5:])), n))
    rows = set()
    for part in spec.split(","):
        if "-" in part[1:]:
            a, b = map(int, part.split("-"))
            rows.update(range(a, min(b, n - 1) + 1))
        else:
            rows.add(int(part) % n)
    return sorted(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mode", required=True, choices=glref.MODES)
    p.add_argument("--prompt", required=True, help="prompts/<id>.json (glref.py prompts)")
    p.add_argument("--out", required=True)
    p.add_argument("--rows", default="auto")
    p.add_argument("--window", type=int, default=2048)
    p.add_argument("--rope", default="neox", choices=["neox", "gptj"])
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--no-hidden", action="store_true", help="logits and log-probabilities only")
    p.add_argument("--gpu-noise", help="sigma table (calib_sigma.py): GPU noise on the products (glref gpu_noise)")
    p.add_argument("--noise-seed", type=int, default=0)
    p.add_argument("--lora", help="PEFT adapter directory (glref Lora)")
    a = p.parse_args()
    threads = glref.set_threads(a.threads)
    ck = glref.Checkpoint(a.checkpoint)
    pid, ids = glref.load_prompt(a.prompt)
    if a.max_tokens:
        ids = ids[: a.max_tokens]
    n = len(ids)
    rows = parse_rows(a.rows, n)
    lora = glref.Lora(a.lora) if a.lora else None
    model = glref.Model(ck, a.mode, window=a.window, rope_style=a.rope, lora=lora)
    noise = None
    if a.gpu_noise:
        noise = {"table": a.gpu_noise, "sha256": glref.sha256_file(a.gpu_noise), "seed": a.noise_seed}
        model.set_gpu_noise(json.loads(Path(a.gpu_noise).read_text())["sigma"], a.noise_seed)
    taps = [] if a.no_hidden else ["embed", *(f"L{i:02d}" for i in range(model.L)), "final"]
    idt = torch.tensor(ids, dtype=torch.long)
    targets = torch.cat([idt[1:], torch.tensor([-1])])
    t0 = time.time()
    res = model.forward([{"seq": glref.Seq(), "ids": idt, "pos": torch.arange(n)}], taps, rows, targets)
    wall = time.time() - t0
    lp = res["logprobs"][:-1]
    meta = {
        "format": tfdump.FORMAT,
        "producer": PRODUCERS[a.mode] + ("+lora" if lora else "") + (f"+noise{a.noise_seed}" if noise else ""),
        "lora": a.lora,
        "gpu_noise": noise,
        "vllm": "wt-merge1212",
        "model": ck.model_id,
        "checkpoint": str(ck.path),
        "mode": a.mode,
        "prompt": pid,
        "tokens": n,
        "rows": len(rows),
        "window": a.window,
        "rope": a.rope,
        "v_absmax": [round(v, 4) for v in model.v_absmax],
        "ppl": math.exp(-float(lp.double().mean())) if n > 1 else None,
        "nll_mean": -float(lp.double().mean()) if n > 1 else None,
        "wall_s": round(wall, 1),
        "load_s": round(model.load_s, 1),
        "script": "tools/ref_gl/ref_dump.py @ " + glref.git_commit(),
        "env": glref.env_info(),
        "threads": threads,
    }
    d = tfdump.Dump(ids, meta)
    d.put("logits", res["logits"].numpy(), rows)
    for name, arr in res["taps"].items():
        d.put("hidden." + name, arr.numpy(), rows)
    d.token_logprobs = lp.numpy()
    d.save(a.out)
    print(
        json.dumps({k: meta[k] for k in ("producer", "model", "prompt", "tokens", "rows", "ppl", "wall_s", "load_s")})
    )
    print("v_absmax", meta["v_absmax"])


if __name__ == "__main__":
    main()
