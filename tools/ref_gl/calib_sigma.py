# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""sigma table of the GPU noise (glref gpu_noise) of Muse Glimmer 1.5 from the engine's op-local measurements.

  calib_sigma.py --out sigma.json [--attention VEC:RATE ...] [--head VEC:REL --checkpoint DIR] [--linear TAPS ...]
                 [--assume KIND=SIGMA ...] [--assume-note TEXT]
  calib_sigma.py --selftest --ops DIR --checkpoint NVFP4_DIR

Method of the NemoChonk calibration (dev/m5/logs/T5c/scripts/calib_sigma.py): for an op whose output the engine rounds
to BF16, the engine's flip rate is the fraction of its outputs that differ from BF16_RNE of the FP64 formula on the
same inputs, pooled over the measurements of a kind; sigma is the relative Gaussian noise on the FP32 result
(1 + sigma * N(0,1)) that gives the same pooled flip rate (bisection, 28 steps, fixed seed). For an op with an FP32
output (the head, CappedF32) sigma is the relative noise that gives the engine's relative L2 error against FP64 (as
the NemoChonk experts).
  --attention  ops/<local|global>_attention_lXX/<case>.safetensors:RATE, RATE = the engine's flip rate on that vector
               against out.a (from the Op test); y = ref.a_fp64; kind attn:local | attn:global from the op name.
  --head       ops/head/<case>.safetensors:REL, REL = the engine's relative L2 of its CappedF32 logits against
               out.logits; y = W x in FP64, the softcap after the noise; kind head:<K>.
  --linear     engine taps of one linear, a safetensors file with in.x BF16 [T, K] (for act a4 also in.xq FP32, the
               engine's dequantized activation), out.y BF16 [T, N] and metadata weights (JSON list of checkpoint
               prefixes, concatenated by rows), rows [r0, r1] and cols [c0, c1] of that concatenation (a rank's shard),
               act a16 | a4; exact = BF16_RNE(FP64 of xq or x times the decoded NVFP4 rows); kind nvfp4:<act>:<c1-c0>.
  --assume     KIND=SIGMA for kinds without engine data, recorded under "assumed" with --assume-note.
  --selftest   simulates engine measurements with a known sigma (attention, head, a linear) and checks the
               bisection recovers it within 10 %.
Copied from dev/m5/logs/T5c/scripts/calib_sigma.py (pooled flips per kind, bisection, relative error for FP32
outputs); the kinds, inputs and the head case are those of this model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glref  # noqa: E402

D, F32 = torch.float64, torch.float32


def bf(x):
    return x.to(torch.bfloat16).to(x.dtype)


def bisect_flips(ys, target, gen, hi=0.05, steps=28):
    """sigma whose noise flips the BF16 rounding of the FP32 results ys at the pooled rate target."""
    tot = sum(y.numel() for y in ys)
    lo = 0.0
    for _ in range(steps):
        s = (lo + hi) / 2
        fl = sum(int((bf(y * (1 + s * torch.randn(y.shape, generator=gen))) != bf(y)).sum()) for y in ys) / tot
        lo, hi = (s, hi) if fl < target else (lo, s)
    return (lo + hi) / 2


def bisect_rel(zs, post, target, gen, hi=1e-3, steps=28):
    """sigma whose noise on the FP64 products zs gives post() a pooled relative L2 error target."""
    lo = 0.0
    ref = [post(z) for z in zs]
    den = sum(float(r.pow(2).sum()) for r in ref) ** 0.5
    for _ in range(steps):
        s = (lo + hi) / 2
        num = sum(
            float((post(z * (1 + s * torch.randn(z.shape, generator=gen, dtype=D))) - r).pow(2).sum())
            for z, r in zip(zs, ref)
        )
        lo, hi = (s, hi) if num**0.5 / den < target else (lo, s)
    return (lo + hi) / 2


def load(path):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, f.metadata() or {}


def head_products(ck, x):
    m = glref.Matrix(ck, "lm_head")
    z = torch.empty(x.shape[0], m.n, dtype=D)
    for c0 in range(0, m.n, 8192):
        c1 = min(m.n, c0 + 8192)
        z[:, c0:c1] = x.double() @ m.rows(c0, c1, D).T
    return z


def capped(cfg):
    mult, cap = cfg["output_multiplier"], cfg["final_logit_softcapping"]
    return lambda z: cap * torch.tanh(z * mult / cap)


def linear_rows(ck, meta):
    prefixes = json.loads(meta["weights"])
    (r0, r1), (c0, c1) = json.loads(meta["rows"]), json.loads(meta["cols"])
    w = torch.cat([glref.Matrix(ck, p).rows(0, glref.Matrix(ck, p).n, D) for p in prefixes])
    return w[r0:r1, c0:c1]


def linear_item(ck, path):
    t, meta = load(path)
    act = meta.get("act", "a16")
    x = (t["in.xq"] if act == "a4" else t["in.x"]).double()
    w = linear_rows(ck, meta)
    exact = bf(x @ w.T)
    y = (x.float() @ w.float().T).float()
    out = t["out.y"].double()
    return f"nvfp4:{act}:{w.shape[1]}", y, int((out != exact).sum()), out.numel()


def calibrate(a):
    gen = torch.Generator().manual_seed(1234)
    sigma, measured = {}, {}
    pools = {}  # kind -> [(y FP32, engine flips, elements, source)]
    for spec in a.attention:
        path, rate = spec.rsplit(":", 1)
        t, _ = load(path)
        kind = "attn:local" if "local_attention" in path else "attn:global"
        y = t["ref.a_fp64"].float()
        pools.setdefault(kind, []).append((y, float(rate) * y.numel(), y.numel(), f"{path} rate {rate}"))
    ck = glref.Checkpoint(a.checkpoint) if a.checkpoint else None
    for path in a.linear:
        kind, y, flips, n = linear_item(ck, path)
        pools.setdefault(kind, []).append((y, flips, n, path))
    for kind, items in sorted(pools.items()):
        target = sum(f for _, f, _, _ in items) / sum(n for _, _, n, _ in items)
        sigma[kind] = bisect_flips([y for y, _, _, _ in items], target, gen)
        measured[kind] = {"flip_rate": target, "sources": [s for _, _, _, s in items]}
        print(f"{kind:<16} engine flips {target:.5f} -> sigma {sigma[kind]:.3e}", flush=True)
    for spec in a.head:
        path, rel = spec.rsplit(":", 1)
        t, _ = load(path)
        x = t["in.x"].float()
        z = head_products(ck, x)
        kind = f"head:{x.shape[1]}"
        sigma[kind] = bisect_rel([z], capped(ck.cfg), float(rel), gen)
        measured[kind] = {"rel_l2": float(rel), "sources": [path]}
        print(f"{kind:<16} engine rel {float(rel):.3e} -> sigma {sigma[kind]:.3e}", flush=True)
    assumed = {}
    for spec in a.assume:
        kind, val = spec.split("=")
        if kind in sigma:
            raise SystemExit(f"{kind}: measured and assumed")
        sigma[kind] = assumed[kind] = float(val)
    return {"sigma": sigma, "measured": measured, "assumed": assumed, "assumed_note": a.assume_note}


def selftest(a):
    gen = torch.Generator().manual_seed(99)
    ops = Path(a.ops)
    ok = True
    t, _ = load(ops / "local_attention_l00" / "corto.safetensors")
    y = t["ref.a_fp64"].float()
    for s0 in (3e-3, 3e-5):
        eng = bf(y * (1 + s0 * torch.randn(y.shape, generator=gen)))
        rate = float((eng != bf(y)).double().mean())
        got = bisect_flips([y], rate, torch.Generator().manual_seed(1234))
        ok &= abs(got / s0 - 1) < 0.1
        print(f"selftest attention sigma {s0:.1e}: rate {rate:.5f} -> {got:.3e}")
    ck = glref.Checkpoint(a.checkpoint)
    t, _ = load(ops / "head" / "corto.safetensors")
    z = head_products(ck, t["in.x"][:8].float())
    post = capped(ck.cfg)
    s0 = 3e-6
    rel = float((post(z * (1 + s0 * torch.randn(z.shape, generator=gen, dtype=D))) - post(z)).norm() / post(z).norm())
    got = bisect_rel([z], post, rel, torch.Generator().manual_seed(1234))
    ok &= abs(got / s0 - 1) < 0.1
    print(f"selftest head sigma {s0:.1e}: rel {rel:.3e} -> {got:.3e}")
    t, _ = load(ops / "ffn_a4_l00" / "corto.safetensors")
    b = glref.P + "layers.0.mlp."
    meta = {
        "weights": json.dumps([b + "gate_proj", b + "up_proj"]),
        "rows": "[0, 1024]",
        "cols": "[0, 6656]",
        "act": "a4",
    }
    w = linear_rows(ck, meta)
    xq = t["ref.h_quant"].double()
    s0 = 1e-5
    y = xq @ w.T
    fake = {
        "in.x": t["in.h"],
        "in.xq": t["ref.h_quant"],
        "out.y": bf((y * (1 + s0 * torch.randn(y.shape, generator=gen, dtype=D))).float()),
    }
    path = Path("/tmp") / "calib_sigma_selftest.safetensors"
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in fake.items()}, str(path), metadata=meta)
    kind, yl, flips, n = linear_item(ck, path)
    got = bisect_flips([yl], flips / n, torch.Generator().manual_seed(1234))
    ok &= abs(got / s0 - 1) < 0.1 and kind == "nvfp4:a4:6656"
    print(f"selftest linear {kind} sigma {s0:.1e}: rate {flips / n:.5f} -> {got:.3e}")
    print("selftest", "PASS" if ok else "FAIL")
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out")
    p.add_argument("--attention", nargs="*", default=[])
    p.add_argument("--head", nargs="*", default=[])
    p.add_argument("--linear", nargs="*", default=[])
    p.add_argument("--assume", nargs="*", default=[])
    p.add_argument("--assume-note", default="")
    p.add_argument("--checkpoint", help="NVFP4 checkpoint (head and linear measurements, selftest)")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--ops", help="ops/ directory of the reference (selftest)")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    glref.set_threads(a.threads)
    if a.selftest:
        sys.exit(0 if selftest(a) else 1)
    table = calibrate(a)
    table["method"] = (
        "BF16 outputs: the engine's pooled flip rate per kind against BF16_RNE(FP64), sigma = relative Gaussian noise "
        "on the FP32 result giving that rate (bisection); FP32 outputs: the engine's relative L2 against FP64"
    )
    table["script"] = "tools/ref_gl/calib_sigma.py @ " + glref.git_commit()
    Path(a.out).write_text(json.dumps(table, indent=1) + "\n")
    print("written", a.out)


if __name__ == "__main__":
    main()
