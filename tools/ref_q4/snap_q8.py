# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Snap a synthetic Qwen4 checkpoint onto the grids of the Flash-Next recipe's dense formats.

qwen3_8_flash_next_nvfp4 stores every dense projection (attention, QSA indexer, GDN, shared expert,
hyper-connection mixers, PLE key|value, MTP stem) and the token embedding as Q8 (grouped_absmax,
q8_g32_fp16) and the output head as Q6 (q6_g64_fp16). On random weights that rounding alone moves
logits by more than the comparison profiles allow, and the FP64 oracle (ref_dump.py --impl fp64) reads
the unrounded BF16 values, so it cannot tell a kernel bug from rounding. This tool rewrites those
tensors so that the conversion is lossless: the oracle on the snapped checkpoint sees exactly the
weights the engine decodes (as snap_nvfp4.py does for qwen4_nvfp4).

Each group of a format's group size along K gets a power-of-two scale s with absmax / qmax <= s and
integer codes, its largest-magnitude element at +-qmax: then absmax / qmax = s exactly, s is exact in
binary16, round(w / s) gives the codes back, and code * s is exact in BF16 (|code| <= 127). The tool
checks the claim with the converter's own quantize_matrix on every snapped matrix. Routers, the shared
expert gate, routed experts, norms, convolutions, the n-gram table and vectors are copied unchanged.

  snap_q8.py --checkpoint IN_DIR --out OUT_DIR

OUT_DIR gets every non-safetensors file of IN_DIR copied and the shards rewritten (same index).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.artifact.formats import get_format  # noqa: E402
from tools.convert.quantization.groupwise import quantize_matrix  # noqa: E402

Q8, Q6 = "q8_g32_fp16", "q6_g64_fp16"
# Two-dimensional tensors the recipe does not store Q8/Q6.
KEPT = (".mlp.gate.weight", ".mlp.shared_expert_gate.weight")


def target(name: str, w: torch.Tensor) -> str | None:
    if w.dim() != 2 or not w.dtype.is_floating_point or w.dtype == torch.float8_e4m3fn:
        return None
    if name == "lm_head.weight":
        return Q6
    if ".mlp.experts." in name or name.endswith(KEPT) or "norm" in name or "ngram" in name:
        return None
    return Q8


def snap(w: torch.Tensor, fmt: str) -> torch.Tensor:
    spec = get_format(fmt)
    n, k = w.shape
    if k % spec.group_size:
        raise ValueError(f"K = {k} is not a multiple of {spec.group_size}")
    g = w.to(torch.float32).reshape(n, k // spec.group_size, spec.group_size)
    absmax = g.abs().amax(-1, keepdim=True).clamp_min(2.0**-14 * spec.qmax)
    scale = torch.exp2(torch.ceil(torch.log2(absmax / spec.qmax)))
    code = torch.clamp(torch.round(g / scale), -spec.qmax, spec.qmax)
    lead = g.abs().argmax(-1, keepdim=True)
    sign = torch.where(torch.gather(g, -1, lead) < 0, -1.0, 1.0)
    code.scatter_(-1, lead, sign * spec.qmax)
    return (code * scale).reshape(n, k)


def check(name: str, snapped: torch.Tensor, fmt: str) -> None:
    if not torch.equal(snapped.to(torch.bfloat16).to(torch.float32), snapped):
        raise RuntimeError(f"{name}: snapped values are not BF16-exact")
    # Row halves too: the recipe's parents can be row subsets of one HF matrix (tp 2 shards).
    for rows in (slice(None), slice(0, snapped.shape[0] // 2)):
        part = snapped[rows]
        encoded = quantize_matrix(part, fmt, device="cpu")
        decoded = (encoded.codes.to(torch.float32) * encoded.scales.to(torch.float32)[..., None]).reshape(part.shape)
        if not torch.equal(decoded, part):
            raise RuntimeError(f"{name}: grouped_absmax does not reproduce the snapped values")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    shards = sorted(args.checkpoint.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"{args.checkpoint}: no safetensors shards")
    args.out.mkdir(parents=True, exist_ok=True)
    for item in args.checkpoint.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, args.out / item.name)
    counts = {Q8: 0, Q6: 0}
    for shard in shards:
        tensors = load_file(shard)
        for name, w in tensors.items():
            fmt = target(name, w)
            if fmt is None:
                continue
            snapped = snap(w, fmt)
            check(name, snapped, fmt)
            tensors[name] = snapped.to(w.dtype)
            counts[fmt] += 1
        save_file(tensors, args.out / shard.name, metadata={"format": "pt"})
    if counts[Q8] == 0 or counts[Q6] == 0:
        raise SystemExit(f"nothing snapped onto one of the grids: {counts}")
    (args.out / "snap_q8.json").write_text(json.dumps({"source": str(args.checkpoint), "matrices": counts}) + "\n")
    print(f"snapped {counts[Q8]} Q8 and {counts[Q6]} Q6 matrices -> {args.out}")


if __name__ == "__main__":
    main()
