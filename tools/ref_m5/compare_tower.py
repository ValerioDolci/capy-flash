#!/usr/bin/env python3
"""Reference vs engine tower.

  compare_tower.py export REF.pt DIR      writes DIR/NAME.f32 + NAME.json (preprocessed pixels)
  compare_tower.py compare REF.pt DIR     compares DIR/NAME.<stage>.bf16 from ninfer_mistral5_vision_driver

The engine keeps patches in merge-block order; the reference's raster-order intermediates are
permuted before comparing. Reports relative L2, worst per-token cosine and max abs error."""

import json
import os
import sys

import numpy as np
import torch


def name_of(path):
    return os.path.splitext(os.path.basename(path))[0]


def block_order(rows, cols):
    order = []
    for br in range(rows // 2):
        for bc in range(cols // 2):
            for inner in range(4):
                order.append((2 * br + inner // 2) * cols + 2 * bc + inner % 2)
    return torch.tensor(order)


def load_bf16(path, ne0, ne1):
    raw = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(raw.view(np.float32).reshape(ne1, ne0).copy())  # [tokens, features]


def stats(label, got, ref):
    got, ref = got.double(), ref.double()
    rel = (got - ref).norm() / ref.norm()
    cos = torch.nn.functional.cosine_similarity(got, ref, dim=1)
    print(
        f"  {label:12s} rel_l2 {rel:.2e}  min_cos {cos.min():.6f}  mean_cos {cos.mean():.6f}  "
        f"max_abs {(got - ref).abs().max():.3e}  ref_rms {ref.pow(2).mean().sqrt():.3e}"
    )
    return float(rel)


def main():
    mode, ref_path, d = sys.argv[1:4]
    res = torch.load(ref_path, weights_only=False)
    if mode == "export":
        os.makedirs(d, exist_ok=True)
        for r in res:
            px = r["pixels"].float().contiguous()
            px.numpy().astype(np.float32).tofile(os.path.join(d, name_of(r["path"]) + ".f32"))
            json.dump(
                {"height": px.shape[1], "width": px.shape[2]}, open(os.path.join(d, name_of(r["path"]) + ".json"), "w")
            )
        print("exported", len(res))
        return
    report = json.load(open(os.path.join(d, "report.json")))
    worst = 0.0
    for r in res:
        name = name_of(r["path"])
        info = report[name]
        rows, cols = info["rows"], info["cols"]
        print(f"{name}: {rows}x{cols} patches, encode {info['encode_ms']:.1f} ms")
        taps = info["taps"]
        get = lambda stage: load_bf16(os.path.join(d, f"{name}.{stage}.bf16"), *taps[stage])
        if r["dump"]:
            order = block_order(rows, cols)
            stages = ["patch_embed", "ln_pre"] + sorted(
                [k for k in taps if k.startswith("block")], key=lambda k: int(k[5:])
            )
            for stage in stages:
                if stage in r["dump"]:
                    stats(stage, get(stage), r["dump"][stage][order])
            stats("merged", get("merged"), r["dump"]["merged"])
        worst = max(worst, stats("output", get("output"), r["embeddings"]))
    print(f"WORST output rel_l2 {worst:.2e}")


if __name__ == "__main__":
    main()
