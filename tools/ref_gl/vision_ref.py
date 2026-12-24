#!/usr/bin/env python3
"""Reference of Muse Glimmer 1.5's image tower, for checking capy-flash.

  vision_ref.py patches CHECKPOINT IMAGE... --out DIR
      the official image processor (transformers with torchvision): DIR/NAME.f32, the image's patch
      rows [P, 1176] in raster order, DIR/NAME.bf16 the same rounded to BF16, and DIR/NAME.json,
      {"grid": [rows, columns]}
  vision_ref.py tower CHECKPOINT DIR --out DIR2 --dtype fp32|bf16 [--device D] [--blocks I,...]
      the official tower, adapter, projection and output norm on every image of DIR: one
      DIR2/NAME.pt per image with its stages (patch_embed, pre_norm, block<i>, merged, output) in
      raster order, and the embeddings' relative distance printed by compare
  vision_ref.py compare FP32DIR BF16DIR ENGINEDIR
      relative L2 distances from FP32 of the reference in BF16 and of the stages
      ninfer_glimmer_vision_driver wrote in ENGINEDIR/NAME/, and their ratio

The position table is read by (row, column), as the 1.5 checkpoint's use_ij_pos_encoding asks:
`tower` refuses a transformers whose patch embedder swaps the axes (the 1.0 convention), which
gives other embeddings on every image that is not square.
"""

import argparse
import inspect
import json
import re
from pathlib import Path

import numpy as np
import torch

PREFIXES = {
    "vision_tower": "model.vision_tower.",
    "vision_adapter": "model.vision_adapter.",
    "vision_projection": "model.vision_projection.",
}


def bf16_words(values):
    """FP32 to the nearest BF16 (ties to even) as uint16 words."""
    return torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)


def patches(a):
    from PIL import Image
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor

    processor = MuseGlimmerImageProcessor.from_pretrained(a.checkpoint)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in map(Path, a.images):
        batch = processor(images=[Image.open(path)], return_tensors="pt")
        rows = batch["pixel_values"].numpy().astype(np.float32)
        _, height, width = batch["image_grid_thw"][0].tolist()
        assert rows.shape == (height * width, 1176), rows.shape
        rows.tofile(out / f"{path.stem}.f32")
        bf16_words(rows).tofile(out / f"{path.stem}.bf16")
        (out / f"{path.stem}.json").write_text(json.dumps({"grid": [height, width]}))
        print(f"{path.name}: {height}x{width} patches, {height * width // 4} tokens")


def tower_state(checkpoint):
    """The tower's tensors by module, read through the checkpoint's index."""
    from safetensors import safe_open

    weight_map = json.loads((Path(checkpoint) / "model.safetensors.index.json").read_text())["weight_map"]
    state = {name: {} for name in PREFIXES}
    for shard in sorted({f for k, f in weight_map.items() if k.startswith(tuple(PREFIXES.values()))}):
        with safe_open(Path(checkpoint) / shard, "pt") as f:
            for key in f.keys():
                for name, prefix in PREFIXES.items():
                    if key.startswith(prefix):
                        state[name][key[len(prefix) :]] = f.get_tensor(key)
    return state


def tower(a):
    from transformers import AutoConfig
    from transformers.models.muse_glimmer import modeling_muse_glimmer as m

    if re.search(r"grid_thw\[:, \[0, 2, 1\]\]", inspect.getsource(m.MuseGlimmerVisionPatchEmbedder.forward)):
        raise SystemExit("this transformers reads the position table by (column, row): wrong for 1.5")
    config = AutoConfig.from_pretrained(a.checkpoint)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[a.dtype]
    config.vision_config._attn_implementation = "sdpa"
    modules = {
        "vision_tower": m.MuseGlimmerVisionModel(config.vision_config),
        "vision_adapter": m.MuseGlimmerVisionAdapter(config),
        "vision_projection": torch.nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False),
    }
    for name, tensors in tower_state(a.checkpoint).items():
        modules[name].load_state_dict(tensors)
        modules[name].to(a.device, dtype).eval()
    norm = m.MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)
    net = modules["vision_tower"]

    # Block outputs are in the tower's window order: back to raster with its own index.
    stages, window = {}, {}
    original = m.get_vision_window_index

    def window_index(*args, **kwargs):
        index, lengths = original(*args, **kwargs)
        window["back"] = torch.argsort(index)
        return index, lengths

    m.get_vision_window_index = window_index

    def keep(name, raster):
        def hook(_, __, value):
            value = value[window["back"].to(value.device)] if raster else value
            stages[name] = value.float().cpu()

        return hook

    net.patch_embedder.register_forward_hook(keep("patch_embed", False))
    net.ln_pre.register_forward_hook(keep("pre_norm", False))
    blocks = [int(b) for b in a.blocks.split(",") if b]
    for b in blocks:
        net.layers[b].register_forward_hook(keep(f"block{b}", True))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(Path(a.patches).glob("*.json")):
        height, width = json.loads(path.read_text())["grid"]
        pixels = torch.from_numpy(np.fromfile(path.with_suffix(".f32"), np.float32).reshape(-1, 1176))
        with torch.no_grad():
            grid = torch.tensor([[1, height, width]], device=a.device)
            merged = net(pixels.to(a.device, dtype), grid).last_hidden_state
            value = norm(modules["vision_projection"](modules["vision_adapter"](merged)))
        stages["merged"] = merged.float().cpu()
        stages["output"] = value.float().cpu()
        torch.save(dict(stages), out / f"{path.stem}.pt")
        print(f"{path.stem}: {height}x{width}, output rms {stages['output'].pow(2).mean().sqrt():.4f}", flush=True)


def engine_stage(path, like):
    words = np.fromfile(path, np.uint16).astype(np.uint32) << 16
    value = torch.from_numpy(words.view(np.float32).copy()).view(like.shape[0], -1)
    if path.stem == "merged":
        # The engine keeps a token's four patches one after the other, the reference interleaves
        # them by feature.
        value = value.view(value.shape[0], 4, -1).permute(0, 2, 1).reshape(value.shape[0], -1)
    return value


def distance(got, want):
    return float((got.double() - want.double()).norm() / want.double().norm())


def compare(a):
    ratios = []
    for path in sorted(Path(a.fp32).glob("*.pt")):
        fp32, bf16 = torch.load(path), torch.load(Path(a.bf16) / path.name)
        print(path.stem)
        for stage, want in fp32.items():
            file = Path(a.engine) / path.stem / f"{stage}.bf16"
            if not file.exists():
                continue
            got = engine_stage(file, want)
            ours, floor = distance(got, want), distance(bf16[stage], want)
            cosine = torch.nn.functional.cosine_similarity(got.double(), want.double(), dim=1)
            print(
                f"  {stage:12s} engine {ours:.3e}  reference bf16 {floor:.3e}  ratio {ours / floor:.3f}  "
                f"worst row cosine {float(cosine.min()):.6f}"
            )
            if stage == "output":
                ratios.append(ours / floor)
    print(f"output: {len(ratios)} images, ratio mean {np.mean(ratios):.3f}, worst {max(ratios):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("patches")
    p.add_argument("checkpoint")
    p.add_argument("images", nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("tower")
    p.add_argument("checkpoint")
    p.add_argument("patches")
    p.add_argument("--out", required=True)
    p.add_argument("--dtype", choices=("fp32", "bf16"), required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--blocks", default="0,3,12,24,36,49")
    p = sub.add_parser("compare")
    p.add_argument("fp32")
    p.add_argument("bf16")
    p.add_argument("engine")
    a = ap.parse_args()
    {"patches": patches, "tower": tower, "compare": compare}[a.mode](a)


if __name__ == "__main__":
    main()
