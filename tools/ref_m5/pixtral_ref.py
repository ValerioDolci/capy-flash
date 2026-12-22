#!/usr/bin/env python3
"""Reference of NemoChonk Nano's (Mistral 5) vision tower, for checking capy-flash.

Follows vLLM's Mistral-format Pixtral (vllm/model_executor/models/pixtral.py @ ca8a384c: VisionTransformer,
PatchMerger, VisionLanguageAdapter, precompute_freqs_cis_2d) and mistral_common's ImageEncoder
(tokens/tokenizers/image.py), with the checkpoint's params.json vision_encoder:
  hidden 2048, 30 layers, 16 heads (head_dim 128), MLP 6144 (SwiGLU w1/w3 -> w2), patch 14, max image 1540,
  2D RoPE theta 1e4, RMSNorm eps 1e-5, pre-projector RMSNorm, 2x2 patch merge, adapter without bias with
  GELU (tanh approximation, params.json projector_gelu_tanh_approximate).
Computation in float32 from the BF16 weights (CPU).

Usage:
  pixtral_ref.py CHECKPOINT_DIR IMAGE [IMAGE ...] --out OUT.pt [--dump] [--bf16]
CHECKPOINT_DIR is the release (params.json, consolidated.safetensors.index.json and its shards) or a directory with
params.json and a vision.safetensors holding the tower's tensors. OUT.pt stores per image: the preprocessed pixels (C,H,W),
the token grid (w_tok, h_tok), the image's token ids, and the embeddings (n_img_tokens, 3072); with --dump also
intermediates of the first image (patch embeddings, after ln_pre, after block 0, after the last block, merged).
"""

import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
IMG, IMG_BREAK, IMG_END = 10, 12, 13
EPS = 1e-5


def to_rgb(image):
    if image.mode == "RGB":
        return image
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    bg = Image.new("RGBA", image.size, "WHITE")
    bg.paste(image, (0, 0), image)
    return bg.convert("RGB")


def preprocess(path, patch, merge, max_size):
    image = Image.open(path)
    w, h = image.size
    ratio = max(h / max_size, w / max_size)
    if ratio > 1:
        w = max(round(w / ratio), 1)
        h = max(round(h / ratio), 1)
    cell = patch * merge
    w_tok = (w - 1) // cell + 1
    h_tok = (h - 1) // cell + 1
    tokens = ([IMG] * w_tok + [IMG_BREAK]) * h_tok
    tokens[-1] = IMG_END
    arr = cv2.resize(
        np.array(to_rgb(image), dtype=np.float32), (w_tok * cell, h_tok * cell), interpolation=cv2.INTER_AREA
    )
    arr = arr / np.float32(255.0)
    arr = (arr - np.asarray(MEAN, np.float32)) / np.asarray(STD, np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()), (w_tok, h_tok), tokens


def rms(x, w):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(x.dtype)


def rope_tables(head_dim, rows, cols, theta):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))  # head_dim/2
    fh = torch.outer(torch.arange(rows).float(), freqs[::2])  # rows x head_dim/4
    fw = torch.outer(torch.arange(cols).float(), freqs[1::2])
    ang = torch.cat([fh[:, None, :].expand(rows, cols, -1), fw[None, :, :].expand(rows, cols, -1)], -1)
    return ang.reshape(rows * cols, head_dim // 2)  # angle of pair i for patch (r, c)


def rope(x, ang):
    # x: (N, heads, head_dim), pairs (2i, 2i+1) rotated by ang[:, i]
    n, hh, d = x.shape
    xr = x.reshape(n, hh, d // 2, 2)
    c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    a, b = xr[..., 0], xr[..., 1]
    a, b = a.float(), b.float()
    return torch.stack((a * c - b * s, a * s + b * c), -1).reshape(n, hh, d).to(x.dtype)


TOWER_PREFIXES = ("vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm.")


def load_tower(wdir):
    """The tower's tensors: from the release's shards through its index, else from vision.safetensors."""
    index = os.path.join(wdir, "consolidated.safetensors.index.json")
    if not os.path.isfile(index):
        return load_file(os.path.join(wdir, "vision.safetensors"))
    weight_map = json.load(open(index))["weight_map"]
    names = [k for k in weight_map if k.startswith(TOWER_PREFIXES)]
    tensors = {}
    for shard in sorted({weight_map[k] for k in names}):
        with safe_open(os.path.join(wdir, shard), "pt") as f:
            for k in names:
                if weight_map[k] == shard:
                    tensors[k] = f.get_tensor(k)
    return tensors


class Tower:
    def __init__(self, wdir, bf16=False):
        p = json.load(open(os.path.join(wdir, "params.json")))
        self.cfg = p["vision_encoder"]
        self.text_dim = p["dim"]
        self.dt = torch.bfloat16 if bf16 else torch.float32
        self.w = {k: v.to(self.dt) for k, v in load_tower(wdir).items()}

    def encode(self, pixels, dump=None):
        cfg, W = self.cfg, self.w
        P, D, H = cfg["patch_size"], cfg["hidden_size"], cfg["num_attention_heads"]
        hd = D // H
        C, Hp, Wp = pixels.shape
        rows, cols = Hp // P, Wp // P
        pixels = pixels.to(self.dt)
        patches = pixels.reshape(C, rows, P, cols, P).permute(1, 3, 0, 2, 4).reshape(rows * cols, C * P * P)
        conv = W["vision_encoder.patch_conv.weight"].reshape(D, -1)
        x = patches @ conv.t()
        if dump is not None:
            dump["patch_embed"] = x.clone()
        x = rms(x, W["vision_encoder.ln_pre.weight"])
        if dump is not None:
            dump["ln_pre"] = x.clone()
        ang = rope_tables(hd, rows, cols, cfg["rope_theta"])
        n = x.shape[0]
        for li in range(cfg["num_hidden_layers"]):
            pre = f"vision_encoder.transformer.layers.{li}."
            hN = rms(x, W[pre + "attention_norm.weight"])
            q = (hN @ W[pre + "attention.wq.weight"].t()).reshape(n, H, hd)
            k = (hN @ W[pre + "attention.wk.weight"].t()).reshape(n, H, hd)
            v = (hN @ W[pre + "attention.wv.weight"].t()).reshape(n, H, hd)
            q, k = rope(q, ang), rope(k, ang)
            att = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
            )  # (H, n, hd), not causal
            att = att.transpose(0, 1).reshape(n, D)
            x = x + att @ W[pre + "attention.wo.weight"].t()
            hN = rms(x, W[pre + "ffn_norm.weight"])
            g = (hN @ W[pre + "feed_forward.w1.weight"].t()).float()
            u = (hN @ W[pre + "feed_forward.w3.weight"].t()).float()
            x = x + ((torch.nn.functional.silu(g) * u).to(self.dt) @ W[pre + "feed_forward.w2.weight"].t())
            if dump is not None:
                dump[f"block{li}"] = x.clone()
        if cfg.get("add_pre_mm_projector_layer_norm"):
            x = rms(x, W["pre_mm_projector_norm.weight"])
        m = cfg["spatial_merge_size"]
        idx = torch.arange(rows * cols).reshape(rows // m, m, cols // m, m).permute(0, 2, 1, 3).reshape(-1, m * m)
        merged = x[idx].transpose(1, 2).reshape(idx.shape[0], -1)  # channel-major, like F.unfold
        merged = merged @ W["patch_merger.merging_layer.weight"].t()
        if dump is not None:
            dump["merged"] = merged.clone()
        approx = "tanh" if cfg.get("projector_gelu_tanh_approximate") else "none"
        y = torch.nn.functional.gelu(
            (merged @ W["vision_language_adapter.w_in.weight"].t()).float(), approximate=approx
        ).to(self.dt)
        return (y @ W["vision_language_adapter.w_out.weight"].t()).float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wdir")
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="BF16 weights and activations (as the engine)")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 8)
    tower = Tower(a.wdir, a.bf16)
    cfg = tower.cfg
    res = []
    for i, path in enumerate(a.images):
        pixels, grid, tokens = preprocess(path, cfg["patch_size"], cfg["spatial_merge_size"], cfg["max_image_size"])
        dump = {} if (a.dump and i == 0) else None
        with torch.no_grad():
            emb = tower.encode(pixels, dump)
        assert emb.shape[0] == grid[0] * grid[1], (emb.shape, grid)
        if dump is not None:
            dump = {k: v.float() for k, v in dump.items()}
        res.append(
            {"path": path, "pixels": pixels, "grid": grid, "tokens": tokens, "embeddings": emb.float(), "dump": dump}
        )
        print(
            f"{path}: grid {grid} -> {emb.shape[0]} image tokens ({len(tokens)} with breaks), "
            f"emb rms {emb.pow(2).mean().sqrt():.4f}",
            flush=True,
        )
    torch.save(res, a.out)


if __name__ == "__main__":
    main()
