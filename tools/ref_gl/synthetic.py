# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Synthetic Muse Glimmer 1.5 checkpoints in the ModelOpt NVFP4 format of the real artifact, from a fixed seed.

  synthetic.py --kind gls-8l       --source ~/models/muse-glimmer-1.5-30b-nvfp4           --out DIR [--seed 1234]
  synthetic.py --kind gls-bad      --source ~/models/muse-glimmer-1.5-30b-nvfp4           --out DIR [--seed 1234]
  synthetic.py --kind gls-8l-draft --source ~/models/muse-glimmer-1.5-30b-nvfp4-assistant --out DIR [--seed 1235]
  synthetic.py --kind gls-8l-lora                                                         --out DIR [--seed 1236]

gls-8l: the text model with 8 layers (layer_types [s, s, s, f] x 2, globals 3 and 7) at the real widths (H 6656,
F 19968, 32 / 2 heads of 128, vocabulary 202048), with the real tokenizer.json, tokenizer_config.json,
generation_config.json and chat_template.jinja, and the real config.json / hf_quant_config.json cut to 8 layers and to
the text modules (vision entries of quantized_layers dropped; vision_config and exclude_modules kept verbatim).
Tensor names, dtypes and shapes are those of the real file (lab dossier/glimmer/headers/nvfp4.txt):
  NVFP4  <m>.weight U8 [N, K/2] (two E2M1 codes per byte, even column in the low nibble), <m>.weight_scale F8_E4M3
         [N, K/16], <m>.weight_scale_2 F32 ([1] on attention, embedding and head, [] on the FFN), <m>.input_scale F32 []
         on mlp.{gate,up,down}_proj; represented value = e2m1 * e4m3 * weight_scale_2
  BF16   the four sandwich norms of every layer and the final norm
weight_scale_2 is equal inside [q, k, v, gate] and inside [gate, up]; input_scale is equal on gate and up and
different on down. Block scales cover the whole nonnegative finite E4M3 range: every code 0x00-0x7E (zero, the
subnormals, 448) occurs in every matrix, at fixed spread-out blocks and at a random 1/256 of the blocks, over typical
codes 0x50-0x64 (8-48). The E2M1 codes are uniform over all 16 (negative zero included).
gls-bad: gls-8l with two defects a converter must reject (listed in synthetic.json): layers.2.self_attn.v_proj has a
weight_scale_2 1.25 times that of q, k and gate; one block scale of layers.5.mlp.up_proj is the E4M3 NaN 0x7F.
gls-8l-draft: the DFlash2 drafter in the format of the real one (dossier/glimmer/headers/assistant.txt: 5 layers, W4A16
NVFP4 with weight_scale_2 F32 [] and no input_scale, BF16 norms with the weight as scale, qk-norms with weight,
dynamic-convolution kernels, candidate selector), real config.json with dflash_config.target_layer_ids [1, 2, 4, 5, 7]
and num_target_layers 8 (fc reads 5 x 6656 columns), hf_quant_config.json copied.
gls-8l-lora: a PEFT adapter for gls-8l (adapter_config.json, adapter_model.safetensors BF16) and the same adapter
converted for the engine (gls-8l.lora.ninfer): all eight projections of every layer but 5, which has only q and down, and
6, which has none. The ranks differ per projection (1 to 64) and the update is about LORA_GAIN times W x. It writes no
synthetic.json.
DIR/synthetic.json records kind, seed, knobs, defects and the sha256 of every file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import torch

TEXT_COPY = ["tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"]
P = "model.language_model."
H, F, D, HQ, HKV, V = 6656, 19968, 128, 32, 2, 202048
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
E2M1_RMS = math.sqrt(sum(v * v for v in E2M1) / 16)
SCALE_LO, SCALE_HI = 0x50, 0x64  # typical E4M3 block scales: 8 .. 48
SCALE_MAX_CODE = 0x7E  # 448, the largest finite E4M3FN
COVER_FRACTION = 256  # one block in COVER_FRACTION gets a code drawn over the whole range
# Standard deviations of the represented weights and the calibrated activation ranges (input_scale = amax / 2688).
KNOBS = {
    "norm_std": 0.3,  # sandwich norm weights w (gain 1 + w)
    "final_norm_std": 2.0,  # final norm weight (gain w, no offset)
    "head_std": 0.1,
    "embed_std": 1.0,
    "group_jitter": 0.1,  # weight_scale_2 times U(1 - j, 1 + j) per fused group
    "ffn_in_amax": 8.0,  # gate|up input amax behind input_scale, times U(0.8, 1.2) per layer
    "down_in_amax": 12.0,
    "draft_norm_std": 0.1,  # drafter norms 1 + N(0, s) (weight as scale)
    "conv_base_std": 0.3,
    "conv_proj_gain": 0.3,
    "codebook_std": 0.1,
}


# PEFT module -> rank, output and input features. LORA_GAIN: rms of the adapter's update over that of W x.
LORA_MODULES = {
    "self_attn.q_proj": (64, HQ * D, H),
    "self_attn.k_proj": (4, HKV * D, H),
    "self_attn.v_proj": (16, HKV * D, H),
    "self_attn.gate_proj": (3, HQ * D, H),
    "self_attn.o_proj": (1, H, HQ * D),
    "mlp.gate_proj": (16, F, H),
    "mlp.up_proj": (33, F, H),
    "mlp.down_proj": (8, H, F),
}
LORA_ALPHA, LORA_GAIN = 24, 0.5


class Gen:
    def __init__(self, seed):
        self.g = torch.Generator().manual_seed(seed)

    def normal(self, shape, std=1.0, mean=0.0):
        return torch.randn(shape, generator=self.g, dtype=torch.float64).mul_(std).add_(mean).float()

    def uniform(self, shape, lo, hi):
        return (torch.rand(shape, generator=self.g, dtype=torch.float64) * (hi - lo) + lo).float()

    def ints(self, shape, lo, hi, dtype=torch.int64):
        return torch.randint(lo, hi, shape, generator=self.g, dtype=dtype)


def e4m3_values(codes):
    return torch.tensor(codes, dtype=torch.uint8).view(torch.float8_e4m3fn).float()


TYPICAL_SCALE_RMS = float(e4m3_values(list(range(SCALE_LO, SCALE_HI + 1))).pow(2).mean().sqrt())


def block_scales(gen, rows, blocks):
    """U8 codes of the E4M3 block scales: typical codes, every code 0..0x7E at spread-out blocks, 1/256 at random."""
    sc = gen.ints((rows, blocks), SCALE_LO, SCALE_HI + 1, torch.uint8)
    flat = sc.view(-1)
    n = flat.numel()
    # unique positions: an indexed store with repeated indices keeps an unspecified one of the values
    cover = torch.unique(gen.ints((max(n // COVER_FRACTION, 1),), 0, n))
    flat[cover] = gen.ints((cover.numel(),), 0, SCALE_MAX_CODE + 1, torch.uint8)
    every = SCALE_MAX_CODE + 1
    stride = n // every
    fixed = torch.arange(every) * stride + gen.ints((every,), 0, stride)
    flat[fixed] = torch.arange(every, dtype=torch.uint8)
    return sc


def ws2_for(std):
    """The weight_scale_2 that gives represented values of standard deviation ~std with typical block scales."""
    return std / (E2M1_RMS * TYPICAL_SCALE_RMS)


def nvfp4(gen, rows, cols, ws2, ws2_shape):
    codes = gen.ints((rows, cols // 2), 0, 256, torch.uint8)
    scales = block_scales(gen, rows, cols // 16).view(torch.float8_e4m3fn)
    return {
        ".weight": codes,
        ".weight_scale": scales,
        ".weight_scale_2": torch.tensor(ws2, dtype=torch.float32).reshape(ws2_shape),
    }


def bf16(t):
    return t.to(torch.bfloat16).contiguous()


def cut_quant(q, layers):
    """quantized_layers restricted to the text modules of the first `layers` layers; every other key verbatim."""
    out = dict(q)
    kept = {}
    for name, spec in q["quantized_layers"].items():
        if name in ("lm_head", P + "embed_tokens"):
            kept[name] = spec
        elif name.startswith(P + "layers.") and int(name.split(".")[3]) < layers:
            kept[name] = spec
    out["quantized_layers"] = kept
    return out


def target_config(src, layers):
    cfg = json.loads((src / "config.json").read_text())
    t = cfg["text_config"]
    if t["layer_types"][:4] != ["sliding_attention"] * 3 + ["full_attention"]:
        raise ValueError("unexpected layer_types pattern in the source config")
    t["num_hidden_layers"] = layers
    t["layer_types"] = t["layer_types"][:4] * (layers // 4)
    t["layer_rope_theta"] = t["layer_rope_theta"][:4] * (layers // 4)
    cfg["quantization_config"] = cut_quant(cfg["quantization_config"], layers)
    hq = json.loads((src / "hf_quant_config.json").read_text())
    hq["quantization"] = cut_quant(hq["quantization"], layers)
    return cfg, hq


def target_tensors(gen, layers, bad):
    """{shard: {name: tensor}} and the defects; shard 1 = embedding + first half, 2 = second half, 3 = norm + head."""
    shards = {1: {}, 2: {}, 3: {}}
    defects = []
    emb_ws2 = ws2_for(KNOBS["embed_std"]) * float(gen.uniform((1,), 0.9, 1.1))
    for s, t in nvfp4(gen, V, H, emb_ws2, [1]).items():
        shards[1][P + "embed_tokens" + s] = t
    j = KNOBS["group_jitter"]
    for layer in range(layers):
        out = shards[1 if layer < layers // 2 else 2]
        base = f"{P}layers.{layer}."
        for n in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            out[base + n + ".weight"] = bf16(gen.normal((H,), KNOBS["norm_std"]))
        qkvg = ws2_for(1 / math.sqrt(H)) * float(gen.uniform((1,), 1 - j, 1 + j))
        for m, rows in (("q_proj", HQ * D), ("k_proj", HKV * D), ("v_proj", HKV * D), ("gate_proj", HQ * D)):
            ws2 = qkvg
            if bad and layer == 2 and m == "v_proj":
                ws2 = qkvg * 1.25
                defects.append({"tensor": base + "self_attn.v_proj.weight_scale_2", "what": "differs from q, k, gate"})
            for s, t in nvfp4(gen, rows, H, ws2, [1]).items():
                out[base + "self_attn." + m + s] = t
        o_ws2 = ws2_for(1 / math.sqrt(HQ * D)) * float(gen.uniform((1,), 1 - j, 1 + j))
        for s, t in nvfp4(gen, H, HQ * D, o_ws2, [1]).items():
            out[base + "self_attn.o_proj" + s] = t
        gu = ws2_for(1 / math.sqrt(H)) * float(gen.uniform((1,), 1 - j, 1 + j))
        gu_in = KNOBS["ffn_in_amax"] / 2688 * float(gen.uniform((1,), 0.8, 1.2))
        for m in ("gate_proj", "up_proj"):
            for s, t in nvfp4(gen, F, H, gu, []).items():
                out[base + "mlp." + m + s] = t
            out[base + "mlp." + m + ".input_scale"] = torch.tensor(gu_in, dtype=torch.float32)
        d_ws2 = ws2_for(1 / math.sqrt(F)) * float(gen.uniform((1,), 1 - j, 1 + j))
        for s, t in nvfp4(gen, H, F, d_ws2, []).items():
            out[base + "mlp.down_proj" + s] = t
        d_in = KNOBS["down_in_amax"] / 2688 * float(gen.uniform((1,), 0.8, 1.2))
        out[base + "mlp.down_proj.input_scale"] = torch.tensor(d_in, dtype=torch.float32)
        if bad and layer == 5:
            sc = out[base + "mlp.up_proj.weight_scale"].view(torch.uint8)
            r, c = 4321, 123
            sc[r, c] = 0x7F
            defects.append({"tensor": base + "mlp.up_proj.weight_scale", "index": [r, c], "what": "E4M3 NaN 0x7F"})
    shards[3][P + "norm.weight"] = bf16(gen.normal((H,), KNOBS["final_norm_std"]))
    head_ws2 = ws2_for(KNOBS["head_std"]) * float(gen.uniform((1,), 0.9, 1.1))
    for s, t in nvfp4(gen, V, H, head_ws2, [1]).items():
        shards[3]["lm_head" + s] = t
    return shards, defects


def draft_tensors(gen, n_layers, n_targets):
    """{1: {name: tensor}} in the format of the real drafter (one file, weight_scale_2 F32 [])."""
    out = {}
    hd, qh, kvh, k_feat = D, 32, 8, n_targets * H
    out["candidate_selector.hidden_projection.weight"] = bf16(gen.normal((256, H), 1 / math.sqrt(H)))
    for n in ("predecessor_codebook", "successor_codebook"):
        out["candidate_selector." + n] = bf16(gen.normal((V, 256), KNOBS["codebook_std"]))
    for s, t in nvfp4(gen, H, k_feat, ws2_for(1 / math.sqrt(k_feat)), []).items():
        out["fc" + s] = t
    ns = KNOBS["draft_norm_std"]
    out["hidden_norm.weight"] = bf16(gen.normal((H,), ns, 1.0))
    for i in range(n_layers):
        base = f"layers.{i}."
        for conv in ("attention_conv", "mlp_conv"):
            out[base + conv + ".base_kernel"] = bf16(gen.normal((2, 2, H), KNOBS["conv_base_std"]))
            proj = gen.normal((H // 4, H), KNOBS["conv_proj_gain"] / math.sqrt(H))
            out[base + conv + ".kernel_projection.weight"] = bf16(proj)
        out[base + "input_layernorm.weight"] = bf16(gen.normal((H,), ns, 1.0))
        out[base + "post_attention_layernorm.weight"] = bf16(gen.normal((H,), ns, 1.0))
        out[base + "self_attn.q_norm.weight"] = bf16(gen.normal((hd,), ns, 1.0))
        out[base + "self_attn.k_norm.weight"] = bf16(gen.normal((hd,), ns, 1.0))
        qkv = ws2_for(1 / math.sqrt(H))
        for m, rows in (("q_proj", qh * hd), ("k_proj", kvh * hd), ("v_proj", kvh * hd)):
            for s, t in nvfp4(gen, rows, H, qkv, []).items():
                out[base + "self_attn." + m + s] = t
        for s, t in nvfp4(gen, H, qh * hd, ws2_for(1 / math.sqrt(qh * hd)), []).items():
            out[base + "self_attn.o_proj" + s] = t
        gu = ws2_for(1 / math.sqrt(H))
        for m in ("gate_proj", "up_proj"):
            for s, t in nvfp4(gen, F, H, gu, []).items():
                out[base + "mlp." + m + s] = t
        for s, t in nvfp4(gen, H, F, ws2_for(1 / math.sqrt(F)), []).items():
            out[base + "mlp.down_proj" + s] = t
    out["norm.weight"] = bf16(gen.normal((H,), ns, 1.0))
    return {1: out}


def lora_adapter(gen, layers, out):
    """Writes the PEFT directory and its conversion."""
    from safetensors.torch import save_file

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from tools.convert.glimmer_lora import MUSE_GLIMMER_1_5, convert_adapter

    tensors = {}
    for layer in range(layers):
        for module, (r, n, k) in LORA_MODULES.items():
            if layer == 6 or (layer == 5 and module not in ("self_attn.q_proj", "mlp.down_proj")):
                continue
            base = f"base_model.model.{P}layers.{layer}.{module}.lora_"
            tensors[base + "A.weight"] = bf16(gen.normal((r, k), 1 / math.sqrt(k)))
            tensors[base + "B.weight"] = bf16(gen.normal((n, r), LORA_GAIN * r / LORA_ALPHA / math.sqrt(r)))
    cfg = {
        "peft_type": "LORA",
        "base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        "r": 16,
        "lora_alpha": LORA_ALPHA,
        "rank_pattern": {m: r for m, (r, _, _) in LORA_MODULES.items() if r != 16},
        "target_modules": sorted({m.split(".")[1] for m in LORA_MODULES}),
    }
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    geometry = replace(MUSE_GLIMMER_1_5, num_hidden_layers=layers)
    convert_adapter(out, out / "gls-8l.lora.ninfer", geometry=geometry)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def write_shards(out, shards, single):
    from safetensors.torch import save_file

    weight_map, total = {}, 0
    count = len(shards)
    for i, tensors in sorted(shards.items()):
        fname = "model.safetensors" if single else f"model-{i:05d}-of-{count:05d}.safetensors"
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / fname), metadata={"format": "pt"})
        for k, v in tensors.items():
            weight_map[k] = fname
            total += v.numel() * v.element_size()
    index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    return total


def check_coverage(shards):
    """Every NVFP4 block-scale matrix holds every code 0..0x7E; returns the matrices that do not."""
    bad = []
    for tensors in shards.values():
        for name, t in tensors.items():
            if name.endswith(".weight_scale"):
                codes = torch.bincount(t.view(torch.uint8).flatten().long(), minlength=256)
                if int((codes[: SCALE_MAX_CODE + 1] > 0).sum()) != SCALE_MAX_CODE + 1:
                    bad.append(name)
    return bad


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kind", required=True, choices=["gls-8l", "gls-bad", "gls-8l-draft", "gls-8l-lora"])
    p.add_argument(
        "--source", help="real checkpoint whose config, quant config and tokenizer are used (not for a LoRA)"
    )
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=None, help="default 1234 (target), 1235 (drafter), 1236 (LoRA)")
    a = p.parse_args()
    if a.kind == "gls-8l-lora":
        Path(a.out).mkdir(parents=True, exist_ok=True)
        lora_adapter(Gen(a.seed if a.seed is not None else 1236), 8, Path(a.out))
        return
    if not a.source:
        p.error("--source is required for this kind")
    src, out = Path(a.source), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed = a.seed if a.seed is not None else (1235 if a.kind == "gls-8l-draft" else 1234)
    gen = Gen(seed)
    defects = []
    if a.kind == "gls-8l-draft":
        cfg = json.loads((src / "config.json").read_text())
        cfg["dflash_config"]["target_layer_ids"] = [1, 2, 4, 5, 7]
        cfg["num_target_layers"] = 8
        n_layers = cfg["num_hidden_layers"]
        shards = draft_tensors(gen, n_layers, len(cfg["dflash_config"]["target_layer_ids"]))
        shutil.copy2(src / "hf_quant_config.json", out / "hf_quant_config.json")
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        single = True
    else:
        layers = 8
        cfg, hq = target_config(src, layers)
        shards, defects = target_tensors(gen, layers, a.kind == "gls-bad")
        for f in TEXT_COPY:
            shutil.copy2(src / f, out / f)
        (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
        (out / "hf_quant_config.json").write_text(json.dumps(hq, indent=1) + "\n")
        single = False
    uncovered = check_coverage(shards)
    if uncovered:
        raise SystemExit(f"block scales without full-range coverage: {uncovered[:4]}")
    total = write_shards(out, shards, single)
    files = sorted(f.name for f in out.iterdir() if f.is_file() and f.name != "synthetic.json")
    manifest = {
        "kind": a.kind,
        "seed": seed,
        "source": str(src),
        "knobs": KNOBS,
        "typical_scale_codes": [SCALE_LO, SCALE_HI],
        "cover_fraction": COVER_FRACTION,
        "defects": defects,
        "total_size": total,
        "sha256": {f: sha256(out / f) for f in files},
    }
    (out / "synthetic.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}))


if __name__ == "__main__":
    main()
