"""Write a random LoRA adapter for a synthetic Qwen4 35B-A3B checkpoint, as PEFT saves one, and convert it.

  synthetic_lora.py --checkpoint DIR --out DIR [--seed 1236] [--drop]

DIR (gen_synthetic.py --layers 4 with the release's config) sets the geometry. --out gets
adapter_config.json, adapter_model.safetensors (BF16; ref_dump.py --lora reads these two) and
full.lora.ninfer (for the engine). The ranks differ by module, no scaling is a power of two, the first
and last layer have every module, the second one some, the third none. With --drop, also twelve files
drop-<module>.lora.ninfer: the same adapter without that module in one layer. A comparison that accepts
one of them against the reference of the whole adapter would not notice a projection left out.
"""

from __future__ import annotations

import argparse
from dataclasses import fields, replace
import json
import math
from pathlib import Path
import re
import sys
import tempfile

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.convert.qwen4_lora import FULL, MIXERS, QWEN4_35B_A3B, SITES, convert_adapter  # noqa: E402

# Per module: the rank, and the size of the adapter's output relative to its input. The sizes are such that
# leaving one module out of one layer moves that layer's output by more than the profiles allow.
SHAPES = {
    "self_attn.q_proj": (32, 2.0),
    "self_attn.k_proj": (4, 2.0),
    "self_attn.v_proj": (16, 2.0),
    "self_attn.o_proj": (5, 2.0),
    "linear_attn.in_proj_qkv": (64, 0.5),
    "linear_attn.in_proj_z": (7, 1.0),
    "linear_attn.in_proj_a": (10, 4.0),
    "linear_attn.in_proj_b": (9, 1.0),
    "linear_attn.out_proj": (8, 0.5),
    "mlp.shared_expert.gate_proj": (16, 1.0),
    "mlp.shared_expert.up_proj": (33, 1.0),
    "mlp.shared_expert.down_proj": (1, 1.0),
}
NOT_IN_SECOND_LAYER = ("linear_attn.in_proj_qkv", "linear_attn.in_proj_a", "linear_attn.out_proj")
ALPHA = 24


def write_peft(out: Path, factors: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> None:
    tensors = {}
    for module, (a, b) in factors.items():
        tensors[f"base_model.model.{module}.lora_A.weight"] = a
        tensors[f"base_model.model.{module}.lora_B.weight"] = b
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "r": 16,
        "lora_alpha": ALPHA,
        "rank_pattern": {module: a.shape[0] for module, (a, _) in factors.items() if a.shape[0] != 16},
        "target_modules": "|".join(re.escape(module) for module in factors),
    }
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(tensors, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=1236)
    p.add_argument("--drop", action="store_true", help="also the twelve files that each lack one module")
    args = p.parse_args()
    text = json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    geometry = replace(
        QWEN4_35B_A3B, **{f.name: text[f.name] for f in fields(QWEN4_35B_A3B) if f.name != "layer_types"}
    )
    geometry = replace(geometry, layer_types=tuple(text["layer_types"]))
    if len(geometry.layer_types) != 4 or geometry.layer_types[-1] != FULL:
        raise SystemExit("--checkpoint must have four layers, the last one full attention")
    generator = torch.Generator().manual_seed(args.seed)

    def normal(rows: int, columns: int, std: float) -> torch.Tensor:
        return (torch.randn(rows, columns, generator=generator, dtype=torch.float64) * std).to(torch.bfloat16)

    factors = {}
    for layer, kind in enumerate(geometry.layer_types):
        for leaf, site in SITES.items():
            if (
                MIXERS.get(leaf.split(".")[0], kind) != kind
                or layer == 2
                or (layer == 1 and leaf in NOT_IN_SECOND_LAYER)
            ):
                continue
            (r, gain), (n, k) = SHAPES[leaf], geometry.site_shape(site)
            factors[f"model.language_model.layers.{layer}.{leaf}"] = (
                normal(r, k, 1 / math.sqrt(k)),
                normal(n, r, gain * math.sqrt(r) / ALPHA),
            )
    args.out.mkdir(parents=True, exist_ok=True)
    write_peft(args.out, factors)
    convert_adapter(args.out, args.out / "full.lora.ninfer", geometry=geometry)
    for leaf in SITES if args.drop else ():
        # Its first layer: 0, or 3 for full attention.
        dropped = next(module for module in factors if module.endswith("." + leaf))
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            write_peft(Path(scratch), {module: ab for module, ab in factors.items() if module != dropped})
            convert_adapter(Path(scratch), args.out / f"drop-{leaf}.lora.ninfer", geometry=geometry)
    print(f"wrote {len(factors)} adapted projections to {args.out}")


if __name__ == "__main__":
    main()
