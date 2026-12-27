"""Convert a PEFT LoRA directory for Muse Glimmer 1.5 into a ``.lora.ninfer`` adapter file.

    python3 -m tools.convert.glimmer_lora --adapter PEFT_DIR --out FILE.lora.ninfer [--name NAME]

The file format is docs/maintainer/glimmer-lora.md. The tensors in ``adapter_model.safetensors``
decide what is adapted, not ``target_modules``: every one of them must belong to a supported
projection, or the adapter is refused. A and B are stored in BF16 (F32 and F16 factors are rounded to
it, BF16 ones kept bit for bit) and ``scaling`` beside them; it is never folded into a factor. Neither
the base checkpoint nor a GPU is needed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from safetensors import SafetensorError, safe_open
import torch

from tools.artifact.codecs.direct import encode_direct
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter

SUFFIX = ".lora.ninfer"
MAX_RANK = 64
# Muse Glimmer 1.5 and its quantized releases, under the names an adapter's config gives its base. unsloth's
# weight files are Meta's, hash for hash; its bnb-4bit repository is what its trainer loads in 4 bits.
BASE_MODELS = (
    "meta-models/Muse-Glimmer-1.5-30B",
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "meta-models/Muse-Glimmer-1.5-30B-INT4",
    "unsloth/Muse-Glimmer-1.5-30B",
    "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit",
)

# Config members read by _check_config and _scaling.
READ_KEYS = {
    "peft_type",
    "base_model_name_or_path",
    "bias",
    "init_lora_weights",
    "r",
    "lora_alpha",
    "rank_pattern",
    "alpha_pattern",
    "use_rslora",
}
# Members that do not change B A x: how training selected modules (the tensors say which), training
# and loading details, and defaults of features that have their own switch. Every other member must be
# null, false or empty.
IGNORED_KEYS = {
    "auto_mapping",
    "ensure_weight_tying",
    "exclude_modules",
    "inference_mode",
    "layers_pattern",
    "layers_to_transform",
    "lora_dropout",
    "megatron_core",
    "peft_version",
    "qalora_group_size",
    "revision",
    "target_modules",
    "task_type",
}
# Other initializations (pissa, olora, loftq, corda, eva, lora_ga, ...) may train against changed base weights.
PLAIN_INITS = (True, False, "gaussian", "orthogonal")

SITES = {
    "self_attn.q_proj": "attention/query",
    "self_attn.k_proj": "attention/key",
    "self_attn.v_proj": "attention/value",
    "self_attn.gate_proj": "attention/gate",
    "self_attn.o_proj": "attention/output",
    "mlp.gate_proj": "ffn/gate",
    "mlp.up_proj": "ffn/up",
    "mlp.down_proj": "ffn/down",
}
TENSOR_NAME = re.compile(
    r"base_model\.model\.(?P<module>model\.(?:language_model\.)?layers\.(?P<layer>0|[1-9][0-9]*)\."
    r"(?P<leaf>(?:self_attn|mlp)\.[a-z]+_proj))\.lora_(?P<factor>[AB])(?:\.default)?\.weight"
)


class AdapterError(ValueError):
    """The adapter cannot be represented exactly by the file format."""


@dataclass(frozen=True, slots=True)
class Geometry:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int

    def site_shape(self, site: str) -> tuple[int, int]:
        """(output, input) features of the projection."""
        h, f = self.hidden_size, self.intermediate_size
        q, kv = self.num_attention_heads * self.head_dim, self.num_key_value_heads * self.head_dim
        return {
            "attention/query": (q, h),
            "attention/key": (kv, h),
            "attention/value": (kv, h),
            "attention/gate": (q, h),
            "attention/output": (h, q),
            "ffn/gate": (f, h),
            "ffn/up": (f, h),
            "ffn/down": (h, f),
        }[site]


MUSE_GLIMMER_1_5 = Geometry(6656, 19968, 52, 32, 2, 128)


@dataclass(frozen=True, slots=True)
class Site:
    rank: int
    scaling: float
    tensors: dict[str, str]  # "A" / "B" -> source tensor name


def _check_config(config: object) -> dict:
    if not isinstance(config, dict):
        raise AdapterError("adapter_config.json: expected an object")
    if config.get("peft_type") != "LORA":
        raise AdapterError(f"peft_type {config.get('peft_type')!r} is not supported, only 'LORA'")
    base = config.get("base_model_name_or_path")
    if base not in BASE_MODELS:
        raise AdapterError(f"base_model_name_or_path {base!r} is not one of {', '.join(BASE_MODELS)}")
    if config.get("bias", "none") != "none":
        raise AdapterError(f"bias {config['bias']!r} is not supported, only 'none'")
    init = config.get("init_lora_weights", True)
    if init not in PLAIN_INITS:
        raise AdapterError(f"init_lora_weights {init!r} is not supported: it can change the base weights")
    for key, value in config.items():
        if value and key not in READ_KEYS and key not in IGNORED_KEYS:
            raise AdapterError(f"{key} = {json.dumps(value)} is not supported")
    return config


def _pattern(config: dict, key: str, module: str, default: str) -> object:
    """PEFT's get_pattern_key: the first pattern that matches the end of the module path wins."""
    patterns = config.get(key) or {}
    if not isinstance(patterns, dict):
        raise AdapterError(f"{key}: expected an object")
    for pattern, value in patterns.items():
        try:
            if re.match(rf"(.*\.)?({pattern})$", module):
                return value
        except re.error as error:
            raise AdapterError(f"{key}: invalid pattern {pattern!r}: {error}") from error
    return config.get(default)


def _scaling(config: dict, module: str) -> tuple[int, float]:
    rank = _pattern(config, "rank_pattern", module, "r")
    alpha = _pattern(config, "alpha_pattern", module, "lora_alpha")
    if type(rank) is not int or not 1 <= rank <= MAX_RANK:
        raise AdapterError(f"{module}: rank {rank!r} is not an integer in 1..{MAX_RANK}")
    if type(alpha) not in (int, float) or not math.isfinite(alpha):
        raise AdapterError(f"{module}: lora_alpha {alpha!r} is not a finite number")
    return rank, alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)


def _plan_sites(source, config: dict, geometry: Geometry) -> dict[str, Site]:
    """Assign every source tensor to a site and check its shape; reads no tensor data."""
    sites: dict[str, Site] = {}
    for name in source.keys():
        match = TENSOR_NAME.fullmatch(name)
        role = SITES.get(match["leaf"]) if match else None
        if role is None:
            raise AdapterError(f"unsupported tensor {name!r}")
        if int(match["layer"]) >= geometry.num_hidden_layers:
            raise AdapterError(f"{name}: the base model has {geometry.num_hidden_layers} layers")
        site_id = f"text/layers/{match['layer']}/{role}"
        rank, scaling = _scaling(config, match["module"])
        site = sites.setdefault(site_id, Site(rank, scaling, {}))
        factor = match["factor"]
        if factor in site.tensors:
            raise AdapterError(f"{name}: duplicate of {site.tensors[factor]}")
        if (site.rank, site.scaling) != (rank, scaling):
            raise AdapterError(f"{name}: rank or scaling differs from the other factor")
        rows, columns = geometry.site_shape(role)
        expected = [rank, columns] if factor == "A" else [rows, rank]
        shape = source.get_slice(name).get_shape()
        if shape != expected:
            raise AdapterError(f"{name}: shape {shape}, expected {expected}")
        site.tensors[factor] = name
    if not sites:
        raise AdapterError("the adapter has no tensors")
    for site in sites.values():
        if len(site.tensors) != 2:
            ((factor, name),) = site.tensors.items()
            raise AdapterError(f"{name}: lora_{'B' if factor == 'A' else 'A'} is missing")
    # A listed target without any tensor means a truncated adapter.
    targets = config.get("target_modules")
    modules = {TENSOR_NAME.fullmatch(name)["module"] for name in source.keys()}
    for target in targets if isinstance(targets, list) else ():
        if not any(f".{module}".endswith(f".{target}") for module in modules):
            raise AdapterError(f"target_modules lists {target!r}, but the adapter has no tensors for it")
    order = list(SITES.values())

    def position(site_id: str) -> tuple[int, int]:
        _, _, layer, role = site_id.split("/", 3)
        return int(layer), order.index(role)

    return {site_id: sites[site_id] for site_id in sorted(sites, key=position)}


def _bf16(name: str, tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise AdapterError(f"{name}: dtype {tensor.dtype} is not BF16, F16 or F32")
    if not torch.isfinite(tensor).all():
        raise AdapterError(f"{name}: contains NaN or infinity")
    rounded = tensor.to(torch.bfloat16)
    if not torch.isfinite(rounded).all():
        raise AdapterError(f"{name}: overflows BF16")
    return rounded


def convert_adapter(
    adapter: Path, out: Path, name: str | None = None, geometry: Geometry = MUSE_GLIMMER_1_5
) -> dict[str, Site]:
    if not out.name.endswith(SUFFIX) or out.name == SUFFIX:
        raise AdapterError(f"output {out.name!r} must be named NAME{SUFFIX}")
    if out.exists():
        raise AdapterError(f"output {out} already exists")
    name = out.name.removesuffix(SUFFIX) if name is None else name
    if not name.strip() or not name.isprintable():
        raise AdapterError(f"name {name!r} must be nonempty printable text")
    config = _check_config(json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")))
    weights = adapter / "adapter_model.safetensors"
    with weights.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    with safe_open(weights, framework="pt", device="cpu") as source:
        sites = _plan_sites(source, config, geometry)
        tensors = {
            f"{site_id}/lora_{factor.lower()}": site.tensors[factor]
            for site_id, site in sites.items()
            for factor in "AB"
        }
        specs = [
            TensorSpec(object_id, tuple(source.get_slice(tensor).get_shape()), "bf16", "contiguous_le_v1")
            for object_id, tensor in tensors.items()
        ]
        text = {
            "kind": "lora",
            "format_version": 1,
            "architecture": "MuseGlimmerForCausalLM",
            "base_model": "muse-glimmer-1.5-30b",
            "name": name,
            **asdict(geometry),
            "sites": {site_id: {"rank": site.rank, "scaling": site.scaling} for site_id, site in sites.items()},
        }
        provenance = {
            "converter": "tools.convert.glimmer_lora",
            "source": adapter.resolve().name,
            "base_model_name_or_path": config["base_model_name_or_path"],
            "adapter_model_sha256": sha256,
        }
        # Leaving the block on an error removes the writer's temporary file.
        with ArtifactWriter(
            out, specs, components={"text": {"config": text}}, bindings={}, provenance=provenance
        ) as writer:
            for object_id, tensor in tensors.items():
                writer.write_object(object_id, encode_direct(_bf16(tensor, source.get_tensor(tensor)), "bf16"))
    return sites


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools.convert.glimmer_lora", description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, required=True, help="directory of the PEFT adapter")
    parser.add_argument("--out", type=Path, required=True, help=f"new file to write, NAME{SUFFIX}")
    parser.add_argument("--name", help=f"display name (default: the output name without {SUFFIX})")
    args = parser.parse_args(argv)
    try:
        sites = convert_adapter(args.adapter, args.out, args.name)
    except (ValueError, ArithmeticError, OSError, SafetensorError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    ranks = sorted({site.rank for site in sites.values()})
    scalings = sorted({site.scaling for site in sites.values()})
    print(f"{args.out}: {len(sites)} sites, rank {ranks}, scaling {scalings}, {args.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
