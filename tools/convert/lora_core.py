"""What the PEFT LoRA converters share: config checks, tensor planning, BF16 rounding, the file and the command line.

A model's converter gives a ``Spec`` and a geometry. The file format is docs/maintainer/glimmer-lora.md.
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
from typing import Callable, Protocol

from safetensors import SafetensorError, safe_open
import torch

from tools.artifact.codecs.direct import encode_direct
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter

SUFFIX = ".lora.ninfer"
MAX_RANK = 64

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


class AdapterError(ValueError):
    """The adapter cannot be represented exactly by the file format."""


class Geometry(Protocol):
    """A dataclass of the model's members of the file's text config."""

    num_hidden_layers: int

    def site_shape(self, site: str) -> tuple[int, int]:
        """(output, input) features of the projection."""


@dataclass(frozen=True, slots=True)
class Spec:
    """What a model's converter gives besides its geometry."""

    converter: str
    architecture: str
    base_model: str
    base_models: tuple[str, ...]  # accepted base_model_name_or_path
    sites: dict[str, str]  # PEFT module below the layer -> site name, in file order
    tensor_name: re.Pattern  # groups module, layer, leaf, factor
    # Further checks: (adapter directory, PEFT config, adapted module paths, geometry)
    check: Callable[[Path, dict, set[str], Geometry], None] | None = None


@dataclass(frozen=True, slots=True)
class Site:
    rank: int
    scaling: float
    tensors: dict[str, str]  # "A" / "B" -> source tensor name


def _check_config(config: object, base_models: tuple[str, ...]) -> dict:
    if not isinstance(config, dict):
        raise AdapterError("adapter_config.json: expected an object")
    if config.get("peft_type") != "LORA":
        raise AdapterError(f"peft_type {config.get('peft_type')!r} is not supported, only 'LORA'")
    base = config.get("base_model_name_or_path")
    if base not in base_models:
        raise AdapterError(f"base_model_name_or_path {base!r} is not one of {', '.join(base_models)}")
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


def _plan_sites(source, config: dict, spec: Spec, geometry: Geometry, adapter: Path) -> dict[str, Site]:
    """Assign every source tensor to a site and check its shape; reads no tensor data."""
    sites: dict[str, Site] = {}
    for name in source.keys():
        match = spec.tensor_name.fullmatch(name)
        role = spec.sites.get(match["leaf"]) if match else None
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
    modules = {spec.tensor_name.fullmatch(name)["module"] for name in source.keys()}
    if spec.check is not None:
        spec.check(adapter, config, modules, geometry)
    # A listed target without any tensor means a truncated adapter.
    targets = config.get("target_modules")
    for target in targets if isinstance(targets, list) else ():
        if not any(f".{module}".endswith(f".{target}") for module in modules):
            raise AdapterError(f"target_modules lists {target!r}, but the adapter has no tensors for it")
    order = list(spec.sites.values())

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
    spec: Spec, geometry: Geometry, adapter: Path, out: Path, name: str | None = None
) -> dict[str, Site]:
    if not out.name.endswith(SUFFIX) or out.name == SUFFIX:
        raise AdapterError(f"output {out.name!r} must be named NAME{SUFFIX}")
    if out.exists():
        raise AdapterError(f"output {out} already exists")
    name = out.name.removesuffix(SUFFIX) if name is None else name
    if not name.strip() or not name.isprintable():
        raise AdapterError(f"name {name!r} must be nonempty printable text")
    config = _check_config(json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8")), spec.base_models)
    weights = adapter / "adapter_model.safetensors"
    with weights.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    with safe_open(weights, framework="pt", device="cpu") as source:
        sites = _plan_sites(source, config, spec, geometry, adapter)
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
            "architecture": spec.architecture,
            "base_model": spec.base_model,
            "name": name,
            **asdict(geometry),
            "sites": {site_id: {"rank": site.rank, "scaling": site.scaling} for site_id, site in sites.items()},
        }
        provenance = {
            "converter": spec.converter,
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


def main(spec: Spec, geometry: Geometry, description: str, argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=spec.converter, description=description)
    parser.add_argument("--adapter", type=Path, required=True, help="directory of the PEFT adapter")
    parser.add_argument("--out", type=Path, required=True, help=f"new file to write, NAME{SUFFIX}")
    parser.add_argument("--name", help=f"display name (default: the output name without {SUFFIX})")
    args = parser.parse_args(argv)
    try:
        sites = convert_adapter(spec, geometry, args.adapter, args.out, args.name)
    except (ValueError, ArithmeticError, OSError, SafetensorError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    ranks = sorted({site.rank for site in sites.values()})
    scalings = sorted({site.scaling for site in sites.values()})
    print(f"{args.out}: {len(sites)} sites, rank {ranks}, scaling {scalings}, {args.out.stat().st_size} bytes")
    return 0
