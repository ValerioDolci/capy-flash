"""Mistral 5's vision tower (params.json ``vision_encoder``, Pixtral) as the artifact's ``vision`` component.

The checkpoint's tower tensors (``vision_encoder.*``, ``pre_mm_projector_norm``, ``patch_merger``,
``vision_language_adapter``; all BF16) become BF16 parameters ``vision/...``:

- ``vision/patch_conv`` [Hv, 3 p²] (the convolution [Hv, 3, p, p] flattened), ``vision/ln_pre`` [Hv]
- per block ``vision/layers/<i>/``: ``attention_norm``, ``attention/{query,key,value}`` (one q|k|v
  parent), ``attention/output``, ``ffn_norm``, ``mlp/{gate,up}`` (w1, w3: one gate|up parent),
  ``mlp/down`` (w2)
- ``vision/pre_norm`` [Hv], ``vision/merger`` [Hv, 4 Hv], ``vision/adapter_in`` [H, Hv],
  ``vision/adapter_out`` [H, H].

The merger's columns are reordered: the checkpoint indexes its input by d * 4 + k (channel-major,
like F.unfold over a 2x2 block, k the patch of the block in raster order); the engine feeds four
consecutive patch columns of the block, index k * Hv + d.
"""

from __future__ import annotations

from typing import Mapping

import torch

from .model import Model, Parameter
from .sources.logical import LogicalSource
from .sources.safetensors import tensor_source

PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
# The released tower: the only geometry the engine implements.
GEOMETRY = {
    "hidden_size": 2048,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "intermediate_size": 6144,
    "num_channels": 3,
    "patch_size": 14,
    "image_size": 1540,
    "max_image_size": 1540,
    "spatial_merge_size": 2,
    "rope_theta": 10000.0,
    "mm_projector_id": "patch_merge",
    "add_pre_mm_projector_layer_norm": True,
    "adapter_bias": False,
    "projector_gelu_tanh_approximate": True,
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
}


def vision_config(params: Mapping) -> dict:
    """``params.json``'s ``vision_encoder`` checked against the released geometry, with the text width."""
    vision = params.get("vision_encoder")
    if not isinstance(vision, Mapping):
        raise ValueError("params.json has no vision_encoder")
    for key, value in GEOMETRY.items():
        if vision.get(key) != value:
            raise ValueError(f"vision_encoder.{key}: expected {value!r}, got {vision.get(key)!r}")
    unknown = set(vision) - set(GEOMETRY)
    if unknown:
        raise ValueError(f"vision_encoder: unsupported keys {sorted(unknown)}")
    config = dict(vision)
    config["text_hidden_size"] = int(params["dim"])
    return config


def _tower(config: Mapping) -> list[tuple[str, str, tuple[int, ...], tuple[str, ...], tuple[int, ...] | None]]:
    """(logical name, checkpoint tensor, shape, linear Uses, checkpoint shape) of every parameter."""
    hv, f, h = config["hidden_size"], config["intermediate_size"], config["text_hidden_size"]
    p, c = config["patch_size"], config["num_channels"]
    e = "vision_encoder."
    out = [
        ("vision/patch_conv", e + "patch_conv.weight", (hv, c * p * p), ("vision/patch_input",), (hv, c, p, p)),
        ("vision/ln_pre", e + "ln_pre.weight", (hv,), (), None),
    ]
    for layer in range(config["num_hidden_layers"]):
        n, s = f"vision/layers/{layer}/", f"{e}transformer.layers.{layer}."
        out += [
            (n + "attention_norm", s + "attention_norm.weight", (hv,), (), None),
            (n + "attention/query", s + "attention.wq.weight", (hv, hv), (n + "attention_input",), None),
            (n + "attention/key", s + "attention.wk.weight", (hv, hv), (n + "attention_input",), None),
            (n + "attention/value", s + "attention.wv.weight", (hv, hv), (n + "attention_input",), None),
            (n + "attention/output", s + "attention.wo.weight", (hv, hv), (n + "attention_output",), None),
            (n + "ffn_norm", s + "ffn_norm.weight", (hv,), (), None),
            (n + "mlp/gate", s + "feed_forward.w1.weight", (f, hv), (n + "mlp_input",), None),
            (n + "mlp/up", s + "feed_forward.w3.weight", (f, hv), (n + "mlp_input",), None),
            (n + "mlp/down", s + "feed_forward.w2.weight", (hv, f), (n + "mlp_activation",), None),
        ]
    out += [
        ("vision/pre_norm", "pre_mm_projector_norm.weight", (hv,), (), None),
        ("vision/merger", "patch_merger.merging_layer.weight", (hv, 4 * hv), ("vision/merger/input",), None),
        ("vision/adapter_in", "vision_language_adapter.w_in.weight", (h, hv), ("vision/adapter/input",), None),
        ("vision/adapter_out", "vision_language_adapter.w_out.weight", (h, h), ("vision/adapter/activation",), None),
    ]
    return out


def vision_tensors(config: Mapping) -> dict[str, tuple[int, ...]]:
    """The checkpoint's tower tensors and their shapes."""
    return {source: (checkpoint or shape) for _, source, shape, _, checkpoint in _tower(config)}


def merger_source(base: LogicalSource, hv: int, patches: int = 4) -> LogicalSource:
    """[out, hv * patches] with input index d * patches + k moved to k * hv + d."""
    cache: list[torch.Tensor] = []

    def read(begin: int, end: int) -> torch.Tensor:
        if not cache:
            w = base.values().reshape(-1, hv, patches)  # [out, d, k]
            cache.append(w.permute(0, 2, 1).contiguous().reshape(-1))
        return cache[0][begin:end]

    return LogicalSource(base.shape, f"block_rows({base.label})", read)


def add_vision(model: Model, store, config: Mapping) -> None:
    """Adds the ``vision`` component (``config`` from vision_config) and the tower read from ``store``,
    whose tower tensors must be exactly the checkpoint's."""
    tower = _tower(config)
    stored = {name for name in store.weight_map if name.startswith(PREFIXES)}
    expected = {source for _, source, _, _, _ in tower}
    if stored != expected:
        raise ValueError(
            f"vision: tower tensors missing {sorted(expected - stored)[:4]}, unexpected {sorted(stored - expected)[:4]}"
        )
    model.components["vision"] = {"config": dict(config), "target": "text"}
    for name, source, shape, inputs, checkpoint in tower:
        info = store.describe(source)
        if info.dtype != "BF16" or tuple(info.shape) != (checkpoint or shape):
            raise ValueError(f"{source}: expected BF16{checkpoint or shape}, got {info.dtype}{tuple(info.shape)}")
        logical = tensor_source(store, source, shape, source_shape=checkpoint)
        if name == "vision/merger":
            logical = merger_source(logical, config["hidden_size"])
        model.add(Parameter(name, shape, logical, None, inputs, "bf16", "vision"))
