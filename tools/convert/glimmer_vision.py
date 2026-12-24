"""Muse Glimmer's image tower as the artifact's ``vision`` component.

The checkpoint's tower tensors (``model.vision_tower.*``, ``model.vision_adapter.*`` and
``model.vision_projection.weight``; all BF16) keep their words under ``vision/``:

- ``vision/patch_embedding`` [Hv, 2 * 3 p²], ``vision/position_embedding`` [G², Hv] (row-major grid of
  rows and columns), ``vision/pre_norm_{weight,bias}`` [Hv]
- per block ``vision/layers/<i>/``: ``norm1_{weight,bias}``, ``attention/{query,key,value}`` and their
  ``_bias`` (one q|k|v parent each), ``attention/output`` and ``_bias``, ``norm2_{weight,bias}``,
  ``mlp/{fc1,fc2}`` and ``_bias``
- ``vision/post_norm_{weight,bias}`` [Hv], ``vision/adapter/fc1`` [P, 4 Hv], ``vision/adapter/fc2``
  [P, P], ``vision/projection`` [H, P].

``adapter/fc1``'s columns are reordered: the checkpoint indexes its input by d * 4 + k (k the patch of
the 2x2 block in raster order), the engine feeds the block's four patch columns, index k * Hv + d.

The component's config is the checkpoint's ``vision_config`` plus the members of its config.json the
tower's output needs; its resource is the checkpoint's ``processor_config.json``.
"""

from __future__ import annotations

import json

from .glimmer import is_glimmer
from .mistral5_vision import merger_source
from .model import Model, Parameter
from .sources.safetensors import tensor_source

MODEL_TYPE = "muse_glimmer_vision"
PREFIX = "model.vision_"
PROCESSOR_CONFIG = "processor_config.json"
# config.json's members beside vision_config that describe the adapter and the placeholder.
_OUTPUT_MEMBERS = ("out_hidden_size", "projector_hidden_size", "projector_hidden_act", "image_token_id")
_DIMENSIONS = (
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "patch_size",
    "patch_temporal",
    "merge_size",
    "pos_emb_height",
    "pos_emb_width",
    "out_hidden_size",
    "projector_hidden_size",
    "text_hidden_size",
)


def vision_config(source: dict) -> dict:
    """The component's config from the checkpoint's config.json; the engine checks every member."""
    raw = source.get("vision_config")
    if not is_glimmer(source) or not isinstance(raw, dict) or raw.get("model_type") != MODEL_TYPE:
        raise ValueError(f"vision: the checkpoint has no {MODEL_TYPE} vision_config")
    config = dict(raw)
    for key in _OUTPUT_MEMBERS:
        if key not in source or key in raw:
            raise ValueError(f"vision.{key}: expected in config.json, beside vision_config")
        config[key] = source[key]
    config["text_hidden_size"] = source["text_config"].get("hidden_size")
    for key in _DIMENSIONS:
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"vision.{key}: expected a positive integer")
    if config["out_hidden_size"] != config["merge_size"] ** 2 * config["hidden_size"]:
        raise ValueError("vision.out_hidden_size: expected the patches of one merged token")
    return config


def _tower(config: dict) -> list[tuple[str, str, tuple[int, ...], tuple[str, ...]]]:
    """(logical name, checkpoint tensor, shape, linear Uses) of every parameter of the tower."""
    h, f, p = config["hidden_size"], config["intermediate_size"], config["projector_hidden_size"]
    features = config["patch_temporal"] * 3 * config["patch_size"] ** 2
    positions = config["pos_emb_height"] * config["pos_emb_width"]
    t = PREFIX + "tower."
    out = [
        ("vision/patch_embedding", t + "patch_embedder.patch_embedding.weight", (h, features), ("vision/patch_input",)),
        ("vision/position_embedding", t + "patch_embedder.position_embedding_table.weight", (positions, h), ()),
    ]

    def norm(name: str, source: str) -> None:
        for part in ("weight", "bias"):
            out.append((f"{name}_{part}", f"{source}.{part}", (h,), ()))

    def linear(name: str, source: str, shape: tuple[int, int], use: str) -> None:
        out.append((name, source + ".weight", shape, (use,)))
        out.append((name + "_bias", source + ".bias", shape[:1], ()))

    norm("vision/pre_norm", t + "ln_pre")
    for layer in range(config["num_hidden_layers"]):
        n, s = f"vision/layers/{layer}/", f"{t}layers.{layer}."
        norm(n + "norm1", s + "norm1")
        for role in ("query", "key", "value"):
            linear(n + "attention/" + role, f"{s}attn.{role[0]}_proj", (h, h), n + "attention_input")
        linear(n + "attention/output", s + "attn.proj", (h, h), n + "attention_output")
        norm(n + "norm2", s + "norm2")
        linear(n + "mlp/fc1", s + "mlp.fc1", (f, h), n + "mlp_input")
        linear(n + "mlp/fc2", s + "mlp.fc2", (h, f), n + "mlp_activation")
    norm("vision/post_norm", t + "ln_post")
    a = PREFIX + "adapter."
    out += [
        ("vision/adapter/fc1", a + "fc1.weight", (p, config["out_hidden_size"]), ("vision/adapter/input",)),
        ("vision/adapter/fc2", a + "fc2.weight", (p, p), ("vision/adapter/activation",)),
        (
            "vision/projection",
            PREFIX + "projection.weight",
            (config["text_hidden_size"], p),
            ("vision/adapter/output",),
        ),
    ]
    return out


def vision_tensors(config: dict) -> dict[str, tuple[int, ...]]:
    """The checkpoint's tower tensors (all BF16) and their shapes."""
    return {source: shape for _, source, shape, _ in _tower(config)}


def add_vision(model: Model, store, config: dict, processor: bytes) -> None:
    """Adds the ``vision`` component (``config`` from vision_config, the processor config's bytes) and
    the tower read from ``store``, whose tower tensors must be exactly the checkpoint's."""
    tower = _tower(config)
    stored = {name for name in store.weight_map if name.startswith(PREFIX)}
    expected = {source for _, source, _, _ in tower}
    if stored != expected:
        raise ValueError(
            f"vision: tower tensors missing {sorted(expected - stored)[:4]}, unexpected {sorted(stored - expected)[:4]}"
        )
    processor_config = json.loads(processor)
    if not isinstance(processor_config, dict) or not isinstance(processor_config.get("image_processor"), dict):
        raise ValueError(f"vision: {PROCESSOR_CONFIG} requires an image_processor object")
    resource = "resource/vision/" + PROCESSOR_CONFIG
    model.components["vision"] = {"config": config, "target": "text", "resources": {PROCESSOR_CONFIG: resource}}
    model.resources[resource] = processor
    for name, source, shape, inputs in tower:
        info = store.describe(source)
        if info.dtype != "BF16" or tuple(info.shape) != shape:
            raise ValueError(f"{source}: expected BF16{shape}, got {info.dtype}{tuple(info.shape)}")
        logical = tensor_source(store, source, shape)
        if name == "vision/adapter/fc1":
            logical = merger_source(logical, config["hidden_size"], config["merge_size"] ** 2)
        model.add(Parameter(name, shape, logical, None, inputs, "bf16", "vision"))


def glimmer_vision(model: Model, recipe, sources) -> None:
    """The tower's representation: BF16 words, one q|k|v parent (and one of its biases) per block."""
    del sources
    for layer in range(model.components["vision"]["config"]["num_hidden_layers"]):
        a = f"vision/layers/{layer}/attention/"
        for suffix in ("", "_bias"):
            recipe.group([a + role + suffix for role in ("query", "key", "value")])
