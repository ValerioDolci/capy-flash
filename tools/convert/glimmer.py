"""Muse Glimmer architecture adapter: Text config, logical parameters, resources, the DFlash2 drafter.

The logical names below are the artifact contract read by src/models/glimmer/weights.h. The source
is the ModelOpt serving package (``MuseGlimmerForConditionalGeneration``, canonical
``model.language_model.*`` names); its Vision tower is not converted.

Checkpoint conventions mapped here:

- Every attention projection (``q``, ``k``, ``v``, ``o`` and the attention gate
  ``self_attn.gate_proj``), every FFN projection and the output head are NVFP4: ``weight`` (U8
  packed E2M1, low nibble first), ``weight_scale`` (E4M3FN per 16 columns) and ``weight_scale_2``
  (FP32 multiplier). Their codes and block scales are kept; the weight divisor is
  ``fl32(1 / weight_scale_2)``, the only rounding (``sources/modelopt.py``). The FFN projections
  also carry ``input_scale``, a static activation multiplier whose reciprocal is the activation
  divisor of their Uses; the other projections carry none (16-bit activations).
- The embedding is the same NVFP4 encoding read by rows: ``text/token_embedding`` keeps its codes
  and scales as a row-NVFP4 table and ``text/token_embedding_global_scale`` holds
  ``embed_tokens.weight_scale_2`` (the multiplier G), bits preserved.
- The output head gains zero rows (code 0, scale 0) up to a multiple of ``HEAD_ROW_ALIGNMENT``,
  so that each of two tensor-parallel ranks holds whole 128-row scale tiles; they decode to 0.
- Norms keep their BF16 words.

The optional ``dflash2`` component is the DFlash2 block drafter read from its own checkpoint (the
``dflash2`` source, the ``-assistant`` package): its config.json verbatim, its projections and
feature projection in NVFP4 (16-bit activations), its norms, convolutions and candidate selector in
BF16. It reads the Text component's embedding and output head. Each layer's key and value rows
also project the drafter's context (the Uses ``attention/input`` and ``dflash2/context``).
"""

from __future__ import annotations

from math import prod
from pathlib import Path
from typing import Mapping

import torch

from .model import Model, Parameter
from .resources import load_resources
from .sources.logical import EncodedRows, LogicalSource
from .sources.modelopt import nvfp4_row_global_scale, nvfp4_row_table_source, nvfp4_source
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
TEXT_ARCHITECTURE = "MuseGlimmerForCausalLM"
TEXT_MODEL_TYPE = "muse_glimmer_text"
DFLASH2_ARCHITECTURE = "DFlash2DraftModel"
LM = "model.language_model."
# Two tensor-parallel ranks times the 128-row NVFP4 scale tile.
HEAD_ROW_ALIGNMENT = 256
LAYER_TYPES = ("sliding_attention", "full_attention")


def is_glimmer(config: dict) -> bool:
    return config.get("architectures") == [ARCHITECTURE] and isinstance(config.get("text_config"), dict)


def text_config(source: dict) -> dict:
    """The checkpoint's text_config with the Text architecture; the engine checks every member."""
    if not is_glimmer(source):
        raise ValueError(f"unsupported Muse Glimmer architecture {source.get('architectures')!r}")
    raw = source["text_config"]
    if raw.get("model_type") != TEXT_MODEL_TYPE:
        raise ValueError(f"text.model_type: expected {TEXT_MODEL_TYPE!r}")
    config = {"architectures": [TEXT_ARCHITECTURE]}
    config.update({key: value for key, value in raw.items() if key != "architectures"})
    return config


def _integer(config: dict, key: str, component: str = "text") -> int:
    value = config.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{component}.{key}: expected a positive integer")
    return value


def _geometry(config: dict) -> dict:
    g = {
        key: _integer(config, key)
        for key in (
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "vocab_size",
        )
    }
    types = config.get("layer_types")
    if not isinstance(types, list) or len(types) != g["num_hidden_layers"] or not set(types) <= set(LAYER_TYPES):
        raise ValueError(f"text.layer_types: expected {g['num_hidden_layers']} entries of {LAYER_TYPES}")
    if config.get("tie_word_embeddings") is not False:
        raise ValueError("text.tie_word_embeddings: the checkpoint stores its own output head")
    if config.get("attention_bias") is not False:
        raise ValueError("text.attention_bias: the projections have no bias")
    g["head_rows"] = -(-g["vocab_size"] // HEAD_ROW_ALIGNMENT) * HEAD_ROW_ALIGNMENT
    return g


def dflash2_config(raw: dict, g: dict) -> dict:
    """The DFlash2 drafter's config.json verbatim; the engine checks every member."""
    if raw.get("architectures") != [DFLASH2_ARCHITECTURE]:
        raise ValueError(f"dflash2: expected architectures [{DFLASH2_ARCHITECTURE!r}]")
    for key, expected in (
        ("hidden_size", g["hidden_size"]),
        ("vocab_size", g["vocab_size"]),
        ("num_target_layers", g["num_hidden_layers"]),
        ("hidden_act", "silu"),
        ("attention_bias", False),
        ("is_causal", False),
    ):
        if raw.get(key) != expected:
            raise ValueError(f"dflash2.{key}: expected {expected!r}")
    for key in ("intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim"):
        _integer(raw, key, "dflash2")
    if raw.get("layer_types") != ["sliding_attention"] * raw["num_hidden_layers"]:
        raise ValueError("dflash2: every layer must be sliding_attention")
    if (raw.get("rope_parameters") or {}).get("rope_type", "default") != "default":
        raise ValueError("dflash2: only the default RoPE is supported")
    extra = raw.get("dflash_config")
    if not isinstance(extra, dict):
        raise ValueError("dflash2: the drafter has no dflash_config")
    for key in ("selector_rank", "conv_kernel_size", "conv_group_size"):
        _integer(extra, key, "dflash2.dflash_config")
    ids = extra.get("target_layer_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or not 0 <= i < g["num_hidden_layers"] for i in ids)
    ):
        raise ValueError("dflash2.dflash_config.target_layer_ids: expected Text layer indices")
    if g["hidden_size"] % extra["conv_group_size"]:
        raise ValueError("dflash2.dflash_config.conv_group_size must divide the hidden size")
    return dict(raw)


def _signature(store: SafetensorsSource, name: str, shape: tuple[int, ...], dtype: str) -> None:
    info = store.describe(name)
    if tuple(info.shape) != tuple(shape) or info.dtype != dtype:
        raise ValueError(f"{name}: expected {dtype}{tuple(shape)}, got {info.dtype}{tuple(info.shape)}")


def _scalar_signature(store: SafetensorsSource, name: str) -> None:
    info = store.describe(name)
    if info.dtype != "F32" or prod(info.shape) != 1:
        raise ValueError(f"{name}: expected one FP32 value, got {info.dtype}{tuple(info.shape)}")


def checked_nvfp4_source(store, prefix: str, shape: tuple[int, int], *, activation: bool) -> LogicalSource:
    """``nvfp4_source`` after checking every field: an ``input_scale`` exactly when ``activation``."""
    n, k = shape
    _signature(store, prefix + ".weight", (n, k // 2), "U8")
    _signature(store, prefix + ".weight_scale", (n, k // 16), "F8_E4M3")
    _scalar_signature(store, prefix + ".weight_scale_2")
    if activation:
        _scalar_signature(store, prefix + ".input_scale")
    elif store.has(prefix + ".input_scale"):
        raise ValueError(f"{prefix}.input_scale: a projection with 16-bit activations has no activation scale")
    return nvfp4_source(store, prefix, shape)


def padded_head_source(head: LogicalSource, rows: int) -> LogicalSource:
    """``head`` followed by rows of code 0 and scale 0 up to ``rows``, under the head's divisor."""
    n, k = head.shape
    if rows < n or head.read_encoded is None:
        raise ValueError(f"{head.label}: cannot pad {n} encoded rows to {rows}")

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= rows:
            raise ValueError(f"{head.label}: invalid encoded rows [{begin},{end})")
        codes, scales = [], []
        if begin < n:
            words = head.read_encoded(begin, min(end, n))
            codes.append(words.codes)
            scales.append(words.scales)
        pad = end - max(begin, n)
        if pad > 0:
            codes.append(torch.zeros((pad, k // 2), dtype=torch.uint8))
            scales.append(torch.zeros((pad, k // 16), dtype=torch.uint8))
        return EncodedRows("nvfp4", torch.cat(codes), torch.cat(scales), head.weight_divisor())

    def read(begin: int, end: int) -> torch.Tensor:
        stored = n * k
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        parts = []
        if begin < stored:
            parts.append(head.values(begin, min(end, stored)))
        if end > stored:
            parts.append(torch.zeros(end - max(begin, stored), dtype=torch.float32))
        return torch.cat(parts) if len(parts) != 1 else parts[0]

    return LogicalSource((rows, k), f"{head.label} + {rows - n} zero rows", read, encoded, head.weight_divisor)


class _Builder:
    def __init__(self, model: Model, store: SafetensorsSource):
        self.model = model
        self.store = store

    def add(self, name, source, *, inputs=(), direct="bf16"):
        self.model.add(Parameter(name, tuple(source.shape), source, None, tuple(inputs), direct))

    def words(self, name, source_name, shape, *, inputs=()):
        """A stored BF16 tensor with its words."""
        _signature(self.store, source_name, shape, "BF16")
        self.add(name, tensor_source(self.store, source_name, tuple(shape)), inputs=inputs)

    def nvfp4(self, name, prefix, shape, *, inputs, activation=False):
        self.add(name, checked_nvfp4_source(self.store, prefix, shape, activation=activation), inputs=inputs)

    def layer(self, g, layer):
        h, f, d = g["hidden_size"], g["intermediate_size"], g["head_dim"]
        q, kv = g["num_attention_heads"] * d, g["num_key_value_heads"] * d
        p, sp = f"text/layers/{layer}/", f"{LM}layers.{layer}."
        for role, field in (
            ("input_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("pre_ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffn_norm", "post_feedforward_layernorm"),
        ):
            self.words(p + role, sp + field + ".weight", (h,))
        for role, field, rows in (
            ("query", "q_proj", q),
            ("key", "k_proj", kv),
            ("value", "v_proj", kv),
            ("gate", "gate_proj", q),
        ):
            self.nvfp4(p + "attention/" + role, sp + "self_attn." + field, (rows, h), inputs=(p + "attention_input",))
        self.nvfp4(p + "attention/output", sp + "self_attn.o_proj", (h, q), inputs=(p + "attention_output",))
        for role in ("gate", "up"):
            self.nvfp4(p + "ffn/" + role, sp + f"mlp.{role}_proj", (f, h), inputs=(p + "ffn_input",), activation=True)
        self.nvfp4(p + "ffn/down", sp + "mlp.down_proj", (h, f), inputs=(p + "ffn_product",), activation=True)

    def dflash2(self, config, g):
        """The DFlash2 drafter (``self.store`` is the drafter's checkpoint)."""
        h = g["hidden_size"]
        nh, nkv, d = config["num_attention_heads"], config["num_key_value_heads"], config["head_dim"]
        f, layers = config["intermediate_size"], config["num_hidden_layers"]
        extra = config["dflash_config"]
        features, rank = len(extra["target_layer_ids"]), extra["selector_rank"]
        taps, group = extra["conv_kernel_size"], extra["conv_group_size"]
        coefficients = 2 * taps * (h // group)
        self.nvfp4("dflash2/feature_projection", "fc", (h, features * h), inputs=("dflash2/target_features",))
        self.words("dflash2/context_norm", "hidden_norm.weight", (h,))
        self.words("dflash2/final_norm", "norm.weight", (h,))
        for layer in range(layers):
            p, sp = f"dflash2/layers/{layer}/", f"layers.{layer}."
            a, ap = p + "attention/", sp + "self_attn."
            self.words(p + "input_norm", sp + "input_layernorm.weight", (h,))
            self.words(p + "post_attention_norm", sp + "post_attention_layernorm.weight", (h,))
            self.nvfp4(a + "query", ap + "q_proj", (nh * d, h), inputs=(a + "input",))
            for role, field in (("key", "k_proj"), ("value", "v_proj")):
                self.nvfp4(a + role, ap + field, (nkv * d, h), inputs=(a + "input", "dflash2/context"))
            for role, field in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
                self.words(a + role, ap + field + ".weight", (d,))
            self.nvfp4(a + "output", ap + "o_proj", (h, nh * d), inputs=(a + "output_input",))
            for role in ("gate", "up"):
                self.nvfp4(p + "mlp/" + role, sp + f"mlp.{role}_proj", (f, h), inputs=(p + "mlp/input",))
            self.nvfp4(p + "mlp/down", sp + "mlp.down_proj", (h, f), inputs=(p + "mlp/product",))
            for branch in ("attention_conv", "mlp_conv"):
                self.words(p + branch + "/base_kernel", sp + branch + ".base_kernel", (2, taps, h))
                self.words(
                    p + branch + "/kernel_projection",
                    sp + branch + ".kernel_projection.weight",
                    (coefficients, h),
                    inputs=(p + branch + "/input",),
                )
        s = "dflash2/candidate_selector/"
        self.words(
            s + "hidden_projection",
            "candidate_selector.hidden_projection.weight",
            (rank, h),
            inputs=("dflash2/final_hidden",),
        )
        for role in ("predecessor_codebook", "successor_codebook"):
            self.words(s + role, "candidate_selector." + role, (g["vocab_size"], rank))


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    companions = dict(companions or {})
    if components[:1] != ("text",) or not set(components[1:]) <= {"dflash2"}:
        raise ValueError("Muse Glimmer converts the text component and optionally dflash2")
    if ("dflash2" in components) != ("dflash2" in companions):
        raise ValueError("Muse Glimmer dflash2 requires its source (--source dflash2=PATH)")
    config = text_config(base.config)
    g = _geometry(config)
    records = {"text": {"config": config}}
    if "dflash2" in components:
        records["dflash2"] = {"config": dflash2_config(companions["dflash2"].config, g), "target": "text"}
    refs, resources, count, special = load_resources(
        base.root, vocab_size=g["vocab_size"], overrides=resource_overrides
    )
    records["text"]["resources"] = refs["text"]
    model = Model(records, resources=resources, token_count=count, special_token_ids=special)
    builder = _Builder(model, base)
    h, vocab = g["hidden_size"], g["vocab_size"]
    embedding = LM + "embed_tokens"
    _signature(base, embedding + ".weight", (vocab, h // 2), "U8")
    _signature(base, embedding + ".weight_scale", (vocab, h // 16), "F8_E4M3")
    _scalar_signature(base, embedding + ".weight_scale_2")
    builder.add(
        "text/token_embedding", nvfp4_row_table_source(base, [embedding], embedding + ".weight_scale_2", (vocab, h))
    )
    builder.add(
        "text/token_embedding_global_scale",
        nvfp4_row_global_scale(base, embedding + ".weight_scale_2"),
        direct="fp32",
    )
    for layer in range(g["num_hidden_layers"]):
        builder.layer(g, layer)
    builder.words("text/final_norm", LM + "norm.weight", (h,))
    head = checked_nvfp4_source(base, "lm_head", (vocab, h), activation=False)
    builder.add("text/output_head", padded_head_source(head, g["head_rows"]), inputs=("text/final_hidden",))
    if "dflash2" in components:
        _Builder(model, companions["dflash2"]).dflash2(records["dflash2"]["config"], g)
    return model
