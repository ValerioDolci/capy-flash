"""Mistral 5 (NemoChonk Nano) architecture adapter: Text config, logical parameters, expert banks, resources.

The source is the native Mistral checkpoint: ``params.json``, ``tekken.json`` and
``consolidated*.safetensors`` (with ``consolidated.safetensors.index.json`` when sharded); select
it with ``--model DIR/consolidated.safetensors.index.json`` or ``--model DIR/consolidated.safetensors``.
The logical names below are the artifact contract read by src/models/mistral5/weights.h.

Checkpoint conventions mapped here:

- ``hybrid_layer_pattern`` has one entry per sublayer ``layers.<n>``: ``M`` Gated DeltaProduct and
  ``*`` attention mixers, ``-`` dense and ``E`` MoE FFNs. A block is a mixer and at most one FFN;
  the MoE tensors (with the block's ``ffn_connection`` and ``ffn_norm``) are stored under the
  mixer's index, a dense FFN under its own. Logical names use the block index ``text/layers/<b>/``.
- The weights with a ``qscale_weight`` (attention, ``indexer.wq_b``, shared expert, dense FFN,
  ``mtp_linear``) are BF16 with FP32 ``[N, K/32]`` power-of-two block scales. They are quantized to
  ``mxfp8_e4m3fn_g32_ue8m0`` exactly as the reference loads them (``quantize_weight_to_mxfp8`` of
  the fork's ``mistral_large5/nvidia/model.py``): ``code = e4m3_rne(clamp(f32(w) / qscale, ±448))``
  and ``UE8M0 = bits(qscale) >> 23``; a scale that is not a positive normal power of two is refused
  by name.
- Routed experts are MXFP4 (``experts.<e>.w{1,2}.weight`` U8 ``[N, K/2]``, low nibble = even
  element, and ``weight_scale`` UE8M0 ``[N, K/32]``). Codes and scales are imported verbatim into
  ``mxfp4_e2m1_g32_ue8m0``; a scale word outside [2, 252] (where every nonzero weight is a normal
  BF16 number) is refused by name. Each layer's experts form
  one parent per matrix (expert IDs in order).
- Read, write and retention logits, the readout, the router weight and bias and the decay
  ``A_log``/``dt_bias`` are widened exactly to FP32; every other tensor keeps its BF16 words. The
  three depthwise convolutions ``{q,k,v}_conv1d`` (``[C, 1, 4]``, taps fastest) become one ``[4, 16896]``
  matrix, channels fastest (row j = tap j for every q|k|v channel, the layout of the GDP Ops).

The ``mtp`` component is the checkpoint's MTP layer (``mtp_*``): its config names
``Mistral5MTP``; the geometry is the Text config's ``mtp`` member. The tokenizer (``tekken.json``)
and ``params.json`` are the Text component's resources; the chat template is the family's own
(mistral_common ``InstructTokenizerV15``), not a resource.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import json
from math import prod
from pathlib import Path
from typing import Mapping

import torch

from .model import Model, Parameter
from .sources.logical import EncodedRows, LogicalSource, transpose_source
from .sources.modelopt import MXFP8, decode_mxfp8
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "Mistral5ForCausalLM"
MODEL_TYPE = "mistral5"
MTP_ARCHITECTURE = "Mistral5MTP"
MXFP4 = "mxfp4_e2m1_g32_ue8m0"
RESOURCES = ("tekken.json", "params.json")
# Admitted UE8M0 scale words of mxfp4_e2m1_g32_ue8m0 (tools/artifact/codecs/mxfp4.py).
SCALE_MIN, SCALE_MAX = 2, 252

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def is_mistral5(root: Path) -> bool:
    """A native Mistral checkpoint: ``params.json`` in the model directory."""
    return (Path(root) / "params.json").is_file()


@dataclass(frozen=True, slots=True)
class Block:
    mixer: str  # "gdp" or "attention"
    ffn: str | None  # None, "dense" or "moe"
    mixer_layer: int
    ffn_layer: int


def blocks(config: Mapping) -> tuple[Block, ...]:
    """The block table of ``hybrid_layer_pattern``; ``dsa.sharing`` must be ``full`` exactly on ``*``."""
    pattern = config["hybrid_layer_pattern"]
    sharing = config["dsa"]["sharing"].split(",")
    if len(pattern) != config["n_layers"] or len(sharing) != len(pattern):
        raise ValueError("text: hybrid_layer_pattern and dsa.sharing need n_layers entries")
    out: list[Block] = []
    for n, kind in enumerate(pattern):
        if sharing[n] != ("full" if kind == "*" else "off"):
            raise ValueError(f"text: sublayer {n}: dsa.sharing {sharing[n]!r} (no indexer sharing)")
        if kind in "M*":
            out.append(Block("attention" if kind == "*" else "gdp", None, n, n))
        elif kind in "-E":
            if not out or out[-1].ffn is not None or out[-1].mixer_layer + 1 != n:
                raise ValueError(f"text: sublayer {n}: an FFN must follow a mixer")
            last = out[-1]
            out[-1] = Block(
                last.mixer, "moe" if kind == "E" else "dense", last.mixer_layer, n if kind == "-" else last.ffn_layer
            )
        else:
            raise ValueError(f"text: unknown sublayer {kind!r}")
    return tuple(out)


def text_config(params: Mapping) -> dict:
    """``params.json`` without the vision tower, with the Text architecture and model type."""
    config = {key: value for key, value in params.items() if key != "vision_encoder"}
    config["architectures"] = [ARCHITECTURE]
    config["model_type"] = MODEL_TYPE
    if config.get("moe", {}).get("experts_fake_quant") != "mxfp4":
        raise ValueError("text: the routed experts must be MXFP4 (moe.experts_fake_quant)")
    blocks(config)
    return config


def load_resources(root: Path, overrides: Mapping[str, str | Path] | None, vocab_size: int):
    """``tekken.json`` and ``params.json`` verbatim; the token domain and the control tokens."""
    overrides = {} if overrides is None else dict(overrides)
    if overrides.keys() - set(RESOURCES):
        raise ValueError(f"resource overrides have no selected consumer: {sorted(overrides.keys() - set(RESOURCES))}")
    refs, payloads = {}, {}
    for role in RESOURCES:
        path = Path(overrides.get(role, root / role))
        data = path.read_bytes()
        if not data:
            raise ValueError(f"{path}: resource is empty")
        object_id = f"resource/text/{role}"
        refs[role] = object_id
        payloads[object_id] = data
    tekken = json.loads(payloads["resource/text/tekken.json"])
    settings = tekken["config"]
    specials = tekken["special_tokens"]
    count = settings["default_vocab_size"]
    if count != vocab_size or settings["default_num_special_tokens"] != len(specials):
        raise ValueError("tekken.json: vocabulary size or special tokens differ from params.json")
    if [token["rank"] for token in specials] != list(range(len(specials))):
        raise ValueError("tekken.json: special tokens must hold the first ranks in order")
    if len(tekken["vocab"]) < count - len(specials):
        raise ValueError("tekken.json: fewer vocabulary entries than the token domain")
    control = tuple(token["rank"] for token in specials if token.get("is_control", False))
    return refs, payloads, count, control


def _signature(store: SafetensorsSource, name: str, shape: tuple[int, ...], dtype: str) -> None:
    info = store.describe(name)
    if tuple(info.shape) != tuple(shape) or info.dtype != dtype:
        raise ValueError(f"{name}: expected {dtype}{shape}, got {info.dtype}{tuple(info.shape)}")


def mxfp8_from_qscale(words: torch.Tensor, scales: torch.Tensor, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3FN codes and UE8M0 exponents of BF16 rows ``[R, K]`` under FP32 scales ``[R, K/32]``.

    The reference's ``quantize_weight_to_mxfp8``: the BF16 weight divided by its power-of-two scale
    in FP32 (exact), clamped to the E4M3FN range and rounded to nearest even.
    """
    bits = scales.contiguous().view(torch.int32)
    exponents = (bits >> 23) & 0xFF
    if bool((bits & 0x807FFFFF).any()) or bool(((exponents < 1) | (exponents > 254)).any()):
        raise ValueError(f"{name}: every scale must be a positive normal power of two")
    rows, k = words.shape
    scaled = (words.view(rows, 1, k // 32, 32) / scales.view(rows, 1, k // 32, 1)).reshape(rows, k)
    limit = torch.finfo(torch.float8_e4m3fn)
    codes = scaled.clamp(limit.min, limit.max).to(torch.float8_e4m3fn)
    return codes.view(torch.uint8).contiguous(), exponents.to(torch.uint8).contiguous()


def qscale_mxfp8_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> LogicalSource:
    """BF16 ``prefix.weight`` quantized to MXFP8 rows under ``prefix.qscale_weight`` (mxfp8_from_qscale)."""
    n, k = shape
    weight, qscale = prefix + ".weight", prefix + ".qscale_weight"
    if k % 32:
        raise ValueError(f"{prefix}: K must be divisible by 32")

    @cache
    def checked() -> None:
        _signature(store, weight, (n, k), "BF16")
        _signature(store, qscale, (n, k // 32), "F32")

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n:
            raise ValueError(f"{prefix}: invalid encoded rows [{begin},{end})")
        checked()
        words = store.read_flat(weight, begin * k, end * k).reshape(end - begin, k)
        scales = store.read_flat(qscale, begin * (k // 32), end * (k // 32)).reshape(end - begin, k // 32)
        codes, exponents = mxfp8_from_qscale(words, scales, qscale)
        return EncodedRows(MXFP8, codes, exponents)

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, (end + k - 1) // k
        rows = encoded(first, last)
        values = decode_mxfp8(rows.codes, rows.scales)
        return values.reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource((n, k), f"{store.path}:{prefix} (bf16 -> mxfp8 by qscale_weight)", read, encoded)


def decode_mxfp4(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact values ``e2m1(code) * 2^(s - 127)`` of MXFP4 rows (FP32); the low nibble is the even element."""
    rows = codes.shape[0]
    nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(rows, -1)
    exponent = scales.to(torch.int32).repeat_interleave(32, dim=1) - 127
    return torch.ldexp(E2M1[nibbles.long()], exponent.float())


def mxfp4_expert_source(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> LogicalSource:
    """One expert matrix ``prefix.weight`` (U8, two E2M1 codes per byte) with ``prefix.weight_scale`` (UE8M0)."""
    n, k = shape
    weight, scale = prefix + ".weight", prefix + ".weight_scale"
    if k % 32:
        raise ValueError(f"{prefix}: K must be divisible by 32")

    @cache
    def checked() -> None:
        _signature(store, weight, (n, k // 2), "U8")
        _signature(store, scale, (n, k // 32), "U8")

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n:
            raise ValueError(f"{prefix}: invalid encoded rows [{begin},{end})")
        checked()
        codes = store.read_flat(weight, begin * (k // 2), end * (k // 2)).reshape(end - begin, k // 2)
        scales = store.read_flat(scale, begin * (k // 32), end * (k // 32)).reshape(end - begin, k // 32)
        if bool(((scales < SCALE_MIN) | (scales > SCALE_MAX)).any()):
            raise ValueError(f"{scale}: UE8M0 scale outside [{SCALE_MIN}, {SCALE_MAX}]")
        return EncodedRows(MXFP4, codes.contiguous(), scales.contiguous())

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        first, last = begin // k, (end + k - 1) // k
        rows = encoded(first, last)
        return decode_mxfp4(rows.codes, rows.scales).reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource((n, k), f"{store.path}:{prefix} (mxfp4)", read, encoded)


def stacked_rows_source(store: SafetensorsSource, parts: tuple[tuple[str, int], ...], width: int) -> LogicalSource:
    """Row concatenation of BF16 ``[rows, 1, width]`` (or ``[rows, width]``) tensors, in order."""
    rows = sum(count for _, count in parts)

    @cache
    def checked() -> None:
        for name, count in parts:
            info = store.describe(name)
            if info.dtype != "BF16" or tuple(info.shape) not in ((count, 1, width), (count, width)):
                raise ValueError(f"{name}: expected BF16({count}, 1, {width}), got {info.dtype}{tuple(info.shape)}")

    def read(begin: int, end: int) -> torch.Tensor:
        checked()
        pieces, cursor = [], 0
        for name, count in parts:
            size = count * width
            low, high = max(begin, cursor), min(end, cursor + size)
            if low < high:
                pieces.append(store.read_flat(name, low - cursor, high - cursor))
            cursor += size
        return torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.bfloat16)

    return LogicalSource((rows, width), f"{store.path}:rows({','.join(name for name, _ in parts)})", read)


class _Builder:
    def __init__(self, model: Model, store: SafetensorsSource, config: Mapping):
        self.model = model
        self.store = store
        self.h = config["dim"]
        self.config = config

    def add(self, name, source, *, inputs=(), direct="bf16"):
        self.model.add(Parameter(name, tuple(source.shape), source, None, tuple(inputs), direct))

    def tensor(self, name, source_name, shape, *, inputs=(), fp32=False):
        """A stored tensor with its words: FP32 stays FP32; ``fp32`` widens BF16 exactly to FP32."""
        info = self.store.describe(source_name)
        if info.dtype not in ("BF16", "F32") or tuple(info.shape) != tuple(shape):
            raise ValueError(f"{source_name}: expected BF16 or F32{tuple(shape)}, got {info.dtype}{tuple(info.shape)}")
        source = tensor_source(self.store, source_name, tuple(shape))
        self.add(name, source, inputs=inputs, direct="fp32" if fp32 or info.dtype == "F32" else "bf16")

    def grid(self, name, prefix, shape, *, inputs):
        self.add(name, qscale_mxfp8_source(self.store, prefix, tuple(shape)), inputs=inputs)

    def connection(self, p, sp):
        for role, field in (
            ("read", "reader.read_logit"),
            ("write", "writer.write_logit"),
            ("retain", "writer.discount.retention_logit"),
        ):
            self.tensor(p + role, sp + field, (3,), fp32=True)

    def gdp(self, p, sp):
        c, h = self.config["gdp"], self.h
        heads, dk, dv, hh = c["n_qk_heads"], c["qk_head_dim"], c["v_head_dim"], c["num_householder"]
        width = c["conv_kernel_size"]
        a, ap = p + "gdp/", sp + "attention."
        rows = {
            "query": heads * dk,
            "key": heads * hh * dk,
            "value": heads * hh * dv,
            "gate": heads * dv,
            "decay": heads,
            "beta": heads * hh,
        }
        fields = {"query": "wq", "key": "wk", "value": "wv", "gate": "wo_gate", "decay": "w_decay", "beta": "w_beta"}
        for role, count in rows.items():
            self.tensor(a + role, ap + fields[role] + ".weight", (count, h), inputs=(a + "input",))
        conv = tuple(
            (ap + f"{x}_conv1d.weight", rows[role]) for x, role in (("q", "query"), ("k", "key"), ("v", "value"))
        )
        stacked = stacked_rows_source(self.store, conv, width)
        self.add(a + "conv", transpose_source(stacked, (1, 0), (width, stacked.shape[0])))
        for role in ("A_log", "dt_bias"):
            self.tensor(a + role, ap + "decay." + role, (heads,), fp32=True)
        self.tensor(a + "output_norm", ap + "o_norm.weight", (heads * dv,))
        self.tensor(a + "output", ap + "wo.weight", (h, heads * dv), inputs=(a + "gated_output",))

    def attention(self, p, sp, dsa):
        h, d = self.h, self.config["head_dim"]
        nh, nkv = self.config["n_heads"], self.config["n_kv_heads"]
        a, ap, i, ip = p + "attention/", sp + "attention.", p + "indexer/", sp + "attention.indexer."
        for role, field, rows in (("query", "wq", nh * d), ("key", "wk", nkv * d), ("value", "wv", nkv * d)):
            self.grid(a + role, ap + field, (rows, h), inputs=(a + "input",))
        self.grid(a + "output", ap + "wo", (h, nh * d), inputs=(a + "attended",))
        for role in ("weight", "bias"):
            self.tensor(i + "query_norm/" + role, ip + "q_input_norm." + role, (h,))
            self.tensor(i + "key_norm/" + role, ip + "k_norm." + role, (dsa["head_dim"],))
        self.grid(i + "query", ip + "wq_b", (dsa["n_heads"] * dsa["head_dim"], h), inputs=(i + "query_input",))
        self.tensor(i + "key", ip + "wk.weight", (dsa["head_dim"], h), inputs=(i + "key_input",))
        self.tensor(i + "head_weights", ip + "weights_proj.weight", (dsa["n_heads"], h), inputs=(i + "key_input",))

    def moe(self, p, sp, *, shortcut_read):
        h, m = self.h, self.config["moe"]
        experts, f, latent = m["num_experts"], m["expert_hidden_dim"], m["expert_latent_dim"]
        shared = f * m["num_shared_experts"]
        o = p + "moe/"
        if shortcut_read:
            self.tensor(o + "shortcut_read", sp + "shortcut_moe_reader.read_logit", (3,), fp32=True)
        self.tensor(o + "shortcut_norm", sp + "shortcut_moe_pre_norm.weight", (h,))
        self.tensor(o + "router", sp + "gate.weight", (experts, h), inputs=(o + "shortcut",), fp32=True)
        self.tensor(o + "router_bias", sp + "router_biases", (experts,), fp32=True)
        self.tensor(o + "down", sp + "routed_expert_down_proj.weight", (latent, h), inputs=(o + "shortcut",))
        self.tensor(o + "latent_norm", sp + "routed_expert_norm.weight", (latent,))
        self.tensor(o + "up", sp + "routed_expert_up_proj.weight", (h, latent), inputs=(o + "latent",))
        self.grid(o + "shared/up", sp + "shared_experts.w1", (shared, h), inputs=(o + "shared/input",))
        self.grid(o + "shared/down", sp + "shared_experts.w2", (h, shared), inputs=(o + "shared/hidden",))
        names = {"up": [], "down": []}
        for e in range(experts):
            ep, sep = o + f"experts/{e}/", sp + f"experts.{e}."
            up = mxfp4_expert_source(self.store, sep + "w1", (f, latent))
            down = mxfp4_expert_source(self.store, sep + "w2", (latent, f))
            self.add(ep + "up", up, inputs=(o + "expert_input",))
            self.add(ep + "down", down, inputs=(ep + "product",))
            names["up"].append(ep + "up")
            names["down"].append(ep + "down")
        self.model.packing_groups.append(tuple(names["up"]))
        self.model.packing_groups.append(tuple(names["down"]))

    def dense(self, p, sp):
        h, f = self.h, self.config["hidden_dim"]
        self.grid(p + "ffn/up", sp + "ffn.ffn.w1", (f, h), inputs=(p + "ffn/input",))
        self.grid(p + "ffn/down", sp + "ffn.ffn.w2", (h, f), inputs=(p + "ffn/hidden",))

    def block(self, b: int, block: Block):
        p, sm, sf = f"text/layers/{b}/", f"layers.{block.mixer_layer}.", f"layers.{block.ffn_layer}."
        self.connection(p + "attn_conn/", sm + "attention_connection.")
        self.tensor(p + "attn_norm", sm + "attention_norm.weight", (self.h,))
        if block.mixer == "gdp":
            self.gdp(p, sm)
        else:
            self.attention(p, sm, self.config["dsa"])
        if block.ffn is None:
            return
        self.connection(p + "ffn_conn/", sf + "ffn_connection.")
        self.tensor(p + "ffn_norm", sf + "ffn_norm.weight", (self.h,))
        if block.ffn == "moe":
            self.moe(p, sm, shortcut_read=True)
        else:
            self.dense(p, sf)

    def mtp(self):
        h = self.h
        for role, field in (
            ("embedding_norm", "mtp_norm_e"),
            ("hidden_norm", "mtp_norm_h"),
            ("final_norm", "mtp_norm"),
        ):
            self.tensor("mtp/" + role, field + ".weight", (h,))
        self.grid("mtp/stem", "mtp_linear", (h, 2 * h), inputs=("mtp/stem_input",))
        p, sp = "mtp/layers/0/", "mtp_layers.0."
        self.tensor(p + "attn_norm", sp + "attention_norm.weight", (h,))
        self.tensor(p + "ffn_norm", sp + "ffn_norm.weight", (h,))
        self.attention(p, sp, self.config["mtp"]["dsa"])
        self.moe(p, sp, shortcut_read=False)


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    resource_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    selected = set(components)
    if "text" not in selected or selected - {"text", "mtp"}:
        raise ValueError("Mistral 5 supports the text and mtp components")
    params = json.loads((base.root / "params.json").read_text())
    config = text_config(params)
    if "mtp" in selected and not config.get("mtp"):
        raise ValueError("mtp: params.json has no mtp member")
    records = {"text": {"config": config}}
    if "mtp" in selected:
        records["mtp"] = {"config": {"architectures": [MTP_ARCHITECTURE]}, "target": "text"}
    refs, resources, count, control = load_resources(base.root, resource_overrides, config["vocab_size"])
    records["text"]["resources"] = refs
    model = Model(records, resources=resources, token_count=count, special_token_ids=control)
    builder = _Builder(model, base, config)
    h, v = config["dim"], config["vocab_size"]
    builder.tensor("text/token_embedding", "tok_embeddings.weight", (v, h))
    head_inputs = ("text/final_hidden",) + (("mtp/final_hidden",) if "mtp" in selected else ())
    builder.tensor("text/output_head", "output.weight", (v, h), inputs=head_inputs)
    builder.tensor("text/final_norm", "norm.weight", (h,))
    builder.tensor("text/readout", "wide_residual_readout.read_logit", (3,), fp32=True)
    for b, block in enumerate(blocks(config)):
        builder.block(b, block)
    if "mtp" in selected:
        builder.mtp()
    if prod(model.parameters["text/token_embedding"].shape) != v * h:
        raise ValueError("text: embedding geometry")
    return model
