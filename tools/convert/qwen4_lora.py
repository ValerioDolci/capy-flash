"""Convert a PEFT LoRA directory for Qwen4 35B-A3B into a ``.lora.ninfer`` adapter file.

    python3 -m tools.convert.qwen4_lora --adapter PEFT_DIR --out FILE.lora.ninfer [--name NAME]

The file format is docs/maintainer/qwen4-lora.md. Attention, linear attention and the shared expert
are supported; an adapter that touches anything else is refused. The modules that ``target_modules``
selects must be exactly those with tensors, so a truncated or partly saved adapter is refused too.
B keeps the checkpoint's row order and ``scaling`` is stored beside the factors: the engine applies both.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from tools.convert import lora_core
from tools.convert.lora_core import AdapterError, Site

WEIGHTS = "adapter_model.safetensors"
WEIGHT_SUFFIXES = set(".bin .ckpt .gguf .h5 .msgpack .npy .npz .onnx .pickle .pkl .pt .pth .safetensors".split())
FULL, LINEAR = "full_attention", "linear_attention"
ROUTED_EXPERTS = 256
VISION_LAYERS = 27

SITES = {
    "self_attn.q_proj": "attention/query_gate",
    "self_attn.k_proj": "attention/key",
    "self_attn.v_proj": "attention/value",
    "self_attn.o_proj": "attention/output",
    "linear_attn.in_proj_qkv": "gdn/qkv",
    "linear_attn.in_proj_z": "gdn/z",
    "linear_attn.in_proj_a": "gdn/a_projection",
    "linear_attn.in_proj_b": "gdn/b_projection",
    "linear_attn.out_proj": "gdn/output",
    "mlp.shared_expert.gate_proj": "moe/shared/gate",
    "mlp.shared_expert.up_proj": "moe/shared/up",
    "mlp.shared_expert.down_proj": "moe/shared/down",
}
MIXERS = {"self_attn": FULL, "linear_attn": LINEAR}
TENSOR_NAME = re.compile(
    r"base_model\.model\.(?P<module>model\.(?:language_model\.)?layers\.(?P<layer>0|[1-9][0-9]*)\."
    r"(?P<leaf>(?:self_attn|linear_attn|mlp\.shared_expert)\.[a-z_]+))\.lora_(?P<factor>[AB])(?:\.default)?\.weight"
)


@dataclass(frozen=True, slots=True)
class Geometry:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    linear_num_key_heads: int
    linear_key_head_dim: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    shared_expert_intermediate_size: int
    layer_types: tuple[str, ...]

    def site_shape(self, site: str) -> tuple[int, int]:
        """(output, input) features of the projection."""
        h, f, hv = self.hidden_size, self.shared_expert_intermediate_size, self.linear_num_value_heads
        q, kv = self.num_attention_heads * self.head_dim, self.num_key_value_heads * self.head_dim
        gk, gv = self.linear_num_key_heads * self.linear_key_head_dim, hv * self.linear_value_head_dim
        return {
            "attention/query_gate": (2 * q, h),
            "attention/key": (kv, h),
            "attention/value": (kv, h),
            "attention/output": (h, q),
            "gdn/qkv": (2 * gk + gv, h),
            "gdn/z": (gv, h),
            "gdn/a_projection": (hv, h),
            "gdn/b_projection": (hv, h),
            "gdn/output": (h, gv),
            "moe/shared/gate": (f, h),
            "moe/shared/up": (f, h),
            "moe/shared/down": (h, f),
        }[site]


QWEN4_35B_A3B = Geometry(
    2048, 40, 16, 2, 256, 16, 128, 32, 128, 512, tuple(FULL if i % 4 == 3 else LINEAR for i in range(40))
)


def _text_modules(prefix: str, geometry: Geometry) -> tuple[set[str], list[str]]:
    """The supported modules, and the others that a target could select."""
    supported = set()
    hyper = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
    others = ["lm_head", prefix + "embed_tokens"]
    others += [f"{prefix}hyper_connection_mixer.{leaf}" for leaf in hyper[:2]]
    others += [f"model.visual.{leaf}" for leaf in ("patch_embed.proj", "merger.linear_fc1", "merger.linear_fc2")]
    for leaf in ("attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"):
        others += [f"model.visual.blocks.{layer}.{leaf}" for layer in range(VISION_LAYERS)]
    for layer, kind in enumerate(geometry.layer_types):
        base = f"{prefix}layers.{layer}."
        supported |= {base + leaf for leaf in SITES if MIXERS.get(leaf.split(".")[0], kind) == kind}
        others += [base + leaf for leaf in ("mlp.gate", "mlp.shared_expert_gate", "mlp.experts")]
        others += [f"{base}{part}_hyper_connection.{leaf}" for part in ("attn", "mlp") for leaf in hyper]
        # PLE sits on one linear layer, which the file does not record.
        extra = ("self_attn.indexer.index_qk_proj",) if kind == FULL else ("ple.key_proj", "ple.value_proj")
        others += [base + leaf for leaf in extra]
        for role in ("gate", "up", "down"):
            others += [f"{base}mlp.experts.{expert}.{role}_proj" for expert in range(ROUTED_EXPERTS)]
    return supported, others


def _selector(config: dict, key: str):
    """PEFT's rule: a string must match the whole path, a list entry the path or its end after a dot."""
    value = config.get(key)
    if isinstance(value, str):
        try:
            return re.compile(value).fullmatch
        except re.error as error:
            raise AdapterError(f"{key}: invalid pattern {value!r}: {error}") from error
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise AdapterError(f"{key} {value!r} is not a pattern or a list of module names")
    names, ends = set(value), tuple("." + item for item in value)
    return lambda path: path in names or path.endswith(ends)


def _first(paths) -> str:
    paths = sorted(paths)
    return ", ".join(paths[:3]) + (f" and {len(paths) - 3} more" if len(paths) > 3 else "")


def _check(adapter: Path, config: dict, modules: set[str], geometry: Geometry) -> None:
    for path in sorted(adapter.rglob("*")):
        if path.suffix.lower() in WEIGHT_SUFFIXES and path != adapter / WEIGHTS:
            raise AdapterError(f"{path.relative_to(adapter)}: another weight file, which may hold more changes")
    for key in ("layers_to_transform", "layers_pattern"):
        if config.get(key) not in (None, [], ""):
            raise AdapterError(f"{key} = {config[key]!r} is not supported")
    prefixes = {module[: module.index("layers.")] for module in modules}
    if len(prefixes) != 1:
        raise AdapterError(f"tensor names mix the module paths {_first(prefixes)}")
    supported, others = _text_modules(prefixes.pop(), geometry)
    if wrong := modules - supported:
        raise AdapterError(f"{_first(wrong)}: the layer is of the other attention type")
    if str(config.get("target_modules")).lower() == "all-linear":
        raise AdapterError("target_modules 'all-linear' is not supported: it selects routed experts and the router")
    targeted = _selector(config, "target_modules")
    excluded = _selector(config, "exclude_modules") if config.get("exclude_modules") else lambda path: False
    selected = {path for path in supported if targeted(path) and not excluded(path)}
    if refused := [path for path in others if targeted(path) and not excluded(path)]:
        raise AdapterError(f"target_modules selects unsupported modules: {_first(refused)}")
    if missing := selected - modules:
        raise AdapterError(f"target_modules selects modules without tensors: {_first(missing)}")
    if extra := modules - selected:
        raise AdapterError(f"tensors for modules that target_modules does not select: {_first(extra)}")


SPEC = lora_core.Spec(
    converter="tools.convert.qwen4_lora",
    architecture="Qwen4ExpForCausalLM",
    base_model="qwen4-35b-a3b",
    base_models=("Qwen/Qwen4-35B-A3B",),
    sites=SITES,
    tensor_name=TENSOR_NAME,
    check=_check,
)


def convert_adapter(
    adapter: Path, out: Path, name: str | None = None, geometry: Geometry = QWEN4_35B_A3B
) -> dict[str, Site]:
    return lora_core.convert_adapter(SPEC, geometry, adapter, out, name)


def main(argv: list[str] | None = None) -> int:
    return lora_core.main(SPEC, QWEN4_35B_A3B, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
