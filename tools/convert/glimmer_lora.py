"""Convert a PEFT LoRA directory for Muse Glimmer 1.5 into a ``.lora.ninfer`` adapter file.

    python3 -m tools.convert.glimmer_lora --adapter PEFT_DIR --out FILE.lora.ninfer [--name NAME]

The file format is docs/maintainer/glimmer-lora.md. The tensors in ``adapter_model.safetensors``
decide what is adapted, not ``target_modules``: every one of them must belong to a supported
projection, or the adapter is refused. A and B are stored in BF16 (F32 and F16 factors are rounded to
it, BF16 ones kept bit for bit) and ``scaling`` beside them; it is never folded into a factor. Neither
the base checkpoint nor a GPU is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

from tools.convert import lora_core
from tools.convert.lora_core import Site

# Muse Glimmer 1.5 and its quantized releases, under the names an adapter's config gives its base. unsloth's
# weight files are Meta's, hash for hash; its bnb-4bit repository is what its trainer loads in 4 bits.
BASE_MODELS = (
    "meta-models/Muse-Glimmer-1.5-30B",
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    "meta-models/Muse-Glimmer-1.5-30B-INT4",
    "unsloth/Muse-Glimmer-1.5-30B",
    "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit",
)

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


SPEC = lora_core.Spec(
    converter="tools.convert.glimmer_lora",
    architecture="MuseGlimmerForCausalLM",
    base_model="muse-glimmer-1.5-30b",
    base_models=BASE_MODELS,
    sites=SITES,
    tensor_name=TENSOR_NAME,
)


def convert_adapter(
    adapter: Path, out: Path, name: str | None = None, geometry: Geometry = MUSE_GLIMMER_1_5
) -> dict[str, Site]:
    return lora_core.convert_adapter(SPEC, geometry, adapter, out, name)


def main(argv: list[str] | None = None) -> int:
    return lora_core.main(SPEC, MUSE_GLIMMER_1_5, __doc__.splitlines()[0], argv)


if __name__ == "__main__":
    raise SystemExit(main())
