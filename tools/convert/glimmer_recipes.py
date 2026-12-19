"""Muse Glimmer NVFP4 representation recipe (``--recipe muse_glimmer_nvfp4``).

Nothing is re-quantised. Every NVFP4 projection of the checkpoint (attention, attention gate, FFN and
output head; the drafter's projections and feature projection) is imported with its codes, E4M3 block
scales and weight divisor (``import_encoded``). The Text layers' FFN Uses (``ffn_input`` and
``ffn_product``) allow A4 activations with the checkpoint's static activation divisors; every other
Use is A16Only. The embedding's row-NVFP4 words are copied into ``nvfp4_row_e4m3_g16``
(``row_interleaved_v1``, ``import_verbatim``) with G beside it in FP32. Norms, convolutions, the
drafter's kernel projections and its candidate selector keep their BF16 words.

Parents: per Text layer ``attention/{query,key,value,gate}`` (one Linear reads the attention input)
and ``ffn/{gate,up}``; per drafter layer ``attention/{key,value}`` (also the context's projection)
and ``mlp/{gate,up}``, with the query alone: a view of rows of an NVFP4 parent is not a native
Weight, so the context's Use covers a whole parent. A parent stores one weight divisor and the A4
``ffn/{gate,up}`` parent's input takes one activation divisor, so the members of each parent must
state the same ones; the recipe refuses a checkpoint whose members differ, naming the tensor.
"""

from __future__ import annotations

from tools.convert.methods import import_encoded
from tools.convert.official_recipes import NVFP4_ROW, import_verbatim

TEXT_MODEL_TYPE = "muse_glimmer_text"
# Projections the checkpoint stores in BF16; every other projection is NVFP4.
_BF16_PROJECTIONS = ("/kernel_projection", "dflash2/candidate_selector/hidden_projection")
# Text Uses with A4 activations: the inputs of the FFN projections.
_A4_INPUTS = ("/ffn_input", "/ffn_product")


def _encoded_format(source) -> str | None:
    return None if source.read_encoded is None else source.read_encoded(0, 1).format


def _same_word(model, names, accessor: str, role: str) -> None:
    first = model.parameters[names[0]].source
    word = getattr(first, accessor)()
    for name in names[1:]:
        source = model.parameters[name].source
        other = getattr(source, accessor)()
        if other != word:
            raise ValueError(
                f"{source.label}: {role} {other.hex()} differs from {word.hex()} of {first.label}; "
                f"the parent {', '.join(names)} stores one"
            )


def _parent(model, recipe, names, *, activation=False) -> None:
    _same_word(model, names, "weight_divisor", "NVFP4 weight divisor")
    if activation:
        _same_word(model, names, "input_divisor", "activation divisor")
    recipe.group(names)


def muse_glimmer_nvfp4(model, recipe, sources):
    del sources
    if model.config.get("model_type") != TEXT_MODEL_TYPE:
        raise ValueError("muse_glimmer_nvfp4 requires a Muse Glimmer Text component")
    for name, parameter in model.parameters.items():
        if name == "text/token_embedding":
            if _encoded_format(parameter.source) != NVFP4_ROW:
                raise ValueError(f"{name}: expected the checkpoint's NVFP4 rows")
            recipe.assign(name, format=NVFP4_ROW, layout="row_interleaved_v1", method=import_verbatim)
        elif parameter.projection and not name.endswith(_BF16_PROJECTIONS):
            if _encoded_format(parameter.source) != "nvfp4":
                raise ValueError(f"{name}: expected NVFP4 checkpoint words")
            recipe.assign(name, format="nvfp4", method=import_encoded)
            if name.startswith("text/"):
                for input_name in parameter.inputs:
                    if input_name.endswith(_A4_INPUTS):
                        recipe.use(name, input_name, activation_policy="AllowA4")
    for layer in range(model.config["num_hidden_layers"]):
        p = f"text/layers/{layer}/"
        _parent(model, recipe, [p + "attention/" + role for role in ("query", "key", "value", "gate")])
        _parent(model, recipe, [p + "ffn/gate", p + "ffn/up"], activation=True)
    if "dflash2" in model.components:
        for layer in range(model.components["dflash2"]["config"]["num_hidden_layers"]):
            p = f"dflash2/layers/{layer}/"
            _parent(model, recipe, [p + "attention/key", p + "attention/value"])
            _parent(model, recipe, [p + "mlp/gate", p + "mlp/up"])
