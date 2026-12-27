"""PEFT LoRA converter (``tools/convert/glimmer_lora.py``) on tiny adapters with distinct dimensions.

Shapes and site names are written here from docs/maintainer/glimmer-lora.md, not from the tool.
"""

from __future__ import annotations

import json
import math

import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.codecs.direct import decode_direct
from tools.artifact.reader import Artifact
from tools.convert.glimmer_lora import Geometry, convert_adapter, main

TINY = Geometry(8, 12, 2, 2, 1, 3)
# PEFT module -> site, output features, input features
MODULES = {
    "self_attn.q_proj": ("attention/query", 6, 8),
    "self_attn.k_proj": ("attention/key", 3, 8),
    "self_attn.v_proj": ("attention/value", 3, 8),
    "self_attn.gate_proj": ("attention/gate", 6, 8),
    "self_attn.o_proj": ("attention/output", 8, 6),
    "mlp.gate_proj": ("ffn/gate", 12, 8),
    "mlp.up_proj": ("ffn/up", 12, 8),
    "mlp.down_proj": ("ffn/down", 8, 12),
}
ALL = [(layer, module) for layer in range(2) for module in MODULES]
PREFIX = "base_model.model.model.language_model.layers."
O_A, O_B = (f"{PREFIX}0.self_attn.o_proj.lora_{factor}.weight" for factor in "AB")


def _config(**changes) -> dict:
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B",
        "bias": "none",
        "init_lora_weights": True,
        "r": 2,
        "lora_alpha": 3,
        "rank_pattern": {},
        "alpha_pattern": {},
        "target_modules": ["o_proj"],
        "megatron_core": "megatron.core",
        "use_dora": False,
        "loftq_config": {},
    }
    return config | changes


def _tensors(modules=ALL, rank=lambda layer, module: 2, dtype=torch.bfloat16, prefix=PREFIX, tail=".weight") -> dict:
    generator = torch.Generator().manual_seed(7)
    out = {}
    for layer, module in modules:
        _, rows, columns = MODULES[module]
        r = rank(layer, module)
        for factor, shape in (("A", (r, columns)), ("B", (rows, r))):
            value = torch.randn(shape, generator=generator, dtype=torch.float32)
            out[f"{prefix}{layer}.{module}.lora_{factor}{tail}"] = value.to(dtype)
    return out


def _convert(tmp_path, config, tensors, **kwargs):
    adapter = tmp_path / "source"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    save_file(tensors, adapter / "adapter_model.safetensors")
    out = tmp_path / "out" / "tiny.lora.ninfer"
    convert_adapter(adapter, out, geometry=TINY, **kwargs)
    return out


def _read(path):
    with Artifact.open(path) as artifact:
        tensors = {obj.id: decode_direct(artifact.read_object(obj.id), "bf16", obj.shape) for obj in artifact.objects}
        assert {(obj.format, obj.layout) for obj in artifact.objects} == {("bf16", "contiguous_le_v1")}
        return artifact.directory, tensors


@pytest.mark.parametrize(
    "changes, rank, scaling",
    [
        ({}, lambda layer, module: 2, lambda layer, module: 1.5),
        ({"use_rslora": True}, lambda layer, module: 2, lambda layer, module: 3 / math.sqrt(2)),
        (
            # Suffix match, regular expression, and first match wins.
            {"rank_pattern": {"mlp.gate_proj": 4, "gate_proj": 1}, "alpha_pattern": {r"layers\.1\..*o_proj": 5}},
            lambda layer, module: {"mlp.gate_proj": 4, "self_attn.gate_proj": 1}.get(module, 2),
            lambda layer, module: {"mlp.gate_proj": 0.75, "self_attn.gate_proj": 3.0}.get(
                module, 2.5 if (layer, module) == (1, "self_attn.o_proj") else 1.5
            ),
        ),
    ],
    ids=["alpha_over_r", "rslora", "patterns"],
)
def test_file_holds_the_peft_update(tmp_path, changes, rank, scaling):
    source = _tensors(rank=rank)
    directory, stored = _read(_convert(tmp_path, _config(**changes), source))
    config = directory.components["text"]["config"]
    sites = config.pop("sites")
    assert config == {
        "kind": "lora",
        "format_version": 1,
        "architecture": "MuseGlimmerForCausalLM",
        "base_model": "muse-glimmer-1.5-30b",
        "name": "tiny",
        "hidden_size": 8,
        "intermediate_size": 12,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 3,
    }
    assert (directory.bindings, directory.uses, directory.metadata) == ({}, (), {})
    assert set(directory.components) == {"text"}
    assert len(sites) == len(ALL) and len(stored) == 2 * len(ALL)
    for layer, module in ALL:
        site = f"text/layers/{layer}/{MODULES[module][0]}"
        a, b = (source[f"{PREFIX}{layer}.{module}.lora_{factor}.weight"] for factor in "AB")
        # Stored as trained, bit for bit: scaling is beside the factors, not in them.
        assert torch.equal(stored[site + "/lora_a"].view(torch.int16), a.view(torch.int16))
        assert torch.equal(stored[site + "/lora_b"].view(torch.int16), b.view(torch.int16))
        assert sites[site] == {"rank": rank(layer, module), "scaling": scaling(layer, module)}
        update = sites[site]["scaling"] * stored[site + "/lora_b"].double() @ stored[site + "/lora_a"].double()
        assert torch.equal(update, scaling(layer, module) * b.double() @ a.double())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_partial_sites_other_names_and_rounding(tmp_path, dtype):
    modules = [(1, "mlp.gate_proj"), (0, "self_attn.gate_proj")]
    source = _tensors(modules, dtype=dtype, prefix="base_model.model.model.layers.", tail=".default.weight")
    name = "base_model.model.model.layers.1.mlp.gate_proj.lora_A.default.weight"
    # Ties go to even; a value just above one rounds up.
    source[name][0, :3] = torch.tensor([1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-8 + 2**-10], dtype=dtype)
    directory, stored = _read(_convert(tmp_path, _config(target_modules=["gate_proj"]), source, name="My LoRA"))
    config = directory.components["text"]["config"]
    assert config["name"] == "My LoRA"
    assert list(config["sites"]) == ["text/layers/0/attention/gate", "text/layers/1/ffn/gate"]
    assert stored["text/layers/0/attention/gate/lora_b"].shape == (6, 2)
    assert stored["text/layers/1/ffn/gate/lora_b"].shape == (12, 2)
    a = stored["text/layers/1/ffn/gate/lora_a"]
    assert a[0, :3].tolist() == [1.0, 1 + 2**-6, 1 + 2**-7]
    assert (a.double() - source[name].double()).abs().le(source[name].double().abs() * 2**-8).all()


@pytest.mark.parametrize(
    "base", ["meta-models/Muse-Glimmer-1.5-30B-INT4", "unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit"]
)
def test_accepts_the_quantized_releases(tmp_path, base):
    tensors = _tensors([(0, "self_attn.o_proj")])
    directory, _ = _read(_convert(tmp_path, _config(base_model_name_or_path=base), tensors))
    assert directory.provenance["base_model_name_or_path"] == base


def _set(name, value):
    return lambda tensors: tensors.__setitem__(name, value)


def _fill(value):
    return lambda tensors: tensors[O_A].__setitem__((0, 0), value)


def _extra(name, *shape):
    return _set(name, torch.ones(shape or (1,)))


BASE = "base_model_name_or_path"
REFUSALS = {
    "peft_type": ({"peft_type": "LOHA"}, None, "peft_type"),
    "base_null": ({BASE: None}, None, "meta-models/Muse-Glimmer-1.5-30B-NVFP4"),
    "base_1_0": ({BASE: "meta-models/Muse-Glimmer-30B"}, None, BASE),
    "bias": ({"bias": "all"}, None, "bias"),
    "lora_bias": ({"lora_bias": True}, None, "lora_bias"),
    "dora": ({"use_dora": True}, None, "use_dora"),
    "modules_to_save": ({"modules_to_save": ["lm_head"]}, None, "modules_to_save"),
    "trainable_tokens": ({"trainable_token_indices": [1]}, None, "trainable_token_indices"),
    "fan_in_fan_out": ({"fan_in_fan_out": True}, None, "fan_in_fan_out"),
    "layer_replication": ({"layer_replication": [[0, 1]]}, None, "layer_replication"),
    "alora": ({"alora_invocation_tokens": [1]}, None, "alora_invocation_tokens"),
    "unknown_key": ({"future_option": {"x": 1}}, None, "future_option"),
    "pissa": ({"init_lora_weights": "pissa_niter_4"}, None, "init_lora_weights"),
    "target_without_tensors": ({"target_modules": ["o_proj", "k_proj"]}, None, "'k_proj'"),
    "rank_mismatch": ({"r": 3}, None, "expected"),
    "rank_zero": ({"r": 0}, None, "rank 0"),
    "rank_65": ({"rank_pattern": {"o_proj": 65}}, None, "rank 65"),
    "alpha": ({"lora_alpha": None}, None, "lora_alpha"),
    "missing_b": ({}, lambda tensors: tensors.pop(O_B), "lora_B is missing"),
    "missing_a": ({}, lambda tensors: tensors.pop(O_A), "lora_A is missing"),
    "shape": ({}, _set(O_A, torch.ones(2, 7)), "shape"),
    "layer": ({}, _extra(PREFIX + "2.self_attn.o_proj.lora_A.weight", 2, 6), "2 layers"),
    "duplicate": ({}, _extra(O_A.replace("language_model.", ""), 2, 6), "duplicate"),
    "magnitude": ({}, _extra(PREFIX + "0.self_attn.o_proj.lora_magnitude_vector"), "magnitude"),
    "bias_tensor": ({}, _extra(PREFIX + "0.self_attn.o_proj.lora_B.bias"), "bias"),
    "lm_head": ({}, _extra("base_model.model.lm_head.lora_A.weight"), "lm_head"),
    "embedding": ({}, _extra("base_model.model.model.language_model.embed_tokens.lora_embedding_A"), "embed"),
    "norm": ({}, _extra("base_model.model.model.language_model.norm.weight"), "norm"),
    "vision": ({}, _extra("base_model.model.model.vision_tower.layers.0.mlp.up_proj.lora_A.weight"), "vision"),
    "other_leaf": ({}, _extra(PREFIX + "0.mlp.q_proj.lora_A.weight"), "mlp.q_proj"),
    "nan": ({}, _fill(math.nan), "NaN"),
    "infinity": ({}, _fill(math.inf), "infinity"),
    "overflow": ({}, _fill(torch.finfo(torch.float32).max), "overflows"),
    "dtype": ({}, _set(O_A, torch.ones(2, 6, dtype=torch.float64)), "dtype"),
    "empty": ({}, lambda tensors: tensors.clear(), "no tensors"),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_refuses(tmp_path, case):
    changes, edit, message = REFUSALS[case]
    tensors = _tensors([(0, "self_attn.o_proj"), (0, "mlp.up_proj")], dtype=torch.float32)
    if edit is not None:
        edit(tensors)
    with pytest.raises(ValueError, match=message) as error:
        _convert(tmp_path, _config(**changes), tensors)
    assert "\n" not in str(error.value)
    assert not list((tmp_path / "out").glob("*"))


def test_command_line_reports_errors_and_never_overwrites(tmp_path, capsys):
    out = tmp_path / "tiny.lora.ninfer"
    out.write_bytes(b"keep")
    assert main(["--adapter", str(tmp_path), "--out", str(out)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert out.read_bytes() == b"keep"
    assert main(["--adapter", str(tmp_path), "--out", str(tmp_path / "new.lora.ninfer")]) == 1
    assert "adapter_config.json" in capsys.readouterr().err
