"""PEFT LoRA converter (``tools/convert/qwen4_lora.py``) on tiny adapters with distinct dimensions.

Shapes and site names are written here from docs/maintainer/qwen4-lora.md, not from the tool.
"""

from __future__ import annotations

import json
import math

import pytest
from safetensors.torch import save_file
import torch

from tools.artifact.codecs.direct import decode_direct
from tools.artifact.reader import Artifact
from tools.convert.qwen4_lora import QWEN4_35B_A3B, Geometry, convert_adapter, main

TYPES = ["full_attention" if layer % 4 == 3 else "linear_attention" for layer in range(40)]
TINY = Geometry(7, 40, 2, 1, 3, 2, 4, 5, 2, 11, tuple(TYPES))
# PEFT module -> site, output features, input features
MODULES = {
    "self_attn.q_proj": ("attention/query_gate", 12, 7),
    "self_attn.k_proj": ("attention/key", 3, 7),
    "self_attn.v_proj": ("attention/value", 3, 7),
    "self_attn.o_proj": ("attention/output", 7, 6),
    "linear_attn.in_proj_qkv": ("gdn/qkv", 26, 7),
    "linear_attn.in_proj_z": ("gdn/z", 10, 7),
    "linear_attn.in_proj_a": ("gdn/a_projection", 5, 7),
    "linear_attn.in_proj_b": ("gdn/b_projection", 5, 7),
    "linear_attn.out_proj": ("gdn/output", 7, 10),
    "mlp.shared_expert.gate_proj": ("moe/shared/gate", 11, 7),
    "mlp.shared_expert.up_proj": ("moe/shared/up", 11, 7),
    "mlp.shared_expert.down_proj": ("moe/shared/down", 7, 11),
}
OTHER = {"full_attention": "linear_attn", "linear_attention": "self_attn"}
ALL = [(layer, module) for layer in range(40) for module in MODULES if not module.startswith(OTHER[TYPES[layer]])]
ATTENTION = [(layer, module) for layer, module in ALL if module.startswith("self_attn")]
WRAPPED, PLAIN = "base_model.model.model.language_model.", "base_model.model.model."
O_A, O_B = (f"{WRAPPED}layers.3.self_attn.o_proj.lora_{factor}.weight" for factor in "AB")


def _config(**changes) -> dict:
    config = {
        "peft_type": "LORA",
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "bias": "none",
        "init_lora_weights": True,
        "r": 2,
        "lora_alpha": 3,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "layers_to_transform": None,
        "use_dora": False,
    }
    return config | changes


def _tensors(modules, prefix=WRAPPED, tail=".weight", dtype=torch.bfloat16) -> dict:
    generator = torch.Generator().manual_seed(7)
    out = {}
    for layer, module in modules:
        _, rows, columns = MODULES[module]
        for factor, shape in (("A", (2, columns)), ("B", (rows, 2))):
            value = torch.randn(shape, generator=generator, dtype=torch.float32)
            out[f"{prefix}layers.{layer}.{module}.lora_{factor}{tail}"] = value.to(dtype)
    return out


def _convert(tmp_path, config, tensors, files=()):
    adapter = tmp_path / "source"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps(config))
    save_file(tensors, adapter / "adapter_model.safetensors")
    for file in files:
        (adapter / file).parent.mkdir(exist_ok=True)
        (adapter / file).write_bytes(b"x")
    out = tmp_path / "out" / "tiny.lora.ninfer"
    convert_adapter(adapter, out, geometry=TINY)
    with Artifact.open(out) as artifact:
        stored = {obj.id: decode_direct(artifact.read_object(obj.id), "bf16", obj.shape) for obj in artifact.objects}
        assert {(obj.format, obj.layout) for obj in artifact.objects} == {("bf16", "contiguous_le_v1")}
        return artifact.directory, stored


@pytest.mark.parametrize("rslora, scaling", [(False, 1.5), (True, 3 / math.sqrt(2))])
def test_file_holds_the_peft_update(tmp_path, rslora, scaling):
    source = _tensors(ALL)
    # Full paths: "gate_proj" alone would select routed experts too.
    config = _config(use_rslora=rslora, target_modules=list(MODULES), exclude_modules=".*(visual|mtp).*")
    directory, stored = _convert(tmp_path, config, source, ["REVISION", "README.md"])
    text = directory.components["text"]["config"]
    sites = text.pop("sites")
    assert text == {
        "kind": "lora",
        "format_version": 1,
        "architecture": "Qwen4ExpForCausalLM",
        "base_model": "qwen4-35b-a3b",
        "name": "tiny",
        "hidden_size": 7,
        "num_hidden_layers": 40,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 3,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 4,
        "linear_num_value_heads": 5,
        "linear_value_head_dim": 2,
        "shared_expert_intermediate_size": 11,
        "layer_types": TYPES,
    }
    assert set(directory.components) == {"text"}
    assert (directory.bindings, directory.uses, directory.metadata) == ({}, (), {})
    assert len(ALL) == len(sites) == 310 and len(stored) == 620
    for layer, module in ALL:
        site = f"text/layers/{layer}/{MODULES[module][0]}"
        assert sites[site] == {"rank": 2, "scaling": scaling}
        for factor in "AB":  # as trained, bit for bit: no scaling, no reordering
            expected = source[f"{WRAPPED}layers.{layer}.{module}.lora_{factor}.weight"]
            assert torch.equal(stored[f"{site}/lora_{factor.lower()}"].view(torch.int16), expected.view(torch.int16))


def test_the_published_geometry():
    assert QWEN4_35B_A3B == Geometry(2048, 40, 16, 2, 256, 16, 128, 32, 128, 512, tuple(TYPES))


UP_34 = [(34, "mlp.shared_expert.up_proj")]
SELECTIONS = {
    "partial_layers": (["model.layers.34.mlp.shared_expert.up_proj"], UP_34, PLAIN),
    "regex": (r"model\.language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj", ATTENTION, WRAPPED),
    "regex_plain_names": (r"model\.layers\.7\.self_attn\.[ko]_proj", ATTENTION[5:8:2], PLAIN),
}


@pytest.mark.parametrize("case", SELECTIONS)
def test_selected_modules_are_those_with_tensors(tmp_path, case):
    targets, modules, prefix = SELECTIONS[case]
    directory, _ = _convert(tmp_path, _config(target_modules=targets), _tensors(modules, prefix, ".default.weight"))
    sites = directory.components["text"]["config"]["sites"]
    assert set(sites) == {f"text/layers/{layer}/{MODULES[module][0]}" for layer, module in modules}


def _set(name, *shape, value=1.0, dtype=torch.float32):
    return lambda tensors: tensors.__setitem__(name, torch.full(shape or (1,), value, dtype=dtype))


def _drop(*names):
    return lambda tensors: [tensors.pop(name) for name in names]


def _extra(module):
    return _set(f"{WRAPPED}{module}.lora_A.weight", 2, 7)


def _targets(*extra, **changes):
    return {"target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", *extra], **changes}


REFUSED_TENSORS = [
    "layers.3.mlp.experts.5.up_proj",
    "layers.3.mlp.experts",
    "layers.3.mlp.gate",
    "layers.3.mlp.shared_expert_gate",
    "layers.3.self_attn.indexer.index_qk_proj",
    "layers.0.ple.key_proj",
    "layers.3.attn_hyper_connection.block_inject_weight",
    "layers.3.self_attn.gate_proj",
    "embed_tokens",
    "norm",
]
REFUSED_ROOTS = ["lm_head", "model.visual.blocks.0.attn.qkv", "mtp.layers.0.self_attn.q_proj"]
REFUSALS = {
    **{name: ({}, _extra(name), f"unsupported tensor .*{name}") for name in REFUSED_TENSORS},
    **{
        name: ({}, _set(f"base_model.model.{name}.lora_A.weight"), f"unsupported tensor .*{name}")
        for name in REFUSED_ROOTS
    },
    # Whole sites on a layer of the other type.
    "self_attn_on_linear": ({}, lambda t: t.update(_tensors([(0, "self_attn.q_proj")])), "layers.0.self_attn.*other"),
    "linear_attn_on_full": ({}, lambda t: t.update(_tensors([(3, "linear_attn.in_proj_z")])), "layers.3.linear.*other"),
    "layer_40": ({}, _extra("layers.40.self_attn.q_proj"), "40 layers"),
    "mixed_names": ({}, lambda t: t.update(_tensors(UP_34, PLAIN)), "mix the module paths"),
    "missing_a": ({}, _drop(O_A), "lora_A is missing"),
    "missing_b": ({}, _drop(O_B), "lora_B is missing"),
    "shape": ({}, _set(O_A, 2, 7), "o_proj.lora_A.weight: shape"),
    "nan": ({}, _set(O_A, 2, 6, value=math.nan), "NaN"),
    "infinity": ({}, _set(O_A, 2, 6, value=math.inf), "infinity"),
    "rank_0": ({"r": 0}, None, "rank 0"),
    "rank_65": ({"r": 65}, None, "rank 65"),
    "dora": ({"use_dora": True}, None, "use_dora"),
    "bias": ({"bias": "lora_only"}, None, "bias"),
    "lora_bias": ({"lora_bias": True}, None, "lora_bias"),
    "modules_to_save": ({"modules_to_save": ["lm_head"]}, None, "modules_to_save"),
    "target_parameters": ({"target_parameters": ["mlp.experts.down_proj"]}, None, "target_parameters"),
    "pissa": ({"init_lora_weights": "pissa"}, None, "init_lora_weights"),
    "base": ({"base_model_name_or_path": "Qwen/Qwen4-35B-A3B-Base"}, None, "base_model_name_or_path"),
    "muse_base": ({"base_model_name_or_path": "meta-models/Muse-Glimmer-1.5-30B"}, None, "base_model_name_or_path"),
    # Coverage: what the config selects against what the file holds.
    "all_linear": ({"target_modules": "all-linear"}, None, "all-linear"),
    "no_targets": ({"target_modules": None}, None, "target_modules None"),
    "bad_regex": ({"target_modules": "("}, None, "invalid pattern"),
    "layers_to_transform": ({"layers_to_transform": 0}, None, "layers_to_transform"),
    "layers_pattern": ({"layers_pattern": "layers"}, None, "layers_pattern"),
    "truncated": ({}, _drop(O_A, O_B), r"without tensors: model\.language_model\.layers\.3\.self_attn\.o_proj"),
    "excluded_with_tensors": ({"exclude_modules": ["layers.3.self_attn.o_proj"]}, None, "does not select.*o_proj"),
    "unselected": ({"target_modules": ["q_proj", "k_proj", "v_proj"]}, None, "does not select.*o_proj and 7 more"),
    "regex_other_names": ({"target_modules": r"model\.layers\.\d+\.self_attn\.._proj"}, None, "does not select"),
    "unknown_target": (_targets("visual.merger.linear_fc1"), None, "visual.merger.linear_fc1"),
    "selects_experts": (_targets("up_proj"), None, r"unsupported modules: .*mlp\.experts\.0\.up_proj"),
    "selects_router": (_targets("gate"), None, r"unsupported modules: .*mlp\.gate"),
    "selects_score": (_targets("shared_expert_gate"), None, "unsupported modules: .*shared_expert_gate"),
    "selects_head": (_targets("lm_head"), None, "unsupported modules: lm_head"),
    "selects_embedding": (_targets("embed_tokens"), None, "unsupported modules: .*embed_tokens"),
    "selects_indexer": (_targets("index_qk_proj"), None, "unsupported modules: .*indexer"),
    "regex_selects_vision": ({"target_modules": r".*\.([qkvo]_proj|qkv)"}, None, r"visual\.blocks\.0\.attn\.qkv"),
    "regex_selects_all": ({"target_modules": ".*"}, None, "unsupported modules"),
}


@pytest.mark.parametrize("case", REFUSALS)
def test_refuses(tmp_path, case):
    changes, edit, message = REFUSALS[case]
    tensors = _tensors(ATTENTION, dtype=torch.float32)
    if edit is not None:
        edit(tensors)
    with pytest.raises(ValueError, match=message) as error:
        _convert(tmp_path, _config(**changes), tensors)
    assert "\n" not in str(error.value)
    assert not list((tmp_path / "out").glob("*"))


@pytest.mark.parametrize(
    "file", ["experts.safetensors", "adapter_model.bin", "extra.pt", "a.GGUF", "v2/adapter_model.safetensors"]
)
def test_refuses_another_weight_file(tmp_path, file):
    with pytest.raises(ValueError, match=f"{file}: another weight file"):
        _convert(tmp_path, _config(), _tensors(ATTENTION), [file])
    assert not (tmp_path / "out").exists()


def test_command_line_reports_errors(tmp_path, capsys):
    assert main(["--adapter", str(tmp_path), "--out", str(tmp_path / "new.lora.ninfer")]) == 1
    assert "adapter_config.json" in capsys.readouterr().err
