"""Inkling 2's vision component: the checkpoint's tower as its BF16 words, query|key|value stacked."""

from __future__ import annotations

import math

import pytest
import torch

from tests.convert.inkling2_vision_fixture import LAYERS, PROCESSOR, TEXT, VISION, H, raw, tower, write_checkpoint
from tools.convert.inkling2 import add_vision, vision_config
from tools.convert.inkling2_recipes import inkling2_mini
from tools.convert.model import Model
from tools.convert.pipeline import object_bytes
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource


def uses() -> set[tuple[str, str]]:
    """The linear Use of each projection."""
    out = {
        ("vision/patch_embedding", "vision/patch_input"),
        ("vision/merger/fc1", "vision/merger/input"),
        ("vision/merger/fc2", "vision/merger/activation"),
    }
    for i in range(LAYERS):
        p = f"vision/layers/{i}/"
        out |= {(p + "attention/" + role, p + "attention_input") for role in ("query", "key", "value")}
        out |= {(p + "attention/output", p + "attention_output"), (p + "mlp/fc1", p + "mlp_input")}
        out.add((p + "mlp/fc2", p + "mlp_activation"))
    return out


def built(path, config=None):
    store = SafetensorsSource(path)
    model = Model({})
    add_vision(model, store, vision_config(store.config, TEXT) if config is None else config, PROCESSOR)
    recipe = Recipe(model)
    inkling2_mini(model, recipe, None)
    return model, recipe.prepare(device="cpu")


def test_tower_keeps_its_words_with_query_key_value_stacked(tmp_path):
    tensors = write_checkpoint(tmp_path)
    model, prepared = built(tmp_path)
    expected = tower()
    assert len(expected) == 6 + 18 * LAYERS + 2
    assert set(model.parameters) == set(expected)
    assert model.components == {
        "vision": {
            "config": VISION,
            "target": "text",
            "resources": {"processor_config.json": "resource/vision/processor_config.json"},
        }
    }
    assert model.resources == {"resource/vision/processor_config.json": PROCESSOR}
    objects = {job.spec.id: (job.spec, object_bytes(job)) for job in prepared.weights}
    assert all(spec.format == "bf16" for spec, _ in objects.values())

    def stored(name):
        binding = prepared.bindings[name]
        parts = binding.get("parts", [{"object": binding.get("object"), "range": None}])
        data = b""
        for part in parts:
            spec, payload = objects[part["object"]]
            first, last = part["range"] or (0, math.prod(spec.shape))
            data += payload[2 * first : 2 * last]
        return data

    for name, (source, shape) in expected.items():
        assert stored(name) == raw(tensors[source]), name
    for i in range(LAYERS):
        a = f"vision/layers/{i}/attention/"
        for suffix, shape in (("", (3 * H, H)), ("_bias", (3 * H,))):
            parts = [prepared.bindings[a + role + suffix]["parts"] for role in ("query", "key", "value")]
            assert {part[0]["object"] for part in parts} == {parts[0][0]["object"]}
            assert [part[0]["range"] for part in parts] == [
                [n * math.prod(shape) // 3, (n + 1) * math.prod(shape) // 3] for n in range(3)
            ]
            assert objects[parts[0][0]["object"]][0].shape == shape
    stacked = tuple(f"/attention/{role}{suffix}" for role in ("query", "key", "value") for suffix in ("", "_bias"))
    whole = [name for name in expected if not name.endswith(stacked)]
    assert all("object" in prepared.bindings[name] for name in whole)
    assert len(objects) == len(expected) - 4 * LAYERS
    assert {(use["parameter"], use["input"]) for use in prepared.uses} == uses()


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda c: c.update(rope_scaling={"rope_theta": 5.0}), "rope_scaling"),
        (lambda c: c.update(model_type="siglip_vision_model"), "model_type"),
        (lambda c: c.update(text_hidden_size=TEXT + 1), "text_hidden_size"),
        (lambda c: c.update(projector_bias=True), "projector_bias"),
        (lambda c: c.pop("posemb_grid_size"), "posemb_grid_size"),
        (lambda c: c.update(mlp_ratio=4.5), "mlp_ratio"),
    ],
)
def test_config_is_strict(edit, message):
    config = dict(VISION)
    edit(config)
    with pytest.raises(ValueError, match=message):
        vision_config({"vision_config": config}, TEXT)


def test_config_is_stored_verbatim_with_rope_parameters():
    config = dict(VISION, rope_parameters={"rope_type": "axial", "rope_theta": 5000.0})
    assert vision_config({"vision_config": config}, TEXT) == config


@pytest.mark.parametrize(
    "change, message",
    [
        ({"extra": ("model.visual.proj_in.bias",)}, "model.visual.proj_in.bias"),
        ({"drop": ("model.visual.backbone.layers.1.ls_2.gamma",)}, "model.visual.backbone.layers.1.ls_2.gamma"),
        ({"dtype": torch.float32}, "BF16"),
    ],
)
def test_tower_tensors_are_exactly_the_checkpoints(tmp_path, change, message):
    write_checkpoint(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        built(tmp_path)
