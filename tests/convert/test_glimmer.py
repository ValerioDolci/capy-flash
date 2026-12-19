"""Muse Glimmer converter (``tools/convert/glimmer.py``, ``glimmer_recipes.py``) and its byte check.

The fixture (``glimmer_fixture.py``) is a tiny random checkpoint and drafter in the ModelOpt serving
layout. Expected names, shapes and Uses are written here from the artifact contract, not from the
adapter; the converted artifact is compared with the checkpoint by ``tools/ref_gl/check_conversion.py``
and by direct reads below. Each refusal runs alone: ``-k 'test_refuses_defect[ffn_divisor]'``.
"""

from __future__ import annotations

import json
import re

import pytest
import torch

from tests.convert import glimmer_fixture as fixture
from tools.artifact.reader import Artifact
from tools.convert.__main__ import main as convert_main
from tools.convert.glimmer import build_model
from tools.convert.methods import import_encoded
from tools.convert.official_recipes import RECIPES, import_verbatim
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource
from tools.ref_gl import check_conversion

LM = fixture.LM
NVFP4_ROW = "nvfp4_row_e4m3_g16"
RESOURCES = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json"}


def _expected() -> dict[str, tuple[tuple[int, ...], tuple[str, ...]]]:
    """Logical name -> (shape, Use inputs) of the text and dflash2 components."""
    h, f, v = fixture.H, fixture.F, fixture.VOCAB
    q, kv = fixture.HEADS * fixture.HEAD_DIM, fixture.KV_HEADS * fixture.HEAD_DIM
    out = {"text/token_embedding": ((v, h), ()), "text/token_embedding_global_scale": ((1,), ())}
    for layer in range(len(fixture.LAYER_TYPES)):
        p = f"text/layers/{layer}/"
        for norm in ("input_norm", "post_attention_norm", "pre_ffn_norm", "post_ffn_norm"):
            out[p + norm] = ((h,), ())
        for role, rows in (("query", q), ("key", kv), ("value", kv), ("gate", q)):
            out[p + "attention/" + role] = ((rows, h), (p + "attention_input",))
        out[p + "attention/output"] = ((h, q), (p + "attention_output",))
        out[p + "ffn/gate"] = ((f, h), (p + "ffn_input",))
        out[p + "ffn/up"] = ((f, h), (p + "ffn_input",))
        out[p + "ffn/down"] = ((h, f), (p + "ffn_product",))
    out["text/final_norm"] = ((h,), ())
    out["text/output_head"] = ((fixture.HEAD_ROWS, h), ("text/final_hidden",))
    dq, dkv = fixture.DRAFT_HEADS * fixture.DRAFT_HEAD_DIM, fixture.DRAFT_KV_HEADS * fixture.DRAFT_HEAD_DIM
    rank, coefficients = fixture.SELECTOR_RANK, 2 * fixture.CONV_TAPS * (h // fixture.CONV_GROUP)
    out["dflash2/feature_projection"] = ((h, len(fixture.TARGET_LAYER_IDS) * h), ("dflash2/target_features",))
    out["dflash2/context_norm"] = ((h,), ())
    out["dflash2/final_norm"] = ((h,), ())
    for layer in range(fixture.DRAFT_LAYERS):
        p = f"dflash2/layers/{layer}/"
        a = p + "attention/"
        out[p + "input_norm"] = ((h,), ())
        out[p + "post_attention_norm"] = ((h,), ())
        out[a + "query"] = ((dq, h), (a + "input",))
        out[a + "key"] = ((dkv, h), (a + "input", "dflash2/context"))
        out[a + "value"] = ((dkv, h), (a + "input", "dflash2/context"))
        out[a + "query_norm"] = ((fixture.DRAFT_HEAD_DIM,), ())
        out[a + "key_norm"] = ((fixture.DRAFT_HEAD_DIM,), ())
        out[a + "output"] = ((h, dq), (a + "output_input",))
        out[p + "mlp/gate"] = ((f, h), (p + "mlp/input",))
        out[p + "mlp/up"] = ((f, h), (p + "mlp/input",))
        out[p + "mlp/down"] = ((h, f), (p + "mlp/product",))
        for branch in ("attention_conv", "mlp_conv"):
            out[p + branch + "/base_kernel"] = ((2, fixture.CONV_TAPS, h), ())
            out[p + branch + "/kernel_projection"] = ((coefficients, h), (p + branch + "/input",))
    s = "dflash2/candidate_selector/"
    out[s + "hidden_projection"] = ((rank, h), ("dflash2/final_hidden",))
    out[s + "predecessor_codebook"] = ((v, rank), ())
    out[s + "successor_codebook"] = ((v, rank), ())
    return out


def _write(tmp_path, defect=None):
    base, draft = tmp_path / "base", tmp_path / "draft"
    tensors = fixture.write_checkpoint(base, defect=defect)
    tensors.update({"draft:" + k: v for k, v in fixture.write_draft(draft, defect=defect).items()})
    return base, draft, tensors


def _plan(store, companion):
    model = build_model(store, components=("text", "dflash2"), companions={"dflash2": companion})
    recipe = Recipe(model)
    RECIPES["muse_glimmer_nvfp4"](model, recipe, {"base": store, "dflash2": companion})
    return model, recipe


def _convert(tmp_path, defect=None):
    base, draft, tensors = _write(tmp_path, defect)
    out = tmp_path / "glimmer.ninfer"
    with SafetensorsSource(base) as store, SafetensorsSource(draft) as companion:
        model, recipe = _plan(store, companion)
        convert(model, recipe, out, device="cpu", rows_per_chunk=128)
    return base, draft, tensors, out


def test_padded_head_values_and_rows(tmp_path):
    base, draft, tensors = _write(tmp_path)
    n, k, rows = fixture.VOCAB, fixture.H, fixture.HEAD_ROWS
    with SafetensorsSource(base) as store, SafetensorsSource(draft) as companion:
        model = build_model(store, components=("text", "dflash2"), companions={"dflash2": companion})
        head = model.parameters["text/output_head"].source
        # Values: the checkpoint's e2m1 * e4m3 * weight_scale_2 rows, then zeros; empty ranges stay empty.
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
        codes = tensors["lm_head.weight"][n - 2 :]
        nibbles = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(2, k).long()
        scale = tensors["lm_head.weight_scale"][n - 2 :].float().repeat_interleave(16, dim=1)
        want = e2m1[nibbles] * scale / (1.0 / tensors["lm_head.weight_scale_2"])
        values = head.values((n - 2) * k, (n + 3) * k).reshape(5, k)
        assert torch.allclose(values[:2], want, rtol=1e-6, atol=0) and not values[2:].any()
        for at in (0, n * k, rows * k):
            assert head.values(at, at).numel() == 0
        # Encoded rows across the boundary: the checkpoint's words, then code 0 and scale 0.
        words = head.read_encoded(n - 1, n + 1)
        assert torch.equal(words.codes[0], tensors["lm_head.weight"][n - 1]) and not words.codes[1].any()
        assert torch.equal(words.scales[0], tensors["lm_head.weight_scale"][n - 1].view(torch.uint8))
        assert not words.scales[1].any() and words.weight_divisor == fixture.divisor_word(
            tensors["lm_head.weight_scale_2"]
        )
        with pytest.raises(ValueError, match="invalid encoded rows"):
            head.read_encoded(rows - 1, rows + 1)


def test_names_shapes_and_uses(tmp_path):
    base, draft, _ = _write(tmp_path)
    with SafetensorsSource(base) as store, SafetensorsSource(draft) as companion:
        model = build_model(store, components=("text", "dflash2"), companions={"dflash2": companion})
    expected = _expected()
    assert set(model.parameters) == set(expected)
    for name, (shape, inputs) in expected.items():
        assert (model.parameters[name].shape, model.parameters[name].inputs) == (shape, inputs), name


def test_configs_and_resources(tmp_path):
    base, draft, _ = _write(tmp_path)
    with SafetensorsSource(base) as store, SafetensorsSource(draft) as companion:
        model = build_model(store, components=("text", "dflash2"), companions={"dflash2": companion})
    text = fixture.config()["text_config"]
    assert model.components["text"]["config"] == {"architectures": ["MuseGlimmerForCausalLM"], **text}
    assert model.components["dflash2"] == {"config": fixture.draft_config(), "target": "text"}
    resources = model.components["text"]["resources"]
    assert set(resources) == RESOURCES
    for role, object_id in resources.items():
        assert model.resources[object_id] == (base / role).read_bytes(), role


def test_recipe_formats_policies_and_parents(tmp_path):
    base, draft, _ = _write(tmp_path)
    with SafetensorsSource(base) as store, SafetensorsSource(draft) as companion:
        model, recipe = _plan(store, companion)
    chosen = {}
    for name, items in recipe.selections.items():
        assert len(items) == 1, name
        chosen[name] = items[0]
    embedding = chosen["text/token_embedding"]
    assert (embedding.format, embedding.layout, embedding.method) == (NVFP4_ROW, "row_interleaved_v1", import_verbatim)
    assert chosen["text/token_embedding_global_scale"].format == "fp32"
    bf16_projections = ("/kernel_projection", "dflash2/candidate_selector/hidden_projection")
    for name, (_, inputs) in _expected().items():
        if inputs and not name.endswith(bf16_projections):
            assert (chosen[name].format, chosen[name].method) == ("nvfp4", import_encoded), name
        elif name not in ("text/token_embedding", "text/token_embedding_global_scale"):
            assert (chosen[name].format, chosen[name].method.__name__) == ("bf16", "cast_direct"), name
    a4 = {key for key, policy in recipe.policies.items() if policy == "AllowA4"}
    want = set()
    for layer in range(len(fixture.LAYER_TYPES)):
        p = f"text/layers/{layer}/"
        want |= {
            (p + "ffn/gate", p + "ffn_input"),
            (p + "ffn/up", p + "ffn_input"),
            (p + "ffn/down", p + "ffn_product"),
        }
    assert a4 == want
    assert set(recipe.policies.values()) == {"AllowA4", "A16Only"}
    groups = {names for names, _ in recipe.explicit_groups}
    want = set()
    for layer in range(len(fixture.LAYER_TYPES)):
        p = f"text/layers/{layer}/"
        want |= {tuple(p + "attention/" + r for r in ("query", "key", "value", "gate")), (p + "ffn/gate", p + "ffn/up")}
    for layer in range(fixture.DRAFT_LAYERS):
        p = f"dflash2/layers/{layer}/"
        want |= {(p + "attention/key", p + "attention/value"), (p + "mlp/gate", p + "mlp/up")}
    assert groups == want


def _parent(artifact, name):
    binding = artifact.directory.bindings[name]
    part = binding["parts"][0] if "parts" in binding else {"object": binding["object"]}
    return artifact.object(part["object"]), part


def test_conversion_stores_checkpoint_words(tmp_path):
    base, draft, tensors, out = _convert(tmp_path)
    report = tmp_path / "check.json"
    argv = ["--checkpoint", str(base), "--draft", str(draft), "--artifact", str(out), "--json", str(report)]
    assert check_conversion.main(argv) == 0
    summary = json.loads(report.read_text())
    assert summary["failures"] == 0 and summary["head_padding_rows"] == fixture.HEAD_ROWS - fixture.VOCAB
    # Text: qkvg, output, gate|up and down per layer, and the head; drafter: fc and five per layer.
    assert summary["nvfp4_parents"] == summary["nvfp4_parents_one_divisor"] == 4 * 4 + 1 + 1 + 5 * 2
    assert summary["uses"]["AllowA4"] == 3 * len(fixture.LAYER_TYPES)
    with Artifact(out) as artifact:
        uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}
        # The head: the checkpoint's rows, then 192 rows of code 0 and scale 0, one divisor.
        obj, _ = _parent(artifact, "text/output_head")
        assert obj.format == "nvfp4" and obj.shape == (fixture.HEAD_ROWS, fixture.H) and obj.divisors == 1
        data = artifact.read_object(obj.id)
        codes = fixture.VOCAB * fixture.H // 2
        assert data[:codes] == tensors["lm_head.weight"].numpy().tobytes()
        assert not any(data[codes : fixture.HEAD_ROWS * fixture.H // 2])
        assert data[-4:] == fixture.divisor_word(tensors["lm_head.weight_scale_2"])
        # The embedding: code bytes then scale bytes per row, and G bit for bit.
        obj, _ = _parent(artifact, "text/token_embedding")
        rows = torch.cat(
            (tensors[LM + "embed_tokens.weight"], tensors[LM + "embed_tokens.weight_scale"].view(torch.uint8)), 1
        )
        assert (obj.format, obj.layout) == (NVFP4_ROW, "row_interleaved_v1")
        assert artifact.read_object(obj.id) == rows.numpy().tobytes()
        obj, _ = _parent(artifact, "text/token_embedding_global_scale")
        assert artifact.read_object(obj.id) == tensors[LM + "embed_tokens.weight_scale_2"].numpy().tobytes()
        # A4 Uses carry fl32(1 / input_scale); the drafter's Uses are A16Only without auxiliaries.
        use = uses[("text/layers/2/ffn/up", "text/layers/2/ffn_input")]
        aux = use["auxiliaries"]["activation_input_divisor"]
        part = aux["parts"][0] if "parts" in aux else {"object": aux["object"], "range": [0, 1]}
        obj = artifact.object(part["object"])
        word = artifact.read_range(obj.offset + 4 * part["range"][0], 4)
        assert obj.format == "fp32" and word == fixture.divisor_word(tensors[LM + "layers.2.mlp.up_proj.input_scale"])
        use = uses[("dflash2/layers/1/attention/key", "dflash2/context")]
        assert use["activation_policy"] == "A16Only" and not use.get("auxiliaries")


def test_check_conversion_names_a_changed_byte(tmp_path, capsys):
    base, draft, _, out = _convert(tmp_path)
    with Artifact(out) as artifact:
        obj, part = _parent(artifact, "text/layers/2/attention/value")
        offset = artifact.payload_offset + obj.offset + part["range"][0] // 2 + 7
    with open(out, "r+b") as stream:
        stream.seek(offset)
        byte = stream.read(1)
        stream.seek(offset)
        stream.write(bytes([byte[0] ^ 0x11]))
    argv = ["--checkpoint", str(base), "--draft", str(draft), "--artifact", str(out)]
    assert check_conversion.main(argv) == 1
    failures = [line for line in capsys.readouterr().out.splitlines() if line.startswith("FAIL ")]
    assert failures == ["FAIL text/layers/2/attention/value: code bytes differ"]


def test_cli_converts_text_and_dflash2(tmp_path):
    base, draft, _ = _write(tmp_path)
    out = tmp_path / "cli.ninfer"
    convert_main(
        [
            "--model",
            str(base),
            "--recipe",
            "muse_glimmer_nvfp4",
            "--components",
            "text,dflash2",
            "--source",
            f"dflash2={draft}",
            "--out",
            str(out),
            "--device",
            "cpu",
        ]
    )
    assert check_conversion.main(["--checkpoint", str(base), "--draft", str(draft), "--artifact", str(out)]) == 0


@pytest.mark.parametrize("defect", sorted(fixture.DEFECTS))
def test_refuses_defect(tmp_path, defect):
    with pytest.raises(ValueError, match=re.escape(fixture.DEFECTS[defect])):
        _convert(tmp_path, defect)


def test_dflash2_requires_its_source_and_architecture(tmp_path):
    base, draft, _ = _write(tmp_path)
    with SafetensorsSource(base) as store:
        with pytest.raises(ValueError, match="requires its source"):
            build_model(store, components=("text", "dflash2"))
        with pytest.raises(ValueError, match="optionally dflash2"):
            build_model(store, components=("text", "mtp"))
        store.config["architectures"] = ["MuseGlimmerForCausalLM"]
        with pytest.raises(ValueError, match="unsupported Muse Glimmer architecture"):
            build_model(store)
