"""tools/ref_q4/release_probe.py: the header-only skeleton and the converter checks on it."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from tests.convert import qwen4_exp_fixture as fixture

_PATH = Path(__file__).resolve().parents[2] / "tools" / "ref_q4" / "release_probe.py"
_SPEC = importlib.util.spec_from_file_location("release_probe", _PATH)
probe_module = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe_module)


def _skeleton(tmp_path: Path, source: Path) -> Path:
    out = tmp_path / "skeleton"
    probe_module.fetch_skeleton(probe_module.Local(source), out)
    return out


def test_skeleton_keeps_names_and_sizes_and_the_converter_accepts_it(tmp_path):
    source = tmp_path / "release"
    fixture.write_checkpoint(source)
    skeleton = _skeleton(tmp_path, source)
    for shard in sorted(source.glob("*.safetensors")):
        assert (skeleton / shard.name).stat().st_size == shard.stat().st_size
        # Sparse: only the header and the small tensors are written.
        assert os.stat(skeleton / shard.name).st_blocks * 512 < shard.stat().st_size
    report = probe_module.probe(skeleton)
    assert report["errors"] == []
    assert report["components"] == ["text", "mtp"]
    assert report["routed_experts"] == ["U8"]
    assert {role.rsplit(".", 1)[-1] for role in report["unread"]} <= {
        "input_scale",
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    }


def test_a_missing_tensor_is_a_rejection(tmp_path):
    source = tmp_path / "release"
    fixture.write_checkpoint(source, dense=True, ple=False)
    index = json.loads((source / "model.safetensors.index.json").read_text())
    missing = "model.language_model.layers.0.mlp.down_proj.weight"
    del index["weight_map"][missing]
    (source / "model.safetensors.index.json").write_text(json.dumps(index))
    report = probe_module.probe(_skeleton(tmp_path, source))
    assert any(missing in error for error in report["errors"]), report["errors"]


def test_a_shape_the_config_does_not_describe_is_a_rejection(tmp_path):
    source = tmp_path / "release"
    fixture.write_checkpoint(source, dense=True, ple=False)
    config = json.loads((source / "config.json").read_text())
    config["text_config"]["intermediate_size"] = 2 * fixture.DENSE_IR
    (source / "config.json").write_text(json.dumps(config))
    report = probe_module.probe(_skeleton(tmp_path, source))
    assert any("shape" in error and "mlp" in error for error in report["errors"]), report["errors"]


def test_tokenizer_compat_files_are_fetched_and_selected(tmp_path):
    source = tmp_path / "release"
    fixture.write_checkpoint(source, dense=True, ple=False)
    compat = source / "tokenizer-compat"
    compat.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (source / name).rename(compat / name)
    tokenizer = json.loads((compat / "tokenizer.json").read_text())
    tokenizer["model"]["ignore_merges"] = True
    (compat / "tokenizer.json").write_text(json.dumps(tokenizer))
    skeleton = _skeleton(tmp_path, source)
    report = probe_module.probe(skeleton)
    assert report["errors"] == []
    assert report["resources"]["tokenizer"] == "tokenizer-compat/tokenizer.json"
    assert report["resources"]["chat_template"] == "tokenizer-compat/chat_template.jinja"
    assert report["resources"]["model"]["ignore_merges"] is True
