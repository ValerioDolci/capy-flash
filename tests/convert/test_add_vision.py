"""tools/capy_flash/add_vision.py: a new artifact with the text artifact's objects and a vision tower."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from tests.convert import glimmer_vision_fixture
from tests.convert.inkling2_vision_fixture import FILE, LAYERS, PROCESSOR, TEXT, VISION, raw, tower, write_checkpoint
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.inkling2 import TEXT_ARCHITECTURE, TEXT_MODEL_TYPE

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/capy_flash/add_vision.py"
A16 = "A16Only"


def write_artifact(path: Path, components, objects, bindings, uses=(), name="model"):
    """``objects``: id -> bytes (a resource) or (shape, bytes) (a BF16 tensor)."""
    specs = [
        ResourceSpec(key, len(value))
        if isinstance(value, bytes)
        else TensorSpec(key, value[0], "bf16", "contiguous_le_v1")
        for key, value in objects.items()
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with ArtifactWriter(
        path, specs, components=components, bindings=bindings, uses=list(uses), metadata={"name": name}
    ) as w:
        for key, value in objects.items():
            w.write_object(key, value if isinstance(value, bytes) else value[1])
        w.finish()
    return path


def contents(path: Path):
    with Artifact(path) as artifact:
        return artifact.directory, {obj.id: artifact.read_object(obj.id) for obj in artifact.directory.objects}


def stored(directory, data, name: str) -> bytes:
    binding = directory.bindings[name]
    parts = binding.get("parts") or [{"object": binding["object"], "range": None}]
    out = b""
    for part in parts:
        payload = data[part["object"]]
        first, last = part["range"] or (0, len(payload) // 2)
        out += payload[2 * first : 2 * last]
    return out


QWEN = {
    "text": {
        "config": {"architectures": ["Qwen4ExpForCausalLM"]},
        "resources": {"tokenizer.json": "resource/text/tokenizer.json"},
    },
    "mtp": {"config": {"architectures": ["Qwen3_5MTP"]}, "target": "text"},
}
QWEN_OBJECTS = {
    "resource/text/tokenizer.json": b"{}",
    "weight/000000": ((2, 4), bytes(range(16))),
    "weight/000001": ((4,), bytes(range(16, 24))),
}
QWEN_BINDINGS = {"text/output_head": {"object": "weight/000000"}, "mtp/final_norm": {"object": "weight/000001"}}
QWEN_USES = [{"parameter": "text/output_head", "input": "text/final_hidden", "activation_policy": A16}]


def test_flash_next_copies_the_tower_of_the_vision_artifact(tmp_path):
    text = write_artifact(tmp_path / "text/fn.ninfer", QWEN, QWEN_OBJECTS, QWEN_BINDINGS, QWEN_USES, "flash-next")
    (tmp_path / "text/fn.draft_shortlist.txt").write_text("1 2 3\n")
    vision = {
        "config": {"model_type": "qwen3_5_vision"},
        "target": "text",
        "resources": {"preprocessor_config.json": "resource/vision/preprocessor_config.json"},
    }
    tower_objects = {
        "resource/vision/preprocessor_config.json": b'{"patch_size": 16}',
        "weight/000002": ((4, 2), bytes(range(100, 116))),
        "weight/000003": ((2,), bytes(range(200, 204))),
    }
    tower_bindings = {
        "vision/patch_embedding": {"object": "weight/000002"},
        "vision/patch_embedding_bias": {"parts": [{"object": "weight/000003", "range": [0, 2]}]},
    }
    tower_uses = [{"parameter": "vision/patch_embedding", "input": "vision/patch_input", "activation_policy": A16}]
    source = write_artifact(
        tmp_path / "vision.ninfer",
        dict(QWEN, vision=vision),
        QWEN_OBJECTS | tower_objects,
        QWEN_BINDINGS | tower_bindings,
        QWEN_USES + tower_uses,
    )
    args = [
        sys.executable,
        str(TOOL),
        "--text",
        str(text.parent),
        "--vision",
        str(source),
        "--out",
        str(tmp_path / "out"),
    ]
    subprocess.run(args, check=True, cwd=ROOT)

    directory, data = contents(tmp_path / "out/fn_vision.ninfer")
    original, original_data = contents(text)
    renamed = ["resource/vision/preprocessor_config.json", "vision/weight/000002", "vision/weight/000003"]
    assert [obj.id for obj in directory.objects] == [obj.id for obj in original.objects] + renamed
    assert all(data[key] == value for key, value in original_data.items())
    assert [data[key] for key in renamed] == [b'{"patch_size": 16}', bytes(range(100, 116)), bytes(range(200, 204))]
    assert directory.components == dict(QWEN, vision=vision)
    assert directory.bindings == QWEN_BINDINGS | {
        "vision/patch_embedding": {"object": "vision/weight/000002"},
        "vision/patch_embedding_bias": {"parts": [{"object": "vision/weight/000003", "range": [0, 2]}]},
    }
    assert list(directory.uses) == QWEN_USES + tower_uses
    assert directory.metadata == {"name": "flash-next-vision"}
    assert directory.provenance["vision"]["objects"] == 3
    assert directory.provenance["vision"]["renamed"] == {
        "weight/000002": "vision/weight/000002",
        "weight/000003": "vision/weight/000003",
    }
    assert (tmp_path / "out/fn_vision.draft_shortlist.txt").read_text() == "1 2 3\n"


# The text component as the converter writes it: add_vision.py keeps its own copy of the
# architecture name (it does not import the converter on the Flash-Next path), checked here.
INKLING = {
    "text": {
        "config": {
            "architectures": [TEXT_ARCHITECTURE],
            "model_type": TEXT_MODEL_TYPE,
            "hidden_size": TEXT,
        },
        "resources": {"tokenizer.json": "resource/text/tokenizer.json"},
    }
}


def inkling_text(path: Path, components=INKLING) -> Path:
    objects = {"resource/text/tokenizer.json": b"{}", "weight/000000": ((TEXT,), bytes(range(2 * TEXT)))}
    return write_artifact(path, components, objects, {"text/final_norm": {"object": "weight/000000"}}, name="inkling")


def pins(checkpoint: Path, file: str = FILE, prefix: str = "model.visual.") -> tuple[str, str]:
    """SHA-256 of the safetensors header and of the bytes of its tower's tensors."""
    data = (checkpoint / file).read_bytes()
    length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + length])
    spans = [item["data_offsets"] for name, item in header.items() if name.startswith(prefix)]
    begin, end = min(span[0] for span in spans), max(span[1] for span in spans)
    base = 8 + length
    return hashlib.sha256(data[8:base]).hexdigest(), hashlib.sha256(data[base + begin : base + end]).hexdigest()


def add_inkling(monkeypatch, text: Path, checkpoint: Path, out: Path, *, tower_sha256=None):
    from tools.capy_flash import add_vision, inkling2_vision

    header, tower_bytes = pins(checkpoint)
    monkeypatch.setattr(inkling2_vision, "HEADER_SHA256", header)
    monkeypatch.setattr(inkling2_vision, "TOWER_SHA256", tower_sha256 or tower_bytes)
    add_vision.main(["--text", str(text), "--checkpoint", str(checkpoint), "--out", str(out)])
    return out / (text.stem + "_vision.ninfer")


def test_mistral5_takes_the_draft_shortlist_along(tmp_path, monkeypatch):
    from tools.capy_flash import add_vision, mistral5_vision

    components = {"text": {"config": {"architectures": ["Mistral5ForCausalLM"]}}}
    objects = {"weight/000000": ((2, 4), bytes(range(16)))}
    text = write_artifact(
        tmp_path / "text/nemo.ninfer", components, objects, {"text/output_head": {"object": "weight/000000"}}
    )
    (tmp_path / "text/nemo.draft_shortlist.txt").write_text("1 2 3\n")
    calls = []
    monkeypatch.setattr(mistral5_vision, "add_tower", lambda *a: calls.append(a[1:]))
    add_vision.main(["--text", str(text), "--checkpoint", str(tmp_path / "ck"), "--out", str(tmp_path / "out")])
    assert calls == [(tmp_path / "ck", tmp_path / "out/nemo_vision.ninfer")]
    assert (tmp_path / "out/nemo_vision.draft_shortlist.txt").read_text() == "1 2 3\n"


def test_inkling2_adds_the_tower_of_the_checkpoint(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    tensors = write_checkpoint(checkpoint)
    text = inkling_text(tmp_path / "text/inkling.ninfer")
    before = text.read_bytes()
    result = add_inkling(monkeypatch, text, checkpoint, tmp_path / "out")

    directory, data = contents(result)
    original, original_data = contents(text)
    assert all(data[key] == value for key, value in original_data.items())
    assert directory.components == INKLING | {
        "vision": {
            "config": VISION,
            "target": "text",
            "resources": {"processor_config.json": "resource/vision/processor_config.json"},
        }
    }
    assert data["resource/vision/processor_config.json"] == PROCESSOR
    assert {name for name in directory.bindings if name.startswith("vision/")} == set(tower())
    for name, (source, _) in tower().items():
        assert stored(directory, data, name) == raw(tensors[source]), name
    for i in range(LAYERS):
        a = f"vision/layers/{i}/attention/"
        for suffix in ("", "_bias"):
            assert (
                len({directory.bindings[a + role + suffix]["parts"][0]["object"] for role in ("query", "key", "value")})
                == 1
            )
    assert directory.metadata == {"name": "inkling-vision"}
    assert directory.provenance["vision"]["tower_sha256"] == pins(checkpoint)[1]
    assert text.read_bytes() == before


@pytest.mark.parametrize(
    "change, message",
    [
        ({"inside": True}, "one interval"),
        ({"extra": ("model.visual.proj_in.bias",)}, "model.visual.proj_in.bias"),
        ({"drop": ("model.visual.proj_out.weight",)}, "model.visual.proj_out.weight"),
    ],
)
def test_inkling2_refuses_a_tower_it_cannot_take_whole(tmp_path, monkeypatch, change, message):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    write_checkpoint(checkpoint, **change)
    with pytest.raises(SystemExit, match=message):
        add_inkling(monkeypatch, inkling_text(tmp_path / "text/inkling.ninfer"), checkpoint, tmp_path / "out")
    assert not list((tmp_path / "out").glob("*.ninfer"))


def test_inkling2_refuses_another_revision_or_text_artifact(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    write_checkpoint(checkpoint)
    text = inkling_text(tmp_path / "text/inkling.ninfer")
    with pytest.raises(SystemExit, match="pinned"):
        add_inkling(monkeypatch, text, checkpoint, tmp_path / "out", tower_sha256="0" * 64)
    with_tower = INKLING | {"vision": {"config": VISION, "target": "text"}}
    text = inkling_text(tmp_path / "text2/inkling.ninfer", with_tower)
    with pytest.raises(SystemExit, match="already has a vision component"):
        add_inkling(monkeypatch, text, checkpoint, tmp_path / "out")
    other = {"text": dict(INKLING["text"], config=INKLING["text"]["config"] | {"num_hidden_layers": 3})}
    text = inkling_text(tmp_path / "text3/inkling.ninfer", other)
    with pytest.raises(SystemExit, match="not the same model"):
        add_inkling(monkeypatch, text, checkpoint, tmp_path / "out")


def add_glimmer(monkeypatch, tmp_path, text_config):
    from tools.capy_flash import add_vision, glimmer_vision

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    tensors = glimmer_vision_fixture.write_checkpoint(checkpoint)
    header, tower_bytes = pins(checkpoint, glimmer_vision_fixture.FILE, "model.vision_")
    monkeypatch.setattr(glimmer_vision, "HEADER_SHA256", header)
    monkeypatch.setattr(glimmer_vision, "TOWER_SHA256", tower_bytes)
    components = {
        "text": {"config": text_config, "resources": {"tokenizer.json": "resource/text/tokenizer.json"}},
        "dflash2": {"config": {"architectures": ["DFlash2DraftModel"]}, "target": "text"},
    }
    objects = {"resource/text/tokenizer.json": b"{}", "weight/000000": ((4,), bytes(range(8)))}
    text = write_artifact(
        tmp_path / "text/glimmer.ninfer", components, objects, {"text/final_norm": {"object": "weight/000000"}}
    )
    out = tmp_path / "out"
    add_vision.main(["--text", str(text), "--checkpoint", str(checkpoint), "--out", str(out)])
    return tensors, contents(text), contents(out / "glimmer_vision.ninfer")


GLIMMER_TEXT = {"architectures": ["MuseGlimmerForCausalLM"]} | glimmer_vision_fixture.CONFIG["text_config"]


def test_glimmer_adds_the_tower_of_the_checkpoint(tmp_path, monkeypatch):
    fixture = glimmer_vision_fixture
    tensors, (original, original_data), (directory, data) = add_glimmer(monkeypatch, tmp_path, GLIMMER_TEXT)
    assert all(data[key] == value for key, value in original_data.items())
    assert directory.components == original.components | {
        "vision": {
            "config": fixture.COMPONENT,
            "target": "text",
            "resources": {"processor_config.json": "resource/vision/processor_config.json"},
        }
    }
    assert data["resource/vision/processor_config.json"] == fixture.PROCESSOR
    expected = fixture.tower()
    assert len(expected) == 2 + 4 + 16 * fixture.LAYERS + 3
    assert {name for name in directory.bindings if name.startswith("vision/")} == set(expected)
    for name, (source, _) in expected.items():
        want = tensors[source]
        if name == "vision/adapter/fc1":  # the checkpoint's column d * 4 + k is the engine's k * H + d
            columns = [d * 4 + k for k in range(4) for d in range(fixture.H)]
            want = want[:, columns].contiguous()
        assert stored(directory, data, name) == raw(want), name
    for i in range(fixture.LAYERS):
        a = f"vision/layers/{i}/attention/"
        for suffix in ("", "_bias"):
            parents = {
                directory.bindings[a + role + suffix]["parts"][0]["object"] for role in ("query", "key", "value")
            }
            assert len(parents) == 1
    linear = {name for name, (_, shape) in expected.items() if len(shape) == 2} - {"vision/position_embedding"}
    assert {use["parameter"] for use in directory.uses} == linear
    assert directory.provenance["vision"]["revision"] == "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"


def test_glimmer_refuses_another_text_model(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="not the same model"):
        add_glimmer(monkeypatch, tmp_path, GLIMMER_TEXT | {"num_hidden_layers": 3})
