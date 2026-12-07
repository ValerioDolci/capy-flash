from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter

TOOL = Path(__file__).resolve().parents[2] / "tools" / "capy_flash" / "update_mtp.py"
NAME = "model.ninfer"


def _artifact(folder: Path, mtp_fill: int, extra: bool = False) -> list[Path]:
    """Text, MTP and MTP divisor objects across two files; only the MTP bytes depend on mtp_fill."""
    specs = [
        TensorSpec("text_w", (64, 64), "bf16", "contiguous_le_v1"),
        TensorSpec("mtp_w", (64, 64), "bf16", "contiguous_le_v1"),
        TensorSpec("mtp_div", (), "fp32", "contiguous_le_v1"),
        TensorSpec("text_tail", (2048,), "bf16", "contiguous_le_v1"),
    ]
    if extra:
        specs.append(TensorSpec("text_extra", (4,), "bf16", "contiguous_le_v1"))
    components = {"text": {"config": {"hidden_size": 64}}, "mtp": {"config": {}, "target": "text"}}
    bindings = {"text/w": {"object": "text_w"}, "text/tail": {"object": "text_tail"}, "mtp/w": {"object": "mtp_w"}}
    if extra:
        bindings["text/extra"] = {"object": "text_extra"}
    uses = [
        {
            "parameter": "mtp/w",
            "input": "mtp/input",
            "activation_policy": "AllowA4",
            "auxiliaries": {"activation_input_divisor": {"object": "mtp_div"}},
        }
    ]
    folder.mkdir()
    with ArtifactWriter(
        folder / NAME, specs, components=components, bindings=bindings, uses=uses, max_file_bytes=12288
    ) as writer:
        writer.write_object("text_w", bytes(range(256)) * 32)
        writer.write_object("mtp_w", bytes([mtp_fill]) * 8192)
        writer.write_object("mtp_div", bytes([mtp_fill, 1, 2, 3]))
        writer.write_object("text_tail", bytes(range(255, -1, -1)) * 16)
        if extra:
            writer.write_object("text_extra", bytes(8))
        files = [folder / NAME] + [folder / f.path for f in writer.directory.files[1:]]
    sums = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files)
    (folder / "SHA256SUMS").write_text(sums)
    return files


def _run(*args: object) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", str(TOOL), *map(str, args)], capture_output=True, text=True)


def test_update_writes_the_newer_artifact_byte_for_byte(tmp_path):
    old = _artifact(tmp_path / "old", 0x11)
    new = _artifact(tmp_path / "new", 0x22)
    assert len(old) > 1, "the fixture must span a part file"
    assert [p.read_bytes() for p in old] != [p.read_bytes() for p in new]

    result = _run(old[0], "--source", tmp_path / "new")
    assert result.returncode == 0, result.stderr
    assert [p.read_bytes() for p in old] == [p.read_bytes() for p in new]

    again = _run(tmp_path / "old", "--source", tmp_path / "new")
    assert again.returncode == 0, again.stderr
    assert "already up to date" in again.stdout


def test_a_different_layout_is_refused_and_left_alone(tmp_path):
    old = _artifact(tmp_path / "old", 0x11)
    _artifact(tmp_path / "new", 0x22, extra=True)
    before = [p.read_bytes() for p in old]

    result = _run(old[0], "--source", tmp_path / "new")
    assert result.returncode != 0
    assert "different layout" in result.stderr
    assert [p.read_bytes() for p in old] == before


def test_an_up_to_date_artifact_gets_the_draft_shortlist(tmp_path):
    """The repository gains the MTP draft shortlist after the artifact: the tool adds it and leaves the artifact alone."""
    new = _artifact(tmp_path / "new", 0x22)
    mine = tmp_path / "mine"
    shutil.copytree(tmp_path / "new", mine)
    shortlist = tmp_path / "new" / "model.draft_shortlist.txt"
    shortlist.write_text("# shortlist\n0\n1\n")
    sums = (tmp_path / "new" / "SHA256SUMS").read_text()
    sums += f"{hashlib.sha256(shortlist.read_bytes()).hexdigest()}  {shortlist.name}\n"
    (tmp_path / "new" / "SHA256SUMS").write_text(sums)
    before = [(mine / p.name).stat().st_mtime_ns for p in new]

    result = _run(mine / NAME, "--source", tmp_path / "new")
    assert result.returncode == 0, result.stderr
    assert "already up to date" in result.stdout
    assert (mine / shortlist.name).read_bytes() == shortlist.read_bytes()
    assert (mine / "SHA256SUMS").read_text() == sums
    assert [(mine / p.name).stat().st_mtime_ns for p in new] == before
