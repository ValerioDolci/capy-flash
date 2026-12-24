#!/usr/bin/env python3
"""Add the Vision tower to a text-only artifact: a new artifact beside it, the text one untouched.

  python tools/capy_flash/add_vision.py --text <dir or .ninfer> --out <dir> [--vision <...> | --checkpoint <dir>]

The text artifact's family chooses where the tower comes from:

- Flash-Next GSQ-RCO (the 64 GB edition, Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash): its Text and MTP components are
  the NVFP4 edition's, so the Q8 tower of the Vision artifact (--vision: a local copy, or by default
  Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash over HTTP) fits it as published. The tool reads that artifact's
  directory (two small range requests over HTTP), takes the objects the vision component uses (about 0.45 GiB, never
  the 127 GB artifact), checks that the text and MTP components are the same in both and copies the MTP draft shortlist.
  Needs about 110 GB free beside --out.
- Inkling 2 Mini: the BF16 tower of thinkingmachines/Inkling-2-Mini (--checkpoint: a local copy, or by default the
  pinned revision over HTTP). The tool reads the safetensors header and the tower's 422 tensors as one range of
  636.5 MB (never the 19.5 GB file), checks the SHA-256 of both against the pinned revision, and builds the vision
  component from them and processor_config.json with the converter (tools/convert/inkling2.py). Needs about 21 GB
  free beside --out.
- NemoChonk Nano: the BF16 Pixtral tower of mistralai/NemoChonk-Nano-95B-A7B-Preview (--checkpoint: a local copy of the
  checkpoint, or of its params.json and the tower's tensors in one safetensors file). The tool copies the MTP draft
  shortlist beside the new artifact. Needs about 69 GB free beside --out.
- Muse Glimmer 1.5: the BF16 tower of meta-models/Muse-Glimmer-1.5-30B (--checkpoint: a local copy, or by default the
  pinned revision over HTTP), added to the NVFP4 text artifact. The tool reads the safetensors header and
  the tower's 809 tensors as one range of 3.84 GB (never the 61 GB checkpoint), checks the SHA-256 of both against the
  pinned revision, and builds the vision component from them and processor_config.json
  (tools/convert/glimmer_vision.py). Needs about 12 GB beside --out plus the size of the text artifact.

Either way the new artifact holds every object of the text artifact byte for byte plus the tower's objects (tensors
under vision/), the vision component, its bindings and uses; every object is verified by SHA-256 against its source.
Serve it with --vision (and --vision-device N at two GPUs); without --vision it serves as before. Run from the
repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.reader import Artifact  # noqa: E402
from tools.capy_flash.extend_artifact import (  # noqa: E402
    Added,
    RemoteArtifact,
    added_ids,
    die,
    entry_in,
    referenced,
    renamed,
    require_space,
    spec_of,
    write_extended,
)

DEFAULT_VISION = (
    "https://huggingface.co/Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash/resolve/main/"
    "qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer"
)
# tools/convert/inkling2.py's TEXT_ARCHITECTURE, not imported: that module loads torch, which the Flash-Next path
# does not need (tests/convert/test_add_vision.py writes its Inkling text component with the converter's name).
INKLING2_ARCHITECTURE = "Inkling2LoopForCausalLM"
GLIMMER_ARCHITECTURE = "MuseGlimmerForCausalLM"  # tools/convert/glimmer.py's TEXT_ARCHITECTURE


def select(tdir, vdir):
    """The vision objects to copy (in the Vision artifact's order) and their ids in the result."""
    if "vision" not in vdir.components:
        die("the Vision artifact has no vision component")
    for component in ("text", "mtp"):
        if vdir.components.get(component) != tdir.components.get(component):
            die(f"the {component} component differs between the two artifacts: not the same model")
    vision_ids = {obj.id for obj in vdir.objects}
    wanted: set = set()
    referenced(vdir.components["vision"], vision_ids, wanted)
    referenced(vision_bindings_of(vdir), vision_ids, wanted)
    referenced(vision_uses_of(vdir), vision_ids, wanted)
    if not wanted:
        die("the vision component references no objects")
    clash = [key for key in vision_bindings_of(vdir) if key in tdir.bindings]
    if clash:
        die(f"vision bindings already in the text artifact: {clash[:3]}")
    names = added_ids(wanted, {obj.id for obj in tdir.objects})
    return [obj for obj in vdir.objects if obj.id in wanted], names


def vision_bindings_of(directory) -> dict:
    return {key: b for key, b in directory.bindings.items() if key.startswith("vision")}


def vision_uses_of(directory) -> list:
    return [u for u in directory.uses if str(u.get("parameter", "")).startswith("vision")]


def copy_shortlist(text_entry: Path, out_entry: Path) -> None:
    """The engine looks for the MTP draft shortlist beside the artifact, under its name."""
    source, out = (e.with_name(e.name[: -len(".ninfer")] + ".draft_shortlist.txt") for e in (text_entry, out_entry))
    if source.is_file():
        shutil.copyfile(source, out)
    else:
        print(f"warning: no draft shortlist beside {text_entry}; the engine drafts without it", flush=True)


def flash_next(text: Artifact, text_entry: Path, source: str, out_entry: Path) -> None:
    remote = source.startswith(("http://", "https://"))
    vision = RemoteArtifact(source) if remote else Artifact(entry_in(Path(source)))
    require_space(text, out_entry.parent, 1 << 30)
    vdir, tdir = vision.directory, text.directory
    vision_objects, names = select(tdir, vdir)
    size = sum(o.bytes for o in vision_objects)
    print(
        f"vision tower: {len(vision_objects)} objects, {size / 2**20:.0f} MiB; "
        f"text artifact: {len(tdir.objects)} objects, {text.payload_bytes / 1e9:.1f} GB",
        flush=True,
    )
    with tempfile.TemporaryDirectory(dir=out_entry.parent, prefix=".vision-objects-") as scratch_name:
        scratch = Path(scratch_name)
        if remote:
            print(f"fetching from {source}", flush=True)
            vision.fetch(vision_objects, scratch)
        else:
            for index, obj in enumerate(vision_objects):
                with open(scratch / str(index), "wb") as f:
                    for chunk in vision.iter_object(obj.id):
                        f.write(chunk)
        added = []
        for index, obj in enumerate(vision_objects):
            data = (scratch / str(index)).read_bytes()
            if len(data) != obj.bytes:
                die(f"{obj.id}: {len(data)} bytes, expected {obj.bytes}")
            added.append(Added(spec_of(obj, names[obj.id]), scratch / str(index), hashlib.sha256(data).hexdigest()))
        metadata = dict(tdir.metadata)
        metadata["name"] = str(metadata.get("name", "qwen3.8-flash-next")) + "-vision"
        provenance = dict(tdir.provenance)
        provenance["vision"] = {
            "tool": "tools/capy_flash/add_vision.py",
            "source": source,
            "source_revision": getattr(vision, "revision", None),
            "source_artifact_id": vision.artifact_id.hex(),
            "text_artifact_id": text.artifact_id.hex(),
            "objects": len(vision_objects),
            "renamed": {k: v for k, v in names.items() if k != v},
        }
        count = write_extended(
            text,
            out_entry,
            added,
            components=dict(tdir.components, vision=renamed(vdir.components["vision"], names)),
            bindings=dict(tdir.bindings) | renamed(vision_bindings_of(vdir), names),
            uses=list(tdir.uses) + renamed(vision_uses_of(vdir), names),
            metadata=metadata,
            provenance=provenance,
        )
    if not remote:
        vision.close()
    copy_shortlist(text_entry, out_entry)
    print(f"ok: {count} objects verified ({len(tdir.objects)} text and MTP, {len(vision_objects)} vision)")
    print(f"serve with: ninfer-serve {out_entry} --profile flash-next --vision [--vision-device N]")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", type=Path, required=True, help="the text artifact (directory or .ninfer entry)")
    ap.add_argument("--out", type=Path, required=True, help="output directory (created; must not hold an artifact)")
    ap.add_argument("--vision", help="Flash-Next: the Vision artifact (directory, .ninfer entry or URL)")
    ap.add_argument(
        "--checkpoint", type=Path, help="Inkling 2, Mistral 5 or Muse Glimmer: a local copy of the checkpoint"
    )
    ap.add_argument("--name", help="output entry stem (default: the text entry's stem + _vision)")
    a = ap.parse_args(argv)

    text_entry = entry_in(a.text)
    stem = a.name or text_entry.name[: -len(".ninfer")] + "_vision"
    a.out.mkdir(parents=True, exist_ok=True)
    out_entry = a.out / f"{stem}.ninfer"
    if out_entry.exists():
        die(f"{out_entry} exists")
    with Artifact(text_entry) as text:
        if "vision" in text.directory.components:
            die("the text artifact already has a vision component")
        architectures = text.directory.components["text"]["config"].get("architectures")
        if architectures == ["Mistral5ForCausalLM"]:
            if a.vision:
                die("--vision is for Flash-Next; a Mistral 5 tower comes from its checkpoint (--checkpoint)")
            from tools.capy_flash.mistral5_vision import add_tower as add_mistral5_tower

            add_mistral5_tower(text, a.checkpoint, out_entry)
            copy_shortlist(text_entry, out_entry)
        elif architectures in ([INKLING2_ARCHITECTURE], [GLIMMER_ARCHITECTURE]):
            if a.vision:
                die("--vision is for Flash-Next; this model's tower comes from its checkpoint (--checkpoint)")
            if architectures == [INKLING2_ARCHITECTURE]:
                from tools.capy_flash.inkling2_vision import add_tower
            else:
                from tools.capy_flash.glimmer_vision import add_tower

            add_tower(text, a.checkpoint, out_entry)
        else:
            if a.checkpoint:
                die(
                    "--checkpoint names a model checkpoint; a Flash-Next tower comes from the Vision artifact (--vision)"
                )
            flash_next(text, text_entry, a.vision or DEFAULT_VISION, out_entry)


if __name__ == "__main__":
    main()
