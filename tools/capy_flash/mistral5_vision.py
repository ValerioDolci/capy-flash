"""The Mistral 5 (NemoChonk Nano) path of add_vision.py: the BF16 Pixtral tower of the checkpoint.

``--checkpoint DIR`` holds the checkpoint's ``params.json`` and the tower's tensors in one or more
safetensors files (the whole checkpoint, or only its ``vision_encoder.*``, ``pre_mm_projector_norm``,
``patch_merger`` and ``vision_language_adapter`` tensors). The text component must be the one
``params.json`` describes; the vision component is built by tools/convert/mistral5_vision.py.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

from tools.artifact.reader import Artifact
from tools.capy_flash.extend_artifact import Added, added_ids, die, renamed, require_space, write_extended
from tools.convert.mistral5 import text_config
from tools.convert.mistral5_recipes import mistral5_nano
from tools.convert.mistral5_vision import add_vision, vision_config, vision_tensors
from tools.convert.model import Model
from tools.convert.pipeline import object_bytes
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource


def add_tower(text: Artifact, directory: Path | None, out_entry: Path) -> None:
    if directory is None:
        die("a Mistral 5 tower comes from a local checkpoint directory (--checkpoint DIR)")
    tdir = text.directory
    try:
        params = json.loads((directory / "params.json").read_text())
        if text_config(params) != tdir.components["text"]["config"]:
            die("the text component differs from the checkpoint's params.json: not the same model")
        config = vision_config(params)
    except (OSError, ValueError) as error:
        die(f"{directory}: {error}")
    files = sorted(directory.glob("*.safetensors"))
    if not files:
        die(f"{directory}: no safetensors files")
    # The release: consolidated-*.safetensors with their index; or one file holding the tower.
    index = directory / "consolidated.safetensors.index.json"
    if index.is_file():
        source = index
    elif len(files) == 1:
        source = files[0]
    else:
        die(f"{directory}: several safetensors files and no consolidated.safetensors.index.json")
    tower_bytes = sum(2 * _count(shape) for shape in vision_tensors(config).values())
    require_space(text, out_entry.parent, 3 * tower_bytes)
    print(
        f"vision tower: {len(vision_tensors(config))} tensors, {tower_bytes / 1e6:.1f} MB; "
        f"text artifact: {text.payload_bytes / 1e9:.1f} GB"
    )
    with tempfile.TemporaryDirectory(dir=out_entry.parent, prefix=".vision-objects-") as scratch_name:
        scratch = Path(scratch_name)
        model = Model({})
        with SafetensorsSource(source) as store:
            try:
                add_vision(model, store, config)
            except ValueError as error:
                die(str(error))
            recipe = Recipe(model)
            mistral5_nano(model, recipe, None)
            prepared = recipe.prepare(device="cpu")
            names = added_ids([job.spec.id for job in prepared.weights], {o.id for o in tdir.objects})
            added = []
            digest = hashlib.sha256()
            for index, job in enumerate(prepared.weights):
                data = object_bytes(job)
                path = scratch / f"weight-{index}"
                path.write_bytes(data)
                sha = hashlib.sha256(data).hexdigest()
                digest.update(sha.encode())
                added.append(Added(replace(job.spec, id=names[job.spec.id]), path, sha))
        metadata = dict(tdir.metadata)
        metadata["name"] = str(metadata.get("name", "nemochonk-nano")) + "-vision"
        provenance = dict(tdir.provenance)
        provenance["vision"] = {
            "tool": "tools/capy_flash/add_vision.py",
            "source": str(directory),
            "objects_sha256": digest.hexdigest(),
            "text_artifact_id": text.artifact_id.hex(),
        }
        count = write_extended(
            text,
            out_entry,
            added,
            components=dict(tdir.components, vision=renamed(model.components["vision"], names)),
            bindings=dict(tdir.bindings) | renamed(prepared.bindings, names),
            uses=list(tdir.uses) + renamed(list(prepared.uses), names),
            metadata=metadata,
            provenance=provenance,
        )
    print(f"ok: {count} objects verified ({len(tdir.objects)} of the text artifact, {len(added)} vision)")
    print(f"serve with --vision [--vision-device N]: {out_entry}")


def _count(shape) -> int:
    n = 1
    for d in shape:
        n *= d
    return n
