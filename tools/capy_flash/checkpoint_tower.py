"""What add_vision.py's Inkling 2 and Muse Glimmer paths share: a tower that is one interval of a
checkpoint's safetensors file, at a pinned revision, added to a text artifact.

The safetensors header and the interval must have the SHA-256 the family records; the vision component
is then built from the interval by the family's converter functions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec
from tools.capy_flash.extend_artifact import (
    CHUNK,
    Added,
    added_ids,
    die,
    http_get,
    renamed,
    require_space,
    write_extended,
)
from tools.convert.model import Model
from tools.convert.pipeline import object_bytes
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

PROCESSOR_CONFIG = "processor_config.json"


@dataclass(frozen=True)
class Tower:
    """A family's tower: its repository at a pinned revision, and the converter's functions."""

    repo: str
    revision: str
    header_sha256: str
    tower_sha256: str
    prefix: str  # of the tower's tensors
    text_config: Callable[[dict], dict]
    vision_config: Callable[[dict], dict]
    tensors: Callable[[dict], dict[str, tuple[int, ...]]]
    add_vision: Callable  # (model, store, vision config, processor config bytes)
    recipe: Callable  # (model, recipe, sources)
    default_name: str  # of an artifact whose metadata has none


class Checkpoint:
    """The checkpoint's files: a local copy, or the pinned revision on Hugging Face."""

    def __init__(self, tower: Tower, directory: Path | None) -> None:
        self.directory = directory
        self.base = f"https://huggingface.co/{tower.repo}/resolve/{tower.revision}/"

    def __str__(self) -> str:
        return str(self.directory) if self.directory else self.base

    def read(self, name: str, start: int | None = None, length: int | None = None, out=None):
        """A whole file, or bytes [start, start + length) of it; with `out` they go there and the
        result is their SHA-256."""
        if self.directory is None:
            return http_get(self.base + name, start, length, out)
        with open(self.directory / name, "rb") as stream:
            if start is None:
                return stream.read()
            stream.seek(start)
            digest, left = hashlib.sha256(), length
            data = bytearray()
            while left:
                chunk = stream.read(min(left, CHUNK))
                if not chunk:
                    die(f"{self.directory / name}: shorter than its header")
                left -= len(chunk)
                digest.update(chunk)
                if out is None:
                    data += chunk
                else:
                    out.write(chunk)
            return digest.hexdigest() if out is not None else bytes(data)


def tower_interval(header: dict, prefix: str, expected: dict[str, tuple[int, ...]]) -> tuple[int, int]:
    """The data interval of the file that holds exactly the tower's tensors, BF16 at their shapes."""
    stored = {name: item for name, item in header.items() if name.startswith(prefix)}
    if stored.keys() != expected.keys():
        missing, unexpected = sorted(expected.keys() - stored.keys()), sorted(stored.keys() - expected.keys())
        die(f"the checkpoint's tower differs: missing {missing[:4]}, unexpected {unexpected[:4]}")
    for name, shape in expected.items():
        item = stored[name]
        if item["dtype"] != "BF16" or tuple(item["shape"]) != shape:
            die(f"{name}: expected BF16{shape}, got {item['dtype']}{tuple(item['shape'])}")
    spans = sorted(tuple(item["data_offsets"]) for item in stored.values())
    if any(left[1] != right[0] for left, right in zip(spans, spans[1:])):
        die("the tower's tensors are not one interval of the file")
    return spans[0][0], spans[-1][1]


def add_checkpoint_tower(tower: Tower, text: Artifact, directory: Path | None, out_entry: Path) -> None:
    checkpoint = Checkpoint(tower, directory)
    tdir = text.directory
    try:
        source = json.loads(checkpoint.read("config.json"))
        if tower.text_config(source) != tdir.components["text"]["config"]:
            die("the text component differs from the checkpoint's text_config: not the same model")
        config = tower.vision_config(source)
    except ValueError as error:
        die(f"{checkpoint}: {error}")
    expected = tower.tensors(config)
    weight_map = json.loads(checkpoint.read("model.safetensors.index.json"))["weight_map"]
    missing = sorted(name for name in expected if name not in weight_map)
    if missing:
        die(f"the checkpoint's tower differs: missing {missing[:4]}")
    files = {weight_map[name] for name in expected}
    if len(files) != 1:
        die("the tower's tensors are not in one file of the checkpoint")
    file = files.pop()
    length = struct.unpack("<Q", checkpoint.read(file, 0, 8))[0]
    header_bytes = checkpoint.read(file, 8, length)
    header = json.loads(header_bytes)
    begin, end = tower_interval(header, tower.prefix, expected)
    pinned = f"{tower.repo} at the pinned revision {tower.revision}"
    if hashlib.sha256(header_bytes).hexdigest() != tower.header_sha256:
        die(f"{file}: the safetensors header differs from {pinned}")
    processor = checkpoint.read(PROCESSOR_CONFIG)
    require_space(text, out_entry.parent, 3 * (end - begin))
    print(
        f"vision tower: {len(expected)} tensors, {(end - begin) / 1e6:.1f} MB; "
        f"text artifact: {text.payload_bytes / 1e9:.1f} GB"
    )

    with tempfile.TemporaryDirectory(dir=out_entry.parent, prefix=".vision-objects-") as scratch_name:
        scratch = Path(scratch_name)
        entries = {}
        for name in expected:
            first, last = header[name]["data_offsets"]
            entries[name] = dict(header[name], data_offsets=[first - begin, last - begin])
        encoded = json.dumps(entries).encode()
        interval = scratch / "tower.safetensors"
        print(f"reading {end - begin} bytes of {file} from {checkpoint}", flush=True)
        with open(interval, "wb") as out:
            out.write(struct.pack("<Q", len(encoded)) + encoded)
            digest = checkpoint.read(file, 8 + length + begin, end - begin, out)
        if digest != tower.tower_sha256:
            die(f"the tower's bytes differ from {pinned} (SHA-256 {digest})")

        model = Model({})
        with SafetensorsSource(interval) as store:
            try:
                tower.add_vision(model, store, config, processor)
            except ValueError as error:
                die(str(error))
            recipe = Recipe(model)
            tower.recipe(model, recipe, None)
            prepared = recipe.prepare(device="cpu")
            names = added_ids(
                [job.spec.id for job in prepared.weights] + list(model.resources), {o.id for o in tdir.objects}
            )
            added = []
            for index, (object_id, data) in enumerate(model.resources.items()):
                path = scratch / f"resource-{index}"
                path.write_bytes(data)
                added.append(Added(ResourceSpec(names[object_id], len(data)), path, hashlib.sha256(data).hexdigest()))
            for index, job in enumerate(prepared.weights):
                data = object_bytes(job)
                path = scratch / f"weight-{index}"
                path.write_bytes(data)
                added.append(Added(replace(job.spec, id=names[job.spec.id]), path, hashlib.sha256(data).hexdigest()))
        metadata = dict(tdir.metadata)
        metadata["name"] = str(metadata.get("name", tower.default_name)) + "-vision"
        provenance = dict(tdir.provenance)
        provenance["vision"] = {
            "tool": "tools/capy_flash/add_vision.py",
            "source": str(checkpoint),
            "revision": tower.revision,
            "tower_sha256": digest,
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
