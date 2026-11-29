#!/usr/bin/env python3
"""Add the Vision tower to the Flash-Next GSQ-RCO artifact (the 64 GB edition).

The 64 GB edition (Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash) is text only. Its Text and MTP components are the
NVFP4 edition's, so the Q8 Vision tower of Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash fits it as published.
This tool copies that tower into a new artifact next to the text one:

  1. reads the Vision artifact's directory: from a local copy, or over HTTP (two small range requests);
  2. takes the objects the vision component uses (about 0.45 GiB) and nothing else: over HTTP it fetches only their
     byte ranges, so the 127 GB NVFP4 artifact is never downloaded;
  3. writes a new artifact: every object of the text artifact byte for byte, plus the vision objects (its tensors under
     vision/), the vision component, its bindings and uses; the text component is checked
     to be identical in both artifacts first;
  4. copies the MTP draft shortlist beside it under the new name;
  5. verifies every object of the result by SHA-256 against its source.

  python tools/capy_flash/add_vision.py --text <GSQ-RCO dir or .ninfer> --out <dir> [--vision <dir, .ninfer or URL>]

The default --vision is the published artifact on Hugging Face (the revision is recorded in the result's provenance).
Serve the result with `--vision` (and `--vision-device N` at two GPUs); without `--vision` it serves as before. The
text artifact is not modified. Run from the repository root. Needs about 110 GB free beside --out.
"""

import argparse
import hashlib
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402
from tools.artifact.schema import ResourceSpec, TensorObject, TensorSpec, decode_directory  # noqa: E402
from tools.artifact.writer import ArtifactWriter  # noqa: E402

DEFAULT_VISION = (
    "https://huggingface.co/Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash/resolve/main/"
    "qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer"
)
USER_AGENT = "capy-flash-add-vision"
GAP = 1 << 20  # objects closer than this share one range request
MAX_RANGE = 256 << 20


def die(message: str) -> None:
    sys.exit(f"add_vision: {message}")


def entry_in(path: Path) -> Path:
    if path.is_file():
        return path
    found = sorted(p for p in path.glob("*.ninfer"))
    if len(found) != 1:
        die(f"{path}: expected one *.ninfer entry, found {len(found)}")
    return found[0]


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class RemoteArtifact:
    """The directory and object bytes of an artifact behind an HTTP URL (range requests)."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.base = url.rsplit("/", 1)[0] + "/"
        self.revision = self._revision(url)
        raw = self._get(url, 0, HEADER.size)
        magic, json_bytes, self.artifact_id = HEADER.unpack(raw)
        if magic != MAGIC:
            die(f"{url}: not an NInfer v3 entry")
        self.directory = decode_directory(self._get(url, HEADER.size, json_bytes), entry_name=url.rsplit("/", 1)[1])
        self.payload_offset = align_up(HEADER.size + json_bytes, PAYLOAD_ALIGNMENT)
        self.prefixes = [0]
        for file in self.directory.files:
            self.prefixes.append(self.prefixes[-1] + file.payload_bytes)

    @staticmethod
    def _revision(url: str):
        """Hugging Face's x-repo-commit, sent with the redirect (not with the CDN's answer)."""

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.build_opener(NoRedirect).open(request, timeout=60) as response:
                return response.headers.get("x-repo-commit")
        except urllib.error.HTTPError as answer:
            return answer.headers.get("x-repo-commit")
        except OSError:
            return None

    def _get(self, url: str, start: int, length: int) -> bytes:
        for attempt in range(6):
            try:
                request = urllib.request.Request(
                    url, headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": USER_AGENT}
                )
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                if len(data) != length:
                    raise OSError(f"got {len(data)} of {length} bytes")
                return data
            except OSError as error:
                if attempt == 5:
                    die(f"{url} bytes {start}+{length}: {error}")
                time.sleep(2 * (attempt + 1))
        raise AssertionError

    def fetch(self, objects, out_dir: Path) -> None:
        """Writes each object's bytes to out_dir/<index>, grouping neighbours into one request."""
        groups = []
        for index, obj in sorted(enumerate(objects), key=lambda item: item[1].offset):
            file = max(k for k in range(len(self.directory.files)) if self.prefixes[k] <= obj.offset)
            if obj.offset + obj.bytes > self.prefixes[file + 1]:
                die(f"{obj.id} spans two files")
            last = groups[-1] if groups else None
            if (
                last
                and last["file"] == file
                and obj.offset - last["end"] < GAP
                and obj.offset + obj.bytes - last["start"] <= MAX_RANGE
            ):
                last["end"] = obj.offset + obj.bytes
                last["members"].append((index, obj))
            else:
                groups.append(
                    {"file": file, "start": obj.offset, "end": obj.offset + obj.bytes, "members": [(index, obj)]}
                )
        total = sum(o.bytes for o in objects)
        done = 0
        for n, group in enumerate(groups, 1):
            file = group["file"]
            name = self.directory.files[file].path
            url = self.url if file == 0 else self.base + name
            head = self.payload_offset if file == 0 else PAYLOAD_ALIGNMENT
            start = head + group["start"] - self.prefixes[file]
            data = self._get(url, start, group["end"] - group["start"])
            for index, obj in group["members"]:
                at = obj.offset - group["start"]
                (out_dir / str(index)).write_bytes(data[at : at + obj.bytes])
                done += obj.bytes
            print(f"  fetched {n}/{len(groups)} ranges, {done / 2**20:.0f} of {total / 2**20:.0f} MiB", flush=True)


def referenced(value, ids: set, found: set) -> None:
    """Every string anywhere in `value` that is an object id."""
    if isinstance(value, str):
        if value in ids:
            found.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            referenced(item, ids, found)
    elif isinstance(value, list):
        for item in value:
            referenced(item, ids, found)


def renamed(value, names: dict):
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, dict):
        return {key: renamed(item, names) for key, item in value.items()}
    if isinstance(value, list):
        return [renamed(item, names) for item in value]
    return value


def spec_of(obj, new_id: str):
    if isinstance(obj, TensorObject):
        return TensorSpec(new_id, tuple(obj.shape), obj.format, obj.layout, obj.divisors)
    return ResourceSpec(new_id, obj.bytes, obj.encoding)


def sha(chunks) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def select(tdir, vdir):
    """The vision objects to copy (in the Vision artifact's order) and their ids in the result."""
    if "vision" not in vdir.components:
        die("the Vision artifact has no vision component")
    if "vision" in tdir.components:
        die("the text artifact already has a vision component")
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
    text_ids = {obj.id for obj in tdir.objects}
    # The tower's tensors go under vision/; a resource keeps its id unless the text artifact has it.
    names = {i: (i if i.startswith("resource/") and i not in text_ids else "vision/" + i) for i in sorted(wanted)}
    if set(names.values()) & text_ids:
        die("a vision object id collides with the text artifact even under vision/")
    return [obj for obj in vdir.objects if obj.id in wanted], names


def vision_bindings_of(directory) -> dict:
    return {key: b for key, b in directory.bindings.items() if key.startswith("vision")}


def vision_uses_of(directory) -> list:
    return [u for u in directory.uses if str(u.get("parameter", "")).startswith("vision")]


def layout(tdir, vdir, vision_objects, names, vision_info: dict):
    """The result's components, bindings, uses, metadata, provenance and object specs."""
    components = dict(tdir.components)
    components["vision"] = renamed(vdir.components["vision"], names)
    bindings = dict(tdir.bindings)
    bindings.update(renamed(vision_bindings_of(vdir), names))
    uses = list(tdir.uses) + renamed(vision_uses_of(vdir), names)
    metadata = dict(tdir.metadata)
    metadata["name"] = str(metadata.get("name", "qwen3.8-flash-next")) + "-vision"
    provenance = dict(tdir.provenance)
    provenance["vision"] = dict(
        vision_info, objects=len(vision_objects), renamed={k: v for k, v in names.items() if k != v}
    )
    specs = [spec_of(obj, obj.id) for obj in tdir.objects]
    specs += [spec_of(obj, names[obj.id]) for obj in vision_objects]
    return components, bindings, uses, metadata, provenance, specs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", type=Path, required=True, help="the GSQ-RCO artifact (directory or .ninfer entry)")
    ap.add_argument("--out", type=Path, required=True, help="output directory (created; must not hold an artifact)")
    ap.add_argument("--vision", default=DEFAULT_VISION, help="Vision artifact: directory, .ninfer entry or URL")
    ap.add_argument("--name", help="output entry stem (default: the text entry's stem + _vision)")
    a = ap.parse_args()

    text_entry = entry_in(a.text)
    stem = a.name or text_entry.name[: -len(".ninfer")] + "_vision"
    a.out.mkdir(parents=True, exist_ok=True)
    out_entry = a.out / f"{stem}.ninfer"
    if out_entry.exists():
        die(f"{out_entry} exists")
    free = shutil.disk_usage(a.out).free

    remote = a.vision.startswith(("http://", "https://"))
    vision = RemoteArtifact(a.vision) if remote else Artifact(entry_in(Path(a.vision)))
    with Artifact(text_entry) as text:
        need = text.payload_bytes + (1 << 30)
        if free < need:
            die(f"{a.out}: {free / 1e9:.0f} GB free, about {need / 1e9:.0f} GB needed")
        vdir, tdir = vision.directory, text.directory
        vision_objects, names = select(tdir, vdir)
        size = sum(o.bytes for o in vision_objects)
        print(
            f"vision tower: {len(vision_objects)} objects, {size / 2**20:.0f} MiB; "
            f"text artifact: {len(tdir.objects)} objects, {text.payload_bytes / 1e9:.1f} GB",
            flush=True,
        )
        vision_info = {
            "tool": "tools/capy_flash/add_vision.py",
            "source": a.vision,
            "source_revision": getattr(vision, "revision", None),
            "source_artifact_id": vision.artifact_id.hex(),
            "text_artifact_id": text.artifact_id.hex(),
        }

        with tempfile.TemporaryDirectory(dir=a.out, prefix=".vision-objects-") as scratch_name:
            scratch = Path(scratch_name)
            if remote:
                print(f"fetching from {a.vision}", flush=True)
                vision.fetch(vision_objects, scratch)
            else:
                for index, obj in enumerate(vision_objects):
                    with open(scratch / str(index), "wb") as f:
                        for chunk in vision.iter_object(obj.id):
                            f.write(chunk)
            vision_sha = {}
            for index, obj in enumerate(vision_objects):
                data = (scratch / str(index)).read_bytes()
                if len(data) != obj.bytes:
                    die(f"{obj.id}: {len(data)} bytes, expected {obj.bytes}")
                vision_sha[obj.id] = hashlib.sha256(data).hexdigest()

            components, bindings, uses, metadata, provenance, specs = layout(
                tdir, vdir, vision_objects, names, vision_info
            )
            started = time.time()
            print(f"writing {out_entry}", flush=True)
            with ArtifactWriter(
                out_entry,
                specs,
                components=components,
                bindings=bindings,
                uses=uses,
                metadata=metadata,
                provenance=provenance,
            ) as writer:
                for n, obj in enumerate(tdir.objects):
                    writer.write_object(obj.id, text.iter_object(obj.id))
                    if n % 100 == 0:
                        print(f"  {n}/{len(specs)} objects, {time.time() - started:.0f} s", flush=True)
                for index, obj in enumerate(vision_objects):
                    writer.write_object(names[obj.id], (scratch / str(index)).read_bytes())
                writer.finish()
            print(f"written in {time.time() - started:.0f} s", flush=True)

        shortlist = text_entry.with_name(text_entry.name[: -len(".ninfer")] + ".draft_shortlist.txt")
        if shortlist.is_file():
            shutil.copyfile(shortlist, a.out / f"{stem}.draft_shortlist.txt")
        else:
            print(f"warning: no draft shortlist beside {text_entry}; the engine drafts without it", flush=True)

        print("verifying every object by SHA-256", flush=True)
        bad = 0
        with Artifact(out_entry) as result:
            for n, obj in enumerate(tdir.objects):
                if sha(text.iter_object(obj.id)) != sha(result.iter_object(obj.id)):
                    bad += 1
                    print(f"  MISMATCH {obj.id}", flush=True)
                if n % 200 == 0:
                    print(f"  {n}/{len(specs)}", flush=True)
            for obj in vision_objects:
                if vision_sha[obj.id] != sha(result.iter_object(names[obj.id])):
                    bad += 1
                    print(f"  MISMATCH {names[obj.id]}", flush=True)
            count = len(result.objects)
    if not remote:
        vision.close()
    if bad:
        die(f"{bad} objects differ from their source; delete {a.out} and run again")
    print(f"ok: {count} objects verified ({len(tdir.objects)} text and MTP, {len(vision_objects)} vision)")
    print(f"serve with: ninfer-serve {out_entry} --profile flash-next --vision [--vision-device N]")


if __name__ == "__main__":
    main()
