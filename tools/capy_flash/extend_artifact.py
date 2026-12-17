"""What add_vision.py's paths share: HTTP range requests, and the new artifact that holds every object of
the text artifact byte for byte plus the objects of an added component, each verified by SHA-256."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request

from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorObject, TensorSpec, decode_directory
from tools.artifact.writer import ArtifactWriter

USER_AGENT = "capy-flash-add-vision"
GAP = 1 << 20  # objects closer than this share one range request
MAX_RANGE = 256 << 20
CHUNK = 64 << 20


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


def http_get(url: str, start: int | None = None, length: int | None = None, out=None) -> bytes | str:
    """Bytes [start, start + length) of `url` (the whole file without a range). With `out`, they are
    written there in chunks and the result is their SHA-256; an interrupted transfer resumes where it
    stopped, still one range of the file."""
    done, digest, data = 0, hashlib.sha256(), bytearray()
    for attempt in range(6):
        headers = {"User-Agent": USER_AGENT}
        if start is not None:
            headers["Range"] = f"bytes={start + done}-{start + length - 1}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                while chunk := response.read(CHUNK if out is not None else -1):
                    done += len(chunk)
                    if out is None:
                        data += chunk
                    else:
                        out.write(chunk)
                        digest.update(chunk)
            if length is not None and done != length:
                raise OSError(f"got {done} of {length} bytes")
            return digest.hexdigest() if out is not None else bytes(data)
        except OSError as error:
            if attempt == 5:
                die(f"{url} bytes {start}+{length}: {error}")
            if out is None:
                done, data = 0, bytearray()
            time.sleep(2 * (attempt + 1))
    raise AssertionError


def hf_revision(url: str):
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


class RemoteArtifact:
    """The directory and object bytes of an artifact behind an HTTP URL (range requests)."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.base = url.rsplit("/", 1)[0] + "/"
        self.revision = hf_revision(url)
        magic, json_bytes, self.artifact_id = HEADER.unpack(http_get(url, 0, HEADER.size))
        if magic != MAGIC:
            die(f"{url}: not an NInfer v3 entry")
        self.directory = decode_directory(http_get(url, HEADER.size, json_bytes), entry_name=url.rsplit("/", 1)[1])
        self.payload_offset = align_up(HEADER.size + json_bytes, PAYLOAD_ALIGNMENT)
        self.prefixes = [0]
        for file in self.directory.files:
            self.prefixes.append(self.prefixes[-1] + file.payload_bytes)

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
            data = http_get(url, start, group["end"] - group["start"])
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


def added_ids(ids, text_ids: set) -> dict:
    """The added objects' ids in the result: tensors under vision/, a resource keeps its id unless the
    text artifact has it."""
    names = {i: (i if i.startswith("resource/") and i not in text_ids else "vision/" + i) for i in sorted(ids)}
    if set(names.values()) & text_ids:
        die("a vision object id collides with the text artifact even under vision/")
    return names


def spec_of(obj, new_id: str):
    if isinstance(obj, TensorObject):
        return TensorSpec(new_id, tuple(obj.shape), obj.format, obj.layout, obj.divisors)
    return ResourceSpec(new_id, obj.bytes, obj.encoding)


def sha(chunks) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Added:
    """An object of the added component: its spec in the result, the file holding its bytes, their SHA-256."""

    spec: TensorSpec | ResourceSpec
    path: Path
    sha256: str


def require_space(text: Artifact, out: Path, extra: int) -> None:
    free, need = shutil.disk_usage(out).free, text.payload_bytes + extra
    if free < need:
        die(f"{out}: {free / 1e9:.0f} GB free, about {need / 1e9:.0f} GB needed")


def write_extended(text: Artifact, out_entry: Path, added: list[Added], **directory) -> int:
    """Writes `out_entry`: every object of `text` byte for byte, then `added`, under `directory`
    (components, bindings, uses, metadata, provenance); then compares every object of the result
    by SHA-256 with its source. Returns the object count."""
    objects = text.directory.objects
    specs = [spec_of(obj, obj.id) for obj in objects] + [item.spec for item in added]
    started = time.time()
    print(f"writing {out_entry}", flush=True)
    with ArtifactWriter(out_entry, specs, **directory) as writer:
        for n, obj in enumerate(objects):
            writer.write_object(obj.id, text.iter_object(obj.id))
            if n % 100 == 0:
                print(f"  {n}/{len(specs)} objects, {time.time() - started:.0f} s", flush=True)
        for item in added:
            writer.write_object(item.spec.id, item.path.read_bytes())
        writer.finish()
    print(f"written in {time.time() - started:.0f} s", flush=True)

    print("verifying every object by SHA-256", flush=True)
    bad = 0
    with Artifact(out_entry) as result:
        for n, obj in enumerate(objects):
            if sha(text.iter_object(obj.id)) != sha(result.iter_object(obj.id)):
                bad += 1
                print(f"  MISMATCH {obj.id}", flush=True)
            if n % 200 == 0:
                print(f"  {n}/{len(specs)}", flush=True)
        for item in added:
            if item.sha256 != sha(result.iter_object(item.spec.id)):
                bad += 1
                print(f"  MISMATCH {item.spec.id}", flush=True)
        count = len(result.objects)
    if bad:
        die(f"{bad} objects differ from their source; delete {out_entry.parent} and run again")
    return count
