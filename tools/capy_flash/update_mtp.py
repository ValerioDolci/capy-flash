#!/usr/bin/env python3
"""Update the MTP layer of a downloaded artifact to a newer revision of its Hugging Face repository.

A model's publisher can retrain the MTP draft layer and leave every other weight unchanged, as Qwen did for
Qwen4-35B-A3B on 7 December 2026. The republished artifact then differs from the one you have only in the MTP layer
(0.48 GB of the 42.8 GB of Qwen4-35B-A3B), its directory and the file headers. This tool updates your copy in place:

  1. reads the repository's SHA256SUMS and the artifact's directory (a few MB, over HTTP range requests);
  2. checks that your artifact has the same layout (the same objects at the same offsets, bindings, uses and
     components); if not, it stops and you download the artifact in full;
  3. downloads only the objects of the MTP layer (those the `mtp/` bindings and uses refer to), the directory and the
     file headers, and writes them over your files;
  4. updates the repository's small files you have beside it (README, conversion report, SHA256SUMS), adds the MTP
     draft shortlist if the repository has one, and checks every file against SHA256SUMS: the result is the published
     artifact, byte for byte. An artifact already up to date gets the small files only.

  python3 update_mtp.py <artifact .ninfer or its directory> [--repo REPO] [--revision REV]
  python3 update_mtp.py <artifact> --source <directory or .ninfer of the newer artifact>

Stop the server that uses the artifact first. Running the tool again repeats an interrupted update; `--revision` with
an earlier commit of the repository goes back. It needs only the Python 3.11 standard library, so it runs without a
checkout of capy-flash:

  curl -fsSLO https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/tools/capy_flash/update_mtp.py
"""

import argparse
import hashlib
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_REPO = "Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash"
HEADER = struct.Struct("<8sQ16s")  # magic, directory bytes (entry) or part index, artifact id
MAGIC = b"NINFER\x00\x03"
PART_MAGIC = b"NINPRT\x00\x03"
PAYLOAD_ALIGNMENT = 4096
LAYOUT_KEYS = ("objects", "bindings", "uses", "components", "files")
GAP = 1 << 20  # objects closer than this share one range request
MAX_RANGE = 256 << 20
USER_AGENT = "capy-flash-update-mtp"


def die(message: str) -> None:
    sys.exit(f"update_mtp: {message}")


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class Remote:
    """The files of one revision of a Hugging Face model repository."""

    def __init__(self, repo: str, revision: str) -> None:
        self.repo = repo
        self.revision = self._commit(revision)
        self.base = f"https://huggingface.co/{repo}/resolve/{self.revision}/"
        self.label = f"{repo} at {self.revision[:12]}"

    def _commit(self, revision: str) -> str:
        """The commit a branch or tag points to now, so that every request reads the same revision."""

        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        url = f"https://huggingface.co/{self.repo}/resolve/{revision}/SHA256SUMS"
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.build_opener(NoRedirect).open(request, timeout=60) as response:
                commit = response.headers.get("x-repo-commit")
        except urllib.error.HTTPError as answer:
            if answer.code == 404:
                die(f"{url}: not found (check --repo and --revision)")
            commit = answer.headers.get("x-repo-commit")
        except OSError as error:
            die(f"{url}: {error}")
        if not commit:
            die(f"{url}: no x-repo-commit in the answer")
        return commit

    def read(self, name: str, start: int, length: int) -> bytes:
        headers = {"User-Agent": USER_AGENT}
        if length >= 0:
            headers["Range"] = f"bytes={start}-{start + length - 1}"
        for attempt in range(6):
            try:
                request = urllib.request.Request(self.base + name, headers=headers)
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                if length >= 0 and len(data) != length:
                    raise OSError(f"got {len(data)} of {length} bytes")
                return data
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    die(f"{self.base + name}: not found")
                if attempt == 5:
                    die(f"{self.base + name}: {error}")
            except OSError as error:
                if attempt == 5:
                    die(f"{self.base + name} bytes {start}+{length}: {error}")
            time.sleep(2 * (attempt + 1))
        raise AssertionError

    def whole(self, name: str) -> bytes:
        return self.read(name, 0, -1)


class Local:
    """A directory holding the newer artifact."""

    def __init__(self, path: Path) -> None:
        self.dir = path if path.is_dir() else path.parent
        self.label = str(self.dir)

    def read(self, name: str, start: int, length: int) -> bytes:
        with open(self.dir / name, "rb") as f:
            f.seek(start)
            return f.read() if length < 0 else f.read(length)

    def whole(self, name: str) -> bytes:
        return self.read(name, 0, -1)


def parse_sums(text: str) -> dict:
    sums = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*")] = digest
    return sums


def directory_of(read, name: str):
    """(header bytes, directory bytes, parsed directory, payload offset) of an entry file."""
    header = read(name, 0, HEADER.size)
    magic, size, _ = HEADER.unpack(header)
    if magic != MAGIC:
        die(f"{name}: not a capy-flash artifact entry")
    raw = read(name, HEADER.size, size)
    return header, raw, json.loads(raw), align_up(HEADER.size + size, PAYLOAD_ALIGNMENT)


def entry_of(path: Path) -> Path:
    if path.is_file():
        return path
    found = sorted(path.glob("*.ninfer"))
    if len(found) != 1:
        die(f"{path}: expected one *.ninfer entry, found {len(found)}")
    return found[0]


def referenced(value, ids: set, out: set) -> set:
    if isinstance(value, str):
        if value in ids:
            out.add(value)
    elif isinstance(value, dict):
        for item in value.values():
            referenced(item, ids, out)
    elif isinstance(value, list):
        for item in value:
            referenced(item, ids, out)
    return out


def mtp_objects(directory: dict) -> list:
    """The objects of the MTP layer: those its bindings and uses refer to, and nothing else does."""
    ids = {obj["id"] for obj in directory["objects"]}
    mtp, rest = set(), set()
    for name, binding in directory["bindings"].items():
        referenced(binding, ids, mtp if name.startswith("mtp/") else rest)
    for use in directory["uses"]:
        referenced(use, ids, mtp if str(use.get("parameter", "")).startswith("mtp/") else rest)
    if not mtp:
        die("the artifact has no MTP layer")
    if mtp & rest:
        die("MTP objects shared with the rest of the model: this tool cannot update them alone")
    return sorted((obj for obj in directory["objects"] if obj["id"] in mtp), key=lambda obj: obj["offset"])


def placed(directory: dict, payload_offset: int, obj: dict):
    """(file index, offset in that file) of an object; objects do not cross files."""
    start = 0
    for index, file in enumerate(directory["files"]):
        if obj["offset"] < start + file["payload_bytes"]:
            if obj["offset"] + obj["bytes"] > start + file["payload_bytes"]:
                die(f"{obj['id']} crosses a file boundary")
            base = payload_offset if index == 0 else PAYLOAD_ALIGNMENT
            return index, base + obj["offset"] - start
        start += file["payload_bytes"]
    die(f"{obj['id']} is outside the payload")


def groups(spans):
    """Neighbouring (file, offset, length) spans merged into range requests."""
    out = []
    for span in spans:
        last = out[-1] if out else None
        if (
            last
            and last[0] == span[0]
            and span[1] - (last[1] + last[2]) < GAP
            and span[1] + span[2] - last[1] <= MAX_RANGE
        ):
            last[2] = span[1] + span[2] - last[1]
            last[3].append(span)
        else:
            out.append([span[0], span[1], span[2], [span]])
    return out


def users_of(paths) -> list:
    """Processes that hold one of the files open or mapped (Linux)."""
    targets = {str(p.resolve()) for p in paths}
    found = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            names = {os.readlink(fd) for fd in (proc / "fd").iterdir()}
            names |= {line.split(None, 5)[5].strip() for line in open(proc / "maps") if len(line.split(None, 5)) == 6}
        except OSError:
            continue
        if names & targets:
            found.add(int(proc.name))
    found.discard(os.getpid())
    return sorted(found)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def update_small_files(folder: Path, files: list, sums: dict, sums_text: str, source) -> list:
    """The repository's files other than the artifact's: those you have beside it, the conversion report and the MTP
    draft shortlist, which the engine reads from beside the artifact. Returns their names."""
    small = [
        name
        for name in sums
        if folder / name not in files
        and (name.endswith((".conversion.json", ".draft_shortlist.txt")) or (folder / name).is_file())
    ]
    for name in small:
        (folder / name).write_bytes(source.whole(name))
    (folder / "SHA256SUMS").write_text(sums_text)
    print(f"updated beside it: {', '.join(small + ['SHA256SUMS'])}", flush=True)
    return small


def verify(paths, sums: dict) -> list:
    with ThreadPoolExecutor(len(paths)) as ex:
        got = list(ex.map(sha256, paths))
    return [p.name for p, digest in zip(paths, got) if digest != sums[p.name]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("artifact", type=Path, help="the artifact to update: its .ninfer entry or its directory")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repository (default {DEFAULT_REPO})")
    ap.add_argument("--revision", default="main", help="branch, tag or commit of the repository (default main)")
    ap.add_argument(
        "--source", type=Path, help="a local directory or .ninfer of the newer artifact instead of the repository"
    )
    a = ap.parse_args()

    entry = entry_of(a.artifact)
    folder = entry.parent
    source = Local(a.source) if a.source else Remote(a.repo, a.revision)
    sums_text = source.whole("SHA256SUMS").decode()
    sums = parse_sums(sums_text)
    if entry.name not in sums:
        die(f"{entry.name} is not in the SHA256SUMS of {source.label}")

    new_header, new_raw, new_dir, new_offset = directory_of(source.read, entry.name)
    old_header, old_raw, old_dir, _ = directory_of(Local(folder).read, entry.name)
    changed = [key for key in LAYOUT_KEYS if old_dir.get(key) != new_dir.get(key)]
    if changed or len(old_raw) != len(new_raw):
        die(
            f"{entry.name} has a different layout from the one in {source.label} ({', '.join(changed) or 'directory size'}): "
            "download the artifact in full"
        )
    files = [entry] + [folder / f["path"] for f in new_dir["files"][1:]]
    for path, file in zip(files, new_dir["files"]):
        base = new_offset if path == entry else PAYLOAD_ALIGNMENT
        if not path.is_file() or path.stat().st_size != base + file["payload_bytes"]:
            die(f"{path}: missing or of the wrong size")
    for path in files:
        if path.name not in sums:
            die(f"{path.name} is not in the SHA256SUMS of {source.label}")

    if old_header == new_header and old_raw == new_raw:
        print(f"{entry.name} already has the directory of {source.label}; checking SHA-256", flush=True)
        if not verify(files, sums):
            small = update_small_files(folder, files, sums, sums_text, source)
            bad = verify([folder / name for name in small], sums) if small else []
            if bad:
                die(f"{', '.join(bad)} differ from SHA256SUMS after the update: run the tool again")
            print("ok: already up to date")
            return
        print("the files differ from SHA256SUMS: updating them again", flush=True)

    busy = users_of(files)
    if busy:
        die(f"processes {busy} have the artifact open: stop the server first")

    objects = mtp_objects(new_dir)
    spans = [(*placed(new_dir, new_offset, obj), obj["bytes"]) for obj in objects]
    total = sum(span[2] for span in spans)
    print(f"downloading the MTP layer from {source.label}: {len(objects)} objects, {total / 2**30:.2f} GiB", flush=True)
    handles = [open(path, "r+b") for path in files]
    try:
        done, started = 0, time.time()
        for index, start, length, members in groups(spans):
            data = source.read(files[index].name, start, length)
            for _, offset, size in members:
                handles[index].seek(offset)
                handles[index].write(data[offset - start : offset - start + size])
                done += size
            print(f"  {done / 2**30:.2f} / {total / 2**30:.2f} GiB, {time.time() - started:.0f} s", flush=True)
        for index in range(1, len(files)):
            handles[index].seek(0)
            handles[index].write(source.read(files[index].name, 0, HEADER.size))
        handles[0].seek(HEADER.size)
        handles[0].write(new_raw)
        for handle in handles:
            handle.flush()
            os.fsync(handle.fileno())
        handles[0].seek(0)
        handles[0].write(new_header)
        handles[0].flush()
        os.fsync(handles[0].fileno())
    finally:
        for handle in handles:
            handle.close()

    small = update_small_files(folder, files, sums, sums_text, source)
    print("checking every file against SHA256SUMS", flush=True)
    bad = verify(files + [folder / name for name in small], sums)
    if bad:
        die(
            f"{', '.join(bad)} differ from SHA256SUMS after the update: run the tool again, or download the artifact in full"
        )
    print(f"ok: {entry.name} now matches {source.label}")


if __name__ == "__main__":
    main()
