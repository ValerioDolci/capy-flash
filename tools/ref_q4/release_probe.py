# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Check a Qwen4 release against the converter without its weights: config, index and safetensors headers only.

  release_probe.py --repo Qwen/Qwen4-27B [--revision main] --out DIR
  release_probe.py --local SNAPSHOT_DIR --out DIR        (a snapshot on disk: its headers are read in place)
  release_probe.py --config config.json --out DIR        (no index: only the config is checked)

1. Fetches config.json, model.safetensors.index.json (or the single model.safetensors) and the small tokenizer and
   template files (also those in tokenizer-compat/); from every shard only its 8-byte header length and its JSON
   header (HTTP range requests, $HF_TOKEN sent when set).
2. Writes DIR/skeleton: every shard as a sparse file of its real size holding the real header and zeros as data,
   so tools.convert opens it with every real name, dtype and shape; tensors of at most 16 elements (scalar
   multipliers such as ModelOpt's weight_scale_2) hold ones, which the decoders accept.
3. Maps the config (tools.convert.qwen4_exp.text_config) and builds the converter's model on the skeleton
   (text, mtp, vision when present), then reads one value of every logical parameter, recording the tensors
   read: a missing name, a shape mismatch, an unsupported config or a missing tokenizer or template is an error;
   the tensors no parameter reads are listed, with the dtypes of each source tensor role, and so are the tokenizer
   and template files the converter selects (tools.convert.resources) with the tokenizer's BPE options.
Writes DIR/probe.json and prints a summary. Exit 0 when the converter accepts the release, 1 otherwise.
Run from the repository root with an interpreter that has torch and safetensors.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

USER_AGENT = "capy-flash-release-probe"
# 1.0 in the floating dtypes of small source tensors.
ONES = {
    "F64": struct.pack("<d", 1.0),
    "F32": struct.pack("<f", 1.0),
    "F16": struct.pack("<e", 1.0),
    "BF16": b"\x80\x3f",
    "F8_E4M3": b"\x38",
}
SMALL_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/chat_template.jinja",
)


class Remote:
    """Files of a Hugging Face model repository, whole or by byte range."""

    def __init__(self, repo: str, revision: str) -> None:
        self.base = f"https://huggingface.co/{repo}/resolve/{revision}/"
        self.headers = {"User-Agent": USER_AGENT}
        if os.environ.get("HF_TOKEN"):
            self.headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]

    def get(self, name: str, start: int | None = None, length: int | None = None) -> bytes | None:
        headers = dict(self.headers)
        if start is not None:
            headers["Range"] = f"bytes={start}-{start + length - 1}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(self.base + name, headers=headers), timeout=120
                ) as r:
                    data = r.read()
                if length is not None and len(data) != length:
                    raise OSError(f"got {len(data)} of {length} bytes")
                return data
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    return None
                if attempt == 4 or error.code in (401, 403):
                    raise SystemExit(f"{self.base + name}: HTTP {error.code} (gated or private: set HF_TOKEN)")
            except OSError as error:
                if attempt == 4:
                    raise SystemExit(f"{self.base + name}: {error}")
            time.sleep(2 * (attempt + 1))
        raise AssertionError


class Local:
    def __init__(self, root: Path) -> None:
        self.root = root

    def get(self, name: str, start: int | None = None, length: int | None = None) -> bytes | None:
        path = self.root / name
        if not path.exists():
            return None
        with open(path, "rb") as f:
            if start is None:
                return f.read()
            f.seek(start)
            return f.read(length)


def fetch_skeleton(source, out: Path) -> dict:
    """The small files and every shard's header; shards become sparse files of their real size."""
    out.mkdir(parents=True, exist_ok=True)
    for name in SMALL_FILES:
        data = source.get(name)
        if data is not None:
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            (out / name).write_bytes(data)
    if not (out / "config.json").exists():
        raise SystemExit("the release has no config.json")
    index = source.get("model.safetensors.index.json")
    if index is not None:
        (out / "model.safetensors.index.json").write_bytes(index)
        shards = sorted(set(json.loads(index)["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    sizes = {}
    for shard in shards:
        head = source.get(shard, 0, 8)
        if head is None:
            raise SystemExit(f"shard {shard} is missing")
        (length,) = struct.unpack("<Q", head)
        header = source.get(shard, 8, length)
        entries = {key: entry for key, entry in json.loads(header).items() if key != "__metadata__"}
        size = 8 + length + max((entry["data_offsets"][1] for entry in entries.values()), default=0)
        with open(out / shard, "wb") as f:
            f.write(head + header)
            f.truncate(size)
            for entry in entries.values():
                one = ONES.get(entry["dtype"])
                begin, end = entry["data_offsets"]
                if one and (end - begin) // len(one) <= 16:
                    f.seek(8 + length + begin)
                    f.write(one * ((end - begin) // len(one)))
        sizes[shard] = size
        print(f"  header {shard}: {length} bytes, {size / 2**30:.2f} GiB of tensors", flush=True)
    return sizes


def probe(root: Path) -> dict:
    """Converter checks on a (skeleton) checkpoint: config mapping, every parameter's sources, unread tensors."""
    from tools.convert.qwen4_exp import build_model, is_qwen4_exp, text_config
    from tools.convert.sources.safetensors import SafetensorsSource

    report: dict = {"errors": []}
    config = json.loads((root / "config.json").read_text())
    report["architectures"] = config.get("architectures")
    if not is_qwen4_exp(config):
        report["errors"].append(f"architectures {config.get('architectures')!r}: not a Qwen4Exp mathematics class")
        return report
    try:
        mapped = text_config(config, mtp=False)
    except ValueError as error:
        report["errors"].append(f"config: {error}")
        return report
    report["text"] = {k: v for k, v in mapped.items() if not isinstance(v, (list, dict))}
    report["text"]["layer_types"] = dict(Counter(mapped["layer_types"]))
    report["resources"] = resource_sources(root)
    if not ((root / "model.safetensors.index.json").exists() or (root / "model.safetensors").exists()):
        return report
    with SafetensorsSource(root) as source:
        names = {name for name in _tensor_names(root)}
        components = ["text"]
        if any(name.startswith("mtp.") for name in names):
            components.append("mtp")
        if "vision_config" in config and any(".visual." in name or name.startswith("visual.") for name in names):
            components.append("vision")
        report["components"] = components
        touched = set()
        for method in ("describe", "read_flat"):
            original = getattr(source, method)

            def wrapped(name, *args, _original=original, **kwargs):
                touched.add(name)
                return _original(name, *args, **kwargs)

            setattr(source, method, wrapped)
        try:
            model = build_model(source, components=tuple(components))
        except (ValueError, KeyError, FileNotFoundError) as error:
            report["errors"].append(f"build_model({','.join(components)}): {type(error).__name__}: {error}")
            return report
        for name, parameter in model.parameters.items():
            try:
                parameter.source.values(0, 1)
            except Exception as error:  # noqa: BLE001 - every failure is a finding
                report["errors"].append(f"{name}: {type(error).__name__}: {error}")
        report["parameters"] = len(model.parameters)
        unread = sorted(names - touched)
        report["unread"] = sorted({_role(name) for name in unread})
        report["unread_count"] = len(unread)
        dtypes = defaultdict(set)
        for name in touched & names:
            dtypes[_role(name)].add(source.describe(name).dtype)
        report["dtypes"] = {role: sorted(map(str, kinds)) for role, kinds in sorted(dtypes.items())}
        experts = {kind for role, kinds in dtypes.items() if _routed_gate(role) for kind in kinds}
        report["routed_experts"] = sorted(experts)
    return report


def resource_sources(root: Path) -> dict:
    """Where the converter takes the tokenizer and the chat template from (tools.convert.resources),
    and the tokenizer's BPE options; build_model reports a missing file as a converter error."""
    from tools.convert.resources import chat_template_path, tokenizer_dir

    selected = tokenizer_dir(root)
    if not (selected / "tokenizer.json").is_file():
        return {"tokenizer": None}
    template = chat_template_path(root, selected)
    model = json.loads((selected / "tokenizer.json").read_text()).get("model", {})
    return {
        "tokenizer": str((selected / "tokenizer.json").relative_to(root)),
        "chat_template": str(template.relative_to(root)) if template else "tokenizer_config.json chat_template",
        "model": {key: model.get(key) for key in ("type", "ignore_merges", "byte_fallback")},
        "vocab": len(model.get("vocab", {})),
    }


def _tensor_names(root: Path) -> list[str]:
    index = root / "model.safetensors.index.json"
    if index.exists():
        return list(json.loads(index.read_text())["weight_map"])
    with open(root / "model.safetensors", "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        return [k for k in json.loads(f.read(length)) if k != "__metadata__"]


def _routed_gate(role: str) -> bool:
    return not role.startswith("mtp.") and role.endswith("mlp.experts.E.gate_proj.weight")


def _role(name: str) -> str:
    name = re.sub(r"\.layers\.\d+\.", ".layers.N.", name)
    name = re.sub(r"\.blocks\.\d+\.", ".blocks.N.", name)
    name = re.sub(r"\.experts\.\d+\.", ".experts.E.", name)
    return re.sub(r"\.shard_\d+\.", ".shard_S.", name)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="Hugging Face model repository, e.g. Qwen/Qwen4-27B")
    src.add_argument("--local", type=Path, help="a snapshot directory on disk")
    src.add_argument("--config", type=Path, help="a config.json alone")
    p.add_argument("--revision", default="main")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    skeleton = args.out / "skeleton"
    if args.config:
        skeleton.mkdir(parents=True, exist_ok=True)
        shutil.copy(args.config, skeleton / "config.json")
    else:
        fetch_skeleton(Remote(args.repo, args.revision) if args.repo else Local(args.local), skeleton)
    report = probe(skeleton)
    report["source"] = args.repo or str(args.local or args.config)
    (args.out / "probe.json").write_text(json.dumps(report, indent=1))
    print(f"architectures {report.get('architectures')}; components {report.get('components', ['config only'])}")
    if "text" in report:
        t = report["text"]
        keys = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "hc_lowrank")
        keys += ("indexer_n_heads", "indexer_head_dim", "indexer_budget", "intermediate_size", "num_experts")
        print("text " + " ".join(f"{k}={t[k]}" for k in keys if k in t) + f" layers {t['layer_types']}")
    for role, kinds in report.get("dtypes", {}).items():
        if kinds != ["BF16"]:
            print(f"  dtype {role}: {kinds}")
    if report.get("resources", {}).get("tokenizer"):
        r = report["resources"]
        print(f"resources: {r['tokenizer']} ({r['model']}, {r['vocab']} entries), template {r['chat_template']}")
    if report.get("unread"):
        print(f"  {report['unread_count']} tensors not read by the converter: {report['unread'][:12]}")
    for error in report["errors"][:40]:
        print("  REJECTED " + error)
    print("PASS (converter)" if not report["errors"] else f"FAIL: {len(report['errors'])} converter errors")
    sys.exit(1 if report["errors"] else 0)


if __name__ == "__main__":
    main()
