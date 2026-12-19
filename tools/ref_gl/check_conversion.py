"""Compare a Muse Glimmer artifact with its ModelOpt checkpoint, bit for bit (CPU).

    python -I tools/ref_gl/check_conversion.py --checkpoint DIR [--draft DIR] --artifact X.ninfer [--json OUT]

Run from any directory (the script adds the repository root to ``sys.path``). Every logical parameter
of the artifact is decoded from its stored words and compared with the checkpoint tensors it comes
from; the mapping below is written from the artifact contract and does not use the converter:

- NVFP4 parameters: the parent is ``nvfp4`` in ``block_scale_k16_m128x4_v1`` with one weight divisor;
  the parameter's rows hold the checkpoint's code bytes and E4M3FN scale words unchanged and the
  divisor word is ``fl32(1 / weight_scale_2)`` of the parameter's own tensor, so every member of a
  parent states the same one;
- the output head: the checkpoint's rows, then rows of code 0 and scale 0 up to the next multiple of
  256 rows;
- the embedding: ``nvfp4_row_e4m3_g16`` rows (``row_interleaved_v1``) equal to the checkpoint's codes
  and scales, and G equal to ``embed_tokens.weight_scale_2``, bit for bit;
- BF16 parameters (norms, convolutions, the drafter's kernel projections and candidate selector):
  words identical;
- Uses: exactly the contract's (parameter, input) pairs; ``AllowA4`` exactly on the Text layers'
  ``ffn_input`` and ``ffn_product``, each with the activation divisor ``fl32(1 / input_scale)`` of the
  parameter's own tensor; ``A16Only`` without auxiliaries everywhere else;
- components: the Text config is the checkpoint's ``text_config`` with the Text architecture, the
  ``dflash2`` config the drafter's config.json; the Text resources are the checkpoint's files.

Every checkpoint tensor of the language model (``model.language_model.*``, ``lm_head.*``) and of the
drafter must be read; the Vision tower is not converted. Exit status 0 only if everything matches;
the report lists each mismatch by logical name.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import struct
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.artifact.codecs.nvfp4 import unswizzle_nvfp4_scales  # noqa: E402
from tools.artifact.layouts import block_scale_geometry  # noqa: E402
from tools.artifact.reader import Artifact  # noqa: E402

LM = "model.language_model."
NVFP4, NVFP4_LAYOUT = "nvfp4", "block_scale_k16_m128x4_v1"
NVFP4_ROW, NVFP4_ROW_LAYOUT = "nvfp4_row_e4m3_g16", "row_interleaved_v1"
TEXT_ARCHITECTURE = "MuseGlimmerForCausalLM"
HEAD_ROW_ALIGNMENT = 256
RESOURCES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
A4_INPUTS = ("/ffn_input", "/ffn_product")


class Checkpoint:
    def __init__(self, directory: Path):
        self.directory = directory
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            self.files = {name: directory / file for name, file in weight_map.items()}
        else:
            path = directory / "model.safetensors"
            with safe_open(str(path), framework="pt") as handle:
                self.files = {name: path for name in handle.keys()}
        self.handles = {}
        self.used: set[str] = set()

    def get(self, name: str) -> torch.Tensor:
        path = self.files[name]
        if path not in self.handles:
            self.handles[path] = safe_open(str(path), framework="pt")
        self.used.add(name)
        return self.handles[path].get_tensor(name)


def mapping(text: dict, draft: dict | None) -> dict[str, tuple[str, str, str, tuple[str, ...]]]:
    """Logical name -> (kind, checkpoint, checkpoint tensor or prefix, Use inputs)."""
    out: dict[str, tuple[str, str, str, tuple[str, ...]]] = {
        "text/token_embedding": ("rows", "text", LM + "embed_tokens", ()),
        "text/token_embedding_global_scale": ("global", "text", LM + "embed_tokens.weight_scale_2", ()),
    }
    for layer in range(text["num_hidden_layers"]):
        p, sp = f"text/layers/{layer}/", f"{LM}layers.{layer}."
        for role, field in (
            ("input_norm", "input_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
            ("pre_ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffn_norm", "post_feedforward_layernorm"),
        ):
            out[p + role] = ("words", "text", sp + field + ".weight", ())
        for role in ("query", "key", "value", "gate"):
            field = "gate_proj" if role == "gate" else role[0] + "_proj"
            out[p + "attention/" + role] = ("nvfp4", "text", sp + "self_attn." + field, (p + "attention_input",))
        out[p + "attention/output"] = ("nvfp4", "text", sp + "self_attn.o_proj", (p + "attention_output",))
        for role in ("gate", "up"):
            out[p + "ffn/" + role] = ("nvfp4", "text", sp + f"mlp.{role}_proj", (p + "ffn_input",))
        out[p + "ffn/down"] = ("nvfp4", "text", sp + "mlp.down_proj", (p + "ffn_product",))
    out["text/final_norm"] = ("words", "text", LM + "norm.weight", ())
    out["text/output_head"] = ("head", "text", "lm_head", ("text/final_hidden",))
    if draft is None:
        return out
    out["dflash2/feature_projection"] = ("nvfp4", "draft", "fc", ("dflash2/target_features",))
    out["dflash2/context_norm"] = ("words", "draft", "hidden_norm.weight", ())
    out["dflash2/final_norm"] = ("words", "draft", "norm.weight", ())
    for layer in range(draft["num_hidden_layers"]):
        p, sp = f"dflash2/layers/{layer}/", f"layers.{layer}."
        a, ap = p + "attention/", sp + "self_attn."
        out[p + "input_norm"] = ("words", "draft", sp + "input_layernorm.weight", ())
        out[p + "post_attention_norm"] = ("words", "draft", sp + "post_attention_layernorm.weight", ())
        out[a + "query"] = ("nvfp4", "draft", ap + "q_proj", (a + "input",))
        out[a + "key"] = ("nvfp4", "draft", ap + "k_proj", (a + "input", "dflash2/context"))
        out[a + "value"] = ("nvfp4", "draft", ap + "v_proj", (a + "input", "dflash2/context"))
        out[a + "query_norm"] = ("words", "draft", ap + "q_norm.weight", ())
        out[a + "key_norm"] = ("words", "draft", ap + "k_norm.weight", ())
        out[a + "output"] = ("nvfp4", "draft", ap + "o_proj", (a + "output_input",))
        out[p + "mlp/gate"] = ("nvfp4", "draft", sp + "mlp.gate_proj", (p + "mlp/input",))
        out[p + "mlp/up"] = ("nvfp4", "draft", sp + "mlp.up_proj", (p + "mlp/input",))
        out[p + "mlp/down"] = ("nvfp4", "draft", sp + "mlp.down_proj", (p + "mlp/product",))
        for branch in ("attention_conv", "mlp_conv"):
            out[p + branch + "/base_kernel"] = ("words", "draft", sp + branch + ".base_kernel", ())
            out[p + branch + "/kernel_projection"] = (
                "words",
                "draft",
                sp + branch + ".kernel_projection.weight",
                (p + branch + "/input",),
            )
    s = "dflash2/candidate_selector/"
    out[s + "hidden_projection"] = (
        "words",
        "draft",
        "candidate_selector.hidden_projection.weight",
        ("dflash2/final_hidden",),
    )
    for role in ("predecessor_codebook", "successor_codebook"):
        out[s + role] = ("words", "draft", "candidate_selector." + role, ())
    return out


def reciprocal_word(value: torch.Tensor) -> bytes:
    """``fl32(1 / value)`` of one FP32 checkpoint multiplier."""
    if value.dtype != torch.float32 or value.numel() != 1:
        raise ValueError(f"expected one FP32 multiplier, got {value.dtype}{tuple(value.shape)}")
    return struct.pack("<f", 1.0 / float(value.reshape(())))


def u8(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().view(torch.uint8)


class Store:
    """Logical parameters of the artifact: their parent object and element range."""

    def __init__(self, path: Path):
        self.artifact = Artifact(path)
        self.directory = self.artifact.directory
        self.bindings = self.directory.bindings

    def part(self, name: str):
        binding = self.bindings[name]
        if "object" in binding:
            obj = self.artifact.object(binding["object"])
            total = 1
            for dim in obj.shape:
                total *= dim
            return obj, 0, total
        (part,) = binding["parts"]
        return self.artifact.object(part["object"]), part["range"][0], part["range"][1]

    def rows(self, name: str):
        """(parent, first row, last row) of a matrix parameter."""
        obj, begin, end = self.part(name)
        k = obj.shape[-1]
        if len(obj.shape) != 2 or begin % k or end % k:
            raise ValueError(f"{name}: not whole rows of a matrix parent")
        return obj, begin // k, end // k

    def raw(self, obj) -> torch.Tensor:
        return torch.frombuffer(bytearray(self.artifact.read_object(obj.id)), dtype=torch.uint8)

    @lru_cache(maxsize=1)  # noqa: B019 - one Store per run; the members of a parent are checked in a row
    def nvfp4_parent(self, object_id: str):
        """(codes [N, K/2], natural scales [N, K/16], divisor words) of an NVFP4 parent."""
        obj = self.artifact.object(object_id)
        geometry = block_scale_geometry(NVFP4, obj.shape, obj.divisors)
        raw = self.raw(obj)
        codes = raw[: geometry.code_plane_bytes].reshape(geometry.n, geometry.k // 2)
        plane = raw[geometry.scale_plane_offset : geometry.scale_plane_offset + geometry.scale_plane_bytes]
        scales = unswizzle_nvfp4_scales(plane, obj.shape)
        divisors = bytes(raw[geometry.weight_divisor_offset :].numpy())
        return codes, scales, divisors

    def scalar_word(self, binding: dict) -> bytes:
        """The FP32 word of a one-element binding (an auxiliary input)."""
        if "object" in binding:
            obj, begin, end = self.artifact.object(binding["object"]), 0, 1
            count = 1
            for dim in obj.shape:
                count *= dim
            if count != 1:
                raise ValueError(f"{obj.id}: expected one element")
        else:
            (part,) = binding["parts"]
            obj, (begin, end) = self.artifact.object(part["object"]), part["range"]
            if end - begin != 1:
                raise ValueError(f"{obj.id}: expected one element")
        if obj.format != "fp32":
            raise ValueError(f"{obj.id}: format {obj.format}, expected fp32")
        return self.artifact.read_range(obj.offset + 4 * begin, 4)


def check_words(store: Store, name: str, reference: torch.Tensor) -> str | None:
    obj, begin, end = store.part(name)
    if end - begin != reference.numel():
        return f"{end - begin} elements, checkpoint {reference.numel()}"
    if "object" in store.bindings[name] and tuple(obj.shape) != tuple(reference.shape):
        return f"shape {tuple(obj.shape)}, checkpoint {tuple(reference.shape)}"
    if obj.format != "bf16" or reference.dtype != torch.bfloat16:
        return f"format {obj.format}, checkpoint {reference.dtype}; expected BF16 words"
    stored = store.artifact.read_range(obj.offset + 2 * begin, 2 * (end - begin))
    return None if stored == u8(reference).numpy().tobytes() else "BF16 words differ"


def check_nvfp4(store: Store, name: str, ckpt: Checkpoint, prefix: str, *, head: bool = False) -> str | None:
    obj, first, last = store.rows(name)
    if (obj.format, obj.layout) != (NVFP4, NVFP4_LAYOUT):
        return f"parent {obj.format}/{obj.layout}, expected {NVFP4}/{NVFP4_LAYOUT}"
    if obj.divisors != 1:
        return f"parent stores {obj.divisors} weight divisors, expected one"
    weight, scale = ckpt.get(prefix + ".weight"), ckpt.get(prefix + ".weight_scale")
    divisor = reciprocal_word(ckpt.get(prefix + ".weight_scale_2"))
    if weight.dtype != torch.uint8 or scale.dtype != torch.float8_e4m3fn:
        return f"checkpoint {weight.dtype}/{scale.dtype}, expected U8 codes and E4M3FN scales"
    n, k = weight.shape[0], 2 * weight.shape[1]
    rows = last - first
    if obj.shape[1] != k:
        return f"parent K {obj.shape[1]}, checkpoint {k}"
    if head:
        want = -(-n // HEAD_ROW_ALIGNMENT) * HEAD_ROW_ALIGNMENT
        if rows != want:
            return f"{rows} rows, expected the checkpoint's {n} padded to {want}"
    elif rows != n:
        return f"{rows} rows, checkpoint {n}"
    codes, scales, divisors = store.nvfp4_parent(obj.id)
    if divisors != divisor:
        return f"weight divisor {divisors.hex()}, expected fl32(1 / weight_scale_2) = {divisor.hex()}"
    codes, scales = codes[first:last], scales[first:last]
    if not torch.equal(codes[:n], weight):
        return "code bytes differ"
    if not torch.equal(scales[:n], u8(scale)):
        return "E4M3FN scale words differ"
    if head and (bool(codes[n:].any()) or bool(scales[n:].any())):
        return f"padding rows {n}-{rows - 1} are not code 0 and scale 0"
    return None


def check_rows(store: Store, name: str, ckpt: Checkpoint, prefix: str) -> str | None:
    obj, first, last = store.rows(name)
    if (obj.format, obj.layout) != (NVFP4_ROW, NVFP4_ROW_LAYOUT):
        return f"format {obj.format}/{obj.layout}, expected {NVFP4_ROW}/{NVFP4_ROW_LAYOUT}"
    weight, scale = ckpt.get(prefix + ".weight"), ckpt.get(prefix + ".weight_scale")
    n, k = weight.shape[0], 2 * weight.shape[1]
    if (first, last, obj.shape[1]) != (0, n, k) or obj.shape[0] != n:
        return f"rows [{first},{last}) of {tuple(obj.shape)}, checkpoint [{n}, {k}]"
    stored = store.raw(obj).reshape(n, k // 2 + k // 16)
    if not torch.equal(stored[:, : k // 2], weight):
        return "code bytes differ"
    return None if torch.equal(stored[:, k // 2 :], u8(scale)) else "E4M3FN scale words differ"


def check_global(store: Store, name: str, reference: torch.Tensor) -> str | None:
    obj, begin, end = store.part(name)
    if obj.format != "fp32" or end - begin != 1 or reference.dtype != torch.float32 or reference.numel() != 1:
        return f"{obj.format} with {end - begin} elements, checkpoint {reference.dtype}{tuple(reference.shape)}"
    stored = store.artifact.read_range(obj.offset + 4 * begin, 4)
    return None if stored == u8(reference).numpy().tobytes() else "G differs from weight_scale_2"


def check_uses(store, names, checkpoints) -> tuple[list[tuple[str, str]], dict[str, int]]:
    failures, counts = [], {"AllowA4": 0, "A16Only": 0}
    uses = {}
    for use in store.directory.uses:
        uses[(use["parameter"], use["input"])] = use
    expected = {(name, item) for name, (_, _, _, inputs) in names.items() for item in inputs}
    for parameter, item in sorted(expected - uses.keys()):
        failures.append((parameter, f"Use @ {item} missing"))
    for parameter, item in sorted(uses.keys() - expected):
        failures.append((parameter, f"Use @ {item} unknown to the contract"))
    for (parameter, item), use in sorted(uses.items()):
        if (parameter, item) not in expected:
            continue
        policy, auxiliaries = use.get("activation_policy"), use.get("auxiliaries") or {}
        a4 = parameter.startswith("text/") and item.endswith(A4_INPUTS)
        counts[policy] = counts.get(policy, 0) + 1
        if policy != ("AllowA4" if a4 else "A16Only"):
            failures.append((parameter, f"Use @ {item}: {policy}, expected {'AllowA4' if a4 else 'A16Only'}"))
            continue
        if not a4:
            if auxiliaries:
                failures.append((parameter, f"Use @ {item}: unexpected auxiliaries {sorted(auxiliaries)}"))
            continue
        if set(auxiliaries) != {"activation_input_divisor"}:
            failures.append((parameter, f"Use @ {item}: auxiliaries {sorted(auxiliaries)}"))
            continue
        _, source, prefix, _ = names[parameter]
        try:
            want = reciprocal_word(checkpoints[source].get(prefix + ".input_scale"))
            got = store.scalar_word(auxiliaries["activation_input_divisor"])
        except Exception as exc:  # noqa: BLE001 - every failure is reported by name
            failures.append((parameter, f"Use @ {item}: {type(exc).__name__}: {exc}"))
            continue
        if got != want:
            failures.append((parameter, f"Use @ {item}: activation divisor {got.hex()}, expected {want.hex()}"))
    return failures, counts


def check_components(store: Store, text_source: dict, draft: dict | None, directory: Path) -> list[tuple[str, str]]:
    failures = []
    components = store.directory.components
    if set(components) != ({"text", "dflash2"} if draft is not None else {"text"}):
        failures.append(("components", f"{sorted(components)}; pass --draft for an artifact with dflash2"))
    want = {"architectures": [TEXT_ARCHITECTURE], **text_source}
    if components.get("text", {}).get("config") != want:
        failures.append(("text", "config differs from the checkpoint's text_config with the Text architecture"))
    if draft is not None and "dflash2" in components:
        record = components["dflash2"]
        if record.get("config") != draft or record.get("target") != "text":
            failures.append(("dflash2", "config differs from the drafter's config.json (or target is not text)"))
    resources = components.get("text", {}).get("resources", {})
    if set(resources) != set(RESOURCES):
        failures.append(("text", f"resources {sorted(resources)}, expected {sorted(RESOURCES)}"))
    for role in sorted(set(resources) & set(RESOURCES)):
        if store.artifact.read_object(resources[role]) != (directory / role).read_bytes():
            failures.append(("text", f"resource {role} differs from the checkpoint's file"))
    return failures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--draft", type=Path, help="the DFlash2 drafter's checkpoint (artifact with dflash2)")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--json", type=Path, help="also write the report here")
    args = parser.parse_args(argv)
    config = json.loads((args.checkpoint / "config.json").read_text())
    text = config["text_config"]
    draft = json.loads((args.draft / "config.json").read_text()) if args.draft else None
    store = Store(args.artifact)
    names = mapping(text, draft)
    checkpoints = {"text": Checkpoint(args.checkpoint)}
    if args.draft:
        checkpoints["draft"] = Checkpoint(args.draft)
    failures = check_components(store, text, draft, args.checkpoint)
    bound = {name for name in store.bindings if name.startswith(("text/", "dflash2/"))}
    for missing in sorted(set(names) - bound):
        failures.append((missing, "not bound in the artifact"))
    for extra in sorted(bound - set(names)):
        failures.append((extra, "bound in the artifact, unknown to the checkpoint mapping"))
    checked, kinds = 0, {}
    for name, (kind, source, tensor, _) in names.items():
        if name not in bound:
            continue
        ckpt = checkpoints[source]
        try:
            if kind == "words":
                error = check_words(store, name, ckpt.get(tensor))
            elif kind == "global":
                error = check_global(store, name, ckpt.get(tensor))
            elif kind == "rows":
                error = check_rows(store, name, ckpt, tensor)
            else:
                error = check_nvfp4(store, name, ckpt, tensor, head=kind == "head")
        except Exception as exc:  # noqa: BLE001 - every failure is reported by name
            error = f"{type(exc).__name__}: {exc}"
        checked += 1
        kinds[kind] = kinds.get(kind, 0) + 1
        if error:
            failures.append((name, error))
    use_failures, policies = check_uses(store, names, checkpoints)
    failures += use_failures
    parents = [obj for obj in store.artifact.objects if getattr(obj, "format", None) == NVFP4]
    for obj in parents:
        if obj.divisors != 1:
            failures.append((obj.id, f"NVFP4 parent stores {obj.divisors} weight divisors, expected one"))
    for source, ckpt in checkpoints.items():
        read = (LM, "lm_head.") if source == "text" else ("",)
        for name in sorted(n for n in ckpt.files if n.startswith(read) and n not in ckpt.used):
            failures.append((name, "checkpoint tensor not read by any logical parameter"))
    head = store.rows("text/output_head") if "text/output_head" in bound else None
    report = {
        "artifact": str(args.artifact),
        "checkpoint": str(args.checkpoint),
        "draft": str(args.draft) if args.draft else None,
        "checked": checked,
        "kinds": kinds,
        "nvfp4_parents": len(parents),
        "nvfp4_parents_one_divisor": sum(obj.divisors == 1 for obj in parents),
        "uses": policies,
        "head_rows": None if head is None else head[2] - head[1],
        "head_padding_rows": None if head is None else head[2] - head[1] - text["vocab_size"],
        "failures": len(failures),
        "first_failures": [f"{name}: {error}" for name, error in failures[:50]],
    }
    for name, error in failures[:200]:
        print(f"FAIL {name}: {error}")
    print(json.dumps(report, sort_keys=True))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
