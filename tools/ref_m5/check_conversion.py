"""Compare a Mistral 5 artifact with its native checkpoint, bit for bit (CPU).

    python -I tools/ref_m5/check_conversion.py --checkpoint DIR --artifact X.ninfer [--experts all|0,7,511]
        [--fork FORK/vllm/models/mistral/mistral_large5/nvidia/model.py]

Run from any directory with the repository root as the first argument's parent (the script adds it to
``sys.path``). Every logical parameter of the artifact is decoded from its stored words and compared
with the checkpoint tensors it comes from; the mapping below is written from the artifact contract and
does not use the converter:

- BF16 words identical; FP32 parameters equal to the checkpoint value (an F32 word, or a BF16 word
  widened exactly);
- MXFP8 parameters (BF16 weights with a ``qscale_weight``): codes and UE8M0 exponents equal, byte
  for byte, to the reference's load-time quantization ``quantize_weight_to_mxfp8`` (taken from the
  fork's ``mistral_large5/nvidia/model.py`` with ``--fork``, else the same formula written here);
- MXFP4 experts: code bytes and UE8M0 words identical to ``experts.<e>.w{1,2}.weight`` and
  ``weight_scale`` (``--experts`` samples the experts of every layer; default all);
- the stacked convolution ``gdp/conv`` ``[4, C]``: the transpose of the rows of
  ``q_conv1d | k_conv1d | v_conv1d``.

Every checkpoint tensor the text (and, if present, mtp) component reads must be bound exactly once.
Exit status 0 only if everything matches; the report lists each mismatch by logical name.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.artifact.reader import Artifact  # noqa: E402

E4M3 = "mxfp8_e4m3fn_g32_ue8m0"
MXFP4 = "mxfp4_e2m1_g32_ue8m0"


def align(value: int, alignment: int = 256) -> int:
    return (value + alignment - 1) // alignment * alignment


class Checkpoint:
    def __init__(self, directory: Path):
        index = directory / "consolidated.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            self.files = {name: directory / file for name, file in weight_map.items()}
        else:
            path = directory / "consolidated.safetensors"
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


def blocks(params: dict) -> list[tuple[str, str | None, int, int]]:
    """(mixer, ffn, mixer sublayer, FFN sublayer) per block, from hybrid_layer_pattern."""
    out = []
    for n, kind in enumerate(params["hybrid_layer_pattern"]):
        if kind in "M*":
            out.append(("attention" if kind == "*" else "gdp", None, n, n))
        else:
            mixer, _, m, _ = out[-1]
            out[-1] = (mixer, "moe" if kind == "E" else "dense", m, n if kind == "-" else m)
    return out


def mapping(params: dict, mtp: bool) -> dict[str, tuple]:
    """Logical name -> (kind, checkpoint name or names)."""
    out: dict[str, tuple] = {
        "text/token_embedding": ("words", "tok_embeddings.weight"),
        "text/output_head": ("words", "output.weight"),
        "text/final_norm": ("words", "norm.weight"),
        "text/readout": ("words", "wide_residual_readout.read_logit"),
    }
    experts = params["moe"]["num_experts"]

    def connection(p, sp):
        out[p + "read"] = ("words", sp + "reader.read_logit")
        out[p + "write"] = ("words", sp + "writer.write_logit")
        out[p + "retain"] = ("words", sp + "writer.discount.retention_logit")

    def attention(p, sp):
        a, i = sp + "attention.", sp + "attention.indexer."
        for role, field in (("query", "wq"), ("key", "wk"), ("value", "wv"), ("output", "wo")):
            out[p + "attention/" + role] = ("grid", a + field)
        out[p + "indexer/query"] = ("grid", i + "wq_b")
        out[p + "indexer/key"] = ("words", i + "wk.weight")
        out[p + "indexer/head_weights"] = ("words", i + "weights_proj.weight")
        for role in ("weight", "bias"):
            out[p + "indexer/query_norm/" + role] = ("words", i + "q_input_norm." + role)
            out[p + "indexer/key_norm/" + role] = ("words", i + "k_norm." + role)

    def moe(p, sp, shortcut_read):
        o = p + "moe/"
        if shortcut_read:
            out[o + "shortcut_read"] = ("words", sp + "shortcut_moe_reader.read_logit")
        out[o + "shortcut_norm"] = ("words", sp + "shortcut_moe_pre_norm.weight")
        out[o + "router"] = ("words", sp + "gate.weight")
        out[o + "router_bias"] = ("words", sp + "router_biases")
        out[o + "down"] = ("words", sp + "routed_expert_down_proj.weight")
        out[o + "latent_norm"] = ("words", sp + "routed_expert_norm.weight")
        out[o + "up"] = ("words", sp + "routed_expert_up_proj.weight")
        out[o + "shared/up"] = ("grid", sp + "shared_experts.w1")
        out[o + "shared/down"] = ("grid", sp + "shared_experts.w2")
        for e in range(experts):
            out[o + f"experts/{e}/up"] = ("mxfp4", sp + f"experts.{e}.w1")
            out[o + f"experts/{e}/down"] = ("mxfp4", sp + f"experts.{e}.w2")

    for b, (mixer, ffn, m, f) in enumerate(blocks(params)):
        p, sm, sf = f"text/layers/{b}/", f"layers.{m}.", f"layers.{f}."
        connection(p + "attn_conn/", sm + "attention_connection.")
        out[p + "attn_norm"] = ("words", sm + "attention_norm.weight")
        if mixer == "gdp":
            g, a = p + "gdp/", sm + "attention."
            for role, field in (
                ("query", "wq"),
                ("key", "wk"),
                ("value", "wv"),
                ("gate", "wo_gate"),
                ("decay", "w_decay"),
                ("beta", "w_beta"),
            ):
                out[g + role] = ("words", a + field + ".weight")
            out[g + "conv"] = ("conv", tuple(a + f"{x}_conv1d.weight" for x in "qkv"))
            out[g + "A_log"] = ("words", a + "decay.A_log")
            out[g + "dt_bias"] = ("words", a + "decay.dt_bias")
            out[g + "output_norm"] = ("words", a + "o_norm.weight")
            out[g + "output"] = ("words", a + "wo.weight")
        else:
            attention(p, sm)
        if ffn is None:
            continue
        connection(p + "ffn_conn/", sf + "ffn_connection.")
        out[p + "ffn_norm"] = ("words", sf + "ffn_norm.weight")
        if ffn == "moe":
            moe(p, sm, True)
        else:
            out[p + "ffn/up"] = ("grid", sf + "ffn.ffn.w1")
            out[p + "ffn/down"] = ("grid", sf + "ffn.ffn.w2")
    if mtp:
        out["mtp/embedding_norm"] = ("words", "mtp_norm_e.weight")
        out["mtp/hidden_norm"] = ("words", "mtp_norm_h.weight")
        out["mtp/final_norm"] = ("words", "mtp_norm.weight")
        out["mtp/stem"] = ("grid", "mtp_linear")
        out["mtp/layers/0/attn_norm"] = ("words", "mtp_layers.0.attention_norm.weight")
        out["mtp/layers/0/ffn_norm"] = ("words", "mtp_layers.0.ffn_norm.weight")
        attention("mtp/layers/0/", "mtp_layers.0.")
        moe("mtp/layers/0/", "mtp_layers.0.", False)
    return out


class Store:
    """Logical parameters of the artifact: their parent object and element range."""

    def __init__(self, path: Path):
        self.artifact = Artifact(path)
        self.bindings = self.artifact.directory.bindings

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

    def bytes(self, obj, begin: int, length: int) -> torch.Tensor:
        raw = b"".join(self.artifact.iter_range(obj.offset + begin, length))
        return torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    def rows(self, name: str):
        """(format, parent shape, first row, last row) of a matrix parameter."""
        obj, begin, end = self.part(name)
        k = obj.shape[-1]
        if begin % k or end % k:
            raise ValueError(f"{name}: not whole rows of its parent")
        return obj, begin // k, end // k


def check_words(store: Store, name: str, reference: torch.Tensor) -> str | None:
    obj, begin, end = store.part(name)
    if end - begin != reference.numel():
        return f"{end - begin} elements, checkpoint {reference.numel()}"
    if obj.format == "bf16":
        if reference.dtype != torch.bfloat16:
            return f"bf16 artifact, checkpoint {reference.dtype}"
        stored = store.bytes(obj, 2 * begin, 2 * (end - begin)).view(torch.int16)
        return None if torch.equal(stored, reference.reshape(-1).view(torch.int16)) else "BF16 words differ"
    if obj.format == "fp32":
        stored = store.bytes(obj, 4 * begin, 4 * (end - begin)).view(torch.float32)
        widened = reference.reshape(-1).to(torch.float32)
        return None if torch.equal(stored.view(torch.int32), widened.view(torch.int32)) else "FP32 words differ"
    return f"unexpected format {obj.format}"


def local_quantizer(weight: torch.Tensor, scale: torch.Tensor):
    """The reference's quantize_weight_to_mxfp8, written out: f32(w) / scale, clamped, RNE to E4M3FN."""
    m, n = scale.shape
    bits = scale.float().contiguous().view(torch.int32)
    e8m0 = ((bits >> 23) & 0xFF).to(torch.uint8)
    scaled = (weight.view(m, weight.shape[0] // m, n, weight.shape[1] // n) / scale.view(m, 1, n, 1)).reshape_as(weight)
    limit = torch.finfo(torch.float8_e4m3fn)
    return scaled.clamp(limit.min, limit.max).to(torch.float8_e4m3fn), e8m0


def fork_quantizer(path: Path):
    """``quantize_weight_to_mxfp8`` (with ``mxfp8_scale_exponents``) compiled from the fork's own source."""
    tree = ast.parse(path.read_text(), str(path))
    names = ("mxfp8_scale_exponents", "quantize_weight_to_mxfp8")
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(body) != len(names):
        raise ValueError(f"{path}: {names} not found")

    class CpuPlatform:
        @staticmethod
        def is_cuda() -> bool:
            return False

    namespace = {"torch": torch, "MXFP8_VALUE_DTYPE": torch.float8_e4m3fn, "current_platform": CpuPlatform}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return namespace["quantize_weight_to_mxfp8"]


def check_grid(store: Store, name: str, weight: torch.Tensor, qscale: torch.Tensor, quantize) -> str | None:
    obj, first, last = store.rows(name)
    if obj.format != E4M3:
        return f"format {obj.format}, expected {E4M3}"
    n, k = obj.shape
    rows = last - first
    if (rows, k) != tuple(weight.shape):
        return f"rows {rows}x{k}, checkpoint {tuple(weight.shape)}"
    codes = store.bytes(obj, first * k, rows * k).reshape(rows, k)
    exponents = store.bytes(obj, align(n * k) + first * (k // 32), rows * (k // 32)).reshape(rows, k // 32)
    want_codes, want_exponents = quantize(weight, qscale)
    if not torch.equal(exponents, want_exponents.to(torch.uint8)):
        return "UE8M0 exponents differ from the reference quantization"
    return None if torch.equal(codes, want_codes.view(torch.uint8)) else "E4M3FN codes differ from the reference"


def check_mxfp4(store: Store, name: str, codes: torch.Tensor, scales: torch.Tensor) -> str | None:
    obj, first, last = store.rows(name)
    if obj.format != MXFP4:
        return f"format {obj.format}, expected {MXFP4}"
    n, k = obj.shape
    rows = last - first
    if (rows, k // 2) != tuple(codes.shape):
        return f"rows {rows}x{k}, checkpoint codes {tuple(codes.shape)}"
    stored = store.bytes(obj, first * (k // 2), rows * (k // 2)).reshape(rows, k // 2)
    words = store.bytes(obj, align(n * k // 2) + first * (k // 32), rows * (k // 32)).reshape(rows, k // 32)
    if not torch.equal(stored, codes):
        return "code bytes differ"
    return None if torch.equal(words, scales) else "scale words differ"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--experts", default="all", help="all, or comma-separated expert IDs checked per layer")
    parser.add_argument("--fork", type=Path, help="the fork's mistral_large5/nvidia/model.py (its quantizer)")
    args = parser.parse_args(argv)
    params = json.loads((args.checkpoint / "params.json").read_text())
    store = Store(args.artifact)
    components = store.artifact.directory.components
    mtp = "mtp" in components
    names = mapping(params, mtp)
    sampled = None if args.experts == "all" else {int(x) for x in args.experts.split(",")}
    expert = re.compile(r"/moe/experts/(\d+)/")
    quantize = fork_quantizer(args.fork) if args.fork else local_quantizer
    ckpt = Checkpoint(args.checkpoint)
    failures, checked, skipped = [], 0, 0
    bound = {name for name in store.bindings if name.startswith(("text/", "mtp/"))}
    for missing in sorted(set(names) - bound):
        failures.append((missing, "not bound in the artifact"))
    for extra in sorted(bound - set(names)):
        failures.append((extra, "bound in the artifact, unknown to the checkpoint mapping"))
    for name, (kind, source) in names.items():
        if name not in bound:
            continue
        found = expert.search(name)
        if found and sampled is not None and int(found.group(1)) not in sampled:
            skipped += 1
            continue
        try:
            if kind == "words":
                error = check_words(store, name, ckpt.get(source))
            elif kind == "conv":
                rows = [ckpt.get(part) for part in source]
                stacked = torch.cat([r.reshape(r.shape[0], -1) for r in rows]).t().contiguous()
                error = check_words(store, name, stacked)
            elif kind == "grid":
                error = check_grid(
                    store, name, ckpt.get(source + ".weight"), ckpt.get(source + ".qscale_weight"), quantize
                )
            else:
                error = check_mxfp4(store, name, ckpt.get(source + ".weight"), ckpt.get(source + ".weight_scale"))
        except Exception as exc:  # noqa: BLE001 - every failure is reported by name
            error = f"{type(exc).__name__}: {exc}"
        checked += 1
        if error:
            failures.append((name, error))
    if sampled is None:
        prefixes = ("layers.", "tok_embeddings", "output", "norm", "wide_residual") + (("mtp",) if mtp else ())
        unread = sorted(name for name in ckpt.files if name.startswith(prefixes) and name not in ckpt.used)
        for name in unread:
            failures.append((name, "checkpoint tensor not read by any logical parameter"))
    for name, error in failures[:200]:
        print(f"FAIL {name}: {error}")
    print(
        json.dumps(
            {
                "checked": checked,
                "skipped_experts": skipped,
                "failures": len(failures),
                "mtp": mtp,
                "quantizer": str(args.fork) if args.fork else "local",
            },
            sort_keys=True,
        )
    )
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
