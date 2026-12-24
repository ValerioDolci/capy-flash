"""A small Inkling 2 checkpoint holding only the vision tower, under the checkpoint's own names."""

from __future__ import annotations

import json
import math
import struct

import torch

H, LAYERS, PATCH, MERGE, GRID, PROJECTION, TEXT = 8, 2, 2, 2, 3, 16, 12
F = 4 * H
VISION = {
    "model_type": "inkling2_vision",
    "text_hidden_size": TEXT,
    "temporal_patch_size": 2,
    "native_patch_size": PATCH,
    "adapter_merge_size": MERGE,
    "projection_hidden_dim": PROJECTION,
    "projector_bias": False,
    "hidden_size": H,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 2,
    "mlp_ratio": 4.0,
    "posemb_grid_size": GRID,
    "layer_norm_eps": 1e-05,
}
CONFIG = {
    "architectures": ["Inkling2LoopForConditionalGeneration"],
    "text_config": {"model_type": "inkling2_loop_text", "hidden_size": TEXT},
    "vision_config": VISION,
}
PROCESSOR = b'{"image_processor": {"size": {"height": 4, "width": 4}}, "image_token": "<|image|>"}'


def tower() -> dict[str, tuple[str, tuple[int, ...]]]:
    """Logical name -> (checkpoint name, shape), written from the checkpoint's own names."""
    e, out = "model.visual.backbone.", {}
    out["vision/patch_embedding"] = (e + "embeddings.patch_embedding.weight", (H, 3 * PATCH * PATCH))
    out["vision/position_embedding"] = (e + "embeddings.position_embedding", (GRID * GRID, H))
    out["vision/class_embedding"] = (e + "embeddings.class_embedding", (H,))
    out["vision/cls_position_embedding"] = (e + "embeddings.cls_position_embedding", (H,))
    out["vision/pre_norm_weight"] = (e + "ln_pre.weight", (H,))
    out["vision/pre_norm_bias"] = (e + "ln_pre.bias", (H,))
    for i in range(LAYERS):
        p, s = f"vision/layers/{i}/", f"{e}layers.{i}."
        for role, field in (("norm1", "ln_1"), ("norm2", "ln_2")):
            out[p + role + "_weight"] = (s + field + ".weight", (H,))
            out[p + role + "_bias"] = (s + field + ".bias", (H,))
        for role, field in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj"), ("output", "out_proj")):
            out[p + "attention/" + role] = (s + "self_attn." + field + ".weight", (H, H))
            out[p + "attention/" + role + "_bias"] = (s + "self_attn." + field + ".bias", (H,))
        out[p + "layer_scale1"] = (s + "ls_1.gamma", (H,))
        out[p + "layer_scale2"] = (s + "ls_2.gamma", (H,))
        out[p + "mlp/fc1"] = (s + "mlp.c_fc.weight", (F, H))
        out[p + "mlp/fc1_bias"] = (s + "mlp.c_fc.bias", (F,))
        out[p + "mlp/fc2"] = (s + "mlp.c_proj.weight", (H, F))
        out[p + "mlp/fc2_bias"] = (s + "mlp.c_proj.bias", (H,))
    out["vision/merger/fc1"] = ("model.visual.proj_in.weight", (PROJECTION, MERGE * MERGE * H))
    out["vision/merger/fc2"] = ("model.visual.proj_out.weight", (TEXT, PROJECTION))
    return out


def words(name: str, shape) -> torch.Tensor:
    """Distinct BF16 words for every tensor, so that a mix-up cannot pass."""
    seed = sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 9973
    values = (torch.arange(math.prod(shape), dtype=torch.float64) * 7 + seed) % 509 - 254
    return (values / 64).to(torch.bfloat16).reshape(shape).contiguous()


FILE = "model-00001-of-00001.safetensors"


def write_safetensors(path, order, tensors) -> None:
    """The tensors named by ``order``, in that order, as one safetensors file."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name in order:
        size = tensors[name].numel() * tensors[name].element_size()
        dtype_name = {torch.bfloat16: "BF16", torch.float32: "F32"}[tensors[name].dtype]
        header[name] = {
            "dtype": dtype_name,
            "shape": list(tensors[name].shape),
            "data_offsets": [offset, offset + size],
        }
        offset += size
    encoded = json.dumps(header).encode()
    with open(path, "wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)) + encoded)
        for name in order:
            stream.write(tensors[name].reshape(-1).view(torch.uint8).numpy().tobytes())


def write_checkpoint(path, *, extra=(), drop=(), dtype=None, inside=False):
    """The tower and one text tensor in a safetensors file written in name order (with ``inside`` the
    text tensor sits inside the tower's bytes), its index, config.json and processor_config.json."""
    tensors = {source: words(source, shape) for source, shape in tower().values() if source not in drop}
    for name in extra:
        tensors[name] = words(name, (PROJECTION,))
    if dtype is not None:
        first = min(name for name in tensors if name.startswith("model.visual."))
        tensors[first] = tensors[first].to(dtype)
    order = sorted(tensors)
    order.insert(len(order) // 2 if inside else 0, "model.llm.embed.weight")
    tensors["model.llm.embed.weight"] = words("embed", (4, TEXT))
    write_safetensors(path / FILE, order, tensors)
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: FILE for name in order}}))
    (path / "config.json").write_text(json.dumps(CONFIG))
    (path / "processor_config.json").write_bytes(PROCESSOR)
    return tensors


def raw(tensor: torch.Tensor) -> bytes:
    return tensor.reshape(-1).view(torch.uint16).numpy().tobytes()
