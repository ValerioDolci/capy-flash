"""A small Muse Glimmer checkpoint holding only the image tower, under the checkpoint's own names."""

from __future__ import annotations

import json
from pathlib import Path

from tests.convert.inkling2_vision_fixture import words, write_safetensors

H, F, LAYERS, PATCH, GRID, PROJECTION, TEXT = 8, 24, 2, 2, 3, 16, 12
VISION = {
    "model_type": "muse_glimmer_vision",
    "hidden_size": H,
    "intermediate_size": F,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": 2,
    "patch_size": PATCH,
    "patch_temporal": 2,
    "merge_size": 2,
    "pos_emb_height": GRID,
    "pos_emb_width": GRID,
    "use_ij_pos_encoding": True,
    "layer_types": ["window_attention", "full_attention"],
}
OUTPUT = {
    "out_hidden_size": 4 * H,
    "projector_hidden_size": PROJECTION,
    "projector_hidden_act": "gelu",
    "image_token_id": 9,
}
CONFIG = {
    "architectures": ["MuseGlimmerForConditionalGeneration"],
    "text_config": {"model_type": "muse_glimmer_text", "hidden_size": TEXT},
    "vision_config": VISION,
    **OUTPUT,
}
# The component's config: vision_config, the output members and the Text hidden size.
COMPONENT = VISION | OUTPUT | {"text_hidden_size": TEXT}
PROCESSOR = b'{"image_processor": {"max_image_tokens": 16}, "processor_class": "MuseGlimmerProcessor"}'
FILE = "model-00002-of-00002.safetensors"


def tower() -> dict[str, tuple[str, tuple[int, ...]]]:
    """Logical name -> (checkpoint name, shape), written from the checkpoint's own names."""
    t, out = "model.vision_tower.", {}
    out["vision/patch_embedding"] = (t + "patch_embedder.patch_embedding.weight", (H, 2 * 3 * PATCH * PATCH))
    out["vision/position_embedding"] = (t + "patch_embedder.position_embedding_table.weight", (GRID * GRID, H))
    for role, field in (("pre_norm", "ln_pre"), ("post_norm", "ln_post")):
        out[f"vision/{role}_weight"] = (t + field + ".weight", (H,))
        out[f"vision/{role}_bias"] = (t + field + ".bias", (H,))
    for i in range(LAYERS):
        p, s = f"vision/layers/{i}/", f"{t}layers.{i}."
        for norm in ("norm1", "norm2"):
            out[p + norm + "_weight"] = (s + norm + ".weight", (H,))
            out[p + norm + "_bias"] = (s + norm + ".bias", (H,))
        for role, field, shape in (
            ("attention/query", "attn.q_proj", (H, H)),
            ("attention/key", "attn.k_proj", (H, H)),
            ("attention/value", "attn.v_proj", (H, H)),
            ("attention/output", "attn.proj", (H, H)),
            ("mlp/fc1", "mlp.fc1", (F, H)),
            ("mlp/fc2", "mlp.fc2", (H, F)),
        ):
            out[p + role] = (s + field + ".weight", shape)
            out[p + role + "_bias"] = (s + field + ".bias", shape[:1])
    out["vision/adapter/fc1"] = ("model.vision_adapter.fc1.weight", (PROJECTION, 4 * H))
    out["vision/adapter/fc2"] = ("model.vision_adapter.fc2.weight", (PROJECTION, PROJECTION))
    out["vision/projection"] = ("model.vision_projection.weight", (TEXT, PROJECTION))
    return out


def write_checkpoint(path: Path):
    """The tower beside one text tensor, its index, config.json and processor_config.json."""
    tensors = {source: words(source, shape) for source, shape in tower().values()}
    tensors["model.language_model.norm.weight"] = words("model.language_model.norm.weight", (TEXT,))
    write_safetensors(path / FILE, sorted(tensors), tensors)
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {name: FILE for name in tensors}})
    )
    (path / "config.json").write_text(json.dumps(CONFIG))
    (path / "processor_config.json").write_bytes(PROCESSOR)
    return tensors
