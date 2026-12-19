"""A tiny random Muse Glimmer checkpoint in the ModelOpt serving layout, and its DFlash2 drafter.

Same tensor names, dtypes, shapes per role and encodings as the NVFP4 serving package and its
``-assistant`` drafter: NVFP4 attention projections (``q``, ``k``, ``v``, ``o`` and the attention
gate), FFN projections with a static ``input_scale``, embedding and output head; BF16 norms; a
Vision tensor the converter ignores; the drafter's NVFP4 projections and feature projection without
``input_scale`` and its BF16 norms, convolutions and candidate selector. ``weight_scale_2`` has shape
[1] in the attention, the embedding and the head and shape [] in the FFN and the drafter, as stored.
Every NVFP4 parent of the recipe has N % 128 == 0 and K % 64 == 0; the vocabulary pads the head by
192 rows. Each parent's members are quantised against one divisor, and gate and up share one
``input_scale``. ``defect`` writes one of ``DEFECTS``, which the converter must refuse.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct

import torch
from safetensors.torch import save_file

from tools.convert.quantization.nvfp4 import quantize_nvfp4, weight_divisor

H, F, VOCAB = 128, 128, 320
HEADS, KV_HEADS, HEAD_DIM = 2, 1, 64
LAYER_TYPES = ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
DRAFT_LAYERS, DRAFT_HEADS, DRAFT_KV_HEADS, DRAFT_HEAD_DIM = 2, 2, 1, 64
TARGET_LAYER_IDS = [0, 1, 3]
SELECTOR_RANK, CONV_TAPS, CONV_GROUP = 16, 2, 16
HEAD_ROWS = 512
LM = "model.language_model."
EOS = 256  # <|endoftext|>, the first added token of the tokenizer below

# defect -> the checkpoint tensor the refusal names
DEFECTS = {
    "attention_divisor": LM + "layers.1.self_attn.k_proj",
    "ffn_divisor": LM + "layers.2.mlp.up_proj",
    "draft_divisor": "layers.1.self_attn.v_proj",
    "activation_divisor": LM + "layers.0.mlp.up_proj",
    "nan_scale": LM + "layers.3.self_attn.gate_proj.weight_scale",
    "nan_embedding_scale": LM + "embed_tokens",
    "attention_input_scale": LM + "layers.0.self_attn.q_proj.input_scale",
    "missing_input_scale": LM + "layers.1.mlp.down_proj.input_scale",
}
DRAFT_DEFECTS = ("draft_divisor",)


def config() -> dict:
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "dtype": "bfloat16",
        "image_token_id": 300,
        "text_config": {
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": EOS,
            "eos_token_id": EOS,
            "final_logit_softcapping": 20.0,
            "head_dim": HEAD_DIM,
            "hidden_activation": "silu",
            "hidden_size": H,
            "intermediate_size": F,
            "layer_rope_theta": [0 if kind == "full_attention" else 500000.0 for kind in LAYER_TYPES],
            "layer_types": list(LAYER_TYPES),
            "max_position_embeddings": 4096,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": HEADS,
            "num_hidden_layers": len(LAYER_TYPES),
            "num_key_value_heads": KV_HEADS,
            "output_multiplier": 0.5,
            "pad_token_id": EOS,
            "post_norm_eps": 1e-08,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 64,
            "tie_word_embeddings": False,
            "vocab_size": VOCAB,
        },
        "vision_config": {"hidden_size": 64, "model_type": "muse_glimmer_vision"},
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"},
    }


def draft_config() -> dict:
    return {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": H,
        "intermediate_size": F,
        "num_hidden_layers": DRAFT_LAYERS,
        "num_attention_heads": DRAFT_HEADS,
        "num_key_value_heads": DRAFT_KV_HEADS,
        "head_dim": DRAFT_HEAD_DIM,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
        "vocab_size": VOCAB,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": False,
        "is_causal": False,
        "num_target_layers": len(LAYER_TYPES),
        "dflash_config": {
            "block_size": 16,
            "mask_token_id": 300,
            "target_layer_ids": list(TARGET_LAYER_IDS),
            "conv_kernel_size": CONV_TAPS,
            "conv_group_size": CONV_GROUP,
            "selector_rank": SELECTOR_RANK,
            "selector_top_k": 16,
        },
        "sliding_window": 64,
        "layer_types": ["sliding_attention"] * DRAFT_LAYERS,
        "quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16},
    }


def _nvfp4_parent(tensors, members, g, *, scale_shape, input_scale=False):
    """``members`` = [(prefix, shape)] quantised against one divisor; one ``input_scale`` if asked."""
    values = [torch.randn(shape, generator=g) for _, shape in members]
    divisor = weight_divisor(max(float(v.abs().max()) for v in values), (6.0,))
    activation = float(torch.rand((), generator=g)) * 0.09 + 0.01
    for (prefix, _), value in zip(members, values):
        words = quantize_nvfp4(value, divisor)
        tensors[prefix + ".weight"] = words.codes
        tensors[prefix + ".weight_scale"] = words.scales.view(torch.float8_e4m3fn)
        # ModelOpt stores multipliers: the v3 divisor is the FP32 reciprocal of weight_scale_2.
        tensors[prefix + ".weight_scale_2"] = torch.full(scale_shape, 1.0 / divisor, dtype=torch.float32)
        if input_scale:
            tensors[prefix + ".input_scale"] = torch.tensor(activation, dtype=torch.float32)


def _save(path: Path, shards: dict[str, dict[str, torch.Tensor]]) -> None:
    weight_map = {}
    for name, shard in shards.items():
        save_file({k: v.contiguous() for k, v in shard.items()}, str(path / name))
        weight_map.update({k: name for k in shard})
    (path / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))


def _apply(tensors: dict, defect: str | None, draft: bool) -> None:
    if defect is None or (defect in DRAFT_DEFECTS) != draft:
        return
    target = DEFECTS[defect]
    if defect.endswith("_divisor"):
        field = ".input_scale" if defect == "activation_divisor" else ".weight_scale_2"
        tensors[target + field] = tensors[target + field] * 2
    elif defect == "nan_scale":
        tensors[target].view(torch.uint8)[3, 1] = 0x7F
    elif defect == "nan_embedding_scale":
        tensors[target + ".weight_scale"].view(torch.uint8)[5, 2] = 0x7F
    elif defect == "attention_input_scale":
        tensors[target] = torch.tensor(0.05, dtype=torch.float32)
    elif defect == "missing_input_scale":
        del tensors[target]


def write_checkpoint(path: Path, *, seed: int = 0, defect: str | None = None) -> dict[str, torch.Tensor]:
    """Write config, two safetensors shards with an index and the tokenizer files; return the tensors."""
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}

    def bf16(name, shape, std=0.05):
        tensors[name] = (torch.randn(shape, generator=g) * std).to(torch.bfloat16)

    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    _nvfp4_parent(tensors, [(LM + "embed_tokens", (VOCAB, H))], g, scale_shape=(1,))
    for layer in range(len(LAYER_TYPES)):
        sp = f"{LM}layers.{layer}."
        for norm in ("input", "post_attention", "pre_feedforward", "post_feedforward"):
            bf16(sp + norm + "_layernorm.weight", (H,), 0.5)
        a = sp + "self_attn."
        attention = [
            (a + "q_proj", (q, H)),
            (a + "k_proj", (kv, H)),
            (a + "v_proj", (kv, H)),
            (a + "gate_proj", (q, H)),
        ]
        _nvfp4_parent(tensors, attention, g, scale_shape=(1,))
        _nvfp4_parent(tensors, [(a + "o_proj", (H, q))], g, scale_shape=(1,))
        m = sp + "mlp."
        _nvfp4_parent(
            tensors, [(m + "gate_proj", (F, H)), (m + "up_proj", (F, H))], g, scale_shape=(), input_scale=True
        )
        _nvfp4_parent(tensors, [(m + "down_proj", (H, F))], g, scale_shape=(), input_scale=True)
    bf16(LM + "norm.weight", (H,), 0.5)
    _nvfp4_parent(tensors, [("lm_head", (VOCAB, H))], g, scale_shape=(1,))
    bf16("model.vision_projection.weight", (H, 64))
    _apply(tensors, defect, draft=False)

    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config(), indent=1))
    second = {k for k in tensors if k.startswith(("lm_head.", "model.vision_", LM + "norm."))}
    _save(
        path,
        {
            "model-00001-of-00002.safetensors": {k: v for k, v in tensors.items() if k not in second},
            "model-00002-of-00002.safetensors": {k: tensors[k] for k in second},
        },
    )
    write_tokenizer(path)
    return tensors


def write_draft(path: Path, *, seed: int = 1, defect: str | None = None) -> dict[str, torch.Tensor]:
    """Write the drafter's config.json and one safetensors file with its index; return the tensors."""
    g = torch.Generator().manual_seed(seed)
    tensors: dict[str, torch.Tensor] = {}

    def bf16(name, shape, std=0.05):
        tensors[name] = (torch.randn(shape, generator=g) * std).to(torch.bfloat16)

    q, kv = DRAFT_HEADS * DRAFT_HEAD_DIM, DRAFT_KV_HEADS * DRAFT_HEAD_DIM
    coefficients = 2 * CONV_TAPS * (H // CONV_GROUP)
    _nvfp4_parent(tensors, [("fc", (H, len(TARGET_LAYER_IDS) * H))], g, scale_shape=())
    bf16("hidden_norm.weight", (H,), 0.5)
    bf16("norm.weight", (H,), 0.5)
    for layer in range(DRAFT_LAYERS):
        sp = f"layers.{layer}."
        a = sp + "self_attn."
        bf16(sp + "input_layernorm.weight", (H,), 0.5)
        bf16(sp + "post_attention_layernorm.weight", (H,), 0.5)
        _nvfp4_parent(tensors, [(a + "q_proj", (q, H))], g, scale_shape=())
        _nvfp4_parent(tensors, [(a + "k_proj", (kv, H)), (a + "v_proj", (kv, H))], g, scale_shape=())
        bf16(a + "q_norm.weight", (DRAFT_HEAD_DIM,), 0.5)
        bf16(a + "k_norm.weight", (DRAFT_HEAD_DIM,), 0.5)
        _nvfp4_parent(tensors, [(a + "o_proj", (H, q))], g, scale_shape=())
        m = sp + "mlp."
        _nvfp4_parent(tensors, [(m + "gate_proj", (F, H)), (m + "up_proj", (F, H))], g, scale_shape=())
        _nvfp4_parent(tensors, [(m + "down_proj", (H, F))], g, scale_shape=())
        for branch in ("attention_conv", "mlp_conv"):
            bf16(sp + branch + ".base_kernel", (2, CONV_TAPS, H), 0.3)
            bf16(sp + branch + ".kernel_projection.weight", (coefficients, H))
    bf16("candidate_selector.hidden_projection.weight", (SELECTOR_RANK, H))
    bf16("candidate_selector.predecessor_codebook", (VOCAB, SELECTOR_RANK))
    bf16("candidate_selector.successor_codebook", (VOCAB, SELECTOR_RANK))
    _apply(tensors, defect, draft=True)

    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(draft_config(), indent=1))
    _save(path, {"model.safetensors": tensors})
    return tensors


_SPECIALS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)


def write_tokenizer(path: Path) -> None:
    """A byte-level BPE vocabulary of 256 byte tokens plus 9 specials (265 public IDs)."""
    vocab, extra = {}, 256
    for byte in range(256):
        visible = 33 <= byte <= 126 or 161 <= byte <= 172 or byte >= 174
        code = byte if visible else extra
        extra += 0 if visible else 1
        vocab[chr(code)] = byte

    def added(index, content):
        return {
            "id": index,
            "content": content,
            "special": True,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
        }

    tokens = [added(256 + i, content) for i, content in enumerate(_SPECIALS)]
    (path / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": tokens[:8]})
    )
    (path / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": {str(t["id"]): t for t in tokens}}))
    (path / "generation_config.json").write_text(json.dumps({"eos_token_id": [EOS, 258]}))
    (path / "chat_template.jinja").write_text("{{ messages }}")


def divisor_word(multiplier: torch.Tensor) -> bytes:
    """The v3 divisor word of a ModelOpt FP32 multiplier: 1 / multiplier rounded once to FP32."""
    return struct.pack("<f", 1.0 / float(multiplier.reshape(())))
