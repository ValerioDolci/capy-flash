# Copied from sybrix/qwen3.8-flash-next-ninfer @a2fd69bb, flash-next-reference/gen_synthetic.py
# Copyright sybrix, Apache License 2.0 (see the repository LICENSE / NOTICE). capy-flash adds the
# fp4_local variant and --ffn dense; the CSF reference encoder is from vLLM PR #60646 (Apache-2.0).
"""Write a small random Qwen3.8-Flash-Next checkpoint in an NVIDIA ModelOpt layout.

Real per-layer geometry (hidden 2560, 512 NVFP4 experts, GDN 16/48 heads, 24/2 attention heads,
4 hyper-connection streams, PLE at block 1) with only `--layers` Text blocks and a tiny n-gram
table, so the converter, NInfer and the layer-streaming reference can be compared end to end
without the 133 GB checkpoint. Tokenizer and template files are copied from a real snapshot.

--variant nvfp4 (default) follows Qwen3.8-Flash-Next-NVFP4: BF16 dense, NVFP4 routed experts, an
FP8 n-gram table, FP8_PB_WO MTP experts. --variant fp4_local follows Qwen3.8-Flash-Next-FP4-Local
(pass that snapshot as --source): MXFP8 dense Text matrices (E4M3FN weight + UE8M0 weight_scale
per 32 columns), NVFP4 routed experts with CSF-compressed scales, a row-scaled NVFP4 n-gram table
(80 code bytes + 10 E4M3FN scales per row, one FP32 weight_scale_2), W4A16 NVFP4 MTP experts,
F32 Text hyper-connection and PLE norms, BF16 elsewhere (embedding, head, router, MTP dense part).
--variant bf16 writes every tensor BF16, as a BF16 release and transformers' save_pretrained do: routed
and MTP experts per expert (experts.<e>.{gate,up,down}_proj.weight), the n-gram table in BF16 shards
without a multiplier, no quantization_config.

--ffn dense (capy-flash) writes a dense Qwen4 checkpoint instead: every
tensor BF16 (no quantization_config), a SwiGLU MLP (mlp.{gate,up,down}_proj, --intermediate) in every
Text block and in the MTP layer, no MoE field in the config.

Geometry options (dense, --variant nvfp4 and bf16; each one overrides a text_config field of the source
config, absent = the source's value): --hidden, --q-heads, --kv-heads, --linear-key-heads,
--linear-value-heads (GDN), --indexer-heads, --indexer-head-dim, --indexer-budget (QSA indexer; a
budget below the scored length makes the block selection matter), --hc-lowrank, --ple-embed-dim;
MoE only: --experts, --top-k, --moe-intermediate, --shared-intermediate.
--no-ple drops the n-gram embedding (empty ple_layer_ids), --output-gate sets output_gate_type.
Hidden 5120: --hidden 5120 --kv-heads 4 --intermediate 14336, the q4d-5120 preset of
tools/ref_q4/synthetic.sh. A changed hidden size also sets the vision tower's out_hidden_size.
--official qwen4 | qwen4_moe names the config after the transformers class instead of the source's
Qwen4Exp (Qwen4ForConditionalGeneration, model types qwen4/qwen4_text, without the PLE and n-gram
fields: needs --ffn dense --no-ple; Qwen4MoeForConditionalGeneration, qwen4_moe/qwen4_moe_text).
--config takes the whole config from a release's config.json instead (class names, Text geometry, layer types
with the QSA blocks as full_attention, dense or MoE FFN): only the first --layers blocks (they must reach an attention block), the n-gram base and
the quantization (BF16, or --variant for the experts) are the synthetic's; the tokenizer files still come
from --source. It excludes the geometry options but --indexer-budget, and --ffn, --no-ple, --output-gate,
--official.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15


def splitmix64(v):
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK64
    return (v ^ (v >> 31)) & MASK64


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def ple_constants(t, ple_index):
    vocab, order, per = t["vocab_size"], t["ngram_size"], t["heads_per_ngram"]
    bound = max(1, ((1 << 63) - 1) // vocab // 2)
    seed = t.get("seed", 1234) + 10007 * ple_index  # the FP4-Local config omits the default
    mult = [2 * (splitmix64((seed + GAMMA * (i + 1)) & MASK64) % bound) + 1 for i in range(order)]
    heads = (order - 1) * per
    prime, sizes, offsets, total = t["ngram_vocab_size_base"] - 1, [], [], 0
    for _ in range(ple_index * heads):
        prime += 1
        while not is_prime(prime):
            prime += 1
    for _ in range(heads):
        prime += 1
        while not is_prime(prime):
            prime += 1
        sizes.append(prime)
        offsets.append(total)
        total += prime
    div = t["make_ngram_vocab_size_divisible_by"]
    return mult, sizes, offsets, -(-total // div) * div


def bf16(shape, std, gen):
    return (torch.randn(shape, generator=gen) * std).to(torch.bfloat16)


def nvfp4(rows, cols, gen, rng):
    packed = torch.from_numpy(rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8))
    # E4M3 block scales near 1.0 (exponent 7): words 0x34..0x3C.
    scale = torch.from_numpy(rng.integers(0x34, 0x3C, size=(rows, cols // 16), dtype=np.uint8))
    return {
        "weight": packed,
        "weight_scale": scale.view(torch.float8_e4m3fn),
        "weight_scale_2": torch.tensor(0.02 / 3.0 * float(rng.uniform(0.5, 1.5)), dtype=torch.float32),
        "input_scale": torch.tensor(float(rng.uniform(0.01, 0.1)), dtype=torch.float32),
    }


def nvfp4_w4a16(rows, cols, gen, rng):
    """NVFP4 weights only (W4A16): no activation input_scale."""
    out = nvfp4(rows, cols, gen, rng)
    del out["input_scale"]
    return out


def bf16_expert(rows, cols, gen, rng):
    """A BF16 expert matrix of the scale of the NVFP4 ones."""
    return {"weight": bf16((rows, cols), 0.02, gen)}


def mxfp8(rows, cols, std, gen, rng):
    """E4M3FN codes of about N(0, 64^2) and UE8M0 scales near std / 64, one per 32 columns."""
    codes = (torch.randn(rows, cols, generator=gen) * 64).clamp(-448, 448).to(torch.float8_e4m3fn)
    exponent = 127 + round(math.log2(std / 64))
    scales = rng.integers(exponent - 1, exponent + 2, size=(rows, cols // 32), dtype=np.uint8)
    return {"weight": codes, "weight_scale": torch.from_numpy(scales)}


def csf_encode(scales):
    """CSF (byte-window4-fixed-stream-u24-exceptions/1) reference encoder, vLLM PR #60646 test.

    Row base = row minimum (at most 240), 4-bit codes base + code, outliers as sorted U32 words
    (scale byte << 24 | row * cols + col).
    """
    raw = scales.view(torch.uint8).to(torch.int64)
    rows, cols = raw.shape
    bases = raw.min(dim=1, keepdim=True).values.clamp(max=240)
    codes = raw - bases
    outlier = (codes < 0) | (codes > 15)
    codes = torch.where(outlier, 0, codes)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
    fixed = torch.cat((bases.to(torch.uint8).reshape(rows // 16, 16), packed.reshape(rows // 16, -1)), dim=1)
    positions = outlier.reshape(-1).nonzero().reshape(-1)
    words = (raw.reshape(-1)[positions] << 24) | positions
    return fixed, words.to(torch.int32).view(torch.uint32)


def nvfp4_csf(rows, cols, gen, rng):
    """NVFP4 with CSF scales: a few scales (3.0, word 0x44) leave the 16-word window."""
    out = nvfp4(rows, cols, gen, rng)
    scale = out.pop("weight_scale").view(torch.uint8).clone()
    flat = scale.view(-1)
    flat[torch.from_numpy(rng.choice(flat.numel(), size=8, replace=False))] = 0x44
    fixed, exceptions = csf_encode(scale)
    out["weight_scale.nvfp4_csf_fixed"] = fixed
    out["weight_scale.nvfp4_csf_exceptions"] = exceptions
    return out


def quantization_config(real, layers, mtp):
    """The real ModelOpt quantization_config restricted to the generated modules."""
    kept = {}
    for name, value in real["quantized_layers"].items():
        if name.startswith("model.language_model.layers."):
            if int(name.split(".")[3]) >= layers:
                continue
        elif not (mtp and name.startswith("mtp.")):
            continue
        kept[name] = value
    return {**real, "quantized_layers": kept}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--source", required=True, help="real snapshot for config and tokenizer files")
    p.add_argument("--out", required=True)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--ngram-base", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--lm-head-std", type=float, default=0.02)
    p.add_argument("--mtp", action="store_true", help="add the MTP head (FP8_PB_WO experts)")
    p.add_argument("--vision", action="store_true", help="add the (Qwen3.5-shaped) vision tower")
    p.add_argument("--variant", choices=("nvfp4", "fp4_local", "bf16"), default="nvfp4")
    p.add_argument("--ffn", choices=("moe", "dense"), default="moe", help="dense: BF16 dense Qwen4 checkpoint")
    p.add_argument("--intermediate", type=int, default=6912, help="dense FFN width (--ffn dense)")
    geometry = (
        ("--hidden", "hidden_size"),
        ("--q-heads", "num_attention_heads"),
        ("--kv-heads", "num_key_value_heads"),
        ("--linear-key-heads", "linear_num_key_heads"),
        ("--linear-value-heads", "linear_num_value_heads"),
        ("--indexer-heads", "indexer_n_heads"),
        ("--indexer-head-dim", "indexer_head_dim"),
        ("--indexer-budget", "indexer_budget"),
        ("--hc-lowrank", "hc_lowrank"),
        ("--ple-embed-dim", "ple_embed_dim"),
    )
    moe_geometry = (
        ("--experts", "num_experts"),
        ("--top-k", "num_experts_per_tok"),
        ("--moe-intermediate", "moe_intermediate_size"),
        ("--shared-intermediate", "shared_expert_intermediate_size"),
    )
    for flag, key in geometry + moe_geometry:
        p.add_argument(flag, type=int, dest=key, help=f"{key} (default: the source config's)")
    p.add_argument("--no-ple", action="store_true", help="no n-gram embedding (empty ple_layer_ids)")
    p.add_argument("--output-gate", choices=("sigmoid", "silu"), help="output_gate_type (default: the source's)")
    p.add_argument(
        "--official", choices=("qwen4", "qwen4_moe"), help="config of the transformers Qwen4 / Qwen4Moe class"
    )
    p.add_argument("--config", help="a release's config.json: its class, geometry and layer types (see above)")
    args = p.parse_args()
    fp4_local = args.variant == "fp4_local"
    bf16_moe = args.variant == "bf16"
    overrides = {key: getattr(args, key) for _, key in geometry + moe_geometry if getattr(args, key) is not None}
    if args.output_gate:
        overrides["output_gate_type"] = args.output_gate
    release = json.loads(Path(args.config).read_text()) if args.config else None
    if release is not None:
        if (
            set(overrides) - {"indexer_budget"}
            or args.no_ple
            or args.official
            or args.ffn != "moe"
            or fp4_local
            or args.vision
        ):
            p.error(
                "--config sets the geometry: of the geometry options only --indexer-budget, and no --ffn,"
                " --no-ple, --output-gate, --official, fp4_local or vision"
            )
        if not isinstance(release.get("text_config"), dict):
            p.error("--config needs a ForConditionalGeneration config (text_config)")
        args.ffn = "moe" if release["text_config"].get("num_experts") else "dense"
        if args.ffn == "dense" and args.variant != "nvfp4":
            p.error("a dense config writes BF16 (no --variant)")
    dense_ffn = args.ffn == "dense"
    if dense_ffn and (args.variant != "nvfp4" or args.vision):
        p.error("--ffn dense writes a BF16 text+MTP checkpoint (no --variant, no vision)")
    if dense_ffn and any(getattr(args, key) is not None for _, key in moe_geometry):
        p.error("expert options apply to the MoE FFN only")
    if fp4_local and (overrides or args.no_ple):
        p.error("geometry, PLE and output-gate options apply to --ffn dense and --variant nvfp4 only")
    if args.official == "qwen4" and not (dense_ffn and args.no_ple):
        p.error("--official qwen4 is the dense Qwen4 without PLE: needs --ffn dense --no-ple")
    if args.official == "qwen4_moe" and dense_ffn:
        p.error("--official qwen4_moe needs the MoE FFN")
    if fp4_local and args.vision:
        p.error("the fp4_local variant has no vision tower (served as text,mtp)")
    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ):
        if (src / name).exists():
            shutil.copy(src / name, out / name)
    config = release or json.loads((src / "config.json").read_text())
    real_quantization = config.pop("quantization_config", None)
    if fp4_local:
        if not real_quantization or real_quantization.get("quant_algo") != "MIXED_PRECISION":
            p.error("--variant fp4_local needs the Qwen3.8-Flash-Next-FP4-Local snapshot as --source")
        config["quantization_config"] = quantization_config(real_quantization, args.layers, args.mtp)
    t = config["text_config"]
    n = args.layers
    if release is not None:
        interval = t.get("full_attention_interval", 4)
        kinds = t.get("layer_types") or [
            "linear_attention" if (i + 1) % interval else "full_attention" for i in range(t["num_hidden_layers"])
        ]
        # As the released checkpoints write them (transformers reads both; older readers only these).
        t["layer_types"] = ["full_attention" if kind == "indexed_attention" else kind for kind in kinds[:n]]
        if all(kind == "linear_attention" for kind in t["layer_types"]):
            p.error(f"the first {n} blocks of the config have no attention block: raise --layers")
        if t.get("ple_layer_ids"):
            t["ngram_vocab_size_base"] = args.ngram_base
        config.pop("vision_config", None)
    else:
        t["layer_types"] = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(n)]
        t["ngram_vocab_size_base"] = args.ngram_base
    t["num_hidden_layers"] = n
    t["mtp_num_hidden_layers"] = 1 if args.mtp else 0
    if dense_ffn and release is None:
        config.pop("quantization_config", None)
        config.pop("vision_config", None)
        for key in (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
            "norm_topk_prob",
            "router_aux_loss_coef",
            "output_router_logits",
        ):
            t.pop(key, None)
        t["intermediate_size"] = args.intermediate
    t.update(overrides)
    if args.no_ple:
        t["ple_layer_ids"] = []
    if args.vision and "hidden_size" in overrides:
        config["vision_config"]["out_hidden_size"] = t["hidden_size"]
    if not dense_ffn and t["num_experts_per_tok"] > t["num_experts"]:
        p.error(f"top-k {t['num_experts_per_tok']} > {t['num_experts']} experts")
    if args.official:
        family = {"qwen4": "Qwen4", "qwen4_moe": "Qwen4Moe"}[args.official]
        config["architectures"] = [family + "ForConditionalGeneration"]
        config["model_type"] = args.official
        t["model_type"] = args.official + "_text"
        if "vision_config" in config:
            config["vision_config"]["model_type"] = args.official + "_vision"
        if args.official == "qwen4":
            for key in (
                "ple_layer_ids",
                "ple_embed_dim",
                "ple_conv_kernel_size",
                "ngram_size",
                "heads_per_ngram",
                "ngram_vocab_size_base",
                "make_ngram_vocab_size_divisible_by",
                "split_ngram_parts",
                "seed",
                "number_of_conv_states",
            ):
                t.pop(key, None)
    (out / "config.json").write_text(json.dumps(config, indent=2))

    gen = torch.Generator().manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    H, S, R = t["hidden_size"], t["hc_count"], t["hc_lowrank"]
    V = t["vocab_size"]
    if not dense_ffn:
        E, I = t["num_experts"], t["moe_intermediate_size"]
        Is = t["shared_expert_intermediate_size"]
    pre = "model.language_model."
    tensors = {}
    tensors[pre + "embed_tokens.weight"] = bf16((V, H), 0.02, gen)
    tensors["lm_head.weight"] = bf16((V, H), args.lm_head_std, gen)

    def norm_weight(shape, std, f32):
        value = bf16(shape, std, gen)
        return value.float() if f32 else value

    def dense(name, shape, std=0.02, quantized=False):
        if not quantized:
            tensors[name + ".weight"] = bf16(shape, std, gen)
            return
        for key, value in mxfp8(*shape, std, gen, rng).items():
            tensors[f"{name}.{key}"] = value

    # FP4-Local: MXFP8 Text matrices and F32 Text norms; the MTP layer stays BF16.
    def gated(prefix, inject=True, f32=False):
        tensors[prefix + "hc_norm.weight"] = norm_weight((S * H,), 0.05, f32)
        tensors[prefix + "input_mix_weight_down.weight"] = bf16((R, S * H), 0.02, gen)
        tensors[prefix + "input_mix_weight_up.weight"] = bf16((S * H, R), 0.02, gen)
        if inject:
            tensors[prefix + "block_inject_weight.weight"] = bf16((S, S * H), 0.02, gen)

    gated(pre + "hyper_connection_mixer.", inject=False, f32=fp4_local)
    nk, kd = t["linear_num_key_heads"], t["linear_key_head_dim"]
    nv, vd = t["linear_num_value_heads"], t["linear_value_head_dim"]
    qh, kvh, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    ih, ihd = t["indexer_n_heads"], t["indexer_head_dim"]
    ple_blocks = [b - 1 for b in t.get("ple_layer_ids") or []]

    def attention(a, quantized=False):
        dense(a + "q_proj", (2 * qh * hd, H), quantized=quantized)
        dense(a + "k_proj", (kvh * hd, H), quantized=quantized)
        dense(a + "v_proj", (kvh * hd, H), quantized=quantized)
        dense(a + "o_proj", (H, qh * hd), quantized=quantized)
        tensors[a + "q_norm.weight"] = bf16((hd,), 0.05, gen)
        tensors[a + "k_norm.weight"] = bf16((hd,), 0.05, gen)
        dense(a + "indexer.index_qk_proj", ((ih + 1) * ihd, H), quantized=quantized)
        tensors[a + "indexer.q_layernorm.weight"] = bf16((ihd,), 0.05, gen)
        tensors[a + "indexer.k_layernorm.weight"] = bf16((ihd,), 0.05, gen)

    def mlp(m, fp8=False, quantized=False, experts=nvfp4):
        if dense_ffn:
            dense(m + "gate_proj", (t["intermediate_size"], H))
            dense(m + "up_proj", (t["intermediate_size"], H))
            dense(m + "down_proj", (H, t["intermediate_size"]))
            return
        tensors[m + "gate.weight"] = bf16((E, H), 0.05, gen)
        dense(m + "shared_expert.gate_proj", (Is, H), quantized=quantized)
        dense(m + "shared_expert.up_proj", (Is, H), quantized=quantized)
        dense(m + "shared_expert.down_proj", (H, Is), quantized=quantized)
        tensors[m + "shared_expert_gate.weight"] = bf16((1, H), 0.02, gen)
        for e in range(E):
            for proj, (rows, cols) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
                if fp8:
                    # FP8_PB_WO: E4M3 weight, one BF16 multiplier per 128x128 tile.
                    scale = torch.empty(-(-rows // 128), -(-cols // 128)).uniform_(2e-4, 6e-4, generator=gen)
                    w = torch.randn(rows, cols, generator=gen).clamp(-4, 4) * 30
                    tensors[f"{m}experts.{e}.{proj}.weight"] = w.to(torch.float8_e4m3fn)
                    tensors[f"{m}experts.{e}.{proj}.weight_scale_inv"] = scale.to(torch.bfloat16)
                    continue
                for key, value in experts(rows, cols, gen, rng).items():
                    tensors[f"{m}experts.{e}.{proj}.{key}"] = value

    # Each file is written as soon as its tensors are complete: host memory holds one file's
    # tensors at a time, which a full-size checkpoint needs.
    files = n + int(bool(args.vision)) + int(bool(args.mtp))
    weight_map = {}
    written = 0

    def write(shard):
        nonlocal written
        written += 1
        name = f"model-{written:05d}-of-{files:05d}.safetensors"
        save_file({key: v.contiguous() for key, v in shard.items()}, str(out / name))
        weight_map.update({key: name for key in shard})

    for i in range(n):
        lp = f"{pre}layers.{i}."
        gated(lp + "attn_hyper_connection.", f32=fp4_local)
        gated(lp + "mlp_hyper_connection.", f32=fp4_local)
        if t["layer_types"][i] == "linear_attention":
            g = lp + "linear_attn."
            conv = 2 * nk * kd + nv * vd
            tensors[g + "A_log"] = torch.empty(nv).uniform_(1, 16, generator=gen).log().to(torch.bfloat16)
            tensors[g + "dt_bias"] = torch.ones(nv, dtype=torch.bfloat16)
            tensors[g + "conv1d.weight"] = bf16((conv, 1, 4), 0.2, gen)
            dense(g + "in_proj_a", (nv, H), quantized=fp4_local)
            dense(g + "in_proj_b", (nv, H), quantized=fp4_local)
            dense(g + "in_proj_qkv", (conv, H), quantized=fp4_local)
            dense(g + "in_proj_z", (nv * vd, H), quantized=fp4_local)
            tensors[g + "norm.weight"] = (1.0 + torch.randn(vd, generator=gen) * 0.05).to(torch.bfloat16)
            dense(g + "out_proj", (H, nv * vd), quantized=fp4_local)
        else:
            attention(lp + "self_attn.", quantized=fp4_local)
        mlp(lp + "mlp.", quantized=fp4_local, experts=nvfp4_csf if fp4_local else bf16_expert if bf16_moe else nvfp4)
        if i in ple_blocks:
            index = ple_blocks.index(i)
            mult, sizes, offsets, rows = ple_constants(t, index)
            q = lp + "ple."
            width = t["ple_embed_dim"] // ((t["ngram_size"] - 1) * t["heads_per_ngram"])
            tensors[q + "conv1d.weight"] = bf16((S * H, 1, t["ple_conv_kernel_size"]), 0.2, gen)
            tensors[q + "key_proj.weight"] = bf16((S * H, t["ple_embed_dim"]), 0.02, gen)
            tensors[q + "value_proj.weight"] = bf16((H, t["ple_embed_dim"]), 0.02, gen)
            for name in ("norm_conv", "norm_key", "norm_query"):
                tensors[q + name + ".weight"] = norm_weight((S * H,), 0.05, fp4_local)
            emb = q + "ple_embedding."
            tensors[emb + "layer_multipliers"] = torch.tensor(mult, dtype=torch.int64)
            tensors[emb + "ngram_heads_vocab_sizes"] = torch.tensor(sizes, dtype=torch.int64)
            tensors[emb + "ngram_heads_offsets"] = torch.tensor(offsets, dtype=torch.int64)
            parts = 128
            assert rows % parts == 0, rows
            chunk = rows // parts
            if fp4_local:
                # Row-scaled NVFP4: E2M1 codes, E4M3FN scales 0.5..2 per 16 values, and one FP32
                # multiplier that is not a power of two (exercises the single final rounding).
                codes = torch.from_numpy(rng.integers(0, 256, size=(rows, width // 2), dtype=np.uint8))
                scales = torch.from_numpy(rng.integers(0x30, 0x41, size=(rows, width // 16), dtype=np.uint8))
                tensors[emb + "ngram_embedding.weight_scale_2"] = torch.tensor([0.0071234], dtype=torch.float32)
                for s in range(parts):
                    rows_s = slice(s * chunk, (s + 1) * chunk)
                    tensors[f"{emb}ngram_embedding.shard_{s}.weight"] = codes[rows_s].clone()
                    tensors[f"{emb}ngram_embedding.shard_{s}.weight_scale"] = (
                        scales[rows_s].clone().view(torch.float8_e4m3fn)
                    )
            elif bf16_moe:
                # Shard by shard: the same values as one (rows, width) draw (chunk * width is a
                # multiple of 16), without a second copy of a table of tens of GB.
                for s in range(parts):
                    tensors[f"{emb}ngram_embedding.shard_{s}.weight"] = bf16((chunk, width), 0.015625, gen)
            else:
                tensors[emb + "ngram_embedding.weight_scale"] = torch.tensor([0.015625], dtype=torch.bfloat16)
                table = torch.randn(rows, width, generator=gen).clamp(-4, 4).to(torch.float8_e4m3fn)
                for s in range(parts):
                    tensors[f"{emb}ngram_embedding.shard_{s}.weight"] = table[s * chunk : (s + 1) * chunk].clone()
        # A file per layer bounds host memory.
        if i != n - 1:
            write(tensors)
            tensors = {}
    if args.vision:
        write(tensors)
        tensors = {}
        vc = config["vision_config"]
        vh, vi, depth = vc["hidden_size"], vc["intermediate_size"], vc["depth"]
        ps, pt, merge = vc["patch_size"], vc["temporal_patch_size"], vc["spatial_merge_size"]
        out_h, mh = vc["out_hidden_size"], vh * merge * merge
        v = "model.visual."
        tensors[v + "patch_embed.proj.weight"] = bf16((vh, 3, pt, ps, ps), 0.02, gen)
        tensors[v + "patch_embed.proj.bias"] = bf16((vh,), 0.02, gen)
        tensors[v + "pos_embed.weight"] = bf16((vc["num_position_embeddings"], vh), 0.02, gen)
        for i in range(depth):
            b = f"{v}blocks.{i}."
            for norm in ("norm1", "norm2"):
                tensors[b + norm + ".weight"] = (1.0 + torch.randn(vh, generator=gen) * 0.05).to(torch.bfloat16)
                tensors[b + norm + ".bias"] = bf16((vh,), 0.02, gen)
            tensors[b + "attn.qkv.weight"] = bf16((3 * vh, vh), 0.02, gen)
            tensors[b + "attn.qkv.bias"] = bf16((3 * vh,), 0.02, gen)
            tensors[b + "attn.proj.weight"] = bf16((vh, vh), 0.02, gen)
            tensors[b + "attn.proj.bias"] = bf16((vh,), 0.02, gen)
            tensors[b + "mlp.linear_fc1.weight"] = bf16((vi, vh), 0.02, gen)
            tensors[b + "mlp.linear_fc1.bias"] = bf16((vi,), 0.02, gen)
            tensors[b + "mlp.linear_fc2.weight"] = bf16((vh, vi), 0.02, gen)
            tensors[b + "mlp.linear_fc2.bias"] = bf16((vh,), 0.02, gen)
        tensors[v + "merger.norm.weight"] = (1.0 + torch.randn(vh, generator=gen) * 0.05).to(torch.bfloat16)
        tensors[v + "merger.norm.bias"] = bf16((vh,), 0.02, gen)
        tensors[v + "merger.linear_fc1.weight"] = bf16((mh, mh), 0.02, gen)
        tensors[v + "merger.linear_fc1.bias"] = bf16((mh,), 0.02, gen)
        tensors[v + "merger.linear_fc2.weight"] = bf16((out_h, mh), 0.02, gen)
        tensors[v + "merger.linear_fc2.bias"] = bf16((out_h,), 0.02, gen)
    if args.mtp:
        write(tensors)
        tensors = {}
        tensors["mtp.pre_fc_norm_embedding.weight"] = bf16((H,), 0.05, gen)
        tensors["mtp.pre_fc_norm_hidden.weight"] = bf16((S * H,), 0.05, gen)
        tensors["mtp.fc_embedding.weight"] = bf16((H, H), 0.02, gen)
        tensors["mtp.fc_hidden.weight"] = bf16((H, H), 0.02, gen)
        gated("mtp.hyper_connection_mixer.", inject=False)
        gated("mtp.layers.0.attn_hyper_connection.")
        gated("mtp.layers.0.mlp_hyper_connection.")
        attention("mtp.layers.0.self_attn.")
        if fp4_local:
            mlp("mtp.layers.0.mlp.", experts=nvfp4_w4a16)
        elif bf16_moe:
            mlp("mtp.layers.0.mlp.", experts=bf16_expert)
        else:
            mlp("mtp.layers.0.mlp.", fp8=True)
    write(tensors)
    assert written == files, (written, files)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    print(f"wrote {len(weight_map)} tensors in {files} files to {out}")


if __name__ == "__main__":
    main()
