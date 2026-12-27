# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Muse Glimmer 1.5 (text) reference on the CPU, written from the vLLM modeling (vllm/model_executor/models/
muse_glimmer.py, tree wt-merge1212), in three modes, with the weights read layer by layer from the safetensors mmap.

Modes:
  ideal  every activation, norm, softmax, KV entry and logit in FP32, no quantization. Weights: the BF16 checkpoint
         widened exactly, or (a ModelOpt directory, e.g. the synthetic) the represented NVFP4 values in FP32.
  floor  vLLM eager on the serving package (ModelOpt NVFP4 directory). Weights e2m1 * e4m3 * weight_scale_2 in FP32,
         one weight_scale_2 per fused group (the maximum, modelopt.py:2698); attention projections, embedding and head
         with BF16 activations (A16); mlp gate|up and down with the activations fake-quantized to NVFP4 at the static
         global scale 1 / input_scale (fake_quant_nvfp4); FP32 accumulation and a BF16 output for every linear. The
         BF16 rounding points of vLLM eager: decoded embedding value, embed_norm output, every norm output, qk-norm
         output then x qk_scale_factor (muse_glimmer.py:975-979), the cos/sin cache (rotary_embedding/base.py:60-62)
         and each product and sum of the rotation (common.py:131-170), attention output, sigmoid(gate) and the gated
         product (988), SiLU then the product, the residual sums (1040, 1046), logits, x output_multiplier, / cap,
         tanh, x cap (1363-1369). The attention softmax runs in FP32 over the BF16 q, k, v.
  floor-a16  the floor without the A4 fake quant: mlp gate|up and down read their BF16 inputs as they are (what the
         engine computes in decode); every other point of the floor unchanged.
  fp64   the oracle: every operation in FP64 from the represented values (NVFP4 weights decoded exactly).
RoPE (sliding layers only, NEOX halves; full layers are NoPE): inv_freq = 1 / base^(2i/128) and the angle
fl32(position * inv_freq) in FP32 in every mode, as vLLM computes them (base.py:81-104); the engine's qk-prep Op
takes the same FP32 table, so the angle is part of the represented model and the oracle keeps it. cos/sin of that
angle in the mode's precision (a BF16 cache in floor).
Attention: scale 1/sqrt(head_dim); query i sees the keys [i - window + 1, i] on the sliding layers (window 2048:
vLLM's per_layer_sliding_window, FlashAttention window (2047, 0)), every key <= i on the full layers; GQA head h reads
KV head h // (Hq / Hkv); no logit softcap. The model runs any number of sequences at once (segments), each with its
own KV cache, so the same code does a teacher-forced prefill and a batched greedy decode.
LoRA (Model lora=Lora(PEFT_DIR), ref_dump --lora): every adapted projection becomes y = W x + scaling B (A x), read from
the PEFT files themselves (adapter_config.json, adapter_model.safetensors), not from the engine's converted adapter. x is
the projection's input before any A4 fake quant. ideal and fp64 round nothing; the floor modes round where the engine
does: scaling B once, A x, B (A x) and the corrected y, each to BF16.
gpu_noise (set_gpu_noise, ref_dump --gpu-noise TABLE.json --noise-seed N): the FP32 result of every product a GPU
computes, before its BF16 rounding, times (1 + sigma * N(0,1)), sigma from the table by kind: `nvfp4:a16:K` and
`nvfp4:a4:K` for the linears (K = the reduction length; a missing K takes the nearest K of its kind), `attn:local`
and `attn:global` for the attention output, `head:K` for the head's logits before the softcap. The table comes from
calib_sigma.py (the engine's op-local flip rates or relative errors). A mode plus gpu_noise is a noise realization
of that mode (pavimento_s of the gate A rule on means).

Copied from tools/ref_ink/inkref.py (set_threads, env_info, read_ids); set_gpu_noise, _sigma and noisy copied from
tools/ref_m5/m5ref.py @ 3e59fc080 (the kinds changed to those of this model).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F

P = "model.language_model."
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
PAIRS = torch.stack([E2M1.repeat(16), E2M1.repeat_interleave(16)], -1).double()  # byte b -> (b & 15, b >> 4)
NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
STOP_IDS = (200001, 200008)
FIXED_DATE = "2026-12-19"  # current_date of every rendered prompt
MODES = ("ideal", "floor", "floor-a16", "fp64")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


# -- checkpoint ------------------------------------------------------------------------------------------------------


class Checkpoint:
    """A HF directory (BF16 or ModelOpt NVFP4): config, weight map, lazily opened mmap'd safetensors files."""

    def __init__(self, path):
        from safetensors import safe_open

        self._safe_open = safe_open
        self.path = Path(path)
        cfg = json.loads((self.path / "config.json").read_text())
        self.cfg = cfg.get("text_config", cfg)
        index = self.path / "model.safetensors.index.json"
        if index.exists():
            self.map = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(str(self.path / "model.safetensors"), framework="pt") as f:
                self.map = {k: "model.safetensors" for k in f.keys()}
        self._files = {}
        self.nvfp4 = (P + "embed_tokens.weight_scale") in self.map
        rev, syn = self.path / ".hf_revision", self.path / "synthetic.json"
        if syn.exists():
            self.model_id = "synthetic:" + json.loads(syn.read_text())["kind"]
        elif rev.exists():
            self.model_id = rev.read_text().strip()
        else:
            self.model_id = str(self.path)

    def _file(self, name):
        f = self.map[name]
        if f not in self._files:
            self._files[f] = self._safe_open(str(self.path / f), framework="pt")
        return self._files[f]

    def has(self, name):
        return name in self.map

    def get(self, name):
        return self._file(name).get_tensor(name)

    def rows(self, name, r0, r1):
        return self._file(name).get_slice(name)[r0:r1]

    def shape(self, name):
        return tuple(self._file(name).get_slice(name).get_shape())

    def scalar(self, name):
        return float(self.get(name).reshape(-1)[0])


def decode_nvfp4(codes, scales, ws2, dtype):
    """U8 codes [n, K/2] (element 2j in the low nibble) and E4M3 scales [n, K/16] -> e2m1 * e4m3 * ws2 in dtype.

    e2m1 * e4m3 is exact in FP32; the product by ws2 rounds once in FP32 and not at all in FP64."""
    n, k2 = codes.shape
    v = PAIRS.to(dtype).index_select(0, codes.reshape(-1).int()).view(n, k2 // 8, 16)
    v.mul_(scales.view(torch.float8_e4m3fn).to(dtype).unsqueeze(-1))
    return v.view(n, 2 * k2).mul_(ws2)


class Matrix:
    """Rows of one linear weight [N, K] of a checkpoint, decoded on demand (NVFP4) or widened (BF16)."""

    def __init__(self, ckpt, prefix, ws2=None):
        self.c, self.prefix = ckpt, prefix
        self.nvfp4 = ckpt.has(prefix + ".weight_scale")
        n, k = ckpt.shape(prefix + ".weight")
        self.n, self.k = n, (2 * k if self.nvfp4 else k)
        if self.nvfp4:
            self.ws2 = ws2 if ws2 is not None else ckpt.scalar(prefix + ".weight_scale_2")

    def rows(self, r0, r1, dtype):
        if not self.nvfp4:
            return self.c.rows(self.prefix + ".weight", r0, r1).to(dtype)
        codes = self.c.rows(self.prefix + ".weight", r0, r1)
        scales = self.c.rows(self.prefix + ".weight_scale", r0, r1)
        return decode_nvfp4(codes, scales, self.ws2, dtype)


def group(ckpt, prefixes, shared):
    """Matrices of a fused vLLM parameter; shared = one weight_scale_2 for the group (the maximum, as vLLM)."""
    if shared and ckpt.has(prefixes[0] + ".weight_scale_2"):
        ws2 = max(ckpt.scalar(p + ".weight_scale_2") for p in prefixes)
        return [Matrix(ckpt, p, ws2) for p in prefixes]
    return [Matrix(ckpt, p) for p in prefixes]


LORA_NAME = (
    r"base_model\.model\.model\.(?:language_model\.)?layers\.(\d+)\.((?:self_attn|mlp)\.\w+_proj)"
    r"\.lora_([AB])(?:\.default)?\.weight"
)


class Lora:
    """A PEFT adapter: {(layer, "self_attn.q_proj"): (A [r, K], B [N, r], scaling)}, the factors as trained."""

    def __init__(self, path):
        from safetensors.torch import load_file

        cfg = json.loads((Path(path) / "adapter_config.json").read_text())
        parts = {}
        for name, t in load_file(str(Path(path) / "adapter_model.safetensors")).items():
            m = re.fullmatch(LORA_NAME, name)
            if m is None:
                raise ValueError(f"unexpected adapter tensor {name}")
            parts.setdefault((int(m[1]), m[2]), {})[m[3]] = t
        self.sites = {}
        for (layer, module), ab in parts.items():
            # PEFT: the first pattern that matches the end of the module's path, at a dot.
            path = f"model.language_model.layers.{layer}.{module}"
            patterns = (cfg.get("alpha_pattern") or {}).items()
            alpha = next((v for k, v in patterns if re.fullmatch(rf"(?:.*\.)?(?:{k})", path)), cfg["lora_alpha"])
            r = ab["A"].shape[0]
            self.sites[layer, module] = (ab["A"], ab["B"], alpha / (math.sqrt(r) if cfg.get("use_rslora") else r))


# -- numerics --------------------------------------------------------------------------------------------------------


def rope_inv_freq(base, rotary_dim=128):
    """vLLM RotaryEmbedding._compute_inv_freq on the CPU (base.py:81-93): FP32 [rotary_dim / 2]."""
    return 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))


def e2m1_rne(y):
    """Round to the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, nearest with ties to the even code, saturating at 6."""
    a = y.abs()
    q = torch.zeros_like(a)
    for edge, value, inclusive in (
        (0.25, 0.5, False),
        (0.75, 1.0, True),
        (1.25, 1.5, False),
        (1.75, 2.0, True),
        (2.5, 3.0, False),
        (3.5, 4.0, True),
        (5.0, 6.0, False),
    ):
        q = torch.where(a >= edge if inclusive else a > edge, value, q)
    return q.copysign(y)


def fake_quant_nvfp4(x, input_scale):
    """vLLM's NVFP4 activation quantization (W4A4 linear) at the static global scale, as the values the GEMM uses.

    x FP32 [T, K] holding BF16 values. Global scale gs = fl32(1 / input_scale); per group of 16:
      s  = e4m3_rne_satfinite(gs * (amax * fl32(1/6)))
      c  = e2m1_rne_satfinite(x * fl32(1 / (s * fl32(1 / gs))))      (0 where s == 0)
    returns c * s * input_scale (the GEMM's alpha = input_scale * weight_scale_2), FP32."""
    t, k = x.shape
    one = torch.tensor(1.0, dtype=torch.float32)
    gs = one / torch.tensor(input_scale, dtype=torch.float32)
    inv_gs = one / gs
    xb = x.float().view(t, k // 16, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    sf = gs * (amax * torch.tensor(1.0 / 6.0, dtype=torch.float32))
    sf = sf.clamp(max=448.0).to(torch.float8_e4m3fn).float()
    out_scale = torch.where(sf != 0, 1.0 / (sf * inv_gs), torch.zeros_like(sf))
    codes = e2m1_rne(xb * out_scale)
    return (codes * sf * torch.tensor(input_scale, dtype=torch.float32)).view(t, k)


def rms(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


# -- model -----------------------------------------------------------------------------------------------------------


class Seq:
    """One sequence: its KV cache per layer, {layer: (positions [Tk], k [Tk, Hkv, D], v [Tk, Hkv, D])}."""

    def __init__(self):
        self.kv = {}


class Model:
    def __init__(self, ckpt, mode, window=2048, rope_style="neox", hook=None, chunk_rows=2048, lora=None):
        if mode not in MODES:
            raise ValueError(mode)
        if mode.startswith("floor") and not ckpt.nvfp4:
            raise ValueError(f"{mode} needs the ModelOpt NVFP4 checkpoint")
        c = ckpt.cfg
        self.c, self.mode, self.hook, self.chunk_rows = ckpt, mode, hook, chunk_rows
        self.lora = lora
        self.dt = torch.float64 if mode == "fp64" else torch.float32
        self.floor = mode.startswith("floor")
        self.a4 = mode == "floor"  # NVFP4 fake quant of the FFN activations
        self.L, self.H, self.F = c["num_hidden_layers"], c["hidden_size"], c["intermediate_size"]
        self.D, self.Hq, self.Hkv = c["head_dim"], c["num_attention_heads"], c["num_key_value_heads"]
        self.V = c["vocab_size"]
        self.eps, self.post_eps = c["rms_norm_eps"], c["post_norm_eps"]
        self.qk_scale, self.mult, self.cap = c["qk_scale_factor"], c["output_multiplier"], c["final_logit_softcapping"]
        self.local = [t == "sliding_attention" for t in c["layer_types"]]
        self.theta = c["layer_rope_theta"]
        if c["sliding_window"] != 2048 or c.get("attention_bias"):
            raise ValueError("unexpected config")
        self.window, self.rope_style = window, rope_style
        self.inv_freq = {t: rope_inv_freq(t, self.D) for t in set(self.theta) if t}
        self.scaling = self.D**-0.5
        self.v_absmax = [0.0] * self.L
        self.load_s = 0.0
        self.gpu_noise: dict | None = None  # kind -> sigma (set_gpu_noise)
        self._noise_gen: torch.Generator | None = None

    def set_gpu_noise(self, table, seed=0):
        """Relative Gaussian noise on the FP32 products (module docstring, gpu_noise)."""
        self.gpu_noise = {k: float(v) for k, v in table.items()}
        self._noise_gen = torch.Generator().manual_seed(seed)

    def _sigma(self, kind):
        t = self.gpu_noise
        if kind in t:
            return t[kind]
        head, _, k = kind.rpartition(":")
        near = [
            (abs(math.log(int(q.rpartition(":")[2]) / int(k))), v)
            for q, v in t.items()
            if k.isdigit() and q.rpartition(":")[0] == head and q.rpartition(":")[2].isdigit()
        ]
        if not near:
            raise KeyError(f"gpu noise: no sigma for {kind}")
        return min(near)[1]

    def noisy(self, y, kind):
        if self.gpu_noise is None:
            return y
        n = torch.randn(y.shape, generator=self._noise_gen, dtype=torch.float32).to(y.dtype)
        return y * (1 + self._sigma(kind) * n)

    def r(self, x):
        """A BF16 rounding point of vLLM eager (floor mode only)."""
        return x.to(torch.bfloat16).to(self.dt) if self.floor else x

    def lin(self, x, mats, act="a16"):
        """x [T, K] @ concat(rows of mats).T, streamed by row chunks; floor: BF16 output; act: noise kind (a16 | a4)."""
        n = sum(m.n for m in mats)
        out = torch.empty(x.shape[0], n, dtype=self.dt)
        col = 0
        for m in mats:
            for r0 in range(0, m.n, self.chunk_rows):
                r1 = min(m.n, r0 + self.chunk_rows)
                t0 = time.time()
                w = m.rows(r0, r1, self.dt)
                self.load_s += time.time() - t0
                out[:, col + r0 : col + r1] = x @ w.T
            col += m.n
        return self.r(self.noisy(out, f"nvfp4:{act}:{x.shape[1]}"))

    def adapt(self, l, x, y, modules):
        """y plus the adapter's scaling B (A x) of layer l's `modules`, whose outputs are y's columns in order."""
        if self.lora is None:
            return y
        out, col = y.clone(), 0
        for name, n in modules:
            if (l, name) in self.lora.sites:
                a, b, scaling = self.lora.sites[l, name]
                b = self.r(b.to(self.dt) * scaling)
                d = self.r(self.r(x @ a.to(self.dt).T) @ b.T)
                out[:, col : col + n] = self.r(out[:, col : col + n] + d)
            col += n
        return out

    def norm1p(self, x, w, eps):
        return self.r(rms(x, eps) * (w.to(self.dt) + 1.0))

    def embed(self, ids):
        name = P + "embed_tokens"
        uniq, inv = torch.unique(ids, return_inverse=True)
        if self.c.nvfp4:
            ws2 = self.c.scalar(name + ".weight_scale_2")
            table = torch.cat(
                [
                    decode_nvfp4(
                        self.c.rows(name + ".weight", i, i + 1),
                        self.c.rows(name + ".weight_scale", i, i + 1),
                        ws2,
                        self.dt,
                    )
                    for i in uniq.tolist()
                ]
            )
        else:
            table = torch.cat([self.c.rows(name + ".weight", i, i + 1) for i in uniq.tolist()]).to(self.dt)
        e = self.r(table[inv])
        return self.r(rms(e, self.eps))

    def rope(self, x, pos, theta):
        """NEOX (halves) rotation of x [T, h, D] at positions pos [T]; rope_style 'gptj' = interleaved pairs."""
        ang = (pos.float()[:, None] * self.inv_freq[theta][None, :]).to(self.dt)  # FP32 angle, as vLLM's cache
        cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]
        if self.rope_style == "neox":
            x1, x2 = x[..., : self.D // 2], x[..., self.D // 2 :]
        else:
            x1, x2 = x[..., ::2], x[..., 1::2]
        if self.floor:
            b = torch.bfloat16
            x1, x2, cos, sin = x1.to(b), x2.to(b), cos.to(b), sin.to(b)
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        out = torch.cat((o1, o2), -1) if self.rope_style == "neox" else torch.stack((o1, o2), -1).flatten(-2)
        return out.to(self.dt)

    def qk_prep(self, l, q, k, pos):
        nq, nk = rms(q, self.eps), rms(k, self.eps)
        if self.floor:
            q1, k1 = self.r(self.r(nq) * self.qk_scale), self.r(nk)
        else:
            q1, k1 = nq * self.qk_scale, nk
        if self.theta[l]:
            q1, k1 = self.rope(q1, pos, self.theta[l]), self.rope(k1, pos, self.theta[l])
        return q1, k1

    def attend(self, l, q, k, v, qpos, kpos):
        """Causal (and windowed on sliding layers) GQA attention of one segment. q [Tq, Hq, D], k/v [Tk, Hkv, D]."""
        tq = q.shape[0]
        out = torch.empty(tq, self.Hq, self.D, dtype=self.dt)
        rep = self.Hq // self.Hkv
        local = self.local[l]
        for c0 in range(0, tq, 256):
            c1 = min(tq, c0 + 256)
            pc = qpos[c0:c1]
            lo = int(pc[0]) - (self.window - 1) if local else -(2**62)
            s0 = int(torch.searchsorted(kpos, torch.tensor(lo)))
            s1 = int(torch.searchsorted(kpos, pc[-1:], right=True)[0])
            kp = kpos[s0:s1]
            allowed = kp[None, :] <= pc[:, None]
            if local:
                allowed &= kp[None, :] >= pc[:, None] - (self.window - 1)
            bias = torch.zeros(allowed.shape, dtype=self.dt).masked_fill_(~allowed, float("-inf"))
            for g in range(self.Hkv):
                qg = q[c0:c1, g * rep : (g + 1) * rep].transpose(0, 1)  # [rep, tq, D]
                s = (qg @ k[s0:s1, g].T) * self.scaling + bias
                p = torch.softmax(s, -1)
                out[c0:c1, g * rep : (g + 1) * rep] = (p @ v[s0:s1, g]).transpose(0, 1)
        return out

    def layer(self, l, x, segs):
        b = f"{P}layers.{l}."
        c = self.c
        w = {n: c.get(b + n + ".weight") for n in NORMS}
        t = x.shape[0]
        pos = torch.cat([s["pos"] for s in segs])
        h = self.norm1p(x, w["input_layernorm"], self.eps)
        qkv = group(c, [b + "self_attn." + m for m in ("q_proj", "k_proj", "v_proj")], self.floor)
        proj = self.lin(h, qkv + [Matrix(c, b + "self_attn.gate_proj")])
        nq, nkv = self.Hq * self.D, self.Hkv * self.D
        widths = (("q_proj", nq), ("k_proj", nkv), ("v_proj", nkv), ("gate_proj", nq))
        proj = self.adapt(l, h, proj, [("self_attn." + m, n) for m, n in widths])
        q, k, v, g = proj.split([nq, nkv, nkv, nq], -1)
        q, k, v = q.reshape(t, self.Hq, self.D), k.reshape(t, self.Hkv, self.D), v.reshape(t, self.Hkv, self.D)
        self.v_absmax[l] = max(self.v_absmax[l], float(v.abs().max()))
        q1, k1 = self.qk_prep(l, q, k, pos)
        if self.hook:
            self.hook("qk", l, q_in=q, k_in=k, positions=pos, q_out=q1, k_out=k1)
        a = torch.empty(t, self.Hq, self.D, dtype=self.dt)
        row = 0
        for s in segs:
            n = s["pos"].shape[0]
            seq = s["seq"]
            kp, kk, vv = seq.kv.get(l, (torch.empty(0, dtype=torch.long), None, None))
            kp = torch.cat([kp, s["pos"]])
            kk = k1[row : row + n] if kk is None else torch.cat([kk, k1[row : row + n]])
            vv = v[row : row + n] if vv is None else torch.cat([vv, v[row : row + n]])
            a[row : row + n] = self.attend(l, q1[row : row + n], kk, vv, s["pos"], kp)
            if self.local[l]:
                kp, kk, vv = kp[-self.window :], kk[-self.window :], vv[-self.window :]
            seq.kv[l] = (kp, kk, vv)
            row += n
        a = self.r(self.noisy(a.reshape(t, nq), "attn:local" if self.local[l] else "attn:global"))
        if self.hook:
            self.hook("attn", l, q=q1, k=k1, v=v, gate=g, positions=pos, out_core=a)
        if self.floor:
            a = self.r(self.r(torch.sigmoid(g)) * a)
        else:
            a = torch.sigmoid(g) * a
        if self.hook:
            self.hook("gated", l, out=a)
        y = self.adapt(l, a, self.lin(a, [Matrix(c, b + "self_attn.o_proj")]), [("self_attn.o_proj", self.H)])
        x = self.r(x + self.norm1p(y, w["post_attention_layernorm"], self.post_eps))
        h2 = self.norm1p(x, w["pre_feedforward_layernorm"], self.eps)
        gu = group(c, [b + "mlp.gate_proj", b + "mlp.up_proj"], self.floor)
        if self.a4:
            gu_in = max(c.scalar(b + "mlp.gate_proj.input_scale"), c.scalar(b + "mlp.up_proj.input_scale"))
            h2q = fake_quant_nvfp4(h2, gu_in)
        else:
            h2q = h2
        G = self.lin(h2q, gu, "a4" if self.a4 else "a16")
        G = self.adapt(l, h2, G, [("mlp.gate_proj", self.F), ("mlp.up_proj", self.F)])
        if self.hook:
            self.hook("ffn", l, h=h2, h_quant=h2q, out=G)
        gate, up = G.split([self.F, self.F], -1)
        if self.floor:
            u = uq = self.r(self.r(F.silu(gate)) * up)
            if self.a4:
                uq = fake_quant_nvfp4(u, c.scalar(b + "mlp.down_proj.input_scale"))
        else:
            u = uq = F.silu(gate) * up
        z = self.lin(uq, [Matrix(c, b + "mlp.down_proj")], "a4" if self.a4 else "a16")
        z = self.adapt(l, u, z, [("mlp.down_proj", self.H)])
        return self.r(x + self.norm1p(z, w["post_feedforward_layernorm"], self.post_eps))

    def final_norm(self, x):
        return self.r(rms(x, self.eps) * self.c.get(P + "norm.weight").to(self.dt))

    def softcap(self, z):
        if self.floor:
            zb = z.to(torch.bfloat16) * self.mult
            return (self.cap * torch.tanh(zb / self.cap)).to(self.dt)
        return self.cap * torch.tanh(z * self.mult / self.cap)

    def head(self, xf, targets, keep):
        """xf [T, H] final hidden; targets [T] next ids (-1 = none); keep: row indices whose logits are returned.

        Returns (logits FP32 [len(keep), V] after the softcap, token log-probabilities [T] (nan without target))."""
        name = "lm_head"
        m = Matrix(self.c, name)
        t = xf.shape[0]
        run_max = torch.full((t,), float("-inf"), dtype=self.dt)
        run_sum = torch.zeros(t, dtype=self.dt)
        tgt = torch.full((t,), float("nan"), dtype=self.dt)
        kept = torch.empty(len(keep), self.V, dtype=torch.float32)
        keep_t = torch.as_tensor(keep, dtype=torch.long)
        for c0 in range(0, self.V, 8192):
            c1 = min(self.V, c0 + 8192)
            t0 = time.time()
            wc = m.rows(c0, c1, self.dt)
            self.load_s += time.time() - t0
            z = self.softcap(self.r(self.noisy(xf @ wc.T, f"head:{xf.shape[1]}")))
            cm = z.max(-1).values
            nm = torch.maximum(run_max, cm)
            run_sum = run_sum * torch.exp(run_max - nm) + torch.exp(z - nm[:, None]).sum(-1)
            run_max = nm
            inside = (targets >= c0) & (targets < c1)
            idx = inside.nonzero().flatten()
            tgt[idx] = z[idx, targets[idx] - c0]
            kept[:, c0:c1] = z[keep_t].float()
        return kept, (tgt - run_max - torch.log(run_sum)).float()

    def forward(self, segs, taps=(), keep=None, targets=None):
        """segs: [{"seq": Seq, "ids": LongTensor [n], "pos": LongTensor [n]}], rows concatenated in this order.

        taps: names among embed, L<ll>, final; keep: concatenated row indices for taps and logits (default: the last
        row of each segment); targets: next ids per concatenated row for token log-probabilities (default -1).
        Returns {"taps": {name: FP32 [len(keep), H]}, "logits": FP32 [len(keep), V], "logprobs": [T]}."""
        ids = torch.cat([s["ids"] for s in segs])
        t = ids.shape[0]
        if keep is None:
            ends = torch.tensor([s["ids"].shape[0] for s in segs]).cumsum(0)
            keep = (ends - 1).tolist()
        keep_t = torch.as_tensor(keep, dtype=torch.long)
        out = {}
        x = self.embed(ids)
        if "embed" in taps:
            out["embed"] = x[keep_t].float()
        for l in range(self.L):
            x = self.layer(l, x, segs)
            if f"L{l:02d}" in taps:
                out[f"L{l:02d}"] = x[keep_t].float()
        xf = self.final_norm(x)
        if "final" in taps:
            out["final"] = xf[keep_t].float()
        if self.hook:
            self.hook("head", -1, x=xf, positions=torch.cat([s["pos"] for s in segs]))
        targets = torch.full((t,), -1, dtype=torch.long) if targets is None else targets
        logits, logprobs = self.head(xf, targets, keep)
        return {"taps": out, "logits": logits, "logprobs": logprobs}


# -- prompts ---------------------------------------------------------------------------------------------------------


def render_chat(checkpoint, messages, tools=None, add_generation_prompt=True, **kwargs):
    """The checkpoint's chat_template.jinja rendered with jinja2 in the environment transformers uses (trim_blocks,
    lstrip_blocks, loopcontrols, the {% generation %} block, tojson, raise_exception, strftime_now), current_date
    fixed to FIXED_DATE."""
    import jinja2
    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):  # transformers' AssistantTracker without the mask: the body renders as is
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

        def _render(self, caller):
            return caller()

    d = Path(checkpoint)
    tok_cfg = json.loads((d / "tokenizer_config.json").read_text())

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: time.strftime(fmt, time.strptime(FIXED_DATE, "%Y-%m-%d"))
    template = env.from_string((d / "chat_template.jinja").read_text())
    kwargs.setdefault("current_date", FIXED_DATE)
    return template.render(
        messages=messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        bos_token=tok_cfg["bos_token"],
        eos_token=tok_cfg["eos_token"],
        **kwargs,
    )


def tokenizer(checkpoint):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(checkpoint) / "tokenizer.json"))


def encode(tok, text):
    """Token ids of rendered text; the template writes the BOS itself, so no special tokens are added."""
    return tok.encode(text, add_special_tokens=False).ids


def load_prompt(path):
    """A prompts/<id>.json record: {"id", "ids", ...}."""
    d = json.loads(Path(path).read_text())
    return d["id"], [int(i) for i in d["ids"]]


def auto_rows(n):
    """Rows of a dump: the last 512 positions and one every 64 (at most 2048 for n <= 98k)."""
    rows = sorted(set(range(0, n, 64)) | set(range(max(0, n - 512), n)))
    if len(rows) > 2048:
        raise ValueError(f"{len(rows)} rows for {n} tokens")
    return rows


# -- environment (from tools/ref_ink/inkref.py) ------------------------------------------------------------------------


def set_threads(n):
    if n:
        torch.set_num_threads(n)
    return torch.get_num_threads()


def env_info():
    import platform

    return {
        "torch": torch.__version__,
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "host": platform.node(),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": os.path.abspath(__file__),
    }


def git_commit():
    import subprocess

    try:
        here = Path(__file__).resolve().parent
        head = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True
        )
        dirty = subprocess.run(
            ["git", "-C", str(here), "status", "--porcelain", "--", "."], capture_output=True, text=True
        )
        return head.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except OSError:
        return "unknown"


def selftest():
    """E2M1 rounding against nearest-with-ties-to-even by enumeration; the fake quant on a few known groups."""
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    even = torch.tensor([1, 0, 1, 0, 1, 0, 1, 0])  # codes 000 .. 111: even mantissa bit
    y = torch.cat([torch.linspace(-7, 7, 100001), (grid[:-1] + grid[1:]) / 2, -(grid[:-1] + grid[1:]) / 2])
    a = y.abs().clamp(max=6.0)
    d = (a[:, None] - grid[None, :]).abs()
    best = d.min(-1, keepdim=True).values
    cand = (d == best) & (even[None, :] == 1)
    pick = torch.where(cand.any(-1), (cand * torch.arange(8)).amax(-1), d.argmin(-1))
    ref = grid[pick].copysign(y)
    got = e2m1_rne(y)
    assert torch.equal(got, ref), (y[got != ref][:5], got[got != ref][:5], ref[got != ref][:5])
    x = torch.tensor([[6.0] + [0.0] * 15, [3.0, 1.5, -0.5] + [0.0] * 13])
    assert torch.equal(fake_quant_nvfp4(x, 1.0), x)
    assert torch.equal(fake_quant_nvfp4(x * 2.0**-20, 2.0**-20), x * 2.0**-20)
    return True


# -- prompts of the reference (prompts/<id>.json) --------------------------------------------------------------------

LONG_INSTRUCTION = (
    "Read the following engineering document carefully, then answer: which components does the document describe, "
    "and how do they interact? Answer in at most ten sentences.\n\n"
)
CHAT_PROMPTS = {
    "corto": {
        "messages": [
            {
                "role": "user",
                "content": "Spiegami in modo semplice come funziona una pompa di calore domestica: da dove prende il "
                "calore d'inverno, perché consuma meno energia di una stufa elettrica a parità di calore prodotto e "
                "quali limiti ha quando fuori fa molto freddo. Rispondi in italiano, con un tono chiaro, in non più "
                "di sei frasi.",
            }
        ]
    },
    "codice": {
        "messages": [
            {
                "role": "user",
                "content": "Write a Python function `merge_intervals(intervals)` that merges overlapping closed "
                "intervals given as a list of (start, end) tuples, with a docstring and two doctest examples.",
            }
        ]
    },
    "ragionamento": {
        "messages": [
            {
                "role": "user",
                "content": "Alice is twice as old as Bob was when Alice was as old as Bob is now. The sum of their "
                "current ages is 63. How old are they? Reason step by step and check the answer.",
            }
        ]
    },
    "tool": {
        "messages": [
            {"role": "user", "content": "What's the weather like in Rome right now, and what time is it there?"}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_local_time",
                    "description": "Get the current local time in a city, as HH:MM in 24-hour format.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string", "description": "City name"}},
                        "required": ["city"],
                    },
                },
            },
        ],
    },
}


def make_prompts(checkpoint, long_text, out):
    """prompts/<id>.json: corto, codice, ragionamento, tool, 8k (chat, generation prompt) and win2100 (2100 ids of the
    long chat, no generation prompt: a teacher-forcing sequence past the window)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tok = tokenizer(checkpoint)
    d = Path(checkpoint)
    common = {
        "tokenizer_sha256": sha256_file(d / "tokenizer.json"),
        "template_sha256": sha256_file(d / "chat_template.jinja"),
        "template_kwargs": {"current_date": FIXED_DATE},
        "add_generation_prompt": True,
    }
    records = {}
    for pid, spec in CHAT_PROMPTS.items():
        text = render_chat(checkpoint, spec["messages"], spec.get("tools"))
        records[pid] = {"id": pid, **spec, **common, "text": text, "ids": encode(tok, text)}
    body = Path(long_text).read_text()
    lo, hi = 0, len(body)
    while lo < hi:  # the longest newline-cut prefix whose prompt fits in 8192 tokens
        mid = (lo + hi + 1) // 2
        cut = body[:mid].rsplit("\n", 1)[0]
        msgs = [{"role": "user", "content": LONG_INSTRUCTION + cut}]
        if len(encode(tok, render_chat(checkpoint, msgs))) <= 8192:
            lo = mid
        else:
            hi = mid - 1
    cut = body[:lo].rsplit("\n", 1)[0]
    msgs = [{"role": "user", "content": LONG_INSTRUCTION + cut}]
    text = render_chat(checkpoint, msgs)
    src = {"long_text": str(long_text), "long_text_sha256": sha256_file(long_text), "long_chars": len(cut)}
    records["8k"] = {"id": "8k", "messages": msgs, **common, **src, "text": text, "ids": encode(tok, text)}
    full = [{"role": "user", "content": LONG_INSTRUCTION + body}]
    ids = encode(tok, render_chat(checkpoint, full))[:2100]
    records["win2100"] = {
        "id": "win2100",
        "messages": full,
        **common,
        "long_text": str(long_text),
        "long_text_sha256": src["long_text_sha256"],
        "note": "first 2100 ids of the rendered chat (teacher forcing past the 2048 window)",
        "text": tok.decode(ids, skip_special_tokens=False),
        "ids": ids,
    }
    for pid, rec in records.items():
        rec["n_tokens"] = len(rec["ids"])
        (out / f"{pid}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n")
    return {pid: rec["n_tokens"] for pid, rec in records.items()}


def main():
    import argparse

    p = argparse.ArgumentParser(description="glref utilities")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    q = sub.add_parser("prompts")
    q.add_argument("--checkpoint", required=True, help="directory with tokenizer.json and chat_template.jinja")
    q.add_argument("--long-text", required=True)
    q.add_argument("--out", required=True)
    a = p.parse_args()
    if a.cmd == "selftest":
        print("selftest", selftest())
    else:
        print(json.dumps(make_prompts(a.checkpoint, a.long_text, a.out)))


if __name__ == "__main__":
    main()
