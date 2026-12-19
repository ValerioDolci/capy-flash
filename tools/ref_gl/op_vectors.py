# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Per-Op test vectors of Muse Glimmer 1.5 from real data (the reference service of the glimmer port contract).

  op_vectors.py --checkpoint NVFP4_DIR --prompt prompts/corto.json --case corto --out ops/   (real model)
  op_vectors.py --checkpoint synth/gls-8l --prompt prompts/win2100.json --case gls-8l-win2100 --out ops/ --only local
  op_vectors.py --inv-freq --out ops/

The inputs are the tensors the floor reference (glref.py, vLLM eager emulation) feeds each Op on the prompt; every
out.* is the FP64 oracle of the Op's formula on those inputs, rounded only at the declared BF16 points; ref.* are
extra views (the floor's own values, i.e. what vLLM eager computes, and unrounded FP64 results). One file per Op and
case, ops/<op>/<case>.safetensors, metadata {"op", "shape" (ne order, axis 0 fastest), "producer", "mode", ...}.
Tensors are stored row-major with the column (token) axis first: a [D, Hq, C] tensor in ne order is [C, Hq, D] here.
  qk_prep_l00, qk_prep_l03  in.q BF16 [C,32,128], in.k BF16 [C,2,128], in.positions I32 [C], in.inv_freq FP32 [64]
                            (empty on the full layer), in.q_scale, in.eps FP32 []; out.q, out.k BF16 (formula of
                            the qk-prep contract: FP32-defined norm, one BF16 rounding after x q_scale, angle fl32(p * inv_freq),
                            cos/sin and the rotation in FP64, BF16 output); ref.q_vllm, ref.k_vllm (two roundings,
                            BF16 cos/sin)
  local_attention_l00       in.q, in.k BF16 (after qk-prep), in.v BF16 [C,2,128], in.gate BF16 [C,4096], in.positions;
  global_attention_l03      out.a BF16 [C,4096] = bf16(sigmoid(gate) * softmax(q k^T / sqrt(128) + mask) v) in FP64
                            (sliding: keys [i - 2047, i]; full: keys <= i); ref.core_fp64, ref.a_fp64 FP32 (unrounded),
                            ref.a_vllm BF16
  embedding                 in.ids I32 [C]; out.x BF16 [C,6656] = bf16(rms0(e2m1 * e4m3 * G), eps 1e-5) (normalize),
                            out.raw BF16 = bf16(e2m1 * e4m3 * G); ref.x_vllm BF16 (vLLM: the norm of the BF16 value)
  head                      in.x BF16 [C,6656] (final hidden, last 64 rows); out.logits FP32 [C,202048] =
                            20 tanh(m (W x) / 20) in FP64 (CappedF32); ref.logits_vllm (BF16 GEMM, BF16 epilogue)
  ffn_a4_l00                in.h BF16 [C,6656] (pre-FFN norm output), in.input_scale FP32 []; ref.h_quant FP32 = the
                            NVFP4 fake-quantized activation (glref.fake_quant_nvfp4); out.g BF16 [C,39936] =
                            bf16(h_quant @ [gate|up]^T) in FP64; ref.g_vllm BF16
  rope_inv_freq             out.inv_freq FP32 [64] = vLLM's table on the CPU (rotary_embedding/base.py:81-93), theta 5e5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glref  # noqa: E402

BF = torch.bfloat16


def save(out, op, case, tensors, shapes, mode, extra=None):
    from safetensors.torch import save_file

    d = Path(out) / op
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "op": op,
        "shape": json.dumps(shapes),
        "producer": "tools/ref_gl/op_vectors.py @ " + glref.git_commit(),
        "mode": mode,
        **{k: json.dumps(v) if not isinstance(v, str) else v for k, v in (extra or {}).items()},
    }
    path = d / f"{case}.safetensors"
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path), metadata=meta)
    return path


def qk_oracle(q, k, pos, inv_freq, q_scale, eps):
    """The qk-prep contract in FP64: n = x / sqrt(mean x^2 + eps); q1 = bf16(n_q * q_scale), k1 = bf16(n_k); NEOX rotation
    at the angle fl32(f32(p) * inv_freq) with FP64 cos/sin, rounded to BF16."""

    def prep(x, scale):
        x = x.double()
        n = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        x1 = (n * scale).to(BF).double()
        if inv_freq is None:
            return x1.to(BF)
        ang = (pos.float()[:, None] * inv_freq[None, :]).double()
        c, s = ang.cos()[:, None, :], ang.sin()[:, None, :]
        h = x1.shape[-1] // 2
        a, b = x1[..., :h], x1[..., h:]
        return torch.cat((a * c - b * s, b * c + a * s), -1).to(BF)

    return prep(q, q_scale), prep(k, 1.0)


def attention_oracle(q, k, v, gate, pos, window):
    """FP64 GQA attention with the gate; window None = full causal. Returns (core, gated) FP64 [C, Hq*D]."""
    c, hq, d = q.shape
    hkv = k.shape[1]
    rep = hq // hkv
    q, k, v = q.double(), k.double(), v.double()
    allowed = pos[None, :] <= pos[:, None]
    if window is not None:
        allowed &= pos[None, :] >= pos[:, None] - (window - 1)
    bias = torch.zeros(allowed.shape, dtype=torch.float64).masked_fill_(~allowed, float("-inf"))
    core = torch.empty(c, hq, d, dtype=torch.float64)
    for g in range(hkv):
        for c0 in range(0, c, 512):
            qg = q[c0 : c0 + 512, g * rep : (g + 1) * rep].transpose(0, 1)
            s = (qg @ k[:, g].T) / d**0.5 + bias[c0 : c0 + 512]
            core[c0 : c0 + 512, g * rep : (g + 1) * rep] = (torch.softmax(s, -1) @ v[:, g]).transpose(0, 1)
    core = core.reshape(c, hq * d)
    return core, torch.sigmoid(gate.double()) * core


class Capture:
    def __init__(self, layers):
        self.layers, self.t = set(layers), {}

    def __call__(self, kind, layer, **tensors):
        if layer in self.layers or layer == -1:
            for name, t in tensors.items():
                self.t[(kind, layer, name)] = t.detach().clone()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint")
    p.add_argument("--prompt")
    p.add_argument("--case")
    p.add_argument("--out", required=True)
    p.add_argument("--only", default="", help="comma list among qk,local,global,embedding,head,ffn (default all)")
    p.add_argument("--head-rows", type=int, default=64)
    p.add_argument("--inv-freq", action="store_true", help="write ops/rope_inv_freq/theta5e5 and exit")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    glref.set_threads(a.threads)
    written = []
    if a.inv_freq:
        inv = glref.rope_inv_freq(500000.0, 128)
        written.append(
            save(a.out, "rope_inv_freq", "theta5e5", {"out.inv_freq": inv}, {"out.inv_freq": [64]}, "vllm-cpu")
        )
        print(json.dumps([str(w) for w in written]))
        return
    only = set(filter(None, a.only.split(","))) or {"qk", "local", "global", "embedding", "head", "ffn"}
    ck = glref.Checkpoint(a.checkpoint)
    _, ids = glref.load_prompt(a.prompt)
    cap = Capture([0, 3])
    model = glref.Model(ck, "floor", hook=cap)
    n = len(ids)
    idt = torch.tensor(ids)
    need_head = "head" in only
    stop = None if need_head or "global" in only or "qk" in only else 1
    seq = glref.Seq()
    seg = [{"seq": seq, "ids": idt, "pos": torch.arange(n)}]
    if stop is None:
        model.forward(seg)
    else:  # only layer 0 is needed: run it alone
        model.layer(0, model.embed(idt), seg)
    t = cap.t
    pos = torch.arange(n)
    mode = f"in: floor (vLLM eager emulation) on {ck.model_id}; out: fp64 oracle of the Op formula"
    common = {"model": ck.model_id, "prompt": a.case, "tokens": n}
    eps, qs = model.eps, float(torch.tensor(model.qk_scale, dtype=torch.float32))
    inv = glref.rope_inv_freq(500000.0, 128)
    for l, local in ((0, True), (3, False)):
        if local != model.local[l]:
            raise ValueError(f"layer {l} kind")
        if "qk" in only and ("qk", l, "q_in") in t:
            q_in, k_in = t[("qk", l, "q_in")].to(BF), t[("qk", l, "k_in")].to(BF)
            qo, ko = qk_oracle(q_in, k_in, pos, inv if local else None, qs, float(torch.tensor(eps).float()))
            ten = {
                "in.q": q_in,
                "in.k": k_in,
                "in.positions": pos.int(),
                "in.inv_freq": inv if local else torch.empty(0),
                "in.q_scale": torch.tensor(qs, dtype=torch.float32),
                "in.eps": torch.tensor(eps, dtype=torch.float32),
                "out.q": qo,
                "out.k": ko,
                "ref.q_vllm": t[("qk", l, "q_out")].to(BF),
                "ref.k_vllm": t[("qk", l, "k_out")].to(BF),
            }
            shapes = {"q": [128, 32, n], "k": [128, 2, n], "positions": [n], "inv_freq": [64 if local else 0]}
            dq = (qo.float() != ten["ref.q_vllm"].float()).float().mean().item()
            written.append(
                save(a.out, f"qk_prep_l{l:02d}", a.case, ten, shapes, mode, {**common, "frac_q_differs_vllm": dq})
            )
        kind = "local" if local else "global"
        if kind in only and ("attn", l, "q") in t:
            q, k, v = (t[("attn", l, x)].to(BF) for x in ("q", "k", "v"))
            g = t[("attn", l, "gate")].to(BF)
            core, gated = attention_oracle(q, k, v, g, pos, 2048 if local else None)
            ten = {
                "in.q": q,
                "in.k": k,
                "in.v": v,
                "in.gate": g,
                "in.positions": pos.int(),
                "out.a": gated.to(BF),
                "ref.core_fp64": core.float(),
                "ref.a_fp64": gated.float(),
                "ref.a_vllm": t[("gated", l, "out")].to(BF),
            }
            shapes = {"q": [128, 32, n], "k": [128, 2, n], "v": [128, 2, n], "gate": [4096, n], "a": [4096, n]}
            extra = {**common, "window": 2048 if local else None, "v_absmax": float(v.float().abs().max())}
            written.append(save(a.out, f"{kind}_attention_l{l:02d}", a.case, ten, shapes, mode, extra))
    if "embedding" in only:
        name = glref.P + "embed_tokens"
        g_scale = ck.scalar(name + ".weight_scale_2")
        rows = [
            glref.decode_nvfp4(
                ck.rows(name + ".weight", i, i + 1), ck.rows(name + ".weight_scale", i, i + 1), g_scale, torch.float64
            )
            for i in ids
        ]
        e = torch.cat(rows)
        x = e / torch.sqrt(e.pow(2).mean(-1, keepdim=True) + eps)
        e32 = e.float().to(BF).float()
        x_vllm = (e32 * torch.rsqrt(e32.pow(2).mean(-1, keepdim=True) + eps)).to(BF)
        ten = {"in.ids": idt.int(), "out.x": x.to(BF), "out.raw": e.to(BF), "ref.x_vllm": x_vllm}
        shapes = {"ids": [n], "x": [6656, n], "raw": [6656, n]}
        written.append(save(a.out, "embedding", a.case, ten, shapes, mode, {**common, "G": g_scale, "eps": eps}))
    if "ffn" in only and ("ffn", 0, "h") in t:
        h, hq = t[("ffn", 0, "h")].to(BF), t[("ffn", 0, "h_quant")].float()
        b = glref.P + "layers.0.mlp."
        mats = glref.group(ck, [b + "gate_proj", b + "up_proj"], True)
        gout = torch.cat([hq.double() @ m.rows(0, m.n, torch.float64).T for m in mats], -1)
        ten = {
            "in.h": h,
            "in.input_scale": torch.tensor(ck.scalar(b + "gate_proj.input_scale"), dtype=torch.float32),
            "ref.h_quant": hq,
            "out.g": gout.to(BF),
            "ref.g_vllm": t[("ffn", 0, "out")].to(BF),
        }
        shapes = {"h": [6656, n], "g": [39936, n]}
        written.append(save(a.out, "ffn_a4_l00", a.case, ten, shapes, mode, common))
    if need_head:
        r = min(a.head_rows, n)
        x = t[("head", -1, "x")][-r:].to(BF)
        m = glref.Matrix(ck, "lm_head")
        z = torch.empty(r, model.V, dtype=torch.float64)
        zv = torch.empty(r, model.V, dtype=torch.float32)
        for c0 in range(0, model.V, 8192):
            c1 = min(model.V, c0 + 8192)
            w = m.rows(c0, c1, torch.float64)
            z[:, c0:c1] = x.double() @ w.T
            zv[:, c0:c1] = model.softcap(model.r(x.float() @ w.float().T)).float()
        logits = model.cap * torch.tanh(z * model.mult / model.cap)
        ten = {"in.x": x, "out.logits": logits.float(), "ref.logits_vllm": zv}
        shapes = {"x": [6656, r], "logits": [202048, r]}
        extra = {**common, "rows": list(range(n - r, n)), "multiplier": model.mult, "softcap": model.cap}
        written.append(save(a.out, "head", a.case, ten, shapes, mode, extra))
    print(json.dumps([str(w) for w in written]))


if __name__ == "__main__":
    main()
