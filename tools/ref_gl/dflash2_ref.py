# Copyright 2026 Valerio Dolci. Apache License 2.0.
"""Floor reference of the Muse Glimmer 1.5 DFlash2 drafter (vLLM eager emulation), round by round on a greedy sequence.

  dflash2_ref.py --target NVFP4_DIR --draft ASSISTANT_DIR --greedy greedy/<case>.json --out drafter/<case>
                 [--mode floor] [--draft-tokens 15] [--max-rounds N]

Written from vllm/model_executor/models/qwen3_dflash2.py (DFlash2Qwen3DecoderLayer.forward, DFlashGroupedConv and its
CPU path _grouped_conv, _score_edges_reference, CandidateSelector, compute_candidates), qwen3_dflash.py
(DFlashQwen3Attention.forward, precompute_and_store_context_kv, embed_input_ids, the final norm) and the speculators
(dflash/speculator.py: features = concatenated target states, query positions, samples at the mask offsets;
dflash2/speculator.py: _prepare_candidates, _score_candidates, the greedy walk of _selector_walk_kernel).

Rounds: the target is the floor (glref, NVFP4 package) teacher-forced on prompt + generated ids of the floor greedy.
Round r has the anchor at position P (P0 = prompt length; the anchor id is the target's token there), the context is
the target features of positions 0 .. P-1, the block is W = K + 1 ids [anchor, mask x K] at positions P .. P+K; the
drafts d_1 .. d_K are compared with the target's tokens at P+1 .. P+K, a = the accepted prefix, next P = P + a + 1
(greedy verification: the target supplies the token after the accepted ones).
Arithmetic (floor = vLLM eager, BF16 model dtype):
  features   BF16 target block outputs after the layers in dflash_config.target_layer_ids, concatenated in that order
  context    c = bf16(fc . features) (NVFP4 W4A16); n = hidden_norm(c); per layer k|v = bf16(qkv_proj(n)) k and v
             rows; k = k_norm(k) per head; RoPE NEOX theta 5e5 at the context positions (BF16 cos/sin and arithmetic)
  RMSNorm    with weight w (BF16): bf16(bf16(x / sqrt(mean x^2 + eps)) * w); fused add first: r = bf16(x + r)
  block      e = bf16(embed_tokens decoded) of the target (no embed_norm, input_embedding_scale 1); per layer:
             input_layernorm (fused add from the second layer); attention_conv.prepare: coef = bf16(kernel_projection
             . h) as [T, 2 sides, taps, groups], h = conv(h, coef side 0); self_attn: q|k|v = bf16(W4A16), q_norm and
             k_norm per head, RoPE at P .. P+K, attention over the context keys and all W block keys (non-causal),
             scale 1/sqrt(128), FP32 softmax, BF16 output, o_proj; h = conv(attn, coef side 1);
             post_attention_layernorm (fused add); mlp_conv.prepare; mlp (gate|up W4A16, BF16 silu then product, down);
             h = conv(mlp, coef side 1); final norm (fused add)
  conv       per channel c of group g = c // 16, block position p = row % W: FP32 sum of (base[side, 0, c] + coef[g, 0])
             x[row, c] + (base[side, 1, c] + coef[g, 1]) x[row - 1, c] if p >= 1; BF16 output (the CUDA kernel)
  candidates rows 1 .. K of the final hidden; logits = bf16(lm_head . h) of the target head, raw (no multiplier, no
             softcap: the drafter config has neither); the 16 largest, equal logits in increasing id order (a declared
             convention: vLLM does not fix the order of ties, the engine takes the lowest id)
  scores     the CUDA path of vLLM (_score_edges on CUDA tensors, qwen3_dflash2.py:420, the Triton kernel at 346-350):
             hidden = bf16(hidden_projection . h); scores[l, p, c] = fl32(unary[l, c]) + sum over the rank, in FP32, of
             bf16(fl32(pred[l, p]) * fl32(hidden[l])) * succ[l, c] (the product rounded to the codebook dtype, the dot
             product and the sum left in FP32), pred = predecessor_codebook of the anchor (l = 0) or of the candidates
             of step l - 1, succ = successor_codebook of the candidates of step l
  drafts     previous = 0; step l: index = argmax_c scores[l, previous, c], equal scores to the lowest candidate id,
             draft = candidate[l, index], previous = index (temperature 0 walk)
Not emulated: the sliding window of the drafter's layers (2048) is applied to the left of each query only; with the
contexts here (< 2048 positions) it never removes a key. The fused CUDA context writer (FlashInfer) is replaced by the
reference formulas above; the FP32 summation order of the score dot products is the CPU's.
Output DIR: rounds.safetensors (features BF16 [T, 5H], context BF16 [T, H] after fc and context_normed after
hidden_norm; per round anchor_pos, anchor_id, block_ids [W], candidate_ids [K, 16], unary FP32 [K, 16], scores FP32
[K, 16, 16], drafts [K], target_next [K], accepted, final_hidden BF16 [W, H]) and meta.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import glref  # noqa: E402

B16 = torch.bfloat16


def bf(x):
    return x.to(B16).float()


class Drafter:
    def __init__(self, target, draft, width):
        self.t, self.d = target, draft
        cfg = json.loads((Path(draft.path) / "config.json").read_text())
        self.cfg, self.dc = cfg, cfg["dflash_config"]
        self.L, self.H = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.Hq, self.Hkv, self.D = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps, self.window = cfg["rms_norm_eps"], cfg["sliding_window"]
        self.W = width
        self.taps, self.gs = self.dc["conv_kernel_size"], self.dc["conv_group_size"]
        self.groups = self.H // self.gs
        self.inv_freq = glref.rope_inv_freq(cfg["rope_parameters"]["rope_theta"], self.D)
        if self.dc.get("output_multiplier") or self.dc.get("final_logit_softcapping"):
            raise ValueError("drafter config with a candidate multiplier or softcap: not this reference")
        t0 = time.time()
        self.w = {}
        for i in range(self.L):
            b = f"layers.{i}."
            qkv = glref.group(draft, [b + "self_attn." + m for m in ("q_proj", "k_proj", "v_proj")], True)
            self.w[b + "qkv"] = torch.cat([m.rows(0, m.n, torch.float32) for m in qkv])
            self.w[b + "o"] = self._mat(b + "self_attn.o_proj")
            gu = glref.group(draft, [b + "mlp.gate_proj", b + "mlp.up_proj"], True)
            self.w[b + "gu"] = torch.cat([m.rows(0, m.n, torch.float32) for m in gu])
            self.w[b + "down"] = self._mat(b + "mlp.down_proj")
            for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
                self.w[b + n] = draft.get(b + n + ".weight").float()
            for conv in ("attention_conv", "mlp_conv"):
                self.w[b + conv + ".base"] = draft.get(b + conv + ".base_kernel").float()
                self.w[b + conv + ".proj"] = draft.get(b + conv + ".kernel_projection.weight").float()
        self.w["fc"] = self._mat("fc")
        for n in ("hidden_norm", "norm"):
            self.w[n] = draft.get(n + ".weight").float()
        cs = "candidate_selector."
        self.w["hidden_projection"] = draft.get(cs + "hidden_projection.weight").float()
        self.w["pred"] = draft.get(cs + "predecessor_codebook")
        self.w["succ"] = draft.get(cs + "successor_codebook")
        head = glref.Matrix(target, "lm_head")
        self.w["head"] = head.rows(0, head.n, torch.float32)
        self.load_s = time.time() - t0

    def _mat(self, prefix):
        m = glref.Matrix(self.d, prefix)
        return m.rows(0, m.n, torch.float32)

    def lin(self, x, w):
        return bf(x @ w.T)

    def norm(self, x, w):
        return bf(bf(glref.rms(x, self.eps)) * w)

    def rope(self, x, pos):
        ang = pos.float()[:, None] * self.inv_freq[None, :]
        cos, sin = ang.cos().to(B16)[:, None, :], ang.sin().to(B16)[:, None, :]
        h = self.D // 2
        x1, x2 = x[..., :h].to(B16), x[..., h:].to(B16)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).float()

    def heads_norm(self, x, w, n):
        return self.norm(x.reshape(x.shape[0], n, self.D), w)

    def context(self, features, pos):
        """Context k, v per layer for target features [T, 5H] BF16 at positions pos."""
        c = self.lin(features, self.w["fc"])
        n = self.norm(c, self.w["hidden_norm"])
        kv = []
        for i in range(self.L):
            b = f"layers.{i}."
            qkv = self.lin(n, self.w[b + "qkv"])
            k = qkv[:, self.Hq * self.D : (self.Hq + self.Hkv) * self.D]
            v = qkv[:, (self.Hq + self.Hkv) * self.D :]
            k = self.rope(self.heads_norm(k, self.w[b + "self_attn.k_norm"], self.Hkv), pos)
            kv.append((k, v.reshape(-1, self.Hkv, self.D)))
        return c, n, kv

    def conv(self, x, delta, base):
        """delta [T, taps, groups], base [taps, H]: the CUDA kernel's FP32 sum, BF16 output."""
        t = x.shape[0]
        xb = x.view(t, self.groups, self.gs)
        coef = base.view(self.taps, self.groups, self.gs)[None] + delta[..., None]  # [T, taps, groups, gs]
        out = coef[:, 0] * xb
        pos = torch.arange(t) % self.W
        for tap in range(1, self.taps):
            shifted = F.pad(xb[:-tap], (0, 0, 0, 0, tap, 0))
            out = out + coef[:, tap] * shifted * (pos >= tap).view(-1, 1, 1).float()
        return bf(out.reshape(t, self.H))

    def attention(self, i, h, pos, ctx_pos, ctx_kv):
        b = f"layers.{i}."
        t = h.shape[0]
        qkv = self.lin(h, self.w[b + "qkv"])
        q = qkv[:, : self.Hq * self.D]
        k = qkv[:, self.Hq * self.D : (self.Hq + self.Hkv) * self.D]
        v = qkv[:, (self.Hq + self.Hkv) * self.D :].reshape(t, self.Hkv, self.D)
        q = self.rope(self.heads_norm(q, self.w[b + "self_attn.q_norm"], self.Hq), pos)
        k = self.rope(self.heads_norm(k, self.w[b + "self_attn.k_norm"], self.Hkv), pos)
        kc, vc = ctx_kv[i]
        keys, vals = torch.cat([kc, k]), torch.cat([vc, v])
        kpos = torch.cat([ctx_pos, pos])
        allowed = kpos[None, :] >= pos[:, None] - (self.window - 1)  # non-causal; window to the left only
        bias = torch.zeros(allowed.shape).masked_fill_(~allowed, float("-inf"))
        rep = self.Hq // self.Hkv
        out = torch.empty(t, self.Hq, self.D)
        for g in range(self.Hkv):
            qg = q[:, g * rep : (g + 1) * rep].transpose(0, 1)
            s = (qg @ keys[:, g].T) * (self.D**-0.5) + bias
            out[:, g * rep : (g + 1) * rep] = (torch.softmax(s, -1) @ vals[:, g]).transpose(0, 1)
        return self.lin(bf(out.reshape(t, -1)), self.w[b + "o"])

    def block(self, emb, pos, ctx_pos, ctx_kv):
        h, residual = emb, None
        for i in range(self.L):
            b = f"layers.{i}."
            if residual is None:
                residual = h
            else:
                residual = bf(h + residual)
            h = self.norm(residual, self.w[b + "input_layernorm"])
            coef = self.lin(h, self.w[b + "attention_conv.proj"]).view(-1, 2, self.taps, self.groups)
            h = self.conv(h, coef[:, 0], self.w[b + "attention_conv.base"][0])
            h = self.attention(i, h, pos, ctx_pos, ctx_kv)
            h = self.conv(h, coef[:, 1], self.w[b + "attention_conv.base"][1])
            residual = bf(h + residual)
            h = self.norm(residual, self.w[b + "post_attention_layernorm"])
            coef = self.lin(h, self.w[b + "mlp_conv.proj"]).view(-1, 2, self.taps, self.groups)
            h = self.conv(h, coef[:, 0], self.w[b + "mlp_conv.base"][0])
            g = self.lin(h, self.w[b + "gu"])
            f = g.shape[1] // 2
            h = self.lin(bf(bf(F.silu(g[:, :f])) * g[:, f:]), self.w[b + "down"])
            h = self.conv(h, coef[:, 1], self.w[b + "mlp_conv.base"][1])
        return self.norm(bf(h + residual), self.w["norm"])

    def select(self, hidden, anchor_id):
        """Candidates, unary logits, scores and the greedy walk for the K sampled rows of the final hidden."""
        top_k = self.dc["selector_top_k"]
        logits = self.lin(hidden, self.w["head"])
        # the 16 largest; a stable sort keeps equal logits in increasing id order (also at the 16th place)
        cand = torch.sort(-logits, dim=-1, stable=True).indices[:, :top_k]
        unary = logits.gather(-1, cand)
        hp = self.lin(hidden, self.w["hidden_projection"])
        pred_ids = torch.cat([torch.full((1, top_k), anchor_id, dtype=torch.long), cand[:-1]])
        pred, succ = self.w["pred"][pred_ids].float(), self.w["succ"][cand].float()  # [K, 16, rank]
        weighted = bf(pred * hp[:, None, :])  # qwen3_dflash2.py:346-347: FP32 product, rounded to the codebook dtype
        edge = torch.einsum("lpr,lcr->lpc", weighted, succ)  # :347 tl.dot, FP32 accumulation and result
        scores = unary[:, None, :] + edge  # :350 FP32 sum
        drafts, prev = [], 0
        for step in range(scores.shape[0]):
            row = scores[step, prev]
            tied = (row == row.max()).nonzero().flatten()
            idx = int(tied[torch.argmin(cand[step, tied])])  # equal scores: the lowest candidate id
            drafts.append(int(cand[step, idx]))
            prev = idx
        return cand, unary, scores, drafts


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--target", required=True, help="NVFP4 target package")
    p.add_argument("--draft", required=True, help="DFlash2 drafter directory")
    p.add_argument("--greedy", required=True, help="greedy/<case>.json (its floor entry)")
    p.add_argument("--out", required=True)
    p.add_argument("--draft-tokens", type=int, default=15, help="K; the block width is K + 1")
    p.add_argument("--max-rounds", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args()
    glref.set_threads(a.threads)
    rec = json.loads(Path(a.greedy).read_text())
    g = rec["floor"]
    seq = [int(x) for x in g["prompt_ids"] + g["generated_ids"]]
    t0n = len(g["prompt_ids"])
    tgt = glref.Checkpoint(a.target)
    drf = glref.Checkpoint(a.draft)
    K, W = a.draft_tokens, a.draft_tokens + 1
    dr = Drafter(tgt, drf, W)
    layers = dr.dc["target_layer_ids"]
    t1 = time.time()
    model = glref.Model(tgt, "floor")
    n = len(seq)
    idt = torch.tensor(seq)
    res = model.forward(
        [{"seq": glref.Seq(), "ids": idt, "pos": torch.arange(n)}], [f"L{i:02d}" for i in layers], list(range(n))
    )
    features = torch.cat([res["taps"][f"L{i:02d}"] for i in layers], -1)  # BF16 values [n, 5H]
    tf_argmax = res["logits"].argmax(-1)
    tf_mismatch = int((tf_argmax[t0n - 1 : n - 1] != idt[t0n:]).sum())
    target_s = time.time() - t1
    ctx_c, ctx_n, ctx_kv_all = dr.context(features, torch.arange(n))
    mask = dr.dc["mask_token_id"]
    emb_name = glref.P + "embed_tokens"
    ws2 = tgt.scalar(emb_name + ".weight_scale_2")

    def embed(ids):
        rows = [
            glref.decode_nvfp4(
                tgt.rows(emb_name + ".weight", i, i + 1),
                tgt.rows(emb_name + ".weight_scale", i, i + 1),
                ws2,
                torch.float32,
            )
            for i in ids
        ]
        return bf(torch.cat(rows))

    mask_emb = embed([mask])
    rounds = []
    P = t0n
    t2 = time.time()
    while P + 1 < n and (not a.max_rounds or len(rounds) < a.max_rounds):
        pos = torch.arange(P, P + W)
        emb = torch.cat([embed([seq[P]]), mask_emb.expand(K, -1)])
        ctx_pos = torch.arange(P)
        ctx_kv = [(k[:P], v[:P]) for k, v in ctx_kv_all]
        hidden = dr.block(emb, pos, ctx_pos, ctx_kv)
        cand, unary, scores, drafts = dr.select(hidden[1:], seq[P])
        nxt = seq[P + 1 : P + 1 + K]
        acc = 0
        while acc < len(nxt) and drafts[acc] == nxt[acc]:
            acc += 1
        rounds.append(
            {
                "anchor_pos": P,
                "anchor_id": seq[P],
                "block_ids": [seq[P]] + [mask] * K,
                "candidate_ids": cand,
                "unary": unary.float(),
                "scores": scores,
                "drafts": drafts,
                "target_next": nxt + [-1] * (K - len(nxt)),
                "accepted": acc,
                "final_hidden": hidden.to(B16),
            }
        )
        print(f"round {len(rounds)} P {P} accepted {acc} drafts {drafts[:6]}... target {nxt[:6]}...", flush=True)
        P = P + acc + 1
    rounds_s = time.time() - t2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file

    st = {
        "features": features.to(B16),
        "context": ctx_c.to(B16),
        "context_normed": ctx_n.to(B16),
        "sequence": idt,
        "anchor_pos": torch.tensor([r["anchor_pos"] for r in rounds]),
        "anchor_id": torch.tensor([r["anchor_id"] for r in rounds]),
        "block_ids": torch.tensor([r["block_ids"] for r in rounds]),
        "candidate_ids": torch.stack([r["candidate_ids"] for r in rounds]),
        "unary": torch.stack([r["unary"] for r in rounds]),
        "scores": torch.stack([r["scores"] for r in rounds]),
        "drafts": torch.tensor([r["drafts"] for r in rounds]),
        "target_next": torch.tensor([r["target_next"] for r in rounds]),
        "accepted": torch.tensor([r["accepted"] for r in rounds]),
        "final_hidden": torch.stack([r["final_hidden"] for r in rounds]),
    }
    save_file({k: v.contiguous() for k, v in st.items()}, str(out / "rounds.safetensors"))
    acc = [r["accepted"] for r in rounds]
    meta = {
        "producer": "gl-dflash2-floor",
        "case": rec["id"],
        "greedy": str(a.greedy),
        "target": tgt.model_id,
        "draft": drf.model_id,
        "draft_tokens_K": K,
        "block_width_W": W,
        "mask_token_id": mask,
        "target_layer_ids": layers,
        "prompt_tokens": t0n,
        "sequence_tokens": n,
        "rounds": len(rounds),
        "accepted_mean": sum(acc) / len(acc),
        "tokens_per_round": (sum(acc) + len(acc)) / len(acc),
        "teacher_forced_argmax_mismatch": tf_mismatch,
        "timing_s": {"load": round(dr.load_s, 1), "target": round(target_s, 1), "rounds": round(rounds_s, 1)},
        "script": "tools/ref_gl/dflash2_ref.py @ " + glref.git_commit(),
        "env": glref.env_info(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(
        json.dumps(
            {
                k: meta[k]
                for k in ("case", "rounds", "accepted_mean", "tokens_per_round", "teacher_forced_argmax_mismatch")
            }
        )
    )


if __name__ == "__main__":
    main()
