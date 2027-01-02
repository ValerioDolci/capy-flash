# Qwen4Exp model reference

This reference defines the mathematics of `Qwen4ExpForCausalLM` (`qwen4_exp_text`), the
architecture of [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
(`Qwen4ExpForConditionalGeneration`). It is not an instance of the Qwen3.5 architecture:
hyper-connection residual streams, Qwen Sparse Attention (QSA) and the n-gram PLE embedding change
the block and state mathematics.

**Status in this tree:** the configuration is interpreted (`models/qwen3_5/config.{h,cpp}`,
`Architecture::Qwen4Exp`), the ModelOpt NVFP4 checkpoint converts (`tools/convert/qwen4_exp.py`,
recipes `qwen3_8_flash_next_nvfp4` and `qwen3_8_flash_next_nvfp4_dense`) and the artifact loads and
binds (`load/text.cpp` `bind_qwen4_text`/`bind_qwen4_mtp`); see [Artifact and loading](#artifact-and-loading).
Text executes at one device (`--tp 1`) and at two (`--tp 2`): chunked Prefill, CausalScoring and
ordinary decode with CUDA Graphs, and MTP speculative decoding (`--spec mtp --draft-tokens K`,
K = 1..5, full-vocabulary proposal; at tp 2 with the offload or the resident expert backend); see
[Execution](#execution). DFlash and a trimmed proposal head are refused. This reference
and its artifact
naming come from giveen/ninfer-ext (Apache-2.0), which executes the architecture.

The same mathematics with a [dense FFN](#dense-ffn) in place of the sparse MoE, and optionally
without PLE, serves dense checkpoints of this architecture at any hidden width. Their execution is
validated on synthetic checkpoints against the FP64 oracle (`tools/ref_q4/synthetic.sh`, see
[tools](../../tools/README.md)).

The Transformers classes `Qwen4ForConditionalGeneration`/`Qwen4ForCausalLM` (`qwen4`: dense FFN, no PLE)
and `Qwen4MoeForConditionalGeneration`/`Qwen4MoeForCausalLM` (`qwen4_moe`) compute this mathematics and
save the same tensor names; their configs name the QSA blocks `indexed_attention`, and their default
indexers (16 heads of 256 dense, 4 of 256 MoE) are wider than the engine's (at most 4 heads of 128,
`kQsaIndexKeyDim`). The converter accepts the four class names and writes the same Qwen4Exp artifact.
`tools/ref_q4/ref_dump.py --impl official` runs such a class as a reference, and `tools/ref_q4/day0.sh`
checks a release from its config and safetensors headers before its weights are downloaded.

The upstream authorities are:
- Transformers `models/qwen4_exp` for Text (`models/qwen4` and `models/qwen4_moe` inherit it);
- SGLang `qwen4_exp_mtp.py` for MTP, because Transformers ignores `mtp.*`.

Shared pieces keep their [Qwen3.5 reference](qwen3_5-model.md) definitions:
- GDN recurrence;
- gated GQA;
- interleaved MRoPE;
- Vision tower and multimodal positions;
- tokenizer and frontend semantics, with the `ignore_merges` tokenizer and the compact chat format of
  the Qwen4 templates ([vocabulary and frontend resources](qwen3_5-model.md#vocabulary-and-frontend-resources)).

This document lists only what differs.

## Configuration

| Quantity | Qwen3.8-Flash-Next |
|---|---:|
| Hidden width H / hyper-connection streams hc / wide width hc·H | 2560 / 4 / 10240 |
| Text layers; GDN / QSA attention | 48; 36 / 12 (every fourth layer is attention) |
| Q heads / KV heads / head dimension; rotary dimensions | 24 / 2 / 256; 64 |
| QSA indexer heads / key heads / head dimension; budget / block | 4 / 1 / 128; 2048 / 4 |
| GDN key / value heads, head dimensions, conv width | 16 / 48, 128 / 128, 4 |
| Routed experts / selected / expert width; shared width | 512 / 10 / 640; 640 |
| HC low rank | 320 |
| PLE layer (one-indexed `ple_layer_ids`) | 2, i.e. block index 1 |
| N-gram size / heads per n-gram / row width / table rows | 3 / 8 / 160 / 320,001,536 |
| Vocabulary; position capacity | 248,320; 262,144 |

Other fixed values:
- `rms_norm_eps=1e-6`
- `rope_theta=1e7`
- `mrope_section=[11,11,10]`
- `output_gate_type=sigmoid`
- `norm_topk_prob=true`
- `seed=1234`
- `eos_token_id=248044`

Embedding and output head are untied, and there is no final RMSNorm: the output mixer feeds the
head directly.

Read from the configuration rather than fixed: the hidden width H (a multiple of 8), the HC low
rank (from the shape of the mixer weights), the FFN (the MoE fields, or `intermediate_size` alone
for a [dense FFN](#dense-ffn)), the PLE (`ple_layer_ids` empty or absent: no n-gram embedding and
no n-gram field is read; at most one PLE layer) and the GDN output gate (`output_gate_type`).

The BF16 checkpoint holds about 180B parameters, of which about 121B are routed experts and 51.2B
are the n-gram table.

## Norms

- `offset_rmsnorm(x, w) = x / rms(x) * (1 + w)`. It is used by attention Q/K norms, the indexer
  norms, HC norms, PLE norms and the MTP pre-fc norms.
- A **grouped** offset RMSNorm computes the RMS separately over each contiguous H-wide stream of a
  wide vector and then applies the hc·H-wide weight.
- The GDN output norm is `w * x / rms(x) * act(z)` with a plain (not offset) weight, and
  `act` set by `output_gate_type`: sigmoid in Flash-Next, SiLU (the Qwen3.5 choice) for `silu`.

## Hyper-connection residual

The residual is a wide vector `R` of hc streams, each H wide. Embedding initializes every stream
with the token embedding (`R = [e, e, e, e]`).

Each block has two HC mixers, one around the mixer and one around the MoE. Each mixer computes:

```text
n      = grouped_offset_rmsnorm(R, hc_norm)                         # [hc·H]
m      = sigmoid(W_up · silu(W_down · n / hc))                      # [hc·H], W_down: [r, hc·H], low rank r = 320
x      = mean_s(m_s ⊙ n_s)                                          # block input, [H]
inject = 2 · sigmoid(W_inject · n / hc)                             # [hc]
y      = block(x)                                                   # [H]
R      = R + [inject_s · y for each stream s]
```

The final `hyper_connection_mixer` has no inject weight. Its `x` is the Text hidden state that
goes to `lm_head`.

HC is per token and has no recurrent state. The wide residual is the continuation hidden that MTP
consumes.

## Block

```text
if block has PLE:  R = R + PLE(R, tokens)
x, inj = HC_attn(R);  R = R + inj ⊗ mixer(x)        # GDN or QSA gated attention
x, inj = HC_mlp(R);   R = R + inj ⊗ FFN(x)           # SparseMoE, or the dense FFN
```

**GDN** is the Qwen3.5 formulation:
- `in_proj_qkv` feeds a causal depthwise conv (kernel 4) followed by SiLU;
- Q and K are L2-normalized, and Q is additionally scaled by `1/sqrt(128)`;
- each key head serves three consecutive value heads (`repeat_interleave`);
- `β = sigmoid(b)` and `g = -exp(A_log) · softplus(a + dt_bias)`;
- the delta-rule recurrence runs over `[Dk,Dv]` state per value head;
- the output passes through the gated norm with the `z` gate, then `out_proj`.

**Sparse MoE**, with E = 512 routed experts and K = 10 selected:

```text
router_probs   = softmax(W_router x)
(values, ids)  = topk(router_probs, K)
routing_weight = values / sum(values)
y_e    = W_down[e](SiLU(W_gate[e] x) * (W_up[e] x))
shared = W_shared_down(SiLU(W_shared_gate x) * (W_shared_up x))
y      = sum(routing_weight[e] * y_e for e in ids) + sigmoid(W_shared_score x) * shared
```

The fused `gate_up_proj` rows of an expert are gate first, then up. The shared expert always runs
and is outside the top-K; logical expert id e identifies router row e and its expert matrices.

## Dense FFN

A configuration with `intermediate_size` and no MoE field has a dense FFN in every Text block and
in the MTP layer: the Qwen3.5 SwiGLU MLP ([Qwen3.5 reference](qwen3_5-model.md#text-block-mathematics);
checkpoint `mlp.{gate,up,down}_proj`, logical `mlp/gate`, `mlp/up`, `mlp/down`). Everything else in
this reference is unchanged. A dense model has no expert table, slot pool, offload backend or
expert threads. Elastic KV is refused, because it trades KV pages for expert slots, so a dense
model is served without `--profile flash-next` (which turns elastic KV on).

## Qwen Sparse Attention

The attention projections are unchanged from Qwen3.5:
- `q_proj` emits `[q_h, gate_h]` per head;
- offset-RMSNorm is applied to Q and K;
- partial interleaved MRoPE covers the first 64 dimensions;
- the output is `o_proj((softmax(qKᵀ/16)V) ⊙ sigmoid(gate))`.

QSA restricts which cached keys each query may see.

The indexer computes `index_qk_proj(x)`, giving `[heads·dim | dim]` (`[4·128 | 128]` in
Flash-Next): the query heads and one raw key. The engine implements 1 to 16 heads of 128 or 256
(the official Qwen4 configuration defaults are 16 × 256 dense and 4 × 256 MoE).
- **Raw key:** one per token, with no norm and no RoPE, kept until its block of 4 is complete.
- **Query heads:** offset-RMSNorm, then RoPE on their first 64 dimensions at the query position.

For a query that sees cache indices `[0, n)`:

```text
blocks  = floor(n / 4); block b covers indices [4b, 4b+4)
k̄_b    = RoPE(offset_rmsnorm(mean(raw_key[4b .. 4b+3]), k_layernorm), position(4b))
score_b = Σ_heads relu(q_h · k̄_b) / sqrt(dim)
keep    = min(512, blocks) blocks with the largest scores
visible = tokens of kept blocks ∪ tail [4·blocks, n)
```

Selection width is at most `2048 + 3` tokens. While `n ≤ 2051`, every token is visible and QSA
equals dense causal attention; beyond that, decode attention cost stays constant.

- **Positions:** pooled keys use the three-axis position of the block's first token.
- **Ties:** the oracle breaks exact score ties toward the lower block index. Production selection
  is qualified against the oracle with an explicit near-tie allowance.
- **Dtypes:** upstream stores raw keys and pooled means in the activation dtype. That is a private
  staging choice, not a semantic boundary.

## PLE n-gram embedding

PLE runs once, before block 1's attention mixer.

**N-gram rows.** For the token at position p and n-gram size n ∈ {2, 3}, the context token at
distance s is:
- `t[p-s]` when none of `t[p-s .. p-1]` is EOS;
- EOS otherwise.

An EOS therefore restarts every window, exactly like sequence start, where the two-token history
is EOS-filled. Head j of n-gram n uses row:

```text
mixed_n = XOR_{k<n} (ctx_k · m_k)            # signed 64-bit; products stay below 2^63
row_j   = mixed_n mod P_j + offset_j
```

The rows use these constants:
- **Multipliers** `m = [23703573157769, 20109073645365, 8052911324071]`. They are derived from
  the seed by SplitMix64 and also stored as the `layer_multipliers` buffer.
- **Moduli** `P_j`: the 16 consecutive primes after `ngram_vocab_size_base − 1`, from 20,000,003
  to 20,000,171.
- **Offsets:** their running sum.

The table has `320,001,536 × 160` rows, split in the checkpoint into 128 shards of 2,500,012 rows.
The 16 gathered rows are concatenated, 2-gram heads first, into the 2560-wide embedding `E`.

**Injection.** With `R` the wide residual entering the block:

```text
k_s  = grouped_offset_rmsnorm(key_proj · E, norm_key)_s            # key_proj: [hc·H, 2560]
v    = value_proj · E                                              # [H]
q_s  = grouped_offset_rmsnorm(R, norm_query)_s
g_s  = (k_s · q_s) / sqrt(H);  g_s = sign(g_s) · sqrt(max(|g_s|, 1e-6))
u    = [sigmoid(g_s) · v for each s]                               # [hc·H]
c    = grouped_offset_rmsnorm(u, norm_conv)
R    = R + u + silu(depthwise_conv(c; kernel 4, dilation 3))
```

**State.** The convolution is causal with dilation 3, so its state is the previous nine `c`
vectors (9 × 10240). Together with the two-token n-gram history, this is new per-sequence
recurrent state beside the GDN state.

## MTP

The single MTP layer is a full QSA block with its own KV and indexer-key planes and no PLE. It
consumes the **wide** residual `R_t`, not a mixed or normalized hidden state. The token-shift
alignment is the [Qwen3.5 one](qwen3_5-model.md#prefill-decode-and-mtp): hidden states and
positions stay in place while tokens shift by one.

```text
e   = fc_embedding · offset_rmsnorm(embed(x_(t+1)), pre_fc_norm_embedding)       # [H]
h   = offset_rmsnorm(R_t, pre_fc_norm_hidden)     # one RMS over all hc·H values, not grouped
R'  = [fc_hidden · h_s + e for each stream s]
R'  = QSA_block(R')                                # HC mixers, QSA attention, 512×top-10 MoE
logits = lm_head(mtp.hyper_connection_mixer(R'))
```

`R'` is the draft continuation hidden for recursive proposals. The draft MoE uses its own expert
banks (`mtp.layers.0.mlp.*`).

## Vision

The tower has the Qwen3.5 geometry (depth 27, width 1152, patch 16, merge 2). Its merger emits
H-wide columns (2560 for Flash-Next, 2048 for Qwen4-35B-A3B), which replace placeholder embeddings
before the embedding is repeated into the hc streams. PLE hashes the placeholder token IDs
themselves. The Flash-Next recipes store the tower Q8, the merger output included.

## Per-sequence state

Per sequence, State holds:
- GDN conv and recurrent state (as Qwen3.5);
- PLE conv history (9 × 10240) and n-gram token history (2);
- attention K/V plus the indexer's pooled block keys for each of the 12 attention layers and the
  MTP layer, and the raw indexer keys of the last 32 positions;
- the wide continuation hidden (10240).

## Artifact and loading

Logical parameters (converter `tools/convert/qwen4_exp.py`, binder `load/text.cpp`; names follow
ninfer-ext, so its `qwen3_8_flash_next_nvfp4` artifact binds here as well):

| Logical parameter | Source | Residency |
|---|---|---|
| `text/token_embedding`, `text/output_head` | `embed_tokens`, `lm_head` | device (embedding HostMapped with `--embedding-host`) |
| `text/hc_head/{norm,down,up}` | `hyper_connection_mixer.*` | device |
| `text/layers/<i>/{attn_hc,ffn_hc}/{norm,down,up,inject}` | `{attn,mlp}_hyper_connection.*` | device |
| `text/layers/<i>/attention/*` (+ `indexer_{query,key,query_norm,key_norm}`) | `self_attn.*` | device |
| `text/layers/<i>/gdn/*` | `linear_attn.*` | device |
| `text/layers/<i>/moe/{router,shared_score,shared/*}` | `mlp.{gate,shared_expert_gate,shared_expert}` | device |
| `text/layers/<i>/moe/experts/<e>/{gate,up,down}` | `mlp.experts.<e>.*_proj` | **HostMapped** stacked banks |
| `text/layers/<ple>/ple/table` | `ple.ple_embedding.ngram_embedding.shard_*` + `weight_scale` | **HostFile** (read-only mapping) |
| `text/layers/<ple>/ple/{key,value,*_norm,convolution}` | `ple.*` | device |
| `mtp/{embedding_norm,hidden_norm,embedding_projection,hidden_projection}`, `mtp/hc_head/*`, `mtp/layers/0/*` | `mtp.*` | as the Text roles |

Routed experts: each layer's gate/up projections (expert-major: gate then up of expert 0, then
expert 1, ...) form one NVFP4 parent `[E*2*I, H]` and the down projections one parent `[E*H, I]`.
Both are stacked planes (tensor object `divisors` = `2E` and `E`): every source matrix keeps its own
ModelOpt divisor, and an expert is a fixed row range of each bank, i.e. three contiguous byte spans
per bank (codes, swizzled scales, divisor words; `models::qwen3_5::routed_expert_spans`). One
Flash-Next expert is 2,764,800 bytes of codes and scales plus 12 divisor bytes. The Text experts
keep the checkpoint's codes, scales, weight divisors and per-matrix activation divisors
(`import_encoded`, AllowA4); the MTP experts (block FP8 in the checkpoint) are re-encoded by
`nvfp4_mse_stacked` with one divisor per matrix (A16Only). The Qwen4Exp shard rule places every
bank `ShardAxis::HostMapped`: one page-locked allocation (2 MiB pages when available) that every
device reads over PCIe and an expert cache copies from; 48 x 512 + 512 experts take 64.6 GiB.

**Page-locked limit (v0.7 pinned fallback).** Windows WDDM (also under WSL2) caps page-locked memory at about half the
RAM, below that allocation. With `--host-pinned-max-gib G` (`EngineOptions::host_pinned_max_bytes`,
`NINFER_HOST_PINNED_MAX_GIB`), or when the whole page-locked allocation fails, the materializer
(`artifact/host_residency.h`) keeps the embedding and the banks of the most important layers page-locked and puts the
rest in pageable memory, both banks of a layer together. Order (`qwen4_layer_profile.h`): the last 12 Text layers (the
prompt lends them as streaming ring and workspace), the MTP layer, then the other Text layers by the slot-profile
weight. A pageable layer is read in place by the CPU executor; the expert cache fills its slots through a pinned
staging ring per GPU (`ExpertCache`, 128 MiB, `NINFER_HOST_STAGING_MIB`; a slot is reused once its batch's event
completed); prefill chunks do not stream it (residents on the GPU, the rest on the CPU, as without streaming); the miss
split is turned off, and the mapped backend refuses to start. A pageable layer inside the lent range
turns streaming (ring) or the lent prompt workspace off. When everything fits, the plan's single allocation and offsets
are used unchanged.

At `--tp 2` the dense parameters split by heads, the routed experts stay one host-mapped copy
partitioned by expert ID at run time, the hyper-connections, router, indexer and PLE are
replicated, and the shared expert alternates between
the ranks by block: [Two-GPU tensor parallelism §13](tensor-parallel.md#13-qwen4exp-qwen38-flash-next-at-tp-2).

The n-gram table stays in the artifact file: `Residency::HostFile` maps its object ranges
read-only (`MADV_RANDOM`, crossing `.part` files as several segments); host code gathers rows from
`Model::file_weight(...).mapped`. Its format is `fp8_e4m3fn_row_bf16` with the checkpoint's single
BF16 multiplier repeated on every row.

Dense projections: the `qwen3_8_flash_next_nvfp4` recipe stores them Q8 with a Q6 head (ninfer-ext's
choice); `qwen3_8_flash_next_nvfp4_dense` stores the attention and GDN projections, the shared
expert and the output head as NVFP4 (`nvfp4_mse`, A16Only) and keeps hyper-connections, the
indexer, the PLE projections and the MTP stem Q8. Routers, shared-expert gates, norms and vectors
stay direct.

Dense checkpoints convert with the Qwen3.5 dense MLP naming, MTP layer included. The recipes
`qwen4_bf16`, `qwen4_bf16_hcq8` and `qwen4_nvfp4` ([weight conversion](../weight-conversion.md))
are for correctness work on new geometries; `tools/capy_flash/gen_synthetic.py --ffn dense` writes
such checkpoints.

### Quantizing from BF16

A new dense 27B ships as BF16/FP8; third-party quantizations come days later. The recipes
`qwen3_8_27b_bf16_nvfp4_rtn(_all)` (Qwen3.5 dense mathematics) and `qwen4_nvfp4_rtn_all`
(Qwen4Exp dense) quantize the BF16 checkpoint alone by round-to-nearest, with no calibration:
NVFP4 runs A16Only, FP8 rows AllowA8.

| recipe | layout | measured on Qwen3.8-27B, two GPUs |
|---|---|---|
| `…_rtn` | MLP NVFP4 in the first 7/8 of the layers; the other projections, head and embedding FP8 rows (the `qwen3_8_27b_nvfp4` layout) | GSM8K (330) 0.973, MMLU-Pro (252) 0.806, against the QUASAR artifact's 0.961 and 0.782 (paired b/c 2/6, p 0.29; 6/12, p 0.24). 21.3 GB against 17.2 GB: it starts at `--kv-capacity 262144`, not the profile's 327680; decode 13 % slower, prefill 2x slower (A16 NVFP4, FP8 attention and GDN) |
| `…_rtn_all` | every attention, GDN and MLP projection NVFP4, FP8 head and embedding (the QUASAR artifact's layout) | converted (17.25 GB), not evaluated |

Same check, one GPU: a 3-bit grouped RTN body in the GSQ artifact's layout lost 8 points of GSM8K
and 23 of MMLU-Pro against GSQ (p < 1e-4), so a one-GPU 27B needs a calibrated or post-trained
3-bit quantization, not RTN. Conversion runs on the CPU with less than 1 GiB of RAM: 14-20 minutes
for the NVFP4 layouts of a 27B (about 32 s per 10⁹ NVFP4 weights, 57 s per 10⁹ FP8 weights).

```bash
OMP_NUM_THREADS=8 python -m tools.convert --model /path/to/qwen3.8-27b-bf16 --recipe qwen3_8_27b_bf16_nvfp4_rtn \
  --components text,vision,mtp --proposal --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --device cpu --out /path/to/model.ninfer
```

For a dense Qwen4 checkpoint the recipe is `qwen4_nvfp4_rtn_all`; the proposal head and the
chat template follow what the release's serving needs.

**Routed experts from BF16.** The expert Ops are W4A4: their activations are quantized against one
divisor per layer and input, which ModelOpt calibrates on data (`input_scale`) and a BF16 release
does not carry. `qwen4_moe_nvfp4` (and the Flash-Next recipes, given 16-bit experts) quantize the
routed experts by `nvfp4_mse_stacked` and set the divisors from the weights alone
(`official_recipes._data_free_divisors`), divisor = 2688 / range with range = 16 x a scale of the input:
for x (gate/up) `max |1 + w|` of the block's `ffn_hc` norm (x mixes RMS-normalized streams), for h
(down) the largest `||W_gate,j * c|| ||W_up,j * c||` over the layer's experts and rows, `c_i = max_s |1
+ w_s,i|`. The W4A4 error is flat while the range lies between the largest activation and ~64x it; on
Flash-Next's 48 layers these ranges are 6-30x (x) and 4-30x (h) ModelOpt's calibrated ones, and 9x and
3x the largest MTP-layer activations measured on the real model. Strict bounds are no use here (the
Cauchy-Schwarz bound on h is 2,000-23,000x the calibrated range). The quality of the result is measured
on the released model, as for any NVFP4 artifact (lower precision than the BF16 checkpoint).

The light quality check that compares an artifact with a reference artifact: GSM8K `--limit 330`
and MMLU-Pro `--limit 18` (252), think on, greedy, 8192 output tokens, one request at a time, paired
per question (exact McNemar), plus `ninfer-perplexity --quick`. About one hour of both GPUs per
artifact.

## Execution

`execution/text_forward.h` (one template for execution and startup workspace sizing, at one
device or over the two ranks of `--tp 2`; its members by responsibility in
`execution/text_forward/`, instantiated for both uses in `execution/text_forward.cpp`; the
Program-owned inputs and taps in `execution/forward_runtime.h`), entry points in
`execution/text_forward_context.cpp` (one function per call over the ranks), Program state in `program/` and
`state/`:

- **Residual**: `hyper_connection_expand` of the embedding; every mixer is
  `hyper_connection_combine_mix` (the pending block output is committed inside the next mixer); the
  output mixer (`hyper_connection_mix`, no inject) feeds the head. The carried hidden of every
  round, Prefill column, StateImage continuation and CausalScoring tile is the committed **wide
  residual** [S*H]; the output mixer runs where logits are needed. Each mixer has two routes: the
  fused **small-T** route (T <= 8 columns, two launches) for every format at H = 2560 and low rank
  320, and for Q8 at H = 5120 and low rank 320 or 640, where a lane's Down segment is split over
  H/2560 CTAs of one cluster that add their square partials through DSMEM in a fixed order and
  Up+mix keeps its operands in registers (at rank 640 the rank-320 Down runs on each half of the
  Down rows and Up+mix loads one 320-K half at a time: three launches), and for Q8 at H = 2048 and
  low rank 256 (one Down CTA per lane, Up+mix over K = 256); and the **general** route for longer
  calls and every other H (multiple of 8) and rank, BF16 or Q8 (Q8 only at the registered Linear
  shapes; NVFP4 mixers only at H = 2560).
- **QSA**: `qsa_append` (K/V, the pooled block keys and the record rings), `qsa_select`,
  `qsa_attention` for every call, also below the dense-equivalent extent (the selection is then all
  visible keys). The block keys of every attention layer live in the Main KV page pool after the K/V
  planes (`DecoderStateSpec::qsa_index_dim`: `dim / 4` BF16 words per token, 64 B per token and layer
  at 128, 128 B at 256), so paging, prefix reuse and host tiers move them with the K/V bytes. The raw
  keys and positions, which only a block still open needs, are StateImage state: per layer a ring of
  the last `kQsaRecordRing` = 32 positions (`IndexRingStateSpec`; `dim + 8` BF16 words per position,
  8,704 B per layer at 128). A round appends at most 18 positions from the first one its sequence can
  resume at with an open block (`startup.cpp` checks it against the round widths), so the ring still
  holds the records of the open block at every committed frontier. Rounds write the ring in place:
  the first execution after a fork starts with a copy of the source's rings into the destination
  (`ContextStore::carry_index_rings`).
- **GDN**: Linear projection, `causal_conv1d_silu_split` (Prefill) or `gdn_projected_conv_snapshot`
  (decode), `gated_delta_net[_batch_update]`, `gated_rmsnorm_sigmoid` (`gated_rmsnorm` for a
  `silu` output gate).
- **PLE**: rows gathered on the host (`PleGather`, mapped table with prefetch): per Prefill chunk
  through pinned staging, per decode round into a pinned buffer the round uploads. The convolution
  history (9 x 10240 BF16 per slot) is StateImage state (`PleStateSpec`).
- **Dense FFN**: the gate|up parent as one SwiGLU projection (the fused `linear_swiglu` where its
  shape is registered, otherwise Linear then `silu_mul`), then the down projection into the block
  output (tp 2: gate|up column-parallel, down row-parallel with one all-reduce, as the mixer output).
- **MoE**: `moe_route` (top-K renormalized, sigmoid shared gate), the shared expert as a Linear,
  the routed experts through a backend that returns the FP32 partial sum, and `moe_combine_shared`
  (one BF16 rounding). The expert Ops (`moe_route`, `moe_slots_nvfp4`, `moe_grouped_nvfp4`) are
  compiled for the expert geometries of `ops/moe_geometry.h` (hidden, expert width, experts,
  top-k): Flash-Next's 2560 / 640 / 512 / 10 and Qwen4-35B-A3B's 2048 / 512 / 256 / 8; another
  geometry is one more entry there, and a checkpoint at an unlisted geometry is refused when its
  Parameters are prepared. Backends (`execution/qwen4_experts.h`, `EngineOptions::routed_experts`,
  `--experts`); the offload and mapped backends, with the host executor, the mailbox, the expert
  cache and the GGUF Ops, implement the Flash-Next geometry alone:
  - **Resident** (`--experts resident`): every routed expert of the GPU's partition (all at one
    GPU, the expert ID parity at tp 2) copied once at startup from the stored banks into a planned
    device pool (`Qwen4PersistentLayout::resident_pool`, the Text layers then the MTP layer, expert
    e in slot e / tp of its layer), with its weight divisors; no CPU path, no cache policy, no
    window work. Calls of fewer than 64 columns (every decode and verification window: at most 8
    lanes x 6 columns) run `moe_slots_nvfp4` in slices of 8 columns, so a column's bits do not
    depend on the lanes beside it; wider calls (prompt chunks) run `moe_grouped_nvfp4` once over
    the call (each expert's weights read once; at tp 2 reported in column groups to the pipelined
    exchange). The two routes keep the W4A4 recipe and differ in a column's bits only by the FP32
    summation order. For models whose experts fit the GPUs: Qwen4-35B-A3B in NVFP4 holds
    (40 + 1) x 128 experts of 1,769,472 bytes, 8.65 GiB per GPU at tp 2. The load reads the
    banks as pageable host parents (`MaterializationPlan::host_pageable_ranked`: no page-locked
    copy), each mapped read-only from the artifact when it is stored whole in one file at an
    aligned offset and read into pageable memory otherwise, and the Engine frees them once every
    rank holds its pool, so the host keeps none of the 17.3 GiB (`--embedding-host` stays
    page-locked).
    A layer whose bank is stored for BF16 activations (every expert input `A16Only`, no activation
    divisor: `qwen3_8_flash_next_nvfp4_a16`) runs W4A16 instead: the GPU holds the contiguous
    experts `[r E / tp, (r + 1) E / tp)` as two stacked NVFP4 parents (gate|up, down) and every call
    runs `moe_bank_capped_swiglu` (Inkling 2's A16 expert Op) with both caps at 2^100, where its
    capped SwiGLU is SwiGLU: BF16 activations, gate/up, h and each expert's output rounded to BF16,
    FP32 sum of the weighted outputs; a call's per-token bits do not depend on T up to 47 columns.
    At tp 2 a prompt chunk wider than the 2048-column group runs the call in groups of
    `ops::kMoeGroupedChunkColumns` columns and reports each group to the pipelined MoE exchange as
    soon as it is enqueued (its staging overlaps the later groups' compute); a chunk whose tail
    falls inside the op's 47-column narrow route stays one whole call, since a narrow piece would
    compute different bits. The W4A4 layers (an A16 artifact's MTP layer) keep the planar pool; the
    offload and mapped backends refuse A16 banks. With `--expert-host-layers N` the banks of N Text
    layers (`qwen4_host_layers`: from layer 24 on, where a round's tokens share more experts) stay
    page-locked (`pageable_rank` 0) and share one device copy of a layer's experts: before each call
    `moe_bank_copy_routed` copies the experts its ids name into it, each once however many tokens it
    serves, so `moe_bank_capped_swiglu` reads the same words and gives the same bits.
  - **Offload** (default): a device slot cache per layer (`ExpertCache`, slot table read by
    `moe_slots_nvfp4`, W4A4) for the hot experts, and the CPU for the routed experts the table does
    not hold (`ops/host_moe`: `HostMoeMailbox` + `HostMoeExecutor`, NVFP4 W4A8 in AVX-512
    VNNI or AVX2 by `host_isa()`, same bits, 6 pinned threads). Per layer, inside the round's CUDA Graph: right after the router a publish
    kernel and two stream memory writes hand x, the routing and the host-side ids to the CPU; the GPU
    runs the shared expert and the resident experts; a stream memory wait (no SM held) and an
    accumulate kernel add the CPU's FP32 partial; `moe_combine_shared` rounds once. A prefill chunk
    is one handshake per layer for all its columns (the CPU reads each missing expert once per
    chunk, in dot groups of <= 8 tokens), the resident experts in calls of <= 8 columns. At tp 2 on a
    hybrid CPU (P- and E-cores, `/sys/devices/cpu_core/cpus`) the GGUF executor splits a decode call's
    gate/up phase into items of one 8-row chunk of the gate or the up half of a slice, so a call of
    one or two experts keeps every thread busy (same bits). Optionally
    (`--miss-split auto|calibrate`, decode calls) the GPU copies part of the missing experts from
    the host bank over PCIe into scratch slots on a second stream and computes them there while the
    CPU computes the rest.
  - Cache policy on the host, overlapped with the device: every execution is one window
    (`begin_window`/`observe_window`/`end_window`, decode round or prefill chunk). The publish
    kernel also logs each layer's full routing to mapped memory; during a decode round the execution
    thread reads it layer by layer (LRU, optional decayed-frequency admission, insertion cap per
    layer per window) and issues the copies (`ExpertCache::submit_fills_unfenced`) as soon as the GPU
    has published the next layer, i.e. has left the layer whose slots are rewritten; a copied expert
    is published at the first window that begins after its copy. A prefill chunk is a prompt
    window. A prompt that continues a cached conversation (its first text chunk starts at
    position >= half the prompt, i.e. at least half of it restored from the context cache) changes
    neither the residency nor the decayed frequencies (`count_prompt`): on agentic turns the
    decode after a prompt routes like the decode before it, not like the prompt. A new
    conversation's prompt routes like its own decode: its routing counts are summed over its
    prompt windows and applied once, when its first decode window begins
    (`ExpertCache::apply_prompt`), by default to the decayed frequencies only, so the post-prompt
    boost inserts the prompt's hottest experts first; copies issued during the prompt would slow
    it (TTFT 0.58 -> 0.69 s with the prompt's experts made resident). Either way the layers a
    prompt lends (streaming ring, borrowed workspace) refill afterwards with the experts they held
    when lent, most recently used first.
    Prompt chunks of at least `routed_experts.stream_min_tokens` tokens (`--stream-min-tokens`)
    stream the non-resident experts over PCIe and run every routed expert on the GPU; shorter
    chunks leave them to the CPU.
    With elastic KV at one GPU (NVFP4 banks, every bank page-locked) the ring of a prompt whose
    chunks borrow a workspace takes the last backed
    elastic columns instead of the last Text layers (`Qwen4OffloadExperts::ring_columns`: up to
    two layers of experts, so no layer's copies wait for the layer before it; the cache keeps
    each layer's hottest experts in the other columns and gets the residency it gave up back
    before the first decode window), and the workspace may take the base slots of every Text
    layer: prompt chunks are then twice as wide. The KV takes the ring's columns first when it
    grows; a chunk is as wide as the cache can lend when it starts
    (`Qwen4RoutedExperts::prompt_chunk_columns`), so once the KV leaves the ring less than one
    layer of experts the prompt goes on with the ring in the last Text layers and the narrower
    chunks.
    A prompt longer than one chunk runs in chunks of equal width (whole 128-column tiles:
    `runtime_support::prompt_step_tokens`): every chunk pays one expert
    pass whatever its width, so a short tail chunk is the most expensive per token (53 930 tokens
    are four chunks of 13 568, not three of 16 384 and one of 4 778). At tp 2, 54k / 58k tokens,
    cold: NVFP4 +3.9 %, GSQ-RCO +1.3 % (A B B A, n = 4), identical greedy texts with frozen
    experts. Prompts of one chunk and CausalScoring keep their chunks.
    The widths divide each segment between capture frontiers into the number of `prefill_chunk`
    steps the request's service projection counted at admission (every prefill step consumes one
    quantum; a step that the projection did not count fails the request and stops the Engine).
    While the cache lends less than a whole chunk the steps are full chunks, each run as chunks
    as wide as the cache lends.
  - Slots per layer: `routed_experts.slots_per_layer`, or 0 = the device memory the rest of the
    Program leaves minus `slot_headroom_bytes` (Engine resolves it before the final plan;
    `MemorySummary::routed_expert_slots`). Flash-Next at tp 2 divides that pool between the
    layers by their slot demand curves (`Qwen4OffloadExperts::layer_slot_profile`): each base
    slot goes to the layer whose modelled GPU wait per decode window drops most at that pool
    size. The curves (`models/qwen3_5/qwen4_slot_curves.h`) are generated from
    `NINFER_QWEN4_ROUTING_DUMP` files by `ninfer_qwen4_slot_curves` (the policy replayed at every
    slot count) and `tools/qwen4_slot_curves.py`, which also scores an allocation per dump. The
    dumps are recorded on the public workload in `bench/slot_curves/` (its README has the
    reference dumps and the commands that regenerate the header byte for byte).
  - Elastic KV (`EngineOptions::elastic_kv`, driver `--elastic [--kv-grow T]
    [--kv-budget-gib G]`): instead of a fixed partition sized for `max_context`, the KV pools keep
    max_context's addresses but are backed page by page, and the expert cache takes every other
    byte. Each rank's persistent arena is a `core/elastic_arena.h` VMM reservation (2 MiB granules)
    whose elastic ranges are the KV page planes (page-major) and the tail of each expert plane. The
    slots are `slots_per_layer` base slots (sized for max_context's KV, or `kv_budget_bytes`;
    layer-major, lent to prompts as before) plus `routed_experts.elastic_columns` columns of one
    slot per layer, numbered column-major after the base slots so the last
    columns are one contiguous tail per plane (`ExpertCachePolicy::pool_slot`). A KV pool that
    hands out a page past its backing calls `program/storage/qwen4_elastic.h` first: the backing
    rises to the next multiple of `grow_tokens`, and while the arena would exceed its startup bytes
    the cache gives up its last column (`ExpertCache::set_active_columns`: fills drained, per layer
    the coldest experts dropped - lowest decayed frequency, then LRU - and the survivors of the
    column copied device-to-device into the freed kept slots, tables applied, device idle) before
    its granules are released and the KV granules backed. Before each prompt the backing is
    shrunk to max(live pages, prompt + one step) and the freed bytes come back as empty columns
    (refilled by later insertions). Between windows only (the KV materialization points); one
    request at a time. A request whose KV does not fit (or exceeds `kv_budget_bytes`) fails before
    any page is handed out.
  - **Mapped**: every expert read in place from its host-mapped bank by `moe_slots_nvfp4` (slot
    table = identity), W4A4; the M1 reference route.
  W4A4 uses one activation divisor per layer and projection input (the smallest of the layer's
  experts); the CPU path quantizes its activations with the same A4 codec and BF16 roundings
  (`HostMoeExecutor::Options::a4`), so an expert's result depends on where it runs only through
  the order of the sums.
- **Measurement aids** (off by default): `NINFER_QWEN4_EXPERT_TRACE=<file>` (one JSON line per
  window: hits, CPU experts and time, fills, device stamps) and `NINFER_QWEN4_ROUTING_DUMP=<file>`
  (every observed layer's routing, binary).
- **Two devices** (`--tp 2`, placement in
  [tensor-parallel §13](tensor-parallel.md#13-qwen4exp-qwen38-flash-next-at-tp-2)): both ranks run
  the same schedule in lockstep on their own copy of the wide residual (hyper-connection mixers,
  router, indexer and PLE replicated, deterministic kernels, so both ranks route every token alike);
  each rank runs its QSA heads (12 query + 1 KV, its own KV, block keys and rings) and GDN heads (8 key
  + 24 value, its own state), the routed experts of its ID parity (its own backend instance; with the
  offload backend one expert cache spans both GPUs, partitioned by ID parity: each rank runs the
  experts resident in its own slots, rank 0 publishes to the CPU every routed expert resident on
  neither GPU, reading a residency mirror of both slot tables kept on GPU 0, and the CPU's FP32
  partial joins rank 0's partial before the all-reduce; rank 0's window hooks drive both tables) and, on its blocks (`block % 2`), the
  shared expert, added into its FP32 partial (`moe_accumulate_shared`). In rounds of up to 16 columns, without a [LoRA adapter](qwen4-lora.md),
  independent parts of a block run side by side on each rank's side stream (`TextForward::can_branch`
  for the projections: the shared expert beside the routed ones, the GDN gating beside the
  convolution, the QSA indexer and its selection beside the QKV path), and in GDN blocks the side stream
  then reads the output projection's weights into L2 (`TextForward::preload`), DRAM the recurrence
  leaves idle. Behind the routed experts the side stream prefetches the next layer's HC mixer and
  mixer input (`TextForward::prefetch_next_layer`), ahead of the exchange that would otherwise carry
  that hint. Two exchanges per block. For a Q8/MXFP8 mixer output projection
  (`Q8_G32_FP16`/`MXFP8_E4M3FN_G32_UE8M0`) and the MoE, each rank's FP32 partial input is exchanged;
  in prompt chunks (`c(0).prefill`) both use the packed TP2 prefill `HostExchange` (pinned host, or
  `DirectColumns` on effective peer access with no pinned payload buffers), with the same FP16/INT8
  codecs, 2048-column MoE grouping (`ops::kMoeGroupedChunkColumns`) and mixer slicing
  (`kPrefillOutputSliceColumns` = 2048 via `prefill_output_slice`, `MixerTail` early
  `combine_columns` for FP16 only; INT8 combines once at finish), and one BF16 output rounding
  after the sum. The payload is resolved per Program from `--tp-ar-payload` /
  `NINFER_TP_AR_PAYLOAD` ([Two GPUs](../serving/options.md#two-gpus),
  [TP2 exchange variables](../capy-flash/diagnostics.md#4-numerical-paths-of-the-tp2-exchanges)),
  and changing the transport does not change the selected precision. A BF16 mixer keeps its BF16
  all-reduce path instead of the packed FP32 partial exchange. Ordinary decode (`prefill` false)
  never uses the packed exchange: the MoE and applicable Q8/MXFP8 mixer use the FP32
  `allreduce_sum_f32` path (one BF16 rounding), and the captured mailbox slot carries the FP32
  `hidden x (K+1)` payload. Everything a rank contributes to the MoE partial is accumulated in
  FP32 before the exchange; the shared expert's BF16 output is the one BF16-rounded term. The
  output head is split by vocabulary and gathered to rank 0, which samples. Rank 1's PLE rows come
  from rank 0's host gather (uploaded to both), its PLE convolution states from its StateImage
  mirror.
  MTP at tp 2 runs the verification,
  the MTP layer (stem replicated, its QSA heads and expert partition per rank, shared expert on
  rank 0) and the proposal (replicated MTP output mixer, vocabulary-split head) over both ranks;
  rank 1 keeps its own PLE record and folds it with the same commit rows. The prefix-reuse bridge
  (`qwen4_mtp_forward_batch` over both ranks) runs the MTP column of the reuse frontier and its
  proposal steps the same way, each rank from its own retained copy of the target hidden: rank 1
  keeps its prompt chunk's wide residual in its own `prefill_hidden` and writes its capture
  checkpoints.
- **MTP** (`TextForward::run_mtp`, round schedule `program/speculative/mtp.cpp`): the stem over
  the target's wide residual and the shifted token, one QSA block over the MTP KV cache (layer 0,
  its own block keys and ring) with the MTP experts, the MTP output mixer and the Text output head. Prompt
  chunks append every column's K/V and index keys (stem + attention mixer + `qsa_append` only);
  the last prompt column runs the layer and drafts K tokens autoregressively. A round verifies the
  window `[anchor, d1..dK]` (K+1 columns per lane) through the Text forward in record mode: GDN
  writes ReplaySSM records (`gdn_projected_conv_record`, `gated_delta_net_replay_record`), PLE
  copies its convolution inputs to `ForwardRuntime::ple_record`, QSA appends K/V and index keys in
  place. Acceptance is tp2's (`speculative_accept_greedy_drafts`: greedy prefix match, or rejection
  sampling against the one-hot draft at temperature > 0). The commit folds the accepted prefix:
  `gdn_replay_fold` over the 36 GDN layers and `ple_conv_advance` of the recorded PLE inputs
  (`ProgramImpl::fold_qwen4_ple`); QSA needs no rollback: rejected positions are re-appended in
  position order by the next round, which re-publishes any pooled block key they had completed from
  the raw keys it appends and those the ring still holds. The
  PLE n-gram rows of the window's columns are gathered on the host before the launch (the drafts
  are known from the previous round's egress). The MTP experts run through the Text backend as
  one more layer (`num_hidden_layers`): with the offload backend they have their own cache layer
  (slots, policy) and their misses go to the CPU like the Text layers' (the round's MTP calls,
  alignment and drafts, publish the layer once each; the policy observes the MTP layer's whole
  routing log at the end of the window); with the mapped backend they are read in place. Every
  execution that reaches the experts is one window: decode and MTP rounds, prefill chunks with
  their MTP prompt calls, and the prefix-reuse MTP bridge (`ProgramImpl::in_qwen4_window`). The
  checkpoint calibrates no activation scale for them (recipes store them A16Only): the
  W4A4 expert Op takes the widest calibrated range of the 48 Text layers times 32
  (`kQwen4MtpActivationRangeMargin`: inside the range where the W4A4 error is flat for both
  inputs). A bank with one
  weight divisor (ninfer-ext's artifact) is expanded into per-expert planes by the Program.
- **Validation dumps**: `NINFER_QWEN4_TFDUMP=<dir>` writes tfdump/1 files (format in
  `src/models/qwen3_5/execution/qwen4_tfdump.h`): logits per scored or decoded position, and the wide residual after each layer in
  eager Prefill; with `NINFER_QWEN4_TFDUMP_MTP=1` (eager, MTP) every prompt column runs the MTP
  layer and its draft logits go to `mtp_logits/`. `NINFER_QWEN4_TOP2=<file>` appends the target's
  top-2 logits of every decoded or committed verification column; `NINFER_QWEN4_MTP_PROBE=<file>`
  (eager) the inputs of every MTP-layer expert call.

- **Validation knobs** (environment, read when the Program is constructed; none is a product
  option). Observation only: `NINFER_QWEN4_EXPERT_TRACE`, `NINFER_QWEN4_ROUTING_DUMP`,
  `NINFER_QWEN4_TFDUMP` (`_LAYERS=<list>|all|none`, `_LOGITS=0`, `_MTP=1` above),
  `NINFER_QWEN4_TOP2`, `NINFER_QWEN4_MTP_PROBE`. Execution changes that keep the tokens (greedy):
  `NINFER_QWEN4_MTP_NO_DRAFTS=1` (every MTP round verifies the anchor alone, extent 0: the
  no-draft control of an MTP run) and `NINFER_QWEN4_MTP_ORACLE=<file>` (drafts taken from the
  matching line of whole sequences, prompt included: fully accepted rounds). Token-changing, refused
  unless `NINFER_QWEN4_VALIDATION=1` is set too (`execution::require_qwen4_validation_opt_in`):
  `NINFER_QWEN4_FORCE_TOKENS=<file>` (the committed token of a decode step is the matching line's
  next token; single-token commits only, so it throws once an MTP round accepts a draft: use it
  with `NINFER_QWEN4_MTP_NO_DRAFTS=1`), `NINFER_QWEN4_TFDUMP_FORCE=<ids file>` (teacher-forced
  decode, prompt included) and `NINFER_QWEN4_EXPERT_FREEZE=1` (offload backend: residency decided
  by the prompt windows alone, each prompt window waits for its fills, decode windows insert
  nothing, so an MTP run and its no-draft control run every expert on the same side and produce
  identical tokens). Under MTP the forcing knobs rewrite only the host token; the device built the
  round's MTP column from the unforced one.

## The Text forward's options

`TextForward` is the one Text forward of every model: Qwen4Exp (Qwen3.8-Flash-Next, dense Qwen4)
and the dense Qwen3.5 architecture (Qwen3.8-27B). Its options are selected by the configuration and
the bound Parameters, never by name:

| option | values | selected by |
|---|---|---|
| residual | hyper-connections / **plain** | `TextConfig::hyper_connection` |
| full attention | QSA / **dense gated attention** | the block's mixer (`QsaParameters` / `AttentionParameters`) |
| projection routes | **fused** (the 27B's Ops) / generic | `Qwen4FusedRoutes`, resolved per block and rank at preparation |

**Plain residual** (`run_plain`): the Qwen3.5 block. One [H,T] residual per rank; the mixer
normalizes it by `input_norm` and adds its output projection into it (one device: `linear_add`;
tp 2: row-parallel with the residual folded into the all-reduce, `linear_add_row_parallel`); the FFN
the same with `post_attention_norm`. The carried hidden is the final-normed residual, which the
output head reads directly (`head()` returns a view). Captured tp 2 decode stages the L2 prefetch
hints of the dense block (`tp2/exchange_prefetch.h`); a tp 2 prompt chunk overlaps its exchanges
with compute ([Tensor parallelism §4.3](tensor-parallel.md#43-why-both-exist)).

**Hyper-connection residual**: every mixer and the FFN write a block output `y` that the combine
consumes (`close()` routes the closing projection to `y` instead of the residual).

**Dense gated attention** (`dense_attention`): q|k|gate|v projection, q/k RMSNorm, RoPE (tp 2: the
fused norm+RoPE Op), causal attention over the paged KV with the call's envelope
(`ForwardColumns::envelope`), sigmoid output gate, closing projection. Without QSA there are no block
keys and no record rings.

**Fused routes** (`Qwen4FusedRoutes`, `Prepare::qwen4_routes`): resolved once when the Parameters
are prepared, by asking each fused Op's `*_registered` query for the rank's actual parent format
and shape (one device: the plain Op; tp 2: its column-parallel form; `attn_input` by its query and
key/value rows). Each query reads the predicate its Op's capacity query rejects with, so a
registered profile is one the capacity query accepts for every policy and T. An unregistered
profile keeps the generic chain; `NINFER_QWEN4_FUSED=0` forces the generic chain in every Qwen4Exp
block (A/B). The blocks of a dense Qwen3.5 model always take the fused routes.

| route | fused Ops (one device / tp 2) | registered for |
|---|---|---|
| `gdn_input` | `gdn_input_proj` (+ conv snapshot / record) / `*_column_parallel` | single parent [16384,5120] NVFP4, FP8, Q3 |
| `gdn_gating` | `gdn_gating_proj` / `gdn_gating_proj_column_parallel` (plain residual at one device: `gdn_norm_gating_proj`, fused with the input norm) | BF16 a\|b [96,5120] |
| `attn_input` | `attn_input_proj` / `attn_input_proj_column_parallel` (QSA input projection; the dense mixer's is `attention_projection`) | q\|k\|gate\|v [14336,5120] (24 Q / 4 KV x 256) BF16, NVFP4, FP8 |
| `swiglu` | `linear_swiglu` / `linear_swiglu_column_parallel` | [34816,5120] (FFN 17408) NVFP4, FP8, Q4, Q8, Q3; [28672,5120] (FFN 14336) NVFP4; their tp 2 halves |

Qwen3.8-Flash-Next (hidden 2560) has no registered profile and keeps the generic chain.

The startup log counts the Text layers' routes in one `info` line after `engine ready`, e.g.
`projection routes | 64 text layers | gdn_input fused 48 | gdn_gating fused 48 | attn_input fused
16 | swiglu fused 64` (`projection_routes()`, `LoadSummary::projection_routes`), so a shape that
falls back to the generic chain is visible.

**A dense Qwen3.5 model.** The artifact, names, binding, tp 2 sharding and stored formats are the
Qwen3.5 ones. `Parameters` builds `qwen4` blocks as views of the Qwen3.5 blocks (no
hyper-connections, the Qwen3.5 mixers' operands, every fused route on), so the plain residual
issues the 27B's fused Ops. The MTP head stays the Qwen3.5 one (packed fc stem, plain block, final
norm, optional proposal head; `TextContext::mtp_*`, `mtp_prompt_chunk(_tp2)`), and the DFlash2
drafter is fed by a feature tap (`Qwen4FeatureTap`: the residual after the embedding and after every
layer, then the positions; at tp 2 also rank 1's peer sink, and per half under the prefill
overlap). The Program builds the Qwen4 runtime for every model (`Qwen4PersistentLayout`; routed
experts and PLE only when configured); a dense model's workspace phases are the larger of the
Qwen4 planner's (Text forward) and `build_qwen3_5_head_workspace_plan(_tp2)`'s (call roots, logits,
sampling, MTP head, drafter) figures. The disk KV cache key carries `qwen4=1`.

**Known numerical differences** (not defects of the routes): small-T projections that reduce K in
another order than the decode projection (NVFP4 at T=3, FP8 at T=2 and 3), so those verification
window columns differ from the decode step already in the projected value; materialized windows
(FP8 at T >= 4, AllowA4 NVFP4 at T >= 4 with A4 activations) convolve the BF16 projection plane, so
their own tap is BF16 where the decode step's is FP32 (`ninfer_gdn_input_proj_conv_record_test`
lists them).
