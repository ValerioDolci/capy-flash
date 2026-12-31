# Mistral 5 model reference

This reference defines the mathematics of `Mistral5ForCausalLM` (`mistral5`), the text model of
Mistral 5 Nano, which Mistral publishes as NemoChonk Nano 95B-A7B Preview
(`mistralai/NemoChonk-Nano-95B-A7B-Preview`), and how the family `src/models/mistral5/`
implements it. The family reuses the Engine cores, the Ops and the artifact layer, and calls one
helper of `src/models/qwen3_5/` (the draft shortlist split). Its Program and storage follow the
Qwen Program's contract, its routed-expert backends the Qwen4Exp ones
([Qwen4Exp reference](qwen4-exp-model.md)), and its frontend publishes the Qwen 3.5
prepared-prompt shape. Images go through the release's Pixtral tower ([Vision](#vision)).

[Engine architecture](engine-architecture.md) defines ownership and execution;
[artifact container](artifact-container.md) the stored objects and bindings;
[two-GPU tensor parallelism](tensor-parallel.md) the transports and two-device graphs;
[Paged KV](paged-kv-cache.md) the page pools; [ReplaySSM](replayssm-gdn.md) the record and fold
of a recurrent state; [Op development](op-development.md) the Op contracts and their qualification.

The upstream authority is Mistral's vLLM implementation of the checkpoint
(`mistral_large5/nvidia/`: `model.py`, `wide_residual.py`, `gdp.py`, `sparse_mqa.py`,
`indexer.py`, `moe.py`, `mtp.py`), and `mistral_common` for the tokenizer and the chat format v15.

## Scope

| Supported | Not supported |
|---|---|
| Text generation and CausalScoring through the public Engine (`ninfer-serve`, `ninfer-perplexity`); images in user messages with the `vision` component and `--vision` ([Vision](#vision)) | Video; images outside user messages; CausalScoring of prompts with images |
| `--tp 1` and `--tp 2` on compute capability 12.0; the released model's routed-expert banks take about 50 GB of host memory | `--kv-dtype` other than `bf16` (the KV formats are the config's), `--elastic`, lossy prefill modes, `--rope-yarn-factor` |
| `--max-concurrency 1` to `8` with prefix reuse at any width ([Several requests](#several-requests)) | More than 8 requests at a time |
| Speculative decoding with the checkpoint's MTP layer (artifact component `mtp`): `--spec mtp --draft-tokens K`, with `--prompt-lookup`, `--adaptive-draft N` and `--round-columns N` | `--spec dflash2`, `--spec auto`, `--lm-head-draft` |
| Prefix reuse: private continuations, shared prefixes, Host tier, disk tier ([Prefix reuse](#prefix-reuse)) | `--mask-scripts`, loop contrast |
| Greedy decoding and device sampling (temperature, top-k, top-p, min-p, presence and frequency penalties) | |
| Tool calls, reasoning effort, thinking budget, stop tokens and strings, structured output ([frontend](#frontend)) | `tool_choice` other than automatic (`required`, allowed names, `parallel=false`, strict constraints); the reasoning EOS guard |
| Decode from CUDA Graphs (`--no-cuda-graph`: eager); `--embedding-host`; `--kv-ram-active` ([KV in RAM](#kv-in-ram)) | |

The refusals live in `parse_config` ([`config.cpp`](../../src/models/mistral5/config.cpp)),
`validate_options` and `validate_artifact` ([`instance.cpp`](../../src/models/mistral5/instance.cpp)),
`validate_target_options` ([`planning/startup.cpp`](../../src/models/mistral5/program/planning/startup.cpp)),
the Engine's family branch ([`engine.cpp`](../../src/runtime/engine/engine.cpp): masked scripts and
loop contrast) and the frontend (media parts, `tool_choice`). `--draft-tokens`
must lie in 1 to `mtp.depth` (3 on the released config) and in 1 to 5 (the server's and the
Program's bound). The release launcher
[`serve-nemochonk-nano.sh`](../../tools/release/serve-nemochonk-nano.sh) serves at `--tp 2` with
`--spec mtp --draft-tokens 1 --adaptive-draft 3`, `--embedding-host`, `--host-kv-mib 4096
--host-state-slots 8` and 131,072 tokens of context; at `--tp 1` without `--adaptive-draft`.

## Configuration

The Text config is the checkpoint's `params.json` without `vision_encoder`, plus `architectures`
(`Mistral5ForCausalLM`) and `model_type` (`mistral5`); `is_mistral5` accepts exactly that pair.
`parse_text_config` reads every member or checks it against the one supported value; an unknown
member is an error.

| Quantity | Mistral 5 Nano | Config field |
|---|---:|---|
| Hidden width H | 3072 | `dim` |
| Sublayers; blocks | 72; 40 | `n_layers`, `hybrid_layer_pattern` |
| Attention Q heads / KV heads / head dimension D | 16 / 1 / 256 | `n_heads`, `n_kv_heads`, `head_dim` |
| Indexer heads × width; selected keys | 4 × 128; 2048 | `dsa.n_heads`, `dsa.head_dim`; `dsa.topk` |
| GDP heads Hg (query/key = value); key / value width; conv taps; Householder steps | 24; 128 / 64; 4; 3 | `gdp.*` |
| Dense FFN width; relu² cap | 12288; 16 | `hidden_dim`; `squared_relu_tanh_clamp_scale` |
| Experts E / selected k / expert width I / latent L; route scale | 512 / 10 / 4096 / 768; 3.16 | `moe.*` |
| Shared expert width | 4096 (one shared expert of `expert_hidden_dim`) | `moe.num_shared_experts` (1) |
| Residual streams | 3 (retention `max_forget` 0.1) | `residual.wide_residual` |
| MTP layers; depth | 1; 3 | `mtp.n_layers`, `mtp.depth` |
| KV formats | Text FP8 groups of 128; MTP BF16 | `dsa.fp8_kv_cache`, `mtp.dsa.fp8_kv_cache` |
| Vocabulary V; position capacity | 262,144; 1,048,576 | `vocab_size`, `max_position_embeddings` |

`norm_eps = 1e-5` for every RMSNorm (no +1); the indexer LayerNorms use `dsa.norm_eps = 1e-6`.
Fixed values include NoPE everywhere (`nope = "nope"`; `rope_theta` is read and unused), separate
embedding and head, `unemb_logits_in_fp32`, MXFP4 experts (`experts_fake_quant`), sigmoid routing
with a selection bias in score space and a latent RMSNorm. `dsa.sharing` must be `full` exactly on
the attention sublayers and `off` elsewhere: every attention block has its own indexer.

## Mathematics

Activations are columns: a [H, T] tensor holds T tokens. `bf16(x)` is round-to-nearest-even to
BF16, `f32(x)` the exact FP32 value of a stored input, `σ` the logistic sigmoid,
`rms(x, w) = x / sqrt(mean(x²) + eps) · w`, `relu2(a) = relu(16 · tanh(a / 16))²`.

### Blocks

`M` is a Gated DeltaProduct mixer, `*` an attention mixer, `-` a dense FFN, `E` a latent MoE. A
block is a mixer followed by at most one FFN sublayer. The released pattern gives:

| Block kind | Count | Blocks |
|---|---:|---|
| GDP + MoE | 20 | the others |
| Attention + MoE | 8 | 3, 7, 12, 17, 22, 27, 32, 36 (sublayers 5, 12, 21, 30, 39, 48, 57, 64) |
| GDP without FFN | 8 | 2, 6, 11, 16, 21, 26, 31, 35 |
| GDP + dense FFN | 4 | 0, 1, 38, 39 (FFN sublayers 1, 3, 69, 71) |

The checkpoint names tensors by sublayer: a MoE under its mixer's index (the `E` sublayer has no
tensors), a dense FFN under its own. `config.h` `Block` records both and the block's ordinal
among the blocks of its kind (GDP state layer, KV pool layer, expert layer).

### Wide residual

Three FP32 streams S replace the residual. Each connection has three FP32 logits per stream:

```text
S        = [e, e, e]                    e = f32(tok_embeddings[id]), no scale    # FP32 [H, 3]
read(ρ, w)  = bf16(rms(Σ_s σ(ρ_s) S_s, w))                    # read weights not normalized
write(u; ω, κ): S_s ← (1 − 0.1 σ(−κ_s)) S_s + 2 σ(ω_s) u      # the same u for the three streams
```

One block, with S read before and after its mixer:

```text
x_mix = read(attn_conn.read, attn_norm)
sc    = read(moe.shortcut_read, moe.shortcut_norm)       # MoE blocks: S before the mixer
u     = mixer(x_mix);           write(u; attn_conn.write, attn_conn.retain)
x_ffn = read(ffn_conn.read, ffn_norm)                    # blocks with an FFN: S after the mixer
u     = dense(x_ffn), or f32(routed(sc)) + f32(shared(x_ffn));   write(u; ffn_conn)
```

After block 39, `x_final = read(readout, final_norm)` (BF16 [H]) is the output head's input and
the MTP layer's h; `logits = output_head · x_final` in FP32, without a soft cap.

### Gated DeltaProduct

Per head h, with the state `S_h` FP32 [64 value, 128 key]:

```text
[q|k|v|z|a|b] = gdp/input · x_mix          # BF16 rows: q Hg·128, k Hg·3·128, v Hg·3·64,
                                           #   z Hg·64, a Hg, b Hg·3 (head outer, step inner)
q, k, v = bf16(silu(conv4(q|k|v)))         # depthwise, taps t−3..t; z, a, b are not convolved
g       = −exp(A_log[h]) · softplus(a[h] + dt_bias[h])
β_j     = σ(b[j, h])                                              j = 0, 1, 2
k̂_j    = k_j / sqrt(‖k_j‖² + 1e-6);   q̂ = q / sqrt(‖q‖² + 1e-6) · 128^−½
S_h     ← exp(g) S_h                                              # once per token
S_h     ← S_h + β_j (v_j − S_h k̂_j) k̂_jᵀ                        j = 0, 1, 2 in order
o_h     = S_h q̂
y       = bf16(rms_64(o ⊙ silu(z), output_norm))                 # gate first, groups of 64
u       = gdp/output · y
```

The reference runs it as three delta-rule substeps per token (decay on the first, query on the
last); [`gated_delta_product.h`](../../include/ninfer/ops/gated_delta_product.h) states it directly.

### DSA attention and indexer

Multi-query attention of 16 heads over one KV head of 256, without RoPE, query or key norm, gate,
sink or soft cap ([`dsa.h`](../../include/ninfer/ops/dsa.h)):

```text
q      = attention/query · x;   k, v = attention/{key,value} · x
qi     = indexer/query · LayerNorm(x; query_norm, 1e-6)                # [4 · 128]
ki     = bf16(LayerNorm(indexer/key · x; key_norm, 1e-6))              # [128]
hw     = indexer/head_weights · x                                       # [4]
stored = K, V: the FP8 group codec (Text) or BF16 (MTP layer); ki: the FP8 codec, one group
score[s] = Σ_h f32(hw_h) · qs_h · 128^−½ · 4^−½ · relu(Σ_d e4m3(q8_h[d]) e4m3(kc_s[d])) · ks_s
sel    = all s ≤ t when t + 1 ≤ 2048; else the 2048 best scores (an exact tie to the lower s)
o_h    = Σ_{s ∈ sel} softmax_s((q_h · K_s) / 16) · V_s
u      = attention/output · o
```

The FP8 group codec of 128 FP32 values: `a = max |x|`, `s` the power of two at or above `a / 448`
(0 when a = 0), `code = E4M3FN_RNE(clamp(x / s, ±448))`, value `e4m3(code) · s`. K and V are two
groups each; the indexer query head is encoded with the same codec at selection time.

### Latent MoE

Router, latent projections and routed experts read the shortcut `sc`, which is ready before the
mixer; the shared expert reads `x_ffn`:

```text
p      = σ(router · sc)                          # FP32 router [E, H]
ids    = top-k of p + router_bias                 # the bias only orders the selection
w      = p[ids] / (Σ p[ids] + 1e-20) · 3.16
z      = bf16(moe/down · sc)                      # [L = 768], no norm before the experts
y_e    = W2_e · bf16(relu2(W1_e · z))             # W1 [I, L], W2 [L, I]; no gate
P      = Σ_j w_j · y_{e_j}                        # FP32 [L]
routed = moe/up · bf16(rms(P, latent_norm))       # the route scale cancels in the norm
shared = shared/down · bf16(relu2(shared/up · x_ffn))
dense  = ffn/down · bf16(relu2(ffn/up · x_ffn))  # the dense FFN blocks, width 12288
```

### MTP layer

One attention + MoE block on one residual stream, its weights shared by every draft depth
([`forward/mtp.h`](../../src/models/mistral5/execution/forward/mtp.h)):

```text
h   = x_final (depth 1) or the previous depth's x'
x   = mtp/stem · [rms(embed(token), embedding_norm); rms(h, hidden_norm)]      # 2H → H
r   = x + DSA(rms(x, attn_norm))                        # the MTP pool: BF16 K/V
u   = routed(rms(x, moe/shortcut_norm)) + shared(rms(r, ffn_norm))
x'  = rms(r + u, final_norm);    draft = argmax(output_head · x')
```

Every norm and addition rounds to BF16. Row p reads `x_final` at position p and token p + 1 and
predicts token p + 2; a later depth reads the previous depth's x' and its drafted token. The MTP
layer has its own 512 experts.

## Artifact and conversion

### Logical parameters

[`weights.h`](../../src/models/mistral5/weights.h) lists the names; they are the artifact
contract. Under `text/` (`<b>` block, `<e>` expert):

| Logical parameter | Shape | Stored as |
|---|---|---|
| `token_embedding`; `output_head` (Uses `text/final_hidden`, `mtp/final_hidden`); `final_norm` | [V, H]; [V, H]; [H] | BF16 |
| `readout`; `layers/<b>/{attn,ffn}_conn/{read,write,retain}` | [3] | FP32 |
| `layers/<b>/attn_norm`, `ffn_norm` | [H] | BF16 |
| `gdp/{query,key,value,gate,decay,beta}` (Use `gdp/input`) | [Hg·128 \| Hg·384 \| Hg·192 \| Hg·64 \| Hg \| Hg·3, H] | BF16, one parent ([in VRAM](#bf16-matrices-in-12-bits) 12 bits a weight) |
| `gdp/conv`; `gdp/{A_log,dt_bias}`; `gdp/output_norm` | [4, Hg·704]; [Hg]; [Hg·64] | BF16 (row 3 = current token); FP32; BF16 |
| `gdp/output` (Use `gdp/gated_output`) | [H, Hg·64] | BF16 ([in VRAM](#bf16-matrices-in-12-bits) 12 bits a weight) |
| `attention/query`; `attention/{key,value}` (Use `attention/input`) | [16·256, H]; [256, H] | MXFP8; key\|value one parent |
| `attention/output` (Use `attention/attended`) | [H, 16·256] | MXFP8 |
| `indexer/query_norm/{weight,bias}`; `indexer/query` (Use `indexer/query_input`) | [H]; [512, H] | BF16; MXFP8 |
| `indexer/{key,head_weights}` (Use `indexer/key_input`); `indexer/key_norm/{weight,bias}` | [128 \| 4, H]; [128] | BF16, one parent; BF16 |
| `moe/shortcut_read`; `moe/shortcut_norm` | [3]; [H] | FP32; BF16 |
| `moe/router` (Use `moe/shortcut`); `moe/router_bias` | [E, H]; [E] | FP32 ([in VRAM](#the-router-in-bf16) BF16); FP32 |
| `moe/down` (Use `moe/shortcut`), `moe/latent_norm`, `moe/up` (Use `moe/latent`) | [L, H], [L], [H, L] | BF16 (`down` and `up` [in VRAM](#bf16-matrices-in-12-bits) 12 bits a weight) |
| `moe/shared/up`, `moe/shared/down` | [4096, H], [H, 4096] | MXFP8 |
| `moe/experts/<e>/up` (Use `moe/expert_input`), `down` | [I, L], [L, I] | MXFP4, one bank per matrix and layer |
| `ffn/up`, `ffn/down` | [12288, H], [H, 12288] | MXFP8 |

The `mtp` component's parameters sit under `mtp/`: `embedding_norm`, `hidden_norm`, `final_norm`
(BF16 [H]), `stem` (MXFP8 [H, 2H]) and `layers/0/`, an attention + MoE block without connections
and without `moe/shortcut_read`. Its config names `Mistral5MTP` with target `text`; the geometry
is the Text config's `mtp` member. The Text component's resources are `tekken.json` and
`params.json`, verbatim; the chat format is the family's code, not a resource.

Every Use is `A16Only`: activations stay 16-bit. The converter
([`mistral5.py`](../../tools/convert/mistral5.py), recipe `mistral5_nano` in
[`mistral5_recipes.py`](../../tools/convert/mistral5_recipes.py)) maps the checkpoint:

- **Dense MXFP8.** The weights with a `qscale_weight` (attention, indexer query, shared expert,
  dense FFN, `mtp_linear`) are BF16 values with FP32 power-of-two scales per 32 input columns; they
  are not on the FP8 grid. The converter quantizes them as the reference does at load time:
  `code = E4M3FN_RNE(clamp(f32(w) / qscale, ±448))`, `UE8M0 = bits(qscale) >> 23`, written as
  `mxfp8_e4m3fn_g32_ue8m0` in `block_scale_k32_v1`. A scale that is not a positive normal power of
  two is refused by name.
- **MXFP4 experts.** `experts.<e>.w{1,2}.weight` (U8 [N, K/2]) and `weight_scale` (UE8M0
  [N, K/32]) are copied verbatim into `mxfp4_e2m1_g32_ue8m0` in `block_scale_k32_v1`: byte j of a
  row holds element 2j in its low nibble (OCP MX), value `e2m1(code) · 2^(scale − 127)`. A scale
  word outside [2, 252], where every nonzero value is a normal BF16 number, is refused by name.
  Each layer's experts form one parent per matrix in ID order (up bank `[E·I, L]`, down bank
  `[E·L, I]`), so an expert is two byte ranges (codes, scales) per bank: 3,342,336 bytes.
- **Widenings and layouts.** Connection logits, readout, router weight and bias, `A_log` and
  `dt_bias` are widened exactly to FP32; `{q,k,v}_conv1d` ([C, 1, 4]) become one [4, C] matrix,
  channels fastest. Every other tensor keeps its words.

### Regenerating and checking an artifact

```bash
python3 -m tools.convert --model /path/to/NemoChonk-Nano/consolidated.safetensors.index.json \
  --recipe mistral5_nano --components text,mtp --device cpu --out models/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer
python3 -I tools/ref_m5/check_conversion.py --checkpoint /path/to/NemoChonk-Nano \
  --artifact models/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer
```

`--components` is `text` plus optionally `mtp`. `check_conversion.py` decodes every parameter
from its stored words, independently of the converter: BF16 words and FP32 values equal, MXFP8
words equal to the reference's load-time quantization (`--fork` takes it from the reference's
`model.py`), MXFP4 words identical (`--experts` samples them), the convolution the transposed
checkpoint rows, every checkpoint tensor bound exactly once.

## Loading and two-rank tensor parallelism

`plan_load`/`materialize_model` ([`load.h`](../../src/models/mistral5/load.h)) bind the Text
component and, with `--spec mtp` and an `mtp` component, the MTP layer. At tp 2 `shard_rule`
([`load/sharding.cpp`](../../src/models/mistral5/load/sharding.cpp)) places every logical
parameter; the MTP layer's block parameters follow the Text block rules.

| Placement | Parameters |
|---|---|
| Rows by GDP heads (12 of 24 per rank) | `gdp/{query,key,value,gate,decay,beta,A_log,dt_bias,output_norm}` |
| Columns by GDP heads | `gdp/output`; `gdp/conv`, each of its q, k and v sections by heads |
| Rows / columns by query heads (8 of 16) | `attention/query` / `attention/output` |
| Rows / columns, halves | `moe/shared/up`, `ffn/up` / `moe/shared/down`, `ffn/down` |
| Rows by vocabulary (131,072 per rank) | `text/output_head` |
| Replicated | `token_embedding`, `final_norm`, `readout`, connections and norms, `attention/{key,value}`, `indexer/*`, `moe/{shortcut_read,shortcut_norm,router,router_bias,down,latent_norm,up}`, `mtp/{embedding,hidden,final}_norm`, `mtp/stem` |
| HostMapped, at every tp | `moe/experts/*` (Text and MTP): one mapped host copy both ranks read, its down banks by neurons ([Routed experts](#routed-experts)), planned pageable with the resident backend, which copies from it at startup; with the offload backend's device layers their banks mapped from the artifact by rows, and dropped once copied; `text/token_embedding` with `--embedding-host` |

`shard_text_config` ([`execution/tp.cpp`](../../src/models/mistral5/execution/tp.cpp)) halves
the GDP heads, query heads, dense and shared widths, and checks that the vocabulary and the expert
count divide. Each rank keeps the whole residual and computes the replicated work itself:
connections, norms, router, latent projections, K/V and indexer. A block exchanges at most three
times:

1. **X0**, the mixer output (GDP or attention output projection, row-parallel): BF16 partials, one
   BF16 all-reduce;
2. **X1**, the routed partial P: FP32 [L, T], one FP32 all-reduce (`allreduce_sum_f32`), before
   the latent norm;
3. **X2**, the shared expert or dense FFN output (down projection, row-parallel): BF16 partials,
   one BF16 all-reduce.

In captured decode the X1 and X2 of a Text MoE block travel in one mailbox exchange
(`ops::allreduce_sum_pair`, the bits of the two calls): two round trips a block instead of three.

The head computes each rank's vocabulary half in FP32 ([below](#the-output-head)); rank 0 gathers the
logits and samples.
K, V and indexer keys come from replicated Linears and deterministic Ops, so both ranks write
identical KV bytes. Routed experts are partitioned by ID parity (rank r computes `e % 2 == r`,
[Routed experts](#routed-experts)).

### BF16 matrices in 12 bits

Decode is bound by the bytes it reads, and the BF16 matrices of the GDP and MoE blocks are most of
them: per rank and layer at tp 2, 57 MB of `gdp/input` and 4.7 MB each of `gdp/output`, `moe/down`
and `moe/up`. The devices keep these in the split planes of
[`split_bf16.h`](../../include/ninfer/ops/split_bf16.h) (`QType::BF16_SPLIT12`), which lose nothing:
12 bits a weight (sign, 7 bits of mantissa, a 4-bit exponent counted down from the row's largest),
one record a row and a list of the few words outside that window. `bind_gdp` and `bind_moe` mark the
parameters (`Bindings::split`), whose BF16 parents are uploaded to a staging arena of their own.
[`load/split_parents.cpp`](../../src/models/mistral5/load/split_parents.cpp) packs them on their GPU
into one allocation of exactly the planes' bytes and the staging arena is freed, all before the
weights are resolved: every reader sees the planes, no BF16 copy stays in VRAM, and the expert slots
get the difference. The planes hold any words; a matrix with so many listed ones that it would not
shrink stays BF16 on the BF16 routes.

### The router in BF16

The checkpoint holds the router in BF16 and the converter widens it to FP32, so the lower half of
every value is zero. `bind_moe` marks it (`Bindings::narrow`) for the same loading step, which keeps
the upper halves: 3.1 MB a layer to hold and to read for every token instead of 6.3, replicated on
both ranks. [`moe_sigmoid_route`](../../include/ninfer/ops/moe_sigmoid_route.h) takes either type and
widens as it loads, with the same bits. A router with a value that BF16 does not hold stays FP32.

Weight bytes, computed from the shapes of Mistral 5 Nano:

| Class | Per rank at tp 2 | tp 1 |
|---|---:|---:|
| GDP, 32 layers (input parent and output in 12 bits, the rest BF16) | 1.48 GB | 2.97 GB |
| Token embedding (replicated; host with `--embedding-host`) | 1.61 GB | 1.61 GB |
| Output head ([split planes](#the-output-head), 12 bits a weight) and its screen | 0.61 GB | 1.23 GB |
| MoE without routed experts, 28 layers (router BF16, latent in 12 bits, shared MXFP8) | 0.65 GB | 1.01 GB |
| Dense FFN, 4 layers; attention and indexer, 8 layers | 0.16 GB; 0.14 GB | 0.31 GB; 0.24 GB |
| MTP layer without experts (`--spec mtp`) | 0.06 GB | 0.09 GB |
| Routed expert banks (host, one copy): 28 Text layers + MTP | 47.9 + 1.7 GB | same |

## Per-sequence state

[`state/decoder_state.h`](../../src/models/mistral5/state/decoder_state.h) and
[`context/storage/state_image.h`](../../src/models/context/storage/state_image.h) hold what a token leaves
for the tokens after it:

| State | Layout | Size |
|---|---|---|
| Main KV (8 attention layers) | 64-token pages, page-major planes per layer: K codes U8 [256], K scales FP32 [2], V codes, V scales, indexer codes U8 [128], indexer scale FP32 [1] | 660 B per token and layer, 5,280 B per token |
| MTP KV (`--spec mtp`) | K and V BF16 [256], indexer codes and scale | 1,156 B per token; each lane one round of drafts past its frontier |
| GDP state (32 layers) | recurrent FP32 [128, 64, Hg] and convolution history BF16 [C, 3] (the last three q\|k\|v inputs) per slot | 24 MiB + 3.1 MiB per slot at tp 1, half per rank at tp 2 |
| Carried hidden | `x_final` BF16 [H] per slot | 6 KiB |
| Replay records (`--spec mtp`) | per lane and GDP layer over the verified window: key BF16 [128, 3Hg, W], value BF16 [64, 3Hg, W], gate FP32 [2, 3Hg, W], conv inputs BF16 [C, W] | |

At tp 2 both ranks hold every KV page (rank 1's pools mirror rank 0's bookkeeping at the same
indices); GDP state and replay records are the rank's heads. A continuation state is a
StateImage (GDP state and `x_final`): `--max-concurrency` plus the context cache's device state
slots of them. S and the block buffers are per call, not state.

### KV in RAM

With `--kv-ram-active` the K/V planes of both pools live in page-locked host memory, one copy for
both ranks (`DsaHostKv`, an `ElasticArena` mapped for every device): rank 0's pool grows and trims
it in steps of 128 pages, rank 1's writes the same bytes at the same addresses. The indexer planes
stay in VRAM, in an elastic arena backed up to the pages in use in the same steps; the rest of their
memory holds elastic columns of the expert slot pool, one slot per layer each, which a growing
conversation takes back between expert windows
([`storage/elastic_index.h`](../../src/models/mistral5/program/storage/elastic_index.h)). Each
attention call stages the rows it reads into a device region
([`execution/kv_staging.h`](../../src/models/mistral5/execution/kv_staging.h)): decode and
verification the selected 4-token blocks through a per-layer block cache (`--kv-ram-cache-blocks`,
4,096 by default); a prompt chunk the visible pages, or the union of its selections when that is
less. One layer of `--kv-ram-region-tokens` (262,144 by default) is always backed for them, the
pages past it follow the conversation in the elastic arena. CausalScoring, resident experts and a
fixed slot count (`RoutedExpertOptions::slots_per_layer`, which `ninfer-serve` always leaves
automatic) keep both fixed: there the region holds the whole context by default, and with a smaller
one a chunk whose visible pages do not fit stages the union of its selections. With the elastic
arena the sums, the logits and the token ids of a prompt cross between two GPUs through host memory,
also with peer access: a wide chunk works in expert slots, which a peer cannot read. The attention
reads the same bytes in the same order, so results are bit-identical to VRAM placement
([Active KV in RAM](active-kv-in-ram.md) describes the mode for Qwen4Exp).

## Execution

### The forward

[`execution/forward.h`](../../src/models/mistral5/execution/forward.h) declares `Forward<Arena>`,
instantiated for execution (`WorkspaceArena`) and for workspace sizing (`WorkspaceLayoutBuilder`:
the same allocations, each Op replaced by its declared scratch); `MtpForward` (`forward/mtp.h`)
is the MTP layer in the same form. One `run(ids, x_final)` processes `ForwardColumns`: W columns
of B lanes (prefill W = T, B = 1; decode W = 1; verification W = K + 1) with their cache
positions, KV execution rows and GDP slots. Every residual write is fused with the reads that
follow it (`wide_residual_step`). [`execution/text_context.h`](../../src/models/mistral5/execution/text_context.h)
adds the head, sampling and the MTP calls; a `ForwardTaps` receives teacher-forcing points.

### Two streams

Each rank runs a block on two streams ([`forward/blocks.h`](../../src/models/mistral5/execution/forward/blocks.h)):

| Step | Stream | Work |
|---|---|---|
| M1 | M | pending write, mixer read and shortcut read; records `shortcut_ready` |
| R1-R2 | R | waits `shortcut_ready`; router, `moe/down`, routed experts into P; records `routed_ready` |
| M2-M3 | M | mixer (X0), its write, the FFN read |
| M4 | M | shared expert (X2); waits `routed_ready`; X1 (captured decode: with X2), latent norm, `moe/up` |

The collectives run on the ExecutionContext's streams, so X1 sits on M after the join; each
stream has its own arena. The serial order on M (`ForwardRank::routed` empty) issues the same Ops
on the same operands and gives the same bits (`ninfer_mistral5_two_stream_tp{1,2}_test`). The MTP
layer runs in the serial order.

R overlaps M only where its kernels find room in the SMs that M's occupy: the registers of a whole
block, and shared memory within the share of the L1 that every ordered launch asks for
([Op development](op-development.md) §4.3). The longest kernel of a GDP block, the GEMV of
`gdp/input`, is bound by DRAM, which a single block an SM keeps busy: at decode widths it loops over
the rows on a quarter of the registers. The router's blocks are one warp of at most 128 registers and
use no shared memory. The route and `moe/down` thus end while that GEMV runs, and the CPU gets its
experts earlier. `moe/down` reads what the router read, not what the selection writes: in the blocks
it computes beside the selection (`ops::linear_beside`).

### Routed experts

[`execution/m5_experts.h`](../../src/models/mistral5/execution/m5_experts.h) defines the
backends, which produce only the FP32 partial P in the latent width; the block computes router,
latent projections, norm and shared expert. The Program builds them per rank
([`program/m5_routed_expert_runtime.cpp`](../../src/models/mistral5/program/m5_routed_expert_runtime.cpp))
from `RoutedExpertOptions` (`--experts offload|resident`; the mapped backend through
`EngineOptions` only):

- **Offload** (default). A device slot cache per expert layer (`moe_slots_relu2` on the slot
  table) and the CPU for the experts no GPU holds (`HostRelu2Executor` as the service of
  `HostMoeMailbox`, [`src/ops/host_relu2/`](../../src/ops/host_relu2/)), inside the round's CUDA Graph; the CPU's
  FP32 partial is added to the GPU's. In a call of up to 8 tokens the kernel of that sum waits for
  the CPU itself (`HostMoeMailboxConfig::kernel_wait`): it starts beside the GPU's experts and reads
  the partial while they run, where a wait of the stream goes on at least 5 us after them. When the
  one GPU of tp 1 computes some of the missing experts on a second stream, the sum starts after both.
  At tp 2 rank 0's backend owns both GPUs' caches (each holding experts of its parity), the mailbox and the
  executor, and the CPU's partial joins rank 0's before X1. The cache policy runs on the host
  between windows (LRU, decayed-frequency
  admission and eviction, an insertion cap per layer and window). Slots per layer come from the
  device memory the Program leaves on the tighter rank, minus the graph allowance and
  `slot_headroom_bytes`, at most ⌈E / tp⌉; fewer than 10 fails at startup.
  Banks, slots and the parents of every Op hold W1 by rows, as the artifact does, and W2 by neurons
  ([`neuron_major.h`](../../src/ops/moe_relu2/neuron_major.h): the same bytes per plane, a
  neuron's codes together), so that the CPU and the GPUs' calls of few columns read the weights of
  the active neurons only ([Routes and bits](#routes-and-bits)). The loader rearranges each expert as
  it reads it (`HostRearrangement` of the load plan), without a second copy, whatever the backend;
  `Model::expert_down_layout` is the one condition: only the banks of the device layers below keep
  the artifact's rows. One kernel ([`bank_copy.cu`](../../src/ops/moe_relu2/bank_copy.cu)) reads the
  bank over PCIe in contiguous bands of 12 KiB and writes the slot. It copies the fills in 5 blocks,
  which bounds the reads in flight to 30 KiB (small reads of the exchange and of the CPU's partials
  do not wait behind a fill), and the prompt's copies below in 16. No fill of this cache goes
  through the copy engine (`ExpertLayout::fill_copy`).
- **Device layers** (offload, `--expert-exclusive-layers N`: less RAM). The first N Text layers hold
  every expert of the rank's parity in their base slots, for good, and the other layers divide the
  slots left along the demand curves (`layer_slot_profile`; the first layers want the most slots, so
  the first seven cost little). No RAM holds their experts: the load plan makes their banks
  load-only (`MaterializationPlan::host_pageable_ranked`), the loader maps them from the artifact
  beside the page-locked allocation, the backend copies them to the slots, W2 rearranged by neurons
  on the way (`StoredDownCopy`), and `construct_model` drops them (`release_pageable_host_weights`),
  1.6 GiB a layer. A call of such a layer is the GPU's alone: no mailbox (its thread waits for the
  first layer above them, `HostMoeMailboxConfig::first_layer`), no partial of the CPU, no fill, no
  copy in a prompt pass. Their slots are never lent, so the prompt's ring and workspace must fit in
  the layers above (`most_device_layers` bounds N), and the policy never sees them: the cache
  counters of `/stats` cover the other layers. An unload retains no host weights then, and the next
  load reads the artifact again.
- **Prefill streaming** (offload, chunks of at least `--stream-min-tokens`, 256 by default): per
  layer `moe_relu2_stream_plan` leaves out the experts no token routes to and runs the rest on the
  GPU, from their slot or copied from the pinned bank into a ring of lent slots, in two copy
  groups. Chunks wider than the Program's arenas run on workspace the cache lends for the prompt
  (`RoutedExpertOptions::prompt_chunk`): the planner sizes it for every 1,024 columns up to 32,768,
  and the backend keeps the widest chunks whose workspace the slots can lend beside the ring, for
  one chunk and for a pass of two, three and four (`planned_pass_widths`; one 16 GB GPU: 19,456,
  15,360, 12,288 and 11,264 columns; two: 16,384 each, 10,240 with seven device layers). The
  page-locked memory follows the choice: the routing log holds the widest pass, the mailbox's
  operands the widest call that does not stream, and tp 2's exchange buffers, made after the backend
  (`construct_host_exchange`), one chunk or the lanes of a pass.
- **Prompt passes** (prefill streaming on the lent workspace): a prefill call runs one pass, block by
  block, every chunk of a block before the next block (`Forward::run_pass`), so a layer's experts are
  copied once for all its chunks. [`prompt_pass.h`](../../src/models/mistral5/execution/prompt_pass.h)
  divides the prompt. A pass and a chunk have a price whatever their columns (one GPU: about 1 s and
  0.5 s, besides 0.1 ms a column), so a prompt takes as few passes as hold it, of equal length, and a
  pass the fewest chunks that fit, at most `RoutedExpertOptions::prompt_pass_chunks` (4; 2 at tp 2)
  and 32,768 columns. At tp 2 a pass of 8,192 columns or more takes two, whose exchanges overlap:
  16,263 tokens take 2.21 s this way and 2.45 s in one chunk. The chunks of a pass of several have
  at least 4,096 columns; they end at the capture and rewrite frontiers as the chunks of one call
  each do, and run the same kernels. From the second on the GDP state advances in place in the
  destination slot, and each keeps S and its pending write on the lent workspace. A prefill step,
  the unit of progress and cancellation, is one pass, or more where the scheduler counted fewer
  steps for the prompt (`prefill_step`). Chunks of a prompt with images run one by one, and so does
  every chunk when `--stream-min-tokens` is above 4,096: a later chunk of the pass could then be too
  narrow to stream.
- **Resident**: every expert of the rank's parity copied once to the device at startup.
- **Mapped**: every expert read in place from the host bank over PCIe.

The CPU threads are `--expert-cpu-threads`, or one per CPU of `--expert-cpus`, or by default one
per allowed physical core (at most 64, one core left to the main thread when no SMT sibling is
free; `auto_relu2_expert_cpu_threads`), logged at startup. They claim the work of a call piece by
piece, and one whose core runs another process when the call starts is not waited for
(`HostCpuPool::run_claimed`). Without a backend (the forward driver)
rank r computes the contiguous IDs `[r·E/2, (r+1)·E/2)` with `moe_bank_relu2` over the banks.

Host memory bandwidth bounds the CPU's part, so the executor reads as little as the math allows:
all of W1, and of W2 the scale words and the codes of the neurons that relu² leaves active (10–20 %
in decode), about 2.0 MB of an expert's 3.34 MB. A slice of 256 neurons is the unit of work of a
thread, both matrices at once: the activations of 32 neurons name the weights to prefetch, whose
outputs run 32 neurons later. AVX-512 BF16 and AVX2 kernels read the same bank; their sums run in
different orders ([`host_relu2_executor.h`](../../src/ops/host_relu2/host_relu2_executor.h)).
`ninfer_host_relu2_bench` times the calls on cold experts against a budget per byte read.

An expert gives the same value wherever it runs up to the order of the FP32 sums: GPU Ops and
CPU executor share the MXFP4 decode and the one BF16 rounding of h. The GPU has two orders for
W2 h, both independent of the call's other columns: a narrow call (up to 8 tokens, or on average
at most 4 columns an expert) sums the active neurons alone, a wide one runs tensor-core tiles over
all of them. A column's bits from the CPU depend neither on the number of threads nor on the other
columns of its call. With the offload backend the residency depends on the history and timing of
earlier windows, so two runs of the same request can differ in the last bits of P and, at near
ties, in tokens.

### Routes and bits

| Op | Narrow route | Wide route |
|---|---|---|
| BF16 Linear, family shapes ([`shapes/mistral5.cu`](../../src/ops/linear/bf16/shapes/mistral5.cu)) | T ≤ 16: GEMV | T > 16: TMA tensor-core tiles, the generic tiled kernel's bits |
| Linear over split planes ([`split_linear.cu`](../../src/ops/linear/split_bf16/split_linear.cu)) | T ≤ 16: GEMV, one row a warp; T ≤ 4 on the tall input parent: two blocks an SM, whose warps take the rows from a counter beside the planes | T ≤ 384: tensor-core tiles, the planes streaming into registers; beyond, the BF16 tiles over slices of rows unpacked to the workspace; the bits of the BF16 Linear at every T |
| GDP | decode and verification: `gdp_decode_layer` (conv, step or records, gate-norm in one launch) | prefill: `gdp_conv_silu`, `gated_delta_product` (recurrent below 4 columns, chunked from 4), `gdp_output_gate_norm` |
| `dsa_select` | visible keys ≤ 2048: all of them, no scores | scores and top-k; from 16 columns, rows past 20,480 keys pass a filter before the exact top-k, same selection |
| `dsa_attention` | the call's width decides how each column's keys split over CTAs | |
| Routed experts ([`moe_relu2`](../../include/ninfer/ops/moe_relu2.h)) | T ≤ 8, or T · 10 columns on at most 4 an expert (204 tokens on 512 experts): W1 by tensor-core tiles, then W2 over the neurons with h > 0 of an item's columns, the only codes it reads | both matrices by tensor-core tiles, the codes of W2 turned to rows as they are read; h has the bits of the narrow route, o its own FP32 sum order |
| `moe_sigmoid_route` | per-column routes | from `kMoeSigmoidRouteWideMinColumns` columns the wide route, same bits |

`gated_delta_product_replay_record` gives the outputs of `gated_delta_product_batch_update`
applied column by column, and the fold publishes the state the batch update would publish over the
committed columns, bit for bit. Consequences:

- Two executions with the same call boundaries and the same expert residency give the same bits.
- Prefill and decode of the same tokens agree within the Ops' oracle criteria, not bit for bit;
  a teacher-forcing comparison must fix the block structure it compares.
- A decode row's bits may depend on the other rows of its round (the attention's split follows
  the call width).

### The output head

A round reads the head for few of its logits: the sampler keeps at most 20 candidates of a column, a
draft one. The devices hold it in the split planes of
[`split_bf16.h`](../../include/ninfer/ops/split_bf16.h) (`QType::BF16_SPLIT12`,
`Bindings::split`): the artifact's BF16 words in 12 bits a weight, 8 in a high plane and 4 in a low
one, with no BF16 copy beside them. [`head_f32_screened`](../../include/ninfer/ops/m5_head_screen.h)
finds the rows that can be read and computes those alone:

1. **Bound.** The high plane gives an estimate of every logit; 64 norms a row, built at startup
   (72 bytes a row), give the most that the low plane and the rounding of the sums can add to it
   (Cauchy-Schwarz over 64 groups of positions). No logit exceeds its bound.
2. **Cut.** The exact logits of the best row in each of the 64 tiles of 16 rows with the largest
   bounds: their 20th (for a draft their first) is no larger than the head's.
3. **Rows.** Those whose bound reaches the cut in some column are computed from both planes, with
   `head_f32`'s bits; the others read -inf.

The bound is certain, not statistical: tokens and probabilities are those of the whole head. Over the
hidden states of three texts, a round of two columns computes a median of 457 of rank 0's 131,072
rows and 2,089 of rank 1's, whose rarer tokens have logits closer together. At tp 2 the planes and
the norms take 0.19 GB per rank less than the BF16 words, which the expert slots get, and rank 1
hands its rows over as a list in pinned memory instead of its half of the logits
(`TextContext::leading_logits`, [`execution/head_screen.h`](../../src/models/mistral5/execution/head_screen.h)).

Decode rounds of up to 32 columns and the drafts take this route. Every row is computed (`head_f32`
over both planes) for a prompt's last column, for the drafts' log-probabilities (`--adaptive-draft`),
and in rounds with penalties, token masks or validation, whose choice can lie past the first 20.
CausalScoring keeps the BF16 head and its tensor-core Linear.

### Decode graphs

Ordinary decode captures one CUDA Graph per exact batch size B; MTP rounds one per verified width
and B. Resource tiers of the visible key count (up to 128, 512, ... 32768, then the capacity)
share one node topology ([`planning/graph_profiles.cpp`](../../src/models/mistral5/program/planning/graph_profiles.cpp)).
At tp 2 a graph holds both ranks' nodes and launches once from rank 0's stream
([`program/graphs.cpp`](../../src/models/mistral5/program/graphs.cpp)). Prefill, scoring and
`--no-cuda-graph` run eagerly; without peer access their exchanges use a `HostExchange`. In a
prompt pass (below) every chunk's exchanges take their own lanes of the split all-reduces
(`allreduce_sum_begin/finish`, `allreduce_sum_f32_begin/finish`): a block runs in three parts
(mixer, FFN, join), each for every chunk before the next part, so a chunk's exchange moves while the
other chunks compute. The lanes have page-locked buffers for 16,384 columns (150 MB per chunk and
GPU); wider chunks, and passes of one chunk, keep the one-call exchanges.

Both ranks need a chunk's whole DSA selection, whose cost grows with the visible keys. At tp 2 a
prompt chunk of at least 1,024 columns over at least 16,384 visible keys splits it: each rank
selects for half the columns and `ops::allgather_halves` exchanges the halves. A column's selection
depends on that column alone, so the result is that of one call. An artifact whose half selection
(2 `top_k` bytes per column) exceeds the one-call exchange buffers keeps the whole one on each rank.

### Several requests

`--max-concurrency` 1 to 8 (`kMaximumConcurrency`). A prompt chunk runs one lane; a decode round
of B lanes is one forward of B columns (or B × (K + 1) in an MTP round). The lanes share the KV
pools: a request leases KV pages on demand, a window of its remaining output
(`EngineOptions::kv_lease_window_tokens`) extended at round boundaries. With `--round-columns N`
an MTP round of B > 1 rows whose B × (K + 1) columns exceed N verifies `max(2, N / B)` columns
per row instead.

### Speculative decoding

With `--spec mtp --draft-tokens K` and an `mtp` component
([`program/speculative/mtp.cpp`](../../src/models/mistral5/program/speculative/mtp.cpp)), each
round of B rows:

1. **Verification.** The Text forward over the anchor and the K drafts (W = K + 1 columns per
   row) in record mode: the GDP layers write replay records instead of their state, the attention
   layers append K/V from the frontier; the FP32 head and its argmax (`target_verify_accept`).
2. **Acceptance** (`speculative_accept_greedy_drafts`). A greedy row keeps the longest draft
   prefix equal to the argmax, then the correction or the bonus token. A sampled row accepts each
   draft with the target probability and draws from the residual distribution at the first
   rejection (the draft distribution is one-hot): its tokens follow the target distribution but
   need not equal those of a decode without drafts at the same seed.
3. **Commit.** When the Program resolves the round, the GDP fold (`GdpReplayFoldPlan`, at the
   width the round verified) writes each row's state after its accepted prefix; rank 1 folds its
   own records with the same rows. KV past the committed frontier is rewritten before any query
   sees it.
4. **Drafting.** The MTP layer over the verified columns with the shifted ids appends its K/V for
   the licensed columns; the accepted column's x' proposes the first draft, then K − 1
   autoregressive MTP steps propose the rest (FP32 head, argmax).

The prompt runs the MTP layer over its columns too: K/V append only, except the last column,
which proposes the first round's drafts. Acceptance per draft position is reported in
`RuntimeStats`.

- **Draft shortlist.** The MTP proposes over a shortlist of token IDs when one is given:
  `EngineOptions::speculative.draft_shortlist` (a file of IDs, `#` comment lines; `"none"`: the
  full vocabulary), by default the sidecar `<artifact stem>.draft_shortlist.txt` beside the
  artifact, written by [`m5_draft_shortlist.py`](../../tools/m5_draft_shortlist.py). Its head is
  rows [0, P) of rank 0's output head (a view; Tekken IDs are 1000 + BPE rank, so low IDs are
  frequent) and the other IDs' rows copied, to rank 1 at tp 2
  ([`execution/draft_shortlist.h`](../../src/models/mistral5/execution/draft_shortlist.h)).
  Verification keeps the full head. A shortlist without MTP is refused.
- **`--prompt-lookup`**: a one-row round may verify a suffix-drafter window from the request's
  own tokens, or the next rows of a table whose numbers count on
  ([`series_drafter.h`](../../src/core/series_drafter.h)): up to 31 drafts with
  `--max-concurrency 1`, else up to 7. Windows are one or two
  columns wider than the base one, or 8, 16 or 32; those of 16 and 32 draft only `--draft-tokens`
  MTP tokens for the next round.
- **`--adaptive-draft N`**: the MTP drafts N tokens and a one-row round verifies the window their
  log-probabilities favour.

## Program and Engine integration

### The contract

The common cores ([`program/runtime_types.h`](../../src/models/mistral5/program/runtime_types.h))
instantiate the Program contract of the paged-KV families
([`context/program.h`](../../src/models/context/program.h)). `ProgramImpl`
([`program/program_impl.h`](../../src/models/mistral5/program/program_impl.h)), over 1 to 8 lanes,
derives from their [`ContextStore`](../../src/models/context/context_store.h), which holds
planning, captures, transactions and the page and StateImage stores with Host and disk tiers, and
adds the sequence plan (`planning/`), prefill, decode and graphs, MTP rounds (`speculative/`) and
the second rank (`tp2/`). What is the model's own: the DSA pools, the GDP
StateImage and replay records, and the routed-expert runtime, whose expert windows wrap every
execution that runs experts. Every prefill splits at the prompt's rewrite frontiers.

### Engine hooks

The Engine reaches the family through its row in
[`families.cpp`](../../src/models/families.cpp) ([Engine architecture §3.6](engine-architecture.md#36-model-families)):
`is_mistral5` compares the Text component's `architectures` and `model_type`, and `start_engine`
([`instance.cpp`](../../src/models/mistral5/instance.cpp)) runs `construct_model` (option checks,
which refuse masked scripts and loop contrast; load, sequence planning, KV capacity, Program) and
builds the common cores over `mistral5::ModelInstance`. The reasoning EOS guard is refused and no
host weights are kept across an unload; the generation core saves the disk tier at shutdown.

### Prefix reuse

Prefix reuse follows the Qwen contract ([resource scheduling and context cache](resource-scheduling-and-context-cache.md)).
A checkpoint is the KV pages of both pools up to its frontier and a StateImage; the frontend
gives each chat prompt a TurnClosure checkpoint at its end (a ResponseReplay checkpoint at the
start of the last assistant message for a continuation) and execution frontiers at every
assistant message's start. Shared prefixes are captured at the client's cache markers and, for a
request with tools that allows engine-chosen shared prefixes, after `[/AVAILABLE_TOOLS]`. The
Host tier (`--host-kv-mib`, `--host-state-slots`) parks KV pages and StateImages in page-locked
memory; at tp 2 a parked page of the replicated pools keeps one copy that both ranks restore,
while a StateImage keeps both ranks' halves. The
disk tier (`--disk-cache-dir`) keys its files by the format, tp, KV and speculative settings and
the page and StateImage layouts; it writes retained conversations after `--disk-cache-idle-ms` of
inactivity and at a clean shutdown, and `ninfer_mistral5_prefix_reuse_disk{,_mtp_tp2}_test`
resume a conversation saved at shutdown in a new Engine. A resume under MTP first runs the MTP bridge: one MTP column at
the checkpoint's last position, from its retained `x_final` and the first resumed token, which
completes the MTP pool up to the frontier.

### Capacity

`--max-context` is at most `max_position_embeddings`; `--prefill-chunk` a multiple of 128 (the
automatic chunk is 1,024; wider prompt chunks run on lent workspace with prefill streaming). One
pool of 64-token pages serves the C = `--max-concurrency` lanes: an explicit `--kv-capacity` is at
least `max_context` and between `max(pages(max_context), C)` and `C × pages(max_context)` pages.
With the offload backend an automatic capacity becomes `C × max_context` tokens (the expert slots
take the memory the KV leaves); otherwise it resolves symmetrically over both ranks' free memory.
A prompt over `max_context` is refused with `ContextLengthExceeded`.

## Frontend

[`frontend/`](../../src/models/mistral5/frontend/) is the library `ninfer_mistral5_frontend`
behind the Engine's frontend contract. It reads no chat template file.

- **Tokenizer** ([`tokenizer.h`](../../src/models/mistral5/frontend/tokenizer.h)): Tekken from
  `tekken.json`, as `mistral_common` runs it (control tokens first, then the vocabulary by BPE
  rank; the o200k split without contractions, digits grouped by three). `tokenize_text`
  recognizes control-token spellings; the chat encoder never does.
- **Chat format v15** ([`chat_template.h`](../../src/models/mistral5/frontend/chat_template.h)),
  built as IDs, control tokens between the Tekken encodings of the texts:
  `<s>`, then `[SYSTEM_PROMPT]…[/SYSTEM_PROMPT]`; before the first user message
  `[AVAILABLE_TOOLS]…[/AVAILABLE_TOOLS]` and `[MODEL_SETTINGS]{"reasoning_effort": "e"}[/MODEL_SETTINGS]`;
  `[INST]…[/INST]`; assistant `([THINK]…[/THINK])text([TOOL_CALLS]name[ARGS]arguments)*</s>`;
  `[TOOL_RESULTS]…[/TOOL_RESULTS]`. Developer messages are system messages, consecutive user (and
  assistant) messages merge with `"\n\n"`, consecutive tool results are ordered by their call's
  position. Refused: media parts, an empty assistant message, a final assistant message of a new
  turn, tool definitions that are not function objects.
- **Reasoning effort**: the request's effort, else `chat_template_kwargs.reasoning_effort`, else
  the lowest accepted effort when `enable_thinking` is false, else `tekken.json`'s default. An
  effort the checkpoint does not accept takes the nearest accepted one on
  none < minimal < low < medium < high < xhigh < max (the higher on a tie); the server maps none,
  off, minimal and low to low, medium and high to high, xhigh and max to max.
- **Output channels** ([`output_parser.h`](../../src/models/mistral5/frontend/output_parser.h)),
  as vLLM's `MistralParser` reads the v15 format: `[THINK]` opens reasoning, `[/THINK]` closes it,
  `[TOOL_CALLS]name[ARGS]arguments` is one call, ended by the next `[TOOL_CALLS]` or `</s>`. A call
  whose arguments are not a JSON object, whose name is empty or outside `[A-Za-z0-9_-]`, or that
  names a tool filtered out for the turn becomes content; one still open when the output is cut
  stays content. `</s>` and the control tokens that open a turn the model does not write end it.
- **Thinking**: a chat prompt does not start in reasoning; the model opens `[THINK]` itself
  (`PromptSummary::may_open_reasoning`: thinking budgets and the answer reserve apply). A
  thinking budget closes it with the forced token `[/THINK]`, after which the reply goes on as
  content.
- **Structured output** ([`models/output_constraint.h`](../../src/models/output_constraint.h),
  [client contract](../serving/structured-output.md)): the turn is a `text::TurnFrame` whose
  reasoning is `[THINK]…[/THINK]`, at most once (a model cut by its thinking budget would open it again), and whose content follows directly; a token
  prompt has the content alone. The two control tokens are in the grammar's vocabulary under a
  private spelling that no UTF-8 text contains, so an answer that spells `[/THINK]` stays text; the
  other control tokens are never legal. The Program masks the logits on the GPU, for the main head
  and the verified drafts ([`grammar_masks.cpp`](../../src/models/context/grammar_masks.cpp)).
- **Sampling defaults**: temperature 1.0, top-p 1.0, min-p 0.005, top-k off, with and without
  reasoning.

## Numerics and validation

### Rounding points

S is FP32 and each read rounds once, after its norm; a write adds `f32(u0) + f32(u1)` in FP32.
Every projection rounds its output to BF16; the GDP rounds q, k, v and y and keeps its state in
FP32; the MoE rounds z and h, keeps the expert products and P in FP32 and rounds the latent norm
once (`rmsnorm_f32`); the head's logits are FP32 (`head_f32`). Each Op's header states its own.

### Declared deviations from the reference

| Deviation | Where |
|---|---|
| Dense weights are the MXFP8 words of the reference's load-time quantization, not the BF16 values stored in the checkpoint | `tools/convert/mistral5.py` (`mxfp8_from_qscale`) |
| Every Use takes BF16 activations; the checkpoint's `quantization` block declares dynamic FP8 activations, and the reference serves the experts as MXFP4 × MXFP8 | `weights.h`, `moe_relu2.h` |
| S stays FP32 and a read's mixture is normalized unrounded; the reference keeps S in BF16 and rounds the read to BF16 before its norm | `wide_residual.h` |
| `dsa_attention` rounds Q and the decoded K/V to FP16 for its products and P to FP16 before P·V; the MTP layer's V goes from BF16 to FP16 | `src/ops/dsa/attention.cu` |
| At tp 2 the mixer (X0) and shared or dense FFN (X2) partials are rounded to BF16 before a BF16 all-reduce | `forward/blocks.h` |
| Sampled rows (and the acceptance of their drafts) draw from the BF16 copy of the FP32 logits; greedy rows and MTP drafts take the argmax of the FP32 logits | `text_context.h` (`SampleRequest`), `speculative/target_verification.cpp` |
| CausalScoring projects the head in BF16 and takes the FP32 log-softmax of BF16 logits | `ProgramImpl::causal_score` |

### Validating a change

1. **Ops** ([Op development §6](op-development.md#6-qualification)): `ninfer_<op>_test` for
   `wide_residual`, `gdp_conv_silu`, `gdp_output_gate_norm`, `gated_delta_product{,_chunked}`,
   `gdp_replay_fold`, `gdp_decode_layer`, `dsa`, `dsa_staging`, `linear_relu2`, `m5_head_screen`,
   `m5_linear_shapes`, `linear_bf16_mistral5`, `split_bf16`, `linear_split_bf16`, `m5_route_wide`,
   `moe_relu2{,_stream}`, `host_relu2`.
2. **CPU** (no artifact): `ninfer_mistral5_config_test` (the released `params.json`, the block
   table, rejections), `ninfer_mistral5_shard_map_test` (every parameter at tp 1 and 2),
   `ninfer_mistral5_decoder_state_test` (pool bytes per token, plane order, GDP pool and records),
   `ninfer_mistral5_frontend_test` (with `NINFER_TEST_MISTRAL5_TOKENIZER_DIR`: tokenizer, chat
   format and parser against `mistral_common` and vLLM's parser, `tokenizer_fixture.json`).
3. **Loading and forward** (`NINFER_TEST_MISTRAL5_ARTIFACT`, synthetic or released):
   `ninfer_mistral5_loading_tp{1,2}_test` (every device parent against its host-applied slice, the
   split planes unpacked, the routers widened; `ninfer_mistral5_split_parents_test` encodes matrices
   and `ninfer_mistral5_draft_shortlist_test` gathers the drafts' head rows without an artifact);
   with `NINFER_TEST_MISTRAL5_IDS`, `ninfer_mistral5_two_stream_tp{1,2}_test` (two streams
   against the serial order, every tap byte-identical) and `ninfer_mistral5_prompt_pass_tp{1,2}_test`
   (passes of four chunks, two at tp 2, against the chunks one by one, S after every block and the
   logits byte-identical); `ninfer_mistral5_prompt_pass_tail_tp{1,2}_test` runs a pass whose last chunk
   is the narrower one through `TextContext::prefill_chunk` and compares the last column it leaves
   for the Program's tail copy with the one of the chunks run alone. `ninfer_m5_experts_test` and `ninfer_m5_experts_synth_test` check the
   backends against FP64.
4. **By hand**: `ninfer_mistral5_tf_driver --mode score` writes a `tfdump/1` dump (FP32 logits,
   S after every block, routes, selections) to compare with a reference dump of the same ids
   (`tools/ref_q4/tf_compare.py`); `--mode generate` and `ninfer_mistral5_engine_driver
   --reference` pass a greedy run whose first divergence from the reference greedy falls where
   the reference's top-1/top-2 margin is below `--margin` (0.3); `ninfer_mistral5_mtp_check`
   compares the MTP layer's logits with a reference dump.
5. **Engine** (`NINFER_TEST_M5_ARTIFACT`, an artifact with `mtp`):
   `ninfer_mistral5_mtp_engine{,_tp2}_test` (greedy MTP rounds equal the no-draft route and
   oracle drafts, a cancelled row, a continuation through the MTP bridge),
   `ninfer_mistral5_prefix_reuse{,_tp2,_mtp_tp2}_test` (endpoint resume, a shared chat prefix
   against a fresh Engine, an unrelated prompt from the root), and the same with the KV in RAM:
   `ninfer_mistral5_mtp_engine_kvram{,_tp2}_test`, `ninfer_mistral5_prefix_reuse_kvram{,_mtp_tp2}_test`;
   `ninfer_mistral5_prompt_pass_engine{,_tp2}_test` (long prompts with and without passes: tokens,
   resumes, a cancelled prefill, two lanes, a narrow rest; only the released artifact has the
   expert slots).

The Program reads its validation hooks from `EngineOptions::validation` (`ValidationOptions` in
[`types.h`](../../include/ninfer/types.h)) once, at construction
([`program/validation_hooks.h`](../../src/models/mistral5/program/validation_hooks.h)); the family
reads no environment variable. The hooks that change tokens refuse to start without
`validation.enabled`:

| Field | Effect | Used by |
|---|---|---|
| `enabled` | admits the token-changing hooks | the Engine tests |
| `expert_freeze` | offload backend: residency decided by the prompt windows alone (`FreezeAfterPrompt`) or no insertion at all (`FreezeAll`), so runs place every expert alike | `ninfer_mistral5_mtp_engine_test`, `ninfer_mistral5_prefix_reuse_test` (`FreezeAll`) |
| `mtp_no_drafts` | every round verifies its anchor alone: greedy through the verification route | `ninfer_mistral5_mtp_engine_test` |
| `mtp_oracle` | a round whose ledger prefixes a line of the file drafts that line's next tokens | `ninfer_mistral5_mtp_engine_test` |
| `forced_tokens` | a matching sequence commits the file's tokens (teacher forcing through decode or verification) | validation drivers |
| `mtp_extent_cap` | verify at most k proposals per round | validation drivers |
| `mtp_calibration_log` | per verified round: extent, accepted, the drafts' log-probabilities | validation drivers |
| `round_log` | per decode round: kind, frontier, extent, accepted, round and host-gap times | validation drivers |
| `top2_log` | per decoded position: the target's two largest logits | validation drivers |

A change whose produced values are bit-identical, proven by exact comparison of two dumps (with
frozen expert residency), needs only that proof. With `FreezeAfterPrompt`, set
`NINFER_QWEN4_FILL_PUBLISH_LAG=1` too ([diagnostics](../capy-flash/diagnostics.md)): the layers a wide
prompt chunk borrowed get their experts back during the first decode rounds, and without it the speed
of those copies decides which experts the CPU still computes.

## Where things are

| Path | Responsibility |
|---|---|
| `src/models/mistral5/config.{h,cpp}` | Text config, block table, `is_mistral5` |
| `weights.h`, `model.{h,cpp}`, `load.{h,cpp}`, `load/bindings.{h,cpp}` | logical parameter names, load plan, bindings, expert bank spans |
| `load/sharding.{h,cpp}`, `execution/tp.{h,cpp}` | tp 2 placement rules; `shard_text_config` |
| `load/split_parents.{h,cpp}` | BF16 parents kept as split planes, FP32 parents of BF16 values as BF16 |
| `execution/parameters.{h,cpp}`, `execution/program_parameters.h` | native operands per rank, stacked parents |
| `execution/forward.{h,cpp}`, `execution/forward/*.h`, `execution/m5_tfdump.{h,cpp}` | the Text forward, two streams, the MTP layer, workspace planning; teacher-forcing dumps |
| `execution/text_context.{h,cpp}`, `execution/draft_shortlist.{h,cpp}`, `execution/head_screen.{h,cpp}` | head, sampling, MTP calls; the draft shortlist head; the output head's screen |
| `execution/m5_experts.{h,cpp}`, `execution/m5_expert_stream.{h,cpp}`, `m5_layer_profile.h`, `m5_slot_curves.h` | routed-expert backends, prefill streaming, slot profiles |
| `execution/kv_staging.{h,cpp}`, `state/` | KV in RAM staging; decoder state, StateImage, shared host arena |
| `program/` | the Program over the common context store (`planning/`, `speculative/`, `tp2/`, validation hooks, expert runtime) |
| `instance.{h,cpp}`, `chat_format.h` | model instance, startup checks, KV capacity, Engine start; the chat format and reasoning efforts serving reads |
| `frontend/` | tokenizer, chat format, output parser and session, prepared prompt, image processor (`processor.{h,cpp}`) |
| `vision_config.h`, `execution/vision.{h,cpp}` | the vision component's geometry; the streaming Pixtral encoder |
| `include/ninfer/ops/{wide_residual,gated_delta_product,dsa,dsa_staging,linear_relu2,moe_relu2,moe_relu2_stream,m5_head,m5_head_screen}.h`, `rope_pixtral_2d` in `include/ninfer/ops/rope.h` | the Op contracts this family added; implementations in `src/ops/<family>/`, the CPU executor in `src/ops/host_relu2/` |
| `src/ops/linear/bf16/shapes/mistral5.cu`, `src/ops/linear/split_bf16/`, `src/ops/linear/mxfp8/mxfp8_dispatch.cpp` | the family's BF16 shapes, those kept in split planes, the MXFP8 problems |
| `tools/convert/mistral5.py`, `mistral5_recipes.py`, `mistral5_vision.py`; `tools/capy_flash/mistral5_vision.py`; `tools/ref_m5/`; `tools/m5_draft_shortlist.py`, `tools/m5_slot_curves.py` | checkpoint adapter and recipe, the vision component; `add_vision.py`'s Mistral 5 path; conversion check, tokenizer fixtures, the Pixtral reference; draft shortlist; per-layer slot curves |
| `tests/models/mistral5/` | config, shard map, decoder state, loading, frontend, experts, forward and Engine drivers, MTP and prefix-reuse tests |

## Vision

The release's vision encoder is a Pixtral tower (`params.json`'s `vision_encoder`): patches of 14 pixels, 30 blocks of
width 2048 (16 heads of 128, RMSNorm, SwiGLU 6144) with Pixtral's 2-D RoPE (pairs 0..31 rotate by the patch row,
32..63 by its column, `rope_pixtral_2d`), `pre_mm_projector_norm`, a 2 x 2 patch merger (8192 to 2048) and an adapter
to the text width (2048 to 3072, tanh GELU, 3072 to 3072). `tools/convert/mistral5_vision.py` writes it as the
`vision` component in BF16, q|k|v and gate|up stacked, the merger's columns reordered from the checkpoint's
`d * 4 + k` to `k * Hv + d` so that the merge is a reshape of four consecutive patch columns
([`vision_config.h`](../../src/models/mistral5/vision_config.h) holds the geometry the loader checks).

- **Preprocessing** ([`frontend/processor.cpp`](../../src/models/mistral5/frontend/processor.cpp)) is
  mistral_common's `ImageEncoder`: alpha over white, the longer side capped at 1540 with Python's half-to-even
  rounding, a grid of `ceil(w / 28) x ceil(h / 28)` merged tokens, OpenCV INTER_AREA with OpenCV's own scale
  (`1 / (out / in)`), CLIP normalization, the patch rows in merge-block order.
- **Tokens:** each row of merged tokens is `[IMG]` (id 10) per token and `[IMG_BREAK]` (12), the last break replaced
  by `[IMG_END]` (13); every row of `[IMG]` is one token span of the item. Chat format v15 joins the text parts of a
  message with nothing and messages with `\n\n`; an image ends a text run, and `_maybe_put_image_first` moves a
  single trailing image before the text.
- **Encoder** ([`execution/vision.cpp`](../../src/models/mistral5/execution/vision.cpp)): the weights are
  HostMapped and stream stage by stage (the patch embedding; per block the attention, gate|up, down; the merger; the
  adapter) through two 48 MiB slots of the encoding rank's workspace on a copy stream, so the tower holds no VRAM
  between images. Block and streaming are the towers' shared ones ([shared blocks](block-specs.md)). At `--tp 2`
  the other rank receives the merged embeddings (vision::PrefillSession).
- **Prefill:** a chunk reads every image whose rows start in it while they fit a handoff of 8192 merged
  tokens, side by side (`vision::PrefillSession::enable_multi_item`); `Forward::embed` scatters their rows
  into the token embeddings before the wide residual; the MTP
  layer's shifted input reads the same rows one column earlier (a chunk cut before an image ends one column early so
  that column runs in the image's chunk). The resident prefix identity mixes each image's identity after its last
  row, so two images of one size never share a cached prefix; sequences with images stay off the disk tier, whose
  blocks are keyed by token ids.
- **Validation:** `tools/ref_m5/pixtral_ref.py` is the reference (vLLM's Pixtral and mistral_common's
  preprocessing, PyTorch on the CPU) and `tools/ref_m5/compare_tower.py` exports its pixels and compares the
  engine's taps. The tower (`tests/models/mistral5/m5_vision_driver.cpp`, not in ctest): the output is within the
  BF16 reference's own distance from FP32 (0.139 vs 0.140 relative L2). The preprocessing
  (`m5_processor_check.cpp`, not in ctest): the same grids, max |d| 0.0078 on five images (the check allows
  0.02). `ninfer_mistral5_vision_processor_test` (ctest, CPU) checks the token grid, `resize_area` against
  OpenCV's INTER_AREA and the image rows of the chat.
