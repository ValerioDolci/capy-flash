# Inkling 2 model reference

This reference defines the mathematics of `Inkling2LoopForCausalLM` (`inkling2_loop_text`), the
Text backbone of Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`), and how the family
`src/models/inkling2/` implements it: artifact, loading, two-rank tensor parallelism, per-sequence
state, the forward, the vision tower, the DSpark drafter and speculative decoding, the Program and
the frontend. The
family shares no model code with
`src/models/qwen3_5/`; it reuses the Engine cores, the Ops and the artifact layer.

[Engine architecture](engine-architecture.md) defines ownership and execution;
[artifact container](artifact-container.md) the stored objects and bindings;
[tensor formats](tensor-formats.md) the NVFP4 representation;
[two-GPU tensor parallelism](tensor-parallel.md) the transports and two-device graphs;
[Op development](op-development.md) the Op contracts and their qualification.

The upstream authority is the Transformers implementation `models/inkling2_loop`
(`modeling_inkling2_loop.py`, with the load-time transforms of `core_model_loading.py` and
`conversion_mapping.py`).

## Scope

| Supported | Not supported |
|---|---|
| Text generation and CausalScoring through the public Engine (`ninfer-serve`, `ninfer-perplexity`) | Images in CausalScoring |
| Images in chat prompts with `--vision` and an artifact with the [vision component](#the-vision-component) ([Images](#images)), the tower on the rank of `--vision-device` | Video |
| `--tp 1` and `--tp 2`; the released model's weights need two 16 GB boards, synthetic checkpoints run at either width | `--kv-dtype` other than `bf16` |
| Speculative decoding (off by default in the server; `capy-serve-inkling2-mini.sh` passes `--spec auto --draft-tokens 3`) with the checkpoint's DSpark drafter (artifact component `mtp`): `--spec mtp --draft-tokens K`, or with a DFlash2 drafter (component `dflash2`): `--spec dflash2 --draft-tokens K`, or with both and the one that proposes (or none) chosen every round: `--spec auto --draft-tokens K`; on greedy and sampled rows | `--lm-head-draft`, `--adaptive-draft` |
| One request at a time by default (`--max-concurrency 1`); `--max-concurrency 2` to `16` with `--no-prefix-reuse` decodes the active requests together ([Several requests](#several-requests)) | More than 16 requests at a time; the context cache with more than one |
| Prefix reuse at `--max-concurrency 1`: the finished sequence's endpoint and its prompt-end anchor, device only | Shared prefixes, several catalogued conversations, `Retain` sources, Host and disk tiers (`--disk-cache-dir` is refused) |
| Greedy decoding and host sampling (temperature, top-k up to 20, top-p, min-p, presence and frequency penalties) | |
| Tool calls (JSON), thinking budget, stop tokens and strings, structured output ([frontend](#frontend)) | `tool_choice` other than automatic (`required`, allowed names, `parallel=false`, strict constraints) |
| Decode replayed from CUDA Graphs captured at startup, one more per batch width above one lane (`--no-cuda-graph` keeps it eager) | Continuation of a final assistant message |
| `--embedding-host`: the token embedding in one mapped page-locked host copy ([Embedding in host memory](embedding-host.md)) | |
| Loop contrast (LoopCD, `--loopcd`, off by default): [below](#loop-contrast-loopcd) | Guidance limited to the answer or to some tokens (other implementations: [differences](#loop-contrast-loopcd)) |

The refusals live in `parse_config` ([`config.cpp`](../../src/models/inkling2/config.cpp)),
`Startup::validate` ([`instance.cpp`](../../src/models/inkling2/instance.cpp)), the checks every lane
family shares ([`lanes/options.cpp`](../../src/models/lanes/options.cpp)) and the frontend.
The Program accepts K from 1 to 7 (the drafter's block of 8 holds the anchor and 7 proposals);
the server's command line accepts 1 to 5 for `--spec mtp`, as for the Qwen models, 1 to 15 for
`--spec dflash2` and 1 to 7 for `--spec auto`
([`speculative_options.h`](../../src/product/speculative_options.h)). An artifact without the
selected component (`mtp`, `dflash2`) starts and decodes without a drafter; `--spec auto` refuses an
artifact without both.

## Configuration

The Text config is the checkpoint's `text_config` verbatim plus `architectures`.
`parse_text_config` reads every member or checks it against the one supported value; an unknown
member is an error. `is_inkling2` accepts exactly the architecture/`model_type` pair above.

| Quantity | Inkling 2 Mini | Config field |
|---|---:|---|
| Hidden width H | 2304 | `hidden_size` |
| Physical layers; global layers | 24; 5, 11, 17, 23 | `num_hidden_layers`; `(i + 1) % 6 == 0` (fixed rule) |
| Q heads / KV heads / head dimension D | 24 / 8 / 128 | `num_attention_heads`, `num_key_value_heads`, `head_dim` |
| Relative state width dr; relative extent (global) | 16; 1024 | `d_rel`, `rel_extent` |
| Sliding window (local window and local relative extent) | 1024 | `sliding_window_size` |
| q/k clip, relative clip | √512 ≈ 22.63, 8.0 | `qk_l2_clip_threshold`, `rel_l2_clip_threshold` |
| Log scaling α, floor F | 0.1, 8192 | `log_scaling_alpha`, `log_scaling_n_floor` |
| Short-convolution taps K | 4 | `sconv_kernel_size` |
| Experts E / selected k / expert width F; route scale | 128 / 8 / 1152; 8.0 | `n_routed_experts`, `num_experts_per_tok`, `intermediate_size`, `route_scale` |
| Gate / up soft caps | 4.0 / 25.0 | `mlp_gate_softcap`, `mlp_up_softcap` |
| Final logit soft cap | 30.0 | `final_logit_softcapping` |
| Layers per residual block | 6 | `n_layers_per_attn_res_block` |
| Looped core, passes, message gate rank r | layers 6-17, 3, 64 | `loop_config` |
| Embedding rows V; output rows Vu | 201,024; 200,058 | `vocab_size`, `unpadded_vocab_size` |
| Position capacity | 1,048,576 | `model_max_length` |

`rms_norm_eps=1e-6`. There are no projection biases and no shared expert. The core must be whole
residual blocks after the first one. `TextConfig::visits` is the derived 48-visit schedule.

## Mathematics

Activations are columns: a [H, T] tensor holds T tokens of one sequence. `bf16(x)` is
round-to-nearest-even to BF16, `f32(x)` the exact FP32 value of a stored input, `rms0(x)` the RMS
normalization without gain, `softcap(x, c) = c * tanh(x / c)`.

### Visits and state slots

A physical layer can run more than once. One execution is a **visit**; the forward runs 48:

| Execution index | Layers | Pass | State slots | Messages |
|---|---|---|---|---|
| 0-5 | 0-5 (prelude) | 1 | 0-5 | no |
| 6-17 | 6-17 (core) | 1 | 6-17 | no |
| 18-29 | 6-17 (core) | 2 | 24-35 | yes |
| 30-41 | 6-17 (core) | 3 | 36-47 | yes |
| 42-47 | 18-23 (coda) | 1 | 18-23 | no |

A visit of a later pass uses the core layer's weights with its own state slot, so the slot index
does not follow the execution order. The global visits are those of layers 5, 11, 17 and 23: slots
5, 11, 17, 23, 29, 35, 41 and 47. The other 40 slots are local.

### Block attention residuals

A visit of a layer that is a multiple of 6 (0, 6, 12, 18) is a **block boundary**: its input `x`
joins the list `B` of completed block states, and the visit's residual restarts from its own
output. Every read of the residual stream (attention input, FFN input, head input) is a depth
attention of learned FP32 queries over `B` and the current state ([`depth_attention.h`](../../include/ninfer/ops/depth_attention.h)):

```text
S_s    = rms0(source_s)                     sources: B[0..n-1], then the current state
a[q]   = softmax_s(query_q · S_s / sqrt(H)) # FP32, eps 1e-6 in rms0
out[q] = sum_s a[q,s] * S_s                 # FP32 [H, T] per query
```

Keys and values are the same normalized states; tokens are independent. The pass structure:

```text
x = bf16(rmsnorm(embed[ids], embedding_norm));  B = []
visits 0-5                      # B = [emb] after layer 0
x_pre, B_pre = x, B             # saved at the first core visit
visits 6-17 (pass 1)            # adds x6 = x_pre and x12
for pass 2, 3:
    bank = B[len(B_pre)+1:]     # the previous pass's later blocks: [x12], x6 skipped
    prev = output of layer 17 of the previous pass
    x, B = x_pre, B_pre         # restart from the prelude
    visits of layers 6-17 with messages from (bank, prev)
visits 42-47 (coda)             # B of pass 3; layer 18 adds out17 of pass 3
head over B = [emb, x_pre, x12, out17] and out23
```

### Cross-pass messages and gates

In passes 2 and 3 each core visit computes four messages with its `[4, H]` FP32
`message_queries` (rows Q, K, V, FFN):
`m = depth_attention(bank, prev, message_queries)`. A message gate of rank r mixes an input
with its message ([`message_gate.h`](../../include/ninfer/ops/message_gate.h)):

```text
z   = [bf16(rms0(h)), bf16(rms0(m))]            # [2H]
d   = bf16(down · z)                            # down BF16 [r, 2H]
out = (1 - tanh(forget · d)) * h + tanh(gain · d) * m       # forget, gain FP32 [H, r]; out FP32
```

### One visit

```text
a      = x (layer 0) or depth_attention(B, x, attention_queries)  # [1|3, H] FP32 queries
x_q,k,v= local: bf16(rmsnorm(a, input_norm)) shared by Q, K and V
         global: three queries, bf16(rmsnorm(a_j, {query,key,value}_input_norm))
         later passes: a_j = gate_j(a_j, m_j) first (local: one a, three gated copies, one norm)
y      = attention(x_q, x_k, x_v)                                # BF16 [H, T]
y'     = short_conv_static(y, post_attention_conv)
r      = f32(x) + f32(y'),  or f32(y') at a block boundary (then B += [x])     # FP32
u      = depth_attention(B, r, ffn_queries); later passes: u = gate_ffn(u, m_ffn)
u      = bf16(rmsnorm(u, ffn_norm))
z      = MoE(u)                                                  # BF16
x'     = bf16(r + f32(short_conv_static(z, post_ffn_conv)))
```

At a block boundary the visit output does not contain its input, which lives on only in `B`.

### Attention

Per visit, from `x_q`: `q [24·128]`, `gate [24·128]`, `r [24·16]`, `sink [24]`; from `x_k`, `x_v`:
`k`, `v [8·128]`, then the visit's short convolution. Query head h reads KV head `h / 3`.
[`relative_sink_attention.h`](../../include/ninfer/ops/relative_sink_attention.h) then defines,
with `clip(x, t) = x * min(1, t / (|x| + 1e-6))` per head vector and
`tau(p) = 1 + α ln(max((p + 1) / F, 1))` at absolute position p:

```text
q' = bf16(bf16(clip(q * query_scale, 22.63)) * tau(p))       # tau only in global visits
r' = bf16(bf16(clip(r * relative_scale, 8.0)) * tau(p))
k' = bf16(clip(k, 22.63))                                    # no learned scale
v' = FP16(bf16(rms0(v)))                                     # per head, eps rms_norm_eps
bias(p, s)  = d < R ? bf16(r' · relative_profile[:, d]) : 0  # d = p - s
logit(p, s) = bf16(bf16(bf16(q' · k') / sqrt(128)) + bias(p, s))
prob        = softmax over {logits, sink} (FP32), the sink's own mass discarded, then bf16
o           = bf16(sum_s prob * v');  o = o * sigmoid(gate);  y = output · o
```

Local visits see `p - 1024 < s <= p` and have `R = 1024`; global visits see every `s <= p`,
`R = rel_extent`, and scale q' and r' by tau (τ = 1 up to position F - 1 = 8191). The sink enters
unscaled and without bias. There is no RoPE.

### Short convolutions

[`short_conv.h`](../../include/ninfer/ops/short_conv.h). Each holds the three previous inputs
of its channel.

```text
static  (local K and V, post-attention, post-FFN):
        out[t] = bf16((sum_{j=0..3} w[j] * u[t-3+j] + x[t]) / sqrt(5))      # tap 3 = current token
dynamic (global K and V):
        tap[l] = static_weight[l] + dyn[4g + l]     dyn = bf16(conv_projection · x_k or x_v)
        out[t] = bf16((sum_{l=0..3} tap[l] * u[t-l] + x[t]) / 3)            # lag 0 = current token
```

The two forms index their taps in opposite orders, as the checkpoint stores them.

### MoE

[`moe_sigmoid_route.h`](../../include/ninfer/ops/moe_sigmoid_route.h),
[`moe_bank.h`](../../include/ninfer/ops/moe_bank.h):

```text
s       = sigmoid(router · u)                  # FP32 router [E, H] over the BF16 input
ids     = top-8 of s + router_bias             # the bias only orders the selection
w       = s[ids] / (sum s[ids] + 1e-20) * 8
g, a    = bf16(W_gate[e] · u), bf16(W_up[e] · u)
h       = bf16(softcap(g, 4) * sigmoid(g) * softcap(a, 25))
o_e     = bf16(W_down[e] · h)
z       = bf16(sum_j w_j * o_{e_j})            # FP32 sum, one rounding
```

### Embedding and head

```text
x0     = bf16(rmsnorm(embed[ids], embedding_norm))
h      = bf16(rmsnorm(depth_attention(B, x, final_queries), final_norm))
logits = bf16(output_head · h)                 # Vu = 200,058 rows; argmax reads these
capped = softcap(f32(logits), 30)              # FP32: sampling and scoring read these
```

## Artifact and conversion

### Logical parameters

[`weights.h`](../../src/models/inkling2/weights.h) lists the names; they are the artifact
contract. Under `text/` (`<L>` physical layer, `<e>` expert):

| Logical parameter | Shape | Stored as |
|---|---|---|
| `token_embedding`; `embedding_norm`, `final_norm` | [V, H]; [H] | BF16 |
| `final_queries`; `layers/<L>/attention_queries` (L > 0); `layers/<L>/ffn_queries` | [1, H]; [1\|3, H]; [1, H] | FP32 |
| `output_head` (Use `text/final_hidden`) | [Vu, H] | BF16, first Vu rows of `unembed` |
| `layers/<L>/input_norm` (local), `{query,key,value}_input_norm` (global), `ffn_norm` | [H] | BF16 |
| `attention/{query,gate,relative,sink}` (Use `attention/query_input`) | [nh·D \| nh·D \| nh·dr \| nh, H] | BF16 |
| `attention/key`, `attention/value` (Uses `attention/{key,value}_input`) | [nkv·D, H] | BF16 |
| `attention/output` (Use `attention/gated_output`) | [H, nh·D] | BF16 |
| `attention/query_scale`, `relative_scale`, `relative_profile` | [nh, D], [nh, dr], [dr, window or rel_extent] | BF16 |
| `attention/{key,value}_conv` (local) | [nkv·D, K] | FP32, tap K-1 = current |
| `attention/{key,value}_conv_static`; `{key,value}_conv_projection` (global) | [K, nkv·D]; [nkv·K, H] | FP32; BF16 |
| `post_attention_conv`, `post_ffn_conv` | [H, K] | FP32 |
| `moe/router`, `moe/router_bias` | [E, H], [E] | FP32 |
| `moe/experts/<e>/gate_up` (Use `ffn_input`), `down` (Use `moe/experts/<e>/product`) | [2F, H], [H, F] | NVFP4 or MXFP8 (below) |
| `message_queries` (core) | [4, H] | FP32, rows Q, K, V, FFN |
| `message_gate/{query,key,value,ffn}/down` (Use `message_gate/<role>/input`) | [r, 2H] | BF16 |
| `message_gate/<role>/{forget,gain}` | [H, r] | FP32 |

Every Use is `A16Only`: activations are never quantized. The FP32 router, convolution and
forget/gain weights are BF16 in the checkpoint and widened exactly, because their Ops read FP32.
The converter ([`inkling2.py`](../../tools/convert/inkling2.py)) also maps the checkpoint's
conventions: `attn_res.attn_queries.N` belongs to layer N + 1, `attn_res.mlp_queries.N` to
layer N; the two cross-pass query tensors are reordered into one `[4, H]` matrix per core layer;
`controllers.attn` is the query gate.

### Expert banks

`w13` interleaves gate (even rows) and up (odd rows); the logical `gate_up` puts the F gate rows
first. Each layer's experts form **two banks per matrix**, IDs [0, E/2) and [E/2, E), each one
parent whose rows are its experts' rows in ID order.

- Layers stored NVFP4 by the checkpoint (0-19 in Inkling 2 Mini) are imported without
  requantization (`import_encoded`): E2M1 codes, E4M3 block scales of 16 input columns, and one
  weight divisor per expert `fl32(denominator / amax)`. A bank parent is `nvfp4` in
  `block_scale_k16_m128x4` with one divisor word per expert
  ([tensor formats §3.3](tensor-formats.md#33-nvfp4)).
- Layers stored MXFP8 (20-23) are copied verbatim (`import_verbatim`): E4M3FN codes and one UE8M0
  exponent per row and 32 input columns, `mxfp8_e4m3fn_g32_ue8m0` in `block_scale_k32_v1`. The bank
  Op gives the bits of a BF16 bank holding the dequantized values.

`Parameters` builds `ExpertBankParameters` from the consecutive resident experts that share one
parent and refuses formats other than these two (and BF16, which the Op also accepts).

### Stacked attention inputs

The recipe stacks the projections that read one input into one parent, so the forward issues one
Linear per input:

| Layers | Parent rows | Input |
|---|---|---|
| local | query · gate · relative · sink · key · value | `x_q` (= `x_k` = `x_v` outside the messages) |
| global | query · gate · relative · sink | `x_q` |
| global | key · key_conv_projection; value · value_conv_projection | `x_k`; `x_v` |

Each logical parameter keeps its own binding and Use. `Parameters` prepares the stacked operands
(`queries`, `all`, `keys`, `values`) with `prepare_linear_weight` over consecutive rows of one
parent and throws for an artifact whose projections are separate parents. In the message passes a
local visit reads `queries` on `x_q` and the `key` and `value` views on `x_k` and `x_v`.

### The drafter component

The checkpoint's DSpark drafter (`mtp.safetensors` and `mtp_config`) converts as the optional
component `mtp` (`Inkling2DSpark`, `inkling2_dspark`; [`draft/config.h`](../../src/models/inkling2/draft/config.h)).
`parse_draft_config` reads every member or checks it against the one supported value: the hidden
size is the Text component's and `target_layer_ids` names three visits of the schedule followed by
the head input. Every parameter keeps its BF16 words under `mtp/` (names in
[`weights.h`](../../src/models/inkling2/weights.h)): the mixing weights of the four target
states, a mask embedding, three pre-norm layers and the recurrent head. One tensor is derived: the
recurrent head's output projection is stored folded into the target's output head,
`markov/folded_output = bf16(f64(unembed[:Vu]) @ f64(hidden_out))` and its bias likewise, so the
drafter never reads `hidden_out` alone. The recipe stacks, per layer, `query|key|value`,
`context_key|context_value` and `mlp/gate|up` into one parent each (one Linear per input).

At tp 2 ([`load/sharding.cpp`](../../src/models/inkling2/load/sharding.cpp)) the drafter's
query rows split by query heads, its key, value and context key/value rows by KV heads, its
output projection by columns, `mlp/gate` and `mlp/up` by rows and `mlp/down` by columns, and
`markov/folded_{output,bias}` by vocabulary rows like `text/output_head`; norms, mixing weights,
the mask embedding, the recurrent token embedding and the recurrence are replicated.

A DFlash2 block drafter (`incoai/Inkling-2-Mini-DFlash2`) converts from its own checkpoint as the
optional component `dflash2` (`--components text,dflash2 --source dflash2=DIR`;
`DFlash2DraftModel`, `inkling2_dflash2`). `parse_dflash2_config` checks the supported geometry
(D 128, block 8, two convolution taps in groups of 16, selector rank 256 over 16 candidates, the
Text component's soft cap after the selector's correction, sliding attention on every layer) and
reads the same four states as DSpark. The recipe stores its projections Q8 (`q8_g32_fp16`) except
the convolutions' kernel projections and the selector's hidden projection (BF16), and stacks
`query|key|value` (the key and value rows are also the context's projection: two uses) and
`mlp/gate|up` per layer. At tp 2 its layers split like DSpark's; the feature projection, norms,
convolutions and selector are replicated.

### The vision component

The optional component `vision` is the image tower of the checkpoint (`model.visual.*`, 422 BF16
tensors, 0.64 GB). Its config is the checkpoint's `vision_config` verbatim;
`parse_vision_config` ([`config.cpp`](../../src/models/inkling2/config.cpp)) reads every member
or refuses it and supports one geometry, the one of the tower's Ops and of the image processor
(`VisionConfig`):

| Quantity | Value | Config field |
|---|---:|---|
| Hidden width Hv; heads (of 64) | 1024; 16 | `hidden_size`, `num_attention_heads` |
| Blocks | free (23 in Inkling 2 Mini) | `num_hidden_layers` |
| MLP width Fv | 4 Hv | `mlp_ratio` (4) |
| Patch; merge; frames per patch | 20 px; 2 x 2 patches per merged token (40-pixel tiles); 2 | `native_patch_size`, `adapter_merge_size`, `temporal_patch_size` |
| Position table | 32 x 32 rows | `posemb_grid_size` |
| Merger | 4 Hv -> 4096 -> H, no biases | `projection_hidden_dim`, `text_hidden_size` (= the Text hidden size), `projector_bias` (false) |
| LayerNorm eps; RoPE base | 1e-5; 10000 | `layer_norm_eps`; `rope_parameters.rope_theta` (axial, 10000 without the member) |

The names and shapes are in [`weights.h`](../../src/models/inkling2/weights.h): `vision/patch_embedding`
(rows of 3 x 20 x 20 pixels in (row, column, channel) order), `position_embedding`,
`class_embedding`, `cls_position_embedding`, `pre_norm_{weight,bias}`, per block
`norm{1,2}_{weight,bias}`, `attention/{query,key,value,output}` and their `_bias`,
`layer_scale{1,2}`, `mlp/fc{1,2}` and their `_bias`, then `merger/fc{1,2}`. The converter keeps the
checkpoint's words; its only transformation is exact: each block's query, key and value rows form
one `[3 Hv, Hv]` parent and their biases one `[3 Hv]` parent, so `Parameters` prepares one Linear
operand `qkv` and one bias `qkv_bias` per block (`VisionParameters`,
[`execution/parameters.h`](../../src/models/inkling2/execution/parameters.h)) and throws for an
artifact where they are separate parents.

The component's resource `processor_config.json` is checked at load against the processor this
family implements (`parse_processor_config`): tiles of `VisionConfig::tile()` = 40 pixels, RGB,
rescale 1/255, mean and std 0.5; `Resources::image_processor` gives the frontend the tile and the
image placeholder token (`<|unused_200054|>`).

`--components text,vision` writes the component; `tools/capy_flash/add_vision.py` adds it to an
artifact converted without it, from the safetensors range of the tower at a pinned revision of the
checkpoint, with the converter's function ([weight conversion](../weight-conversion.md)). With
`options.vision` `parse_config` reads it, and refuses `--vision` for an artifact without it. The
tower's execution: [Images](#images).

### Regenerating and checking an artifact

`inkling2_mini` is an official recipe (`tools/convert/official_recipes.py`, which delegates to
`inkling2_recipes.py`):

```bash
python3 -m tools.convert --model /path/to/Inkling-2-Mini \
  --recipe inkling2_mini --components text,mtp --device cpu \
  --name inkling-2-mini --out models/capy-flash-inkling2-mini-nvfp4.ninfer
python3 -B tools/ref_ink/check_conversion.py --checkpoint /path/to/Inkling-2-Mini \
  --artifact models/capy-flash-inkling2-mini-nvfp4.ninfer --report check.json
```

`--components` is `text` (the default) plus any of `mtp`, `dflash2` and `vision`. The converter
refuses an existing output or report path. `check_conversion.py` runs with the Transformers of the Inkling 2 implementation and
compares the artifact with the reference's own load-time transforms: MXFP8 layers must be
bit-identical, NVFP4 layers report the distance to the reference's BF16-rounded weights, dense
parameters must equal the checkpoint words; with an `mtp` component every drafter tensor must
equal its words and the folded head must equal the fold recomputed in FP64.
`tools/ref_ink/synthetic.py` writes a small synthetic checkpoint in the original format (same
topology, NVFP4 and MXFP8 experts, a window, relative extent and log-scaling floor short enough
for a 256-token sequence, an image tower of two blocks at the real geometry) that converts with
the same recipe; `tools/ref_ink/synthetic_mtp.py` adds a synthetic drafter of the real topology at
its widths. `tools/ref_ink/make_synthetic.sh` runs both and converts the `text,mtp,vision` test
artifact (`NINFER_TEST_INKLING2_SYNTH_ARTIFACT`, `tokens.txt` beside it).

## Loading and two-rank tensor parallelism

`plan_load`/`materialize_model` ([`load.h`](../../src/models/inkling2/load.h)) bind the Text
backbone at `options.tp` devices. At tp 2 `shard_rule` ([`load/sharding.cpp`](../../src/models/inkling2/load/sharding.cpp))
places every logical parameter; `parent_placements` combines the parameters of one parent and
requires their ranges to partition it, so a stacked parent's rank shard is the rank's rows of each
block in order.

| Placement | Parameters |
|---|---|
| Rows by query heads (12 of 24 per rank) | `attention/{query,gate,relative,sink,query_scale,relative_scale}` |
| Rows by KV heads (4 of 8) | `attention/{key,value,key_conv,value_conv,key_conv_projection,value_conv_projection}` |
| Columns by query heads | `attention/output` |
| Columns by KV heads | `attention/{key,value}_conv_static` |
| Rows by vocabulary (100,029 per rank) | `text/output_head` |
| Rows / columns by intermediate channels | `moe/experts/*`: every expert at half its intermediate width F on each rank (gate and up rows [r·F/2, (r+1)·F/2), the matching `down` columns), cut by the model at load (`load/expert_banks.h`) |
| Replicated | embedding and norms, block-residual, message and final queries, message gates, router and bias, `relative_profile`, post-attention and post-FFN convolutions |
| HostMapped (`--embedding-host`, at tp 1 too) | `text/token_embedding` and the DFlash2 selector's codebooks: one copy in mapped page-locked host memory that both ranks read in place |
| Whole on the vision rank (`LoadOptions::vision_rank`, rank 0 by default) | `vision/*`: the tower and its `Parameters` on that rank only, 0.64 GB |

At tp 1 every parameter is whole on device 0 and the rank holds both banks.
`shard_text_config` ([`execution/tp.cpp`](../../src/models/inkling2/execution/tp.cpp)) halves the
query and KV heads and the output rows; experts keep their global IDs and are routed on every rank.

Each rank keeps the whole residual and issues the replicated work itself: block residuals,
messages and gates, norms, router, post-attention and post-FFN convolutions. A visit exchanges
twice:

1. the attention output projection, row-parallel (`linear_row_parallel`): each rank's BF16
   partial over its heads, one BF16 all-reduce;
2. the MoE: each rank's half-width experts into an FP32 partial. Calls of up to 16 tokens
   (decode and drafter verification) sum the two partials with `allreduce_sum_f32` and round to
   BF16 once; wider calls (prefill) round each partial to BF16 and all-reduce in BF16 with FP32
   accumulation, half the bytes ([`forward/moe.h`](../../src/models/inkling2/execution/forward/moe.h)).

The head computes each rank's vocabulary half and gathers it on rank 0 (`concat_rows_rank0`,
[`tp2/concat_rows.h`](../../include/ninfer/ops/tp2/concat_rows.h)), which applies the soft cap and
chooses the token. The replicated Ops are deterministic, so both ranks hold bit-identical residual
streams, routing decisions and convolution tails.

An eager two-rank prefill call of at least 768 columns overlaps each half's attention and MoE
exchanges with the other half's work. The first half is rounded down to a multiple of 128 columns.
The [schedule](../../src/models/inkling2/execution/forward/overlap.h) uses direct `PeerLanes` when
peer access is active in both directions, or pinned-host `HostExchange` when the driver cannot
enable it or `--no-tp-p2p` is set. Startup reports `direct peer lanes + halves` or
`pinned host lanes + halves`; the captured decode and verification graphs use the mailbox.

On two P2P-capable RTX 5060 Ti 16 GB cards (driver 615.71.09, CUDA 13.1), the server ran
13.9–14.0k-token cold text prompts with both drafters available (`--spec auto --draft-tokens 3`,
64-token outputs). With the launcher's 4,096-token chunks at concurrency 1, median prefill rose
from 3,447 to 3,968 tok/s against the old direct whole-call path (median paired gain 15.07%,
range 14.89–15.74%, six requests). With 2,048-token chunks and two simultaneous requests it rose
from 3,380 to 3,824 tok/s (13.13%, range 12.98–13.80%, twelve requests). Direct prefill was within
0.10% of `--no-tp-p2p` on every paired long request and the 300-token unsplit controls matched the
old direct route within 0.08%. Greedy responses and reported draft counts matched. The
launcher-size 253,952-token KV capacity fit in all three configurations.
On the real model, the visit state and soft-capped logits also matched the old direct whole-call
path byte for byte after prefill and continuation at 767, 768, 2,048 and 4,096 columns.

Weight bytes per rank at tp 2, computed from the shapes of Inkling 2 Mini:

| Class | Per rank |
|---|---:|
| Experts at half width (128 experts × 20 NVFP4 layers + 128 × 4 MXFP8 layers) | 7.83 GB |
| Token embedding (replicated; host memory with `--embedding-host`) | 0.93 GB |
| Attention shards | 0.65 GB |
| Output head half | 0.46 GB |
| Message gates, router, queries, convolutions, norms | 0.12 GB |
| **Total** | **≈ 9.99 GB** |

The whole model at tp 1 is about 18.9 GB. With `--spec mtp` and an `mtp` component, the
drafter's weights, its context caches and the round's buffers take about 730 MiB more VRAM per
board at `--max-context 131072` and about 1.0 GiB at the launcher's 253,952.

## Per-sequence state

[`VisitState`](../../src/models/inkling2/state/visit_state.h) holds what a token leaves for the
tokens after it, per rank and per visit slot:

| State | Layout | Per rank at tp 2 |
|---|---|---|
| Local K/V (40 slots) | `CyclicKVCache` ring of `window` + 7 positions (padded to 1152), slot `x mod capacity` holds position x; K BF16, V FP16 | 2.25 MiB per slot, 90 MiB |
| Global K/V (8 slots) | page-major planes [D, 64, Hkv, pages] for `max_context`, K BF16, V FP16, read through `PagedKVBatchLayerView` with an identity block table of one row | 16 KiB per position |
| Convolution tails (48 slots) | four BF16 [C, 3] tails per slot: K and V over the rank's KV channels, post-attention and post-FFN over H | about 1.5 MiB |

At one lane `reset()` zeroes the tails and the batch-row index, the only state that must be zero at a
new sequence (above one lane `reset_row` and `reset_parked` zero a working row's or a lane's parked
tails); K/V rows are written before they are read. The rings' 7 extra positions let a
speculative verification call write up to 7 positions past the frontier it commits without
overwriting a position that a later query still sees. At tp 2 the K/V and their tails are the
rank's heads; the post-attention and post-FFN tails are replicated and updated identically.

With `--max-concurrency` above 1 the state holds that many sequences (lanes). Every lane has rings
of its own; the global planes hold one pool of pages ([Capacity](#capacity)), and lane l's row of
the block table maps the pages its request was given. The convolution tails a call reads are those
of its batch rows (the working rows, one block per row); a lane's tails wait in a parked block of
their own while another lane uses a working row, and parking or unparking them is one copy of the
block. Each lane costs about 93 MiB per rank at tp 2 besides its pages: its rings (90 MiB) and its
working and parked tails (3.1 MiB); with CUDA Graphs each lane also adds 6 MiB of graph allowance.
At one lane the layout is the one above, with no parked blocks.

Block states, messages and residuals are **not** state: they are per token and per depth and are
recomputed inside every call. There is no rollback: re-running a position requires restoring the
state first.

## Execution

### The forward

[`execution/forward.h`](../../src/models/inkling2/execution/forward.h) declares one template,
`Forward<Arena>`, instantiated for execution (`WorkspaceArena`) and for workspace sizing
(`WorkspaceLayoutBuilder`: the same allocations in the same scopes, each Op replaced by its
declared scratch). `forward_workspace_bytes` runs the planning instance, so the planned workspace
is the executed one by construction. The members are split by responsibility in
`execution/forward/` (`core.h`, `visit.h`, `residual.h`, `attention.h`, `moe.h`, `head.h`) and
compiled once in `forward.cpp`.

One `run(ids, ForwardColumns{width, first_position, logit_columns}, ForwardLogits{logits, capped})`
processes T consecutive tokens of one sequence (a prefill block, or T = 1 for a decode step) and
advances every rank's `VisitState` by T positions. With `ForwardColumns::rows` > 1 the T columns are
instead one decode token of each of `rows` sequences (column b is batch row b, over the lane in
`VisitState::rows()[b]` and the tails of working row b). Positions are read on the device from
`ForwardRank::positions`. The head runs only for the last `logit_columns` columns: `logits` BF16
[Vu, n] and, when given, `capped` FP32 [Vu, n] on rank 0. A `ForwardTap` receives
teacher-forcing points (visit outputs and internal parts, routing ids and weights) and, at tp 2,
both ranks' copies of each replicated value.

### Images

With `--vision` the vision rank holds the tower of the [vision component](#the-vision-component)
([`execution/vision.h`](../../src/models/inkling2/execution/vision.h)). One call encodes one image
from its patch rows (the frontend's payload,
[`processor.h`](../../src/models/inkling2/frontend/processor.h)) to its merged embeddings, over
the class token and the P patches (Hv = 1024, BF16 at every Op's output):

```text
x[:, 0]  = class_embedding + cls_position_embedding
x[:, 1:] = patch_embedding · patches + posemb        # posemb added in FP32, one rounding
x        = layer_norm(x, pre_norm)
block:   x = x + bf16(layer_scale1 ⊙ (output · attention(rope(q|k|v · LN1(x) + bias)) + bias))
         x = x + bf16(layer_scale2 ⊙ (fc2 · gelu(fc1 · LN2(x) + bias) + bias))
merged   = merger_fc2 · gelu(merger_fc1 · x[:, 1:] as [4 Hv, P / 4])                 # [H, P / 4]
```

Every bias is added in its projection's FP32 accumulator (`ops::linear` with a bias), the
attention covers the image's 1 + P rows, the LayerNorms take the config's eps and both GELUs are
exact (erf) at their call sites. The control tables of an image
([`program/vision_control.h`](../../src/models/inkling2/program/vision_control.h)) depend on its
grid alone: the axial RoPE positions (`rope_axial_2d`: the class token at (0, 0), every patch at
its 1-based row and column) and the bilinear taps of the 32 x 32 position table
(`align_corners=False`, border), the reference's FP32 operations in its order.

A prompt's images are prefilled through the common
[`vision::PrefillSession`](../../src/models/vision/prefill_session.h): the chunks end before the
next image's rows, the tower encodes an image when the first chunk that reads it runs, its merged
embeddings stay in the rank's handoff for the image's chunks (at tp 2 the other rank receives a
copy), and its patch rows are released after that chunk. The forward's prompt call puts the rows
in the image's columns after the embedding's norm (`ForwardImage`), where the reference's
`masked_scatter` puts them. No consumer is shifted: the drafters read the target's states, which
hold the image.

Each rank's workspace is the forward's arena followed by the image regions
(`SequenceLayout::vision`): on the vision rank the encode overlays the arena, which no forward
uses meanwhile, and the handoff of one image of up to `--max-vision-tokens` merged tokens (4,096
by default) follows the arena and the merger's input; at 4,096 tokens the encode peaks at 201 MB
and the handoff is 18.9 MB. The other rank at tp 2 adds the handoff only. The KV capacity's
fixed bytes take the larger rank's workspace. One prompt's images are prefilled at a time: the
Engine stages one prefill at a time and the Program ends a prompt's Vision session with its last
chunk, so with several requests another lane's images start only after them. Because a chunk that
reads an image's rows ends where the next image's rows begin, a prompt can take one chunk more
per image than its length needs; the scheduler's projected service work counts them.

The item ceiling without `--max-vision-tokens` is 4,096 merged tokens (Qwen's is 16,384), and
`--max-prompt-vision-tokens` (default 32,768) must be at least the item ceiling in force: the
command line checks it against `--max-vision-tokens` when given, the Engine against the family's
default otherwise (`vision::validate_engine_options`).

### Routes and bits

The Ops choose private routes by the number of columns T of a call:

| Op | Narrow route | Wide route |
|---|---|---|
| BF16 Linear | T ≤ 16: GEMV | T > 16: tiled WMMA |
| `relative_sink_attention_*` (D = 128) | T ≤ 16 per row: each query's bits independent of T | longer calls: tensor-core products |
| `moe_bank_capped_swiglu` | T ≤ 47: one fixed per-lane order | T ≥ 48: tensor cores |
| `message_gate` | cluster and per-token routes | T ≥ 128: the wide route, with the same bits |

The routes below run faster than the simpler route of the same width and give its bits; only a
narrow/wide boundary of the table changes bits:

- **BF16 shapes of the family** ([`shapes/inkling2.cu`](../../src/ops/linear/bf16/shapes/inkling2.cu)):
  the tp 2 shards of the attention inputs (queries, all, key/value, keys/values) and of the
  attention output have their own kernels at both widths, with the generic route's arithmetic per
  output element (the same lane groups, FMA chain and sums in the GEMV; the same m16n8k16 products
  in increasing K in the tiled kernel), hence its bits. Other shapes, and unaligned operands, take
  the generic route.
- **Attention**: a one-token call on a ring (the local layers at decode) runs the cluster route,
  one cluster of 8 blocks per (token, KV head) exchanging chunk statistics through distributed
  shared memory; it evaluates the chunks with the split route's functions in its order, so the same
  bits. The output gate `o · sigmoid(gate)` is applied inside the Op (the bits of `sigmoid_mul`
  after it).
- **Message gates**: up to 16 columns a visit's gates and the RMS norms of their outputs run as
  one launch (`message_gates_rmsnorm`, bit-identical to `message_gate` then `rmsnorm_f32` per
  gate); from 128 columns `message_gate` takes its wide route, same bits.
- **Residual**: up to 16 columns (decode and verification calls, without a teacher-forcing tap) a
  residual branch's short convolution, the residual addition, the depth attention and the RMS
  norms that follow are one kernel (`residual_conv_mix`, `depth_attention_rmsnorm`,
  `residual_conv_round` in [`residual_mix.h`](../../include/ninfer/ops/residual_mix.h)), each
  bit-identical to the Ops it replaces called in sequence.
- **Router** (`moe_sigmoid_route`): one cluster per column computes the logits and selects the
  top-k in one pass; wide calls take a tile of columns per block that reads each router row once.
  A logit's reduction order depends only on H, so every route gives the same bits.
- **Expert bank**: wide NVFP4 products stream codes, scales and activations through a three-stage
  `cp.async` pipeline and run the wide route's MMAs in the same K order, so the wide route's bits.

Consequences:

- Two executions with the same call boundaries give the same bits.
- Prefill blocks of up to 16 columns equal token-by-token decode bit for bit
  (`ninfer_inkling2_forward_blocks_test`).
- Decode (T = 1) and a wide prefill block agree within the Ops' oracle criteria, not bit for
  bit; so do two prefills with different block boundaries. A teacher-forcing comparison must
  therefore fix the block structure it compares.

### Decode in one CUDA Graph

`ForwardExecution` ([`program/execution.cpp`](../../src/models/inkling2/program/execution.cpp))
captures the T = 1 forward, the soft cap and the argmax on rank 0 once, at the lane's first
single-token decode (at startup, where `prepare` runs one prompt block, one decode step and, with a
drafter, one speculative round before the first request), and replays it for every later
single-token step of a lane decoding alone (with a drafter, of the lane it follows; the other lanes
replay the graph of one batch row): the state, the token
and position buffers and the workspace keep their addresses for the Program's lifetime (the arena
is deterministic at fixed T), and the position is read on the device. At tp 2 the capture spans
both devices: a 16 KiB `PeerMailbox` is attached to the `PeerEvents` before the capture and a
`DecodeGraphPeerBridge` gates each launch ([tensor parallelism §5](tensor-parallel.md#5-cuda-graphs-across-two-devices)).
Prefill, scoring, decode calls of more than one token (after forced control tokens) and every call
under `--no-cuda-graph` run eagerly; without peer access their exchanges use a `HostExchange`.
With more than one lane, startup also captures the step of B batch rows for every B from 2 to the
number of lanes (from 1 with a drafter), and each decode step of B rows replays that graph.

### Several requests

With `--max-concurrency` 2 to 16 the Engine core admits that many requests, each on a lane of the
[per-sequence state](#per-sequence-state); the context cache is refused above one lane
(`--no-prefix-reuse`). Prompt chunks run eagerly on one lane at a time. A decode step of B lanes
(`decode_rows`) is one forward of B columns, one per row: linears, router, expert bank, mix,
norms, attention and head run once over the B columns. The K and V short convolutions of every row run in
one launch (`short_conv_rows`, up to 32 calls: K and V of 16 rows) and the post-attention and
post-FFN ones in `residual_conv_mix` and `residual_conv_round` over per-column tails, each column
over its own row's tails with the bits of a one-column call. Every route keeps its one-column bits
at up to 16 columns, so a request's greedy text is the one it gets alone (checked on the released
model with waves of 2, 4 and 8 requests against the same requests one at a time).

The drafter follows at most one lane: the one that finds it free when its sequence starts. Only
that lane runs speculative rounds, and only in a step where it decodes alone. With both drafters
(`--spec auto`) a multi-row step puts that lane in row 0 and keeps feeding the drafters its
states, so its speculative rounds resume as soon as it decodes alone again; with one drafter
(`--spec mtp` or `--spec dflash2`) a multi-row step drops it for the rest of that sequence, and it
is free for the next sequence that starts. Otherwise the drafter is free again when its sequence
ends.

### Speculative verification

[`program/speculative/round.h`](../../src/models/inkling2/program/speculative/round.h) verifies an
anchor and K ≤ 7 drafts in one CUDA Graph over both devices, captured once per K: one ingress
record per rank (anchor, frontier, extent P, drafts), `speculative_prepare_verify_inputs` at the
physical width K (consecutive positions), the forward at T = K + 1 with every column's logits,
the column argmax and `speculative_accept_greedy_drafts` over P on rank 0, the licensed count
pulled by rank 1, and one egress record (licensed tokens and count). During the call every short
convolution writes its input history into the rank's `ConvRecord`
([`state/conv_record.h`](../../src/models/inkling2/state/conv_record.h),
[`short_conv_record.h`](../../include/ninfer/ops/short_conv_record.h)) instead of advancing its
tail; one `conv_tail_fold` then writes all tails after the committed count. The local rings hold
window + 7 positions and the global K/V are rewritten from the frontier, so after a round the
state holds exactly the committed tokens, and every committed column's logits equal those of a
decode step at its position bit for bit. A tp 2 mailbox carries the round's exchanges in wide
slots of `round_exchange_bytes` (the MoE's FP32 all-reduce at T = K + 1). The forward driver's
`--mode spec` runs rounds with fake drafts; `--mode spec --drafter` with the artifact's drafter.

### The DSpark drafter

[`draft/draft.h`](../../src/models/inkling2/draft/draft.h) holds the drafter over one sequence, at
one device or split over two ranks; its Ops are in
[`dspark_draft.h`](../../include/ninfer/ops/dspark_draft.h).

- **Features.** The drafter reads four states of the target at every committed position: the
  inputs of three visits and the output head's normed input. The forward writes them through a
  `FeatureSink` ([`execution/forward.h`](../../src/models/inkling2/execution/forward.h)) into the
  drafter's pending features, computing those values directly into the destination, so a call with
  a sink gives the same bits as one without (`ninfer_inkling2_features_tp2_test`).
- **Context.** The pending features of the columns a call licensed are mixed per layer
  (`feature_mix_rmsnorm`), projected by the layer's context key and value rows, normed, rotated
  and stored in the layer's cache (`context_kv_store`); local layers keep a ring of `window`
  positions, the global layer every position up to `max_context`. Prefill blocks and eager calls
  (forced tokens) feed the context too; a round's features are consumed by the next round, or by
  `catch_up` before an eager call.
- **Proposal.** One forward of the block [anchor, mask × 7] at positions P .. P + 7 through the
  three layers (block attention over the cache and the block), then the recurrent head chained
  over the proposals, each the top-1 over the vocabulary; it stops after the K proposals the round
  verifies.
- **Tensor parallelism.** Each rank holds its heads, its MLP half and the folded head over its
  vocabulary rows; a layer exchanges twice (output and down projections, BF16 partials), each
  proposal once (the two ranks' top-1, 16 bytes). Both ranks take the same token. The drafts are
  not bit-identical to one device's; the target verifies them.
- **Prefix reuse.** The prompt anchor's image also holds the drafter's local rings and its
  recurrent state; the global layer's cache is per position, like the target's global K/V.

### The DFlash2 drafter

[`draft/dflash2.h`](../../src/models/inkling2/draft/dflash2.h) holds the DFlash2 drafter, over the
[core](block-specs.md#5-the-block-drafters) shared with Glimmer, in the same form (both implement [`draft/proposer.h`](../../src/models/inkling2/draft/proposer.h), the
round's and the execution's view of a drafter); its own Ops are in
[`dflash2_draft.h`](../../include/ninfer/ops/dflash2_draft.h).

- **Context.** The pending features of a column, concatenated, go through the feature projection
  and its norm into one context vector per position; every layer projects it by its key and value
  rows, norms and rotates the keys (`context_kv_store`, RoPE θ 10⁴) into a ring of
  `sliding_window` (2048) positions.
- **Proposal.** One forward of [anchor, mask × 7] (the Text component's normed embeddings) through
  five layers: around attention and MLP the input norm, the kernel projection of the normed input,
  its grouped dynamic convolution (`dynamic_conv_input`), the sublayer and the output-side
  convolution added to the residual (`dynamic_conv_output_add`). Attention is non-causal over the
  block, and column b at P + b sees the cached positions p with P + b − p < 2048
  (`sliding_block_attention`). Columns 1 .. 7 after the final norm score the output head; their 16
  best rows (`vocab_top16_slots`/`_merge`) and the selector's projection walk greedily from the
  anchor (`candidate_selector_path`). The soft cap after the selector's correction is monotone,
  so the walk does not apply it.
- **Tensor parallelism.** Heads, MLP halves and the output head's vocabulary rows per rank; the
  output and down projections exchange once each, the candidates once (each rank's 16 best of each
  column as FP32 pairs in an all-reduce). Both ranks walk the same candidates.
- **Prefix reuse.** The prompt anchor's image holds every layer's ring.

### Both drafters (`--spec auto`)

With both components the execution builds both drafters, the DFlash2 one on the DSpark one's
pending features (the forward writes them once), and a
[`PairedProposer`](../../src/models/inkling2/draft/paired.h) per proposing drafter with its own
verification round: one drafter proposes, the other follows (`Proposer::follow`: it takes the same
pending features as context in the same graph, 0.05-0.08 ms per round), so either can propose the
next round. Prefill, catch-up and anchor images reach both.

Per lane, [`DrafterChoice`](../../src/models/inkling2/program/drafter_choice.h) picks the proposer
of every round on the Host; its constants are generated into
[`drafter_tuning.h`](../../src/models/inkling2/program/drafter_tuning.h) by `tools/inkling2_tune`
([Tuning `--spec auto`](inkling2-auto-tuning.md)). DSpark's global layer sees the whole context,
DFlash2 the last 2048 positions. A prior watches the output: the share, over the last 16 generated
tokens, of those whose 4-gram last occurred more than 2048 positions back; a request starts with
DSpark when its prompt holds at least 2048 tokens, DFlash2 otherwise, and the prior moves to DSpark
from a share of 0.1 and back to DFlash2 at 0. The choice itself is measured: each drafter keeps a
mean of the drafts its rounds accepted (the running mean, then exponential with weight 0.05, 0.5 for
a round of the drafter not chosen), and once both hold 3 rounds the drafter with the better rate,
(1 + mean) per millisecond of its round, proposes; far copies still give DSpark. On a prompt of at
least 2048 tokens the first 16 rounds alternate between the drafters and then every 64th round is
the other drafter's (real rounds, verified like any other). The round and step costs are timed
while the engine runs (`StepCosts`), starting from the generated table, so another board or faster
kernels enter the choice by themselves. One hash map per lane (4-gram to its last position) holds
the bookkeeping. The pair costs device memory: about 0.41 GiB more weights per rank (the DFlash2
drafter, its selector's codebooks replicated); with `--embedding-host` the codebooks (196 MiB) move
to the host copy ([Embedding in host memory](embedding-host.md)) and the largest context with LoopCD
and `--prefill-chunk 4096` stays at 229,376, as with `--spec mtp` (221,184 with the codebooks in
VRAM).

The third choice is no drafter. Once some drafter holds 3 rounds, a lane takes ordinary steps while
the best measured rate is below 0.91 per millisecond of an ordinary step, and every 16 ordinary
steps one round renews the means. Sampled free writing at long contexts accepts about 0.9 drafts
per round, where a round costs more than the tokens it gains: there the lane takes mostly ordinary
steps (on the release bench, 11k-22k tokens, 2 % below no drafter at all with LoopCD off and 7 %
with LoopCD on).

Ordinary steps feed both drafters, so that any round can follow them. The decode step of a paired
execution (its graph, or the same body eagerly without CUDA Graphs) writes the token's four states
into a one-column staging buffer and appends them to the shared pending features at the pending
count (a device word the step increments, then both drafters' counts take it): the drafters
materialize every pending column at the next round, inside its graph when there are at most
K + 1 of them, otherwise eagerly before it (`Proposer::catch_up`, as before a prefill call).
Materializing at every step would cost 0.13 ms per step (2 % at long contexts); the append costs
a few microseconds and the catch-up about 0.3 ms per 16 steps.

### Speculative decoding

With a drafter (`--spec mtp|dflash2 --draft-tokens K` and an artifact with the component), `ForwardExecution`
owns the drafter and one `VerifyRound` of fixed K, whose graph also runs the drafter: it
materializes the context the last call licensed, writes the K proposals over the record's drafts,
and the forward fills the next pending features. `ProgramImpl::speculative_extent` decides per
decode step:

- A row with forced tokens to execute (after a thinking-budget control) takes an ordinary step,
  and so does a row whose K + 1 positions would pass `--max-context`; a row near its token budget
  verifies fewer drafts.
- A greedy row without penalties accepts on the device: the longest draft prefix equal to the
  argmax, then the correction or the bonus token.
- Any other row samples on the Host, column by column: column j takes the token the ordinary
  decode step's sampler draws from that column's capped logits at position frontier + j, with the
  emitted tokens and those taken earlier in the round as the penalties' history; the round goes on
  while that token equals the draft. The draw is a function of (seed, position) and the column's
  logits are the decode step's bit for bit, so every token is the one an ordinary decode step
  draws: with the same seed the text is the same with and without the drafter. The Host's count
  can differ from the device's greedy count; `settle` (`VerifyRound::recommit`) then folds the
  convolution tails and the drafter's context to it.

Acceptance and drafted tokens are reported in `SpeculativeStats` (the server's request log). A
round costs more than a decode step, so a request whose drafts are rarely accepted can decode
slower than without the drafter. Measured on this release with K = 3 (from the server, temperature 0): 149.0 tok/s
against 127.5 on a short prompt and 166.6 against 112.8 at 12,800 tokens of context, with 2.0 and 3.0 tokens a
round. By K, measured earlier the same day on the code before the faster Ops (short prompt, decode 106.3 tok/s):
K = 1 133.0, K = 3 148.8, K = 5 134.7, K = 7 119.0 tok/s.

A greedy row without penalties reads the argmax of the BF16 logits (the soft cap is monotone).
Any other row is chosen by the host sampler from the capped FP32 logits of the last column
([`core/host_sampler.h`](../../src/core/host_sampler.h)): penalties, the top-k best (k ≤ 20; 0 means
20), temperature, min-p, top-p, one draw from a counter keyed by (seed, position)
(`HostDraw::InverseCdf`: another draw would be another text of the same seed). Without penalties
and token mask the host reads only the column's best tokens, which the device finds
([`lanes/logit_columns.h`](../../src/models/lanes/logit_columns.h), common with
[Muse Glimmer](glimmer-model.md)); otherwise it copies the column. Scoring runs blocks of at most 64 columns with `capped` and a host FP32
log-softmax.

### Loop contrast (LoopCD)

Contrastive decoding inside the looped model ([LoopCD, arXiv 2610.02185](https://arxiv.org/abs/2610.02185)):
the readout of the state after an earlier pass b of the core is a weaker model, and the last pass
R is pushed away from it with strength w. `EngineOptions::loop_contrast` (`LoopContrastOptions`:
mode, strength, reference pass, adaptive) reaches the config through `LoadOptions`;
`with_loop_contrast` ([`config.cpp`](../../src/models/inkling2/config.cpp)) applies it: mode Off or
w = 0 leaves the config and the schedule of the model as trained (no allocation, the same
bits), otherwise b must lie in [1, num_passes) and `adaptive` needs the Logits mode. The Engine
refuses the option for every model that is not looped. The server's flags are `--loopcd
off|hidden|logits|adaptive`, `--loopcd-omega W` and `--loopcd-pass B`; `--loopcd adaptive`
without `--loopcd-omega` takes `kDefaultAdaptiveLoopContrastStrength` (`include/ninfer/types.h`,
0.5), `hidden` and `logits` need it. The launcher turns it on with `NINFER_LOOPCD=1` (with both
drafters at 229,376 tokens of context).

- **State of pass b.** Inkling does not iterate one state: every pass restarts from the
  prelude's output with the previous pass's messages, and the coda reads the core's output x and
  the block states B of the final pass. The state of pass b is (x at the end of pass b, B of pass
  b); pass 1 has no messages.
- **Logits** (`logits`, `adaptive`). `visit_schedule` appends a reference coda: the coda's six
  layers again (`Visit::reference`), on slots after all the others (48-53 on the released model:
  one global and five local layers with their own K/V and convolution tails). It runs after the
  main coda on every column of every call, prefill included, so its readout z_b is exactly the
  model configured with b passes (`num_passes = b`; the TF driver's `--passes b` gives the same
  logits bit for bit). A second head (depth attention over the reference states, final norm,
  output projection, no drafter sinks) reads it; up to 16 columns (decode, verification rounds)
  both heads' columns go through one stacked projection (`kStackedHeadColumns`), with the bits of
  one column each. On rank 0, after both soft caps, `ops::loop_contrast_logits` writes in FP32
  z' = z + w_t (z − z_b), w_t = w or, adaptive, w (1 − (p1 − p2)) from the two largest
  probabilities of softmax(z), and the BF16 logits as bf16(z'). Greedy argmax, sampling,
  penalties and the drafter's verification read z'; the drafter's features stay those of the
  main path, and the drafter config counts only the model's own visits.
- **Hidden** (`hidden`). Before the first coda visit, x and the core block states that pass R
  produced become s + w (s − s_b) (`ops::loop_extrapolate`, FP32, stored BF16); the states that
  every pass shares stay. One coda and head, no extra slots.
- **Graphs and reuse.** The reference visits are ordinary visits: the decode graph captures
  them, the verification round runs them on its columns, and their slots are part of the prefix
  images. Logits adds the K/V of one more global layer: about 0.5 GiB per GPU at 253,952 tokens
  (startup with the drafter: 15,815 MiB against 15,273 MiB per GPU, about 30 MiB left free).
- **Cost** (2 × RTX 5070 Ti, perf-max, 4.5k-token prompt, greedy, adaptive w 0.5): decode
  −11.5 % without the drafter (173.0 against 195.4 tok/s), −16.5 % with it (242.8 against 290.7;
  acceptance 0.687 against 0.770), prefill −10 %. Hidden: decode unchanged without the drafter,
  −3.7 % with it (acceptance −4.8 points: the drafter's features come from the guided path).

**Tests.** `ninfer_loop_contrast_test` (both Ops against host FP32/FP64 oracles; a column alone
equals the same column among others, bit for bit), `ninfer_inkling2_config_test` (the schedule
with each mode, the refusals), `ninfer_serve_options_test` (flags and default), and the
`ninfer_inkling2_loopcd_*` tests: the drafter's verification rounds against the greedy without
drafter, both with the contrast (Logits at tp 1, adaptive and Hidden at tp 2, bit for bit), the
decode graph against eager (synthetic and real), and prefix reuse with the drafter on the real
artifact. Checked once by hand on the real model with the TF driver: w = 0 gives logits identical
to the model without the option, the reference logits equal those of `--passes 1` bit for bit
(796 rows), and the guided logits match an FP64 combination of the two dumps within 6.4e-6.

**Other implementations.** omlx and inference.rs ship the same recipe for Inkling (Logits,
adaptive, w 0.5, reference pass 1, a reference coda with its own K/V), opt-in. Not implemented
here, because nothing validates them on this engine: omlx's option to exclude the thinking
blocks (guidance only on the answer and the tool calls) and inference.rs's control tokens (ids ≥
199998) left to the last pass's logits. Here the contrast applies to every generated token,
reasoning and control tokens included.

## Program and Engine integration

### The contract

[`lanes/program.h`](../../src/models/lanes/program.h) declares the types the common cores
instantiate, for every family whose Program runs lanes, over the family's traits (`ProgramFamily`,
[`program/program.h`](../../src/models/inkling2/program/program.h)); `RuntimeTypes`
([`program/runtime_types.h`](../../src/models/inkling2/program/runtime_types.h)) adds the frontend's.
The values and handles every family uses alike come from
[`program_values.h`](../../src/runtime/contract/program_values.h) and [`program_handles.h`](../../src/runtime/contract/program_handles.h);
`ProgramImpl` ([`program/program_impl.cpp`](../../src/models/inkling2/program/program_impl.cpp))
implements them over 1 to 16 lanes (`--max-concurrency`) and `ProgramExecution` drives the forward.

| | Methods |
|---|---|
| Implemented | `plan_request`, `causal_score`, `inspect_admission` (root, resident endpoint, prompt anchor), `seal_identity`, `begin_pressure_planning` with `root_maximal_target`/`assess`/`seal` only, `checkpoint_recovery_work` (continuation), `release_continuation`, `start_resource_transaction`, `progress_context_transaction`, `finalize_context_transaction`, `has_context_transaction`, `advance_prefill`, `decode`, `append_forced_tokens`, `commit`, `abort_pending`, `finish`, `finish_cancelled` (= `finish`), `abort`, `fail_all_cleanup`, `isolated_request_feasible`, `resource_revision`, `physical_usage`, `memory_summary`, `reset_memory_peaks`, `tp_transport`, `device_kv_available_pages`, `shared_capture_split_prefill_work` without frontiers, `RequestBasePlan::prefix_shortlist_key` |
| Fixed empty answers | `disk_resume_tokens` 0; `prove_persistent_backfill`, `device_kv_lease_settlement_tokens`, `device_kv_lease_shortfall`, `demote_retained_*`, `idle_device_kv_host_bytes`, `drop_continuation_anchor`, `shared_candidate_rebuild_work`: none; `resume_device_kv_lease` true; `retained_device_kv_pages`, `idle_device_kv_pages`, `compact_device_kv`, `release_shared_prefix`, `releasable_device_kv_pages` of empty lists: empty; `sampling_bypass_hooks`, `shared_capture_matches`, `idle_device_kv_offload`, `peer_exchange_timed_out`, `disk_cache_enabled`: false; `host_kv_free_bytes` 0; the other `disk_cache_*` inactive |
| `std::logic_error` (not supported) | every other `PressurePlanningSession` method and `seal_capture`; every `CapturePressurePlanningSession` method; `inspect_capture`, `begin_capture_pressure_planning`, `skip_capture`, `reserve_active_capture(_with_pressure)`, `checkpoint_recovery_work` of a shared prefix, `releasable_device_kv_pages` of non-empty lists, `recover_peer_transport` |

A constrained row gets its masks after the forward, one per position once the drafts are known
(`runtime::RowConstraint`, [`row_constraint.h`](../../src/runtime/contract/row_constraint.h)): tokens
the GPU chose stay when the masks admit them, otherwise the row's logits come to the Host and the
choice is made there among the admitted tokens; a draft the mask forbids is rejected. A row without
an admitted token fails alone. `advance_prefill` runs the prompt in chunks of `--prefill-chunk` tokens and chooses
the first token on the last chunk; `decode` runs `tokens[executed..)`, i.e. the last committed
token, or after a thinking-budget control also the three forced tokens, in one call.

### Engine hooks

The Engine reaches the family through its row in
[`families.cpp`](../../src/models/families.cpp) ([Engine architecture §3.6](engine-architecture.md#36-model-families)):
`is_inkling2` compares the Text component's `architectures` and `model_type` exactly, and
`start_engine` ([`instance.cpp`](../../src/models/inkling2/instance.cpp)) constructs the instance
(`lanes::construct_model`, [`lanes/instance.h`](../../src/models/lanes/instance.h)) and the common
cores over `inkling2::ModelInstance`.

### Prefix reuse

At `--max-concurrency 1` only (above it the context cache is refused at startup), with the
context cache on (the `ninfer-serve` default; `--no-prefix-reuse` turns it off) and a reusable
prompt, `plan_request` computes two 64-bit digests per frontier for
`prefix_shortlist_key`, and the lane's state stays on the device after `finish`, catalogued as one
continuation with two checkpoints:

- the **endpoint** at the executed tokens (prompt and output, without the last token, which the
  forward has not seen): resuming continues from the live state;
- the **prompt anchor** at the end of the prompt: an image of the rings and the convolution tails
  saved on every rank after the last prefill chunk. Restoring it leaves the global K/V in place,
  since positions at or after the anchor are rewritten before they are read.

`inspect_admission` accepts the resident sequence as source only after an exact token comparison
up to the frontier, and the frontier must be shorter than the prompt or be the whole prompt of the
resident sequence: the same prompt asked again. For that case the sequence keeps on the Host the
argmax and the soft-capped FP32 logits that followed its prompt's last token
([`prompt_end.h`](../../src/models/prompt_end.h), about 0.8 MB): the state at the prompt's end is
restored and the first token chosen from them without a forward, so the answer has the bits of the
first time whatever the chunks; the reuse it reports is every prompt token but the last. The source
is consumed (`ConsumeToActive`). A root admission is feasible only while no continuation holds the
state; the pressure session's one target evicts it, every checkpoint reported lost with a prefill
from the root as its recovery. One image costs the rings plus the tails, about 92 MiB per rank at
tp 2, independent of the conversation's length.

With [images](#images) a frontier's digests also hold every image whose rows end at or before it,
mixed after its last row (modality, grid, patches, the SHA-256 of its encoded bytes and its span:
`vision::for_each_identity_word`). The resident sequence keeps its images, and a resume needs the
same images inside the frontier and none across it, so a prompt without images (token ids can
spell the image placeholder) does not resume a resident whose images lie before the frontier. The
prefill work of an admission and of a checkpoint's rebuild counts the images they encode.

### Capacity

`--max-context` sizes everything at startup. At one lane the global K/V covers `max_context`
positions from admission and never grows, so the capacity curve has one point (the 64-token pages
of `max_context`): an explicit `--kv-capacity` that rounds to another page count fails at
startup. With C lanes the curve runs from one lane's pages to C times as many: `--kv-capacity`
(`auto` takes what fits; without it the server asks for `max_context` tokens) sizes one pool of
global K/V pages that the lanes share, and startup fails, asking to raise `--kv-capacity`, when the
pool cannot give every lane the pages of one prefill chunk, a round's drafts and two positions more. An admitted
request takes the pages of every position it may write (prompt, effective output limit, one
round's drafts and one more, at most `max_context`) and gives them back when it ends; a root
admission that finds too few free pages waits in the queue like one that finds no free lane, and
one request at `max_context` always fits.
A prompt over `max_context` is refused in preparation with `ContextLengthExceeded`.
`model_max_length` does not bound `--max-context`.

## Frontend

[`frontend/`](../../src/models/inkling2/frontend/) is the library `ninfer_inkling2_frontend`
behind the Engine's frontend contract.

- **Tokenizer** ([`text/o200k_tokenizer.h`](../../src/text/o200k_tokenizer.h)): byte-level BPE
  from `tokenizer.json` over the o200k pre-tokenization, no normalizer, whole pre-tokenized
  words found in the vocabulary emitted directly, special tokens split out first. The loader
  requires the expected pre-tokenizer text and added-token flags. No BOS is added.
- **Template**: the checkpoint's `chat_template.jinja` (or `--chat-template`) rendered by the
  engine's Jinja interpreter. It has no generation prompt: the rendering ends with the last
  message's `<|end_message|>` and the model writes its own `<|message_model|>` header. The
  reasoning effort comes from the prompt options or `chat_template_kwargs`; `enable_thinking=false`
  selects effort `none`, since reasoning cannot be switched off. Developer messages render as
  system messages. A media part renders as the template's image block,
  `<|content_image|><|unused_200054|><|end_message|>`, in user and tool messages only.
- **Images** ([`processor.h`](../../src/models/inkling2/frontend/processor.h), with `--vision`):
  the reference processor's: alpha composited onto its 204/153 checkerboard of 8-pixel cells,
  40-pixel tiles padded with −1, the BF16 of the FP32 `(v − 127.5) / 127.5`, no resampling. One
  tile is one merged token; the payload holds its four 20-pixel patches in the order the tower
  embeds them. Over `--max-vision-tokens` (default 4,096) an image is resized (bicubic) by the
  largest scale whose tiles fit, or refused with `RejectOversized`; video is refused. The
  preparation is the common one (`models/vision/media_preparation.h`: media cache, single flight,
  `--max-prompt-vision-tokens`, `--media-live-mib` at 9,600 bytes per merged token). The template's
  one placeholder per image is expanded after tokenization to the image's merged tokens: client text
  never produces the placeholder. `count_tokens` reads the grids without decoding the pixels.
- **Output channels** ([`output_parser.h`](../../src/models/inkling2/frontend/output_parser.h)):
  the model writes messages `<|message_model|>[name]<|content_KIND|>body<|end_message|>` and ends
  its turn with `<|content_model_end_sampling|>`. `content_thinking` is reasoning;
  `content_text`, `content_tool_error` and `content_invoke_tool_text` are content;
  `content_invoke_tool_json` is one tool call `{"name": ..., "args": {...}}`, held until its
  `<|end_message|>` and published as a call, or as content when it is not such an object.
- **Thinking**: a chat prompt starts in reasoning (`starts_in_reasoning`): the model always opens
  its turn with a thinking message, and those header tokens count toward the budget. A thinking
  budget closes the open thinking message with the three control tokens
  `<|end_message|><|message_model|><|content_text|>`; the Program executes them with the next
  decode step (`append_forced_tokens`).
- **Structured output** ([`models/output_constraint.h`](../../src/models/output_constraint.h),
  [client contract](../serving/structured-output.md)): the turn is a `text::TurnFrame` of
  `<|message_model|><|content_thinking|>…<|end_message|>` messages, any number, then one
  `<|message_model|><|content_text|>` message with the constrained content; after a token prompt,
  the content alone. The control tokens are in the grammar's vocabulary under a private spelling
  that no UTF-8 text contains, so an answer that spells `<|end_message|>` stays text.
- **Prompt layout** ([`prompt_layout.h`](../../src/models/inkling2/frontend/prompt_layout.h)):
  the token frontiers where a shorter conversation's prompt ends.
- **Sampling defaults** from `generation_config.json`, one preset for thinking and non-thinking;
  an absent `top_k` is 0 (off).

Deliberate differences from Hugging Face: client text (message content, reasoning, tool names and
arguments) is always encoded as text, including strings that spell a special token, which the
Hugging Face tokenizer parses as control tokens; developer messages are accepted as system
messages; `enable_thinking=false` maps to the lowest effort; the media decoder is FFmpeg, so a lossy
image (JPEG) does not decode to the pixels Pillow gives, and an image over the item ceiling is
resized where the reference never resizes.

## Numerics and validation

### Rounding points

The forward follows the reference's BF16 rounding points: the state between visits is BF16, the
visit's residual `r` FP32; block residuals, messages and gates produce FP32 and the input norms
round once (`rmsnorm_f32`); every projection rounds its output to BF16; norms, clips, convolutions,
router and softmax compute in FP32 and round where the reference rounds; the MoE rounds `g`/`a`,
`h` and `o` and sums the weighted experts in FP32 with one rounding; the residual add rounds once
(`residual_add_round_bf16`). Each Op's header states its rounding points as semantic boundaries.

### Declared deviations from the reference

| Deviation | Where |
|---|---|
| NVFP4 experts at their exact stored weights; Transformers dequantizes them to BF16 on load (`bf16(e2m1 · e4m3 · amax / denominator)`). The divisor is applied in FP32 to each accumulated dot | `moe_bank.h` |
| At tp 2 each rank rounds its attention output partial to BF16 before the all-reduce | `linear_row_parallel` |
| At tp 2, in calls of more than 16 tokens (prefill), each rank rounds its MoE partial to BF16 before a BF16 all-reduce with FP32 accumulation | `forward/moe.h` |
| Attention calls of more than 16 tokens (prefill) round exp(logit − m) to FP16 as the operand of the value product and sum each run of 64 keys in FP16 before the FP32 total, without rounding prob to BF16; calls of up to 16 tokens whose query sees more than 128 keys keep exp(logit − m) unrounded | `relative_sink_attention.h` |
| V crosses FP16 in the cache, for cached and current-block rows alike | `relative_sink_attention.h` |
| The logits are rounded to BF16 by the output head before the soft cap, as the published Transformers does with a BF16 `lm_head`; the `bf16` and `native` references of `tools/ref_ink` keep `lm_head` in FP32 | `forward/head.h` |
| The vision tower adds the resampled position embedding to the patch projection in FP32 with one rounding; the reference rounds it to BF16 before the sum | `vision_pos_embed.h`, `execution/vision.cpp` |

The first one makes bit identity with Transformers impossible: the `native` reference
(`tools/ref_ink/native.py`, `--impl native`) is Transformers with the NVFP4 experts at their exact
weights and everything else unchanged, and is the reference for the released model.
`tools/ref_ink/emulate_v00.py` emulates the two-rank attention arithmetic and the FP16 V in the
reference at visit 0.

### Validating a change

1. **Ops**: each new Op has its FP64 oracle test (`tests/ops/test_<op>.cpp`) at small and real
   shapes, single-device and rank shapes ([Op development §6](op-development.md#6-qualification)).
2. **Synthetic model** (`NINFER_TEST_INKLING2_SYNTH_ARTIFACT`):
   `ninfer_inkling2_forward_tp2_test` (KL of tp 2 against tp 1 within the bounds registered in
   [`tests.cmake`](../../tests/models/inkling2/tests.cmake), every replicated value bit-identical
   on the two ranks) and `ninfer_inkling2_forward_blocks_test` (blocks of 16 against token by
   token, bit for bit). The engine's teacher-forcing dump is compared with the FP64 reference of
   the same checkpoint with `tools/ref_q4/tf_compare.py`, against the floor of the BF16 reference.
   The default synthetic checkpoint selects every expert; `synthetic.py --topk 4` exercises the
   selection.
3. **Real model, teacher forcing**: `ninfer_inkling2_tf_driver --mode score` writes a `tfdump/1`
   dump; `tools/ref_ink/ref_dump.py --impl native` writes the reference's, and the same reference
   with `--chunk 16` is its floor (the reference against itself in another valid order).
   `tools/ref_ink/split_compare.py` reports prompt and generated rows apart, per visit and on the
   logits; `route_compare.py` compares the routing.
4. **Statistical criterion on the generated rows** against `native`: (a) mean KL within twice the
   reference's floor; (b) top-1 disagreements no more frequent than twice the rate at which the
   engine disagrees with itself between two valid routes (for example blocks of 64 against
   blocks of 16); (c) no disagreement where the reference's top-1/top-2 margin exceeds the largest
   margin at which the engine changes its own top-1 between two valid routes (1.31 on the released
   model's generated rows: blocks of 256 against the prompt in one block, then one token at a
   time). Prompt rows are
   judged against the per-row floor: near-tie router decisions amplified by the exact NVFP4
   weights move whole rows there.
5. **Greedy**: `ninfer_inkling2_tf_driver --mode generate` against `tools/ref_ink/greedy.py
   --impl native`; the first divergence must satisfy (c). A divergence beyond it is investigated
   by teacher forcing with the greedy's own structure (`--first-block`, `--dump-step`): if those
   logits equal the greedy's, the cause is route noise, not state.
6. **Engine**: `ninfer_inkling2_prefix_reuse_test` (endpoint and anchor resumes and the same prompt
   asked again against the same requests from the root, and an eviction, on the real artifact at
   tp 2), the same with the drafter (`ninfer_inkling2_prefix_reuse_spec_test`,
   `--prefill-chunk 1 --spec 3`) and the frontend tests.
   The `ninfer_inkling2_*_transport*` tests compare configured-off and direct runs in fresh
   processes. The Program checks both ranks' visit state and rank 0's soft-capped logits at 767,
   768, 2,048 and 4,096 columns and after continuation. Engine checks cover prefix reuse, batched
   decode, an image across the first prefill call's half boundary, fixed DSpark and DFlash2, and
   automatic drafter selection. Fixed-drafter comparisons require verification rounds and the
   same accepted drafts. The direct cases skip when CUDA cannot enable peer access.
7. **Speculative decoding** (synthetic artifact with an `mtp` component from
   `tools/ref_ink/synthetic_mtp.py`): `ninfer_inkling2_speculative_round{,_tp2}_test` (fake
   drafts, K = 1, 3, 5, 7), `ninfer_inkling2_features_tp2_test` (the feature sink) and
   `ninfer_inkling2_drafter_round{,_tp2}_test` (the drafter proposing, K = 1, 3, 7): the ids of
   the greedy without drafter and every committed column's logits, bit for bit. The `dspark_draft`
   Ops have their FP64-oracle test. From the server, the text with `--spec mtp` must equal the
   text without it, at temperature 0 and with sampling at the same seed.
8. **Loop contrast**: the `ninfer_inkling2_loopcd_*` tests and `ninfer_loop_contrast_test`
   ([above](#loop-contrast-loopcd)); with the option off the model must keep its bits.

9. **Vision**: `ninfer_inkling2_vision_control_test` (CPU: the control tables byte for byte
   against the reference's own functions, `tools/ref_ink/vision_control_fixture.py`); on the
   synthetic artifact `ninfer_inkling2_vision_session{,_tp1}_test` (a prefill with images, cut by
   chunks, against other chunks at tp 1 and the tower on the other rank at tp 2, bit for bit) and
   `ninfer_inkling2_vision_splice{,_tp1}_test` (the image's columns of the normed embeddings).
   The tower against the reference: `ninfer_inkling2_vision_driver --mode dump` writes its stages
   for images' patch rows, compared with the reference as `from_pretrained(dtype=bfloat16)` runs
   it and with the same module in FP64. At every stage (embeddings, pre_norm, blocks 1, 2, 12, 23,
   merger) the tower's distance from FP64 must stay within 1.25 times the reference's; on 9 images
   from 677 to 20,737 rows it stays within 1.07. The criterion catches structural errors (RoPE
   axes, position taps, class token, pre_norm, merger order: factors of 2.8 and more) but not GELU
   tanh or eps 1e-6, whose effect stays under the reference's BF16 noise: the call sites and the
   Ops' tests fix those.
   Through the Engine, `ninfer_inkling2_engine_vision{,_tp1}_test` on the synthetic artifact
   (`--part`): the prompt ceiling against the item default, determinism and an image that reaches
   the output, images that add prefill chunks, four lanes with images against each alone, and
   prefix reuse around images (same turn again, same image resumed, another image of the same
   grid, a frontier inside an image and raw placeholder tokens not resumed) against the same
   prompts from the root.
   On the released model, `ninfer_inkling2_engine_vision_tp2_real_test` runs the greedy cases of
   `engine_greedy_fixture.json` (`tools/ref_ink/greedy.py --impl native` with the tower, written
   by `tools/ref_ink/engine_greedy_fixture.py`) under rule (c) and the words the answer must hold:
   a lost image can first diverge at a near-tie the rule admits. Larger sets run with `--cases`:
   on 8 image prompts (12 to 494 image tokens, PNG, palette, RGBA, WebP, two images, a second
   turn) the prompt ids are the reference's, every first divergence falls at a reference margin of
   0.30 or less, the answers describe the same images, and the tower on either rank gives the same
   ids; 3 of the 8 agree over their first 32 tokens, against 4 of 6 short text prompts, and the
   reference itself changes its top-1 within them on 3 of the other 5 when its tower runs in FP32.

A change whose produced values are bit-identical, proven by exact comparison of two dumps
(`tools/ref_ink/bitcmp.py` compares dump trees byte for byte), needs only that proof.

## Where things are

| Path | Responsibility |
|---|---|
| `src/models/inkling2/config.{h,cpp}` | Text and vision configs, the processor config, layer kinds, the visit schedule, `is_inkling2` |
| `weights.h` | logical parameter names and ids |
| `model.{h,cpp}`, `load.{h,cpp}`, `load/{bindings,text,vision}.cpp` | load plan, bindings, materialization, resources |
| `load/sharding.{h,cpp}` | tp 2 placement rules and parent placements |
| `execution/parameters.{h,cpp}` | native operands per rank, stacked attention inputs, expert banks |
| `execution/tp.{h,cpp}` | `shard_text_config` |
| `execution/forward.{h,cpp}`, `execution/forward/*.h` | the forward and its workspace planning |
| `execution/vision.{h,cpp}`, `program/vision_control.{h,cpp}` | the vision tower and its workspace plan; an image's control tables |
| `state/visit_state.{h,cpp}` | per-sequence state per rank |
| `program/program.{h,cpp}`, `program/runtime_types.h` | the Program contract types |
| `program/program_impl.{h,cpp}` | lanes, admission, transactions, prefix reuse, commits |
| `program/execution.{h,cpp}` | forward calls, Vision prefill sessions, decode graph, anchor image, sampling, scoring, startup layout |
| `program/speculative/round.{h,cpp}`, `state/conv_record.{h,cpp}` | the speculative verification round and its convolution record |
| `draft/config.{h,cpp}`, `draft/parameters.{h,cpp}`, `draft/draft.{h,cpp}`, `load/draft.cpp` | the DSpark drafter: config, per-rank operands, context and proposals, bindings |
| `instance.{h,cpp}`, `chat_format.h` | model instance, startup checks, KV capacity, Engine start; the chat format and reasoning efforts serving reads |
| `frontend/` | tokenizer, chat template, image processor, prompt layout, output parser and session |
| `include/ninfer/ops/{relative_sink_attention,moe_sigmoid_route,moe_bank,short_conv,short_conv_record,depth_attention,message_gate,residual_mix,rmsnorm_f32,residual_f32,softcap,dspark_draft,loop_contrast}.h`, `tp2/concat_rows.h` | the Op contracts this family added; implementations in `src/ops/<family>/` |
| `src/ops/linear/bf16/shapes/inkling2.cu` | the family's BF16 shard shapes (generic route's bits) |
| `tools/convert/inkling2.py`, `inkling2_recipes.py` | checkpoint adapter and recipe (`text`, optional `mtp`, `dflash2`, `vision`) |
| `tools/capy_flash/add_vision.py`, `inkling2_vision.py` | the tower added to an artifact from the pinned checkpoint |
| `tools/ref_ink/` | references, dumps, comparisons, synthetic checkpoint, drafter and test artifact, conversion check |
| `tests/models/inkling2/` | config, shard map, loading (also the tower), frontend (also images against the reference processor), forward driver (also speculative rounds and the drafter), prefix reuse, images through the Engine |

## Adding a model family

[Adding a model](adding-a-model.md) has the steps and the files to touch outside the family's
directory. Two-device execution follows [two-GPU layer §6](two-gpu-layer.md#6-adding-a-new-model-to-tp2):
placement rules with a shard-map test, a config split, and a tp 2 check against tp 1.
