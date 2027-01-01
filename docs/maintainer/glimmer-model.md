# Muse Glimmer model reference

This reference defines the mathematics of `MuseGlimmerForCausalLM` (`glimmer`), the text model of Meta's Muse Glimmer
1.5 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`), and of its image tower, and how the family `src/models/glimmer/`
implements them. The family reuses the Engine cores, the Ops and the artifact layer; its own Ops are declared in
`include/ninfer/ops/glimmer_attention.h`, `glimmer_attention_k8v4.h`, `glimmer_head.h`, `glimmer_head_screen.h` and
`glimmer_draft.h`. Its DFlash2 drafter follows Inkling 2's ([Inkling 2 model](inkling2-model.md)) with a 16-column
block and five target states, and its frontend renders the checkpoint's own Jinja template.

[Engine architecture](engine-architecture.md) defines ownership and execution;
[artifact container](artifact-container.md) the stored objects and bindings;
[two-GPU tensor parallelism](tensor-parallel.md) the transports and two-device graphs;
[token embedding in host memory](embedding-host.md) the HostMapped placement;
[DFlash2](dflash.md) the drafter's conditioning and proposals; [Op development](op-development.md) the Op contracts
and their qualification.

The upstream authority is vLLM's implementation of the checkpoint (`vllm/model_executor/models/muse_glimmer.py`
for the text model, `qwen3_dflash2.py` and `qwen3_dflash.py` for the drafter, `vllm/tool_parsers/muse_tool_parser.py`
for the output format, `quantization/modelopt.py` for the NVFP4 semantics), with the checkpoint's `config.json`,
`hf_quant_config.json`, `generation_config.json`, `tokenizer.json` and `chat_template.jinja`. For images it is
Transformers' `muse_glimmer` (the tower, the image processor and the processor), with the position table read as the
1.5 checkpoint asks ([Images](#images)).

## Scope

| Supported | Not supported |
|---|---|
| Text generation and CausalScoring through the public Engine (`ninfer-serve`, `ninfer`, `ninfer-perplexity`) | `--kv-dtype` other than `bf16` and `k8v4` |
| Images in chat prompts with `--vision` and an artifact with the [vision component](#the-vision-component) ([Images](#images)), encoded on the GPU of `--vision-device` | Video |
| `--tp 2` on compute capability 12.0 for the released model; `--tp 1` for artifacts that fit one board (the synthetic test artifact) | |
| `--max-concurrency 1` to `16`, with the context cache or without (`--no-prefix-reuse`) ([Several requests](#several-requests)) | More than 16 requests at a time; a Host or disk tier of the context cache |
| Speculative decoding with the artifact's DFlash2 drafter (component `dflash2`): `--spec dflash2 --draft-tokens 1..15`, or a round or an ordinary step chosen for every step, `--spec auto --draft-tokens 1..7` ([Choosing the step](#choosing-the-step---spec-auto)); with `--adaptive-draft N` a round of one request verifies as many of up to N drafts as pay ([Choosing the width](#choosing-the-width---adaptive-draft-n)) | `--spec mtp`, `--lm-head-draft` |
| Greedy decoding and host sampling from the FP32 logits (temperature, top-k up to 64, top-p, min-p, presence and frequency penalties) | `--mask-scripts`, loop contrast |
| Tool calls, reasoning effort, thinking budget, stop tokens and strings, [structured output](#structured-output) | `tool_choice` other than automatic (`required`, allowed names, `parallel=false`, strict constraints); the reasoning EOS guard |
| Decode from CUDA Graphs (`--no-cuda-graph`: eager); `--embedding-host` | |
| One LoRA adapter on the text layers for the life of the process, `--lora` ([Glimmer LoRA adapters](glimmer-lora.md)) | An adapter per request; adapters of the image tower, the embedding, the output head or the drafter |

The refusals live in `parse_config` ([`config.cpp`](../../src/models/glimmer/config.cpp)), `Startup::validate` and
`validate_artifact` ([`instance.cpp`](../../src/models/glimmer/instance.cpp)), the checks every lane family shares
([`lanes/options.cpp`](../../src/models/lanes/options.cpp)) and the frontend
([`chat_frontend_impl.h`](../../src/models/frontend/chat_frontend_impl.h): `tool_choice`). A
`--max-context` above the checkpoint's `max_position_embeddings` (1,048,576) stops the start.

## Configuration

`parse_config` reads the text component's config, the checkpoint's `text_config` with
`"architectures": ["MuseGlimmerForCausalLM"]` and `model_type` `muse_glimmer_text`; every member is read or compared
with the one supported value, and an unknown member is an error.

| Quantity | Value |
|---|---|
| Layers | 52; `layer_types` [sliding, sliding, sliding, full] × 13: global at 3, 7, …, 51 |
| Hidden H / feed-forward F | 6,656 / 19,968 (SwiGLU, `hidden_activation: silu`) |
| Heads Q / KV / head_dim | 32 / 2 / 128 (16 query heads per KV head) |
| Sliding window | 2,048 |
| RoPE | NEOX layout, θ 5e5 on the sliding layers only (`layer_rope_theta` 0 on the global layers: no RoPE) |
| `qk_scale_factor` | 3.87 |
| `output_multiplier` / `final_logit_softcapping` | 0.19611613513818404 / 20.0 |
| eps | `rms_norm_eps` 1e-5 (pre norms, qk-norm, embedding norm, final norm), `post_norm_eps` 1e-8 (post norms) |
| Vocabulary | 202,048 (200,000 BPE + 2,048 special); the output head is padded to 202,240 rows (a multiple of 256) |
| Bias | none |
| Context | `max_position_embeddings` 1,048,576 |

## Mathematics

```text
x = rmsnorm_noweight(embed[ids], 1e-5)
for l in 0..51:
    h = rmsnorm(x, 1 + w_in[l], 1e-5)
    q, k, v, g = W_q h, W_k h, W_v h, W_gate h       # g [32 * 128] reads the normalized layer input
    q = bf16(rmsnorm_noweight_fp32(q per head, 1e-5) * 3.87)
    k = bf16(rmsnorm_noweight_fp32(k per head, 1e-5))
    if sliding: q, k = rope_neox(q, k, position, theta 5e5)
    a = softmax(q k^T / sqrt(128) + causal mask [window 2048 on sliding layers]) v
    a = sigmoid(g) * a                               # elementwise over every head's 128 values
    x = x + rmsnorm(W_o a, 1 + w_post_attn[l], 1e-8)
    h = rmsnorm(x, 1 + w_pre_ffn[l], 1e-5)
    x = x + rmsnorm(W_down(silu(W_gate_ffn h) * W_up h), 1 + w_post_ffn[l], 1e-8)
x = rmsnorm(x, w_final, 1e-5)                        # the weight as the scale, no unit offset
logits = 20 * tanh((W_head x) * 0.19611613513818404 / 20)
```

- The four norms of a layer (`input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`,
  `post_feedforward_layernorm`) scale by `1 + w`; the final norm by `w`; the embedding norm and the qk-norm have no
  weight.
- The attention gate is `self_attn.gate_proj`, distinct from `mlp.gate_proj`, and acts elementwise on the attention
  output.
- Window: the query at position i sees the keys [i − 2047, i] on a sliding layer, 2,048 positions with itself
  (FlashAttention's `window = (sliding_window − 1, 0)`); a global layer sees [0, i].
- The softmax scale is 1/√128; the 3.87 multiplies q after its norm and before its BF16 rounding. The attention
  logits have no softcap.
- The released checkpoint is quantized with ModelOpt NVFP4 (E2M1 codes in groups of 16 with E4M3 scales and an FP32
  per-tensor divisor): the feed-forward projections W4A4 with a static calibrated activation scale (`input_scale`),
  the attention projections, the token embedding and the output head W4A16, the norms BF16. One divisor is shared by
  the stacked parents [q, k, v, gate] and [gate, up], as in the checkpoint.

### Drafter

The drafter (`DFlash2DraftModel`, `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, W4A16 NVFP4) has 5 non-causal
layers (32 / 8 / 128 heads, sliding window 2,048, RoPE θ 5e5, qk-norm with a weight), a dynamic convolution of 2 taps
before its attention and its feed-forward block, and a candidate selector of rank 256 over the top 16 tokens. It
reads the target's hidden states after the blocks 1, 13, 25, 37 and 49, concatenated in that order, and projects them
(`fc`, 33,280 → 6,656) into the context of its layers. A round is a block of 16 columns, the anchor followed by 15
mask tokens (id 201,818), embedded with the target's token embedding without its norm; columns 1 to 15 go through
the target's output head without the multiplier and the softcap (raw logits), and the selector adds its codebook
correction to those values. The drafter has no embedding or output head of its own.

## Artifact and conversion

- Components: `text`, and `dflash2` from the drafter checkpoint. Resources: `tokenizer.json`,
  `tokenizer_config.json`, `generation_config.json` and `chat_template.jinja` of the NVFP4 checkpoint.
- Recipe `muse_glimmer_nvfp4` ([weight conversion](../weight-conversion.md)): the adapter
  `tools/convert/glimmer.py` copies the ModelOpt codes and E4M3 scales of every NVFP4 parent, writes each divisor as
  `fl32(1 / weight_scale_2)` and each activation divisor as `fl32(1 / input_scale)` (the one rounding), stores the
  token embedding in a row layout (`nvfp4_row_e4m3_g16`, `row_interleaved_v1`: 3,328 bytes of codes then 416 of
  scales per row, with its global scale), and pads the output head with rows of zero codes and scales.
- Logical names (`src/models/glimmer/weights.h`): `text/token_embedding`, `text/layers/<l>/{input_norm,
  post_attention_norm, pre_ffn_norm, post_ffn_norm}`, `text/layers/<l>/attention/{query, key, value, gate}` (one
  parent [8,704, 6,656] in that order), `attention/output`, `ffn/{gate, up}` (one parent [39,936, 6,656]), `ffn/down`,
  `text/final_norm`, `text/output_head`; under `dflash2/` the drafter's names as Inkling 2's, with
  `feature_projection` over five states and `attention/query` a parent of its own beside `attention/{key, value}`
  (a row view of an NVFP4 parent is not a native Weight, and the context projection reads `key|value` alone).
- Linear policies: `AllowA4` on `ffn_input` and `ffn_product`, `A16Only` everywhere else (the drafter included).
- `tools/ref_gl/check_conversion.py --checkpoint DIR --draft DIR --artifact X.ninfer` decodes every parameter of the
  artifact and compares it with the checkpoint tensors: codes and scales byte for byte, divisors, global scale, norms,
  and the padding rows of the head.

### The vision component

The optional component `vision` is the image tower of the BF16 checkpoint (`meta-models/Muse-Glimmer-1.5-30B`:
`model.vision_tower.*`, `model.vision_adapter.*` and `model.vision_projection.weight`, 809 tensors, 3.84 GB), not the
quantized tower of the NVFP4 release. Its config is the checkpoint's `vision_config` with the members of `config.json`
that describe the adapter and the placeholder; `parse_vision_config`
([`config.cpp`](../../src/models/glimmer/config.cpp)) reads every member or refuses it and supports the released
geometry alone (`VisionConfig`, [`vision_config.h`](../../src/models/glimmer/vision_config.h)):

| Quantity | Value |
|---|---|
| Width Hv; heads (of 96); blocks | 1,536; 16; 50 |
| MLP width | 8,960, exact GELU |
| Patch; frames per patch; merge | 14 px; 2 (an image repeats its one); 2 × 2 patches per merged token (28 px) |
| Position table; attention window | 32 × 32 rows; 32 × 32 patches |
| Global blocks | 3, 7, …, 47 and 49 |
| Adapter | 4 Hv → 4,096 → 4,096 → 6,656, no biases |
| LayerNorm eps; RoPE θ | 1e-5; 1e4 |

- The converter ([`tools/convert/glimmer_vision.py`](../../tools/convert/glimmer_vision.py)) keeps the checkpoint's
  words. Its two transformations are exact: each block's query, key and value rows form one `[3 Hv, Hv]` parent (their
  biases one `[3 Hv]`), and the columns of the adapter's `fc1` are reordered from (channel, patch) to (patch, channel),
  because the engine feeds the four patches of a merged token side by side.
- The component's resource `processor_config.json` is checked at load against the processor the frontend implements
  (`parse_processor_config`).
- `tools/capy_flash/add_vision.py` adds the component to a text artifact
  ([weight conversion](../weight-conversion.md)); `parse_config` reads it with `options.vision`, and `--vision` stops
  the start for an artifact without it.

## Loading and two-rank tensor parallelism

Placement rules: [`load/sharding.cpp`](../../src/models/glimmer/load/sharding.cpp). Slices are cut at load time from
one artifact; every rank's slice of an NVFP4 parent is a complete parent with the same divisor.

| Parameter | Rank r of 2 | Residency |
|---|---|---|
| `text/token_embedding` and its global scale | replicated | HostMapped with `--embedding-host` (also at `--tp 1`), otherwise device |
| text norms, `final_norm` | replicated | device |
| `attention/{query, gate}`; `attention/{key, value}` | rows of query heads [16 r, 16 (r + 1)); rows of KV head r | device: per rank one parent [q_r \| k_r \| v_r \| gate_r] = [4,352, 6,656] |
| `attention/output` | columns of the rank's heads → [6,656, 2,048] (row-parallel) | device |
| `ffn/{gate, up}`; `ffn/down` | rows [9,984 r, 9,984 (r + 1)) of each block → [19,968, 6,656]; columns → [6,656, 9,984] | device |
| `text/output_head` | rows [101,120 r, 101,120 (r + 1)) | device |
| drafter `attention/query`, `attention/{key, value}` | rows of query heads; rows of KV heads → parent [1,024, 6,656] | device |
| drafter `attention/output`, `mlp/{gate, up}`, `mlp/down` | as the text model's | device |
| drafter `feature_projection`, norms, convolutions, `hidden_projection` | replicated | device |
| drafter `candidate_selector/{predecessor, successor}_codebook` | replicated | HostMapped with `--embedding-host` |
| `vision/*` (with `--vision`) | whole | HostMapped, always: 3.58 GiB of page-locked memory that the encoding rank streams from ([Images](#images)) |

Each layer exchanges two BF16 partial sums of [6,656, C] between the ranks, after `attention/output` and after
`ffn/down`; every replicated value is bit-identical on the two ranks. The NVFP4 shapes of the two-rank placement are
registered in `ops::linear` (`src/ops/linear/nvfp4/`) and give every column the same bits for any call of up to 16
columns; the one-rank shapes run the untuned routes and do not.

## Per-sequence state

Each rank owns a `KvState` ([`state/kv_state.h`](../../src/models/glimmer/state/kv_state.h)) planned in one backing:

| State | Layout |
|---|---|
| Rings of the 39 sliding layers | per layer K and V BF16 [128, padded capacity, KV heads of the rank, lanes]; capacity 2,063 = window + 15 positions, position x in slot x mod 2,063 |
| Pages of the 13 global layers | per layer K and V BF16 page-major [128, 64, KV heads of the rank, pages], or with `--kv-dtype k8v4` K as codes U8 [128, 64, KV heads, pages] and scales FP16 [2, 64, KV heads, pages], V as codes U8 [64, 64, KV heads, pages] and scales U8 [8, 64, KV heads, pages]; a block table of pages per lane |
| Batch row | the lane of each row of a call |

- V is BF16 in both (the core's BFloat16 KV profile keeps V in FP16); the family plans its
  own planes ([`state/ring_kv.h`](../../src/models/glimmer/state/ring_kv.h)).
- With `--kv-dtype k8v4` the keys are INT8 codes with one FP16 scale per 64 consecutive values of a head, the values
  E2M1 codes with one E4M3 scale per 16, without the rotation the engine's other caches of these formats apply. For the
  values that is the K/V recipe of the release (its model card: global layers NVFP4 in 1x16 blocks without a global
  scale, local layers BF16). The rings stay BF16 in every case. The codes of a row are stored in the order in which the
  kernels feed them to the tensor cores ([`attention_k8v4/launch.h`](../../src/ops/glimmer/attention_k8v4/launch.h));
  everything else moves whole pages.
- A verification from frontier L writes up to L + 15 and may commit only L + 1. With rings of window + 15 positions
  every slot a rejected position overwrites held a position no later query sees, so the rings need no rollback; the
  global pages are rewritten from the frontier.
- The global K/V costs 13 layers × 2 × 128 × 2 bytes = 6,656 bytes per token on each rank at `--tp 2`, or
  13 × (132 + 72) = 2,652 in K8V4; the rings do not grow with the context.
- The pool holds `--max-context` positions, or with several lanes the pages of `--kv-capacity` tokens; there
  `--kv-capacity auto` sizes it from the free memory after the weights. With the context cache the running requests
  share it with the kept conversations ([Context cache](#context-cache)); without it several lanes give a request all
  its pages at admission (prompt, output limit, a round's drafts and one position more).
- On two 16 GB boards with `--profile muse-glimmer` (the token embedding in host memory, the drafter loaded) the
  startup line reports 6.09 GiB of runtime and 1.31 GiB free per rank at the profile's 786,432 tokens, with eight state
  images of the context cache and the drafter's screen of the output head. At the checkpoint's 1,048,576 the global
  pages take 1.63 GiB more (262,144 × 6,656 bytes): one image fits and the screen does not, 7.21 GiB of runtime and
  196 MiB free.
- `--kv-dtype k8v4` against BF16 K/V on the same engine, teacher-forced: at 128k tokens of context NLL +0.10 % (95 %
  interval +0.03 to +0.17) over 30,410 positions of books, encyclopedia, code and the assistant's turns of agent
  sessions, and on 13,174 of them mean KL 0.0020 and the same top token at 98.5 %; the retrieval of look-alike details
  is in the [guide](../serving/capy-flash.md#on-muse-glimmer-15). The release's model card gives NVFP4 for the keys as
  well: over nine such prompts that costs 2.0 points of the probability of the right answer (95 % interval 0.4 to 3.6),
  and in the four whose answers were examined every lost code had become that of the other gate or of another city, so
  the keys keep 8 bits. In the tool results of agent sessions, tokens the model never writes, BF16 K/V rounded to INT8
  already gives KL 0.16: divergences there say nothing about a K/V format. The rings stay BF16 because the sliding
  layers do not bear 4 bits: NVFP4 there as well takes the KL on short texts from 0.0044 to 0.046.

## Execution

[`program/execution.cpp`](../../src/models/glimmer/program/execution.cpp) runs the forward
([`execution/forward/`](../../src/models/glimmer/execution/forward)) over the lanes:

| Step | Op | Output |
|---|---|---|
| embedding | `glimmer_embedding_nvfp4(ids, table, G, normalize, 1e-5)` | x BF16 [6,656, C] |
| 1 | `rmsnorm(x, input_norm, 1e-5, unit_offset)` | h |
| 2 | `linear(h, attention input parent, A16Only)` | rows q, k, v, gate |
| 3 | `glimmer_qk_prep(q, k, positions, inv_freq or none, 3.87, 1e-5)` | q, k BF16 |
| 4 | `glimmer_local_attention` (the layer's ring) or `glimmer_global_attention` (its pages; `glimmer_global_attention_k8v4` on K8V4 pages), with the gate | a BF16 [2,048, C] |
| 5 | `linear_row_parallel(a, attention/output)` and the exchange | y |
| 6 | `rmsnorm(y, post_attention_norm, 1e-8, unit_offset)`, `residual_add` | x |
| 7-8 | `rmsnorm(x, pre_ffn_norm, 1e-5, unit_offset)`, `linear(h, ffn input parent, decode_policy(AllowA4))` | gate, up |
| 9-10 | `silu_mul`, `linear_row_parallel(u, ffn/down, AllowA4)` and the exchange | z |
| 11 | `rmsnorm(z, post_ffn_norm, 1e-8, unit_offset)`, `residual_add` | x, the block's output |
| head | `rmsnorm(x, final_norm, 1e-5)`, `glimmer_head` (CappedF32) per rank, rows gathered on rank 0 (a round of drafts leaves them on their rank) | FP32 logits [202,240, n] |

- The feed-forward parents run A4 only above 16 columns (prompt chunks); decode and verification stay A16.
- Prompt chunks (`--prefill-chunk`) run eagerly on one lane. A single-token decode replays one captured graph, and a
  decode step of B lanes runs as one forward of B rows with one captured graph per B, as does a round of drafts of B
  lanes ([Several rows](#several-rows)).
- `glimmer_global_attention` runs a prompt call of up to 320 tokens with at least 32,768 visible keys
  (`glimmer_query_bits_tokens`) as consecutive launches of 16 columns, which get the bits it gives a decode step. In
  its kernel for wider calls a block takes 64 columns of two query heads and walks every key: with few columns most of
  the GPU is idle, and up to about 500 of them take the time of 64. Where the chunks of a prompt end (after a resume,
  with another `--prefill-chunk`) thus decides which of the two sets of bits, equal in precision, its last tokens take.
- Steps 6 and 11 are one `glimmer_norm_residual_norm` each (the post norm, the add and the next norm).
- At `--tp 2` a prompt chunk of at least 768 tokens runs in slices of about 1,024 columns (`prefill_slices`), issued
  block by block (the attention of every slice, the FFN of every slice, the next layer's attention, ...;
  [`execution/forward/overlap.h`](../../src/models/glimmer/execution/forward/overlap.h)): each block begins its
  exchange on its slice's lane of the split transport (`allreduce_sum_begin`), the slice's next block receives it
  (`allreduce_sum_receive`) and its residual step adds the two partials as the combine does, so a slice's exchange
  overlaps the other slices' compute with the bits of the chunk as one call. Without direct peer access (or with
  `--no-tp-p2p`) the split transport is the pinned-host `HostExchange` and its 1,024-column exchange takes longer than
  the slice's FFN: with two slices the GPUs wait for it twice per layer, with the four of a chunk of 4,096 never. With
  effective peer access `ForwardExecution` attaches direct `PeerLanes` at startup. The log reports
  `prefill overlap: direct peer lanes + slices` or `pinned host lanes + slices`. On a P2P-capable 2× RTX 5060 Ti
  16 GB pair the direct route matched `--no-tp-p2p` within 0.10% on both the chunk-2048/concurrency-2
  workload and `--profile muse-glimmer`, with identical greedy text tokens and accepted drafts.
  The chunk/concurrency sweep stayed within 0.28%; sliced vision parity remains unverified.
- A chunk above 2,048 tokens runs whole only while no other lane is running and in a prompt without images to read;
  otherwise 2,048 at a time, so that the other lanes' steps come as often. The bits do not depend on the other lanes:
  each call also carries the tokens of the chunk it is a piece of (`prompt_call`, `ForwardColumns::route_tokens`), by
  which an Op with routes of different bits chooses one.
- Rows past the vocabulary come out of the head as −inf. A greedy row takes the argmax of the FP32 logits on the GPU;
  a row with sampling or penalties is chosen by the host sampler
  ([`core/host_sampler.h`](../../src/core/host_sampler.h)), which draws at a temperature by adding to each kept token's
  `logit / T` a Gumbel noise that is a pure function of (seed, position, token)
  ([`core/gumbel_noise.h`](../../src/core/gumbel_noise.h)) and taking the largest: a draw from the kept distribution.
- The host reads the tokens a draw can keep, not the column
  ([`lanes/logit_columns.h`](../../src/models/lanes/logit_columns.h), common with Inkling 2): the device finds the 64
  largest logits, the most a top-k keeps, and every tie of the last one
  ([`ops/top_candidates.h`](../../include/ninfer/ops/top_candidates.h)), in all of a step's columns at once, and the
  sampler ranks them as it ranks a column. A row with penalties or a token mask, and a column with more ties than the
  list holds, copy the whole column.

### Images

With `--vision` a prompt's images go through the tower
([`execution/vision.h`](../../src/models/glimmer/execution/vision.h)) on the rank of `--vision-device`. One call encodes
one image from its patch rows (the frontend's payload,
[`processor.h`](../../src/models/glimmer/frontend/processor.h)) to its merged embeddings, P patches in, P / 4 columns
out, BF16 at every Op's output:

```text
x        = layer_norm(patch_embedding · patches + posemb, pre_norm)      # posemb added in FP32 to the BF16 product
block:   q|k|v = qkv · layer_norm(x, norm1) + bias; rope(q, k) at (column, row)
         x = x + bf16(output · attention(q, k, v) + bias)                # over the patch's window, or the image
         x = x + bf16(fc2 · gelu(fc1 · layer_norm(x, norm2) + bias) + bias)
m        = layer_norm(x, post_norm) as [4 Hv, P / 4]
rows     = rmsnorm_noweight(projection · gelu(adapter_fc2 · gelu(adapter_fc1 · m)), 1e-5)            # [6,656, P / 4]
```

- **Order of the patches** ([`vision_layout.h`](../../src/models/glimmer/vision_layout.h)): window by window, the
  windows of one size side by side (at most four sizes: whole, right edge, bottom edge, corner), and inside a window by
  merged token. A windowed block is then one packed attention call per size over equal segments, and the merge is a view;
  the merged tokens return to raster order after `post_norm`. The tables of that order depend on the grid alone.
- **Position table**: bilinear (`align_corners=False`), without weight past its border, read by (row, column). The 1.5
  checkpoint sets `use_ij_pos_encoding`; an implementation that reads it by (column, row), the convention of the 1.0,
  gives other embeddings on every image that is not square, with no error. The RoPE takes 24 pairs from the column and
  24 from the row, both 1-based.
- **The block** is the towers' shared one ([`encoder_block.h`](../../src/models/vision/encoder_block.h), [shared
  blocks](block-specs.md)) with this tower's parameters.
- **The weights stream** ([`weight_stream.h`](../../src/models/vision/weight_stream.h)). They stay in page-locked memory
  and pass through two slots of the workspace, one stage at a time (patch embedding; attention, `fc1` and `fc2` of each
  block; `fc1`, `fc2` and projection of the adapter): a copy stream fills the next stage's slot while the tower
  computes the current one. Between images the tower holds no VRAM. An image costs at least one pass over the 3.84 GB, about 0.14 s here.
- **Prefill**: the common [`vision::PrefillSession`](../../src/models/vision/prefill_session.h). The chunks end before
  the next image's rows, an image is encoded when the first chunk that reads it runs, its rows stay in the ranks'
  handoff for its chunks (the other rank receives a copy) and its patch rows are released after that chunk. The
  forward puts them in the image's columns in place of the normalized token embeddings (`ForwardImage`); the drafter
  reads them through the target's states. One prompt's images are prefilled at a time.
- **Memory** (`SequenceLayout::vision`): on the encoding rank the encode overlays the forward's arena, which no forward
  uses meanwhile, and the handoff of one image of up to `--max-vision-tokens` merged tokens (4,096 by default and at
  most, the released processor's ceiling) follows it; the other rank adds the handoff only, 54.5 MB at 4,096. The KV capacity's
  fixed bytes take the larger rank's workspace. With the profile's flags and `--vision-device 1` the free memory
  falls by 58 MiB on GPU 0 and 158 MiB on GPU 1.
- `causal_score` takes text prompts only.

### Several requests

With `--max-concurrency` above 1 the lanes share the pool of global pages; each lane owns its rings and its
block-table row, and a call writes only its rows' lanes. The context cache keeps conversations beside the running
requests, in the same pool. With the drafter each lane also owns the drafter's context and pending features: at
`--tp 2` 20,971,520 + 4,259,840 bytes (24.06 MiB) per lane and rank.

### Context cache

The Program ([`program/program_impl.cpp`](../../src/models/glimmer/program/program_impl.cpp)) keeps the finished
conversations on the device while the page pool and the state images last. The common resource manager
catalogues each as one private continuation with two checkpoints, and the leading blocks they start with as shared
prefixes ([below](#shared-leading-blocks)):

- the **endpoint**, every executed token;
- the **prompt anchor**, the state after the prompt, from which a turn that changes or drops the last answer resumes.

| What | Where |
|---|---|
| Global K/V of both checkpoints | the conversation's pool pages, trimmed to its executed tokens when its request finishes; they stay in place and only change owner, or have several (those of a shared leading block) |
| The lane's rings and the drafter's context of a checkpoint | one state image, which any lane can take: at `--tp 2` 43,450,368 bytes of rings and 20,971,520 of drafter context (without a drafter only the rings) per rank, and 425,984 for one page of global K/V when leading blocks are shared |
| Endpoint of the last conversation that ran in a lane | the lane itself, until another conversation takes it; continuing it there copies nothing |

- A request that continues a conversation takes over its pages, restores the checkpoint's image, and is catalogued in
  its place when it finishes. An image is copied stream-ordered on every rank after the drafter has consumed its
  pending features, so a resume computes the bits of a resume in the lane. A copy covers one lane's rings
  (`lane_rings`): the other lanes write on between two of their steps.
- A conversation keeps on the Host the FP32 logits and the argmax that followed its prompt's last token
  ([`prompt_end.h`](../../src/models/prompt_end.h), about 0.8 MB). The same prompt asked again restores the state at
  the prompt's end and chooses its first token from them: no forward runs, and the answer has the bits of the first
  time whatever the chunks. The reuse it reports is every prompt token but the last.
- One request continues a conversation: another that asks for it at the same moment starts from the shared leading
  block, or from the root.
- With images the tokens do not tell two prompts apart: every image of one grid has the same placeholders. The digest
  of a prefix takes in each image after its last row (`vision::prefix_digests`), and a checkpoint is resumed only when
  the images before its end are the same, by content (`vision::same_covered_items`), and none crosses it: a
  conversation cancelled inside an image is not resumed there. The images before the checkpoint are not encoded again.
  A leading block is text alone (images belong to user and tool messages), so conversations over different images share
  their system message.
- A request that continues a conversation goes to the lane that still holds its endpoint. Any other goes to a free lane
  without one, or to the one whose endpoint is the cheapest to move (`admission_lane`): it moves to an image.
- `--device-state-slots` counts the images. `resolve_context_memory`
  ([`lanes/state_images.h`](../../src/models/lanes/state_images.h)) takes as many as fit beside the pool
  with 192 MiB kept free, 64 MiB for the first one (or `--vram-headroom-mib` with `--kv-capacity auto`, whose pool takes
  what the images leave). A pool that fits without images starts without: a conversation is then kept only in its lane.
  With one lane two conversations alternate from their endpoints with three images and from their prompt anchors with
  two; with one image the cache holds one conversation. A request admitted while the running ones hold every image has
  no prompt anchor.
- Admission takes the pages of the prompt and of one `--kv-lease-window` of output, not of the whole output limit, and
  leaves every running request its next window. A decode step that comes near the end of its pages first extends them
  by another window; when the pool is short the Engine releases idle conversations (`device_kv_lease_shortfall`). The
  pool holds at least `--max-context` positions, so with one lane a running answer always gets its pages. With several,
  once no conversation is left to release, an answer goes on to the end of the pages it holds and ends there with
  `kv_cache_capacity`, unless pages come back first (`device_kv_lease_settlement_tokens`); no request is admitted in
  the meantime.
- When pages or images do not suffice for an admission, the pressure session
  ([`program/pressure_planner.cpp`](../../src/models/glimmer/program/pressure_planner.cpp)) offers the common planner
  every combination of evicting a conversation or a shared block and reducing a conversation to one checkpoint (its
  prompt anchor, or its endpoint while a lane the request does not take still holds it), down to evicting all but the
  source; the planner picks the cheapest to prefill again, aged by how long nobody returned to it. A request with a
  one-token output limit is catalogued as disposable and goes before the conversations.
- A cancelled request is catalogued with what it had run. A failed call clears the cache: every page and image returns.
- [`test_context_cache.cpp`](../../tests/models/glimmer/test_context_cache.cpp) runs the Program and the resource
  manager over a model of the execution on the CPU, with one lane and with several; `test_prefix_reuse.cpp` compares
  resumed and cold answers on the GPUs.

### Shared leading blocks

The leading block of a chat prompt is its system block: identity, tools, effort and the system message
(`PromptLayout::leading_frontier`). Conversations that start with the same one read it once.

- The prefill of a prompt whose leading block has at least 1,024 tokens (`kSharedPrefixTokens`) ends a chunk at the
  block's end, whether anybody shares it or not and also with prefix reuse off for the request. A request that starts
  from the block therefore reads the rest in the chunks it would have from the root, and computes the same bits.
- At that point the Program offers the state to the common resource manager (`PrefillProgress::capture`), which takes
  it as one shared prefix, skips it, or first makes room for it (`begin_capture_pressure_planning`). A block nobody has
  asked for before only takes a free place and a free image; the second conversation that brings it may also take those
  of what is worth less. The offer needs the Engine's automatic sharing or a client's mark that ends in the block; a
  mark counts as the Engine's own evidence, without the credit that would keep an idle block from a running answer.
- The block's full pages stay where they are and have several users: the lane that read them, the block and every
  sequence that starts from it ([`program/page_pool.h`](../../src/models/glimmer/program/page_pool.h) counts them). A
  page returns to the pool with its last user. Nobody writes a page that has two: the execution refuses the call, for a
  round of several rows each row's K + 1 positions. The K/V of a last page that the block fills only in part is in the
  block's state image, and is copied into a page of the sequence's own.
- A block takes one image, and there are at most as many blocks as images beyond `--max-concurrency` (and
  `--max-shared-prefixes`), so every running request has its prompt anchor's. With no image to spare nothing is shared
  and no chunk ends early.
- An evicted block frees its image, and its pages once no conversation uses them. A conversation evicted while its
  block stays costs what follows the block.
- Requests with the same new block that arrive together: the Engine admits none while another reads its prompt, so the
  second waits for that. It starts from the block if the first found a free image to keep it in; otherwise it reads the
  block again and keeps it, and the third starts from there.
- The block's image has the drafter's context of the lane that read it: a conversation that starts from the block drafts
  from its first step on, in any lane and beside any other request.

### Speculative decoding

[`program/speculative/round.cpp`](../../src/models/glimmer/program/speculative/round.cpp) and
[`draft/dflash2.cpp`](../../src/models/glimmer/draft/dflash2.cpp), over the
[DFlash2 core](block-specs.md#5-the-block-drafters) shared with Inkling 2:

- The forward writes the five target states of every committed column into the lane's pending features (of a prompt's
  only the 2,048 before the leading block's end and before the prompt's, all that a round or an image there reads); the drafter
  consumes them at the start of the lane's next round: `c = rmsnorm(fc · features, context_norm)` per position, and each drafter layer
  stores the K/V of `c` (with its key norm and RoPE) in its context ring.
- A round of K drafts runs the drafter on the 16-column block, takes the 16 best raw logits per draft of each rank's
  rows of the target's head, merges the two ranks' (`allreduce_sum_f32`, `vocab_top16_merge`) and runs the candidate
  selector; the target then verifies K + 1 columns in one forward, from one captured graph per number of rows.
- The 16 best come through a screen of the head (`glimmer_head_screen_top16`): one bit per weight, 87 MB per rank at
  `--tp 2`, built at load. It gives every row an approximate logit, and the head, 379 MB per rank, only the logits of
  the rows that can lead: those above a cut that at least 128 of a rank's 101,120 reach for every draft. A row of the 16
  best can be missed: that costs a draft, never a token of the text, which the verification writes from the whole head.
- The startup takes the screen when it fits beside the KV pool and the state images with 192 MiB left free per rank
  (`resolve_context_memory`, [`lanes/state_images.h`](../../src/models/lanes/state_images.h)); it takes nothing away
  from an explicit pool or from the images. Without it the drafter reads the whole head (`glimmer_head` RawBf16,
  `vocab_top16_slots`). The startup's line on the drafter says which of the two serves.
- A greedy row keeps the drafts up to the first one that differs from the target's argmax
  (`speculative_accept_greedy_drafts`). A sampled row draws each verified column on the host from its FP32 logits and
  keeps the drafts while they equal the draws; only that many columns then stay pending for the drafter. At `--tp 2`
  the verified columns' logits stay on the rank that computed them: the ranks exchange the best row each found
  (`glimmer_argmax_pack`, `glimmer_argmax_select`), and the host sampler takes the candidates of both
  ([`lanes/logit_columns.h`](../../src/models/lanes/logit_columns.h)).
- For a sampled row the drafter draws too: at each position the selector takes the largest of
  `score / T + noise`, over its 16 candidates, with the noise the host sampler adds to those tokens there
  (`CandidateDraw::SharedGumbel`). Two distributions drawn with the same noise agree more often than the drafter's most
  likely token and the draw do. The scores are the raw ones (no multiplier, no softcap), the scale on which the drafter's
  softmax at temperature 1 predicts the target. The device computes the noise's logarithms with its own FP32 library:
  within `kGumbelTolerance` of the host's, a difference that can cost a draft and never changes the text, which only the
  host draws. `NINFER_GLIMMER_DRAFT_DRAW` and `NINFER_GLIMMER_DRAFT_TEMPERATURE`
  ([diagnostics](../capy-flash/diagnostics.md#6-validation-controlled-execution)) switch the draw for comparisons.
- Each verified column computes the bits of a decode step (the two-rank shapes, the attention Ops and the head keep
  one arithmetic per column up to 16 columns), so the text, greedy or sampled with a seed, is the same with and without
  the drafter and however the tokens are divided into rounds.
- On the global layers `glimmer_global_attention` reads each tile of 64 keys once for four adjacent columns of a row
  (`shared_split_kernel`), with the chunks, the order of sums and so the bits of the one-column kernel; one column
  keeps that kernel. On K8V4 pages up to eight columns share every batch of 128 decoded keys
  ([`attention_k8v4/attention.cu`](../../src/ops/glimmer/attention_k8v4/attention.cu)); a query's bits do not depend on
  the columns beside it there either.
- [`program/drafter_context.h`](../../src/models/glimmer/program/drafter_context.h) knows which positions of its
  sequence every lane's drafter context and every state image hold: a row is drafted only when they end at its frontier
  and cover the drafter's window of 2,048 positions or start at the root. A conversation resumed without its context
  decodes without drafts until its lane was fed a whole window again: by prompts and rounds, and by ordinary steps too
  with `--spec auto` or several lanes.

#### Several rows

The rows of a decode step take one round together, within 16 columns in all
([`speculative/shape.h`](../../src/models/glimmer/program/speculative/shape.h)): above 16 the feed-forward parents would
quantize their activations and the text would no longer be the one of ordinary steps.

| Rows | Drafts per row, at most K | Columns at K = 7 |
|---|---|---|
| 1 | 15 | 8 |
| 2 | 7 | 16 |
| 3 | 4 | 15 |
| 4 | 3 | 16 |
| 5 and more | ordinary steps | |

- One forward proposes for all rows (each reads its own lane's context), one verifies them. Every row accepts its own
  count.
- Every sampled row's drafts are drawn at its own temperature with the noise of its own seed.
- Every row has its own extent, the drafts a round may accept of it: none when its lane's context does not cover its
  frontier, fewer at the end of its output limit. A row without drafts takes its ordinary token from the round. A row
  whose context would end within the round's columns takes an ordinary step beside it; a row with forced tokens runs
  them alone first.
- With several lanes the ordinary steps and the prompt chunks feed every lane's context, also with `--spec dflash2`: a
  lane that decoded with four others must find its context complete when fewer remain.

### Choosing the step: `--spec auto`

A round verifies K + 1 columns over the whole K/V of the 13 global layers, read once for every four columns, so its
cost grows with the context a little faster than an ordinary step's: drafting pays unless the text gets few drafts
accepted. With `--spec auto --draft-tokens K` (the profile's K = 7) the Program chooses, for every
decode step, a round or an ordinary step
([`DrafterChoice`](../../src/models/glimmer/program/drafter_choice.h)), as Inkling 2 does with its two drafters
([Inkling 2 model](inkling2-model.md#both-drafters---spec-auto)):

- The lane keeps a mean of the drafts its rounds accepted: it starts from `kPriorMean` worth `kPriorRounds` rounds,
  and each round moves it by the running mean's weight until that falls to `kWeight`. A probe round (below)
  restarts the running mean from the mean held as `kProbeRounds` rounds: a probe that happens to accept many drafts
  brings the rounds back only until the next few rounds pull the mean down, a real change of the text keeps them.
- At the anchor's position a round yields 1 + mean tokens in a round's time and an ordinary step one token in a step's.
  The lane takes a round while the round's tokens per millisecond are at least (1 - `kMargin`) times a step's;
  otherwise ordinary steps, and a probe round once the ordinary steps since the last round have taken enough time that
  the probe's expected loss, round - (1 + mean) step, is at most `kProbeShare` of it. A request whose context makes
  rounds too dear for its expected acceptance starts with ordinary steps.
- The costs ([`StepCosts`](../../src/models/glimmer/program/drafter_costs.h)) are a table by context (the shape)
  times one scale per kind and table knot, one set of scales for each number of rows of a round. At startup (CUDA
  Graphs), for each of these numbers, the execution times five fed ordinary steps and five rounds at every context of
  the table that the capacity and the pool hold and at the last position where a round fits (the median of each
  block's last three), which sets each knot's scale: another board or faster kernels enter
  the choice by themselves; the server's line `tensor parallel | DFlash2 drafter: …` prints these timings. Then every
  round (except one right after ordinary steps, which may catch up first) and every ordinary step without forced
  tokens moves the scale of the knot nearest in log context (weight 0.05, measurements beyond three times the estimate clamped). A
  knot not timed takes the nearest timed knot's scale.
- Ordinary steps feed the drafter, so that a round can follow them: the step's graph copies each row's five states
  into a staging column and scatters it into its lane's pending features at the column in the step's words, a few
  microseconds a step. The next round
  materializes up to K + 1 pending columns inside its graph and more eagerly before it (`catch_up`), as does a step
  that finds the pending features full (the prefill chunk's width, or 64 columns with several lanes). With one lane `--spec dflash2` does not feed them.
- K stays the one given, unless `--adaptive-draft` is on (next section).
- The constants and the table live in [`drafter_tuning.h`](../../src/models/glimmer/program/drafter_tuning.h), with
  what they were measured on in `drafter_tuning.json` beside it. Retune them after a change of the drafter, of K or of
  the chat template (they depend on how many drafts real text gets accepted); a change of the kernels' speed only moves
  the costs, which the engine measures.
- Rows that step together take one choice: a round yields the sum over the rows of 1 + min(mean, extent) tokens, an
  ordinary step one token per row, at the costs of that many rows and the rows' mean position; a probe waits until the
  ordinary steps of every row cover its expected loss. A row that accepted every draft of a round narrower than K does
  not lower its mean.

What a round (K = 7) and a step cost on two RTX 5070 Ti at tp 2 (perf-max clocks, the startup timing), and the
accepted drafts per round from which a round pays; the last column is the round of v0.19.0, whose verification read
the global K/V once per column:

| Context | Round | Ordinary step | Round / step | A round pays from | Round, v0.19.0 |
|---|---|---|---|---|---|
| 4k | 13.9 ms | 10.5 ms | 1.32 | 0.32 drafts | 15.6 ms (at 2k) |
| 16k | 14.2 ms | 10.6 ms | 1.34 | 0.34 drafts | 16.2 ms |
| 65k | 14.8 ms | 11.0 ms | 1.34 | 0.34 drafts | 18.0 ms |
| 262k | 17.1 ms | 12.6 ms | 1.35 | 0.35 drafts | 31.9 ms |
| 524k | 20.2 ms | 14.8 ms | 1.36 | 0.36 drafts | 49.2 ms |
| 786k | 23.1 ms | 16.9 ms | 1.37 | 0.37 drafts | 66.1 ms |

Each 100k tokens of context add about 0.8 ms to the step and 1.2 ms to the round (6.7 ms with one read per column).
Texts accept 1.8 to 4.0 drafts per round at K = 7 (prose, code, reasoning, tool calls), so rounds pay for all of them at
every context; `--spec auto` still turns to ordinary steps on a text that accepts fewer than about 0.4. Decode with
the launcher's flags (`--spec auto`; five questions about one text of C++ code, 256 tokens each, from the context
cache, three at T 0 and two at T 1; two sessions each), in tokens per second, the same texts on both:

| Context | One read per column | One read for four |
|---|---|---|
| 0.2k | 211.5 | 208.9 |
| 64k | 165.9 | 179.4 |
| 127k | 150.8 | 192.3 |

At 0.2k the difference is within what one build varies between launches (209 to 214).

The choice itself was checked with one read per column (one request at a time, 256 tokens, T 0): the greedy text is
the same with `--spec off`, `dflash2` and `auto` on every request, and `auto` was within 0.3 % of `dflash2` where
rounds pay (253.9 and 254.6 tokens per second at 0.2k, against 94.6 without drafts). Its worst case was prose at 523k
(1.9 drafts a round, just below what paid there then): 0.976 times `--spec off`, which the probes cost.

### Choosing the width: `--adaptive-draft N`

A round of one request can verify fewer or more drafts than K. At `--tp 2` a column has the same bits in every round of
at most 16 columns, so the width moves the time of a round and never the text, at T 0 and when sampling; at `--tp 1` a
near tie can resolve otherwise. With
`--draft-tokens K --adaptive-draft N` (K = 7 and N = 15) such a round runs in two halves with a graph each:

1. `DraftRound` materializes the pending features and proposes a block of K tokens, or of N while the lane's rounds
   accept many (`DrafterChoice::deep`: a mean of the accepted drafts that follows the text within a few rounds is at
   least `kDeepMean`). A block of 15 costs about 0.4 ms more than one of 7 and gives the same first 7 drafts on average,
   so it pays only where a text runs beyond them. The candidate selector also returns how sure the drafter was of each
   draft: ln of its probability and the entropy of the 16 candidates, from the softmax at the request's temperature (at
   1 for a greedy one).
2. The host turns them into the chance that each draft is the text's token when the ones before it are
   ([`width.h`](../../src/models/glimmer/program/speculative/width.h)): a logistic function of ln of the product of the
   drafts' probabilities up to it, of ln of its entropy and of ln of 1 + the lane's mean of accepted drafts, with one set
   of constants for sampled and greedy requests. It takes the count k, one of `kVerifyDrafts` (3, 5, 7, 11, 15), with the
   largest value `token_ms` × (sum of the products of the chances) - `column_ms` × k: `token_ms` is the lane's present
   time per token (`DrafterChoice::price`), `column_ms` the table's price of one more column at the context
   (`StepCosts::column_ms`).
3. A `VerifyRound` of that width (`Drafts::Given`) verifies them.

Rounds of several requests keep K. The costs learn only from rounds that verify all K drafts of a block of K, whose
time the table holds. The chances are fitted on the drafts that the drafter proposes at every position of recorded
texts, and a policy is judged by replaying it over those positions with measured round times: the text is fixed, so the
replay is exact. A form is judged on texts it was not fitted on: there are two sets (agentic turns and prose; other
agentic turns, code, Italian and English prose, each at T 1 and T 0), each the test of the constants fitted on the other
(`drafter_tuning.json`, `keep`).

Decode with `--spec auto --draft-tokens 7`, without and with `--adaptive-draft 15`, on two RTX 5070 Ti (tp 2, perf-max
clocks, one request at a time, three launches each, median and range in tokens per second), the same texts on both:

| Texts | K = 7 | `--adaptive-draft 15` | |
|---|---|---|---|
| agentic turns up to 64k, T 1 | 263.2 (263.1-263.7) | 281.6 (281.4-281.6) | +7.0 % |
| agentic turns up to 64k, T 0 | 277.3 (277.1-277.5) | 298.2 (298.1-298.2) | +7.6 % |
| agentic turns at 65k to 90k, T 1 | 177.4 (177.4-177.5) | 184.0 (184.0-184.0) | +3.7 % |
| agentic turns at 65k to 90k, T 0 | 199.9 (199.8-200.0) | 206.4 (206.3-206.4) | +3.2 % |
| prose, T 0 | 179.5 (179.5-180.0) | 182.4 (182.4-182.7) | +1.6 % |
| prose, T 1 | 164.7 (164.4-164.9) | 166.4 (165.9-166.6) | +1.0 % |
| code, T 0 | 284.6 (284.2-285.2) | 291.9 (291.5-292.0) | +2.6 % |
| code, T 1 | 257.5 (257.3-258.0) | 265.9 (265.9-266.1) | +3.3 % |
| JSON, T 0 | 232.2 (232.2-232.5) | 234.0 (233.8-234.2) | +0.7 % |
| JSON, T 1 | 162.6 (162.6-162.9) | 167.7 (167.7-168.0) | +3.1 % |

The graphs of the two halves take 12 to 14 MiB per GPU in all. These rates were measured with the candidates taken from
the whole head, with chances fitted on how far each draft led its best rival, and with other tiles in the linears at 16
columns (16 rows, two stages), whose verification of 15 drafts takes 1.3 ms more than the present ones
([`nvfp4_column_stable.cuh`](../../src/ops/linear/nvfp4/nvfp4_column_stable.cuh)).

## Program and Engine integration

- [`instance.cpp`](../../src/models/glimmer/instance.cpp) validates the options and the artifact and loads the model;
  `lanes::construct_model` ([`lanes/instance.h`](../../src/models/lanes/instance.h)), common to the lane families, runs
  those steps, plans the sequence, resolves the KV capacity against the free memory of the two ranks (the smaller one)
  and creates the Program. The startup line `capacity | KV N tokens … | runtime … | free … | prefill chunk C` reports the
  result.
- The context cache keeps finished conversations on the device ([Context cache](#context-cache)). It has no Host or
  disk tier.
- The family's row in [`families.cpp`](../../src/models/families.cpp) gives the Engine `is_glimmer` and `start_engine`
  ([Engine architecture §3.6](engine-architecture.md#36-model-families)).

## Frontend

[`frontend/`](../../src/models/glimmer/frontend):

- Tokenizer ([`text/o200k_tokenizer.h`](../../src/text/o200k_tokenizer.h)): the checkpoint's byte-level BPE
  (`tokenizer.json`), with the o200k pre-tokenizer split and the 2,048 special tokens (ids 200,000 + index). The
  template writes `<|begin_of_text|>`, so prompts are encoded without adding it again.
- Template: the checkpoint's `chat_template.jinja`, rendered by the server's Jinja engine; `--chat-template FILE`
  replaces it. Template arguments: `reasoning_effort`, `cutoff_date`, `current_date`, `deferred_render_mode`,
  `response_format`; tools with `defer_loading` and namespaces pass through. A generation prompt ends with
  `<|start|>assistant`: the model writes the recipient (`to=…`) itself.
- Output ([`frontend/output_parser.h`](../../src/models/glimmer/frontend/output_parser.h)): the parser segments the
  output into messages as vLLM's `MuseGlimmerToolParser` does and selects them by recipient: `to=self` is reasoning,
  `to=user` (or a header without a recipient) content, any other recipient (a tool, `commentary`) the tool channel,
  never shown, where every complete `<atem:invoke name="…">…</atem:invoke>` is one call, its parameters decoded as
  JSON where possible and kept as strings otherwise. An `<atem:invoke>` inside reasoning or content is not a call. One
  call per message; parallel calls are consecutive messages.
- Stops: `<|end_of_text|>` (200,001) and `<|eot|>` (200,008); `<|eom|>` (200,007) ends a message and generation goes
  on.
- Reasoning effort ([`chat_format.h`](../../src/models/glimmer/chat_format.h)): `low`, `medium`, `high`, `xhigh`
  (the template's default); `none`, `minimal` and `off` map to `low`, `max` to `xhigh`, `enable_thinking=false`
  selects `low`; a number is rejected.
- Sampling defaults: the checkpoint's `generation_config.json`, temperature 1.0, top_p 0.95, top_k 64, in both
  thinking modes; 64 is the family's top_k cap.
- **Images** ([`processor.h`](../../src/models/glimmer/frontend/processor.h), with `--vision`): in user and tool
  messages. Transparency is composited onto white; `fitted_tokens` picks the grid of 28-pixel merged tokens nearest the
  image's aspect ratio, within `--max-vision-tokens` (the reference's `smart_resize`, whose ties follow the iteration
  order of a Python set, reproduced); the image is resized to exactly that grid with Pillow's Lanczos filter on 8-bit
  values, width first; each level v becomes the BF16 of the FP32 `(v − 127.5) / 127.5`. There is no lower limit: a small
  image takes few tokens, 4 for 56 × 56 pixels. The template renders one `<|patch|>` per image, expanded after
  tokenization to `<|image_start|>`, the image's merged tokens and `<|image_end|>`; client text never produces the
  placeholder. The preparation is the common one (`models/vision/media_preparation.h`: media cache,
  `--max-prompt-vision-tokens`, `--media-live-mib` at 9,408 bytes per merged token). Video is refused. Without
  `--vision` the server drops media parts and says so in the log.

### Structured output

The contract with the client is the common one ([Structured output](../serving/structured-output.md)); the common code
is [`models/output_constraint.h`](../../src/models/output_constraint.h). What is Glimmer's:

- The turn is a `text::TurnFrame` ([`text/grammar.h`](../../src/text/grammar.h)): messages
  `<|start|>assistant to=self<|message|>…<|eom|>`, any number, then `<|start|>assistant to=user<|message|>`, the
  constrained content and the stop token. The prompt has already written `<|start|>assistant`. After a token prompt the
  frame is empty: the content alone.
- The control tokens are in the grammar's vocabulary under a private spelling of two bytes that no UTF-8 text contains
  (`text::control_spelling`), so an answer or a reasoning text that spells `<|eom|>` with ordinary tokens stays text.
- For the same reason a constrained session reads its messages token by token (`ConstrainedTurn` in
  [`turn.h`](../../src/models/glimmer/frontend/turn.h)) and not with the output parser, which
  works on text.
- `<|eom|>` is also legal between messages and inside a header: a thinking budget may end there, and its forced close must
  be in the language.
- The masks come after the forward (`runtime::RowConstraint`, [`row_constraint.h`](../../src/runtime/contract/row_constraint.h)),
  when the drafts are known, one per position. Tokens the GPU chose stay when the masks admit them; otherwise the row's
  logits come to the Host and the choice is made there among the admitted tokens. Drafting goes on as without a
  constraint: a draft the mask forbids is rejected. A row without an admitted token fails alone.

## Numerics and validation

### Rounding points

- Embedding: the NVFP4 row decoded in FP32 with its global scale, normalized, one rounding to BF16.
- qk-norm: in FP32, one rounding to BF16 after the 3.87; RoPE in FP32 from an `inv_freq` table computed on the host
  (`fl32(1 / fl32(θ^(2i/128)))`), one rounding.
- Attention: FP32 logits and softmax, BF16 output; the gate with `sigmoid_mul`'s arithmetic. On K8V4 pages the scores
  and the sums within 128 consecutive keys are FP16, FP32 beyond.
- Image tower: every projection's bias in its FP32 accumulator, one rounding; the attention as the text's, FP32 inside.
- Output head: FP32 accumulation, the multiplier and the softcap in FP32 in the epilogue (never folded into the
  divisor), FP32 logits.

### Declared deviations from the reference

| capy-flash | vLLM | Direction |
|---|---|---|
| Feed-forward projections A16 when decoding and verifying (C ≤ 16), A4 with the static scale above | A4 with the static scale everywhere | more precise in decode |
| qk-norm output not rounded before the 3.87 | eager vLLM rounds the norm's output to BF16, then the product | one rounding fewer |
| RoPE cos and sin in FP32 | BF16 | more precise |
| Logits FP32 through the multiplier and the softcap | logits rounded to BF16 first | more precise |
| Token embedding decoded and normalized with one rounding | dequantized to BF16, then normalized | one rounding fewer |
| Image tower in BF16 from the BF16 checkpoint | the NVFP4 release's own tower, quantized | more precise |
| Images resized with Pillow's Lanczos, the original model's resampler | Transformers' processor takes torchvision's, 1 or 2 levels away in 0.02 to 1.5 % of the pixels | the original's |

### Measured against the reference

Teacher-forced logits of the released artifact at `--tp 2` (`ninfer_glimmer_tf_driver --mode score`) against the CPU
reference of `tools/ref_gl/` on the same ids: the BF16 checkpoint with FP32 activations (ideal), and the NVFP4
checkpoint with vLLM's serving arithmetic (floor; floor-a16 without the feed-forward activation quantization). Blocks of 16
columns take the decode's precision (A16), one block wider than 16 the prompt chunks' (A4).

| Text | Engine precision | Perplexity: engine / floor at that precision / ideal | Mean KL from ideal: engine / floor |
|---|---|---|---|
| BOS and 511 tokens of a model README, no template | A16 | 4.057 / 4.059 (floor-a16) / 4.091 | 0.031 / 0.032 |
| the same | A4 | 4.117 / 4.050 / 4.091 | 0.052 / 0.054 |
| a chat prompt of about 8k tokens of natural text, blocks of 2,048 | A4 | 9.748 / 9.814 / 8.534 | 0.224 / 0.226 |

The engine's perplexity over the floor's at the same precision has a 95 % interval (bootstrap in blocks of 16) of
0.997-1.003 (A16) and 1.000-1.034 (A4) on the first text and 0.922-1.068 on the second.

The image tower (`tools/ref_gl/vision_ref.py`): the relative L2 distance of the merged embeddings from the reference
tower in FP32, on 12 images from 56 × 56 pixels to 4,056 merged tokens, most of them not square. The engine is at 0.77
to 1.08 times the distance of the reference in BF16, 0.945 on average. In absolute terms both are 0.06 to 0.28 from
FP32: about 0.01 up to block 24, then up to 0.3 by block 36 (0.76 on one image) in both.

| Image | Merged tokens | Encode, one RTX 5070 Ti | First token |
|---|---:|---:|---:|
| none (text of the same question) | 0 | | 65 ms |
| 56 × 56 px | 4 | 143 ms | 207 ms |
| a chart | 486 | 242 ms | 388 ms |
| a diagram | 1,833 | 694 ms | 844 ms |
| a page of text | 2,728 | 1,049 ms | 1,222 ms |
| the largest | 4,056 | 1,614 ms | 1,874 ms |

First token: through the server with the profile and `--vision --vision-device 1`, median of 7, no cached prefix. With
`--vision` and no image the greedy text (6 prompts, 1,651 tokens) and the decode speed are those without it.

### Validating a change

- CPU tests: `ninfer_glimmer_config_test`, `ninfer_glimmer_shard_map_test`, `ninfer_glimmer_kv_state_test`,
  `ninfer_glimmer_rotary_test`, `ninfer_glimmer_dflash2_config_test`, `ninfer_glimmer_dflash2_shard_test`,
  `ninfer_glimmer_effort_test`, `ninfer_glimmer_lora_test`; with `NINFER_TEST_GLIMMER_TOKENIZER_DIR` (a checkpoint directory with its tokenizer,
  generation config and template) `ninfer_glimmer_frontend_test` and `ninfer_glimmer_frontend_contract_test`, against
  `tests/models/glimmer/frontend_fixture.json` (Hugging Face tokenizer and template, vLLM's parser; written by
  `tools/ref_gl/frontend_fixtures.py`). For images: `ninfer_glimmer_vision_processor_test` (grids of 20,000 sizes and
  the patch rows bit for bit) and the prompt ids in `ninfer_glimmer_frontend_contract_test`, against
  `vision_fixture.json` (`tools/ref_gl/vision_fixture.py`), and `ninfer_glimmer_vision_layout_test`, the tower's order
  and tables against `vision_layout_fixture.json` (`tools/ref_gl/vision_layout_fixture.py`).
- Op tests: `ninfer_glimmer_attention_test`, `ninfer_glimmer_attention_k8v4_test`, `ninfer_glimmer_head_test` and the
  NVFP4 linear shapes, against FP64 oracles (`tests/ops/`). The `..._k8v4_...` model tests run the decode graph and
  prefix reuse on K8V4 pages.
- GPU tests on artifacts (CMake cache paths; without them they skip): `NINFER_TEST_GLIMMER_SYNTH_ARTIFACT`, a synthetic
  8-layer checkpoint with the real widths and vocabulary converted with the same recipe, with
  `NINFER_TEST_GLIMMER_SYNTH_IDS` for the forward tests (tp 2 against tp 1, prefill blocks of 1, 7 and 16 and four
  lanes against single-lane decode bit for bit, the calls of a prompt beside other lanes against those of the lone
  prompt bit for bit, the decode graph against eager); `NINFER_TEST_GLIMMER_ARTIFACT`, the released model, for loading,
  the decode graph, prefix reuse and the speculative rounds
  (`ninfer_glimmer_spec_round_tp2_test`: the same tokens with and without the drafter at K = 1, 3, 7 and 15; with
  `--rows 2,3,4` those of rounds of several rows against each prompt alone without drafts). With
  `--spec auto`: `ninfer_glimmer_drafter_choice_test` (CPU: the costs and the choice on constructed sequences; with
  `ninfer_glimmer_round_width_test` for `--adaptive-draft`, whose rounds `ninfer_glimmer_spec_round_adaptive_tp2{,_real}_test`
  check against the text without drafts) and
  `ninfer_glimmer_auto_decode_graph_tp2{,_real}_test` (rounds and fed ordinary steps from the graphs against eager,
  the same state bytes and tokens after every call).
- Images on the GPU, with artifacts that carry the tower: `NINFER_TEST_GLIMMER_SYNTH_VISION_ARTIFACT` for
  `ninfer_glimmer_loading_vision_tp2_test` (the page-locked tower byte for byte) and `ninfer_glimmer_engine_vision_test`
  (determinism, chunks cut by images, four lanes against each alone, prefix reuse around images, a request cancelled
  inside one), `NINFER_TEST_GLIMMER_VISION_ARTIFACT`, the released model, for `ninfer_glimmer_engine_vision_real_test`
  (conversations that share their system message with other images, with the drafter). A change of the tower is measured
  with `ninfer_glimmer_vision_driver`, which writes its stages, and `tools/ref_gl/vision_ref.py compare`.
- Transport exactness at `--tp 2`: `ninfer_glimmer_program_transport_tp2_test`,
  `ninfer_glimmer_program_transport_dflash2_tp2_test`, `ninfer_glimmer_program_transport_vision_tp2_test` and
  `ninfer_glimmer_program_transport_vision_real_test` (`program_transport_driver.cpp`,
  `program_transport_compare.cpp`) apply the peer policy before loading, construct the production
  `ProgramExecution`, assert the selected prefill-overlap status, and compare fresh-process dumps of the generated
  tokens and three observation checkpoints (immediately after prefill, after the first continuation step or
  verification round, and at the end) across the 2,048 sliced and 512 whole call widths and the direct and
  configured-off arms. The checkpoints carry metadata for both ranks' KV byte counts, nonempty capped FP32 logits,
  and the drafter's materialized/pending frontiers; the DFlash2 matrix checks materialized context at prompt
  completion and pending features after the first round. The vision matrix places a synthetic image across the
  1,024-column slice boundary of a 2,048-token call and requires that verified geometry on the wide arms. The public
  Engine comparison (`engine_transport_driver.cpp`, `engine_transport_compare.cpp`) runs with CUDA Graphs enabled,
  asserts the selected eager/prefill routes and captured mailbox, and compares generated tokens, accepted drafts,
  finish reason and prefix counts at chunk widths 4,096 and 2,048, an exact-width unsliced 512-token control, DFlash2
  (requiring verification rounds), a narrow image-chunk transport case, and vision prompts whose image rows are
  verified to cross a slice boundary inside a sliced call. The graph and speculation guards
  `ninfer_glimmer_decode_graph_tp2_p2p_test` and `ninfer_glimmer_spec_round_tp2_p2p_test` (and their `..._host` counterparts)
  apply the direct and configured-off policies before loading and assert the selected direct/host prefill transport
  and captured mailbox. Direct arms skip (77) when the pair cannot establish peer access, and vision tests skip (77)
  when the artifact lacks the vision component. `ninfer_peer_lanes_startup_test` covers `PeerLanes` destroying
  partially created streams/events and propagating the CUDA error.
- A change of the forward is checked against a CPU reference written from vLLM's modeling (teacher-forced logits on
  short and 8k-token prompts, compared with `ninfer_glimmer_tf_driver --mode score` and `tools/ref_q4/tf_compare.py`),
  and a change of the frontend through the server on the OpenAI and Anthropic endpoints, streaming and not.
- A change of the LoRA path: `ninfer_linear_bf16_a16_test` holds the factors' shapes against FP64; with the synthetic
  adapter (`tools/ref_gl/synthetic.py --kind gls-8l-lora`, `NINFER_TEST_GLIMMER_SYNTH_LORA`) the
  `ninfer_glimmer_forward_lora_*` tests repeat the forward's checks (tp 2 against tp 1, then bit for bit across widths,
  slices and graphs) and check that each operand's adapter reaches the logits on every route, and
  `ref_dump.py --lora PEFT_DIR` against `ninfer_glimmer_tf_driver --mode score --lora FILE` compares every layer and
  the logits with a reference that reads the PEFT files itself (`tools/ref_gl/gate_a.py`).
- No change of this family may change the kernels or files of another family.

## Where things are

| What | Where |
|---|---|
| Config and component recognition | `src/models/glimmer/config.{h,cpp}`, `draft/config.{h,cpp}` |
| Logical names, bindings, sharding, loading | `src/models/glimmer/weights.h`, `load/` |
| LoRA adapter: file checks, scaling, sharding | `src/models/glimmer/load/lora.{h,cpp}` over the shared `src/models/lora/`; converter `tools/convert/glimmer_lora.py` over `tools/convert/lora_core.py` |
| Per-rank state | `src/models/glimmer/state/` |
| Forward | `src/models/glimmer/execution/` |
| Program, lanes, rounds | `src/models/glimmer/program/` |
| Drafter | `src/models/glimmer/draft/`; common: `src/models/drafters/` |
| Frontend (tokenizer, template, parser, image processor) | `src/models/glimmer/frontend/` |
| Image tower | `src/models/glimmer/vision_config.h`, `vision_layout.{h,cpp}`, `load/vision.cpp`, `execution/vision.{h,cpp}`; common: `src/models/vision/` |
| Instance and Engine start; chat format and efforts | `src/models/glimmer/instance.{h,cpp}`, `chat_format.h` |
| Ops | `include/ninfer/ops/glimmer_{attention,head,head_screen,draft}.h`, `src/ops/glimmer/` |
| Conversion | `tools/convert/glimmer.py`, recipe `muse_glimmer_nvfp4` in `tools/convert/official_recipes.py`, `tools/ref_gl/check_conversion.py`; the tower: `tools/convert/glimmer_vision.py`, `tools/capy_flash/glimmer_vision.py` |
| Serving profile and launcher | `--profile muse-glimmer` (`src/serve/serve_profiles.cpp`), `tools/release/serve-muse-glimmer.sh` |
| Tests | `tests/models/glimmer/`, `tests/ops/test_glimmer_*.cpp` |
