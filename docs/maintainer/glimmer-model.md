# Muse Glimmer model reference

This reference defines the mathematics of `MuseGlimmerForCausalLM` (`glimmer`), the text model of Meta's
Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`), and how the family `src/models/glimmer/`
implements it. The family reuses the Engine cores, the Ops and the artifact layer; its own Ops are declared in
`include/ninfer/ops/glimmer_attention.h`, `glimmer_head.h` and `glimmer_draft.h`. Its DFlash2 drafter follows
Inkling 2's ([Inkling 2 model](inkling2-model.md)) with a 16-column block and five target states, and its frontend
renders the checkpoint's own Jinja template.

[Engine architecture](engine-architecture.md) defines ownership and execution;
[artifact container](artifact-container.md) the stored objects and bindings;
[two-GPU tensor parallelism](tensor-parallel.md) the transports and two-device graphs;
[token embedding in host memory](embedding-host.md) the HostMapped placement;
[DFlash2](dflash.md) the drafter's conditioning and proposals; [Op development](op-development.md) the Op contracts
and their qualification.

The upstream authority is vLLM's implementation of the checkpoint (`vllm/model_executor/models/muse_glimmer.py`
for the text model, `qwen3_dflash2.py` and `qwen3_dflash.py` for the drafter, `vllm/tool_parsers/muse_tool_parser.py`
for the output format, `quantization/modelopt.py` for the NVFP4 semantics), with the checkpoint's `config.json`,
`hf_quant_config.json`, `generation_config.json`, `tokenizer.json` and `chat_template.jinja`.

## Scope

| Supported | Not supported |
|---|---|
| Text generation and CausalScoring through the public Engine (`ninfer-serve`, `ninfer`, `ninfer-perplexity`) | Images and video (the checkpoint's vision tower is not converted) |
| `--tp 2` on compute capability 12.0 for the released model; `--tp 1` for artifacts that fit one board (the synthetic test artifact) | `--kv-dtype` other than `bf16` |
| `--max-concurrency 1` with the context cache; `2` to `16` with `--no-prefix-reuse` ([Several requests](#several-requests)) | More than 16 requests at a time; a Host or disk tier of the context cache |
| Speculative decoding with the artifact's DFlash2 drafter (component `dflash2`): `--spec dflash2 --draft-tokens 1..15`, or a round or an ordinary step chosen for every step, `--spec auto --draft-tokens 1..7` ([Choosing the step](#choosing-the-step---spec-auto)) | `--spec mtp`, `--lm-head-draft` |
| Greedy decoding and host sampling from the FP32 logits (temperature, top-k up to 64, top-p, min-p, presence and frequency penalties) | Structured output and grammars, `--mask-scripts`, loop contrast |
| Tool calls, reasoning effort, thinking budget, stop tokens and strings | `tool_choice` other than automatic (`required`, allowed names, `parallel=false`, strict constraints); the reasoning EOS guard |
| Decode from CUDA Graphs (`--no-cuda-graph`: eager); `--embedding-host` | |

The refusals live in `parse_config` ([`config.cpp`](../../src/models/glimmer/config.cpp)), `validate_options` and
`validate_artifact` ([`instance.cpp`](../../src/models/glimmer/instance.cpp)), the Engine's family branch
([`engine.cpp`](../../src/runtime/engine/engine.cpp): masked scripts and loop contrast) and the frontend
([`frontend.cpp`](../../src/models/glimmer/frontend/frontend.cpp): structured output, `tool_choice`). A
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

Each layer exchanges two BF16 partial sums of [6,656, C] between the ranks, after `attention/output` and after
`ffn/down`; every replicated value is bit-identical on the two ranks. The NVFP4 shapes of the two-rank placement are
registered in `ops::linear` (`src/ops/linear/nvfp4/`) and give every column the same bits for any call of up to 16
columns; the one-rank shapes run the untuned routes and do not.

## Per-sequence state

Each rank owns a `KvState` ([`state/kv_state.h`](../../src/models/glimmer/state/kv_state.h)) planned in one backing:

| State | Layout |
|---|---|
| Rings of the 39 sliding layers | per layer K and V BF16 [128, padded capacity, KV heads of the rank, lanes]; capacity 2,063 = window + 15 positions, position x in slot x mod 2,063 |
| Pages of the 13 global layers | per layer K and V BF16 page-major [128, 64, KV heads of the rank, pages]; a block table of pages per lane |
| Batch row | the lane of each row of a call |

- V is BF16 in both, as the checkpoint's KV (the core's BFloat16 KV profile keeps V in FP16); the family plans its
  own planes ([`state/ring_kv.h`](../../src/models/glimmer/state/ring_kv.h)).
- A verification from frontier L writes up to L + 15 and may commit only L + 1. With rings of window + 15 positions
  every slot a rejected position overwrites held a position no later query sees, so the rings need no rollback; the
  global pages are rewritten from the frontier.
- The global K/V costs 13 layers × 2 × 128 × 2 bytes = 6,656 bytes per token on each rank at `--tp 2`; the rings
  do not grow with the context.
- The pool holds one lane of `--max-context` positions, or with several lanes the pages of `--kv-capacity` tokens,
  given to a request at admission (prompt, output limit, a round's drafts and one position more); there
  `--kv-capacity auto` sizes it from the free memory after the weights.
- On two 16 GB boards with `--profile muse-glimmer` (the token embedding in host memory, the drafter loaded) the
  startup line reports 5.48 GiB of runtime and 1.89 GiB free per rank at the profile's 786,432 tokens;
  at the checkpoint's 1,048,576, 7.11 GiB of runtime and about 0.25 GiB free (the difference is the global pages,
  262,144 × 6,656 bytes).

## Execution

[`program/execution.cpp`](../../src/models/glimmer/program/execution.cpp) runs the forward
([`execution/forward/`](../../src/models/glimmer/execution/forward)) over the lanes:

| Step | Op | Output |
|---|---|---|
| embedding | `glimmer_embedding_nvfp4(ids, table, G, normalize, 1e-5)` | x BF16 [6,656, C] |
| 1 | `rmsnorm(x, input_norm, 1e-5, unit_offset)` | h |
| 2 | `linear(h, attention input parent, A16Only)` | rows q, k, v, gate |
| 3 | `glimmer_qk_prep(q, k, positions, inv_freq or none, 3.87, 1e-5)` | q, k BF16 |
| 4 | `glimmer_local_attention` (the layer's ring) or `glimmer_global_attention` (its pages), with the gate | a BF16 [2,048, C] |
| 5 | `linear_row_parallel(a, attention/output)` and the exchange | y |
| 6 | `rmsnorm(y, post_attention_norm, 1e-8, unit_offset)`, `residual_add` | x |
| 7-8 | `rmsnorm(x, pre_ffn_norm, 1e-5, unit_offset)`, `linear(h, ffn input parent, decode_policy(AllowA4))` | gate, up |
| 9-10 | `silu_mul`, `linear_row_parallel(u, ffn/down, AllowA4)` and the exchange | z |
| 11 | `rmsnorm(z, post_ffn_norm, 1e-8, unit_offset)`, `residual_add` | x, the block's output |
| head | `rmsnorm(x, final_norm, 1e-5)`, `glimmer_head` (CappedF32) per rank, rows gathered on rank 0 | FP32 logits [202,240, n] |

- The feed-forward parents run A4 only above 16 columns (prompt chunks); decode and verification stay A16.
- Prompt chunks (`--prefill-chunk`) run eagerly on one lane. A single-token decode replays one captured graph, and a
  decode step of B lanes runs as one forward of B rows with one captured graph per B.
- Steps 6 and 11 are one `glimmer_norm_residual_norm` each (the post norm, the add and the next norm).
- At `--tp 2` without P2P a prompt chunk of at least 768 tokens runs as its two halves (`prefill_overlap_split`: the
  first a multiple of 128, both at least 384), issued block by block (attention A, attention B, FFN A, FFN B, ...;
  [`execution/forward/overlap.h`](../../src/models/glimmer/execution/forward/overlap.h)): each block begins its
  exchange on its half's lane of the `HostExchange` (`allreduce_sum_begin`), the half's next block receives it
  (`allreduce_sum_receive`) and its residual step adds the two partials as the combine does, so one half's exchange
  overlaps the other half's compute with the bits of the chunk as one call.
- Rows past the vocabulary come out of the head as −inf. A greedy row takes the argmax of the FP32 logits on the GPU;
  a row with sampling or penalties copies its logits to the host sampler.

### Several requests

With `--max-concurrency` above 1 (and `--no-prefix-reuse`) the lanes share the pool of global pages; each lane owns
its rings and its block-table row, and a call writes only its rows' lanes. The context cache keeps one lane's
sequence, so `validate_options` refuses a `--max-concurrency` above 1 with it on: `Glimmer with --max-concurrency above
1 has no context cache: pass --no-prefix-reuse`.

### Speculative decoding

[`program/speculative/round.cpp`](../../src/models/glimmer/program/speculative/round.cpp) and
[`draft/dflash2.cpp`](../../src/models/glimmer/draft/dflash2.cpp):

- The forward writes the five target states of every committed column into pending features; the drafter consumes
  them at the start of the next round: `c = rmsnorm(fc · features, context_norm)` per position, and each drafter layer
  stores the K/V of `c` (with its key norm and RoPE) in its context ring.
- A round of K drafts runs the drafter on the 16-column block, takes the candidates from the target's head (raw,
  `glimmer_head` RawBf16), merges the two ranks' top 16 (`vocab_top16_slots`, `allreduce_sum_f32`,
  `vocab_top16_merge`) and runs the candidate selector; the target then verifies K + 1 columns in one forward, from
  one captured graph per K.
- A greedy row keeps the drafts up to the first one that differs from the target's argmax
  (`speculative_accept_greedy_drafts`). A sampled row draws each verified column on the host from its FP32 logits and
  keeps the drafts while they equal the draws; the verification is then recommitted to that count.
- Each verified column computes the bits of a decode step (the two-rank shapes, the attention Ops and the head keep
  one arithmetic per column up to 16 columns), so the greedy text is the same with and without the drafter.
- With several lanes the drafter follows one lane's sequence: the lane that started while it followed none, until
  that lane decodes as a row of a multi-row step.

### Choosing the step: `--spec auto`

A round verifies K + 1 columns over the whole K/V of the 13 global layers, so its cost grows with the context much
faster than an ordinary step's: drafting pays at short contexts and stops paying at long ones, sooner the fewer drafts
the text gets accepted. With `--spec auto --draft-tokens K` (the profile's K = 7) the Program chooses, for every
decode step of the lane the drafter follows, a round or an ordinary step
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
  times one scale per kind and table knot. At startup (one lane, CUDA Graphs) the execution times five fed ordinary
  steps and five rounds at every context of the table that the capacity holds and at the last position where a round
  fits (the median of each block's last three), which sets each knot's scale: another board or faster kernels enter
  the choice by themselves; the server's line `tensor parallel | DFlash2 drafter: …` prints these timings. Then every
  round (except one right after ordinary steps, which may catch up first) and every single-token ordinary step moves
  the scale of the knot nearest in log context (weight 0.05, measurements beyond three times the estimate clamped). A
  knot not timed takes the nearest timed knot's scale.
- Ordinary steps feed the drafter, so that a round can follow them: the decode step's graph copies the token's five
  states into a staging column and scatters it into the pending features at the pending count (the step words after
  the token, the position and the argmax: column, states copied, count), a few microseconds a step. The next round
  materializes up to K + 1 pending columns inside its graph and more eagerly before it (`catch_up`), as does a step
  that finds the pending features full (the prefill chunk's width). `--spec dflash2` and `off` keep their graphs.
- K stays the one given: the drafts of a block depend on its width, so another K is another drafter's acceptance and
  another round graph, for little gain where a round of 7 does not pay either.
- The constants and the table live in [`drafter_tuning.h`](../../src/models/glimmer/program/drafter_tuning.h), with
  what they were measured on in `drafter_tuning.json` beside it. Retune them after a change of the drafter, of K or of
  the chat template (they depend on how many drafts real text gets accepted); a change of the kernels' speed only moves
  the costs, which the engine measures.
- With several lanes, as with `--spec dflash2`: the drafter follows one lane until it decodes in a multi-row step.

What a round and a step cost on two RTX 5070 Ti at tp 2 (perf-max clocks, K = 7; decode time over rounds of
`--spec dflash2`, over steps of `--spec off`), and the accepted drafts per round from which a round pays:

| Context | Round | Ordinary step | Round / step | A round pays from |
|---|---|---|---|---|
| 0.2-0.5k | 14.8 ms | 10.6 ms | 1.40 | 0.40 drafts |
| 67k | 18.0 ms | 11.2 ms | 1.61 | 0.61 drafts |
| 523k | 48.5 ms | 14.9 ms | 3.27 | 2.27 drafts |

The step grows by about 0.8 ms per 100k tokens of context, the round by about 6.7 ms: the verification reads the
global K/V once per column. Texts accept 1.8 to 4.0 drafts per round at K = 7 (prose, code, reasoning, tool calls):
rounds pay at short and medium contexts for every text and from about 500k tokens only for texts that accept more
than about 2.3. At 1M tokens (startup timing: a round 82.9 ms, a step 19.1 ms) a round pays from 3.35 drafts, so
`--spec auto` decodes there about as `--spec off`. Measured (one request at a time, 256 tokens, T 0; the 4 prompts
of the gate twice at 0.2k, three turns of a conversation over a book at 67k and at 523k), decode in tokens per
second:

| Context | `--spec off` | `--spec dflash2` K 7 | `--spec auto` K 7 |
|---|---|---|---|
| 0.2k (8 requests) | 94.6 | 254.6 | 253.9 |
| 67k (3 turns) | 89.5 | 192.7 | 192.4 |
| 523k: prose / code / reasoning | 67.3 / 67.3 / 67.3 | 59.0 / 73.2 / 87.6 (from the costs) | 65.7 / 73.6 / 87.1 |

The greedy text is the same in the three modes on every request. The worst case is prose at 523k (1.9 drafts a
round, just below what pays): 0.976 times `--spec off`, which the probes cost.

## Program and Engine integration

- [`instance.cpp`](../../src/models/glimmer/instance.cpp) validates the options and the artifact, loads the model,
  plans the sequence and resolves the KV capacity against the free memory of the two ranks (the smaller one), then
  creates the Program. The startup line `capacity | KV N tokens … | runtime … | free … | prefill chunk C` reports the
  result.
- The context cache, at one lane, keeps the last sequence on the device: its endpoint and the anchor at the end of its
  prompt, as StateImages holding the rings (the global pages stay in place). It has no Host or disk tier.
- [`engine_family.cpp`](../../src/models/glimmer/engine_family.cpp) connects the Program to the Engine's generation
  and scoring cores; the Engine branches on `is_glimmer_artifact` before the Qwen families.

## Frontend

[`frontend/`](../../src/models/glimmer/frontend):

- Tokenizer: the checkpoint's byte-level BPE (`tokenizer.json`), with the o200k pre-tokenizer split and the 2,048
  special tokens (ids 200,000 + index). The template writes `<|begin_of_text|>`, so prompts are encoded without adding
  it again.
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
- Reasoning effort ([`src/serve/translate.cpp`](../../src/serve/translate.cpp)): `low`, `medium`, `high`, `xhigh`
  (the template's default); `none`, `minimal` and `off` map to `low`, `max` to `xhigh`, `enable_thinking=false`
  selects `low`; a number is rejected.
- Sampling defaults: the checkpoint's `generation_config.json`, temperature 1.0, top_p 0.95, top_k 64, in both
  thinking modes; 64 is the family's top_k cap.

## Numerics and validation

### Rounding points

- Embedding: the NVFP4 row decoded in FP32 with its global scale, normalized, one rounding to BF16.
- qk-norm: in FP32, one rounding to BF16 after the 3.87; RoPE in FP32 from an `inv_freq` table computed on the host
  (`fl32(1 / fl32(θ^(2i/128)))`), one rounding.
- Attention: FP32 logits and softmax, BF16 output; the gate with `sigmoid_mul`'s arithmetic.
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

### Validating a change

- CPU tests: `ninfer_glimmer_config_test`, `ninfer_glimmer_shard_map_test`, `ninfer_glimmer_kv_state_test`,
  `ninfer_glimmer_rotary_test`, `ninfer_glimmer_dflash2_config_test`, `ninfer_glimmer_dflash2_shard_test`,
  `ninfer_glimmer_effort_test`; with `NINFER_TEST_GLIMMER_TOKENIZER_DIR` (a checkpoint directory with its tokenizer,
  generation config and template) `ninfer_glimmer_frontend_test` and `ninfer_glimmer_frontend_contract_test`, against
  `tests/models/glimmer/frontend_fixture.json` (Hugging Face tokenizer and template, vLLM's parser; written by
  `tools/ref_gl/frontend_fixtures.py`).
- Op tests: `ninfer_glimmer_attention_test`, `ninfer_glimmer_head_test` and the NVFP4 linear shapes, against FP64
  oracles (`tests/ops/`).
- GPU tests on artifacts (CMake cache paths; without them they skip): `NINFER_TEST_GLIMMER_SYNTH_ARTIFACT`, a synthetic
  8-layer checkpoint with the real widths and vocabulary converted with the same recipe, with
  `NINFER_TEST_GLIMMER_SYNTH_IDS` for the forward tests (tp 2 against tp 1, prefill blocks of 1, 7 and 16 and four
  lanes against single-lane decode bit for bit, the decode graph against eager); `NINFER_TEST_GLIMMER_ARTIFACT`, the
  released model, for loading, the decode graph, prefix reuse and the speculative rounds
  (`ninfer_glimmer_spec_round_tp2_test`: the same tokens with and without the drafter at K = 1, 3, 7 and 15). With
  `--spec auto`: `ninfer_glimmer_drafter_choice_test` (CPU: the costs and the choice on constructed sequences) and
  `ninfer_glimmer_auto_decode_graph_tp2{,_real}_test` (rounds and fed ordinary steps from the graphs against eager,
  the same state bytes and tokens after every call).
- A change of the forward is checked against a CPU reference written from vLLM's modeling (teacher-forced logits on
  short and 8k-token prompts, compared with `ninfer_glimmer_tf_driver --mode score` and `tools/ref_q4/tf_compare.py`),
  and a change of the frontend through the server on the OpenAI and Anthropic endpoints, streaming and not.
- No change of this family may change the kernels or files of another family.

## Where things are

| What | Where |
|---|---|
| Config and component recognition | `src/models/glimmer/config.{h,cpp}`, `draft/config.{h,cpp}` |
| Logical names, bindings, sharding, loading | `src/models/glimmer/weights.h`, `load/` |
| Per-rank state | `src/models/glimmer/state/` |
| Forward | `src/models/glimmer/execution/` |
| Program, lanes, rounds | `src/models/glimmer/program/` |
| Drafter | `src/models/glimmer/draft/` |
| Frontend (tokenizer, template, parser) | `src/models/glimmer/frontend/` |
| Engine family, instance | `src/models/glimmer/engine_family.{h,cpp}`, `instance.{h,cpp}` |
| Ops | `include/ninfer/ops/glimmer_{attention,head,draft}.h`, `src/ops/glimmer/` |
| Conversion | `tools/convert/glimmer.py`, recipe `muse_glimmer_nvfp4` in `tools/convert/official_recipes.py`, `tools/ref_gl/check_conversion.py` |
| Serving profile and launcher | `--profile muse-glimmer` (`src/serve/serve_options.cpp`), `tools/release/serve-muse-glimmer.sh` |
| Tests | `tests/models/glimmer/`, `tests/ops/test_glimmer_*.cpp` |
