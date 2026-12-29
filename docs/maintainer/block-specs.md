# Shared blocks and their parameters

How the engine lets several models run the same tuned code. A block that two models share is one
implementation whose differences are **parameters known at compile time**; a model states its
parameters once, as a constant. This guide lists the shared blocks, says how a model uses them, when a
difference becomes a parameter and when it stays separate code, and how a merge is checked.

It adds no layer to an execution: a specification is a template argument, so every branch on it is
resolved by the compiler, and a model still composes its Ops explicitly in its own forward. There is
no graph, no table of blocks interpreted at run time, no lookup by name.

## 1. Three places for a parameter

| Where | What is a parameter | Form | Examples |
|---|---|---|---|
| Kernel | extents, schedule, what the accumulator does before it is rounded | a type with `static constexpr` members, a template argument of the kernel | `Geometry`, `Schedule`, `Output` and `Epilogue` of the [Linear kernels](linear-tuning.md); `RopeAxialGrid` and `RopePixtralGrid` of [`rope_grid.cuh`](../../src/ops/kernel/rope_grid.cuh); `PackedAttentionHead<D>` of [`packed/profile.h`](../../src/ops/softmax_attention/dense/packed/profile.h); [`QsaStaging`](../../src/ops/sparse_attention/staging.cu) and [`DsaStaging`](../../src/ops/dsa_staging/dsa_staging.cu), the arguments of [`kv_staging.cuh`](../../src/ops/common/kv_staging.cuh); `Q4RowSplit`, `Q5RowSplit` and `Q6RowSplit` of [`rowsplit_format.cuh`](../../src/ops/linear/rowsplit/rowsplit_format.cuh) |
| Block | which Op computes each step | a `constexpr` structure of enums, a template argument of the block | `EncoderBlockSpec` ([`encoder_block.h`](../../src/models/vision/encoder_block.h)) |
| Host service | the computation behind a shared protocol, the bounds of a shared state | a typed value handed to the constructor | `HostExpertService` ([`host_moe_mailbox.h`](../../src/ops/host_moe/host_moe_mailbox.h)), `DFlash2Extents` ([`dflash2_core.h`](../../src/models/drafters/dflash2_core.h)) |

What the checkpoint's configuration states (widths, head counts, epsilons, RoPE base) stays a
run-time value next to the specification: the Ops select on the shape themselves.

## 2. The image tower's block

The four image towers are pre-norm transformers with one block, `encoder_attention<kSpec>` and
`encoder_mlp<kSpec>`:

| | Qwen | Inkling 2 | Mistral 5 | Glimmer |
|---|---|---|---|---|
| `norm` | `Layer` | `Layer` | `Rms` | `Layer` |
| `projection` | `PolicyThenBias` | `Biased` | `Plain` | `Biased` |
| `rope` | `RotateHalf` | `Axial` | `Pixtral` | `RotateHalf` |
| `activation` | `GeluTanh` | `GeluExact` | `SiluGate` | `GeluExact` |
| `residual` | `Plain` | `Scaled` | `Plain` | `Plain` |
| `mlp_columns` | all | all | 1024 | 1024 |
| attention runs | the frames of a video | the image | the image | its windows, or the image |
| weights | resident | resident | streamed | streamed |

`projection` is numerics, not style: `Biased` adds the bias in the FP32 accumulator and rounds once,
`PolicyThenBias` rounds the projection first and the sum again. A tower keeps the value its reference
comparison was made with.

The attention is one kernel too, `packed_softmax_attention`: a head width is a
`PackedAttentionHead<D>` with the width of its shared-memory row and its scale
([`packed/profile.h`](../../src/ops/softmax_attention/dense/packed/profile.h)), and a line in the
dispatch next to it.

A tower whose weights stay in host memory describes its stages with `WeightStages`
([`weight_stream.h`](../../src/models/vision/weight_stream.h)): each piece with its shape and its host
source, `close()` after each stage. The same table sizes the two slots at planning and drives the
copies of an encode (`WeightStream::Pass`).

A new tower is then: its `EncoderBlockSpec`, its workspace layout, the operands of each block, and
what surrounds the blocks (the patch and position embeddings, the merger), which the towers do not
share. A step the enums do not name is a new enumerator with its Op call in `encoder_block.h`.

## 3. The routed experts on the CPU

`HostMoeMailbox` owns the handshake between a CUDA Graph and the CPU: the publish and accumulate
kernels, the routing log, the split of the misses between CPU and GPU, the service thread. It does not
know the experts' weight format. `host_moe_service` (SwiGLU experts, `HostMoeExecutor`) and
`host_relu2_service` (relu² experts, `HostRelu2Executor`) give it the computation: a function that
starts the executor on the service thread and returns the call that computes one `HostMoeJob`. A new
expert format is an executor and such a function.

## 4. The staging of K/V rows in RAM

[`kv_staging.cuh`](../../src/ops/common/kv_staging.cuh) holds the kernels and the launches behind the
staging Ops of both sparse attentions ([active KV in RAM](active-kv-in-ram.md)): whole pages, the
union of a prefill call's blocks, and the set-associative cache of a decode call.
[`QsaStaging`](../../src/ops/sparse_attention/staging.cu) (Qwen4) and
[`DsaStaging`](../../src/ops/dsa_staging/dsa_staging.cu) (Mistral 5), each next to its Ops, state
what differs: the view and its planes, whether a page holds several heads, whether a selection comes
in groups of four entries or entry by entry, and the region's statistics. The region's state, its
sizes and its first contents are one too ([`core/kv_staging.h`](../../src/core/kv_staging.h)): a
family's decoder state plans it with a `KvStagingSpec` and adds its own planes. An attention that
stages its rows is a third specification, its public Ops and its planes.

The RAM those rows live in is the page pool's: `make_host_kv_arena` reserves the Host planes of a
layout for the devices given, and `DeviceKVPagePool::set_host_backing` grows and trims them in steps
([`paged_kv_cache.h`](../../src/core/paged_kv_cache.h)). The device list is the parameter: Qwen4 gives
each rank an arena of its own, Mistral 5 maps one arena for both ranks, which then share a single copy.

## 5. The block drafters

[`src/models/drafters/`](../../src/models/drafters) holds what the families' block drafters share.
`Ranks` ([`ranks.h`](../../src/models/drafters/ranks.h)) is the one or two devices a drafter runs on:
streams, buffers, workspaces, the row-parallel projection and the sum between them. `DFlash2Core`
([`dflash2_core.h`](../../src/models/drafters/dflash2_core.h)) is the DFlash2 drafter of Glimmer and
Inkling 2: the context rings and their images, the layers, the candidates and the selector's walk. Each
family's `draft/dflash2.cpp` composes a round from the core's steps and does its own between them:

| | Glimmer | Inkling 2 |
|---|---|---|
| target states | five layers' outputs, joined by column by the forward | four states, joined by the drafter |
| pending columns | per lane, counted by the caller | one sequence, counted on the device |
| embedding | the token's | the token's, normed |
| blocks | up to 4 rows of K + 1 columns (`ByLanes`) | one of 8 columns (`Single`) |
| attention input | query and key\|value are two parents | one parent |
| unary scores | the head's raw logits, of the rows that a screen of it keeps or of all | the output head's logits |
| walk | the target sampler's noise | greedy |

`DFlash2Extents` states the attention Op, the largest round and materialization, the lanes and the
images; the plan's bytes and the buffers come from the same value. The operands are read by
`read_dflash2_operands`, where the family says only how its attention input is stored, and the common
part of the component's config by `parse_dflash2_geometry`. The Qwen drafters are not on the core:
they compose fused Ops of their own (`attn_input_proj`, `linear_dynamic_grouped_conv_add`,
`linear_topk`; [`draft.cpp`](../../src/models/qwen3_5/execution/draft.cpp)).

## 6. Fused Ops

A fused Op is a Linear with something in its epilogue or in its input quantizer, not another kernel:

| Steps | Fused Op | Where the other step goes |
|---|---|---|
| Linear, residual add | `linear_add` | epilogue |
| Linear (gate\|up), SiLU product | `linear_swiglu` | epilogue |
| Linear, relu² | `linear_relu2` | epilogue |
| SiLU product, Linear | `swiglu_linear` | A4 input quantizer |
| Linear (joined rows), copies and norms of each part | `attn_input_proj`, `gdn_input_proj` | output mapping |

Which formats and shapes have the fused form is the Op's answer (`*_registered`), and the generic
Ops are always there. A model asks once, when it prepares its Parameters, keeps the answer as a typed
value next to the weights and reads it while it plans and captures: `Qwen4FusedRoutes`
([`parameters.h`](../../src/models/qwen3_5/execution/parameters.h)) is the form to follow, and its
summary goes to the startup log. A fused Op is admitted when it has the bits of the steps it covers,
or when its own numerical qualification replaces them ([Op development](op-development.md)).

## 7. Parameter or separate code

A difference is a parameter when all of these hold:

- the steps are the same and the difference has a name in the model's mathematics or in the tuning;
- the merged source compiles, for every existing user, to the machine code it had;
- the shared source is shorter and no harder to read than one of its copies.

It stays separate code when:

- **the mathematics differs.** The text attentions (paged softmax, the two sparse ones, Inkling 2's
  relative sink, Glimmer's gated windows) are five computations, and so are the residual connections
  of the text models. A kernel with a switch for each would share its first lines only.
- **the format decides the instructions.** The Linear kernels of NVFP4, FP8, Q8 and the other formats
  share helpers, not bodies: a change to a common helper changes the code of every format that
  includes it. The row-split K-quants are the exception that passes the test above: Q4, Q5 and Q6 are
  one layout with a plane of high bits of 0, 8 or 16 bytes per group, so
  [`linear/rowsplit/`](../../src/ops/linear/rowsplit) holds one tiled MMA, one K-split MMA and one
  selection over the tables of shapes for the three
  ([Linear tuning](linear-tuning.md#3-dispatch-and-interval-quality)).
- **the shapes were tuned apart.** A shape's schedule belongs to its registration.

## 8. Checking a merge

1. Compare the machine code of every kernel before and after. A merge changes names and removes
   copies; no kernel changes. If one does, it needs the Op's numerical tests and a speed comparison.
2. For host code, run the block on the same inputs before and after and compare the outputs byte for
   byte, on every model that uses it. The towers' drivers (`ninfer_glimmer_vision_driver`,
   `ninfer_inkling2_vision_driver`, `ninfer_mistral5_vision_driver`) write every stage.
3. Check that the workspace plan did not grow.
