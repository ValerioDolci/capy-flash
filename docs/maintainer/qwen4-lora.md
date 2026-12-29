# Qwen4 LoRA adapters

`ninfer-serve MODEL.ninfer --lora FILE.lora.ninfer [--lora-scale S]` applies one LoRA adapter to the
Text layers of Qwen4 35B-A3B for the life of the process, as on Muse Glimmer 1.5.
`tools/convert/qwen4_lora.py` writes the file from a PEFT directory:

```bash
python3 -m tools.convert.qwen4_lora --adapter PEFT_DIR --out FILE.lora.ninfer
```

The formula, the scaling, the rounding of the factors to BF16 and the container are those of
[glimmer-lora.md](glimmer-lora.md); this page has what is Qwen4's own.

Supported: gated full attention, linear attention (GDN) and the shared expert. Everything else
(routed experts, router, shared-expert score, indexer, PLE, hyper-connections, embeddings, output
head, Vision, MTP) is refused by name, never skipped. MTP drafts with its own unadapted layer.

## File

The members of `components.text.config` that differ from glimmer-lora.md:

| Member | Value |
|---|---|
| `architecture` | `"Qwen4ExpForCausalLM"` |
| `base_model` | `"qwen4-35b-a3b"` |
| `hidden_size` (H), `num_hidden_layers`, `num_attention_heads` (Hq), `num_key_value_heads` (Hkv), `head_dim` (D) | 2048, 40, 16, 2, 256 |
| `linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads` (Hv), `linear_value_head_dim` | 16, 128, 32, 128 |
| `shared_expert_intermediate_size` (F) | 512 |
| `layer_types` | array of `"linear_attention"` / `"full_attention"`, one per layer |

Kq = Hq D, Kkv = Hkv D, Gk = key heads x key dim, Gv = value heads x value dim.

| Site | PEFT module | Layers | A | B |
|---|---|---|---|---|
| `attention/query_gate` | `self_attn.q_proj` | full | `[r, H]` | `[2 Kq, r]` |
| `attention/key` | `self_attn.k_proj` | full | `[r, H]` | `[Kkv, r]` |
| `attention/value` | `self_attn.v_proj` | full | `[r, H]` | `[Kkv, r]` |
| `attention/output` | `self_attn.o_proj` | full | `[r, Kq]` | `[H, r]` |
| `gdn/qkv` | `linear_attn.in_proj_qkv` | linear | `[r, H]` | `[2 Gk + Gv, r]` |
| `gdn/z` | `linear_attn.in_proj_z` | linear | `[r, H]` | `[Gv, r]` |
| `gdn/a_projection` | `linear_attn.in_proj_a` | linear | `[r, H]` | `[Hv, r]` |
| `gdn/b_projection` | `linear_attn.in_proj_b` | linear | `[r, H]` | `[Hv, r]` |
| `gdn/output` | `linear_attn.out_proj` | linear | `[r, Gv]` | `[H, r]` |
| `moe/shared/gate` | `mlp.shared_expert.gate_proj` | all | `[r, H]` | `[F, r]` |
| `moe/shared/up` | `mlp.shared_expert.up_proj` | all | `[r, H]` | `[F, r]` |
| `moe/shared/down` | `mlp.shared_expert.down_proj` | all | `[r, F]` | `[H, r]` |

B keeps the checkpoint's row order: `q_proj` interleaves, per head h, D query rows
`[2hD, 2hD + D)` and D gate rows `[2hD + D, 2hD + 2D)`; `in_proj_qkv` is `query | key | value`. The
loader alone reorders.

## Operands and two GPUs

The loader stacks the sites that share an input into the base parent's rows, `b` having one block
per site and part. Each part takes the shard of the base parameter of the same name
([sharding.h](../../src/models/qwen3_5/load/sharding.h)); each rank corrects only what it computes,
so no exchange is added.

| Operand | Rows | Rank r holds |
|---|---|---|
| attention input | `query \| key \| gate \| value` | all of A, its heads' rows of each part |
| attention output | `H` | its columns of A, all of B; added to its partial before the sum |
| GDN input | `query \| key \| value \| z` | all of A, its heads' rows of each part |
| GDN control | `a \| b` | all of A, its value heads' rows of each part |
| GDN output | `H` | its columns of A, all of B; added to its partial before the sum |
| shared gate, up | `gate \| up` | everything on rank `layer % 2`, nothing on the other |
| shared down | `H` | everything on rank `layer % 2`, nothing on the other |

An FP32 partial takes the correction in FP32, before the sliced exchange sends its columns. Wide
prompt chunks compute it by column slices to bound the workspace.

A narrow decode window runs part of a layer on a second stream of the same GPU while the main stream
reuses the arena. An adapter's products take scratch from that arena, so with an adapter
`can_branch()` is false and every layer runs on the main stream.

The adapter's weights and workspace are part of the memory plan. The CUDA Graph allowance is that of
the base model: a full adapter records up to 15 more kernels per layer in each graph, and what goes past
the allowance comes out of the free memory (the server warns).

## Refusals

- Converter: any base but `Qwen/Qwen4-35B-A3B`; any tensor or targeted module outside the table;
  a layer that `target_modules` selects but the file lacks, or the reverse (MTP is refused by its
  tensors alone: PEFT's base model does not load it, so a plain `q_proj` target cannot mean it);
  another weight file in the directory; and what glimmer-lora.md refuses.
- Engine: another architecture, base model or geometry; a site on the wrong layer type; missing,
  extra or misshapen objects; fused projection routes; `--experts` other than `resident`;
  `--expert-host-layers`, which keeps experts in RAM; and the disk cache (its key does not name the
  adapter).

## Validation

- [`lora_check.sh`](../../tools/ref_q4/lora_check.sh): a random adapter on all twelve projections of a
  four-layer synthetic model with the release's geometry. Its FP64 oracle (`ref_dump.py --lora`) reads
  the PEFT files, not the converted one, and adds `scaling * B A` to the weights. The engine must stay
  within the `w4a16` profile, 3 times the distance of the BF16 reference with the same adapter, on one
  and on two GPUs, in one chunk, in chunks of 128, and in ordinary and MTP decoding. Twelve more
  adapters each lack one projection in one layer; the same comparison must fail for every one (the
  adapter's sizes are chosen so that each is worth more than the limit). A 3500-token prompt compares
  the sliced path of wide chunks with chunks of 1024.
- `ninfer_qwen4_mtp_engine_test` with `NINFER_TEST_QWEN4_LORA`: with an adapter, MTP rounds give the
  tokens of rounds without drafts, also on a resumed conversation, and a resumed shared prefix gives
  those of a fresh engine. Other expert backends and the disk cache are refused.
- `ninfer_qwen4_lora_test` (CPU): the reader's refusals, and each rank's rows and columns.
- `tests/convert/test_qwen4_lora.py` (CPU): the converter's refusals and output.
