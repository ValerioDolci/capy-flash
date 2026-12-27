# Glimmer LoRA adapters

`ninfer-serve MODEL.ninfer --lora FILE.lora.ninfer [--lora-scale S]` applies one LoRA adapter to the
Text layers of Muse Glimmer 1.5 for the life of the process. `tools/convert/glimmer_lora.py`
writes the file from a PEFT directory (`adapter_config.json` and `adapter_model.safetensors`); it needs
neither the base checkpoint nor a GPU:

```bash
python3 -m tools.convert.glimmer_lora --adapter PEFT_DIR --out FILE.lora.ninfer
```

Without `--lora` nothing is loaded, planned or executed.

For each adapted projection the engine computes, with x the projection's unquantized BF16 input,

```text
y = W x + (S * scaling) * B (A x)
```

`scaling` is PEFT's `alpha / r` (`alpha / sqrt(r)` with rsLoRA). **The file stores A and B in BF16
and `scaling` beside them; the loader alone multiplies B by `S * scaling`, once, in FP32, before
rounding to BF16.** The converter never folds it into a factor. It keeps BF16 factors bit for bit and
rounds F32 and F16 ones to BF16.

## File

An ordinary v3 `.ninfer` container ([artifact-container.md](artifact-container.md)) with one
component, `text`, no bindings and no uses. `components.text.config` has exactly these members:

| Member | Value |
|---|---|
| `kind` | `"lora"` |
| `format_version` | `1` |
| `architecture` | `"MuseGlimmerForCausalLM"` |
| `base_model` | `"muse-glimmer-1.5-30b"` |
| `name` | nonempty display name |
| `hidden_size`, `intermediate_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim` | the base geometry (6656, 19968, 52, 32, 2, 128 for the released model) |
| `sites` | object: site id -> `{"rank": r, "scaling": s}`, nonempty |

A site id is `text/layers/N/` and one of the names below. Each site has exactly two objects,
`<site>/lora_a` and `<site>/lora_b`, format `bf16`, layout `contiguous_le_v1`, row-major. Every
object belongs to a listed site. A layer or projection without a site stays the base model's.
1 <= r <= 64; ranks and scalings may differ between sites. `scaling` is finite.

| Site | PEFT module | A | B |
|---|---|---|---|
| `attention/query` | `self_attn.q_proj` | `[r, H]` | `[Hq D, r]` |
| `attention/key` | `self_attn.k_proj` | `[r, H]` | `[Hkv D, r]` |
| `attention/value` | `self_attn.v_proj` | `[r, H]` | `[Hkv D, r]` |
| `attention/gate` | `self_attn.gate_proj` | `[r, H]` | `[Hq D, r]` |
| `attention/output` | `self_attn.o_proj` | `[r, Hq D]` | `[H, r]` |
| `ffn/gate` | `mlp.gate_proj` | `[r, H]` | `[F, r]` |
| `ffn/up` | `mlp.up_proj` | `[r, H]` | `[F, r]` |
| `ffn/down` | `mlp.down_proj` | `[r, F]` | `[H, r]` |

`self_attn.gate_proj` and `mlp.gate_proj` share a leaf name: modules match by full path.
`metadata` is empty. `provenance` records the source name, its config's base name and the SHA-256
of its safetensors file.

The model artifact carries no version, so the engine checks architecture and geometry only; that
an adapter was trained on 1.5 is checked by the converter from `base_model_name_or_path`.

## Two GPUs

The shards are those of the base projection ([sharding.h](../../src/models/glimmer/load/sharding.h)).

- Query, key, value, gate, FFN gate and up (split by output): every rank has all of A and its rows
  of B, and corrects its own rows.
- Attention output and FFN down (split by input): every rank has its columns of A and all of B,
  and adds `B (A_r x_r)` to its partial before the all-reduce. The sum over ranks is `B (A x)`.

Neither adds an exchange. The engine stacks the sites that share an input like the base parent
(`query | key | value | gate`, `gate | up`): A is the stack of the sites' A, B is block-diagonal.

## Bits and memory

The factors run the generic BF16 Linear: one arithmetic per column up to 16 columns (decode, verification, batched
lanes), another above (prompt chunks), as the base model's feed-forward projections change route there too. A token's
bits are therefore the same at every width up to 16 and may differ from those of a wide chunk.

The K/V in the context cache was computed with the adapter. The adapter is fixed for the life of the process and the
cache does not outlive it (Glimmer refuses `--disk-cache-dir`), so the cache's keys do not name the adapter.

An adapted `gate | up` runs the Linear, `silu_mul` and the Linear at the decode widths instead of the fused Ops. Any
other Op that fuses one of the four Linears must give way like that, or apply the adapter:
`ninfer_glimmer_forward_lora_operands_tp{1,2}_test` fails when a route drops an operand's adapter.
The adapter's weights and workspace are part of the memory plan. The CUDA Graph allowance is that of the base model:
a fully adapted model records about 13 more kernels per layer in each graph, and what goes past the allowance comes out of
the free memory (the server warns).

## Cost

On two RTX 5070 Ti (`--profile muse-glimmer`, perf-max clocks), with `--lora-scale 0`: every operation of the adapter
runs, while the texts and the accepted drafts stay the base model's. Four prompts at T 0, one of 6,163 tokens and three
short ones, up to 512 tokens each:

| | No adapter | Rank 1 on `attention/output` and `ffn/down` | Rank 16 on all eight |
|---|---|---|---|
| Decode, `--spec auto` | 235.4 tok/s | 216.5 (−8 %) | 192.8 (−18 %) |
| Decode, `--spec off` | 95.5 tok/s, 10.5 ms a step | 86.7 (−9 %), 11.5 ms | 76.7 (−20 %), 13.0 ms |
| Prefill of the 6,163 tokens | 8,120 tok/s | 6,750 (−17 %) | 5,260 (−35 %) |
| Free VRAM per GPU | | 58 MiB less, 20 of them the adapter | 252 MiB less, 195 of them the adapter |

Decode pays for the kernels, 13 more per layer with all eight projections, not for the rank: in the startup timings a
step at rank 64 takes 2 % longer than at rank 16. The factors run the generic BF16 route, which is not tuned for
matrices this narrow. Alone, at one column, the four A of rank 16 take 4 to 6 µs each and the four B (up to 19,968 rows
of 16 to 64 values) 6 to 16.
