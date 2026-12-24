# Weight conversion

NInfer's converter creates `.ninfer` artifacts from local weights and a Python recipe. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts.
Update your checkout to the current `master` and
[rebuild NInfer](../README.md#build), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion. The input paths below are placeholders for your
local checkpoint directories.

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

`--components` defaults to `text`. Include only the optional components you want to distribute.
`--proposal` adds the indexed proposal head used by speculative decoding; it uses the repository's
token ranking and defaults to 131,072 rows. The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_8_27b` | Q4/Q5 projections, Q8 vocabulary weights | None |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |
| `qwen3_8_27b_gsq3` | ISTA-DASLab 3-bit GSQ weights for one 16 GB GPU (the `27b-16gb` profile; published as `Feyd89/Qwen3.8-27B-GSQ-3bit-capy-flash`) | `quantized` |
| `qwen3_8_27b_bf16_nvfp4_rtn` | From BF16 alone (RTN): MLP NVFP4 (`nvfp4_mse`, `A16Only`) in the first 7/8 of the layers, every other projection, head and embedding FP8 rows ([quantizing from BF16](maintainer/qwen4-exp-model.md#quantizing-from-bf16)) | None |
| `qwen3_8_27b_bf16_nvfp4_rtn_all` | From BF16 alone (RTN): every projection NVFP4 (`nvfp4_mse`, `A16Only`), FP8 head and embedding (the QUASAR artifact's layout) | None |

Qwen3.8-Flash-Next recipes. All keep the routed experts NVFP4 (imported from NVIDIA's checkpoint) and differ in the
dense part; the published NVFP4 artifact uses `qwen3_8_flash_next_nvfp4_idxbf16_gdnq8`.

| Recipe | Dense part |
|---|---|
| `qwen3_8_flash_next_nvfp4` | Q8 dense projections, Q6 head (ninfer-ext's choices) |
| `qwen3_8_flash_next_nvfp4_a16` | as `qwen3_8_flash_next_nvfp4`, with the routed Text experts stored for BF16 activations (`A16Only`: W4A16 on `--experts resident`, no activation divisor); the MTP experts W4A4 as from 16-bit experts |
| `qwen3_8_flash_next_nvfp4_dense` | NVFP4 attention, GDN and shared-expert projections and head |
| `qwen3_8_flash_next_nvfp4_mix` | NVFP4 attention/GDN projections and head, Q8 shared expert |
| `qwen3_8_flash_next_nvfp4_gdn` | NVFP4 GDN projections (q/k/v/z/out), the rest as `qwen3_8_flash_next_nvfp4` |
| `qwen3_8_flash_next_nvfp4_idxbf16_gdnq8` | indexer BF16, GDN Q8, hyper-connections Q8 (**the published artifact**) |
| `qwen3_8_flash_next_fp4_local` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` in the checkpoint's own formats (MXFP8 and row NVFP4 copied verbatim) |

**The 64 GB edition of Flash-Next** (GSQ-RCO, `Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash`) is not a recipe: it
takes an NVFP4 artifact built with the recipe above and replaces its routed-expert banks with the GGUF i-quant
banks of ISTA-DASLab's `Qwen3.8-Flash-Next-GSQ-RCO-*.gguf`, copied byte for byte as ggml blocks
([`tools/convert/gguf_experts.py`](../tools/convert/gguf_experts.py); `inventory`, `extract` and `verify` are pure
Python, `assemble` also needs numpy and a C compiler for `third_party/ggml-iq`):

```bash
python3 -m tools.convert.gguf_experts inventory --gguf /path/to/Qwen3.8-Flash-Next-GSQ-RCO-*.gguf \
  --artifact /path/to/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer
python3 -m tools.convert.gguf_experts assemble --gguf /path/to/Qwen3.8-Flash-Next-GSQ-RCO-*.gguf \
  --artifact /path/to/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer --out /path/to/flash_next_gsqrco.ninfer
```

`inventory` checks that the GGUF banks match the artifact (shapes, layers, expert count); `assemble --plan-only`
builds and checks the directory without writing the payload. By default the MTP layer's NVFP4 experts are
re-encoded as IQ4_NL (`--no-mtp-iq4nl` keeps them NVFP4), so every routed-expert layer is a ggml block bank.

Dense Qwen4 (Qwen4Exp mathematics with a dense SwiGLU FFN, with or without PLE) converts with
`qwen4_bf16`: every matrix BF16 as stored, the n-gram table row-scaled FP8. It is meant for correctness work on new
geometries before their quantized linear routes exist ([dense FFN](maintainer/qwen4-exp-model.md#dense-ffn)). `qwen4_bf16_hcq8` is the same with
the hyper-connection mixers in Q8 (the production mixer format), which runs the mixers' Q8 small-T route.
`qwen4_nvfp4` is the same with the attention, GDN and MLP projections NVFP4 (`nvfp4_mse`, `A16Only`), the
Qwen3.8-27B projection set: at hidden 5120 it exercises the fused routes of the Text forward
([fused routes](maintainer/qwen4-exp-model.md#the-text-forwards-options)).
`qwen4_nvfp4_rtn_all` is the layout of `qwen3_8_27b_bf16_nvfp4_rtn_all` for a dense Qwen4 checkpoint: FP8
head and embedding, and the projections outside `qwen4_nvfp4`'s set as `qwen4_nvfp4` stores them
([quantizing from BF16](maintainer/qwen4-exp-model.md#quantizing-from-bf16)).

A Qwen4 MoE checkpoint (`Qwen4MoeForConditionalGeneration`/`Qwen4MoeForCausalLM`, e.g. Qwen4-35B-A3B) converts
with `qwen4_moe_nvfp4`: the routed experts NVFP4, every other matrix as `qwen4_bf16` stores it, at any expert
geometry the engine registers. A ModelOpt NVFP4 checkpoint keeps the experts' codes and calibrated activation
divisors; a BF16 one has its routed experts quantized (`nvfp4_mse_stacked`, Text and MTP) with activation
divisors set from the weights alone, no calibration data
([routed experts from BF16](maintainer/qwen4-exp-model.md#quantizing-from-bf16)). Serve it with
`--experts resident`. The Flash-Next recipes quantize 16-bit routed experts the same way, and a 16-bit n-gram
table to row-scaled FP8. The published Qwen4-35B-A3B artifact is the BF16 release with
`qwen3_8_flash_next_nvfp4_a16` (routed Text experts NVFP4 for BF16 activations, the dense projections and
hyper-connections Q8, a Q6 head, the MTP experts W4A4, the Vision tower Q8):
```bash
OMP_NUM_THREADS=16 python3 -m tools.convert --model /path/to/Qwen4-35B-A3B --recipe qwen3_8_flash_next_nvfp4_a16 \
  --components text,mtp,vision --device cpu --name qwen4_35b_a3b_nvfp4_a16_vision --out qwen4_35b_a3b_nvfp4_a16_vision.ninfer
```
On a 12-core Ryzen 9 9900X the text and MTP layers take 26 minutes and the tower seconds; the artifact is 42.8 GB.
Serve it with `serve-qwen4-35b.sh` (`--profile 35b-a3b`, `--vision` for images). The time follows the disk when the
checkpoint is not in the page cache (45 minutes at ~100 MB/s on a synthetic checkpoint of the same size).

Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`) converts with `inkling2_mini`. The checkpoint's
own formats are kept, nothing is requantized: NVFP4 and MXFP8 experts are imported as stored, dense
weights stay BF16 or FP32 ([Inkling 2 model](maintainer/inkling2-model.md)). `--components text,mtp` adds the
checkpoint's DSpark drafter (`mtp.safetensors`, BF16 words kept; its head's output projection is stored folded into
the output head), which `--spec mtp` uses; with the default `text` the artifact has no drafter.
`--components text,dflash2 --source dflash2=DIR` adds a DFlash2 drafter from its own checkpoint (e.g.
`incoai/Inkling-2-Mini-DFlash2`, projections stored Q8), which `--spec dflash2` uses; `--components text,mtp,dflash2`
keeps both drafters, which `--spec auto` (the launcher's default) needs (the published artifact is this, with the
fine-tuned DSpark drafter in place of the checkpoint's `mtp.safetensors`). `vision` adds the image tower: its 422
BF16 tensors as stored (each layer's query, key and value rows, and their biases, stacked into one parent), the
checkpoint's `vision_config` and `processor_config.json` (0.64 GB), which `--vision` loads.
The text component alone converts on the CPU in a minute or less (1 GB of RAM) into 19.0 GB; with the DSpark
drafter the artifact is 19.7 GB, with both drafters 20.3 GB. The checkpoint takes 20.2 GB:

```bash
hf download thinkingmachines/Inkling-2-Mini --local-dir /path/to/Inkling-2-Mini
python3 -m tools.convert \
  --model /path/to/Inkling-2-Mini \
  --recipe inkling2_mini \
  --components text,mtp \
  --device cpu \
  --name inkling-2-mini \
  --out models/capy-flash-inkling2-mini-nvfp4.ninfer
```

An artifact converted without the tower takes it without a new conversion: `tools/capy_flash/add_vision.py --text
<artifact> --out <dir>` reads the tower of `thinkingmachines/Inkling-2-Mini` at a pinned revision (the safetensors
header, then the 422 tensors as one range of 636.5 MB, not the 19.5 GB file; `--checkpoint DIR` reads a local copy),
checks both against the SHA-256 recorded for that revision and builds the `vision` component with the converter's
own function, so it is the one `--components text,vision` writes. The new artifact beside the text one holds every
object of the text artifact byte for byte plus the tower (20.3 GB from the 19.7 GB artifact, about two minutes from
a local copy); every object is verified by SHA-256 and the text artifact is not modified. The same tool adds the Q8
tower of the Flash-Next Vision artifact to the 64 GB Flash-Next edition (`--vision`).

With the Transformers of the Inkling 2 implementation installed, `tools/ref_ink/check_conversion.py`
compares the artifact with the reference's own load-time transforms (MXFP8 layers, dense weights and
the drafter's tensors bit for bit, the drafter's folded head against the fold recomputed in FP64, NVFP4
layers within the reported distance); it exits non-zero on a failure:

```bash
python3 -B tools/ref_ink/check_conversion.py --checkpoint /path/to/Inkling-2-Mini \
  --artifact models/capy-flash-inkling2-mini-nvfp4.ninfer --report check.json
```

NemoChonk Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, Mistral 5 Nano) converts with `mistral5_nano`; the
converter recognizes the checkpoint by its `params.json`. Nothing is requantized against the release
([Mistral 5 model](maintainer/mistral5-model.md)): the routed experts keep the checkpoint's MXFP4 words (E2M1 codes
and one UE8M0 scale per 32 elements, format `mxfp4_e2m1_g32_ue8m0`); the BF16 weights stored with a `qscale_weight`
(attention, indexer query, shared expert, dense FFN, MTP input projection) are written as the MXFP8 words the
reference implementation computes from them when it loads the model, bit for bit; every other weight (Gated
DeltaProduct, router, latent projections, indexer keys and head weights, embedding, output head, norms) keeps its
BF16 or FP32 words. `--components text,mtp` adds the MTP layer that `--spec mtp` uses; the vision tower is not
converted (the family serves text). On a Ryzen 9 9900X the conversion takes about three minutes and writes 58.6 GB
in two files; the checkpoint takes 59 GB:

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano
python3 -m tools.convert \
  --model /path/to/NemoChonk-Nano/consolidated.safetensors.index.json \
  --recipe mistral5_nano \
  --components text,mtp \
  --device cpu \
  --name nemochonk-nano \
  --out models/nemochonk-nano.ninfer
```

`tools/ref_m5/check_conversion.py` decodes every parameter of the artifact and compares it with the checkpoint
tensors it comes from (BF16 and FP32 words, the MXFP4 code bytes and scales, and the MXFP8 words against the
reference's load-time quantization, from the reference's `model.py` with `--fork`, otherwise from the same formula
written in the script); it exits non-zero on any mismatch:

```bash
python3 -I tools/ref_m5/check_conversion.py --checkpoint /path/to/NemoChonk-Nano \
  --artifact models/nemochonk-nano.ninfer
```

The MTP layer proposes over a draft token shortlist when `<stem>.draft_shortlist.txt` sits beside the artifact
(`tools/m5_draft_shortlist.py`: the control tokens and the token-ID prefix, which tekken orders by BPE rank, plus the
most frequent other tokens of measured corpora); every draft is still verified over the whole vocabulary, so the
list changes which tokens can be drafted, not which are accepted.

Muse Glimmer 1.5 (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`) converts with `muse_glimmer_nvfp4`. Nothing
is requantized: the ModelOpt NVFP4 codes, E4M3 group scales and per-tensor divisors are copied as released, the
feed-forward projections keep their static activation divisor (`input_scale`, W4A4 above the token threshold), the
attention projections, embedding and output head stay W4A16, and the output head is padded to 202 240 rows with empty
rows. `--components text,dflash2 --source dflash2=DIR` adds the released NVFP4 DFlash2 drafter
(`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`); the image tower is added afterwards (below):

```bash
python3 -m tools.convert \
  --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 \
  --recipe muse_glimmer_nvfp4 \
  --components text,dflash2 \
  --source dflash2=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --device cpu \
  --out models/muse-glimmer-1.5-nvfp4.ninfer
```

`tools/ref_gl/check_conversion.py --checkpoint DIR --draft DIR --artifact X.ninfer` compares every parameter of the
artifact with the checkpoint tensors it comes from and exits non-zero on any mismatch.

`tools/capy_flash/add_vision.py --text X.ninfer --out DIR` adds the image tower to that artifact. The tower is the BF16
one of `meta-models/Muse-Glimmer-1.5-30B` at a pinned revision, not the quantized one of the NVFP4 release: the tool
reads the safetensors header and the 809 tensors as one range of 3.84 GB (never the 61 GB checkpoint; `--checkpoint DIR`
reads a local copy), checks both against the SHA-256 recorded for that revision and builds the `vision` component. The
new artifact holds every object of the text one byte for byte plus the tower.

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

The DFlash2 drafter's MLP gate/up is stored as Q8 by the official recipes. A recipe that calls
`_dflash2_nvfp4_gate_up` stores it as NVFP4 instead (`nvfp4_mse` from the BF16 DFlash2 source, A16
activations, the rest of the drafter still Q8): the artifact is 425 MiB smaller and the split drafter
runs the fused NVFP4 SwiGLU; on two RTX 5070 Ti the C=1 decode is 1.5…2.4 % faster with the
acceptance within ±1.2 points. Artifacts converted without it run exactly as before. The drafter's
MLP down stays Q8: on one device the drafter fuses it with
the dynamic convolution's finish in an Op that takes Q8 weights only.

The MTP layer is also stored as Q8 by the official recipes. A recipe that calls `_mtp_nvfp4_layer`
stores its MLP gate/up, MLP down and attention output as NVFP4 instead (`nvfp4_mse` from the source's
BF16 MTP weights, A16 activations; the attention input projection and `mtp/input_projection` stay
Q8): the artifact is 142 MiB smaller and, on two RTX 5070 Ti with MTP3 (three MTP forwards per
round), the round is 1.9 % shorter. Greedy output is unchanged (the target verifies every draft);
only the acceptance moves, by -1.0…+0.7 points on short prompts and -1.7 points on long agent
prompts, so the C=1 decode gains 0.6…2.9 % on short prompts and nothing on agent prompts of
55-171K tokens. The QUASAR model card's recipe has it as
`quasar_recipe.py:configure_mtp_nvfp4`.

MTP and Vision use the main source. DFlash2 uses its named source, supplied as
`--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct` | Direct words through the source reader |
| `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_absmax` | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `nvfp4` | `nvfp4_absmax`, `nvfp4_mse` | `import_encoded` |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
`nvfp4_absmax` maps each 16-value group's largest magnitude to the largest E2M1 code (6) through
an E4M3FN group scale, with one FP32 divisor for the whole parent; `nvfp4_mse` keeps, per group,
whichever of the targets 6, 5.5, 5, 4.5 and 4 gives the least squared error. Both round codes to
nearest with ties to even. They quantize weights only: an `AllowA4` use still needs its activation
divisor supplied through `recipe.use`, so for an uncalibrated parent use `A16Only`.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
It does not dequantize and requantize them.

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`; `--resource ROLE=PATH` replaces a selected resource. A checkpoint without
`tokenizer.json` at its root that has one in `tokenizer-compat/` (Qwen4) takes `tokenizer.json` and
`tokenizer_config.json` from there. The chat template is `chat_template.jinja` at the root, else beside
the selected tokenizer, else the `chat_template` string of `tokenizer_config.json`; without any of them
conversion stops and asks for one:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

Conversion stops if the selected resources combine the Qwen3.5 vocabulary with a Qwen2 `Split`
pattern while `tokenizer_config.json` still declares the Qwen3.5 `pretokenize_regex`. The patterns
are not equivalent for some languages. The error asks for the base model's official tokenizer
files and shows how to replace both `tokenizer.json` and `tokenizer_config.json` using `--resource`.
This check runs after resource selection; the checkpoint's chat template and generation config
remain selected unless explicitly overridden. No tokenizer resources are automatically repaired.

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |
| Qwen4 | [qwen4.jinja](../tools/chat_templates/qwen4.jinja) (llama.cpp's, for a release without a template) | thinking on; effort `high`; closed-turn reasoning retained; compact `<think>…</think>` |

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

The default maximum file size is 32,000,000,000 bytes, including framing. Smaller artifacts remain
one file. Larger artifacts use an entry such as `models/my_qwen.ninfer` plus
`my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on in the same directory. Pass only the
entry path to NInfer and keep all its recorded parts together. `--max-file-bytes` changes the limit.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference. Conversion rejects missing logical
coverage, invalid source geometry, unsupported encodings and invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
