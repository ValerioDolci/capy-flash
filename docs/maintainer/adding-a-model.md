# Adding a model

What to write, what to reuse and what proves each step right, in the order the steps are done. The
architecture behind it is in [Engine architecture](engine-architecture.md); the four families in the
tree are the examples: [`qwen3_5`](../../src/models/qwen3_5) (Qwen3.5 dense, Qwen4Exp),
[`inkling2`](../../src/models/inkling2), [`mistral5`](../../src/models/mistral5) and
[`glimmer`](../../src/models/glimmer). A new architecture is a change of product scope: agree on it
first ([CONTRIBUTING](../../CONTRIBUTING.md#project-scope-and-decisions)).

## Is it a new family?

| The model | Work |
|---|---|
| Another training of a supported architecture, or another mix of formats the Ops already run | none in C++: a recipe ([weight conversion](../weight-conversion.md)) and, if it is published, a profile |
| A supported architecture with new dimensions | the shapes of the Ops that dispatch by shape (`src/ops/linear/*/shapes/`, the `tp2/` shards), their tests, a recipe |
| Other mathematics: another block, attention, expert routing or cache state | a family of its own under `src/models/<family>/` |

A family is not a set of options on another family. Start from a copy of the closest one and change
the mathematics in it; move something to a shared directory only when two families need exactly the
same thing.

Closest family, by where the weights and the state live:

- everything on the GPUs, plain KV and small per-sequence state: `glimmer` (dense, context cache of several
  conversations) or `inkling2` (experts on the GPUs, the last conversation only). Their Programs
  implement the lane contract, [`lanes/program.h`](../../src/models/lanes/program.h).
- routed experts in host memory, Host and disk tiers of the context cache, KV leases: `mistral5`. Its
  Program derives from [`context/context_store.h`](../../src/models/context/context_store.h).

## What is shared and what the family writes

| Part | Shared | The family writes |
|---|---|---|
| Engine | the request loop, scheduling, constraints ([`runtime/engine/`](../../src/runtime/engine)); [`FamilyEngine`](../../src/runtime/engine/family_engine.h) over any `ModelInstance` | `start_engine` in `instance.cpp` |
| Startup | [`lanes/instance.h`](../../src/models/lanes/instance.h): `ModelInstance`, `construct_model`; [`lanes/options.h`](../../src/models/lanes/options.h); [`model_startup.h`](../../src/runtime/engine/model_startup.h) for a Program of its own | a `Startup`: the options it refuses, the load plan, its `LoadSummary` fields |
| Program | [`lanes/program.h`](../../src/models/lanes/program.h): the contract the Engine instantiates; [`no_shared_prefixes.h`](../../src/models/lanes/no_shared_prefixes.h) and [`root_pressure.h`](../../src/models/lanes/root_pressure.h): the answers of a Program that keeps the last conversation only | `ProgramFamily` (traits) and `ProgramImpl`: admission, prefill, decode, commit, what a checkpoint holds |
| Program with paged KV and StateImages | [`context/context_store.h`](../../src/models/context/context_store.h): the contract, request plans, pressure, transactions, page and StateImage stores, Host and disk tiers, constraint masks | a `ProgramImpl` derived from `ContextStore`: its hooks (the execution of the model) and its `FamilyTraits` |
| Frontend | [`frontend/chat_frontend.h`](../../src/models/frontend/chat_frontend.h): prompt preparation over the checkpoint's Jinja template, images, continuation, structured output; [`frontend/output_session.h`](../../src/models/frontend/output_session.h): stops, thinking budget, preview and commit | a `Dialect` (tokenizer, template rules, image tokens) and a `Turn` (how generated tokens read as reasoning, answer and tool calls) |
| Text | [`text/`](../../src/text): BPE, the o200k tokenizer, word splitting, Jinja, grammars, UTF-8 streaming | a tokenizer only if the checkpoint's is of another kind |
| Images | [`vision/`](../../src/models/vision): decoding, resizing, the media cache, placeholders, prefill sessions | the processor's geometry and normalization, the tower's forward |
| Mathematics | the Ops ([`include/ninfer/ops/`](../../include/ninfer/ops)), two-GPU transport and graphs ([`core/tp2`](../../src/core/tp2)) | config, weights, sharding, state, forward: explicit, in the family |

## The steps

`<f>` is the family's directory name.

### 1. Read the release

Write down, before any code: the config fields and what each one changes; the tensors with shapes
and formats; the state a sequence carries between tokens; the chat format and the tool-call syntax.
The weights are not needed: [`tools/ref_q4/release_probe.py`](../../tools/ref_q4/release_probe.py)
fetches the config, the tokenizer files and the safetensors headers of any repository and writes
them as a skeleton, sparse files with every real name, type and shape, on which the new converter can run.
Its report on the mapping is about Qwen4 releases only.

**Proof**: every tensor of the checkpoint has a place in the design, or a stated reason to be left out.

### 2. A reference outside the engine

A script written from the reference modeling code (Transformers, vLLM) that runs on the CPU and dumps
logits and layer outputs on fixed prompts: [`tools/ref_gl/`](../../tools/ref_gl),
[`tools/ref_ink/`](../../tools/ref_ink) and [`tools/ref_q4/`](../../tools/ref_q4) are the examples,
[`tf_compare.py`](../../tools/ref_q4/tf_compare.py) the comparison. It runs in high precision, and
again with the published runtime's own rounding (`floor` in
[`glref.py`](../../tools/ref_gl/glref.py)), with the rounding noise of a GPU drawn from three seeds:
the distance between the two is the noise an engine is allowed.

**Proof**: the acceptance thresholds, as multiples of that distance, are written before the engine
produces a number.

### 3. Converter and synthetic model

- `tools/convert/<f>.py`: `is_<f>` and `build_model`, the mapping from source tensors to logical
  parameters; `tools/convert/<f>_recipes.py`; a branch in
  [`tools/convert/__main__.py`](../../tools/convert/__main__.py) before the Qwen ones; the public recipe in
  [`official_recipes.py`](../../tools/convert/official_recipes.py) and in
  [weight conversion](../weight-conversion.md).
- `tools/ref_<x>/synthetic.py`: a checkpoint of a few layers with the real widths and vocabulary. It
  goes through the same recipe and loads in seconds: most GPU tests run on it.
- `tools/ref_<x>/check_conversion.py`: decodes the artifact's stored words and compares them with
  the checkpoint, without using the converter's code.

**Proof**: `check_conversion.py` finds no difference on the synthetic and on the released checkpoint.

### 4. Config, weights, loading, two-GPU placement

`config.{h,cpp}` (`is_<f>` on the artifact's directory, `parse_config`, which refuses every value the
forward does not implement), `weights.h` (logical names), `load/` (bindings and `shard_rule`),
`model.{h,cpp}`, `execution/parameters.{h,cpp}` (native operands per rank). What two GPUs need is in
[Two-GPU layer § 6](two-gpu-layer.md#6-adding-a-new-model-to-tp2).

**Proof**: a config test on the released config, a shard-map test over every logical parameter
(`ninfer_glimmer_shard_map_test`, CPU) and a loading test that compares every device parent byte for
byte with the slice taken on the host (`ninfer_glimmer_loading_tp{1,2}_test`).

### 5. Frontend

In `src/models/<f>/frontend/`:

- `tokenizer.h`: a type over [`text/o200k_tokenizer.h`](../../src/text/o200k_tokenizer.h) or
  [`text/bpe.h`](../../src/text/bpe.h) with the family's special tokens;
- `turn.{h,cpp}`: the `Turn` (concept `GeneratedTurn`), over the family's tool-call parser;
- `frontend.cpp`: the `Dialect` (concept `ChatDialect` in
  [`chat_frontend_impl.h`](../../src/models/frontend/chat_frontend_impl.h) lists what it must have) and the
  explicit instantiation of `ChatFrontend`; `frontend.h` declares it `extern`;
- `../chat_format.h`: the chat format's name and the reasoning efforts the template takes. Serving
  reads them from `LoadSummary`: there is nothing to add in `src/serve/`.

A checkpoint without a Jinja template builds its prompt in code, as `mistral5` does, and keeps the
shared output session.

**Proof**: fixtures written by the reference tokenizer, template and parser: the texts of
the fixture and thousands of random strings give the same ids, rendered chats are equal byte for byte
(system, tools, reasoning, multi-turn, images), and the parser reads the same calls when the output
arrives one token at a time and in groups (`ninfer_glimmer_frontend_test`,
`ninfer_glimmer_frontend_contract_test`, CPU).

### 6. The Ops that are missing

Look for an Op with the same mathematics first; a new one follows [Op development](op-development.md):
contract header, wrapper, launcher, kernel, test against an FP64 oracle, benchmark. A new width of a
Linear is a new shape file, not a new Op.

**Proof**: the oracle test at the model's shapes, on one and on two GPUs; several columns together
give the bits of each column alone where the contract says so, at 1, 2, 4, 8, 9, 16 and 17 columns.
The other models keep their kernels and their texts ([`tools/tp2/gate.sh`](../../tools/tp2/README.md)).

### 7. State and forward

`state/` (KV pages, rings, tails, with the bytes each takes per rank) and `execution/forward.{h,cpp}`,
with a driver below the Engine (`tests/models/<f>/<f>_tf_driver.cpp`) that runs teacher forcing
and writes the dumps of step 2.

**Proof**: on the synthetic model, two GPUs against one, prefill in blocks of 1, 7 and 16 against
token by token, four sequences together against each alone (`ninfer_glimmer_forward_*_tp2_test`). On
the released model, `tf_compare.py` within the thresholds of step 2, on short prompts and on one of
several thousand tokens.

### 8. Program, instance, registration

- `program/program.h`: the `ProgramFamily` traits; `program/program_impl.{h,cpp}`: the lanes;
  `program/program.cpp`: `plan_layout`, `make_program` and the instantiation of the contract;
  `program/runtime_types.h`. Start with one lane and no context cache: `NoSharedPrefixes` and
  `RootPressureSession` answer the rest of the contract. A Program over the context store has the
  hooks at the head of `ContextStore` instead of the traits.
- `instance.{h,cpp}`: the `Startup` and `start_engine`. Refuse every option the Program does not
  implement, with a message that names the flag to change; do not ignore one silently.
- the row in [`families.cpp`](../../src/models/families.cpp) and the name in `NINFER_MODEL_FAMILIES`.

**Proof**: greedy text through `ninfer-serve` equal to the driver's; where it differs from the
reference, the reference's own two best logits are closer than its noise. The decode graph gives the bits
of the eager step (`ninfer_glimmer_decode_graph_*_test`). The OpenAI and Anthropic endpoints answer,
streaming and not, with tools and a schema.

### 9. Several requests, context cache, drafts

One at a time, each with its test: lanes decoded together against each alone; a resumed
conversation against the same request from the root, with the same prefill blocks
(`ninfer_glimmer_prefix_reuse_*test`); speculative rounds against no drafts
(`ninfer_glimmer_spec_round_tp2_test`).

**Proof**: identical tokens, or a stated reason why the bits differ (another number of columns takes another
route) and the [quality check](../../AGENTS.md#verification-and-completion) that goes with it.

### 10. Speed

Profile by kernel name before changing anything, change one thing at a time, and compare builds
alternated (A B B A) with several server launches per arm. The rules are in
[CONTRIBUTING](../../CONTRIBUTING.md#rules-that-keep-the-code-small).

### 11. Quality and long context

Perplexity against the release in its own precision ([perplexity](../perplexity.md)), GSM8K and
MMLU-Pro paired per question ([`eval/`](../../eval/README.md)), and a fact hidden at several depths
of prompts up to the longest context the profile allows.

**Proof**: the paired differences and their intervals, published in the model's section of the README.

### 12. Release

The profile, the launcher and the pages in the table below, and `docs/maintainer/<f>-model.md`: scope
(supported and refused), mathematics, artifact, placement, state, rounding points and deviations from the reference,
how to validate a change.

## Files to touch outside the family

Always:

| File | Change |
|---|---|
| [`src/models/families.cpp`](../../src/models/families.cpp) | two includes and one row, above the Qwen row, which takes whatever is left |
| [`src/models/CMakeLists.txt`](../../src/models/CMakeLists.txt) | the directory's name in `NINFER_MODEL_FAMILIES`; the family's `sources.cmake` names its files |
| [`tests/CMakeLists.txt`](../../tests/CMakeLists.txt) | the include of `models/<f>/tests.cmake` |
| [`tests/cmake/TestLabels.cmake`](../../tests/cmake/TestLabels.cmake) | the tests that need no GPU |
| [`tools/convert/__main__.py`](../../tools/convert/__main__.py) | the import and the branch of the adapter |
| [`tools/convert/official_recipes.py`](../../tools/convert/official_recipes.py), [`docs/weight-conversion.md`](../weight-conversion.md) | the public recipe |

With new Ops:

| File | Change |
|---|---|
| [`src/ops/CMakeLists.txt`](../../src/ops/CMakeLists.txt) | the include of the Op family's `sources.cmake` |
| [`tests/ops/tests.cmake`](../../tests/ops/tests.cmake), [`bench/ops/benchmarks.cmake`](../../bench/ops/benchmarks.cmake) | the oracle tests and the benchmarks |

When the model is published:

| File | Change |
|---|---|
| [`src/serve/serve_profiles.cpp`](../../src/serve/serve_profiles.cpp) | one row: the tested configuration (`--profile`); help and errors list the table |
| [`tools/release/`](../../tools/release), [`install.sh`](../../install.sh) | the launcher, its line in `package.sh`, the `--model` name |
| [`app/capy_app/catalog.py`](../../app/capy_app/catalog.py), [`app/web/i18n.js`](../../app/web/i18n.js) | the model's entry and its note |
| [`README.md`](../../README.md), [`docs/README.md`](../README.md), [`docs/serving/capy-flash.md`](../serving/capy-flash.md), [`AGENTS.md`](../../AGENTS.md) | its section, its reference page, its profile, its name |

Nothing else: `src/runtime/`, `src/serve/` (the profile aside), `src/product/` and `apps/` do not name
a family in their code, and `tools/check_ratchets.py` refuses an include of a family's header outside
the family and `families.cpp`. If a model needs something there, it is a capability: add
it to `EngineOptions`, `LoadSummary` or the Program contract for every family, and let the families
without it refuse it. A help text that lists the models an option applies to is the one exception.

## Traps

Each of these has happened here.

| Trap | How it shows | What to do |
|---|---|---|
| `cudaMemcpy` from pageable memory returns before the data has arrived, and a kernel on another stream reads the old bytes | a wrong result once in a hundred runs | [`core/settled_copy.h`](../../src/core/settled_copy.h) |
| A wide tensor-core kernel releases a buffer before its reads are ordered | correct alone, wrong with two streams | a barrier before the release; test every new kernel with two streams at once |
| Two kernels with the same mangled name and different code: the linker keeps one | a shape works alone and breaks when another is linked | the shape in the kernel's name |
| A route limited to some number of columns: beyond it the precision or the kernel changes | right at one request, different or slow at nine | test 1, 2, 4, 8, 9, 16 and 17 columns; bound the rounds with `--round-columns` |
| A new width without its own kernel takes the generic route | one norm takes nine times what its own kernel takes | look for generic fallbacks first in the profile |
| Teacher forcing in wide blocks never runs the decode kernels | logits pass, generated text is wrong | also run it in blocks of 1 |
| A threshold chosen from a few cases | false alarms, or a gate moved after the data | measure the noise first, then fix the threshold |
| Near-ties in BF16 logits | acceptance of drafts or greedy text differs between equal implementations | compare with an FP32 head before looking for a bug |
| Routed experts in host memory: which side computes an expert depends on the cache | two runs of one build give two texts | compare with the residency frozen ([diagnostics](../capy-flash/diagnostics.md)) |
| A resumed conversation cut into other prefill blocks than the cold one | the cache looks wrong and is not | same block boundaries in both runs, or blocks of 16 |
| Both arms of a comparison run the same shared library | a difference of exactly zero | hash the binary and the library of each arm |
| Different flags in the two arms | a large gain or loss nobody can explain | the launcher's full command line beside every number |
| The same build at another speed after each start | a difference that no later request changes | several launches per arm |
| The gain of an Op read as the gain of the model | the model gains a third of the estimate | arms from two commits, measured end to end; attribute time by exact kernel name |
| The model, the reference and a build in RAM together | swap, then a machine that does not answer | one at a time; check the free memory first |
| A test that cannot fail | a broken variant passes | see every new test fail on a deliberate error |
