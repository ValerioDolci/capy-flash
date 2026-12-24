# AGENTS.md

These rules apply to the whole repository.

## Objective and scope

Complete the user's explicit deliverable within the applicable product and external contracts.
Choose a coherent solution with functional and numerical correctness, clear ownership, strong
architecture, and maximum performance at the requested scope. Do not sacrifice these goals to
reduce the diff or implementation effort. Evaluate complexity, maintenance cost, and verification
risk as engineering tradeoffs, not reasons to retain a known inferior design.

Before substantial work, identify the deliverable and its completion conditions. Work is relevant
when it completes that deliverable, preserves an applicable contract, resolves a material
uncertainty, or checks a realistic regression. A necessary redesign is in scope; unrelated cleanup,
hardening, compatibility, and benchmark campaigns are not. Address incidental findings when they
block the outcome or are inseparable from the selected implementation.

For implementation tasks, record the user's requirements, promised work, affected implementations
and routes, and the quality dimensions to be evaluated before judging results. For comparative
claims, also identify the baseline, workloads, metrics, aggregation method, and acceptance criteria.
Keep this accounting current as the task develops. Explain justified changes and preserve the
earlier findings; never narrow the scope or change the criteria after seeing unfavorable results
to make the task appear successful. This accounting may live in the working conversation or
existing task artifacts; it does not require a new permanent planning document.

For analysis or design, deliver the explanation or design. For diagnosis, establish the cause and
supporting evidence; implement a fix when requested. For implementation, complete the selected
design across its affected implementations, callers, tests, tools, and active documentation.

Requests for analysis or proposals for review do not authorize applying them;
implementation authorization must cover that same scope.

The current product and architecture govern ordinary work. An explicit task may change them;
update the affected contracts and implementation together instead of treating the current design
as an immutable prohibition. Skills provide task-specific methods, not additional deliverables or
approval requirements beyond the user's instructions and the actual execution environment.

## Product and architecture

capy-flash is a C++/CUDA inference engine built on NInfer (ninfer-tp2, renamed at v0.5.0) for two
16 GB `sm_120a` boards without P2P, tensor-parallel (`--tp 2`). It serves six models of four families
through the same Engine:

| Family (`src/models/`) | Models | Reference |
|---|---|---|
| `qwen3_5` | Qwen3.8-27B (`Qwen3_5ForCausalLM`), dense; Qwen3.8-Flash-Next (`Qwen4ExpForCausalLM`): NVFP4 routed experts in page-locked host RAM, missing experts computed on the CPU with AVX-512 VNNI or AVX2 (chosen at run time), n-gram (PLE) table read from disk; Qwen4-35B-A3B (`Qwen4ExpForCausalLM`), experts on the GPUs | `docs/maintainer/qwen3_5-model.md`, `qwen4-exp-model.md` |
| `inkling2` | Inkling 2 Mini, experts on the GPUs | `docs/maintainer/inkling2-model.md` |
| `mistral5` | NemoChonk Nano (`Mistral5ForCausalLM`), routed experts in host RAM | `docs/maintainer/mistral5-model.md` |
| `glimmer` | Muse Glimmer 1.5, dense | `docs/maintainer/glimmer-model.md` |

It is tuned on 2x RTX 5070 Ti, Ryzen 9 9900X, 96 GB DDR5. `--profile NAME`
(`src/serve/serve_profiles.cpp`) is the tested serving configuration of the Qwen models and Muse
Glimmer; the launchers of Inkling 2 Mini and NemoChonk Nano (`tools/release/`) pass their flags.

Generation uses one resident model, startup-fixed concurrency (up to eight requests on `qwen3_5` and
`mistral5`, sixteen on `inkling2` and `glimmer`; one in most profiles), bounded FIFO ingress, no
active-request preemption, and one compact decode batch per round.
One GPU (`--tp 1`) remains supported for the models that fit it.
Generation and offline CausalScoring use the same public `.ninfer` Engine route. Delivered
capabilities and commands are documented in `README.md`, the product guides, and executable
`--help`. New mathematical architectures, execution platforms, large-scale/preemptive continuous
batching, and priority/QoS require an explicit product change. Another training instance or mixture
of existing representations does not require a checkpoint-specific execution registration.

This is a local, single-owner project with trusted local models, generated artifacts, and
local workflow. Do not derive requirements from a different deployment or trust model.

Keep these ownership boundaries visible when selecting a design:

- v3 `.ninfer` is the only C++ product artifact; CLI, serving, and inference benchmarks use the public
  Engine. capy-flash has no Python model-inference route or installed/exported C++ SDK.
- Core owns physical primitives and raw transfers; artifact owns generic framing and
  materialization; Ops own closed mathematical and state-transition implementations.
- Models own fixed mathematics, config interpretation, logical parameter binding, frontend
  semantics and finite execution composition. Immutable Model data owns selected weights and
  resources; native Parameters supply the actual operands to planning and Program execution.
  Program owns mutable state, workspace, context stores and CUDA Graphs. Programs share no mutable
  state or device allocation. The Programs with paged KV share the code of the context store
  (`src/models/context/`): its rules are written once, and a family supplies only the hooks of
  `ContextStore`.
- Converter recipes choose sources, formats, packing and per-input activation permissions. The
  loader validates, uploads and binds the stored representation. Native preparation, resource
  queries and execution enforce actual Op support; there is no whole-artifact capability registry.
- Runtime owns common execution contracts and Engine publication policy; product/serving own input
  acquisition and protocol translation. Model code does not acquire media or own transport.

Detailed model/runtime responsibilities and source ownership are defined in
[Engine architecture](docs/maintainer/engine-architecture.md). Read the relevant boundary before
changing it. Prefer explicit implementations for supported architectures: each family writes out its
own mathematics. The Engine reaches a family through one interface (`runtime::EngineFamily`), chosen
once at startup from the table in `src/models/families.cpp`; what families do identically is composed
from `src/models/{context,frontend,lanes,vision}` and `src/text`. Do not introduce generic model graphs, base
classes for a family's mathematics, plugin discovery or self-registration, string-driven execution,
hidden device allocation, runtime weight repacking, or placeholders for hypothetical targets without a
product requirement.

## Change consistency

Project-owned APIs, CLIs, Python tools, fixtures, reports, formats, and documentation do not preserve
backward compatibility. When replacing behavior, remove superseded aliases, fallbacks, transition
branches, and their tests within the affected contract. Leave unrelated paths alone.
The rules in [`CONTRIBUTING.md`](CONTRIBUTING.md) (one fast path, ratchets) apply to agents too.

Advertised OpenAI and Anthropic protocol behavior is an external contract. Changes update the
affected schema tests and serving documentation together.

Keep stable requirements in their existing active reference. Temporary plans are useful only for
active work; remove them when completed or abandoned. Maintain one current authority rather than
parallel `final`, `v2`, or `new-design` documents.

## Verification and completion

Select evidence to support the changed behavior and material claims. Tests should protect supported
observable behavior, mathematical or state semantics, and realistic regressions, including plausible
boundary failures that have not occurred yet. Avoid tests that merely mirror implementation,
freeze private file/class organization, or increase coverage numbers.

For numerical changes, identify represented public inputs, the independent mathematical oracle,
semantic cast/quantization/state boundaries, output criteria, and relevant real model shapes. Each
floating-point Op uses a naive FP32/FP64 oracle; exact transforms/codecs use an exact oracle. Packed
inputs are independently decoded with their stored scales. Qualify production routes directly
against that oracle, not another kernel or plausible model output. Private arithmetic need not
reproduce unfused materializations unless an intermediate is an observable semantic boundary.
[Op development](docs/maintainer/op-development.md) defines the full qualification contract.

Measure performance at the claimed scope. An Op microbenchmark establishes an Op result, not an
end-to-end improvement. Use whole-inference profiling when an in-scope end-to-end attribution is
unresolved; use kernel profiling when an identified kernel question can change the decision. Reuse
applicable evidence and stop collecting once the relevant alternatives can be distinguished.

Choose the affected checks, rather than running this table as a checklist:

| Change | Typical evidence |
|---|---|
| Documentation | affected links/references and `git diff --check` |
| C++ runtime/API | affected build targets and behavioral tests |
| Python tooling | Python 3.11 `py_compile` and affected tests |
| Artifact framing/binding/conversion | affected contract tests; real artifact when semantics require it |
| CUDA mathematics | independent oracle at relevant shapes and route boundaries |
| Memory or lifetime | affected execution; sanitizer for a concrete lifetime question |
| Performance | measurement at the claimed scope; profiling only for unresolved attribution |
| Serving | affected schema tests and observable request/stream behavior |

A change that can alter generated tokens (kernels, quantization, routing, expert placement, sampling,
prefill chunking, speculative decoding) falls in one of three cases before release; say which applies:

- **Bit-identical**, proved by exact comparison of the produced values: no model-level check.
- **Same precision, different bits**: the weights, activations, accumulators and exchanged values keep
  their formats, and the bits change only through the order of the operations or where they run
  (summation order, chunking or tiling, one or two GPUs, which experts are resident). A light
  model-level check: the first 330 GSM8K and the first 252 MMLU-Pro questions against the recorded
  reference, paired per question (McNemar).
- **Lower precision**: fewer bits in weights, activations, accumulators or exchanged values (for
  example an int8 all-reduce payload, int8 activations, FP16 accumulation). The full check: GSM8K
  (1,319 questions) and MMLU-Pro (1,008 questions), paired per question, not only a perplexity or a
  smoke prompt. Such a change stays opt-in, off by default, with its measured loss documented.

Record the target, relevant hardware/toolchain, workload or command, and summarized result needed
to interpret a material claim. Hashes, clean worktrees, full command transcripts, raw report
inventories, and exact probabilistic outputs are not default requirements. Use exact comparison for
exact outputs, and appropriate numerical or behavioral criteria otherwise. State checks that could
not run and their implications.

## Reporting and completion

Selective reporting and evidence gaming are prohibited, even when every disclosed
statement is individually true. For every implementation task:

1. Cover the entire agreed deliverable, its completion status, and all affected or
   evaluated dimensions: behavior, numerical semantics, interfaces, architecture,
   performance, resources, and maintenance. Distinguish completed, incomplete, and
   unverified work; never describe an unmeasured aspect as unchanged.

2. Put favorable and unfavorable findings in the final reply itself, including
   regressions, costs, rejected approaches, failures subsequently fixed, unresolved
   issues, and verification gaps. Explain their disposition. Group repetition
   without hiding distinct problems or exceptions. Small or unexplained adverse
   results must remain visible; attachments cannot substitute for disclosure.

3. Make comparisons representative and comparable. State the baseline, workload,
   conditions, metrics, coverage, outcome distribution, worst changes, and exceptions.
   Distinguish new capability, fallback replacement, and improvement to an optimized
   implementation. Keep claims within the measured scope; neither a best case nor
   an average may stand in for the full results.

4. Apply the same evidence standard to gains and regressions. Label uncertainty;
   do not dismiss slowdowns as noise without evidence. Explain changes to scope,
   baselines, methods, or acceptance criteria and preserve earlier adverse findings.
   Never change these choices to manufacture a favorable conclusion.

5. Reuse sufficient evidence. Additional or repeated checks must satisfy required
   verification, replace invalidated evidence, or resolve a concrete question that
   could change implementation or acceptance. Once the deliverable and acceptance
   conditions are satisfied, stop and report. Report review checks existing work
   and findings; it must not become a new audit, sweep, or reporting-tool project.
   Disclose remaining uncertainty without silently making it a new requirement.
   Disclosure does not excuse unmet completion conditions.

## Reference navigation

Read the authority relevant to the current decision; this is not a mandatory reading list.

| Decision | Entry point |
|---|---|
| Product capabilities and exact commands | `README.md`, executable `--help`; `docs/cli.md`, `docs/serving.md`, `docs/perplexity.md` |
| Execution, model/runtime ownership, scheduling, transactions, graphs | `docs/maintainer/engine-architecture.md` |
| A new model or model family: steps, files to touch, traps | `docs/maintainer/adding-a-model.md` |
| Context resources, checkpoints, replicas; physical KV | `docs/maintainer/resource-scheduling-and-context-cache.md`; `docs/maintainer/paged-kv-cache.md` |
| Artifact, layout, codec, conversion, or model mathematics | model/artifact references and conversion guide linked from `docs/README.md` |
| Op contracts, implementation ownership, numerical/performance qualification | `docs/maintainer/op-development.md` |
| Blocks shared by several models, their parameters, fused Ops | `docs/maintainer/block-specs.md` |
| Test/benchmark commands and published performance | `tests/README.md`, `bench/README.md`, `README.md` (Benchmarks) |
| In-tree C++ interface | `include/ninfer/engine.h`, `include/ninfer/types.h` |

[Documentation map](docs/README.md) routes to narrower authorities when needed.

## Local operations

Use `cmake --build <build-dir> -j` by default. Adjust parallelism when actual resource pressure
causes failures or interferes with the task, and briefly explain why.

Use a Python 3.11+ interpreter explicitly; check the version of the default `python3` before relying
on it. The local toolchain is CUDA 13.1 (`-DCMAKE_CUDA_ARCHITECTURES=120a`). The integration tests
read their artifacts from `NINFER_TEST_QWEN4_ARTIFACT` (a synthetic Flash-Next artifact,
`tools/capy_flash/make_test_artifact.sh`) and `NINFER_TEST_ARTIFACT` (a Qwen3.8-27B artifact); Inkling 2's from
the CMake paths `NINFER_TEST_INKLING2_SYNTH_ARTIFACT` and `NINFER_TEST_INKLING2_ARTIFACT`.
The full Flash-Next model pins 64.6 GiB of host RAM: run one such process at a time, and do not
build with many jobs while it is loaded.
Select model artifacts by explicit path, never glob order, modification time, or unqualified
“latest”. Source checkpoints and large artifacts are prerequisites; download or regenerate them
only when that work is in scope. Install or upgrade dependencies only when the task needs it.

Create commits only when requested. Subjects name the area and the change (`qwen4 PLE: ...`,
`serve: ...`). Run `pre-commit install` once: the hooks format the files a commit changes
(clang-format, ruff format) and check Python errors and spelling (ruff, typos), as CI does on pull requests. A commit written with AI
assistance says so in its trailer (`Co-Authored-By:`), and so does its pull request.
