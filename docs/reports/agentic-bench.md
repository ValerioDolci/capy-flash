# Agentic coding bench

What the models capy-flash serves get done on real work, next to Claude models as fixed reference points. This page
collects the bench results of October to December 2026 in one place. Speed is in the
[speed report](capy-flash-v0.16.6-speed-report.pdf); this page is about whether the patch is right.

## The bench in short

- **Tasks.** 9 real regressions from the private history of this engine (C++/CUDA): performance cliffs, numeric drift,
  a bug that shows up only on WSL2 with two GPUs. For each one the code is checked out right before the fix and the
  agent gets a bug report with symptom, numbers and logs, and no hint about where to look. The tasks are not
  published: they would stop being useful.
- **Runs.** 3 runs per task per configuration, 80 steps and 40 minutes at most. The agent works in a sandbox with no
  network and no CUDA toolchain, so it cannot build or run anything: it has to reason from the code.
- **Agents.** Claude models run in Claude Code. Local models run in OpenCode 1.19.3 or in pi 1.7.0, as stated in each
  table. Through a bridge into Claude Code a local model did worse (one task, one run: 0.36 against 0.92 in OpenCode),
  so each side runs in its own agent.
- **Score.** Every patch is scored blind by Claude Opus 5, which sees the bug report, the code, the real fix labelled
  as "one valid solution, not the only one" and the compiler output, and gives 1 / 0.75 / 0.5 / 0.25 / 0. A patch that
  does not compile is capped at 0.25; a run without a patch scores 0. The score of a configuration is the mean per
  task, then the mean over the 9 tasks. An automatic score built from the real fix (right files and functions, patch
  precision, checks on the code) is kept as a control: on the 314 patches of October it correlates with the judge at
  r = 0.77.

## How much to trust a difference

Nine tasks are few. Measured on two identical series of 27 runs (same model, same settings):

- the spread between runs of the same task is 0.27;
- two identical configurations differ by up to ±0.15 (95 %);
- a difference has to be about 0.21 to be told from noise, and ±0.05 would need about 26 runs per task.

The intervals in the tables are 95 % bootstrap intervals over tasks and runs, about ±0.2. Differences under 0.15 are
within what two identical configurations show.

## Models (October 2026)

Local models on 2x RTX 5070 Ti 16 GB, Ryzen 9 9900X, 96 GB DDR5, runs of 20-21 October (Flash-Next NVFP4 on
capy-flash v0.7). Tokens include reasoning. Tokens and minutes per task are the mean over the 9 tasks of each task's
median.

| Model | Agent | Score | Tokens per task | Minutes per task |
|---|---|---|---|---|
| Claude Opus 5.5 | Claude Code | 0.74 | 16k | 3 |
| Claude Sonnet 5.5 | Claude Code | 0.58 | 8k | 1 |
| Qwen3.8-Flash-Next NVFP4 | OpenCode | 0.50 | 53k | 10 |
| Qwen3.8-Flash-Next, 64 GB edition (GSQ-RCO experts) | OpenCode | 0.48 | 53k | 9 |
| Claude Haiku 5.5 | Claude Code | 0.47 | 45k | 4 |
| Qwen3.8-27B 3-bit | OpenCode | 0.39 | 111k | 18 |
| Qwen3.8-27B NVFP4 | OpenCode | 0.34 | 81k | 13 |
| Claude Sonnet 5 | Claude Code | 0.28 | 43k | 8 |
| Claude Sonnet 4.5 | Claude Code | 0.19 | 15k | 6 |
| Claude Haiku 4.5 | Claude Code | 0.13 | 23k | 4 |
| Gemma 4 26B-A4B, thinking on (llama.cpp) | OpenCode | 0.07 | 33k | 5 |

Paired on the same tasks: Opus 5.5 − Sonnet 5.5 +0.16 (P 0.96), Flash-Next − 27B +0.16 (P 0.92), Sonnet 5.5 −
Flash-Next +0.08 (P 0.74), Flash-Next − Haiku 5.5 +0.03 (P 0.64). Gemma 4 26B with thinking off, one run per task,
edited no file.

### What 3 bits did

| | Score, 3-bit − NVFP4 | Tokens per task, 3-bit / NVFP4 |
|---|---|---|
| Flash-Next (64 GB edition: GSQ-RCO experts, the rest as the NVFP4 edition) | −0.02 | x1.03 [0.89-1.19] |
| Qwen3.8-27B | +0.05 | x1.40 [1.25-1.59] |
| Qwen3.8-27B, 3-bit rerun on v0.7.4 | −0.07 | x1.30 [1.09-1.53] |

On the October runs the score does not move. The 27B at 3 bits uses 40 % more tokens for the same score, and took 18
minutes per task instead of 13: about two thirds of the difference came from the 3-bit prefill of that build (907
against 2,407 tok/s), one third from the extra tokens; it decodes faster (153 against 132 tok/s). Patches that do not
compile: Flash-Next 5 of 24 at 3 bits against 1 of 25, the 27B 2 of 16 against 4 of 20. The 27B 3-bit rerun on v0.7.4
changed four things at once (engine build, chat template, KV size, two requests at a time) and scored 0.27
[0.09-0.46], −0.07 against NVFP4 (P 0.22) and −0.12 against the October 3-bit run (P 0.07); 6 of its 17 patches do
not compile.

## Agent: pi against OpenCode (November 2026)

Same models and the same thinking setting. The OpenCode runs are October's (v0.7), the pi runs are on v0.16.4, so
the engine version changes together with the agent.

| Model | OpenCode | pi | pi − OpenCode | Tokens per task (OpenCode → pi) |
|---|---|---|---|---|
| Qwen3.8-Flash-Next NVFP4 | 0.50 [0.32-0.69] | 0.54 [0.31-0.77] | +0.04 [−0.08; +0.15] | 53k → 61k |
| Qwen3.8-27B NVFP4 | 0.34 [0.14-0.56] | 0.46 [0.28-0.66] | +0.12 [−0.05; +0.28], P 0.93 | 81k → 71k |

## Inkling 2 Mini (November 2026)

Inkling 2 Mini NVFP4 on capy-flash, 2x RTX 5070 Ti. With OpenCode it ran at the template's default effort (0.9); with
pi the effort is the one in the table, at temperature 0.8, so the OpenCode and pi rows are not a clean comparison of
agents for this model. LoopCD is contrastive decoding between the loop passes
([arXiv 2610.02185](https://arxiv.org/abs/2610.02185)), `--loopcd adaptive`. The adapters are
[`harness-hub/Inkling-2-Mini-pi-adapted-preview`](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted-preview)
(LoRA) and [`nokeepai/Inkling-2-Mini-Prime`](https://huggingface.co/nokeepai/Inkling-2-Mini-Prime) (fine-tune).
Tokens per task as in the October table.

| Agent | Effort | LoopCD (ω_max) | Weights | Score [95 %] | Runs without a patch | Patches that do not compile | Tokens per task |
|---|---|---|---|---|---|---|---|
| OpenCode | 0.9 | off | base | 0.22 [0.06-0.42] | 13 of 27 | 2 of 14 | 68k |
| OpenCode | 0.9 | 0.3 | base | 0.38 [0.20-0.56] | 6 of 27 | 6 of 21 | 50k |
| pi | none | off | base | 0.26 [0.08-0.45] | 12 of 27 | 0 of 15 | 50k |
| pi | none | off | pi LoRA | 0.30 [0.17-0.43] | 7 of 27 | 3 of 20 | 33k |
| pi | none | off | Prime | 0.36 [0.20-0.53] | 6 of 27 | 2 of 21 | 32k |
| pi | none | 0.5 | base | 0.39 [0.25-0.53] | 3 of 27 | 3 of 24 | 23k |
| pi | none | 0.5 | pi LoRA | 0.38 [0.21-0.56] | 4 of 27 | 4 of 23 | 17k |
| pi | none | 0.5 | Prime | 0.31 [0.19-0.44] | 3 of 27 | 5 of 24 | 15k |
| **pi** | **0.7** | **0.5** | **base** | **0.44 [0.27-0.60]** | 3 of 27 | 2 of 24 | 30k |
| pi | 0.99 | 0.5 | base | 0.31 [0.13-0.54] | 10 of 27 | 1 of 17 | 57k |
| pi | 0.99, second series | 0.5 | base | 0.31 [0.16-0.49] | 7 of 27 | 5 of 20 | 49k |

The OpenCode rows ran on v0.16.0 and on the LoopCD development build, the pi rows on v0.16.6 with `--spec auto`. The
second 0.99 series was sent as effort "high", which the engine served at 0.99, so it repeats the first; the two are
the identical series of [How much to trust a difference](#how-much-to-trust-a-difference). What the paired
differences say (none of them excludes zero at 95 %):

- **LoopCD** is the largest gain: +0.13 on pi ([−0.08; +0.32], P 0.89) and +0.16 on OpenCode. Without it Inkling
  reaches the code to fix in every run (at step 6 on pi and 8 on OpenCode, median) and then keeps reading: 12 (pi) and 13 (OpenCode)
  runs of 27 end without a patch. With it those runs become 3 on pi and 6 on OpenCode, and tokens per task halve on pi
  (50k → 23k). More of its patches fail to compile (pi 3 of 24 against 0 of 15, OpenCode 6 of 21 against 2 of 14).
- **Prime** +0.10 (P 0.89) and the **pi LoRA** +0.04 (P 0.68) over the base model. On top of LoopCD neither adds to
  the score (against LoopCD alone: LoRA −0.01, Prime −0.07); they cut tokens per task further (23k → 17k and 15k).
- **Effort.** 0.7 scores 0.44 with 30k tokens and 5.5 minutes per task, the highest score measured for Inkling (the
  27B NVFP4 on pi: 0.46; Claude Haiku 5.5 in October: 0.47). From 0.7 to 0.99 the score drops by 0.12 ([−0.26; +0.02],
  P(>0) 0.05), tokens per task go from 30k to 57k and the runs without a patch from 3 to 10 of 27. "none" is 0.05
  below 0.7 (P 0.74).

## Qwen4-35B-A3B (December 2026)

Qwen4-35B-A3B NVFP4 on capy-flash v0.17.0, the release artifact (routed experts in NVFP4 with BF16 activations) served
text only with `--profile 35b-a3b`, 2x RTX 5070 Ti, runs of 4 December. Effort and temperature are not sent, so the
chat template's default thinking applies with both agents. Both agents ran on the same build, so the two rows compare
agents and nothing else. Tokens and minutes per task as in the October table.

| Agent | Score [95 %] | Runs without a patch | Patches that do not compile | Tokens per task | Minutes per task |
|---|---|---|---|---|---|
| OpenCode | 0.41 [0.19-0.64] | 10 of 27 | 0 of 17 | 101k | 8 |
| pi | 0.31 [0.16-0.48] | 8 of 27 | 3 of 19 | 49k | 4 |

Paired on the same tasks:

- **Against the other local models.** On OpenCode: −0.09 against Flash-Next NVFP4 (P(>0) 0.15), +0.07 against the
  27B NVFP4 (P 0.80), +0.03 against Inkling 2 Mini with LoopCD (P 0.59); −0.07 against Claude Haiku 5.5 (P 0.14). On
  pi: −0.22 against Flash-Next NVFP4 ([−0.44; −0.04], P 0.01, the only one of these differences that excludes zero)
  and −0.15 against the 27B NVFP4 (P 0.10).
- **pi against OpenCode**: −0.09 ([−0.31; +0.09], P(>0) 0.19). It is the only model that does not score higher on pi
  (Flash-Next +0.04, 27B +0.12). The automatic score does not see the drop (0.37 on pi, 0.36 on OpenCode). On pi it
  uses half the tokens and half the time per task and leaves fewer runs without a patch, and 3 of its patches do not
  compile.
- **Where the OpenCode runs go.** Of the 10 runs without a patch, 7 use up the 80 steps, 2 reach the 32k-token limit
  of a response while still reasoning, and 1 stops to ask for confirmation. Reasoning is 88 % of the tokens
  (Flash-Next 83 %). The first edit comes at step 44, median (Flash-Next 35), and 67 % of the runs edit a file at
  least once (Flash-Next 96 %). The patches it does write match Flash-Next's: right file in 15 of 17, patch
  precision 0.72 (Flash-Next 0.72).

## Per task

Judge score, mean of 3 runs. With 3 runs the possible values are multiples of 1/12.

| Configuration | b6 | c3 | c5 | c6 | d3 | d4 | e2 | e3 | e4 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Opus 5.5 | 0.83 | 0.75 | 0.58 | 0.75 | 0.75 | 0.67 | 1.00 | 0.50 | 0.83 | 0.74 |
| Sonnet 5.5 | 0.50 | 0.50 | 0.50 | 0.58 | 0.67 | 0.92 | 0.33 | 0.50 | 0.75 | 0.58 |
| Flash-Next NVFP4, pi | 1.00 | 0.25 | 0.08 | 0.00 | 0.75 | 0.67 | 1.00 | 0.50 | 0.58 | 0.54 |
| Flash-Next NVFP4, OpenCode | 0.75 | 0.25 | 0.33 | 0.00 | 0.58 | 0.50 | 1.00 | 0.50 | 0.58 | 0.50 |
| Flash-Next 64 GB edition, OpenCode | 1.00 | 0.25 | 0.25 | 0.00 | 0.58 | 0.50 | 0.75 | 0.50 | 0.50 | 0.48 |
| Haiku 5.5 | 0.50 | 0.75 | 0.25 | 0.17 | 0.50 | 0.50 | 1.00 | 0.42 | 0.17 | 0.47 |
| 27B NVFP4, pi | 0.50 | 0.92 | 0.50 | 0.08 | 0.42 | 0.67 | 0.67 | 0.33 | 0.08 | 0.46 |
| Inkling 2 Mini, pi, LoopCD, effort 0.7 | 0.67 | 0.25 | 0.25 | 0.00 | 0.67 | 0.50 | 0.83 | 0.50 | 0.25 | 0.44 |
| Qwen4-35B-A3B, OpenCode | 0.67 | 0.67 | 0.00 | 0.00 | 0.42 | 0.50 | 1.00 | 0.33 | 0.08 | 0.41 |
| 27B 3-bit, OpenCode | 1.00 | 0.92 | 0.33 | 0.00 | 0.17 | 0.50 | 0.42 | 0.17 | 0.00 | 0.39 |
| Inkling 2 Mini, pi, LoopCD, effort none | 0.50 | 0.25 | 0.25 | 0.08 | 0.67 | 0.50 | 0.42 | 0.58 | 0.25 | 0.39 |
| 27B NVFP4, OpenCode | 0.67 | 0.67 | 0.17 | 0.00 | 0.17 | 0.67 | 0.67 | 0.08 | 0.00 | 0.34 |
| Qwen4-35B-A3B, pi | 0.58 | 0.25 | 0.00 | 0.17 | 0.50 | 0.50 | 0.33 | 0.50 | 0.00 | 0.31 |
| Sonnet 5 | 0.50 | 0.25 | 0.33 | 0.08 | 0.50 | 0.42 | 0.00 | 0.33 | 0.08 | 0.28 |
| Inkling 2 Mini, pi, effort none | 0.50 | 0.25 | 0.00 | 0.00 | 0.00 | 0.50 | 0.83 | 0.25 | 0.00 | 0.26 |
| Inkling 2 Mini, OpenCode | 0.67 | 0.25 | 0.00 | 0.00 | 0.00 | 0.42 | 0.58 | 0.08 | 0.00 | 0.22 |
| Sonnet 4.5 | 0.42 | 0.08 | 0.17 | 0.17 | 0.08 | 0.42 | 0.08 | 0.25 | 0.08 | 0.19 |
| Haiku 4.5 | 0.08 | 0.08 | 0.00 | 0.08 | 0.00 | 0.50 | 0.08 | 0.17 | 0.17 | 0.13 |
| Gemma 4 26B, thinking on | 0.25 | 0.00 | 0.00 | 0.00 | 0.08 | 0.33 | 0.00 | 0.00 | 0.00 | 0.07 |

c6 scores above 0.17 only with Opus 5.5 and Sonnet 5.5. c5 is the noisiest task (spread between runs 0.43 on the
October automatic score).

## Limits

- 9 tasks from one codebase in one domain (GPU inference), bug reports written in Italian. This is how models do on
  our work, not a general ranking, and the absolute scale is not comparable with public benchmarks.
- Different agents for Claude and for the local models, and for Inkling different efforts between OpenCode and pi.
- The judge is a Claude model. The automatic score is there to check it (r = 0.77), but it is still a limit.
- No builds or tests in the sandbox: this measures diagnosis and patching from reading code, not the full
  edit-build-test loop. Patches are compiled afterwards, only to apply the 0.25 cap.
- The runs span engine builds from October (v0.7) to v0.17.0 (December); the bench measures the model and its
  settings, not the engine's speed.
