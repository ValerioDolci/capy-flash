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
  table; Qwen4-35B-A3B also in Temple Agent 3.2.0 and in Omega. Through a bridge into Claude Code a local model did worse (one task, one run: 0.36 against 0.92 in OpenCode),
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

Qwen4-35B-A3B NVFP4 on capy-flash, the release artifact (routed experts in NVFP4 with BF16 activations) served text
only with `--profile 35b-a3b`, 2x RTX 5070 Ti. Effort and temperature are not sent, so the chat template's default
thinking applies with every agent. The model and the 9 tasks are the same in every row; the agent changes. OpenCode
and pi ran on 4-5 December (v0.17.0 and v0.17.1, which give the same tokens), Temple Agent on 7 December (v0.17.1),
Omega (commit d8dd4cdd, `omega chat`, built from source) on 15 December on v0.17.8 with six runs at a time, the KV
cache in host RAM sized so that it never fills, no answer reserve (as on v0.17.0 and v0.17.1) and a 2-hour limit per
run: its minutes are not comparable with the other rows. Tokens and minutes per task as in the October table.

| Agent | Score [95 %] | Runs | Runs without a patch | Patches that do not compile | Mean score of the patches written | Tokens per task | Minutes per task |
|---|---|---|---|---|---|---|---|
| Omega | 0.47 [0.33-0.61] | 27 | 0 | 2 of 27 | 0.47 | 81k | – |
| Temple Agent | 0.42 [0.26-0.58] | 54 (2 sessions) | 6 | 3 of 48 | 0.47 | 68k | 6 |
| OpenCode, 1M context | 0.41 [0.19-0.62] | 27 | 9 | 1 of 18 | 0.61 | 108k | 4 |
| OpenCode | 0.32 [0.14-0.51] | 81 (3 sessions) | 39 | 2 of 42 | 0.61 | 93k | 7 |
| pi | 0.31 [0.16-0.48] | 27 | 8 | 3 of 19 | 0.45 | 49k | 4 |

- **1M context** (18-19 December, v0.18.0, the model's native context with the KV cache in host RAM, two runs at a
  time, 2-hour limit; minutes as total time divided by runs): +0.09 against the three 262k sessions ([−0.08; +0.26],
  P(>0) 0.85), with fewer runs without a patch (9 of 27 against 39 of 81) and more tokens per task (108k). One session.
- **Sessions.** Three OpenCode sessions of the same configuration scored 0.41, 0.25 and 0.30: one session can move
  by 0.16, more than its own interval suggests. Until 15 December this page showed only the first one (0.41).
- **Agents against OpenCode** (bootstrap over sessions, tasks and runs): Omega +0.15 [−0.02; +0.32] (P(>0) 0.96),
  Temple Agent +0.10 [−0.08; +0.27] (P 0.87), pi 0.00 [−0.21; +0.19]. None excludes zero; Omega is one session.
  The automatic score gives the same order: Omega 0.52, Temple Agent 0.46, pi 0.37, OpenCode 0.28-0.36 by session.
- **What changes is whether a patch gets written.** Temple Agent sends the model back to work when it stops without
  finishing; Omega's system prompt and a message at every step tell it to work autonomously, not to pause for
  confirmation and to verify the result. With OpenCode about half of the runs end without a patch; with Omega none
  does. The patches written are not better: 0.47 on Omega and Temple Agent, 0.61 on OpenCode.
- **Against the other models, paired on the same tasks** (OpenCode, three sessions): −0.18 against Flash-Next NVFP4
  ([−0.32; −0.06]), −0.15 against Claude Haiku 5.5 ([−0.29; −0.03]), −0.02 against the 27B NVFP4 (P(>0) 0.38),
  −0.06 against Inkling 2 Mini with LoopCD (P 0.23). On Omega: 0.00 against Haiku 5.5, −0.03 against Flash-Next
  NVFP4. On pi: −0.22 against Flash-Next NVFP4 ([−0.44; −0.04]) and −0.15 against the 27B NVFP4 (P 0.10).
- **Where the OpenCode runs go** (first session, 4 December). Of the 10 runs without a patch, 7 use up the 80 steps,
  2 reach the 32k-token limit of a response while still reasoning, and 1 stops to ask for confirmation. Reasoning is
  88 % of the tokens (Flash-Next 83 %). The first edit comes at step 44, median (Flash-Next 35), and 67 % of the runs
  edit a file at least once (Flash-Next 96 %). The patches it does write match Flash-Next's: right file in 15 of 17,
  patch precision 0.72 (Flash-Next 0.72).
- **Omega and the prefix cache.** At every step Omega replaces one or two system messages at the end of the prompt,
  so a new prompt does not extend the previous one. On a hybrid model the server resumes only from saved states, so
  most of the context was computed again at every step: prefix reuse 4.6 % (OpenCode 97 % on the same server). With
  `--turn-anchors 3 --max-long-anchors-per-continuation 3 --host-state-slots 24` it reached 45-51 %. For a model it
  does not know, Omega assumes a 128k context window. Both reported upstream
  ([#225](https://github.com/future-agi/omega/issues/225), [#226](https://github.com/future-agi/omega/issues/226)).

## Uncensored Qwen4-35B-A3B (December 2026)

Two community uncensored versions, converted with the release recipe (NVFP4 experts with BF16 activations), on
OpenCode, v0.17.8, 15 December, same server settings as the Omega row without the turn anchors. In the converted artifacts their weights differ
from the release only in layers 8-33 (output projections of attention and GDN, down projections of the routed
experts; OpenUncensored also the shared expert's), checked object by object.

| Model | Score [95 %] | Runs without a patch | Patches that do not compile | Mean score of the patches written | Tokens per task |
|---|---|---|---|---|---|
| OpenUncensored ([OpenUncensored/Qwen4-35B-A3B-Uncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored)) | 0.35 [0.14-0.58] | 11 of 27 | 0 of 16 | 0.59 | 78k |
| Heretic ([yanauto/Qwen4-35B-A3B-Heretic](https://huggingface.co/yanauto/Qwen4-35B-A3B-Heretic)) | 0.34 [0.11-0.59] | 12 of 27 | 1 of 15 | 0.62 | 94k |
| Release, OpenCode (above) | 0.32 [0.14-0.51] | 39 of 81 | 2 of 42 | 0.61 | 93k |

- **Against the release on OpenCode**: OpenUncensored +0.03 [−0.09; +0.19], Heretic +0.03 [−0.11; +0.16]. No
  difference shows at the resolution of the bench, and the way the runs go is the same.
- **Style.** OpenUncensored writes shorter responses (1,047 tokens on average, against 1,346 for Heretic and 1,623
  for the release in nine runs on the same server) and takes more, shorter steps: 81 % of its runs reach the 80-step
  limit (Heretic 67 %, release 56 %).

## NemoChonk Nano (December 2026)

NemoChonk Nano, the Mistral 5 Nano preview (95B parameters, 6.7B active), on capy-flash v0.18.0 with the release
artifact (Mistral's MXFP4 routed experts as released, BF16 activations), 2x RTX 5070 Ti, on three agents: OpenCode (18 December), pi and Temple Agent (night of 18-19 December). The
server ran the release launcher (MTP with one draft token over the draft shortlist, reasoning effort high, Mistral's
recommended sampling) with a 1M-token context per request and the KV cache in host RAM, three runs at a time and a
2-hour limit per run, the same for the three agents. Minutes per task are the total time of the session divided by the 27 runs. On the public
[basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) reference (Mistral's own vLLM serving,
491k tokens) the same weights and kernels give a mean KLD of 0.0025 and 98.4 % top-1 agreement.

| Model | Agent | Score [95 %] | Runs without a patch | Patches that do not compile | Mean score of the patches written | Tokens per task | Minutes per task |
|---|---|---|---|---|---|---|---|
| NemoChonk Nano | pi | 0.67 [0.52-0.81] | 0 of 27 | 1 of 27 | 0.69 | 46k | 6 |
| NemoChonk Nano | Temple Agent | 0.58 [0.43-0.74] | 0 of 27 | 0 of 27 | 0.58 | 39k | 5 |
| NemoChonk Nano | OpenCode | 0.56 [0.38-0.73] | 1 of 27 | 3 of 26 | 0.60 | 39k | 5 |

- **On pi** it is the highest local score on this bench: +0.13 against Flash-Next NVFP4 on pi ([−0.10; +0.38],
  P(>0) 0.85), +0.08 against Sonnet 5.5 ([−0.16; +0.32], P 0.74), −0.07 against Opus 5.5 ([−0.25; +0.07]), +0.19
  against Haiku 5.5 ([0.00; +0.38]), +0.11 against its own OpenCode row (P 0.90). It writes a patch in every run and
  is the first local configuration to score on c6 (0.75, the same as Opus 5.5); Temple Agent also gets c6 (0.67)
  with every patch compiling. Temple Agent against OpenCode: +0.03 ([−0.19; +0.22]).
- **OpenCode, against the other models, paired on the same tasks**: +0.06 against Flash-Next NVFP4 on OpenCode ([−0.11; +0.24],
  P(>0) 0.72), +0.02 against Flash-Next NVFP4 on pi ([−0.19; +0.25]), −0.03 against Sonnet 5.5 ([−0.28; +0.25]), +0.08
  against Haiku 5.5 (P 0.85), −0.19 against Opus 5.5 ([−0.36; −0.02]), +0.24 against Qwen4-35B-A3B on OpenCode
  ([+0.09; +0.40]). The highest score of a local model on this bench so far, but within noise of Flash-Next NVFP4;
  one session.
- **How it works, against Flash-Next NVFP4** (OpenCode and pi). It calls 2.4 tools per step (Flash-Next 1.0-1.1),
  reads about three times as much per step (13.5k characters of tool output against 5.0k and 4.2k) and reasons less
  per step (median 58 tokens against 148 and 133). It edits early: first edit at step 16.5, median (Flash-Next 38 and
  47.5), and reaches the 80-step limit in 6 of 27 runs (Flash-Next 11 and 20).
- **Where that helps and where it costs.** On c3 and c5 it scores 0.67 against 0.25-0.33 and 0.08-0.33; c5 is the same
  right patch in 3 of 3 runs. On c3 every Flash-Next run finds the cause and then changes CUDA stream priorities, which
  do not touch the copies; NemoChonk fixes the release path in 2 of 3. Deciding early costs on d3 (the same wrong fix in
  3 of 3 runs, 0.42 against 0.58-0.75), on e3 and e4, and on c6, where its three patches (230-680 lines) do not compile.
- **Context.** With a 131k context OpenCode compacted the conversation about every 7 steps (4 times per run, against
  0.4-0.7 for the other models at 262k) and the model kept reading the same files again, often without editing; those
  runs were discarded and the session was run at 1M, where no run compacted (longest 358k tokens).
- At the 80-step limit OpenCode's closing request ends with an assistant message, which the server refuses for
  Mistral 5 (6 runs): the patch is kept and the score does not change, but the final summary is missing.

## Muse Glimmer 1.5 (December 2026)

Muse Glimmer 1.5, Meta's dense 30B model, on capy-flash v0.19.0 with the release artifact (Meta's NVFP4 weights and
DFlash2 drafter as published), 2x RTX 5070 Ti, on OpenCode and pi (night of 19-20 December). The server ran the release
launcher (`--spec auto`, 786,432 tokens of context, the context cache on), reasoning effort high in every request and
the checkpoint's sampling (temperature 1.0, top_p 0.95, top_k 64), one run at a time, the same for the two agents.
Minutes per task are the total time of the session divided by the 27 runs.

| Model | Agent | Score [95 %] | Runs without a patch | Patches that do not compile | Mean score of the patches written | Tokens per task | Minutes per task |
|---|---|---|---|---|---|---|---|
| Muse Glimmer 1.5 | OpenCode | 0.65 [0.48-0.81] | 0 of 27 | 3 of 27 | 0.73 | 27k | 4.5 |
| Muse Glimmer 1.5 | pi | 0.62 [0.44-0.79] | 0 of 27 | 2 of 27 | 0.64 | 31k | 5.0 |

- **Against the other models, paired on the same tasks** (OpenCode row): +0.07 against Sonnet 5.5 ([−0.16; +0.27],
  P(>0) 0.72), −0.09 against Opus 5.5 ([−0.32; +0.12]), +0.18 against Haiku 5.5 ([−0.08; +0.41], P 0.91), −0.02
  against NemoChonk Nano on pi ([−0.21; +0.16]), +0.31 against the 27B NVFP4 on OpenCode ([+0.06; +0.54]) and +0.19
  against the 27B NVFP4 on pi ([−0.07; +0.41], P 0.93), the dense model of about the same size. The pi row: +0.04
  against Sonnet 5.5, −0.12 against Opus 5.5, −0.03 against its own OpenCode row ([−0.22; +0.19]). With NemoChonk Nano
  on pi, the highest local scores on this bench, within noise of each other and of Sonnet 5.5; one session.
- **How it works, against NemoChonk Nano on the same two agents.** About one tool call per step (1.2, NemoChonk
  1.8-2.4), less read per step (8.0-8.2k characters of tool output against 13.5-14.1k) and less reasoning per step
  (median 15 tokens on OpenCode and 35 on pi, against 58 and 68). It edits later (first edit at step 33-34, median,
  against 16.5-20) and less (9-12 edits per run against 17-19), and generates fewer tokens per task (27-31k against
  39-46k). No run compacted the conversation (largest prompt 164-170k tokens, median per run).
- **Where it scores and where it does not.** c5 0.83 with both agents and e3 0.75-0.83, the highest on this bench for
  those two tasks; c6 0.50 on OpenCode. Weak on c3 (0.25-0.42) and, on OpenCode, on e2 and e4: two of the three e2
  patches do not compile, so a task most configurations solve in every run scores 0.50. Without the cap for patches
  that do not compile the OpenCode row would be 0.73.
- **One run at a time.** In v0.19.0 the context cache serves one request at a time. Three runs at once without it
  re-prefilled the whole conversation at every turn: on a timed smoke run that would have taken at least 14.5 hours per
  agent, against 2.5 hours one at a time with the cache.

## Per task

Judge score, mean of 3 runs (9 for Qwen4-35B-A3B on OpenCode, 6 on Temple Agent). With 3 runs the possible values are
multiples of 1/12.

| Configuration | b6 | c3 | c5 | c6 | d3 | d4 | e2 | e3 | e4 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Opus 5.5 | 0.83 | 0.75 | 0.58 | 0.75 | 0.75 | 0.67 | 1.00 | 0.50 | 0.83 | 0.74 |
| NemoChonk Nano, pi | 0.83 | 0.50 | 0.75 | 0.75 | 0.67 | 0.50 | 1.00 | 0.67 | 0.33 | 0.67 |
| Muse Glimmer 1.5, OpenCode | 1.00 | 0.42 | 0.83 | 0.50 | 0.75 | 0.75 | 0.50 | 0.75 | 0.33 | 0.65 |
| Muse Glimmer 1.5, pi | 0.67 | 0.25 | 0.83 | 0.17 | 0.58 | 0.67 | 1.00 | 0.83 | 0.58 | 0.62 |
| Sonnet 5.5 | 0.50 | 0.50 | 0.50 | 0.58 | 0.67 | 0.92 | 0.33 | 0.50 | 0.75 | 0.58 |
| NemoChonk Nano, Temple Agent | 0.50 | 0.25 | 0.75 | 0.67 | 0.67 | 0.50 | 1.00 | 0.67 | 0.25 | 0.58 |
| NemoChonk Nano, OpenCode | 0.83 | 0.67 | 0.67 | 0.25 | 0.42 | 0.50 | 1.00 | 0.33 | 0.33 | 0.56 |
| Flash-Next NVFP4, pi | 1.00 | 0.25 | 0.08 | 0.00 | 0.75 | 0.67 | 1.00 | 0.50 | 0.58 | 0.54 |
| Flash-Next NVFP4, OpenCode | 0.75 | 0.25 | 0.33 | 0.00 | 0.58 | 0.50 | 1.00 | 0.50 | 0.58 | 0.50 |
| Flash-Next 64 GB edition, OpenCode | 1.00 | 0.25 | 0.25 | 0.00 | 0.58 | 0.50 | 0.75 | 0.50 | 0.50 | 0.48 |
| Haiku 5.5 | 0.50 | 0.75 | 0.25 | 0.17 | 0.50 | 0.50 | 1.00 | 0.42 | 0.17 | 0.47 |
| Qwen4-35B-A3B, Omega | 0.67 | 0.50 | 0.42 | 0.25 | 0.50 | 0.50 | 0.75 | 0.50 | 0.17 | 0.47 |
| 27B NVFP4, pi | 0.50 | 0.92 | 0.50 | 0.08 | 0.42 | 0.67 | 0.67 | 0.33 | 0.08 | 0.46 |
| Inkling 2 Mini, pi, LoopCD, effort 0.7 | 0.67 | 0.25 | 0.25 | 0.00 | 0.67 | 0.50 | 0.83 | 0.50 | 0.25 | 0.44 |
| Qwen4-35B-A3B, OpenCode, 1M context | 0.75 | 0.58 | 0.00 | 0.00 | 0.67 | 0.50 | 0.67 | 0.50 | 0.00 | 0.41 |
| Qwen4-35B-A3B, Temple Agent | 0.83 | 0.21 | 0.38 | 0.12 | 0.50 | 0.50 | 0.67 | 0.42 | 0.12 | 0.42 |
| 27B 3-bit, OpenCode | 1.00 | 0.92 | 0.33 | 0.00 | 0.17 | 0.50 | 0.42 | 0.17 | 0.00 | 0.39 |
| Inkling 2 Mini, pi, LoopCD, effort none | 0.50 | 0.25 | 0.25 | 0.08 | 0.67 | 0.50 | 0.42 | 0.58 | 0.25 | 0.39 |
| OpenUncensored Qwen4-35B-A3B, OpenCode | 0.58 | 0.50 | 0.00 | 0.00 | 0.42 | 0.50 | 1.00 | 0.17 | 0.00 | 0.35 |
| Heretic Qwen4-35B-A3B, OpenCode | 0.83 | 0.33 | 0.00 | 0.00 | 0.25 | 0.50 | 1.00 | 0.17 | 0.00 | 0.34 |
| 27B NVFP4, OpenCode | 0.67 | 0.67 | 0.17 | 0.00 | 0.17 | 0.67 | 0.67 | 0.08 | 0.00 | 0.34 |
| Qwen4-35B-A3B, OpenCode | 0.61 | 0.28 | 0.00 | 0.00 | 0.28 | 0.50 | 0.89 | 0.19 | 0.11 | 0.32 |
| Qwen4-35B-A3B, pi | 0.58 | 0.25 | 0.00 | 0.17 | 0.50 | 0.50 | 0.33 | 0.50 | 0.00 | 0.31 |
| Sonnet 5 | 0.50 | 0.25 | 0.33 | 0.08 | 0.50 | 0.42 | 0.00 | 0.33 | 0.08 | 0.28 |
| Inkling 2 Mini, pi, effort none | 0.50 | 0.25 | 0.00 | 0.00 | 0.00 | 0.50 | 0.83 | 0.25 | 0.00 | 0.26 |
| Inkling 2 Mini, OpenCode | 0.67 | 0.25 | 0.00 | 0.00 | 0.00 | 0.42 | 0.58 | 0.08 | 0.00 | 0.22 |
| Sonnet 4.5 | 0.42 | 0.08 | 0.17 | 0.17 | 0.08 | 0.42 | 0.08 | 0.25 | 0.08 | 0.19 |
| Haiku 4.5 | 0.08 | 0.08 | 0.00 | 0.08 | 0.00 | 0.50 | 0.08 | 0.17 | 0.17 | 0.13 |
| Gemma 4 26B, thinking on | 0.25 | 0.00 | 0.00 | 0.00 | 0.08 | 0.33 | 0.00 | 0.00 | 0.00 | 0.07 |

c6 scores above 0.17 only with Opus 5.5, Sonnet 5.5, Qwen4-35B-A3B on Omega, NemoChonk Nano (0.75 on pi, 0.67 on Temple Agent; on OpenCode its three c6 patches do not compile) and Muse Glimmer 1.5 on OpenCode (0.50). c5 is the noisiest task (spread between runs 0.43 on the
October automatic score).

## Limits

- 9 tasks from one codebase in one domain (GPU inference), bug reports written in Italian. This is how models do on
  our work, not a general ranking, and the absolute scale is not comparable with public benchmarks.
- Different agents for Claude and for the local models, and for Inkling different efforts between OpenCode and pi.
- The judge is a Claude model. The automatic score is there to check it (r = 0.77), but it is still a limit.
- No builds or tests in the sandbox: this measures diagnosis and patching from reading code, not the full
  edit-build-test loop. Patches are compiled afterwards, only to apply the 0.25 cap.
- The runs span engine builds from October (v0.7) to v0.19.0 (December); the bench measures the model and its
  settings, not the engine's speed. The Omega and uncensored rows ran six at a time, NemoChonk Nano three at a time
  and Qwen4-35B-A3B at 1M two at a time, both with a 1M context, the others one at a time.
- The Omega, uncensored, NemoChonk Nano, Muse Glimmer 1.5 and 1M rows are one session each; a single session can move by 0.16.
