# Changelog, v0.13.0 to v0.18.1

Newer versions are in the [README](../README.md#whats-new); every version has its
[release notes](https://github.com/ValerioDolci/capy-flash/releases).

**v0.18.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.18.1)): NemoChonk Nano on one
GPU, faster decode on two
- NemoChonk Nano on one 16 GB GPU and a 64 GB machine: `NINFER_DEVICES=0` makes its launcher serve on that GPU with
  smaller RAM caches; decode about 74 tok/s, 53.7 GiB of RAM in use at 131,072 tokens of context. `install.sh` and
  the app accept one GPU for it ([One GPU](../README.md#nemochonk-nano)).
- Two GPUs: the decode exchanges now prefetch the next weights into L2 while they wait, 141.8 → 143.9 tok/s (+1.5 %)
  with the launcher's flags, the same texts.

**v0.18.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.18.0)): NemoChonk Nano (Mistral 5
Nano)
- A new model family, `src/models/mistral5/`: NemoChonk Nano, Mistral 5 Nano (preview, 95.2B parameters, 6.7B active), on
  two 16 GB GPUs from the release's own weights, nothing requantized: `install.sh --model nemochonk-nano`, launcher
  `serve-nemochonk-nano.sh` ([its section](../README.md#nemochonk-nano)). The MXFP4 routed experts stay page-locked in RAM with a VRAM
  cache of the hot ones, and the CPU computes the others; MTP with one draft token over a draft shortlist.
- Decode 144.2 tok/s with its launcher's flags (one request, 8 prose prompts, 256-token answers), 254 tok/s in all
  with three requests at once (`--spec off`); prefill 5,900 tok/s on an 8,192-token prompt. GSM8K (first 330
  questions) 97.6 %, MMLU-Pro (first 252) 82.5 %.
- `--kv-ram-active` keeps its K/V in RAM, one copy for both GPUs, up to the model's 1,048,576 tokens.
- New artifact format `mxfp4_e2m1_g32_ue8m0` (the release's MXFP4 words), and the converter recipe `mistral5_nano`.
- A race in the BF16 and FP8 Linear on the TMA route (a stage released before its shared reads were ordered before
  the TMA refill) is fixed; it showed when other work ran beside the Linear on a second stream.

**v0.17.9** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.9)): images on Inkling 2 Mini,
a smaller engine
- Inkling 2 Mini reads images with `--vision`, off by default. `tools/capy_flash/add_vision.py --text <artifact> --out <dir>`
  adds the tower to the artifact you have (one 636.5 MB range request, not the 19.5 GB checkpoint). The tower's output is
  as close to FP64 as the reference's own; the prepared pixels are the reference processor's, bit for bit. Based on the
  branch of @chavdarb ([#154](https://github.com/ValerioDolci/capy-flash/issues/154)).
- The Vision code Qwen and Inkling share lives in `src/models/vision/`; Qwen's Vision path gives the same bits.
- `--max-prompt-vision-tokens N` caps the Vision tokens of one prompt (default 32,768), from
  [#152](https://github.com/ValerioDolci/capy-flash/issues/152).
- With `--turn-anchors 1`, clients that rewrite the last messages at every step reuse their prompt again.
- About 1,700 lines of engine code less, with the same kernels; tests and benchmarks link one shared library, so a full
  build takes 5.2 GB instead of 61 GB.

**v0.17.8** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.8)): faster prompts on
Qwen4-35B-A3B
- `--profile 35b-a3b` now prefills in the widest chunk that fits: `--prefill-chunk auto` tries 8192, 4096, 2048 and 1024
  tokens and keeps the widest whose plan fits the KV asked for; the startup `capacity` line names it. On two RTX 5070 Ti,
  8192 instead of 1024 prefills prompts of 8k to 114k tokens 16-27 % faster with the KV in VRAM and 31-38 % faster with
  `--kv-ram-active`, with the same greedy texts, for about 0.8 GiB more VRAM per card. Where 8192 does not fit (for
  instance `--kv-capacity auto` with eight requests and vision) the server takes a narrower chunk instead of refusing to
  start. An explicit `--prefill-chunk N` works as before; Flash-Next and Inkling 2 keep 1024.
- With chunks wider than 2048 tokens, Qwen4-35B-A3B's routed experts hand each 2048-column group to the exchange between
  the cards as soon as it is computed, so the exchange overlaps the rest of the chunk: 2.4-3.2 % faster prefill at 8192,
  same bits. From [#150](https://github.com/ValerioDolci/capy-flash/issues/150).
- The issue forms list Qwen4-35B-A3B and Inkling 2 Mini.

**v0.17.7** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.7)): no crash when page-locked
memory runs out during a prompt on two GPUs
- On two GPUs the exchange between the cards now page-locks all its host buffers at startup, sized for the widest prompt
  chunk and round, and never while serving. Before, a prompt that needed a wider buffer asked for a few MiB more, and on a
  system whose page-locked memory was used up (WSL2, [#149](https://github.com/ValerioDolci/capy-flash/issues/149)) the
  engine aborted in the middle of the prompt.
- If the memory is not there at startup, the server exits with a message that gives the size and the flag that lowers it
  (`--prefill-chunk`).
- It costs page-locked memory from the start: 66 MiB on the 27B with `--prefill-chunk 1024`, 122 MiB with its launcher's
  flags, 73 MiB on Inkling 2 Mini; Qwen4-35B-A3B and Flash-Next already reserved theirs. Tokens and speed as in v0.17.6.

**v0.17.6** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.6)): Qwen4-35B-A3B decodes
several requests together much faster
- `--round-columns N` (with `--spec mtp`, off by default) caps the tokens a decode round of several requests verifies: when
  a round would pass N, every request verifies fewer drafts, never less than one ([options](serving/options.md)).
  `--profile 35b-a3b` sets 8, so with `--max-concurrency` raised three to eight requests verify one draft each instead of
  three.
- Past eight tokens per round, the 35B's Q8 projections and hyper-connections now stay on fast kernels instead of falling
  back to slow general ones.
- On two RTX 5070 Ti with `--max-concurrency 8`: four requests 479 → 765 tok/s, eight 506 → 964
  ([measured](serving/capy-flash.md#profiles)). One request at a time, the profile's default, runs as in v0.17.5;
  with three or more requests greedy replies can differ where two tokens are almost tied (no loss on MMLU-Pro).
- A prompt resumed from the disk tier of the context cache now counts as reused, in `usage.cached_tokens` and as
  `disk_resumed_tokens` in the request log ([execution behavior](serving/execution.md)).

**v0.17.5** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.5)): a system prompt built in
layers is reused layer by layer, a repeated request decodes at full speed again, a full KV pool no longer stops the engine
- The end of each leading system/developer message is now a shared prefix of its own, and a cache breakpoint on a part
  before the last part of its message stays where it is instead of moving to the end of the turn, for OpenAI and
  Anthropic alike ([prompt caching](serving/prompt-caching.md)). Qwen4-35B-A3B on two RTX 5070 Ti, layers of 2k, 7k
  and 31k tokens with the shared slots full: a second chat with the first two layers in their own system messages
  starts after 0.06 s instead of 1.45 s. Storing a shared prefix when the slots are full no longer pauses the other
  requests for up to 2 s.
- The same request sent again decodes as fast as the first time (#147): v0.17.4 lost 5–6 % on the repetitions of short
  answers.
- When the GPU's KV pool runs out, the engine keeps running: new requests wait in the queue, and a text request whose
  pages were taken before its first token goes back to its place in the queue. Requests with images or video, or that
  cannot get their pages, fail alone with HTTP 429 `kv_cache_full` (Anthropic: 529); answers already running can still
  end early (`length`) ([execution behavior](serving/execution.md)).
- Requests with more than one leading system message or with a breakpoint inside a message now split their prefill
  at those points: same precision, different rounding (no loss on GSM8K and MMLU-Pro in our paired checks). Other
  requests run exactly as in v0.17.4.

**v0.17.4** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.4)): a new conversation
reuses the system prompt and tools another conversation already prefilled
- With the OpenAI APIs and no cache options, the engine now keeps the end of the leading system/developer messages and
  of the tool definitions as a shared prefix, so the next conversation that starts the same way skips that prefill
  ([prompt caching](serving/prompt-caching.md)). Qwen4-35B-A3B on two RTX 5070 Ti, a 42,903-token system prompt:
  first answer token 6.6 s → 0.17–0.25 s from the second conversation on, with the same reply as a cold start.
- Requests with a system message or tools now split their prefill at the end of that block: same precision, different
  rounding, so greedy texts can differ from v0.17.3 (no change on GSM8K in our paired check). Requests without them run
  exactly as before.

**v0.17.3** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.3)): room for the answer
after a long thinking, an option that keeps chosen scripts out of the replies, clear startup errors
- A reply that starts in thinking with no thinking budget now closes its thinking 8,000 tokens before its output limit
  (`--answer-reserve N`, on by default; `--no-answer-reserve` turns it off), so it ends with an answer instead of
  running out inside its reasoning. On Qwen4-35B-A3B, 62 MMLU-Pro questions at `max_tokens` 3,072: replies with no
  answer 5 → 0, correct 47 → 50; the replies that end their thinking earlier are the same token for token.
- `--mask-scripts cjk` (off by default) keeps Chinese, Japanese kana and Korean out of the replies of the Qwen models;
  other groups: `cyrillic`, `armenian`, `hebrew`, `arabic`, `indic`, `thai-lao`, `non-latin`
  ([masked scripts](serving/options.md#masked-scripts)). No measurable cost on any of the four production models;
  not for users who write those languages.
- DFlash2 runs with `--no-cuda-graph` (it stopped at warmup); a `--max-concurrency` whose KV does not fit names the
  concurrency and the context that do; a start at the planner's exact VRAM limit no longer dies in CUDA graph
  instantiation: the plan keeps a measured 24 MiB free and counts the draft-shortlist rows of the second GPU.
- The Qwen4 frontend oracle checks the order of tool results against the official encoder and chat template.

**7 December 2026** (no new engine): Qwen4-35B-A3B's MTP update
- Qwen retrained the MTP layer of Qwen4-35B-A3B and left the other weights unchanged. The artifact on Hugging Face
  carries the new layer: decode 362 → 421 tok/s on our greedy gate, and on ~4k-token prompts code 371 → 469 and JSON
  with a schema 406 → 508 tok/s, with the same text. `tools/capy_flash/update_mtp.py` updates a copy downloaded before in
  place, downloading only the MTP layer (0.48 GB) ([details](../README.md#qwen4-35b-a3b)).
- The repository also has the MTP draft head's token shortlist, which the engine reads from beside the artifact:
  decode 420 → 447 tok/s, the same text ([details](../README.md#qwen4-35b-a3b)).

**v0.17.2** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.2)): Qwen4-35B-A3B loads its
experts without copying them into RAM
- The expert banks (17.3 GiB) are mapped from the artifact and copied to the GPUs through the page cache instead of being
  read into RAM first (#142, chocofoxy): the server peaks at 2.7 GiB of anonymous memory while loading instead of
  20.0 GiB, and is ready in 4.9 s instead of 8.6 s with the artifact in the page cache. Four streams read the banks
  ahead of the copies, so a start with the artifact on disk takes 8.4 s (8.1 s before).
- `--max-concurrency` above 8 on a Qwen model stops the start before the weights load; the startup line reads the KV
  pool as shared by the requests (`pages 4,096 of 16,384 (max-concurrency x max-context)`), and the docs give the
  ceilings: 8 on the Qwen models, 16 on Inkling 2 Mini (#140).
- Every model runs the same machine code as v0.17.1.

**v0.17.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.1)): Qwen tool calls are read
as the official Qwen parsers read them
- Complete tool calls followed by stray closing tags, by text glued to them or by a call that does not parse are kept,
  and the rest is dropped; a parameter written twice keeps its last value. Such replies were returned as text, and
  an agent took them for its final answer: 5 of 81 runs of Qwen4-35B-A3B on our agentic coding bench, in three
  configurations, ended that way.
  The rule holds for every Qwen model ([rules](serving/chat-completions.md)).
- `install.sh --dir` with a relative path makes a working `current` link (#139, megakilo).
- Every model runs the same machine code as v0.17.0.

**v0.17.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.0)): Qwen4-35B-A3B on two
16 GB GPUs, images included; dense Qwen4 ready for the 27B
- Qwen4-35B-A3B runs with every routed expert resident on the two GPUs (`--profile 35b-a3b`, `serve-qwen4-35b.sh`,
  `install.sh --model qwen4-35b`), from the artifact
  [`Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash) (42.8 GB), or
  the official BF16 weights converted on the CPU with the recipe `qwen3_8_flash_next_nvfp4_a16` (routed experts NVFP4
  with BF16 activations): 362 tok/s decode, KL divergence against BF16 0.095, images with `--vision`, up to
  1,048,576 tokens of context with `--kv-ram-active` ([details](../README.md#qwen4-35b-a3b)).
- The converter takes transformers' Qwen4 classes (dense and MoE); the frontend reads the Qwen4 release's tokenizer
  (`ignore_merges`, no normalizer) and its chat format (compact reasoning, tool calls, effort `xhigh`/`high`/`low`/`off`),
  with the prompt token ids of the release's reference encoder.
- The resident expert backend runs NVFP4 experts with BF16 activations (W4A16); the Vision tower runs at hidden size
  2048.
- Dense Qwen4, ready for the 27B: a QSA indexer of 1 to 16 heads of 128 or 256, rank-640 hyper-connections with a fused
  Q8 decode route, checked against the transformers implementation on synthetic checkpoints. `tools/ref_q4/day0.sh`
  checks a Qwen4 release before its weights are downloaded.
- `reasoning_effort: "off"` means `none` on every model. Qwen3.8-27B, Flash-Next and Inkling 2 Mini run the same
  machine code as v0.16.11, at the same speed.

**v0.16.11** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.11)): live statistics,
a context cache that keeps the active agent, reasoning effort per model, Flash-Next expert slots by measured demand
(all from Mici81)
- `GET /stats` (#134, #128) returns what the server is doing now and over the last hour, as one JSON object for a
  dashboard: rates, active and finished requests, KV, speculation, expert slots, GPU and CPU telemetry. No cost on
  decode on our four models.
- A private continuation nobody returns to now ages out of the context cache (#135), so it no longer outranks the
  conversation of an agent that is still working (#130: from a full prefill per turn to 98.8 % cached).
- Reasoning effort is resolved per model family (#138): Qwen3.8 renders the same prompts as before; Inkling 2 Mini gets
  `high` as 0.9 (it got 0.99) and accepts a number. `--default-reasoning-effort` sets the effort of requests that name
  none.
- Flash-Next divides its expert slots between the layers by per-layer demand curves from a public workload (#123,
  `bench/slot_curves/`): decode rounds 2.2-2.9 % shorter on the NVFP4 edition at the launcher's point, GSM8K unchanged.

**v0.16.10** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.10)): fixes an engine stop
in the context cache
- Qwen3.8-27B and Flash-Next could stop with `resource subtraction underflow in consumed source planned release` when a
  request reused part of a cached conversation while KV pressure evicted another cached entry that shared the pages
  beyond that point (#137). The admission plan now counts what those evictions leave to the reused conversation; the
  check itself stays.

**v0.16.9** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.9)): Inkling 2 Mini serves up
to 16 requests at a time
- `--max-concurrency 2` to `16` with `--no-prefix-reuse`, added after the artifact to the launcher (which still serves
  one request at a time with the prefix cache), decodes the active requests as one batch; each request's text is the
  one it gets alone. On 2 × RTX 5070 Ti with `--spec auto` and LoopCD: 180.6 tok/s for one request without the
  drafter, 270, 373, 473 and 551 tok/s in total for 2, 4, 8 and 16. The drafter proposes only while one request is
  decoding alone. The requests share one KV pool; each 4,096-token prefill block pauses the others for about 0.57 s.
- The engine core accepts up to 16 concurrent requests; Qwen3.8-27B and Flash-Next keep their limit of 8.

**v0.16.8** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.8)): faster Flash-Next NVFP4
prefill on long prompts; the message-gate tests pass with CUDA 13.4; the Vision tower for the 64 GB edition
- Flash-Next NVFP4 prefills in chunks of 32,768 columns instead of 16,384 (#120, Mici81): a slot-major expert pool lets a
  prompt borrow whole slots. On 2 × RTX 5070 Ti a cold 88k-token prompt prefills 3.8 % faster with the launcher's flags
  (7.3 % with those of #121); a ~31.6k-token prompt is unchanged (a single chunk waits for its n-gram table rows). On an
  RTX 5070 Ti + RTX 5080, +30 to +33 %. The text changes (more experts stay resident); GSM8K on a paired 161-question
  subset: the same score.
- The message gate's wide route also sums its norm's squares with explicit FMAs (#132, Mici81), so its test passes with
  CUDA 13.4 too; same machine code with 13.1.
- `tools/capy_flash/add_vision.py` (#133, Mici81) adds the Q8 Vision tower to the 64 GB edition: it fetches only the
  tower (0.45 GiB) and writes a new artifact beside the original.

**v0.16.7** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.7)): Flash-Next no longer
stops when several requests reuse their cached prompts at once; faster Flash-Next; `--spec auto` is Inkling 2 Mini's
default
- Several requests that each reuse a cached prompt no longer stop the engine with `std::bad_alloc` at admission when
  the device state pool is full (#129, Mici81): four 30-32k-token prompts sent again together with
  `--max-concurrency 4` stopped Flash-Next NVFP4 every time on v0.16.6 and are answered now.
- Flash-Next NVFP4 prefill reads each expert's gate/up weights once per call in the tp 2 column groups (#125, Mici81):
  a cold ~30k-token prompt +3.3 %, same bits. The expert cache's half-life is 128 tokens by default (#94, Mici81; was
  256, `--expert-half-life` sets it): Flash-Next decode −4.9 % ms per round on the NVFP4 edition and −1.0 % on the
  64 GB one; the experts kept on the GPUs change sooner, so the text changes (GSM8K on a paired 161-question subset:
  no significant difference).
- Inkling 2 Mini's launcher uses `--spec auto` (both drafters, chosen at every step); `NINFER_DRAFTER=1` keeps the DSpark
  drafter alone, `0` none.
- The message gate gives the same bits with any `nvcc` (#126): its routes write each sum of two products with explicit
  roundings (its wide-route test failed with CUDA 13.4).
- [Agentic coding bench](reports/agentic-bench.md): every result published so far on one page.

**v0.16.6** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.6)): Inkling 2 Mini gets a
second drafter, Inco's DFlash2, and `--spec auto`, opt-in; the launcher's default decodes as in v0.16.5
- `--spec dflash2` runs [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
  (Apache-2.0, not retrained, projections stored in 8 bits): a block drafter that proposes 7 tokens per forward and
  picks them with a candidate selector. The Hugging Face artifact now carries it beside the fine-tuned DSpark drafter
  (20.3 GB; the previous file stays as revision `ceb67a49`).
- `--spec auto --draft-tokens 3` (`NINFER_DRAFTER=auto`) keeps both and chooses at every step which one proposes, or
  none. On 2 × RTX 5070 Ti against the DSpark drafter, LoopCD off, on prompts of its tuning corpus: Italian
  +24 / +19 % (temperature 0 / sampled), English +14 / +14 %, code +8 to +18 %, long free writing +20 / +14 %; a technical
  explanation of a 4.5k-token text −1.9 %, agentic turns at 107-152k tokens +0.1 % (−2.2 % with LoopCD). On answers
  about long documents (documents also in that corpus, with another run prefix or length) it stays up to 11 % below
  the better of the two drafters, so the launcher keeps `--spec mtp` ([details](../README.md#inkling-2-mini)).
- Verification rounds of 2-4 tokens run their local attention in one launch (a round of 4 tokens −0.27 ms), same bits;
  `--embedding-host` also keeps DFlash2's selector codebooks (196 MiB) in host memory; `tools/inkling2_tune` retunes
  `--spec auto` in one command and checks it in six minutes.
- v0.16.5 serves the new artifact with `--spec mtp` and the same text, and v0.16.6 the previous one. Qwen3.8-Flash-Next
  and Qwen3.8-27B run the same machine code as v0.16.5 (kernel fingerprint: only Inkling's kernels changed); the 27B
  gate texts 60/60 and DFlash2 10/10, the coding-agent replay 24/24 and the waves of 8 concurrent requests identical.

**v0.16.5** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.5)): LoopCD for Inkling 2 Mini,
opt-in; without it the engine decodes as in v0.16.4
- LoopCD ([arXiv 2610.02185](https://arxiv.org/abs/2610.02185), no training): the last six layers and the output head
  also read the state after the first of the core's three passes, and each step's logits move away from that weaker
  prediction, z₃ + ω (z₃ − z₁) with ω = ω_max (1 − (p₁ − p₂)): strong only where the top two tokens are close.
  `NINFER_LOOPCD=1` in `capy-serve-inkling2-mini.sh` (`--loopcd adaptive`); ω_max 0.5, `NINFER_LOOPCD_OMEGA` /
  `--loopcd-omega` changes it ([details](../README.md#inkling-2-mini)).
- On our private 9-task coding-agent bench (3 runs per task, ω_max 0.3) the judge's score went from 0.22 to 0.38: it
  writes the fix in 21 of 27 runs instead of 15, but more of its patches do not compile (6 of 21 against 2 of 14), and
  the 95 % interval of the gain still includes no change.
- Cost: decode −16.5 % with the drafter, −11.5 % without, prefill −10 %; about 0.5 GiB more per GPU (at 253,952 tokens
  about 30 MiB stay free: with a display on one GPU, `NINFER_MAX_CONTEXT=229376`). It predicts existing text worse at
  every strength, but the text it writes is not worse: on translation (FLORES-200 Italian↔English, 400 sentences plus
  45 hard ones; COMET; ω_max 0.5) quality is unchanged within noise.
- Same text with and without the drafter; CUDA Graphs and prefix reuse work with it. Existing kernels unchanged (2 new
  ones); the 27B gate texts and the coding-agent replay are identical to v0.16.4's.

**v0.16.4** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.4)): adaptive draft windows for MTP
and DFlash2, a streaming fix for benchmark clients; the defaults decode as in v0.16.3
- The adaptive MTP window (`--adaptive-draft N`, off by default) no longer loses on agent work
  ([PR #119](https://github.com/ValerioDolci/capy-flash/pull/119) by @Mici81, with three follow-up fixes). On the 64 GB
  Flash-Next edition, 2 × RTX 5070 Ti, against MTP 3: a 53-turn agent replay −3.7 % → +0.1 %, a recorded 43-turn
  coding-agent session +0.6 %, JSON +11-19 %, a code edit returned whole +22 %, quoting +14 %.
- `--adaptive-draft N` also works with DFlash2 on the 27B ([PR #115](https://github.com/ValerioDolci/capy-flash/pull/115)
  by @Mici81): JSON +23 %, a code edit +37 %, conversation unchanged, but −2.4 % on the agent session, so `--profile 27b`
  keeps 7 fixed drafts. Fixed on the way: with `--adaptive-draft` and two or more requests in a round, presence and
  frequency penalties counted the wrong tokens.
- Streamed Chat Completions send the assistant-role chunk with the first token, as OpenAI, vLLM and llama.cpp do. Clients
  that time the first chunk (llama-benchy) measured the request's admission instead of the prompt: 479k tok/s instead of
  8.5k on a 24k-token prompt. During a long prompt the stream sends `: keep-alive` comments.
- The converter stops on Qwen3.5-family checkpoints whose `tokenizer.json` was resaved by transformers 5 with the Qwen2
  pre-tokenizer pattern, and shows the two `--resource` overrides
  ([PR #118](https://github.com/ValerioDolci/capy-flash/pull/118) by @nnraiden).
- Same machine code as v0.16.3 (no kernel source changed); without the new flags the gate's texts are identical.

**v0.16.3** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.3)): Inkling 2 Mini decodes up to
1.9× and prefills up to 3.6× faster than v0.16.0, with the same weights; nothing changes for the Qwen models
- Same precision as before: the checkpoint's NVFP4 and MXFP8 experts as released, dense weights in BF16, KV cache and
  activations at 16 bits. Only the engine changed (the order of some sums, and some partial sums in FP16 or BF16, checked
  against the reference with the exact weights).
- Decode without the drafter 127.5 → 204.5 tok/s on a short prompt (a decode step takes 4.87 ms: reading the weights at the
  cards' 896 GB/s is now 65 % of the step, from 40 %). With the drafter, after a 4k-token prompt: writing code 230 → 308,
  an essay 149 → 205; summarizing a 130k-token document 73 → 140.
- Prefill 5,032 → 8,209 tok/s at 4k tokens, 2,522 → 6,610 at 99k, 1,413 → 5,078 at 247k.
- How: every selected expert is split across the two GPUs by its intermediate size (both cards read half of each, none
  waits for the other); wider expert kernels at prefill (128 × 128 tiles, 4-bit weights decoded in registers); a
  FlashAttention-2-style prefill attention; decode attention in one launch that reads the paged keys once; batched
  gates and router; dense weights prefetched into L2 next to the small kernels; prefill exchanges between the cards in
  BF16 and overlapped with compute by halves, as on the 27B.
- `capy-serve-inkling2-mini.sh` uses 4096-token prefill blocks and `--embedding-host` (the token embedding in one pinned
  host copy, identical results): the same 253,952-token context, prefill 6-13 % faster than with 2048-token blocks.
- The drafter now stays on up to 245,760 tokens of context (it stopped at 98,304): +12 % at 130k and +9 % at 196k
  over decoding without it.
- Quality: against the reference with the checkpoint's exact weights, the KL of the generated tokens is 0.99×
  v0.16.2's; over a 13k-token document the prompt's per-token KL and NLL move less than two valid prefill block sizes
  already make them move. The text can differ from v0.16.2 where two tokens are nearly tied.
- Qwen3.8-Flash-Next and Qwen3.8-27B run the same machine code as v0.16.2 (kernel fingerprint: only Inkling's kernels
  changed).

**v0.16.2** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.2)): the 27B decodes with
DFlash2 by default, prompt lookup on the one-GPU 27B
- `--profile 27b` (`serve-tp2.sh`) decodes with DFlash2 (7 drafts) when the artifact carries the DFlash2 drafter: the new
  file `qwen3_8_27b_quasar_nvfp4_dflash2.ninfer` (19.2 GB, the one `install.sh --model 27b` downloads; same weights plus
  the drafter). On 2 × RTX 5070 Ti against v0.16.1 (MTP 3), same weights: conversation +53 %, JSON +67 %, a code edit
  returned whole +98 %, quoting from 30K tokens +54 %, a 53-turn agent replay +14 %; an Italian essay −7 %. The 17.4 GB
  file without the drafter keeps MTP.
- Prompt lookup and an adaptive MTP draft window in one draft policy, `--prompt-lookup` and `--adaptive-draft N`, off by
  default ([PR #113](https://github.com/ValerioDolci/capy-flash/pull/113) by @Mici81). `--profile 27b-16gb` turns prompt
  lookup on: code edit +59 %, quoting +60 %, JSON +10 %, conversation, prose and the agent replay unchanged (one RTX 5070 Ti).
  On Flash-Next both are slower on the agent replay (adaptive window −4 %), so its profiles keep them off.

**v0.16.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.1)), six pull requests; same
tokens except the prompts of the 64 GB Flash-Next edition
- `POST /unload` and `POST /load` free the GPUs for another program and bring the model back without restarting the
  server (`--unload-endpoints`, `--idle-unload-seconds`, `--load-min-free-mib`, all off by default;
  [PR #116](https://github.com/ValerioDolci/capy-flash/pull/116) by @Mici81, [#95](https://github.com/ValerioDolci/capy-flash/issues/95)).
  Flash-Next on 2 × RTX 5070 Ti: unload 0.7 s, load 5-6 s with the host weights kept, about 0.4 GB left per card;
  the text after a reload is the same.
- 64 GB Flash-Next edition: the grouped gate/up GEMM of the prompt accumulates in FP16: prompts +1.8 % at 54k and
  +1.6 % at 114k tokens, perplexity +0.02 % (within noise); the greedy text of this edition changes
  ([PR #100](https://github.com/ValerioDolci/capy-flash/pull/100) by @Mici81).
- The 27B's exchanges launch with v0.14.1's four-range prefetch argument again: decode −0.11 % / −0.33 % ms per round
  (NVFP4 / 3-bit), same tokens ([PR #112](https://github.com/ValerioDolci/capy-flash/pull/112) by @Mici81).
- No more "CUDA Graph update rejected" line at every Flash-Next start, same tokens
  ([PR #111](https://github.com/ValerioDolci/capy-flash/pull/111) by @Mici81); an explicit `NINFER_HOST_MOE_CPUS` list
  now decides the GGUF gate/up work items ([PR #110](https://github.com/ValerioDolci/capy-flash/pull/110) by @Mici81).
- Second step of the native Windows build ([#43](https://github.com/ValerioDolci/capy-flash/issues/43)): TMA descriptors
  as kernel parameters under MSVC; Linux builds the same machine code
  ([PR #114](https://github.com/ValerioDolci/capy-flash/pull/114) by @mirifiuto135-debug).

**v0.16.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.16.0)), a third model; nothing
changes for the Qwen models
- **Inkling 2 Mini** on two 16 GB GPUs: chat, streaming, tool calls and thinking budgets over the OpenAI and
  Anthropic endpoints, from the original checkpoint without requantizing: its NVFP4 and MXFP8 experts as published,
  dense weights in BF16 ([details](../README.md#inkling-2-mini)). Text only, up to sixteen requests decoded together.
- Speculative decoding for Inkling 2 Mini with the checkpoint's DSpark drafter (`--spec mtp --draft-tokens 3`,
  on in `capy-serve-inkling2-mini.sh`, `NINFER_DRAFTER=0` turns it off; the artifact needs `--components text,mtp`): greedy and sampled requests, the same text as without
  the drafter. Speed at temperature 0: 149.0 tok/s against 127.5 on a short prompt, 166.6 against 112.8 at 12,800
  tokens of context; beyond 98,304 tokens of context the engine takes ordinary steps by itself.
- Qwen3.8-Flash-Next and Qwen3.8-27B run the same kernels as v0.15.1 (kernel fingerprint: none changed, none
  removed); same tokens as v0.15.1: the 27B gate texts 60/60 and DFlash2 10/10 identical, golden ids and
  perplexity identical, the coding-agent replay 24/24 and a wave of 8 concurrent requests identical.

**v0.15.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.15.1)), two pull requests; same tokens
- GGUF expert dots in AVX-VNNI on AVX2 CPUs that have it (Intel since Alder Lake), same bits: decode +0.6 to +1.0 % on an
  i9-14900KF ([PR #105](https://github.com/ValerioDolci/capy-flash/pull/105) by @Mici81). CPUs with AVX-512 keep their kernels.
- First step of the native Windows build ([#43](https://github.com/ValerioDolci/capy-flash/issues/43)): the sources compile
  with MSVC, no OS code yet, so Windows does not build on its own; Linux builds the same machine code
  ([PR #106](https://github.com/ValerioDolci/capy-flash/pull/106) by @mirifiuto135-debug).

**v0.15.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.15.0)), faster Flash-Next prompts and seven pull requests by @Mici81; the 27B's tokens are unchanged, Flash-Next's greedy text can differ
- Flash-Next on one GPU: 16,384-token prompt chunks with the expert streaming ring in the elastic columns the KV is not
  using (a cold 15k prompt 2,656 → 4,678 tokens/s); after long conversations fill the KV, chunks fall back to 8,192.
- Flash-Next at two GPUs: more of the prompt overlaps (PLE gather, sliced mixer exchange, equal-width chunks, earlier
  expert copies) and the QSA block selection runs on FP16 tensor cores ([PR #98](https://github.com/ValerioDolci/capy-flash/pull/98),
  [PR #102](https://github.com/ValerioDolci/capy-flash/pull/102)): +18 % at 15k, +24 % at 54k, +25 % at 114k (NVFP4).
- MTP verification at any width from 1 to 16 gives a token the same bits, so `--draft-tokens` 3, 4 and 5 give the same
  text, and wider rounds cost less. Pull requests [#89](https://github.com/ValerioDolci/capy-flash/pull/89), [#90](https://github.com/ValerioDolci/capy-flash/pull/90),
  [#92](https://github.com/ValerioDolci/capy-flash/pull/92), [#99](https://github.com/ValerioDolci/capy-flash/pull/99) and [#104](https://github.com/ValerioDolci/capy-flash/pull/104), same bits.

**v0.14.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.14.1)), a fix and two pull requests by @Mici81; same tokens
- Flash-Next with MTP no longer stops the server when the same prompt comes back a third time and its draft frontier
  ends on a KV page boundary (the trim of a shared full page is a no-op again, as for idle conversations).
- Flash-Next Q6 output head at tp 2 on a 32x8 tile for 2-8 columns ([PR #88](https://github.com/ValerioDolci/capy-flash/pull/88))
  and a 4-way set-associative QSA staging cache ([PR #91](https://github.com/ValerioDolci/capy-flash/pull/91)); same bits.

**v0.14.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.14.0)), a cleanup release; same speed, greedy text can differ from v0.13.3
- Two-GPU 27B keeps the active conversation in its context cache: coding-agent replay 303-337 s → 109 s, prefix reuse
  53-58 % → 90 %.
- Greedy text no longer depends on the cache's history; the 27B with MTP gives the same text at any `--draft-tokens`
  (1-5) and with `--spec off`.
- `--profile flash-next-multi` for two or three clients at once; `--no-endpoint-reuse`.
- Environment variables become options (`--expert-cpus`, `--expert-exclusive-layers`, `--gguf-hybrid-cost`,
  `--kv-ram-region-tokens`, `--kv-ram-cache-blocks`, `--q8-a8`, `--attn-pv-f16acc`, `--tp-ar-payload`); twelve variables
  that selected internal alternatives are gone (ignored without a warning, list in the release notes).
- The code every model runs is reorganised (Text forward, kernel route families, CPU experts in `src/ops/host_moe`);
  `ctest -L cpu` runs the tests that need no GPU.

**v0.13.3** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.13.3)), five pull requests by @Mici81, same tokens
- Two-GPU prefill of the 64 GB edition +3-5 %: each 8192-column group of a prompt chunk goes to the other GPU as soon
  as it is enqueued ([PR #80](https://github.com/ValerioDolci/capy-flash/pull/80)).
- With a model loaded and idle, the CPU expert service checks for work every 10 ms after a quiet second, so the CPU can
  rest (package 31 W to 23 W on a Ryzen 9 9900X) ([PR #84](https://github.com/ValerioDolci/capy-flash/pull/84)).
- The disk tier saves and resumes conversations with images ([PR #82](https://github.com/ValerioDolci/capy-flash/pull/82)),
  and `--reasoning-close-retry` works on prompts with images ([PR #83](https://github.com/ValerioDolci/capy-flash/pull/83)).
- Opt-in IQ3 decoder for hybrid Intel CPUs without AVX-512 ([PR #85](https://github.com/ValerioDolci/capy-flash/pull/85)).
- `--host-pinned-max-gib` (and the WSL2 fallback) can change the tokens on long prompts; the docs said otherwise ([#81](https://github.com/ValerioDolci/capy-flash/issues/81)).

**v0.13.2** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.13.2))
- Coding agents run without error answers (checked with Claude Code 2.1, OpenCode 1.19 and Codex CLI 0.169): an image
  or a PDF sent to a model without Vision reaches it as a line of text instead of a 400 that blocked the
  conversation; image `detail` `low`/`high` and Claude Code's `thinking.display: "updates"` are accepted; a request
  with no output limit gets the rest of the context (it was 8,192 tokens); a context overflow reads `prompt is too
  long: N tokens > M maximum`; every error answer gets a log line with its request id. Same tokens.

**v0.13.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.13.1))
- Faster prefill for the 64 GB edition, same tokens: the grouped GGUF expert kernels use all four warp schedulers and
  8192-column pieces ([PR #78](https://github.com/ValerioDolci/capy-flash/pull/78) by @Mici81), and the widest prompt
  chunk is 32768 where it fits ([PR #79](https://github.com/ValerioDolci/capy-flash/pull/79) by @Mici81). Cold prefill
  of a 200k-token prompt: +8 % on two GPUs, +15 % on one. Flash-Next NVFP4 and the 27B are unchanged.

**v0.13.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.13.0))
- A cleanup release: at every default and profile the same tokens at the same speed as v0.12.0, with about 42,000
  fewer lines outside the new app (superseded A/B switches, code no route reached, duplicated helpers). 44
  diagnostic environment switches whose default was already served are gone; the list is in the release notes.
- `--rope-yarn-factor` now applies YaRN to every text RoPE path on every GPU, Flash-Next's QSA indexer and MTP layer
  included, as Hugging Face does; before, only the 27B on one GPU got it.
- Opt-in `NINFER_QWEN4_EXCLUSIVE_LAYERS=N` for the 64 GB edition next to a desktop on 64 GB of RAM
  ([PR #77](https://github.com/ValerioDolci/capy-flash/pull/77) by @Mici81); `--help` grouped by topic
  ([PR #76](https://github.com/ValerioDolci/capy-flash/pull/76) by @fantasyz).
- Corrected requirements: Flash-Next NVFP4 needs ~75 GiB of free RAM, the 64 GB edition 118 GB of disk.
- Internal server errors of the OpenAI-compatible routes always carry `"type": "server_error"`.
- **The capy-flash app, in alpha** ([app/](../app)): installs, starts, tunes and chats with the engine on Linux; a chat
  window for a remote server on a Mac.

Older releases: [GitHub releases](https://github.com/ValerioDolci/capy-flash/releases).
