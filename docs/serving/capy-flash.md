# capy-flash serving

capy-flash serves six models with the same `ninfer-serve` binary: **Qwen3.8-Flash-Next** (MoE; the routed
experts that do not fit in VRAM stay in host RAM and run on the CPU), the dense **Qwen3.8-27B**, on one or
two 16 GB `sm_120` boards, **Qwen4-35B-A3B** (MoE, every routed expert resident on two 16 GB boards, or part of them in RAM with one; Vision with `--vision`:
[Qwen4-35B-A3B](../../README.md#qwen4-35b-a3b)), **Inkling 2 Mini** (MoE, entirely on two 16 GB boards; the published artifact is text only, images with its tower added:
[On Inkling 2 Mini](#on-inkling-2-mini), [Vision](#vision)) and **NemoChonk Nano** (Mistral 5 Nano, MoE; its MXFP4
routed experts stay in host RAM with a VRAM cache of the hot ones on two 16 GB boards, the CPU computes the others; text
only: [On NemoChonk Nano](#on-nemochonk-nano)) and the dense **Muse Glimmer 1.5** (entirely on two 16 GB boards, with its
DFlash2 drafter; the published artifact is text only, images with its tower added:
[On Muse Glimmer 1.5](#on-muse-glimmer-15), [Vision](#vision)). The rest of this page is NInfer's general server
reference; this section is what is specific to capy-flash: launchers, profiles, RAM, chat template, CPU threads and
client setup.

## Launchers and profiles

`install.sh` downloads one Hugging Face repository per `--model` (the whole repository) and prints the
launcher command. The launchers ship in the release tarball (`tools/release/` in the source tree), add the
profile, the model id and the chat template, and append any extra flag you give them, which then wins over
the profile:

| `install.sh --model` | artifact repository | launcher | profile | GPUs |
|---|---|---|---|---|
| `flash-next` (default) | `Feyd89/Qwen3.8-Flash-Next-NVFP4-capy-flash` | `serve-flash-next.sh` | `flash-next` | 2 |
| `flash-next-64gb` | `Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash` | `serve-flash-next.sh` (install.sh adds `--host-kv-mib 1024 --host-state-slots 2`); `NINFER_DEVICES=0` for one GPU | `flash-next`; one GPU: `flash-next-1gpu` | 1 or 2 |
| `27b` | `Feyd89/Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer` | `serve-tp2.sh` | `27b` | 2 |
| `27b-16gb` | `Feyd89/Qwen3.8-27B-GSQ-3bit-capy-flash` | `serve-27b-16gb.sh` | `27b-16gb` | 1 |
| `qwen4-35b` | `Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash` | `serve-qwen4-35b.sh` (the artifact's chat template; `NINFER_CHAT_TEMPLATE` names another file) | `35b-a3b` | 2 |
| `nemochonk-nano` | `Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash` | `serve-nemochonk-nano.sh` (one request at a time, 131,072-token context, MTP with one to three drafts per round over the draft shortlist beside the artifact; [KV in RAM up to 1,048,576 tokens](#on-nemochonk-nano)) | none (flags in the launcher) | 2 (1 with `NINFER_DEVICES=0`) |
| `muse-glimmer` | `Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash` | `serve-muse-glimmer.sh` (one request at a time, BF16 KV, the artifact's DFlash2 drafter: a round of 7 drafts or an ordinary step, chosen for every step; `--spec off` after the artifact decodes without it, `--spec dflash2` drafts at every step; two ids in `NINFER_DEVICES`; [images](#vision) need an artifact with its tower and `--vision --vision-device 1`) | `muse-glimmer` | 2 |
| `inkling2-mini` | `Feyd89/Inkling-2-Mini-NVFP4-capy-flash` | `capy-serve-inkling2-mini.sh` (one request at a time; [images](#vision) need an artifact with its tower and `--vision --vision-device 1`, with which the launcher reserves a smaller context; both drafters (`--spec auto`), `NINFER_DRAFTER=1` the DSpark drafter alone, `NINFER_DRAFTER=0` none; `NINFER_LOOPCD=1` turns LoopCD on; `NINFER_DEVICES=0` = one 32 GB GPU, not verified) | none (flags in the launcher) | 2 |

RAM, disk and download size of each model: [Pick a model](../../README.md#pick-a-model).

Launcher environment (defaults in brackets): `NINFER_HOST` (`127.0.0.1`), `NINFER_PORT` (`8080`),
`NINFER_MAX_CONTEXT` (the profile's; `131072` for NemoChonk Nano, `253952` for Inkling, `229376` there with `NINFER_LOOPCD=1` and both drafters, with `NINFER_PREFILL_CHUNK` `4096`), `NINFER_MODEL_ID` (`capy-flash` for Flash-Next, `qwen3.8-27b`
for the 27B, `qwen4-35b-a3b` for Qwen4-35B-A3B, `inkling-2-mini` for Inkling, `nemochonk-nano` for NemoChonk Nano,
`muse-glimmer-1.5` for Muse Glimmer 1.5),
`NINFER_DEVICES` (`0,1`; `serve-flash-next.sh` switches to `flash-next-1gpu` when it holds one id),
`NINFER_MAX_CONCURRENCY` (`1`, `serve-nemochonk-nano.sh`), `NINFER_DEVICE` (`0`, `serve-27b-16gb.sh`), `NINFER_VISION=0` (the two 27B launchers: `--no-vision`) and
`NINFER_DRAFTER` (`capy-serve-inkling2-mini.sh`: `auto` or unset `--spec auto --draft-tokens 3`, `1` or `mtp` `--spec mtp
--draft-tokens 3`, `dflash2` `--spec dflash2 --draft-tokens 3`, `0` no drafter), `NINFER_LOOPCD=1` (the same
launcher: `--loopcd adaptive`) with `NINFER_LOOPCD_OMEGA` (its `--loopcd-omega`).

### Profiles

`--profile NAME` (after the artifact path) inserts the tested configuration of a model before the other flags,
so a flag given on the command line overrides the profile's value; the KV capacity follows `--max-context`
unless the profile sets it. `ninfer-serve --help` prints the same expansions.

| profile | expands to |
|---|---|
| `flash-next` | `--tp 2 --devices 0,1 --kv-dtype int8 --elastic --max-context 262144 --max-concurrency 1 --spec mtp --draft-tokens 3 --host-kv-mib 4096 --host-state-slots 8 --embedding-host` |
| `flash-next-multi` | `--tp 2 --devices 0,1 --kv-dtype int8 --elastic --max-context 262144 --kv-capacity 786432 --max-concurrency 3 --kv-ram-active --spec mtp --draft-tokens 1 --host-kv-mib 4096 --host-state-slots 8 --embedding-host` |
| `flash-next-1gpu` | `--device 0 --kv-dtype int8 --elastic --max-context 262144 --max-concurrency 1 --spec mtp --draft-tokens 3 --embedding-host --host-kv-mib 1024 --host-state-slots 8` |
| `27b` | `--tp 2 --devices 0,1 --kv-dtype int8 --max-context 196608 --device-state-slots 4 --max-concurrency 1 --spec mtp --draft-tokens 3 --vision --vision-device 0 --max-vision-tokens 4096 --host-state-slots 8 --host-kv-mib 8192 --prefill-chunk 2048`; with an artifact that carries the DFlash2 drafter (a `dflash2` component, as `qwen3_8_27b_quasar_nvfp4_dflash2.ninfer`) and no `--spec` on the command line, `--spec dflash2 --draft-tokens 7 --lm-head-draft` instead of `--spec mtp --draft-tokens 3` |
| `27b-16gb` | `--device 0 --kv-dtype int8 --max-context 65536 --kv-capacity auto --vram-headroom-mib 384 --device-state-slots 2 --max-concurrency 1 --spec mtp --draft-tokens 3 --lm-head-draft --prompt-lookup --embedding-host --vision --vision-device 0 --max-vision-tokens 4096 --host-state-slots 8 --host-kv-mib 4096 --prefill-chunk 2048` |
| `35b-a3b` | `--tp 2 --devices 0,1 --kv-dtype int8 --experts resident --max-context 262144 --max-concurrency 1 --spec mtp --draft-tokens 3 --round-columns 8 --host-kv-mib 4096 --host-state-slots 8 --embedding-host --prefill-chunk auto` (Qwen4-35B-A3B: every routed expert resident on the GPUs, no elastic KV) |
| `muse-glimmer` | `--tp 2 --devices 0,1 --kv-dtype bf16 --max-context 786432 --max-concurrency 1 --embedding-host --prefill-chunk 4096`; with an artifact that carries the DFlash2 drafter (a `dflash2` component, as the published `muse-glimmer-1.5-nvfp4.ninfer`) and no `--spec` on the command line, also `--spec auto --draft-tokens 7 --adaptive-draft 15` |

`flash-next-multi` is `flash-next` for two or three clients at once (agents, several chats): three requests run
together instead of queueing, the KV of the generating conversations lives in RAM (`--kv-ram-active`) so the VRAM
keeps its expert slots, the pool holds 786,432 tokens (three full contexts; the RAM is taken as they grow), and MTP
drafts one token, which is faster than three once several requests share a step. Measured on 2x RTX 5070 Ti with
the three agentic sessions of `bench/capy_flash/sessions.json` (53 turns, 256 tokens per turn, greedy), two or three
runs per cell, each run a fresh server:

| clients at once | `flash-next`: total / median time to first token | `flash-next-multi` |
|---|---|---|
| 3 | 176 s / 7.8 s | 160 s / 1.7 s |
| 2 | 122 s / 4.6 s | 122 s / 1.7 s |
| 1 | 163 s / 1.3 s | 172 s / 1.3 s |

With one client it costs about 5 % of total time (decode 137 instead of 158 tokens/s, MTP 1 instead of 3), so
`flash-next` stays the default. The launcher takes it as an extra flag: `serve-flash-next.sh <artifact>
--profile flash-next-multi`. The same three clients with the KV in VRAM (the profile without `--kv-ram-active`)
took 264 s.

`flash-next-1gpu` is meant for the 64 GB edition (GSQ-RCO experts) on one GPU. The 64 GB edition on two GPUs
uses `flash-next` with `--host-kv-mib 1024 --host-state-slots 2` (smaller RAM caches), which is what
`install.sh --model flash-next-64gb` prints.

`35b-a3b` serves one request at a time. With `--max-concurrency` raised (up to 8), its `--round-columns 8` makes a
decode round of three or more requests verify one MTP draft per request instead of three
([`--round-columns`](options.md)); one or two requests keep three. Measured on 2x RTX 5070 Ti, `--max-concurrency 8`,
~3.4k-token prompts, 2,048-token answers, greedy, reasoning off, total decode tokens/s (median of three runs):

| requests together | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|---|
| the profile (`--round-columns 8`) | 321 | 448 | 631 | 765 | 814 | 854 | 964 |
| MTP 3 in every round (`--round-columns 0`) | 321 | 482 | 532 | 605 | 445 | 470 | 546 |
| `--spec off` | 254 | 431 | 579 | 692 | 762 | 846 | 976 |

Two requests decode at 448 or 484 tokens/s from run to run, with either setting, depending on the order in which they
arrive. With the profile's `--max-concurrency 1` one request decodes at 321-322 tokens/s.

`35b-a3b` prefills in the widest chunk of 8192, 4096, 2048 and 1024 tokens whose plan fits the KV the command line
asks for (`--prefill-chunk auto`); the startup line `capacity | … | prefill chunk C (auto)` names it. On 2x RTX 5070 Ti,
8192 prefills prompts of 8k to 114k tokens 16-27 % faster than 1024 with the KV in VRAM and 31-38 % faster with
`--kv-ram-active`, with the same greedy texts, and it fits the profile at `--max-concurrency` 1 to 8, with or without
`--vision`, and with 1,048,576 tokens in RAM. A wider chunk reserves more VRAM (0.8 GiB per card at 8192 than at
1024), so with `--kv-capacity auto` it leaves fewer KV tokens, and a larger explicit `--kv-capacity` can leave room
only for a narrower chunk: `--max-concurrency 8 --kv-capacity auto --vision` takes 2048 (287,040 KV tokens, 296,320
at 1024). `--prefill-chunk N` after the profile fixes the chunk.

### Vision

- The two 27B artifacts contain the vision tower, and `--profile 27b` / `--profile 27b-16gb` (so `serve-tp2.sh` and
  `serve-27b-16gb.sh`) turn Vision on. It costs VRAM that would otherwise go to the KV pool. To turn it off:
  `NINFER_VISION=0` with the launchers, or `--no-vision` after the profile (it also drops the profile's
  `--vision-device` and `--max-vision-tokens`).
- The Inkling 2 Mini artifact is text only; with its tower added (`tools/capy_flash/add_vision.py`) `--vision` serves
  images (`--vision-device 1` puts the tower on the second card; `--max-vision-tokens`, 4,096 by default;
  `--max-prompt-vision-tokens`, 32,768, at least the item ceiling in force). The tower takes about 0.6 GiB of its card
  and 18 MiB of the other, so `capy-serve-inkling2-mini.sh` given `--vision` reserves a smaller context
  ([On Inkling 2 Mini](#on-inkling-2-mini)).
- The NemoChonk Nano artifact is text only; with the separate artifact
  `Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash` (download it by hand), or with the release's tower added to
  the text one (`tools/capy_flash/add_vision.py --checkpoint <release dir>`), `--vision --vision-device N` serves images. The tower's weights stay in page-locked
  RAM (3.3 GiB) and stream to the GPU while an image encodes; with the launcher's flags the workspace grows about
  170 MiB on that GPU and about 50 MiB on the other ([On NemoChonk Nano](#on-nemochonk-nano)).
- The Muse Glimmer 1.5 artifact is text only; with its tower added (`tools/capy_flash/add_vision.py`), `--vision
  --vision-device 1` serves images. The tower's weights stay in page-locked RAM (3.6 GiB) and stream to the GPU while an
  image encodes; the profile keeps its context ([On Muse Glimmer 1.5](#on-muse-glimmer-15)).
- The Flash-Next artifacts that `install.sh` downloads are text only, and the Flash-Next profiles leave Vision off.
- The Qwen4-35B-A3B artifact carries its tower (Q8); `--profile 35b-a3b` leaves Vision off. Add `--vision --vision-device 1
  --max-vision-tokens 4096` after the artifact: the tower and its encoder workspace go on the second board.
  Images on Flash-Next need the separate artifact `Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash` (download it by
  hand; `install.sh` never fetches it) or a conversion with `python tools/capy_flash/convert.py --model <checkpoint
  dir> --out <dir> --vision`, and `--vision` on the command line (`serve-flash-next.sh <vision artifact> --vision`).
  The tower goes on GPU 0 (`--vision-device 1` moves it, `--max-vision-tokens N` caps one image). Measured with
  `--max-vision-tokens 4096`: tower 0.45 GiB on its GPU, 4 expert slots per layer fewer (66 to 62), decode about 4 %
  slower on short prompts, prefill unchanged; the merged embeddings are within 0.09 (relative) of a BF16 PyTorch
  reference. Without `--vision` the tower is not loaded.

## RAM

- **Flash-Next experts.** The routed experts are one page-locked host allocation: 64.6 GiB for the NVFP4 artifact,
  48 GiB for the GSQ-RCO (64 GB) edition. While loading, the server checks that MemAvailable covers the page-locked
  host weights plus max(2 GiB, 5 % of MemTotal) and otherwise refuses to start with the numbers (`NINFER_RAM_GUARD=0`
  skips the check); the Host tiers below are checked after that, with the experts already pinned. With
  `--profile flash-next` on a 96 GB machine the two checks add up to about 75 GiB free at startup; `install.sh` fails
  below 75 GiB in total and warns below 75 GiB free (56 GiB for the 64 GB edition). The 27B needs no RAM beyond its
  context cache.
- **Qwen4-35B-A3B experts and n-gram table.** With `--experts resident` (its profile) the expert banks (17.3 GiB) are
  mapped read-only from the artifact while loading and unmapped once both GPUs hold their halves: the copy to the GPUs
  reads them through the page cache, which the kernel reclaims under pressure instead of swapping other processes out,
  and the RAM check at startup counts only what is read or page-locked. A bank that crosses the boundary between the
  artifact's files, or sits at an offset that breaks its alignment, is read into pageable RAM as before (none in the
  published artifact). Four streams read the mapped banks into the page cache ahead of the copies, skipping what is
  already there, so a start with the artifact on disk costs about what reading the banks directly did. About 10 GB once it runs.
  `--expert-host-layers N` keeps the banks of N layers page-locked in RAM instead, 432 MiB each, and the
  startup check counts them. The n-gram table (20.8 GB) is never
  loaded: it stays in the artifact file, mapped read-only, and its rows are read in place (keep the artifact on an
  SSD; the page cache keeps the rows in use).
- **Qwen4-35B-A3B LoRA adapters.** `--lora FILE` applies one PEFT adapter of the text layers' attention, linear
  attention and shared expert, with `--experts resident`; `python3 -m tools.convert.qwen4_lora --adapter PEFT_DIR --out
  FILE.lora.ninfer` converts it and refuses anything else ([Qwen4 LoRA adapters](../maintainer/qwen4-lora.md)).
- **NemoChonk Nano experts.** The MXFP4 routed experts (46 GiB) are page-locked in host RAM, each GPU keeping a
  VRAM cache of the experts of its ID parity. The server leaves max(4 GiB, 5 % of RAM) free (below), so on two GPUs it
  needs 58 GiB free at startup with 4 GiB of idle conversations and 55 with 1 GiB, on one GPU 55 with 1 GiB.
  `--expert-exclusive-layers N` keeps the experts of the first N layers in VRAM alone, 1.6 GiB of RAM less per layer.
  The launcher reads the free RAM when it starts and passes the N that fits it, up to 11 on two GPUs (38 GiB free)
  and 2 on one (52 GiB); with `--vision` it counts 3.3 GiB more for the tower. `install.sh` checks for the least
  it starts with.
- **CMA memory (Ubuntu 26.04, Linux 7.0).** The kernel may hold part of the RAM as CMA (`CmaTotal` / `CmaFree` in
  `/proc/meminfo`; the kexec-handover scratch takes about 9 GiB on a 64 GiB machine). Free CMA counts in MemAvailable
  but cannot be page-locked, and pinning more than the RAM outside it stalls the load in reclaim until systemd-oomd
  kills the server (#40). Without `--host-pinned-max-gib` the server caps the page-locked weights at the available RAM
  outside CMA minus max(2 GiB, 5 % of MemTotal) and 8 GiB for its other page-locked buffers, keeps the rest of the
  expert banks in pageable RAM (slower on those layers) and prints the cap; the Host tier check also leaves CMA out.
  To page-lock everything, boot with `kho=off` (or `cma=0`) on the kernel command line. `NINFER_RAM_GUARD=0` turns
  the cap off together with the RAM check.
- **Context cache in RAM (Host KV and Host StateImages).** On one GPU (`--tp 1`) they are on by default: 8 Host
  StateImages and 8 GiB of pinned Host KV. At `--tp 2` an unset `--host-kv-mib` or `--host-state-slots` becomes 0.
  The profiles set them: `flash-next` 4096 MiB + 8 states, `flash-next-1gpu` 1024 MiB + 8, `27b` 8192 MiB + 8,
  `27b-16gb` 4096 MiB + 8, `35b-a3b` 4096 MiB + 8. The server refuses to start when these pinned tiers would leave less than max(4 GiB, 5 %
  of RAM) available (`NINFER_HOST_TIER_RAM_GUARD=0` skips that check on the Qwen models and NemoChonk).
- **Page-locked limit (Windows WDDM / WSL2).** When the system grants less pinned memory than the experts need, the
  banks of the least used layers stay in pageable RAM: the CPU reads them in place and the GPUs copy them through a
  pinned staging ring (no prefill streaming for those layers). Slower where pageable, and on prompts long enough to
  stream experts the tokens can differ from a fully pinned run: the experts of those layers that are not on a GPU are
  computed by the CPU instead of being streamed (same weights, the CPU's arithmetic).
  `--host-pinned-max-gib G` (or `NINFER_HOST_PINNED_MAX_GIB`) sets the cap by hand.
  The value must be a complete, finite positive number of GiB representing at least one byte
  and less than 16 EiB. Fractional bytes are truncated; invalid values are rejected.
  Loading fails if weights that must stay pinned (such as host-mapped embeddings) exceed the
  remaining budget after active Host KV reservations; they cannot fall back to pageable RAM.

## Chat template

Launch through a launcher, or pass `--chat-template`: the launchers add
`--chat-template <release>/chat_templates/qwen3_8.jinja` automatically. That template is NInfer's Qwen3.8 template
(system and developer turns anywhere, final-assistant continuation). Qwen's upstream template, which older copies
of the published artifacts embed, rejects the `developer` role, the Responses `instructions` field and system
messages after the first turn, so Codex CLI and other Responses clients need `qwen3_8.jinja`. Its path:

- release tarball: `chat_templates/qwen3_8.jinja`;
- source tree: `tools/chat_templates/qwen3_8.jinja`;
- Docker image (`docker/Dockerfile.release`): `/opt/capy-flash/chat_templates/qwen3_8.jinja`.

`serve-qwen4-35b.sh` passes no template: Qwen4-35B-A3B renders with the template its artifact carries (the release's
`tokenizer-compat/chat_template.jinja`, which accepts the `developer` role), and the server reads the Qwen4 chat
format (compact `<think>…</think>`, its effort names) from that template. `NINFER_CHAT_TEMPLATE=FILE` passes another.

`python3 tools/replace_chat_template.py ENTRY.ninfer TEMPLATE.jinja OUT_DIR` writes a copy of an artifact with
another embedded template instead (weights unchanged; the unchanged parts are hard links to the input, which is
never modified).

## CPU expert threads

Flash-Next and NemoChonk Nano compute the routed experts that miss the VRAM cache on the CPU. `--expert-cpu-threads N` (1..64) sets
the number of CPU threads that do it; unset, it is chosen at load from the CPUs the process may run on (its
affinity mask, so `taskset` and cgroup cpusets count; SMT siblings count once):

- GGUF/ggml block expert banks (the 64 GB GSQ-RCO edition): one thread per allowed physical core;
- NVFP4 expert banks: max(6, cores / 2, 2 per L3 domain);
- MXFP4 relu² expert banks (NemoChonk Nano): one thread per allowed physical core;
- all capped at the core count and at 64;
- v0.7.3: when the allowed CPUs have no free SMT sibling (allowed logical CPUs ≤ allowed physical cores, e.g.
  `taskset -c 0-15` on a 16-core / 32-thread CPU, or SMT off) and the count would take every core, one core is
  left to the main thread, which spin-waits on the GPU by default (`NINFER_CUDA_SYNC=spin`) and is not pinned.
  Reported in issue #11: on an EPYC 7F52 with `taskset -c 0-15`, 16 threads dropped decode to 80-90 tok/s, against
  about 144 with 15.

Each thread is pinned to its own physical core, spread over the L3 domains. The startup log names the result:
`routed experts: N CPU threads for the missing experts (auto: <rule>; P physical cores, L logical CPUs allowed, D
L3 domains, M NUMA nodes)`; with v0.7.3's rule the reason says `one core left to the main thread (no free SMT
sibling)`, and with the flag it says `set by the caller (--expert-cpu-threads)`. A value above the allowed physical
cores stops the server at startup (`host MoE pool: fewer physical cores than requested threads`).
`--expert-cpus 0-7,16` (or `NINFER_HOST_MOE_CPUS=0-7,16`) replaces the list with explicit CPU numbers and ranges as `taskset` writes them, SMT siblings allowed
([diagnostics](../capy-flash/diagnostics.md)). Lower the count when the machine runs other work; in a container with a
CPU quota but no cpuset, the affinity mask shows every core, so set it by hand.

capy-flash computes every routed expert the router selects: an expert that misses the VRAM cache is computed on
the CPU, never skipped. Engines that skip low-ranked missing experts (Strata's route tail skip) change the output
slightly and decode faster on slow CPUs; see the README's [benchmarks](../../README.md#benchmarks).

## Connect a client

The server speaks OpenAI Chat Completions and Responses under `/v1` and Anthropic Messages at `/v1/messages` on
`http://HOST:PORT` (`127.0.0.1:8080` by default). With `--api-key KEY` every endpoint except `/health` requires
`Authorization: Bearer KEY` or `x-api-key: KEY`.

- **Model name.** The OpenAI endpoints accept only the server's model id: `--model-id` (`capy-flash` or
  `qwen3.8-27b` with the launchers; without it, the artifact's `metadata.name`); `GET /v1/models` returns it, and
  any other name gets HTTP 404 `model_not_found`. Anthropic Messages accepts any non-empty model name and echoes it.
- **Claude Code** (Anthropic Messages): set `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`. With `--api-key`, Claude
  Code's `ANTHROPIC_API_KEY` is sent as `x-api-key` and `ANTHROPIC_AUTH_TOKEN` as a bearer token; both work. The
  model names Claude Code sends are accepted as they are. Claude Code's tool search (`defer_loading`,
  `tool_reference`) is supported ([Anthropic Messages](anthropic-messages.md)).
- **Codex CLI** (Responses): configure a custom model provider whose base URL is `http://127.0.0.1:8080/v1` and
  whose wire API is `responses`, and use the server's model id as the model (Codex's own documentation has the
  configuration keys). Serve with `qwen3_8.jinja` (the launchers do): Codex always sends `instructions`. Its
  encrypted-reasoning `include`, custom tools and the hosted `web_search` tool are handled as described in
  [OpenAI Responses Core](responses.md).
- **OpenCode and other OpenAI-compatible clients**: an OpenAI-compatible provider with base URL
  `http://127.0.0.1:8080/v1` and the server's model id.

## What the engine does

On Qwen3.8-Flash-Next:

- Tensor parallel over PCIe on two GPUs **without peer-to-peer** (pinned-host mailbox, FP32 partial sums); with P2P
  (for example two boards behind a PCIe switch) the prefill exchanges take the direct copy automatically (v0.6).
  `--no-tp-p2p` disables direct peer access at `--tp 2` ([Two GPUs](options.md#two-gpus)).
- A cache of routed experts in VRAM, partitioned by expert id between the two GPUs; missing experts are computed on
  the CPU (NVFP4 kernels in AVX-512 VNNI or AVX2, chosen at startup and identical bit for bit, with the GPU's W4A4
  activation quantization), inside the captured CUDA graph.
- MTP speculative decoding (K = 3, draft vocabulary shortlist; the draft head was re-distilled on this engine's own
  output in v0.6: +18 % decode in Italian, +4-8 % in English and code), INT8 KV with an elastic KV / expert-slot budget up to 262,144 tokens (`--elastic`: the KV pool
  keeps its address space for `--max-context` but backs pages on demand, and unused VRAM becomes extra expert slots),
  prefix cache across turns.
- KV of idle conversations in RAM (v0.6): with a Host KV tier, once a request decodes the KV of every idle retained
  conversation moves to RAM and the VRAM it frees goes back to expert slots at once ([Two GPUs](options.md#two-gpus)).
- Expert residency that follows the conversation (v0.6): a prompt that continues a cached conversation keeps the
  experts its next answer needs, a new conversation only updates their statistics. Prompt chunks of at least
  `--stream-min-tokens` tokens (default 256) stream the non-resident experts to the GPUs over PCIe; shorter ones
  compute them on the CPU. On one GPU, streamed chunks of up to 2,047 tokens leave the experts the previous chunk
  of the same prompt routed least to the CPU, in parallel with the copies (a new prompt assumes uniform routing, v0.11.2). The post-prompt slowdown of v0.5.x (about 250 ms per turn) is gone, and a cold 382-token
  prompt answers in 1.35 s (2.5-2.9 s with the earlier 512-token threshold).
- GGUF i-quant experts (v0.7): IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL and Q2_0 blocks with variable-size expert slots
  per layer, GPU kernels from ggml (via fngine / ninfer-all), CPU kernels in AVX-512 VNNI and AVX2; the 64 GB edition
  takes its experts verbatim from ISTA-DASLab's GSQ-RCO GGUF. With these banks the prefill reads the non-resident
  experts in place from host RAM (zero-copy, from `--stream-min-tokens` tokens), and `--miss-split` is forced off.
  Without `--stream-min-tokens` their threshold is 256 tokens on one GPU and 600 on two (v0.11.2: below 600 tokens
  the CPU is cheaper than copying at tp 2). On one GPU, prompt chunks of 256-2,047 tokens leave part of each
  layer's non-resident experts to the CPU, sized by a cost model so that the CPU and the copies of the others end
  together (`--gguf-hybrid-cost`, [diagnostics](../capy-flash/diagnostics.md)); wider chunks copy them all.
- `--turn-anchors` is 0 by default at tp 2 (any model) and on the Qwen4 models (Flash-Next, Qwen4-35B-A3B). On
  Flash-Next each anchor costs one more prefill pass per agentic turn (about 0.8 s on the test machine); at tp 2 it also
  holds one more StateImage per turn on both ranks, in the checkpoint pools the turn closures need (with it, an agentic
  replay of three sessions on the 27B lost every turn closure after the first session). On Flash-Next the cost is that
  a cancelled or edited turn re-reads more of the conversation (`--turn-anchors 1` restores the anchor). On one GPU the
  27B keeps the anchor by default, at the header of the last reply: it serves a client that replaces the messages
  after that reply on every request (an agent harness that rewrites a final system message), whose next request
  resumes there; a conversation that only appends gets nothing from it, and an edited final message re-reads the
  conversation as without the anchor ([`--turn-anchors`](options.md)).
- NVIDIA's FP4-Local checkpoint runs too (recipe `qwen3_8_flash_next_fp4_local`), about 19 % slower than the default
  artifact.
- Empty-reply guards (v0.7, the Qwen models, on by default): a terminal token drawn right after `<think>` is redrawn
  (`--reasoning-eos-guard`), and a reply that ends inside its reasoning is closed and continued once
  (`--reasoning-close-retry`); `--no-reasoning-eos-guard` and `--no-reasoning-close-retry` turn them off.
- Output is not bit-reproducible run to run: which experts sit in VRAM (GPU path) or not (CPU path) depends on
  timing, and long streamed prefills differ in the last bits. For exact A/B comparisons freeze the residency
  ([diagnostics](../capy-flash/diagnostics.md)).

On Qwen3.8-27B:

- The same binary serves the dense Qwen3.8-27B entirely on the GPUs, at `--tp 2` exactly like ninfer-tp2 v0.4.9
  ([Two GPUs](options.md#two-gpus)), with MTP or DFlash2, Vision and the context cache in RAM (`--profile 27b`).
- 3-bit GSQ weights (v0.7, `q3_g128_fp16`): tensor-core kernels with int8 activations in the prefill, a chosen
  trade-off: prefill about 3.5x faster than 16-bit activations, perplexity within 0.5 % of them (`NINFER_Q3_A8=0`
  keeps the 16-bit, exact path; [diagnostics](../capy-flash/diagnostics.md)); `--profile 27b-16gb` fits one 16 GB card (int8 KV, 65,536 tokens, Vision, 13.9 GB of
  VRAM).

On the Qwen models, the context cache keeps retained conversations in VRAM, in RAM (Host tiers) and, opt-in, on disk
([Disk tier](options.md#disk-tier-of-the-context-cache)); a request's KV reservation is a lease that grows with its answer
([Start the server](start.md)).

### On Inkling 2 Mini

- Both GPUs hold half of the attention heads, half of the output head and every expert at half its intermediate width; nothing
  runs on the CPU, so RAM and CPU threads do not matter. Weights take about 10 GB per GPU.
- One request at a time by default (`--max-concurrency 1`); further requests queue. `--max-concurrency 2` to `16`
  with `--no-prefix-reuse` decodes them as one batch. Decode runs from one CUDA Graph (`--no-cuda-graph` keeps it eager).
- The K/V is reserved whole at startup and does not grow, 16 KiB per token per GPU (18 KiB with the drafter): `--max-context`
  tokens at one request; above one, a pool of `--kv-capacity` tokens (default `--max-context`, `auto` takes what fits)
  that the requests share.
  On two 16 GB boards the launcher's 253,952 tokens with 4096-token prefill blocks and the token embedding in pinned
  host memory (`--embedding-host`, which the launcher passes) leave about 130 MiB free per GPU with both drafters
  (`--spec auto`, the launcher's), about 570 MiB with the DSpark drafter alone; a GPU that also drives a display needs
  a smaller context (229,376 tokens leave about 570 MiB with both drafters).
  With `--vision --vision-device 1` (an artifact with its tower: [Vision](#vision)) the launcher reserves, unless
  `NINFER_MAX_CONTEXT` is set, 221,184 tokens with both drafters (196,608 with LoopCD) and 245,760 with the DSpark
  drafter alone (221,184 with LoopCD): each the largest multiple of 8,192 that starts and answers a 2560x2560 image
  (4,096 image tokens), with about 130-180 MiB free per GPU. The DFlash2 drafter alone gets the context of both
  drafters, no drafter that of DSpark alone.
  Without `--embedding-host` each GPU keeps its own 0.9 GB copy of the embedding: then 253,952 tokens fit with
  2048-token blocks (about 300 MiB free) and 4096-token blocks need a context of at most 229,376. Larger blocks
  prefill faster. A `--kv-capacity` that does not match it stops the start.
- Speculative decoding: the published artifact carries two drafters, and `--spec` picks one, both or none. Each
  proposes tokens that the model verifies in one pass; greedy and sampled requests both use them, and the text is
  the same with either drafter, both or none (at temperature 0, and with sampling for the same seed).

  | `--spec` | launcher | drafter | `--draft-tokens` |
  |---|---|---|---|
  | `auto` | the default (`NINFER_DRAFTER` unset or `auto`) | both, and at every step the one that proposes, or none | 1 to 7; tuned at 3 |
  | `mtp` | `NINFER_DRAFTER=1` or `mtp` | DSpark (component `mtp`; the published one is fine-tuned): one global layer that sees the whole context | 1 to 5; 3 was the best measured |
  | `dflash2` | `NINFER_DRAFTER=dflash2` | DFlash2 by Inco (component `dflash2`): a block drafter that proposes 7 tokens per forward and picks them with a candidate selector; it sees the last 2,048 positions | 1 to 7; 3 was the best measured (against 2 and 7) |
  | `off` (or no `--spec`) | `NINFER_DRAFTER=0` | none | |

  `ninfer-serve` started without `--spec` runs without a drafter. An artifact without the selected component starts
  and decodes without a drafter; `--spec auto` needs both (`--components text,mtp,dflash2`,
  [weight conversion](../weight-conversion.md)) and stops the start otherwise; the launcher passes `--spec mtp`
  instead, and says so, when the artifact's own directory declares no `dflash2` component.
  `--spec auto` weighs how many drafts each drafter gets accepted against what its rounds cost (the engine times them
  while it runs): it keeps DSpark while the answer copies text from far back in the context, tries the other drafter
  on long prompts, and takes ordinary steps while drafting does not pay. Its constants come from `tools/inkling2_tune`
  ([tuning `--spec auto`](../maintainer/inkling2-auto-tuning.md)). Measured against the DSpark drafter on two RTX 5070
  Ti (one request, n = 3, LoopCD off; prompts of the tuning corpus): Italian +24 % at temperature 0, English +14 %,
  code +8 to +18 %, long free writing +20 %; a technical explanation of a 4.5k-token text −1.9 %, agentic turns at
  107-152k tokens +0.1 % (−2.2 % with LoopCD); on summaries and essays of documents above 2,048 tokens (the same
  documents and instructions as part of that corpus, at other lengths or with another run prefix) from −4 % to +12 %,
  and up to 11 % below the better of the two drafters; on C++ code with 5.5k-70k tokens of context (outside the
  corpus) within −3.5 to +4.7 %; prefill 0.3-1.1 % slower. The launcher uses it by default; `NINFER_DRAFTER=1` or
  `dflash2` keeps one drafter.
  Steps that run forced tokens (thinking budgets), would pass `--max-context` or run beyond 245,760 tokens of context
  are ordinary steps. The DSpark drafter takes about 1.0 GiB more VRAM per GPU at the launcher's 253,952-token
  context (0.7 GiB at 131,072); both drafters about 0.45 GiB more again. When few drafts are accepted a drafter can
  decode slower than none (sampled long free writing, LoopCD off: the DSpark drafter 14 % below no drafter,
  `--spec auto` 2 %).
  With `--embedding-host` the DFlash2 selector's codebooks (196 MiB) stay in the host copy too; there `--spec dflash2
  --draft-tokens 7` costs 0.14 ms more per round. The request log reports drafted and accepted tokens.
- LoopCD, opt-in ([arXiv 2610.02185](https://arxiv.org/abs/2610.02185)): `--loopcd adaptive` (`NINFER_LOOPCD=1` in
  the launcher) runs the last six layers and the output head a second time, with their own K/V, on the state after the
  first of the core's three passes (`--loopcd-pass`), and moves each step's soft-capped logits z away from that
  weaker prediction z₁: z + ω (z − z₁), with ω = ω_max (1 − (p₁ − p₂)) from the two largest probabilities, so
  confident steps barely change. ω_max is `--loopcd-omega` (default 0.5). Greedy decoding, sampling and the drafter's
  verification all read the guided logits: the text is the same with and without the drafter (verified at
  temperature 0), and CUDA Graphs and prefix reuse work with it. Measured on v0.16.5 after a 4.5k-token prompt:
  decode −16.5 % with the DSpark drafter (8 points fewer drafts accepted), −11.5 % without, prefill −10 %. It takes about
  0.5 GiB more per GPU (the K/V of one more global layer). With both drafters (`--spec auto`) the largest context
  with LoopCD is 229,376 tokens (about 70 MiB free), which the launcher reserves with `NINFER_LOOPCD=1` unless
  `NINFER_MAX_CONTEXT` is set. With the DSpark drafter alone, 253,952 tokens leave about 30 MiB, so a GPU that also
  drives a display needs a smaller `--max-context` (229,376 leaves about 500 MiB). `--spec auto` was tuned and
  measured with LoopCD off and on. Meant for
  agentic coding: on a private 9-task coding-agent bench (3 runs per task, every patch scored blind), with the pi
  agent, effort none and ω_max 0.5, the score went from 0.26 to 0.39 (the 95 % interval of the paired difference
  includes no change), and more of its patches failed to compile (3 of 24 against 0 of 15); every run:
  [agentic coding bench](../reports/agentic-bench.md). It makes the prediction of existing text worse at every strength, but not the text it writes:
  on translation (FLORES-200 Italian↔English, 400 sentences plus 45 hard ones; COMET; ω_max 0.5) quality is unchanged
  within noise. Chat and math were not measured. `--loopcd hidden` and `--loopcd logits` (a fixed strength) exist for
  experiments only: not validated, not recommended ([options](options.md);
  [design](../maintainer/inkling2-model.md#loop-contrast-loopcd)).
- The context cache keeps the previous conversation on the GPUs (its end and the end of its prompt), so the next
  turn of the same conversation resumes instead of re-reading it; there is no RAM or disk tier (`--disk-cache-dir`
  stops the start) and no prefix shared between conversations. `--no-prefix-reuse` turns it off.
- Stops the start: `--vision` on an artifact without the tower, `--lm-head-draft`, `--draft-tokens` above 7, `--spec auto` on an artifact without
  both drafters, `--max-concurrency` above 1, `--disk-cache-dir`, a `--kv-dtype` other than `bf16` (the cache keeps
  K in BF16 and V in FP16). `--embedding-host` keeps the token embedding (0.86 GiB) in one copy in host RAM instead
  of on each GPU, with identical results. Refused per request:
  `tool_choice` other than automatic, continuing a final assistant message.
- The chat template is the checkpoint's own (embedded in the artifact); `--chat-template` replaces it. Reasoning is
  always on: `enable_thinking=false` selects the lowest reasoning effort. `reasoning_effort` selects it (none 0.0,
  minimal 0.1, low 0.2, medium 0.7, high 0.9, xhigh and max 0.99, or a number in [0, 0.99]; adaptive and no effort
  give the template's default, 0.9;
  [README](../../README.md#inkling-2-mini)). Thinking budgets work. The reasoning EOS
  guard is off for this model (the server prints why at startup).
- Architecture, validation and limits: [Inkling 2 model reference](../maintainer/inkling2-model.md).

### On NemoChonk Nano

- NemoChonk Nano is Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), served from its released weights:
  MXFP4 routed experts as released, the other weights BF16 or the MXFP8 words Mistral's own implementation computes
  from them ([weight conversion](../weight-conversion.md)). The published artifact is text only.
- Images: `tools/capy_flash/add_vision.py --text <artifact> --checkpoint <dir with params.json and the tower's
  safetensors> --out <dir>` writes a copy of the artifact with the release's Pixtral tower (component `vision`, BF16,
  3.3 GB); serve it with `--vision --vision-device N`. The tower stays in page-locked RAM and streams through two 48
  MiB slots of the encoding GPU while an image encodes (about 0.1-0.4 s per image). With the launcher's flags the
  encoding GPU's workspace grows about 170 MiB and the other GPU's about 50 MiB (the tower's work reuses the prefill
  workspace, so the growth depends on the prefill chunk); decode about 1 % slower. The tower adds 3.3 GiB of
  page-locked RAM. Images in user messages, up to 1540 px a side (55 x 55 merged tokens), preprocessed as
  mistral_common does (OpenCV INTER_AREA, CLIP normalization); prompts with images stay off the disk tier. Checked at
  `--tp 1` and `--tp 2`.
- One GPU (`--tp 1`, one id in the launcher's `NINFER_DEVICES`): the GPU holds every weight but the routed experts
  and a cache of them; the CPU computes the rest, so the decode is about half the two-GPU one. The launcher then
  passes `--host-kv-mib 1024 --host-state-slots 8`, and the server fits a 64 GiB memory limit (53.9 GiB in use at
  131,072 tokens of context).
- Two GPUs (`--tp 2`): each holds half of the Gated DeltaProduct and attention
  heads, half of the shared expert and dense FFN, its own copy of the attention K/V and indexer keys, and a VRAM
  cache of the routed experts of its ID parity. The routed experts stay page-locked in host RAM; an expert that
  misses the cache is computed by the CPU (AVX-512 BF16, or AVX2 without it) with `--expert-cpu-threads`
  ([CPU expert threads](#cpu-expert-threads)), never skipped. Long prompts copy only the experts their tokens select.
- Speculative decoding: `--spec mtp --draft-tokens K` with the checkpoint's MTP layer (one module applied up to three
  times, so K is 1 to 3). The launcher passes `--draft-tokens 1 --adaptive-draft 3`: a round verifies one to three
  drafts, as many as their stated probabilities and the measured round times favour. On RTX 5070 Ti, against one draft
  per round: agent turns 150.6 -> 155.9 tok/s on two GPUs (v0.19.1), 124.8 -> 130.2 on one (v0.22.1), prose the same on
  both; two drafts in every round lost 5 % on prose. With
  `<stem>.draft_shortlist.txt` beside the artifact (the published repository ships it) the MTP layer proposes only
  tokens of that list; every draft is still verified over the whole vocabulary, so the list changes which tokens can
  be drafted, not which are accepted (greedy texts with and without it part only at near-ties). A greedy text with
  MTP can part from the one without drafts where two tokens are near a tie: the verification computes several
  positions at once and rounds differently.
  `--spec off` (or no `--spec`) decodes without drafts.
- Several requests: `--max-concurrency` up to 8 (`NINFER_MAX_CONCURRENCY` in the launcher) decodes them together; the
  requests share a K/V pool of `--kv-capacity` tokens (default `--max-context`). With several requests `--spec off`
  serves more than MTP, which verifies more columns per round: three requests on two RTX 5070 Ti with v0.22.0, 333
  tok/s in all against 315 with the launcher's drafts.
- K/V in RAM: `--kv-ram-active` keeps the K/V of the attention and MTP layers in one page-locked host buffer both GPUs
  read, growing with the conversation, and stages the blocks each step selects into a per-layer region on the GPU;
  the indexer keys stay in VRAM. The model's whole context fits:

  ```bash
  NINFER_MAX_CONTEXT=1048576 ./serve-nemochonk-nano.sh /path/to/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer \
    --kv-capacity 1048576 --kv-ram-active
  ```

  Where the run is repeatable, the tokens are the same as with the K/V in VRAM. The VRAM it frees goes to the
  expert cache, which matters most with several long requests. On two GPUs with P2P this mode sends the exchanges of
  a prompt through host memory; without `--kv-ram-active` they keep the direct copy.
- The context cache keeps finished conversations in VRAM and in the Host tiers the launcher sets
  (`--host-kv-mib 4096 --host-state-slots 8`); at `--tp 2` a parked K/V page is kept once in RAM, since both GPUs
  hold the same K/V. With `--disk-cache-dir` the conversations of more than 4,096 tokens also go to disk, after
  `--disk-cache-idle-ms` of inactivity and at a clean shutdown, and a later server resumes them from there.
- Stops the start: `--vision` on an artifact without its `vision` component, `--lm-head-draft`, `--spec` other than
  `mtp` or `off`, `--draft-tokens` above 3,
  `--max-concurrency` above 8, `--spec mtp` on an artifact without its `mtp` component, a `--max-context` above the
  model's 1,048,576 positions. Refused per request: `tool_choice` other than automatic.
- Chat format: Mistral's template v15 (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]`, `[THINK]`,
  `[TOOL_CALLS]name[ARGS]{json}`), built into the server with the model's tekken tokenizer. `reasoning_effort` takes
  `low`, `high` (the default) and `max`; the server maps `none`, `minimal` and `off` to `low`, `medium` to `high` and
  `xhigh` to `max`, and `enable_thinking=false` selects `low`. Requests that set no sampling get Mistral's
  recommended temperature 1.0, top_p 1.0 and min_p 0.005. The reasoning EOS guard is off for this model.
- A conversation that ends with an assistant message without tool calls is continued from that message, whether or
  not the client asks for the continuation: some agentic clients end a request that way, and the format has no
  turn to open after it.
- Architecture, validation and limits: [Mistral 5 model reference](../maintainer/mistral5-model.md).

### On Muse Glimmer 1.5

- Muse Glimmer 1.5 is Meta's dense 30B model (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`), served from the NVFP4
  release as published: the ModelOpt codes, group scales and divisors are copied, nothing is requantized
  ([weight conversion](../weight-conversion.md)).
- Images: the published artifact is text only. `add_vision.py`, run from the repository root with PyTorch and NumPy as
  for the conversion, writes beside it a copy with the image tower of the BF16 checkpoint
  (`meta-models/Muse-Glimmer-1.5-30B`; it fetches only the tower, 3.84 GB, or reads it from `--checkpoint DIR`), 21.4
  GB in all:

  ```bash
  python3 tools/capy_flash/add_vision.py --text /path/to/muse-glimmer-1.5-nvfp4.ninfer \
    --out /path/to/muse-glimmer-vision
  ./serve-muse-glimmer.sh /path/to/muse-glimmer-vision/muse-glimmer-1.5-nvfp4_vision.ninfer --vision --vision-device 1
  ```

  Images arrive as `image_url` parts (OpenAI) or `image` blocks (Anthropic), in user messages and tool results; no
  video. An image takes one token per 28 × 28 pixels, resized to at most `--max-vision-tokens` (4,096 by default and
  at most). The tower stays in RAM, 3.6 GiB page-locked, and passes through the GPU for each new image, so the first
  token waits 0.14 s more for the smallest one, 0.3 for a chart (486 tokens), 1.2 for a page of text (2,728) and 1.8
  for the largest (two RTX 5070 Ti, the profile); a follow-up in the same conversation does not encode it again. With
  several requests the other answers pause while an image encodes: 0.4 s for the chart, 1.1 for the page, 1.5 for the
  largest, against 0.3 for a 2,048-token chunk of a text prompt. The profile's 786,432 tokens of context stay, with 58
  MiB less free on GPU 0 and 158 on GPU 1, and the whole 1,048,576 still start, with 170 MiB free on GPU 1. Text
  answers and their speed are those without `--vision`.
- LoRA adapters: `--lora FILE` applies one PEFT adapter trained on Muse Glimmer 1.5 to every request, on the artifact
  you already have; `--lora-scale S` (0 to 4) changes its strength. The adapter is converted once, from the repository
  root with PyTorch, NumPy and safetensors, in seconds, on the CPU and without the model:

  ```bash
  python3 -m tools.convert.glimmer_lora --adapter /path/to/peft-directory --out /path/to/NAME.lora.ninfer
  ./serve-muse-glimmer.sh /path/to/muse-glimmer-1.5-nvfp4.ninfer --lora /path/to/NAME.lora.ninfer
  ```

  Ranks 1 to 64 on the attention and feed-forward projections of the text layers; the converter refuses an adapter with
  anything else. On two RTX 5070 Ti rank 16 on all eight projections takes 252 MiB per GPU, 18 % of the decode speed
  (20 % without the drafter) and 35 % of the prompt speed; rank 1 on two of them 58 MiB, 8 % (9 %) and 17 %. In decode
  the cost goes with the number of projections, hardly with the rank. The drafter does not know the adapter: the further
  it takes the answers from the model's style, the fewer drafts are accepted. The profile's 786,432 tokens of context
  stay; the whole 1,048,576 start with that rank 1 and not with that rank 16, and the server then says how many fit.
  File format and limits: [Glimmer LoRA adapters](../maintainer/glimmer-lora.md).
- Two GPUs (`--tp 2`): each holds 16 of the 32 query heads and one of the two KV heads, half of the feed-forward width
  and half of the output head's rows; the token embedding, the norms and the residual stream are replicated, and the
  two partial sums of each layer's attention and feed-forward outputs are added across the GPUs. Nothing runs on the
  CPU. The released model does not fit one 16 GB board; its launcher refuses a single id in `NINFER_DEVICES`.
- Attention: of the 52 layers, 39 attend over a sliding window of 2,048 tokens with RoPE, and 13 (every fourth) over
  the whole context without RoPE. The windowed layers keep a fixed ring of K/V per layer, so only the 13 global layers
  grow with the context: K/V pages of 6,656 bytes per token on each GPU in BF16, the default, or of 2,652 with
  `--kv-dtype k8v4` (the windowed layers stay BF16; what it costs is below). Other formats stop the start.
- Context: `--max-context` up to the model's 1,048,576 positions. The profile's 786,432 leave about 1.3 GiB free on
  each 16 GB GPU after startup (the startup line `capacity | KV … | free …`), with 430 MiB in the further state images
  of the context cache (below) and 83 MiB in the copy of the output head that the drafter reads first. The whole
  1,048,576 fits two GPUs that run nothing else, with about 0.2 GiB free on each (1.62 GiB more of K/V pages per GPU):

  ```bash
  NINFER_MAX_CONTEXT=1048576 ./serve-muse-glimmer.sh /path/to/muse-glimmer-1.5-nvfp4.ninfer
  ```
- `--kv-dtype k8v4` is reduced precision and off by default: the global layers keep their keys in INT8, with an FP16
  scale per 64 values, and their values in NVFP4, both as they are (on the Qwen models `k8v4` is FP8 keys and NVFP4
  values, both rotated). Their K/V take 2.5 times less memory and are read faster. Measured on two RTX 5070 Ti against
  BF16 K/V on the same engine:

  - Memory: 1,048,576 tokens take 2.59 GiB of K/V pages per GPU instead of 6.50. With the profile they leave 3.6 GiB
    free on each GPU, with the eight further state images of the context cache, where BF16 leaves 0.2 GiB with one;
    `--max-concurrency 4` takes 0.2 GiB more, and with BF16 it does not start.
  - Speed: from 64k tokens of context on, the attention of a global layer takes about half the time or less: for one
    token 31 µs instead of 57 at 64k and 169 instead of 403 at 512k, for the eight tokens of a round 106 instead of 231
    at 128k, for a prompt chunk of 4,096 tokens 22 ms instead of 41 at 64k. At 2k tokens they cost about the same.
    On the server a new prompt of 64k tokens is read in 8.9 s instead of 10.3, one of 127k in 20.6 instead of 26.3 and
    one of 255k in 54.1 instead of 77.0.
  - Accuracy at 128k tokens of context, nine prompts. 48 access codes and passwords that look alike are hidden in each
    one and asked for at its end: it finds 361 of the 432 details where BF16 finds 360 (8 lost, 9 gained), and the mean
    probability of the right answer is 79.9 % against 80.5 % (−0.6 points, 95 % interval −1.6 to +0.5). The 6-digit
    codes lose a little (−1.4 points, −2.9 to −0.1), the passwords do not (+1.2, −0.6 to +3.1). Ordinary text at the
    same length (books, encyclopedia, code, the assistant's turns of agent sessions) is predicted 0.10 % worse (0.03 to
    0.17 %), and in the four prompts where both were kept the likeliest token is the same at 98.5 % of the positions.
  - Accuracy at one million tokens, one prompt with 240 such details: it finds 158 where BF16 finds 150 (10 gained, 2
    lost), and the mean probability of the right answer is 54.7 % against 53.2 % (95 % interval of the difference +0.3
    to +2.7 points). Reading and scoring that prompt took 8.6 minutes instead of 14.4.
- Precision: the feed-forward projections run W4A4 with the checkpoint's static activation scales on prompt chunks of
  more than 16 tokens, and with BF16 activations (W4A16) when decoding and verifying drafts; the attention
  projections, the token embedding and the output head are W4A16. The output head applies the checkpoint's output
  multiplier and logit softcap (20) in FP32 and the logits stay FP32.
- Speculative decoding: `--spec dflash2 --draft-tokens K` (K from 1 to 15) with the artifact's `dflash2` component,
  Meta's NVFP4 DFlash2 drafter (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, W4A16): it reads five of the
  target's hidden states and proposes up to 15 tokens per round through the target's token embedding and output head. A
  verified position computes the same bits as a decode step, so the greedy text is the same with and without the
  drafter; with sampling, every token is drawn on the host from the target's FP32 logits and a draft is kept only where
  it equals that draw. `--spec mtp` and `--lm-head-draft` stop the start. `--spec auto --draft-tokens K` (K from 1 to 7)
  chooses for every step a round or an ordinary step, weighing how many drafts the answer gets accepted against what a
  round and a step cost at its context (the engine times both at startup and while it runs; [Muse Glimmer model
  reference](../maintainer/glimmer-model.md#choosing-the-step---spec-auto)). `--profile muse-glimmer` adds `--spec auto
  --draft-tokens 7 --adaptive-draft 15` when the artifact has the drafter; `--spec dflash2` drafts at every step,
  `--spec off` decodes without drafts. `--adaptive-draft 15` lets a round of one request draft up to 15 tokens where the
  answer gets many accepted, and verify only the drafts that are likely enough; the text stays the same. A round of 7
  drafts costs 1.3 to 1.4 ordinary steps at every context up to 786k tokens on two RTX 5070 Ti, so it pays from about
  0.4 accepted drafts; our texts got 1.5 to 4 accepted. About 2.7 times `--spec off` on short prompts (one request, 256
  tokens, T 0).
- Several requests: `--max-concurrency` up to 16 (the profile runs one at a time); the requests share a pool of K/V
  pages of `--kv-capacity` tokens (default `--max-context`) and decode together in one forward per step. Up to four
  requests also draft together, within 16 verified positions per round: 7 drafts each for two, 4 for three, 3 for
  four; five or more take ordinary steps. The text of a greedy request stays the one it gets alone. Each request the
  server can run takes 24 MiB more per GPU for the drafter. With the launcher:

  ```bash
  ./serve-muse-glimmer.sh /path/to/muse-glimmer-1.5-nvfp4.ninfer --max-concurrency 3
  ```
- The context cache keeps several conversations on the GPUs, so agents or chats that take turns or run together each
  reuse their own prefix: a follow-up reads only what is new, also when other requests ran in between or are writing.
  One request at a time continues a conversation: a second one that arrives while the first runs reads its whole
  prompt after the shared part. Conversations that start with the same system message and tools share them from 1,024
  tokens on (agents and sub-agents of one program): the first one reads them, the others start from their end, also
  when they arrive together: they wait while the first reads its prompt. When every state image is taken, a new system
  message is kept only once a second conversation brings it: that one reads it again, the third starts from it. The
  conversations and the running requests share the K/V pool; when it is full, the conversations that cost least to
  read again and that nobody has returned to for longest go first. Requests wait in the queue while the running ones
  need the room; when these alone fill the pool, an answer ends where its pages do (`finish_reason`
  `kv_cache_capacity` in the request log): raise `--kv-capacity`. Each conversation also takes one or two state images
  of 61 MiB per GPU, for the end of its last answer and of its last prompt, and each shared system message one, out of
  those beyond `--max-concurrency`: `--device-state-slots` (default 8 with two GPUs, or twice `--max-concurrency` when
  that is more) says how many there are at most (the startup line `context cache` how many there are), fewer where a
  long `--max-context` leaves no room for them (one or two at 1,048,576, enough for one conversation, or for two from
  the end of their prompts). To keep more or longer conversations raise `--max-context`, or `--kv-capacity` with
  several requests. `--no-prefix-reuse` turns the cache off. No Host or disk tier: `--disk-cache-dir` stops the start.
- Stops the start: `--vision` on an artifact without its `vision` component, `--loopcd`, `--mask-scripts`, a
  `--kv-dtype` other than `bf16` and `k8v4`, `--spec` other than
  `dflash2`, `auto` or `off`, `--draft-tokens` above 15 (above 7 with `--spec auto`), `--lm-head-draft`,
  `--max-concurrency` above 16, `--disk-cache-dir`, a `--max-context` above the model's 1,048,576 positions. Refused
  per request: `tool_choice` other than automatic.
- Chat format: the checkpoint's own Jinja template and tokenizer, carried in the artifact. The model addresses each
  message (`to=self` for its reasoning, `to=user` for the answer, the tool's name for a call); the server returns the
  reasoning as reasoning content, the answer as content and the calls as tool calls (one call per message, several
  calls as consecutive messages). Generation stops at `<|end_of_text|>` and `<|eot|>`; `<|eom|>` ends a message and
  the model goes on with the next. The reasoning of earlier turns stays in the prompt, as the template writes it.
- `reasoning_effort` takes `low`, `medium`, `high` and `xhigh` (the template's default when a request names none); the
  server maps `none`, `minimal` and `off` to `low` and `max` to `xhigh`, and `enable_thinking=false` selects `low`.
  Requests that set no sampling get the checkpoint's `generation_config.json`: temperature 1.0, top_p 0.95, top_k 64
  (64 is also the highest top_k accepted). The reasoning EOS guard is off for this model.
- Architecture, validation and limits: [Muse Glimmer model reference](../maintainer/glimmer-model.md).

Environment variables (production settings, A/B switches, dumps): [docs/capy-flash/diagnostics.md](../capy-flash/diagnostics.md).
