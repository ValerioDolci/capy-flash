
<h1 align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/logo/capy-flash-lockup-dark.svg">
  <img alt="capy-flash" src="docs/logo/capy-flash-lockup.svg" width="560">
</picture></h1>

**Qwen3.8-Flash-Next (125B MoE), Qwen3.8-27B, Qwen4-35B-A3B, Inkling 2 Mini, NemoChonk Nano (Mistral 5 Nano) and Muse Glimmer 1.5 on one or two 16 GB RTX 50-series GPUs, built for agents.**

capy-flash is an inference server. It runs six models on consumer GPUs with 16 GB of VRAM and exposes an OpenAI- and
Anthropic-compatible HTTP API, so agent tools such as Claude Code, Codex CLI and OpenCode can use it like a hosted model.

- **Qwen3.8-Flash-Next** is a mixture-of-experts model too large for the GPUs. capy-flash keeps the experts that do
  not fit in VRAM in host RAM and computes them on the CPU; everything else runs on the GPU (split over two GPUs when
  there are two). That is why Flash-Next needs a lot of RAM and a CPU with AVX2 or AVX-512.
- **Qwen3.8-27B** is a dense model that runs entirely on the GPUs.
- **Qwen4-35B-A3B** is a mixture-of-experts model of the same architecture as Flash-Next whose experts fit two GPUs:
  every routed expert is resident on the two 16 GB cards, its 20.8 GB n-gram table is read in place from the artifact
  file, and with the KV cache in RAM it takes its native 1,048,576 tokens of context. It reads images too
  ([what it does and does not do](#qwen4-35b-a3b)). Support for the dense Qwen4 architecture ships ready for the 27B.
- **Inkling 2 Mini** is a mixture-of-experts model whose weights fit two GPUs: it runs entirely on them, split over
  two 16 GB cards, with the checkpoint's own weights and nothing requantized, and two drafters for speculative
  decoding (a fine-tuned DSpark drafter and Inco's DFlash2; its launcher's `--spec auto` picks one, or none, at every
  step). Images once its tower is added to the artifact, up to sixteen requests decoded together
  ([what it does and does not do](#inkling-2-mini)).
- **NemoChonk Nano** (Mistral 5 Nano, preview) is a 95B mixture-of-experts model whose MXFP4 experts do not fit the
  GPUs: they stay in host RAM with a VRAM cache of the hot ones and the CPU computes the others, while the rest runs
  split over two 16 GB cards (or on one, on a 64 GB machine). The weights are the release's own, nothing is
  requantized; MTP speculative decoding, and up to 1,048,576 tokens of context with the KV cache in RAM. Images
  once its tower is added to the artifact ([what it does and does not do](#nemochonk-nano)).
- **Muse Glimmer 1.5** (Meta) is a dense 30B model that runs entirely on two 16 GB cards, from Meta's NVFP4 release
  with nothing requantized, with Meta's DFlash2 drafter for speculative decoding. Three of every four layers attend
  over a 2,048-token window with a cache of fixed size; only the other 13 layers' cache grows with the context. Images
  once its tower is added to the artifact ([what it does and does not do](#muse-glimmer-15)).
- For agents: a prefix cache across turns, idle conversations moved to RAM (and optionally to disk) instead of being
  recomputed, and the expert cache follows the conversation. For long contexts Flash-Next can also keep the KV cache
  of the conversations being generated in RAM (`--kv-ram-active`), with one request or several at once.

capy-flash started as ninfer-tp2, a fork that added two-GPU tensor parallelism to
[Neroued/ninfer](https://github.com/Neroued/ninfer) (v0.1-v0.4.9 under that name), and was renamed at v0.5.0. It has
since become its own engine: from the Qwen3.8-Flash-Next work onward it adds the routed-expert offload (the experts
that do not fit in VRAM kept in host RAM and computed on the CPU), and Inkling 2 Mini, Mistral 5 and Muse Glimmer as model families of their own.
GitHub still shows it as a fork. [NOTICE](NOTICE) lists every piece of prior work it builds on. Status: **v0.22.2**.
Built, tested and measured on one machine ([below](#benchmarks)); users report other setups. Not affiliated with Qwen,
NVIDIA, Thinking Machines, Mistral or Meta.

## Pick a model

**16 GB of VRAM per GPU is the minimum.** RAM matters most for Flash-Next and NemoChonk Nano.

| what you want to run | GPUs (RTX 50 series, sm_120) | RAM | decode, one request | download / free disk | `install.sh` |
|---|---|---|---|---|---|
| Qwen3.8-27B, 3-bit | **one** with 16 GB of VRAM (the minimum) | 12 GiB free | 124.4 tok/s | 12.5 GB / 15 GB | `--model 27b-16gb` |
| Qwen3.8-27B, NVFP4 | two with 16 GB | 16 GiB free (8 of context cache) | 169.2 tok/s | 19.2 GB / 22 GB | `--model 27b` |
| Flash-Next, 64 GB edition | **one** or two with 16 GB | a **64 GB** machine (~56 GiB free) | 112.2 tok/s on one, 197.5 on two | 108.9 GB / 118 GB | `--model flash-next-64gb` |
| Flash-Next, NVIDIA NVFP4 (default) | two with 16 GB | a **96 GB** machine (~75 GiB free) | 158.8 tok/s | 126.6 GB / 135 GB | (default) |
| Qwen4-35B-A3B, NVFP4 experts | two with 16 GB, or **one** with part of the experts in RAM | 12 GiB free (18 on one GPU); the artifact on an SSD | 447 tok/s on two (below), 96 on one | 42.8 GB / 47 GB | `--model qwen4-35b` |
| Inkling 2 Mini, NVFP4 + MXFP8 (the checkpoint's own) | **two** with 16 GB | nothing special | 255.1 tok/s (205.0 with the DSpark drafter alone) | 20.3 GB / 23 GB | `--model inkling2-mini` |
| NemoChonk Nano, MXFP4 experts (the release's own) | **one** or two with 16 GB | two GPUs: a **48 GB** machine (38 GiB free at least), full speed from 64 GB; one GPU: a **64 GB** machine (~52 GiB free) | 121.0 tok/s on one, 232.4 on two (223.6 with 48 GB of RAM) | 58.7 GB / 62 GB | `--model nemochonk-nano` |
| Muse Glimmer 1.5, NVFP4 (the release's own) | **two** with 16 GB | nothing special | 198.1 tok/s (97.8 without the drafter) | 17.6 GB / 21 GB | `--model muse-glimmer` |

Decode on RTX 5070 Ti cards, as many as the GPUs column says, measured on v0.16.6 with the launchers' defaults
(Inkling 2 Mini with `--spec auto`, its launcher's default since v0.16.7): 8 prose prompts, 256-token answers,
temperature 0 ([benchmarks](#benchmarks)). Qwen4-35B-A3B, measured on v0.17.0 with its launcher's profile in another
way: the 60 short prompts of our greedy gate, 128-token answers, temperature 0; on one card, 12 prompts of ours and
256-token answers ([its section](#qwen4-35b-a3b)).
NemoChonk Nano, measured on v0.22.0 with its launcher's flags as the first rows ([its section](#nemochonk-nano)).
Muse Glimmer 1.5, measured on v0.22.0 with its launcher's flags as the first rows ([its section](#muse-glimmer-15)).

- **One GPU, little RAM:** the 3-bit 27B. It costs quality: GSM8K on par with the NVFP4 27B, MMLU-Pro about 0.72
  against 0.78 ([benchmarks](#benchmarks)).
- **One GPU and 64 GB of RAM:** the 64 GB edition of Flash-Next (ISTA-DASLab's GSQ-RCO experts, 48 GiB in RAM instead
  of 65; quality on par with NVFP4 on GSM8K and MMLU-Pro).
- **Two GPUs:** the 64 GB edition is the fastest Flash-Next here; the NVFP4 edition uses NVIDIA's experts as published.
  For the 27B on two cards, the NVFP4 27B is the better choice than the 3-bit one.
- **Inkling 2 Mini** needs two 16 GB cards: its weights take about 10 GB per card. It does not run on one 16 GB
  card. One 32 GB card (RTX 5090) is expected to hold it at `--tp 1` but has **not been verified**.
- **Muse Glimmer 1.5** needs two 16 GB cards and runs only at `--tp 2`: its weights and drafter take about 7.9 GiB per
  card (the token embedding and the drafter's codebooks, 0.9 GiB, stay in pinned host memory), and the rest of the VRAM
  goes to the context. No special RAM or CPU: nothing runs on the CPU.
- **Qwen4-35B-A3B** needs two 16 GB cards, each with half of the routed experts (8.65 GiB), or one with the experts of
  16 of its 40 layers in RAM, slower. Its quantized experts and Q8 projections reduce precision against the BF16
  release: KL divergence 0.095 ([its section](#qwen4-35b-a3b)).

## What you need

- Linux x86_64 (tested on Ubuntu). The release comes in two tarballs: one compiled on Ubuntu 26.04, which needs glibc
  2.43 or newer and FFmpeg 8, and one compiled on Ubuntu 24.04, for it and the distributions made from it, such as Linux
  Mint 22. The installers take the right one; on any other distribution run it in [Docker](#docker) or
  [build it](#build). Users run the 27B on WSL2 and on Windows with Docker; a native Windows build exists as a community
  port ([OmarxGx/capy-flash](https://github.com/OmarxGx/capy-flash)), not in the releases yet. The Inkling 2 Mini code
  has not been built with MSVC or on Windows.
- An NVIDIA driver with CUDA 13.1 support (R580 or newer). The release needs no CUDA toolkit; building does (CUDA 13.1).
- `sm_120` GPUs with 16 GB: RTX 5060 Ti 16 GB, 5070 Ti, 5080 and 5090 are reported to work; a mixed pair runs at the
  pace of the slower card. Peer-to-peer is not needed; where the driver has it, it is used, and `--no-tp-p2p` turns
  it off ([Two GPUs](docs/serving/options.md#two-gpus)).
- **NemoChonk Nano:** a CPU with AVX-512 (F/BW/VL, BF16) or AVX2 + FMA, and free RAM for its MXFP4 routed experts, one
  page-locked host allocation of 46 GiB: 55 GiB free for full speed on two GPUs, 55 on one. With less, the launcher
  keeps the experts of some layers in VRAM alone, as many as the free RAM asks for: two GPUs start with 38 GiB
  free, so a 48 GB machine is enough, one GPU with 52 ([less RAM](#nemochonk-nano)).
- **Flash-Next only:** a CPU with AVX-512 (F/BW/VL, VNNI) or AVX2 + FMA + F16C (Zen 2/3, Intel client cores), and the
  free RAM of the table: the routed experts are one page-locked host allocation (64.6 GiB for NVFP4, 48 GiB for the
  64 GB edition), and `--profile flash-next` also keeps the token embedding and up to 4 GiB of idle conversations in
  RAM. The server checks this at startup and refuses with the numbers when it does not fit (`NINFER_RAM_GUARD=0`
  starts anyway). On Windows/WSL2, which limit page-locked memory to about half the RAM, the layers that do not fit
  stay in pageable RAM (slower; on prompts long enough to stream experts the tokens can differ from a fully
  page-locked run, because the CPU computes those layers' experts). With the 64 GB edition on a 64 GB machine that also runs a desktop,
  `--expert-exclusive-layers 20` (or `NINFER_QWEN4_EXCLUSIVE_LAYERS=20`) keeps no RAM copy of the experts the GPUs already hold in the first 20 layers
  (7.7 GiB less on two GPUs; the tokens change, and decode is about 2-3 % slower).

## Quick start

**With a window:** the [app](#the-capy-flash-app-alpha) (alpha) looks at the computer, says which models fit, installs the
engine and the one you choose, and opens a chat:
```bash
curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/app/install.sh | bash
```
A fresh Ubuntu desktop has no `curl`: `wget -qO-` in place of `curl -fsSL` does the same.

**From the terminal:** check the machine, then install a row of the table with its `--model`. Inkling 2 Mini, two 16 GB
cards:
```bash
curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- --check   # can this machine run it?
curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- --model inkling2-mini
~/capy-flash/current/capy-serve-inkling2-mini.sh ~/capy-flash/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":512}'   # from another shell
```
One card: `--model 27b-16gb`; Qwen4-35B-A3B, two cards: `--model qwen4-35b`, then
`~/capy-flash/current/serve-qwen4-35b.sh ~/capy-flash/models/qwen4-35b/qwen4_35b_a3b_nvfp4_a16_vision.ninfer` (model id
`qwen4-35b-a3b`). The installer's default, without `--model`, is Flash-Next NVFP4 (126.6 GB, a 96 GB
machine):
```bash
curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash               # release + model into ~/capy-flash
~/capy-flash/current/serve-flash-next.sh ~/capy-flash/models/flash-next/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"capy-flash","messages":[{"role":"user","content":"What is 17*23?"}]}'                # from another shell
```
- The installer checks GPUs, driver, AVX2/AVX-512, RAM and disk and says what to fix, downloads the latest release and
  **one** model repository from Hugging Face, verifies both, and prints the command that serves it and a test request.
  `--dir` picks another place, `--no-model` downloads the release only, `--verify-model` also checks the model's digests.
- The first start takes a minute or two (a cold start of Flash-Next reads its experts from disk).
- **Launchers.** `serve-flash-next.sh` (Flash-Next; `NINFER_DEVICES=0` for one GPU), `serve-tp2.sh` (27B, two GPUs) and
  `serve-27b-16gb.sh` (27B 3-bit, one GPU) start `ninfer-serve` with the tested profile, the model id (`capy-flash` or
  `qwen3.8-27b`, the `model` name requests must use) and the chat template. `capy-serve-inkling2-mini.sh` (Inkling 2
  Mini, two GPUs, model id `inkling-2-mini`) passes its flags without a profile or template and uses both
  drafters (`--spec auto --draft-tokens 3`; `NINFER_DRAFTER=1` the DSpark drafter alone, `NINFER_DRAFTER=0` none;
  `NINFER_LOOPCD=1` turns on [LoopCD](#inkling-2-mini)). `serve-qwen4-35b.sh` (Qwen4-35B-A3B, two GPUs, model id
  `qwen4-35b-a3b`) runs `--profile 35b-a3b` with the artifact's chat template. `serve-muse-glimmer.sh` (Muse Glimmer
  1.5, two GPUs, model id `muse-glimmer-1.5`) runs `--profile muse-glimmer` with the artifact's chat template and its
  DFlash2 drafter. `NINFER_PORT=9000` changes the port;
  extra `ninfer-serve` flags go after the model path and win over the profile.
- **Vision.** The two 27B artifacts include the vision tower and their launchers load it (it takes VRAM from the
  context); `NINFER_VISION=0` before the launcher, or `--no-vision` after the model path, turns it off. The Flash-Next
  downloads are text only: images on Flash-Next need the separate
  [Vision artifact](https://huggingface.co/Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash), which `install.sh` does
  not fetch, and `--vision`. The Qwen4-35B-A3B artifact includes its tower; its launcher loads it with `--vision
  --vision-device 1 --max-vision-tokens 4096` after the artifact. For the 64 GB edition, `python tools/capy_flash/add_vision.py --text <GSQ-RCO dir> --out
  <dir>` copies that tower into a new artifact beside it (it fetches only the tower's 0.45 GiB). The Inkling 2 Mini
  artifact is text only; `add_vision.py` adds its tower the same way (0.64 GB), and `--vision --vision-device 1` after
  the artifact loads it (its launcher then reserves a smaller context: [Inkling 2 Mini](#inkling-2-mini)). So is the
  Muse Glimmer 1.5 one: `add_vision.py` adds its tower (3.84 GB), and with the same flags it stays in RAM and streams to
  the second card for each image ([Muse Glimmer 1.5](#muse-glimmer-15)).
- **Keep it running.** `ninfer-serve` exits with status 2 when the Engine fails, so run it under a supervisor that
  restarts it: a systemd unit and a llama-swap entry are in [examples/serving](examples/serving).
- By hand: download a [release](https://github.com/ValerioDolci/capy-flash/releases) tarball
  ([contents](tools/release/README-release.md)) and `hf download Feyd89/Qwen3.8-Flash-Next-NVFP4-capy-flash --local-dir <dir>`.

## Connect a client

The server listens on `http://127.0.0.1:8080` (`--host` / `--port`; with the launchers, `NINFER_HOST` / `NINFER_PORT`):
OpenAI Chat Completions and Responses under `/v1`, Anthropic Messages at `/v1/messages`. `--api-key KEY` makes it
require `Authorization: Bearer KEY` or `x-api-key: KEY`; `--api-key-file FILE` or the `NINFER_API_KEY` environment
variable set the key without putting it on the command line.

- **Claude Code:** `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` (any model name is accepted on Messages).
- **Codex CLI:** a custom provider with base URL `http://127.0.0.1:8080/v1`, the `responses` wire API and the server's
  model id. It needs the chat template the launchers pass (`qwen3_8.jinja`), because Codex always sends `instructions`.
- **OpenCode and other OpenAI clients:** base URL `http://127.0.0.1:8080/v1`, model `capy-flash` (or `qwen3.8-27b`).

Details, including authentication and what each client sends: [docs/serving/capy-flash.md](docs/serving/capy-flash.md#connect-a-client).

**Structured output.** `response_format` (`json_object`, `json_schema`) on Chat Completions, `text.format` on
Responses, `output_config.format` on Messages, and the `structured_outputs` extension (`grammar`, `regex`, `choice`)
constrain the answer: the reply is valid JSON for the schema (or matches the grammar, regex or choice) whenever the
model ends it. Only the answer is constrained, not the reasoning before it. Every chat model here has it. The model
does not see the schema: ask for JSON in the prompt and name the fields.

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "capy-flash", "messages": [{"role": "user", "content": "A cat, as JSON."}],
  "response_format": {"type": "json_schema", "json_schema": {"name": "cat", "schema": {"type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["name", "age"]}}}}'
```

Schemas and grammars come from the client, so they are bounded: size, nesting and item limits before compilation, a
compilation timeout, and a time and memory budget while generating (`--constraint-*` flags). A request over a limit
fails alone with a 400 that names the flag; the other requests keep their speed. Fields, errors, limits and cost:
[docs/serving/structured-output.md](docs/serving/structured-output.md).

## Qwen4-35B-A3B

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen, Apache-2.0) is a mixture-of-experts model with 256
routed experts (8 routed and 1 shared expert per token, about 3B active parameters) and the Qwen4 architecture of
Qwen3.8-Flash-Next: Gated DeltaNet and Qwen Sparse Attention layers, hyper-connections, an n-gram embedding, an MTP
layer, a vision tower and a native context of 1,048,576 tokens. capy-flash runs it on two 16 GB GPUs, images included.

- **What you need:** two `sm_120` GPUs with 16 GB, or one with part of the experts in RAM (One 16 GB card, below);
  12 GiB of free RAM (the expert banks reach the GPUs through the page cache while it starts); the artifact on an
  SSD (below). No expert runs on the CPU, so there is no CPU requirement.
- **Weights**, two ways (42.8 GB of artifact either way):
  - ready to serve, on Hugging Face:
    [`Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash);
    `install.sh --model qwen4-35b` downloads it with the release;
  - converted by you from the official weights,
    [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (BF16, 113.7 GB), on the CPU (26 minutes for the
    text and MTP layers on a Ryzen 9 9900X; 43 GB of disk for the artifact), with Python 3.11, PyTorch and NumPy, from
    the repository root ([weight conversion](docs/weight-conversion.md)):
    ```bash
    hf download Qwen/Qwen4-35B-A3B --local-dir /path/to/Qwen4-35B-A3B
    OMP_NUM_THREADS=16 python3 -m tools.convert --model /path/to/Qwen4-35B-A3B --recipe qwen3_8_flash_next_nvfp4_a16 \
      --components text,mtp,vision --device cpu --name qwen4_35b_a3b_nvfp4_a16_vision \
      --out /path/to/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
    ```

  The recipe is `qwen3_8_flash_next_nvfp4_a16`, Flash-Next's with the routed experts kept for 16-bit activations:
  - routed experts of the 40 layers NVFP4 weights with BF16 activations (W4A16), no calibration data;
  - the other projections (attention, DeltaNet, shared expert, hyper-connections, indexer) and the token embedding
    Q8, the output head Q6, routers and norms BF16;
  - the n-gram table FP8 with one scale per row (20.8 GB);
  - the MTP layer as the text layers, its experts NVFP4 with 4-bit activations scaled from the weights alone;
  - the vision tower Q8 (0.46 GiB).

  The MTP draft head scores a shortlist of 117,053 tokens instead of all 248,320, read from a file beside the artifact
  (the same text, about 6 % faster; Hugging Face has it). For an artifact you converted, write it with:
  ```bash
  python3 tools/qwen4_draft_shortlist.py --prefix 98304 --count-top 32768 \
    --extra-ranking tools/freq_corpus/fixtures/ranking/it.train.counts.i64 --extra-top 8192 \
    --tokenizer /path/to/Qwen4-35B-A3B/tokenizer-compat --out /path/to/qwen4_35b_a3b_nvfp4_a16_vision.draft_shortlist.txt
  ```
- **MTP update (7 December 2026):** Qwen retrained the release's MTP layer (commit
  [`e45bb952`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d); the other
  weights are unchanged), and the artifact on Hugging Face carries it: decode 362 → 421 tok/s, the same text. A copy
  downloaded before updates in place with `tools/capy_flash/update_mtp.py`: it downloads only the MTP layer (0.48 GB of
  the 42.8 GB) and checks the result against the repository's `SHA256SUMS`. Stop the server first; the tool needs only
  Python 3.11, so it runs without a checkout:
  ```bash
  curl -fsSLO https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/tools/capy_flash/update_mtp.py
  python3 update_mtp.py ~/capy-flash/models/qwen4-35b
  ```
- **Draft shortlist (7 December 2026):** the repository also has `qwen4_35b_a3b_nvfp4_a16_vision.draft_shortlist.txt`,
  the tokens the MTP draft head scores; the engine (v0.17.0 or newer) reads it from beside the artifact. Every draft is
  still checked against the whole vocabulary, so the text is the same: decode 420 → 447 tok/s. A copy downloaded before
  gets it with `update_mtp.py` as above, or with
  `hf download Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash qwen4_35b_a3b_nvfp4_a16_vision.draft_shortlist.txt --local-dir ~/capy-flash/models/qwen4-35b`.
- **Launch:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- --model qwen4-35b
  ~/capy-flash/current/serve-qwen4-35b.sh ~/capy-flash/models/qwen4-35b/qwen4_35b_a3b_nvfp4_a16_vision.ninfer   # or the artifact you converted
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17*23?"}]}'
  ```
  The launcher runs `--profile 35b-a3b`: `--tp 2`, every routed expert resident on the GPUs (`--experts resident`:
  each card holds the half with its expert ID parity, 8.65 GiB), INT8 KV, 262,144 tokens of context in VRAM, MTP with 3
  draft tokens, one request at a time, the token embedding and 4 GiB of idle conversations in RAM, prompts prefilled in
  the widest chunk of 8192, 4096, 2048 or 1024 tokens that fits (`--prefill-chunk auto`: 8192 here; the startup line
  `capacity` names it): 13,437 / 13,523 MiB per card, ready in about 5 s with the artifact in the page cache and about
  8 s without. The expert banks are
  mapped from the artifact and copied to the cards through the page cache, not read into RAM first. The n-gram table is not loaded: it stays in the artifact file
  and its rows are read in place, so keep the artifact on an SSD; free RAM lets the page cache hold the rows in use.
  `NINFER_PORT`, `NINFER_DEVICES`, `NINFER_MAX_CONTEXT`, `NINFER_MODEL_ID` and `NINFER_CHAT_TEMPLATE` (a template file
  instead of the artifact's) change the launcher's flags; extra flags after the artifact win over the profile.
- **Images:** add `--vision --vision-device 1 --max-vision-tokens 4096` after the artifact. The tower and its
  workspace go on the second card (13,453 / 13,995 MiB per card); the text of a request without images is the same as
  without `--vision`.
  ```bash
  ~/capy-flash/current/serve-qwen4-35b.sh ~/capy-flash/models/qwen4-35b/qwen4_35b_a3b_nvfp4_a16_vision.ninfer \
    --vision --vision-device 1 --max-vision-tokens 4096
  ```
- **Up to 1,048,576 tokens:** add `--kv-ram-active` and the KV cache stays in pinned RAM, taken as the conversation
  grows ([active KV in RAM](docs/maintainer/active-kv-in-ram.md)), with the same tokens as with the KV in VRAM:
  ```bash
  NINFER_MAX_CONTEXT=1048576 ~/capy-flash/current/serve-qwen4-35b.sh ~/capy-flash/models/qwen4-35b/qwen4_35b_a3b_nvfp4_a16_vision.ninfer \
    --kv-capacity 1048576 --kv-ram-active
  ```
  12,749 / 12,833 MiB per card.
- **Sharing the GPUs with other models:** a shorter context and smaller prompt chunks free VRAM, for example
  `--max-context 16384 --kv-capacity 16384 --prefill-chunk 512 --device-state-slots 0` after the artifact.
  `--expert-host-layers N` then keeps the experts of N layers in RAM, and the cards copy the ones they need over PCIe
  (5.0 x8 here) as they go: 216 MiB of VRAM less per card for each layer after the first, 432 MiB of RAM more per
  layer, the same text, slower. With those flags and nothing else on the cards (12 prompts, 256-token answers):

  | layers in RAM | free per card | decode | an 11,012-token prompt |
  |---|---|---|---|
  | 0 | 5,148 / 5,062 MiB | 487 tok/s | 1.7 s |
  | 3 | 5,578 / 5,492 MiB | 351 tok/s | 2.1 s |
  | 6 | 6,224 / 6,138 MiB | 276 tok/s | 2.6 s |
  | 10 | 7,084 / 6,998 MiB | 214 tok/s | 3.2 s |

- **One 16 GB card:** the same option makes room for the model on a single card, with the experts of 16 of its 40 layers
  in RAM:
  ```bash
  NINFER_DEVICES=0 ~/capy-flash/current/serve-qwen4-35b.sh ~/capy-flash/models/qwen4-35b/qwen4_35b_a3b_nvfp4_a16_vision.ninfer \
    --tp 1 --max-context 65536 --kv-capacity 65536 --prefill-chunk 1024 --expert-host-layers 16
  ```
  96 tok/s and an 11,012-token prompt in 4.1 s with the card at PCIe 5.0 x8 (a wider slot copies faster), 990 MiB of
  VRAM left and about 13 GiB of RAM in use. `install.sh` still asks for two cards for this model: get the release with
  `--model 27b-16gb --no-model` and the model with
  `hf download Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash --local-dir ~/capy-flash/models/qwen4-35b`.
- **Chat format:** the artifact carries the release's tokenizer and chat template (from its `tokenizer-compat/`
  folder), and the server recognizes the Qwen4 format from that template: compact `<think>…</think>` reasoning, tool
  calls, the `developer` role. Prompts are tokenized as the release's reference encoder (`encoding_qwen4.py`) does,
  segment by segment, with the same token ids. Reasoning effort (`reasoning_effort`, `reasoning.effort`,
  `output_config.effort`): `xhigh`, `high` (the default), `low` and `off` or `none`; `minimal` gives `low`, `medium` and
  `adaptive` give `high`, `max` gives `xhigh`; a number is refused.
- **Chinese words in Italian or English replies:** the model now and then writes one («Mappatura架构 del percorso»).
  `--mask-scripts cjk` after the artifact keeps Chinese, Japanese kana and Korean out of its thinking and answers, at no
  measurable cost ([masked scripts](docs/serving/options.md#masked-scripts)). Do not use it if you or your users write
  those languages: the server then cannot write them at all.
- **Speed** (2 × RTX 5070 Ti, the launcher's profile, one request): decode 447 tok/s, 6.67 ms per decode
  round, 67.7 % of the drafted tokens accepted (the 60 short prompts of our greedy gate, 128-token answers,
  temperature 0; 420 tok/s without the draft shortlist, 362 tok/s and 53.5 % with the MTP layer before Qwen's update);
  on ~4k-token prompts with 512-token answers, prose 317, code 501 and JSON with a schema 542 tok/s (296, 468 and 507
  without the shortlist); on a 131,027-token prompt, 503 tok/s (472 without); prefill of a 52,206-token prompt
  8,255 tok/s in 1024-token chunks. The profile's 8192-token chunks prefill prompts of 8k to 114k tokens 16-27 % faster
  than 1024 (31-38 % with `--kv-ram-active`), with the same greedy texts.
- **Quality:** KL divergence against the BF16 release run by the official transformers implementation in FP32
  arithmetic: mean 0.095, median 0.010, same top token at 91.6 % of positions, perplexity ×1.011 (teacher-forced,
  texts of 1,024 tokens in English, Italian, code, math and Qwen4-format chats). On the subsets of
  GSM8K and MMLU-Pro we use to compare Flash-Next builds (questions chosen where builds differ, so the scores do not
  stand for the full benchmarks), with reasoning on: GSM8K 0.932 (of 161), MMLU-Pro 0.697 (of 228).
- **What it does not do (yet):** one GPU, or the routed experts on the CPU (`--experts offload`, which implements
  Flash-Next's expert geometry only); more than one request at a time is not part of the profile (the server accepts
  up to 8 with `--max-concurrency`, the ceiling of the Qwen models, and without `--kv-capacity` they share one KV pool
  of `--max-context` tokens: [speed with several requests](docs/serving/capy-flash.md#profiles)); images together with
  `--kv-ram-active` were not tried.

Support for the dense Qwen4 architecture (`Qwen4ForConditionalGeneration`) ships ready for the 27B: at hidden size
5120 with an indexer of 4 × 128, 4 × 256 or 16 × 256 and rank-640 hyper-connections (with a fused Q8 decode route),
the engine is checked on synthetic checkpoints against the official transformers implementation and an FP64
reference, at tp 1 and tp 2, with MTP.
`tools/ref_q4/day0.sh` checks a Qwen4 release before its weights are downloaded: it reads the configuration and the
tensor headers, converts and runs a synthetic checkpoint of the exact geometry and compares it with the reference
([tools](tools/README.md)).

## Inkling 2 Mini

Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`) is a 128-expert mixture-of-experts model with a looped core.
capy-flash runs it on two 16 GB GPUs from the original checkpoint: the NVFP4
experts of layers 0-19 and the MXFP8 experts of layers 20-23 are copied into the artifact as they are, the dense
weights keep their BF16 values, and nothing is requantized. The published artifact carries two drafters for
speculative decoding, which leave the generated text unchanged
([model card](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash)): a fine-tuned version of the
checkpoint's DSpark drafter (BF16, same architecture; 26 Nov 2026: decode +16 to +23 % on Italian prose and +5 to +18 %
on Italian coding requests, unchanged within 1.5 % in English), and Inco's DFlash2 drafter
([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache-2.0, not retrained,
its projections stored in 8 bits). `--spec auto`, the launcher's default, chooses between them at every step.

- **What you need:** two `sm_120` GPUs with 16 GB, as for the other models; no special RAM or CPU (no expert runs
  on the CPU). Linux; the Windows and MSVC builds of this code are not verified.
- **Weights:** `install.sh --model inkling2-mini` downloads the release and the artifact
  [`Feyd89/Inkling-2-Mini-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash) (20.3 GB,
  with both drafters). The previous file, with the fine-tuned DSpark drafter only, stays there as revision
  [`ceb67a49`](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash/tree/ceb67a49691e6cb953527555461123e656bf09ad)
  (19.7 GB); v0.16.5 and v0.16.6 serve both files with the DSpark drafter and the same text. Converting the checkpoints
  yourself gives the same file with the checkpoint's original DSpark drafter: convert
  [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) and Inco's drafter on the
  CPU (about half a minute), 20.2 GB for the checkpoint plus 20.3 GB for the artifact; Python 3.11 with PyTorch and
  NumPy, from the repository root ([weight conversion](docs/weight-conversion.md#start-with-an-official-recipe)):
  ```bash
  hf download thinkingmachines/Inkling-2-Mini --local-dir /path/to/Inkling-2-Mini
  hf download incoai/Inkling-2-Mini-DFlash2 --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 \
    --local-dir /path/to/Inkling-2-Mini-DFlash2
  python3 -m tools.convert --model /path/to/Inkling-2-Mini --recipe inkling2_mini --components text,mtp,dflash2 \
    --source dflash2=/path/to/Inkling-2-Mini-DFlash2 --device cpu --name inkling-2-mini \
    --out models/capy-flash-inkling2-mini-nvfp4.ninfer
  ```
  `--components text,mtp` keeps the DSpark drafter only (19.7 GB: revision
  [`7c6104e`](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash/tree/7c6104e983567bf4078f64c5b6bb3bbbb3531499)
  of that repository), the default `text` none (19.0 GB); the launcher serves all three.
- **Launch:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- --model inkling2-mini
  ~/capy-flash/current/capy-serve-inkling2-mini.sh ~/capy-flash/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":512}'
  ```
  The launcher runs `--tp 2 --devices 0,1 --max-context 253952 --prefill-chunk 4096 --embedding-host --spec auto
  --draft-tokens 3` (`NINFER_MAX_CONTEXT`, `NINFER_PREFILL_CHUNK`, `NINFER_DEVICES`, `NINFER_PORT`, `NINFER_MODEL_ID`,
  `NINFER_DRAFTER` change them, `NINFER_LOOPCD` and `NINFER_LOOPCD_OMEGA` add LoopCD; extra flags after the artifact win, except that `--embedding-host` has no off switch and changes no result). The context is reserved at startup: 253,952 tokens
  with 4096-token prefill blocks and both drafters leave about 130 MiB free per 16 GB card (the DSpark drafter alone
  about 570 MiB), with the token embedding in pinned host memory (`--embedding-host`: one 0.9 GB copy in RAM that both
  cards read in place, identical results; it also holds the DFlash2 selector's 196 MiB of codebooks). A card that also
  drives a display needs a smaller context (`NINFER_MAX_CONTEXT=229376` leaves about 570 MiB with both drafters).
  Smaller prefill blocks (2048) prefill 6-13 % slower. The block size does not change results on prompts whose last block has
  at least 128 tokens, and can change the rounding of the few tokens of a shorter tail (a mean KL of 1.8e-3 measured
  on a 10-token tail, within the noise between two valid routes); it is not a reduction of precision. `NINFER_DEVICES=0` starts it on one GPU only if that GPU has 32 GB (not
  verified); with 16 GB the launcher refuses. From a build: `build/apps/ninfer-serve <artifact> --tp 2 --max-context
  253952 --prefill-chunk 4096 --embedding-host`.
- **Drafters:** a drafter proposes tokens that the model verifies in one pass; it works with greedy and sampled
  requests, and the text is the same with either drafter, both or none (at temperature 0, and with sampling for the
  same seed). `NINFER_DRAFTER` picks them in the launcher; `--spec` and `--draft-tokens` after the artifact win over
  it, and `ninfer-serve` (or `capy-serve`) started by hand runs without a drafter unless given `--spec`:
  - `auto`, the launcher's default (`--spec auto --draft-tokens 3`): both drafters, and at every step the one that
    proposes, or none (below). It needs an artifact with both (`--components text,mtp,dflash2`, the published one):
    `ninfer-serve` refuses to start without them, and the launcher passes `--spec mtp` instead and says so when the
    artifact's own directory declares no `dflash2` component.
  - `1` or `mtp` (`--spec mtp --draft-tokens 3`): the DSpark drafter alone, whose global layer sees the whole
    context. `--draft-tokens` 1 to 5; 3 was the best measured.
  - `dflash2` (`--spec dflash2 --draft-tokens 3`): Inco's DFlash2 drafter alone, a block drafter that proposes 7 tokens
    per forward and picks them with a candidate selector; it sees the last 2,048 positions. `--draft-tokens` 1 to 7; 3
    was the best measured (against 2 and 7).
  - `0`: no drafter (`--spec off`).
  ```bash
  NINFER_DRAFTER=1 ~/capy-flash/current/capy-serve-inkling2-mini.sh ~/capy-flash/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
  NINFER_DRAFTER=0 ~/capy-flash/current/capy-serve-inkling2-mini.sh ~/capy-flash/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
  ```
  Steps that run forced tokens (thinking budgets), reach the end of the context or run beyond 245,760 tokens of
  context are ordinary steps. The DSpark drafter takes about 1.0 GiB more VRAM per card at the launcher's
  253,952-token context (0.7 GiB at 131,072), both drafters about 0.45 GiB more again. An artifact without the
  selected drafter starts and decodes without it. When few drafts are accepted a drafter can decode slower than
  none. Speed: [benchmarks](#benchmarks).
- **`--spec auto`:** it weighs how many drafts each drafter gets accepted against what its rounds cost, which the
  engine times while it runs (another board or faster kernels count by themselves): it keeps DSpark while the answer
  copies text from far back in the context, tries the other drafter on long prompts, and takes ordinary steps while
  drafting does not pay. On two RTX 5070 Ti against the DSpark drafter (one request, decode, n = 3, LoopCD off / on;
  prompts of the corpus its constants were tuned on): Italian +24 / +23 % at temperature 0 and +19 / +21 % sampled,
  English +14 / +20 %, code +8 to +18 %, long free writing (11-22k tokens) +20 / +23 %; a technical explanation of a
  4.5k-token text −1.9 / −0.7 %, agentic turns at 107-152k tokens +0.1 / −2.2 %. On summaries and essays of documents
  from 4k to 247k tokens (the same documents and instructions as part of that corpus, cut at other lengths or with
  another run prefix, so not independent of it) the faster drafter changes from text to text and inside an answer, and
  256 tokens leave too few rounds to measure both: there it is −4 to +12 % against DSpark and up to 11 % below the
  better of the two (a summary of a 16k-token document without LoopCD, where it stays on DSpark and DFlash2 is
  faster). On C++ code with 5.5k-70k tokens of context (outside the corpus) it is within −3.5 to +4.7 % of DSpark.
  Prefill is 0.3-1.1 % slower. The launcher uses it by default; `NINFER_DRAFTER=1` or `dflash2` keeps one drafter.
  Sampled long free writing still decodes faster without a drafter: `--spec auto` 2 / 7 % below none, DSpark 14 / 18 %.
- **Retuning `--spec auto`:** its constants live in one generated file. `tools/inkling2_tune/tune.sh` regenerates it
  in one command from a corpus of requests (texts and both drafters' drafts recorded with LoopCD off and on, a
  simulator that mirrors the engine step by step, a parity check against the engine's choice; 38 minutes on two RTX
  5070 Ti), and `tools/inkling2_tune/check.sh` serves a few requests per group with `auto`, `mtp` and `dflash2` and
  fails when auto decodes more than 2 % below the better fixed drafter in a group (6 minutes). Both run from a source
  build (`tune.sh` also needs the tests) and need a corpus of your own: ours holds private documents and agent turns.
  Costs alone need no retuning; a changed drafter, LoopCD, chat template or a failing check do
  ([tuning `--spec auto`](docs/maintainer/inkling2-auto-tuning.md)). On this release the check fails on a few answers
  about long documents, the limit above.
- **LoopCD (opt-in, for agentic coding):** contrastive decoding inside the loop
  ([arXiv 2610.02185](https://arxiv.org/abs/2610.02185)). The last six layers and the output head run a second time on
  the state after the first of the core's three passes, and each step's logits move away from that weaker prediction,
  more strongly when the top two tokens are close (ω_max 0.5; `NINFER_LOOPCD_OMEGA` changes it):
  ```bash
  NINFER_LOOPCD=1 ~/capy-flash/current/capy-serve-inkling2-mini.sh ~/capy-flash/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
  ```
  (`--loopcd adaptive` for `ninfer-serve`). Cost after a 4.5k-token prompt: decode −16.5 % with the DSpark drafter,
  −11.5 % without, prefill −10 %; about 0.5 GiB more per card. With both drafters and LoopCD the largest context is
  229,376 tokens (about 70 MiB free per card), and that is what the launcher reserves with `NINFER_LOOPCD=1` unless
  `NINFER_MAX_CONTEXT` is set; with the DSpark drafter alone (`NINFER_DRAFTER=1`) 253,952 tokens leave about 30 MiB
  (with a display on one card, `NINFER_MAX_CONTEXT=229376`). On our private 9-task coding-agent bench (3 runs per task, every patch scored
  blind by Claude Opus 5), with the pi agent, effort none and ω_max 0.5, the score went from 0.26 to 0.39 (paired +0.13;
  the 95 % interval, −0.08 to +0.32, includes no change). Runs that end without a patch went from 12 of 27 to 3, and
  tokens per task halved (50k → 23k); 3 of its 24 patches do not compile, against none of 15. At effort 0.7 the same
  setup scores 0.44, the highest we measured for Inkling; at 0.99, 0.31. An earlier run with OpenCode (effort 0.9,
  ω_max 0.3) went from 0.22 to 0.38, with more patches that did not compile (6 of 21 against 2 of 14). All the runs:
  [agentic coding bench](docs/reports/agentic-bench.md). It changes the text, but not its quality on translation (FLORES-200 Italian↔English,
  COMET, ω_max 0.5: unchanged within noise); chat and math were not measured. Details:
  [serving guide](docs/serving/capy-flash.md#on-inkling-2-mini).
- **What it does:** chat over the same OpenAI and Anthropic endpoints, streaming, reasoning in its own field, tool
  calls, thinking budgets, stop strings, temperature / top-k (up to 20) / top-p / min-p and penalties, reuse of
  the previous conversation's prefix (on the GPUs only), speculative decoding with either drafter or both, and
  images (below). Reasoning cannot be switched off: `enable_thinking=false` selects the lowest effort. The chat
  template is the checkpoint's own.
- **Images:** the published artifact is text only. `python tools/capy_flash/add_vision.py --text <artifact> --out
  <dir>` (from the repository root, with PyTorch and NumPy as for the conversion) writes a copy with the
  checkpoint's image tower (0.64 GB, fetched alone from the pinned checkpoint; 21.0 GB from the published 20.3 GB
  artifact, which stays as it is), and `--vision --vision-device 1` after it loads the tower on the second card
  (about 0.6 GiB of its VRAM: the tower and an 18 MiB handoff, which the first card holds as well):
  ```bash
  python3 tools/capy_flash/add_vision.py --out ~/capy-flash/models/inkling2-mini-vision \
    --text ~/capy-flash/models/inkling2-mini/capy-flash-inkling2-mini-nvfp4.ninfer
  ~/capy-flash/current/capy-serve-inkling2-mini.sh \
    ~/capy-flash/models/inkling2-mini-vision/capy-flash-inkling2-mini-nvfp4_vision.ninfer --vision --vision-device 1
  ```
  With `--vision` among its flags the launcher reserves less context, unless `NINFER_MAX_CONTEXT` is set: 221,184
  tokens with both drafters (196,608 with LoopCD), 245,760 with the DSpark drafter alone (221,184 with LoopCD). Each
  is the largest multiple of 8,192 that starts on two 16 GB cards and answers a 2560x2560 image, with about 130-180
  MiB free per card; `--max-context` after the artifact wins. Images arrive as `image_url` parts, as for the other
  models; one image takes one merged token per 40x40 pixels, up to `--max-vision-tokens` (4,096 by default: a larger
  image is resized to fit), and the images of one prompt up to `--max-prompt-vision-tokens` (32,768; over it the
  request gets HTTP 400 `media_budget_exceeded`). Video and images in `ninfer-perplexity` are not supported.
- **Reasoning effort:** `reasoning_effort` in a Chat Completions request (`reasoning.effort` on Responses,
  `output_config.effort` on Anthropic Messages) selects it: none 0.0, minimal 0.1, low 0.2, medium 0.7, high 0.9,
  xhigh and max 0.99; other names are refused. Chat Completions also takes a number in [0, 0.99]. A request without
  it, or with adaptive, gets `--default-reasoning-effort` when the server sets one, else the template's
  default, 0.9. On the
  [agentic coding bench](docs/reports/agentic-bench.md), with the pi agent and LoopCD, medium scored 0.44, none 0.39
  and 0.99 0.31; no difference excludes zero at 95 %.
- **More than one request:** `--max-concurrency 2` to `16` (with `--no-prefix-reuse`) decodes the active requests
  together, one forward per step for all of them; each request's text is the one it gets alone (greedy, and with
  sampling for the same seed). The requests share one KV pool of `--kv-capacity` tokens (default `--max-context`,
  `auto` takes what fits): a request holds the positions of its prompt and its output limit from admission to the
  end, and one that does not fit waits. With `--spec auto` the drafter follows one request and drafts while it is the
  only one decoding. On two RTX 5070 Ti with LoopCD, 300-token prompts and 512-token answers: 186 tok/s for one
  request, 270, 373, 473 and 551 tok/s in total for 2, 4, 8 and 16 decoding together. Each request of 16 takes about
  90 MiB of fixed state per card besides its KV (`--max-context 32768` leaves a pool of 163,840 tokens with LoopCD).
- **What it does not do (yet):** video; `--lm-head-draft` (refused);
  the context cache with more than one request at a time; more than sixteen; one 16 GB card; `tool_choice` other than automatic; the RAM and disk tiers of the context cache
  (`--disk-cache-dir` is refused) and shared prefixes between conversations; a
  `--kv-dtype` other than `bf16` (refused); continuing a final assistant message. The empty-reply EOS guard is off
  for this model (the server says so at startup).
- **Quality:** not measured with GSM8K or MMLU-Pro. The engine's output is checked against the reference
  implementation with the checkpoint's exact weights, token by token and on greedy generations
  ([validation](docs/maintainer/inkling2-model.md#numerics-and-validation)). With the drafter, the server's text was
  compared with the text without it: identical at temperature 0 and, with sampling, for the same seed, for both
  drafters and `--spec auto`. Test suite of this release: 289 of 289 tests pass, 32 of them at tp 2 on two GPUs.

How the engine implements it: [Inkling 2 model reference](docs/maintainer/inkling2-model.md).

## NemoChonk Nano

NemoChonk Nano is Mistral 5 Nano, released as a preview
([`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)): a
mixture-of-experts model of 95.2B parameters with 6.7B active per token, as Mistral reports, and 1,048,576 tokens of
context. Its 40 blocks mix Gated DeltaProduct layers (a recurrent state updated by three Householder steps per token)
with eight layers of sparse attention, where an indexer picks the 2,048 earlier tokens each token attends to; the
MoE layers route a latent projection of the residual to 10 of 512 experts, and one MTP layer proposes up to three
tokens. capy-flash runs it as a model family of its own, `src/models/mistral5/`
([model reference](docs/maintainer/mistral5-model.md)), on two 16 GB GPUs with the release's weights: the MXFP4
experts as released, the weights Mistral stores in BF16 with an FP8 scale written as the MXFP8 words Mistral's own
implementation computes from them when it loads the model, everything else in BF16. Activations stay 16-bit: the
experts run with BF16 inputs, which Mistral's vLLM implementation quantizes to MXFP8.

- **What you need:** two `sm_120` GPUs with 16 GB, a CPU with AVX-512 (F/BW/VL, BF16) or AVX2 + FMA, and 58 GiB
  of free RAM for the full profile, 38 at least: the 46 GiB of MXFP4 routed experts stay page-locked in host RAM, each
  GPU keeps a cache of the hot experts of its half, and the CPU computes the others. Machines with 64 or 48 GB of RAM:
  see **Less RAM** below. One GPU also works, on a 64 GB machine: see **One GPU** below.
- **Weights:** `install.sh --model nemochonk-nano` downloads the release and the artifact
  [`Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash`](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash)
  (58.7 GB: the artifact in two files, its converter report and the MTP draft shortlist). Converting the checkpoint
  yourself takes about three minutes on the CPU and gives the same artifact
  ([weight conversion](docs/weight-conversion.md#start-with-an-official-recipe)):
  ```bash
  hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano
  python3 -m tools.convert --model /path/to/NemoChonk-Nano/consolidated.safetensors.index.json \
    --recipe mistral5_nano --components text,mtp --device cpu --name nemochonk_nano_95b_a7b_mxfp4_a16 \
    --out models/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer
  ```
- **Images:** the artifact is text only; [the one with images](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash)
  (62 GB, `hf download`; `install.sh` does not fetch it) adds the release's Pixtral tower (component `vision`, BF16,
  3.3 GB). If you have the text one, `python3 tools/capy_flash/add_vision.py --text <artifact> --checkpoint <dir with
  params.json and the tower's safetensors> --out <dir>` writes it. Serve it with `--vision --vision-device N`. The tower stays in page-locked
  RAM and streams through two 48 MiB slots of the encoding GPU while an image encodes (about 0.1-0.4 s per image).
  With the launcher's flags the encoding GPU's workspace grows about 170 MiB and the other GPU's about 50 MiB (the
  tower's work reuses the prefill workspace, so the growth depends on the prefill chunk); decode about 1 % slower. The
  tower adds 3.3 GiB of page-locked RAM, and the launcher counts them: where RAM is short it keeps two layers more in
  VRAM alone (**Less RAM** below: nine instead of seven on a 48 GB machine, decode about 10 % slower than with 96 GB), and
  one GPU starts with 55 GiB free instead of 52. Images in user messages, up to 1540 px a side (55 x 55 merged tokens),
  preprocessed as mistral_common does (OpenCV INTER_AREA, CLIP normalization); prompts with images stay off the disk
  tier. Checked at `--tp 1` and `--tp 2`.
- **Launch:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- --model nemochonk-nano
  ~/capy-flash/current/serve-nemochonk-nano.sh ~/capy-flash/models/nemochonk-nano/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"nemochonk-nano","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":1024}'
  ```
  The launcher runs `--tp 2 --devices 0,1 --max-context 131072 --max-concurrency 1 --spec mtp --draft-tokens 1
  --adaptive-draft 3 --host-kv-mib 4096 --host-state-slots 8 --embedding-host` (`NINFER_MAX_CONTEXT`,
  `NINFER_MAX_CONCURRENCY`, `NINFER_DEVICES`, `NINFER_PORT`, `NINFER_MODEL_ID` change them; extra flags after the
  artifact win, and `--spec` or `--draft-tokens` among them also drop `--adaptive-draft`). A round verifies one to three
  drafts, as many as pay. MTP proposes over
  the draft shortlist beside the artifact (`nemochonk_nano_95b_a7b_mxfp4_a16.draft_shortlist.txt`, 81,920 of the
  262,144 tokens); every draft is verified over the whole vocabulary, so the list changes which tokens can be drafted,
  not which are accepted (greedy texts with and without it parted only at near-ties, within 0.13 in logit). The CPU
  threads for the experts default to one per physical core; `--expert-cpu-threads N` sets them, and the app's Tuning
  measures them.
- **Less RAM:** the launcher fits the experts to the RAM that is free when it starts, and prints what it chose. From
  58 GiB free it also keeps up to 4 GiB of idle conversations there, with less 1 GiB, at the same speed. Below
  55 GiB it passes `--expert-exclusive-layers N`: every expert of the first N layers lives on the GPUs and none of
  them in RAM, 1.6 GiB less per layer. The other layers share the VRAM slots left, so the CPU computes a few more of
  their experts and long prompts take longer. Two 16 GB GPUs hold up to 11 such layers, one GPU 2. The flags after the
  artifact win. Two GPUs on our machine (v0.22.1, prose prompts, one request):

  | free RAM at startup | layers in VRAM alone | RAM in use | decode | a 26,005-token prompt |
  |---|---|---|---|---|
  | 58 GiB | none | 54.8 GiB | 231.5 tok/s | 3.3 s |
  | 55 GiB | none | 51.8 GiB | 231.4 tok/s | 3.3 s |
  | 44 GiB (a 48 GB machine) | 7 | 40.5 GiB | 223.6 tok/s | 3.7 s |
  | 41 GiB | 9 | 37.0 GiB | 209.0 tok/s | 4.6 s |
  | 38 GiB | 11 | 33.6 GiB | 180.0 tok/s | 12.1 s |

- **Several requests:** `NINFER_MAX_CONCURRENCY=3` with `--spec off` after the artifact decodes three requests
  together (up to 8); they share the K/V pool of `--kv-capacity` tokens (default the context).
- **Answers that copy:** `--prompt-lookup` after the artifact also drafts from the text already in the conversation, up
  to 32 tokens a round: a JSON list written again decodes at 697 tok/s, and an ordinary answer is as fast as
  without it ([prompt lookup](docs/serving/options.md#prompt-lookup)).
- **One GPU:** with one id in `NINFER_DEVICES` the launcher serves on that GPU (`--tp 1`) with smaller RAM caches
  (`--host-kv-mib 1024 --host-state-slots 8`); the CPU then computes more of the experts, so the decode is about half
  as fast: 121.0 tok/s on one RTX 5070 Ti with v0.22.0, 50.8 GiB of RAM in use with v0.22.1. It starts with 52 GiB
  free, and from 55 GiB it keeps no layer in VRAM alone. With v0.18.1, in a 64 GiB
  memory limit: 131,072 tokens of context, decode 73-74 tok/s (MTP, one draft; 69 tok/s without drafts), prefill about
  3,200 tok/s on a 5,600-token prompt, 53.9 GiB of RAM in use.
  ```bash
  NINFER_DEVICES=0 ~/capy-flash/current/serve-nemochonk-nano.sh \
    ~/capy-flash/models/nemochonk-nano/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer
  ```
- **Long context:** `--kv-ram-active` keeps the K/V of the attention layers in RAM, one copy that both GPUs read, and
  frees the VRAM for experts; the indexer keys stay on the GPUs. The whole 1,048,576 tokens:
  ```bash
  NINFER_MAX_CONTEXT=1048576 ~/capy-flash/current/serve-nemochonk-nano.sh \
    ~/capy-flash/models/nemochonk-nano/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer --kv-capacity 1048576 --kv-ram-active
  ```
- **Reasoning:** `reasoning_effort` takes `low`, `high` (the default) and `max`; the server maps `none`, `minimal` and
  `off` to `low`, `medium` to `high` and `xhigh` to `max`. Requests that set no sampling get Mistral's recommended
  temperature 1.0, top_p 1.0 and min_p 0.005. Tool calls follow Mistral's format (`[TOOL_CALLS]name[ARGS]{json}`).
- **Measured** on our machine (Ryzen 9 9900X, 2x RTX 5070 Ti 16 GB without P2P):
  - v0.22.0, the launcher's flags: decode, one request, 8 prose prompts with 256-token answers at temperature 0:
    232.4 tok/s on two GPUs (v0.21.0: 155.9) and 121.0 on one (78.6);
  - v0.22.2 against v0.22.1, the same prompts on the same day: a decode round takes 2.9 % less time on two GPUs, about
    2 % less on one;
  - v0.22.0, three requests sent together: 333 tok/s in all with `--spec off` (v0.21.0: 221), 315 with the
    launcher's drafts (212);
  - v0.22.1, one GPU: on 57 turns of recorded agent sessions one to three drafts per round, the launcher's setting from
    this version, decode 4.3 % faster than one (124.8 → 130.2 tok/s); prose the same;
  - v0.19.1, the launcher's flags: on 68 turns of recorded agent sessions one to three
    drafts per round decode 3.5 % faster than one (150.6 → 155.9 tok/s); prefill through the server, no cached prefix:
    5,390 tok/s on a 6,755-token prompt, 6,280 on a 48,463-token one (v0.19.0: 5,110 and 6,040), and 6.5 s for a tool
    conversation of 60 turns and 37,423 tokens (25.1);
  - the rest on v0.18.0. Decode, the same prompts, at 65,536 tokens of context: 144.2 tok/s (MTP, one draft, shortlist;
    55 % of the drafts accepted), 122.1 tok/s without drafts (`--spec off`);
  - prefill through the Engine, the second and third run after loading, no cached prefix: 5,900 tok/s on an
    8,192-token prompt, 5,920 on a 65,525-token one;
  - with the K/V in RAM (`--kv-ram-active`): a 63,996-token prompt prefilled in 11.4 s and decoded at 144.1 tok/s
    (MTP, one draft), the three passkeys hidden in it found. On the development branch of this release: a
    1,039,962-token prompt prefilled in 651 s and decoded at 106 tok/s, the three passkeys at 10, 50 and 90 % of it
    found; at 131,072 tokens of context per request, three requests at once decoded 182 tok/s in all against 92 with
    the K/V in VRAM, as the freed VRAM holds more experts; with one request, decode 3-4 % slower than with the K/V in
    VRAM without drafts and the same with MTP at 65,536 tokens.
- **Checks:** the artifact matches the checkpoint bit for bit (`tools/ref_m5/check_conversion.py`). Against a
  reference implementation written from Mistral's code and run on the CPU, teacher-forced on 512 tokens of natural
  text (the model's own README, no chat template; development branch of v0.18.0): mean KL divergence from the
  reference with FP32 activations 0.0039 at one GPU and 0.0041 at two (95 % interval 0.0029-0.0058), where the same
  reference emulating Mistral's serving precision (dense weights and experts at 8 bits, FP8 KV) is at 0.0069;
  perplexity 4.116 and 4.110 against 4.124 for the FP32 reference and 4.081 for the emulated serving, no difference
  detectable on 511 tokens. Greedy answers part from the reference only where it rates the two tokens within 0.3 of
  each other or, at the engine's precision, picks the engine's token itself (one exception, a step of a tool call on
  one GPU). Through the server the tool call comes back well formed.
- **Accuracy** (development branch of this release with the BF16 Linear race fixed, two GPUs, `--spec off`, three
  requests at once, temperature 0, effort `high`, 5-shot chat with lm-eval, up to 32,768 tokens per answer): GSM8K,
  the first 330 questions, 97.6 % (95 % interval 95.3-98.8); MMLU-Pro, the first 18 questions of each of its 14
  subjects (252), 82.5 % (77.4-86.7). With v0.22.0, the launcher's drafts and the same questions: 97.9 % and 81.3 %, 528
  right answers in all against 530 (McNemar p 0.82). Mistral's model card reports neither benchmark.
- **Limits:** images only with the artifact that has the tower (**Images** above), no video; one or two GPUs; at
  temperature 0 the text can depend on the drafts per round (none, one, one to three) where two tokens are near a tie;
  `tool_choice` automatic only; a preview; accuracy measured on the parts of GSM8K
  and MMLU-Pro above and on our [agentic bench](docs/reports/agentic-bench.md). With a single instruction at the start of a prompt longer than about
  350,000 tokens the model follows it less and less often (at about 524,000 tokens, in 3 tries out of 3, it copied or
  closed the text instead of answering): repeat the question at the end of the prompt, where it answers at 512k and
  1M tokens. Output is not bit-reproducible run to run: which experts sit in VRAM depends on timing.
- **License:** the weights are under the
  [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md)
  (a modified MIT license: companies that offer the model as a service or earn more than 1 billion US dollars a year
  need a commercial license from Mistral); the artifact repository carries it with Mistral's attribution notice.

## Muse Glimmer 1.5

Muse Glimmer 1.5 is Meta's 30B model for agentic work and coding
([`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)), with 1,048,576 tokens of
context. Its text model is a dense transformer of 52 layers: 39 attend over a sliding window of 2,048 tokens with RoPE
and 13, every fourth, over the whole context without RoPE; each layer normalizes before and after its attention and
its feed-forward block, gates the attention output with a sigmoid, and the logits are softcapped. Meta trained it with
quantization in the loop and publishes the NVFP4 weights as a ModelOpt checkpoint, together with an NVFP4 DFlash2
drafter. capy-flash runs it as a model family of its own, `src/models/glimmer/`
([model reference](docs/maintainer/glimmer-model.md)), entirely on two 16 GB GPUs, from that release as published: the
NVFP4 codes, scales and divisors are copied and nothing is requantized. The feed-forward projections take the
checkpoint's static activation scales (W4A4) on prompt chunks of more than 16 tokens and BF16 activations when
decoding; the attention projections, the token embedding and the output head take BF16 activations; the logits are
FP32.

- **What you need:** two `sm_120` GPUs with 16 GB, as for the other models; no special RAM or CPU (nothing runs on the
  CPU). It does not run on one 16 GB card.
- **Weights:** `install.sh --model muse-glimmer` downloads the release and the artifact
  [`Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash)
  (17.6 GB, with the DFlash2 drafter). Converting the checkpoints yourself gives the same weights: 17.4 GB for the NVFP4
  checkpoint and 1.9 GB for the drafter, converted on the CPU with Python 3.11, PyTorch and NumPy, from the repository
  root ([weight conversion](docs/weight-conversion.md#start-with-an-official-recipe)):
  ```bash
  hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
    --local-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4
  hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --revision 29586efd3008f8df8f0c6fd573ec283e3cd85e43 \
    --local-dir /path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant
  python3 -m tools.convert --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 --recipe muse_glimmer_nvfp4 \
    --components text,dflash2 --source dflash2=/path/to/Muse-Glimmer-1.5-30B-NVFP4-assistant --device cpu \
    --out models/muse-glimmer-1.5-nvfp4.ninfer
  ```
  Without `--components text,dflash2 --source ...` the artifact has no drafter, and the launcher decodes without one.
- **Launch:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- --model muse-glimmer
  ~/capy-flash/current/serve-muse-glimmer.sh ~/capy-flash/models/muse-glimmer/muse-glimmer-1.5-nvfp4.ninfer
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":1024}'
  ```
  The launcher runs `--profile muse-glimmer`: `--tp 2 --devices 0,1 --kv-dtype bf16 --max-context 786432
  --max-concurrency 1 --embedding-host --prefill-chunk 4096`, and `--spec auto --draft-tokens 7 --adaptive-draft 15`
  when the artifact has the drafter: for every decode step the engine takes a round of drafts or an ordinary step, from
  the drafts the answer gets accepted and what a round and a step cost at its context, which it times at startup and
  while it runs; a round proposes 7 drafts, or 15 where many are accepted, and verifies the ones likely enough to pay
  (`NINFER_MAX_CONTEXT`, `NINFER_DEVICES`, `NINFER_PORT`, `NINFER_MODEL_ID` change them; extra flags after the artifact
  win: `--spec off` decodes without drafts, `--spec dflash2` drafts in every step, `--draft-tokens N` takes 1 to 7, or
  1 to 15 with `--spec dflash2`). The drafter leaves the greedy text as it is without it: a verified position computes
  the same bits as a decode step. The 39 windowed layers keep a ring of K/V of fixed size; the 13 global layers keep
  BF16 K/V pages, 6,656 bytes per token on each GPU.
- **Long context:** the launcher's 786,432 tokens leave about 1.3 GiB free on each card. The model's whole 1,048,576
  tokens fit two cards that run nothing else, with about 0.2 GiB free on each:
  ```bash
  NINFER_MAX_CONTEXT=1048576 ~/capy-flash/current/serve-muse-glimmer.sh \
    ~/capy-flash/models/muse-glimmer/muse-glimmer-1.5-nvfp4.ninfer
  ```
  A round of 7 drafts costs 1.3 to 1.4 ordinary steps at every context up to 786k tokens, so drafting pays at long
  contexts as at short ones.

  With `--kv-dtype k8v4` after the artifact the 13 global layers keep their keys in INT8 and their values in NVFP4,
  2,652 bytes per token instead of 6,656: the whole 1,048,576 tokens then leave 3.6 GiB free on each card, and the
  attention of those layers takes about half the time from 64k tokens on, so a new prompt of 255k tokens is read in
  54 s instead of 77. It is reduced precision, so it is off by default: in nine prompts of 128k tokens, each with 48
  access codes and passwords that look alike hidden in it, it finds 361 of the 432 details where BF16 finds 360 (8
  lost, 9 gained) and the mean probability of the right answer is 79.9 % against 80.5 % (−0.6 points, 95 % interval
  −1.6 to +0.5) ([what was measured](docs/serving/capy-flash.md#on-muse-glimmer-15)).
- **Several requests:** `--max-concurrency N` (N up to 16) after the artifact decodes N requests together; they share a
  K/V pool of `--kv-capacity` tokens (default the context) with the conversations the context cache keeps, and up to
  four of them draft together (7 drafts each for one or two, 4 for three, 3 for four); five or more decode without
  drafts:
  ```bash
  ~/capy-flash/current/serve-muse-glimmer.sh ~/capy-flash/models/muse-glimmer/muse-glimmer-1.5-nvfp4.ninfer \
    --max-concurrency 3
  ```
- **Images:** the published artifact is text only. `add_vision.py` (from the repository root, with PyTorch and NumPy as
  for the conversion) writes a copy with the image tower of Meta's BF16 release, at full precision (3.84 GB, fetched
  alone from the pinned checkpoint; 21.4 GB in all), and `--vision --vision-device 1` after it serves images:
  ```bash
  python3 tools/capy_flash/add_vision.py --out ~/capy-flash/models/muse-glimmer-vision \
    --text ~/capy-flash/models/muse-glimmer/muse-glimmer-1.5-nvfp4.ninfer
  ~/capy-flash/current/serve-muse-glimmer.sh \
    ~/capy-flash/models/muse-glimmer-vision/muse-glimmer-1.5-nvfp4_vision.ninfer --vision --vision-device 1
  ```
  The tower waits in page-locked RAM (3.6 GiB) and passes through the second card for each new image, so the context
  stays 786,432 tokens and text answers do not change. An image takes one token per 28 x 28 pixels, up to 4,096; the
  first token comes after 0.4 s with a chart, 1.2 s with a page of text and 1.9 s with the largest image
  ([details](docs/serving/capy-flash.md#on-muse-glimmer-15)). No video.
- **Reasoning:** it starts at `xhigh`, the template's default and the longest, and cannot be switched off:
  `reasoning_effort` takes `low`, `medium`, `high` and `xhigh`, and `none`, `off`, `minimal` and
  `enable_thinking=false` give `low`. The server keeps half of `max_tokens`, at most 8,000 tokens, for the answer: a
  reasoning that gets there is closed and the answer follows ([`--answer-reserve`](docs/serving/options.md)). For quick
  answers ask for `low`:
  ```bash
  curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"muse-glimmer-1.5","messages":[{"role":"user","content":"What is 17*23?"}],"reasoning_effort":"low","max_tokens":1024}'
  ```
  Requests that set no sampling get the checkpoint's temperature 1.0, top_p 0.95 and top_k 64. The chat template is the
  checkpoint's own, carried in the artifact: the model writes its reasoning, its answer and each tool call as messages
  of their own, and the server returns them as reasoning, content and tool calls, streamed or not, over the OpenAI and
  Anthropic endpoints.
- **Measured** on our machine (Ryzen 9 9900X, 2x RTX 5070 Ti 16 GB without P2P), v0.19.0 with the launcher's flags:
  - decode, one request, 8 prose prompts with 256-token answers at temperature 0 (the default effort, `xhigh`; the
    server's answer reserve ends the reasoning at 128 of the 256 tokens): on v0.22.0, 198.1 tok/s with `--spec auto`,
    the default (v0.21.0: 181.9), and 97.8 without drafts (`--spec off`), with the same texts; v0.19.1 gave 174.5, and
    173.2 with `--spec dflash2` (a round of 7 drafts in every step, 1.53 accepted per round);
  - prefill through the server, no cached prefix: 7,430 tok/s on an 8,190-token prompt, 5,810 on a 63,283-token one
    (10.9 s);
  - long context, on the development branch of this release with `NINFER_MAX_CONTEXT=1048576`: the three passkeys
    hidden at 10, 50 and 90 % of a prompt found at 130,027, 523,244 and 1,047,545 tokens; the 1,047,545-token prompt
    prefilled in 934-946 s and the 523,244-token one in 266-269 s; a 256-token summary of them then decoded at 52.4
    and 67.2 tok/s without drafts. v0.19.1 drafts there too: three 256-token answers (prose, code, reasoning) over a
    523,000-token prompt decode at 114.1, 146.1 and 206.7 tok/s with `--spec auto` (v0.19.0: 65.7, 73.6 and 87.1);
  - several requests, v0.19.1, `--max-concurrency 4` or `8` after the artifact, the same prose prompts sent together,
    tokens per second in all, the reading of the prompts included: 224-231 with two requests, 310-314 with three,
    376-398 with four, against 178, 255 and 325 without drafts; 541 with eight, which take no drafts, and 564 there
    with `--spec off`;
  - context cache, v0.19.1: two conversations of about 81,000 tokens taking turns wait 0.09 s per turn (15 s when
    each is read again); a second conversation with the same 18,231 tokens of system message and tools waits 0.02-0.04
    s, the first one 2.6.
- **Checks:** the artifact matches the checkpoints bit for bit (`tools/ref_gl/check_conversion.py`: 709 parameters,
  0 differences). Against a reference implementation written from vLLM's code and run on the CPU, teacher-forced
  (development branch of this release), on 512 tokens of natural text (another model's README, no chat template):
  perplexity 4.057 when the feed-forward projections take BF16 activations, as in decoding, and 4.117 when they take
  the checkpoint's FP4 activations, as in prompt chunks; the reference with the NVFP4 weights gives 4.059 and 4.050 at
  the same two precisions (the second is vLLM's serving precision), and with the BF16 release and FP32 activations
  4.091. Mean KL divergence from the BF16 reference: 0.031 and 0.052, where the NVFP4 reference is at 0.032 and 0.054.
  On a chat prompt of about 8k tokens of natural text, with FP4 activations: perplexity 9.748 against 9.814 for the
  NVFP4 reference at vLLM's precision and 8.534 for the BF16 one, KL 0.224 against 0.226. Tokenizer, chat template
  and tool-call parsing match the checkpoint's Hugging Face tokenizer, its Jinja template and vLLM's parser on the test
  fixtures; greedy text is the same with and without the drafter.
- **Accuracy** (development branch of this release, the profile with `--max-concurrency 3 --no-prefix-reuse` and the
  DFlash2 drafter, three requests at once, temperature 0, effort `high`, 5-shot chat with lm-eval, up to 32,768 tokens
  per answer): GSM8K, the first 330 questions, 98.8 % (95 % interval 96.9-99.5); MMLU-Pro, the first 18 questions of
  each of its 14 subjects (252), 81.0 % (75.7-85.3). Meta's model card reports neither benchmark.
- **Limits:** no video (the release reads it), and images only with the tower added to the artifact; two 16 GB GPUs;
  BF16 KV, or `k8v4` on the global layers in reduced precision; one request at a time in the profile; the context
  cache keeps several conversations on the GPUs while they fit
  ([details](docs/serving/capy-flash.md#on-muse-glimmer-15)) and has no Host or disk tier; `tool_choice` automatic only;
  accuracy measured on the parts of GSM8K and MMLU-Pro above and on our [agentic
  bench](docs/reports/agentic-bench.md), with BF16 KV; with BF16 KV the whole 1,048,576 tokens of context only on two
  cards that run nothing else.
- **License:** the weights and the drafter are under the
  [Apache License 2.0](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/main/LICENSE), and their use
  under Meta's [Muse Glimmer Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md);
  the artifact repository carries both.

## The capy-flash app (alpha)

[`app/`](app) is a local window for the engine, **in alpha**: it can change from one release to the next and has been
used on few machines. On Linux with suitable GPUs it checks the machine as `install.sh` does, downloads and verifies
the release and a model that fits, starts and stops the engine with the release's launchers, tunes the settings that
keep the precision of every operation, and chats with it (streaming, reasoning, speed of every answer). On a Mac, or anywhere
the engine cannot run, it is a chat window for a capy-flash (or other OpenAI-compatible) server elsewhere. Python 3.9+,
standard library only.

```bash
curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/app/install.sh | bash
```

That adds the app's icon (macOS: `~/Applications`, Linux: the applications menu) and opens its window; the same line
again updates it. No sudo, nothing system-wide. From a clone of this repository, `app/launch/capy-app` opens it without
installing anything.

It is not in the release tarball yet; network access from other machines, unloading when idle and starting at login
are not there yet. Problems: [open an issue](https://github.com/ValerioDolci/capy-flash/issues) with what the app
showed and its engine log. Everything else: [app/README.md](app/README.md).

## Run it other ways

### Build
From source it takes CMake 3.28 or newer, Ninja, the CUDA 13.1 toolkit, GCC 12 to 15 (the release is built with 15 on
Ubuntu 26.04, with 13 on 24.04, by the [Dockerfile](Dockerfile)) and the development packages of FFmpeg 5.1 or newer and
libcurl. On Ubuntu 24.04 or newer:
```
sudo apt install build-essential cmake ninja-build pkg-config libavcodec-dev libavformat-dev libavutil-dev \
  libswscale-dev libcurl4-openssl-dev
```
```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=OFF -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
ninja -C build apps/ninfer-serve
build/apps/ninfer-serve <dir>/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer --profile flash-next --model-id capy-flash \
  --chat-template tools/chat_templates/qwen3_8.jinja
```
Or take the prebuilt tarball of a [release](https://github.com/ValerioDolci/capy-flash/releases) (Ubuntu 26.04 or
24.04, `sm_120a`), which has the launchers ([tools/release](tools/release/README-release.md)).

### Profiles
`--profile NAME` applies the tested configuration of a model; flags given on the command line override it, in any
order. `ninfer-serve --help` and [docs/serving/capy-flash.md](docs/serving/capy-flash.md#profiles) list the full expansions.

| profile | for | in short |
|---|---|---|
| `flash-next` | Flash-Next on two GPUs (the launcher's default) | `--tp 2`, INT8 KV, elastic KV / expert slots, 262,144 tokens, MTP 3, 4 GiB of idle KV and 8 conversation states in RAM, embedding in RAM |
| `flash-next-multi` | Flash-Next on two GPUs for 2-3 clients at once (agents) | `flash-next` with 3 requests at a time, the KV in RAM (`--kv-ram-active`) for 786,432 tokens in all, MTP 1 |
| `flash-next-1gpu` | the 64 GB edition on one GPU (`NINFER_DEVICES=0`) | the same on one device, 1 GiB of idle KV and 8 states in RAM |
| `27b` | Qwen3.8-27B NVFP4 on two GPUs | `--tp 2`, INT8 KV, 196,608 tokens, DFlash2 7 (MTP 3 with an artifact without the DFlash2 drafter), Vision, 8 GiB of context cache in RAM |
| `27b-16gb` | Qwen3.8-27B 3-bit on one GPU | INT8 KV, 65,536 tokens, MTP 3 with prompt lookup, Vision, embedding in RAM (13.9 GB of VRAM) |
| `muse-glimmer` | Muse Glimmer 1.5 on two GPUs | `--tp 2`, BF16 KV, 786,432 tokens, one request at a time, a DFlash2 round of 7 or an ordinary step chosen for every step (`--spec auto`; no drafter with an artifact without it), embedding in RAM |
| `35b-a3b` | Qwen4-35B-A3B on two GPUs | `--tp 2`, every routed expert resident on the GPUs, INT8 KV, 262,144 tokens, MTP 3 (one draft per request in rounds of three or more requests), 4 GiB of idle KV and 8 conversation states in RAM, embedding in RAM, the widest prefill chunk that fits (`--prefill-chunk auto`) |

For the 64 GB edition on two GPUs add `--host-kv-mib 1024 --host-state-slots 2` to `--profile flash-next` (smaller RAM
caches); `install.sh --model flash-next-64gb` prints that command.

For long contexts on Flash-Next, add `--kv-ram-active` to either Flash-Next profile (on Qwen4-35B-A3B it takes the
context to 1,048,576 tokens: [its section](#qwen4-35b-a3b)): the KV cache stays in pinned RAM,
taken as the conversations grow (about 1.7 GiB per GPU for 262k tokens, 3.4 GiB on one GPU), and the VRAM it frees
goes to expert slots. Same tokens; within a few per cent of the default speed
([costs](docs/maintainer/active-kv-in-ram.md#cost)). For several long conversations at once add
`--max-concurrency N --kv-capacity T` (T tokens for all of them together; the RAM follows what they use). Prompts are
prefilled one at a time: a request waits at most `--pending-timeout-ms` (default 10 minutes) for the others.

Past the native 262,144 tokens, `--rope-yarn-factor F` (1 to 4) raises the accepted `--max-context` to 262,144 × F
and applies YaRN as Hugging Face does (`rope_type: "yarn"`) to every text RoPE on every GPU, the Flash-Next QSA
indexer and MTP layer included. Off by default; experimental: it costs perplexity, and its quality past the native
window is not measured ([docs/serving/options.md](docs/serving/options.md)).

### Docker
[docker/Dockerfile.release](docker/Dockerfile.release) packs a release tarball on Ubuntu 26.04, whatever the
distribution of the machine (builds in about a minute; the root [Dockerfile](Dockerfile) compiles from source instead,
on Ubuntu 24.04). It needs the NVIDIA Container Toolkit:
```
docker build -f docker/Dockerfile.release -t capy-flash .
docker run --gpus all -p 8080:8080 -v ~/capy-flash/models:/models capy-flash \
  /models/flash-next/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer --profile flash-next --host 0.0.0.0 \
  --model-id capy-flash --chat-template /opt/capy-flash/chat_templates/qwen3_8.jinja
```
Tested with rootless Podman and the two GPUs passed through (Flash-Next loads its 64.6 GiB of page-locked experts
without extra limits).

### Model weights
Ready to serve on Hugging Face, all in the [capy-flash collection](https://huggingface.co/collections/Feyd89/capy-flash)
(`install.sh --model` downloads one of these; each has its `SHA256SUMS`):
- [`Feyd89/Qwen3.8-Flash-Next-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Qwen3.8-Flash-Next-NVFP4-capy-flash)
  (126.6 GB, the default; NVIDIA Open Model License together with the Qwen Community License of Qwen3.8-Flash-Next).
  Or convert `nvidia/Qwen3.8-Flash-Next-NVFP4` yourself in one command:
  `python tools/capy_flash/convert.py --model <checkpoint dir> --out <dir>`. It runs `python -m tools.convert --recipe
  qwen3_8_flash_next_nvfp4_idxbf16_gdnq8 --components text,mtp` (experts NVFP4 as published, indexer BF16, GDN Q8,
  about 5 minutes on a GPU, about 127 GB) and `tools/qwen4_draft_shortlist.py`. The conversion keeps NVIDIA's MTP
  head; the published artifact has one retrained on this engine's output, which gives the same greedy output with more
  drafts accepted, so a faster decode. The previous text artifact, with NVIDIA's MTP head, stays available as revision
  `v0.5.4` (`hf download ... --revision v0.5.4`).
- [`Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash`](https://huggingface.co/Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash)
  (the same plus the Q8 vision tower; download by hand, serve with `--vision`; or `convert.py ... --vision`).
- [`Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash`](https://huggingface.co/Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash)
  (108.9 GB, the 64 GB edition: ISTA-DASLab's GSQ-RCO experts, the rest as above).
- [`Feyd89/Qwen3.8-27B-GSQ-3bit-capy-flash`](https://huggingface.co/Feyd89/Qwen3.8-27B-GSQ-3bit-capy-flash) (12.5 GB,
  ISTA-DASLab's 3-bit GSQ 27B plus the official MTP layer; recipe `qwen3_8_27b_gsq3`).
- [`Feyd89/Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer`](https://huggingface.co/Feyd89/Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer)
  (19.2 GB, the 27B for two GPUs with the DFlash2 drafter, `qwen3_8_27b_quasar_nvfp4_dflash2.ninfer`; the earlier 17.4 GB file
  without it stays there and decodes with MTP; [model card](model-cards/Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer/README.md)).
- [`Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash)
  (42.8 GB, Qwen4-35B-A3B for two GPUs, with its vision tower): [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  (Apache-2.0) converted from BF16 with the recipe `qwen3_8_flash_next_nvfp4_a16` (`--components text,mtp,vision`):
  routed experts NVFP4 weights with BF16 activations, the rest Q8 with a Q6 head, the n-gram table FP8
  ([above](#qwen4-35b-a3b)).
- [`Feyd89/Inkling-2-Mini-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Inkling-2-Mini-NVFP4-capy-flash)
  (20.3 GB, Inkling 2 Mini with two drafters, for two GPUs): the released weights of
  [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache-2.0)
  repackaged without requantizing, a fine-tuned DSpark drafter and Inco's DFlash2 drafter
  ([`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), Apache-2.0); the recipe
  `inkling2_mini` with `--components text,mtp,dflash2` builds the same file with the checkpoint's original DSpark
  drafter ([above](#inkling-2-mini)). Revision `ceb67a49` keeps the previous file, with the DSpark drafter only.
- [`Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash)
  (17.6 GB, Muse Glimmer 1.5 with its DFlash2 drafter, for two GPUs): the NVFP4 release of
  [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0 with Meta's
  usage policy) and its NVFP4 drafter repackaged without requantizing; the recipe `muse_glimmer_nvfp4` with
  `--components text,dflash2` builds the same file ([below](#muse-glimmer-15)).
- [`Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash`](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash)
  (58.7 GB, text) and
  [`Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash`](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash)
  (62 GB, the same plus the release's BF16 vision tower; download by hand, serve with `--vision`): Mistral's release
  repackaged without requantizing ([above](#nemochonk-nano)).

How the engine runs these models, every server flag, the RAM tiers, the chat template and the CPU threads:
[docs/serving/capy-flash.md](docs/serving/capy-flash.md). Environment variables and diagnostics:
[docs/capy-flash/diagnostics.md](docs/capy-flash/diagnostics.md). All documentation: [docs/README.md](docs/README.md).

### Optional speed switches

Three server options affect prefill speed or precision: one for Flash-Next's dense Q8 projections, one for
the 27B's attention on long prompts, and one for the Qwen4 TP2 prefill exchange (Qwen4-35B-A3B and
Qwen3.8-Flash-Next, on both direct-P2P and pinned-host routes). `--q8-a8` and `--attn-pv-f16acc` are
**off by default**; `--tp-ar-payload` defaults to `fp16`, with lossy `int8` opt-in. Pass them to the
server, e.g. `ninfer-serve ... --attn-pv-f16acc`; the environment variable in each row sets the same
switch.

| Option (variable) | Applies to | What it changes | Prefill gain (2x RTX 5070 Ti, fresh prompts) | Loss, our measurements |
|---|---|---|---|---|
| `--tp-ar-payload fp16\|int8` (`NINFER_TP_AR_PAYLOAD`) | Qwen4-35B-A3B and Qwen3.8-Flash-Next TP2 prefill MoE and applicable mixer output (direct P2P or pinned host; no effect on the 27B) | `int8` (opt-in) carries int8 codes with an FP16 scale per 32 rows instead of FP16, with FP16 fallback when rows are not a multiple of 32; explicit `fp16\|int8` overrides the variable and the choice resolves per Program at planning time; decode MoE stays FP32 | historical pinned-host Flash-Next only: +7-8 % | historical pinned-host Flash-Next only: perplexity −0.22 % (NVFP4), −0.26 % (GSQ-RCO): within noise |
| `--q8-a8 128` or `32` (`NINFER_Q8_A8`) | Flash-Next | the dense Q8 projections of the prefill run with int8 activations on the int8 tensor cores | +7-8 % | perplexity +0.21 % (NVFP4), +0.004 % (GSQ-RCO): within noise |
| `--attn-pv-f16acc` (`NINFER_ATTN_PV_F16ACC=1`) | the 27B (Flash-Next unchanged) | the INT8-KV prefill attention sums P x V of each 64-key tile in FP16 before adding it to the FP32 accumulator (GeForce Blackwell runs FP16 accumulation at twice the rate) | +6 % at 16k, +18 % at 64k, +25 % at 128k | perplexity +1.1 % on the full 64k corpus (p 0.29, all of it from one English domain); GSM8K (1,319) 0.9629 vs 0.9666 (p 0.23); MMLU-Pro (504) 0.8095 = 0.8095; long-context retrieval at 64k and 126k unchanged |

The lossy switches change individual tokens, so they stay opt-in. The `--tp-ar-payload` figures above are
historical pinned-host Flash-Next measurements on the documented 2x RTX 5070 Ti workload, not current direct-P2P
route, Qwen4 or INT8 claims; the `--q8-a8` figures are unchanged. `--attn-pv-f16acc` moves the 27B's perplexity more,
but its answers and long-context retrieval held. The two Flash-Next switches together (historical pinned-host
Flash-Next measurement on Flash-Next NVFP4, with the lossless kernel receive of the prefill exchange, on by default
without P2P since v0.11.1): prefill +13.8 % at 30k and +14.3 % at 100k tokens over the v0.11.0 defaults, GPU clocks locked
at 2.1 GHz; GSM8K (1,319 questions) 0.9788, against 0.9811
for vLLM on a GB300 (McNemar p 0.38); MMLU-Pro (504 questions) 0.8472, against 0.8492 for the default under the same
conditions (paired, p 1.0). Details in [docs/capy-flash/diagnostics.md](docs/capy-flash/diagnostics.md).

## Benchmarks

Every speed measurement of v0.16.6 on our machine (AMD Ryzen 9 9900X, 96 GB DDR5-5600, 2x RTX 5070 Ti 16 GB on PCIe 5.0
x8 + x8 without P2P, free clocks) is in the [speed report](docs/reports/capy-flash-v0.16.6-speed-report.pdf) (PDF) and its
[interactive guide](https://valeriodolci.github.io/capy-flash/report/), by engine part: the measured ceilings of the machine and
how close each model gets to them, where the decode time goes, drafters at one request and with concurrent clients,
prefill and long context, memory and start-up, llama.cpp on the same machine, and the version history. The main numbers:

| model, edition | GPUs | decode, one request: no drafter → launcher default | 8 concurrent clients: highest throughput | prefill at ~131k tokens (time to first token) |
|---|---|---|---|---|
| Qwen3.8-27B NVFP4 | 2 | 93.2 → 169.2 tok/s (DFlash2 7) | prose 778.9 tok/s (MTP 3); code rewriting 1,354.2 (DFlash2 7) | 4,088 tok/s (32.04 s) |
| Qwen3.8-27B 3-bit | 2 | 118.3 → 213.4 (MTP 3) | 628.3 (no drafter) | |
| Qwen3.8-27B 3-bit | 1 | 64.1 → 124.4 (MTP 3 + prompt lookup) | | 2,501 at 58,809 tokens (23.5 s) |
| Flash-Next NVFP4 | 2 | 113.2 → 158.8 (MTP 3) | 193.2 (no drafter) | 6,691 (19.58 s) |
| Flash-Next NVFP4 | 1 | 70.5 → 82.1 (MTP 3) | | |
| Flash-Next 64 GB | 2 | 136.2 → 197.5 (MTP 3) | 369.1 (no drafter) | 5,915 (22.1 s) |
| Flash-Next 64 GB | 1 | 85.0 → 112.2 (MTP 3) | | 4,154 (31.5 s) |
| Inkling 2 Mini | 2 | 205.0 → 255.1 (`--spec auto`); 205.0 with DSpark 3 alone, 255.1 with DFlash2 3 alone | | |
| Muse Glimmer 1.5 | 2 | 97.8 → 198.1 (`--spec auto`) | | 5,810 at 63,283 tokens (10.9 s) |

One request: 8 prose prompts, 256-token answers, temperature 0, total tokens over total decode time. Concurrent
clients: each sends its next prompt as soon as its answer ends, throughput over a 40 s window; with more clients the
best draft window gets narrower (report §7). Prefill: cold source-code prompts, the launcher's flags. Empty cells were
not measured in that configuration. Muse Glimmer 1.5 was measured in the same way, its decode on v0.22.0 and
its prefill on v0.19.0.

**Reported by users** (not reproduced by us):

| setup | model, edition | version | measured | result | source |
|---|---|---|---|---|---|
| AMD EPYC 7F52 16 cores (Zen 2, AVX2), 2x RTX 5080 (overclocked) | Flash-Next NVFP4 | v0.7.2 built with CUDA 13.4 | agentic replay (53 turns, greedy): decode median | 141.3 tok/s with automatic threads; 144.4 with `--expert-cpu-threads 15` and `taskset -c 0-15`; release tarball (CUDA 13.1) 137.6; v0.7.1 tarball 121.8 | [issue #11](https://github.com/ValerioDolci/capy-flash/issues/11) |
| same | same | same | own measurement, not greedy | prefill at 131k 5,541 tok/s; time to first token 22.1 s at 131k, 1.15 s at 1k | [issue #11](https://github.com/ValerioDolci/capy-flash/issues/11) |
| AMD Threadripper PRO 5975WX (AVX2), 2x RTX PRO 4000 Blackwell 24 GB (145 W), Proxmox LXC | Flash-Next 64 GB (GSQ-RCO) | v0.7.1 built from source, CUDA 13.3 | decode / prefill / local aider coding benchmark | decode ~100-114 tok/s on prose, ~140-155 on reasoning; prefill at 40k ~3,300 tok/s; aider 145-146 of 148 | [issue #22](https://github.com/ValerioDolci/capy-flash/issues/22) |

**Quality** against the GB300 reference (NVIDIA's NVFP4 checkpoint served by vLLM on a GB300, same prompts, paired):

| model, version | GSM8K (reference) | MMLU-Pro (reference) |
|---|---:|---:|
| Flash-Next NVFP4, v0.6.0 | 0.9750 (0.9810), 1,319 questions; 9 / 1 discordant, McNemar p 0.02 | 0.8413 (0.8452), 1,008 questions: non-inferior (difference -0.40 pt, lower bound -1.85 pt, margin -2.5 pt) |
| Flash-Next NVFP4, v0.7.0 | 0.985 (0.985), 330 questions | 0.829 (0.849), 252 questions; paired with v0.6: no difference |
| Flash-Next 64 GB, v0.7.0 | 0.982 (0.985), 330 questions | 0.837 (0.849), 252 questions |
| Qwen3.8-27B 3-bit, v0.7.0 | 0.968 (0.968), 1,319 questions | 0.69-0.71, about 0.72 with the empty-reply guards (0.78), 252 questions |

The v0.6.0 release binary was checked on the first 330 / 252 questions (GSM8K 0.979, MMLU-Pro 0.841). Output is not
bit-reproducible run to run (which experts sit in VRAM depends on timing), so two runs of the same build differ by a
few questions. The 3-bit 27B loses MMLU-Pro points mostly because more answers run out of their 8,192
tokens while reasoning; the v0.7 empty-reply guards bring back the ones that stopped inside their reasoning (9 of 9,
all correct: about +3.6 points, estimated on those questions). Agent tasks (2026-10-14 build): 5 multi-step coding
tasks of a private task bank, 4 runs each, OpenCode with the model's sampling: 20/20 solved, 42.9k generated tokens per
run (the GB300 reference: 26.5k), no malformed tool call in 1,124. The 9-task coding-agent bench (October to December
2026: Claude models as reference points, Flash-Next, the 27B, Inkling 2 Mini and Qwen4-35B-A3B, scored blind by
Claude Opus 5): [agentic coding bench](docs/reports/agentic-bench.md).

## Known limits
- Flash-Next's profiles serve one request at a time (`--max-concurrency 1`) and only the machine above is tested. With
  `--max-concurrency 2` to `8` the decode of the requests is batched (v0.16.6, [speed report](docs/reports/capy-flash-v0.16.6-speed-report.pdf)
  §7 and §12): on short prompts no drafter gives the highest throughput at 8 clients (193.2 tok/s on the NVFP4 edition,
  369.1 on the 64 GB one), and with MTP 3 the NVFP4 edition decodes fewer tokens per second in all at 4 and 8 clients
  than at one. Four requests of 30-32k tokens with the launcher's flags and `--max-concurrency 4`, each reusing its own
  cached prefix, stopped the engine at admission with `std::bad_alloc` up to v0.16.6; since v0.16.7 they are admitted
  (fixed by #129). RAM is the limit: with Flash-Next loaded about 10 GB of the 96 GB stay free, about 400k tokens
  of int8 KV in RAM at tp 2. The server accepts up to 8 (`--max-concurrency`); the 27B NVFP4 was measured at 1 to 8.
- With several requests decoding, an answer that outgrows its KV window when the GPUs are full first moves idle cached
  conversations to RAM (or drops them without a RAM tier); only if that cannot free a page does it end early with
  `finish_reason: length` (the request log counts it). `--kv-lease-window 0` restores the full reservation of v0.5.3.
- Moving a conversation between RAM and the GPUs shares PCIe with the two GPUs' exchange: decode of other requests
  is slower while a move is in flight (no difference otherwise).
- Generated tokens per agent task are about 1.6x the GB300 reference (above): the remaining gap with the datacenter
  stack is length of reasoning, not correctness.
- Output is not bit-reproducible run to run: which experts sit in VRAM (GPU path) or not (CPU path) depends on timing,
  and long streamed prefills differ in the last bits; quality is measured with that in place.
- Decode of Flash-Next is bound by host-RAM bandwidth for the experts computed on the CPU (about 270-300 per MTP
  window), so a slower CPU or RAM decodes slower.
- Inkling 2 Mini: images need its tower added to the published artifact; up to sixteen requests at a time (no context cache above one), two
  16 GB GPUs (one 32 GB card not
  verified), quality not measured with benchmarks; a drafter can decode slower than none when few of its drafts are
  accepted; `--spec auto`, the launcher's default, stays a few per cent below the better of the two drafters on
  answers about long documents (at worst 11 %); with LoopCD both drafters fit 229,376 tokens of context, not 253,952;
  the full list is in [its section](#inkling-2-mini).
- NemoChonk Nano: images only with [the artifact that has the tower](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash), two 16 GB GPUs and
  a machine with 48 GB of RAM, 64 GB for the full speed (one GPU: a 64 GB machine, half the decode speed), accuracy measured
  on the first 330 GSM8K and 252 MMLU-Pro questions and on our agentic bench only; at temperature 0 the
  text can depend on the drafts per round at near-ties; past about 350,000 tokens a single instruction at
  the start of the prompt is followed less and less often (repeat it at the end); the full list is in
  [its section](#nemochonk-nano).
- Muse Glimmer 1.5: no video, images only with the tower added to the published artifact, two 16 GB GPUs only, one
  request at a time in its profile (several with `--max-concurrency`), BF16 KV, or `k8v4` on the global
  layers in reduced precision, no Host or disk tier for idle conversations, accuracy measured on the first 330 GSM8K
  and 252 MMLU-Pro questions and on our agentic bench only; with BF16 KV the whole 1,048,576 tokens of context only on
  two cards that run nothing else; the full list is in [its section](#muse-glimmer-15).
- Qwen4-35B-A3B: one request at a time in its profile; its experts and projections are quantized from the BF16
  release (KL divergence 0.095); the routed experts cannot run on the CPU, so one 16 GB card copies the experts of 16
  layers from RAM as it goes, at 96 tok/s ([its section](#qwen4-35b-a3b)).

## Tests
`ctest --test-dir build` runs the unit tests. The Engine integration tests run when their artifacts are set:
`NINFER_TEST_QWEN4_ARTIFACT` (a small synthetic Flash-Next artifact with the real layer geometry, made by
`tools/capy_flash/make_test_artifact.sh <checkpoint dir> <out dir>`, CPU only) and `NINFER_TEST_ARTIFACT` (a
Qwen3.8-27B artifact, for the tests inherited from ninfer-tp2); Inkling 2 Mini's tests take the CMake cache paths
`NINFER_TEST_INKLING2_SYNTH_ARTIFACT` (a small synthetic checkpoint from `tools/ref_ink/synthetic.py`, converted) and
`NINFER_TEST_INKLING2_ARTIFACT` ([validating a change](docs/maintainer/inkling2-model.md#validating-a-change)). Mistral 5's
GPU tests take the CMake cache paths `NINFER_TEST_MISTRAL5_ARTIFACT` and `NINFER_TEST_M5_ARTIFACT` (an artifact with the
`mtp` component; we run them on a synthetic checkpoint with the real layer widths, whose generator is not in this
repository), `NINFER_TEST_MISTRAL5_IDS` and `NINFER_TEST_M5_SYNTH_{CHECKPOINT,OPS}`, and the tokenizer test a folder with
the release's `tekken.json` (`NINFER_TEST_MISTRAL5_TOKENIZER_DIR`); without them they skip
([validating a change](docs/maintainer/mistral5-model.md#validating-a-change)). Muse Glimmer's take
`NINFER_TEST_GLIMMER_ARTIFACT`, `NINFER_TEST_GLIMMER_SYNTH_ARTIFACT` with `NINFER_TEST_GLIMMER_SYNTH_IDS`,
`NINFER_TEST_GLIMMER_VISION_ARTIFACT` and `NINFER_TEST_GLIMMER_SYNTH_VISION_ARTIFACT` with their towers, and
`NINFER_TEST_GLIMMER_TOKENIZER_DIR` ([validating a change](docs/maintainer/glimmer-model.md#validating-a-change)). `ctest -j4` is supported; tests that need a model too
large for one 16 GB board skip with the sizes. For the 27B, `tools/tp2/gate.sh` is the reference run: it sets the
artifacts, runs the integration tests (`GATE_CTEST_EXCLUDE` excludes more), then checks golden ids, perplexity and
greedy texts against a recorded reference ([tools/tp2/README.md](tools/tp2/README.md)).
The app's tests run without a GPU: `cd app && python3 -m unittest discover -s tests`.

Working on the engine: [CONTRIBUTING.md](CONTRIBUTING.md), the
[engine architecture](docs/maintainer/engine-architecture.md) and, to serve another model,
[Adding a model](docs/maintainer/adding-a-model.md).

## What's new

**v0.22.2** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.22.2)): LoRA adapters on
Qwen4-35B-A3B, Prometheus metrics, a guided setup in the app, fewer weights to read for NemoChonk Nano on the GPUs
- `--lora` on Qwen4-35B-A3B: one PEFT adapter of the attention, the linear attention and the shared expert, with every
  expert in VRAM ([#199](https://github.com/ValerioDolci/capy-flash/pull/199), by
  [@bitdolg](https://github.com/bitdolg)).
- `--metrics` exposes `GET /metrics` for Prometheus, off by default, with a Grafana dashboard in
  [examples/monitoring](examples/monitoring/README.md) ([#202](https://github.com/ValerioDolci/capy-flash/pull/202), by
  [@lupodevelop](https://github.com/lupodevelop), like the next three).
- When NVML reports a lost GPU the log names it, with its last temperature, power and clocks
  ([#203](https://github.com/ValerioDolci/capy-flash/pull/203)).
- `--idle-unload-seconds` no longer unloads the model right after a request
  ([#197](https://github.com/ValerioDolci/capy-flash/pull/197)), and the HTTP server starts its threads on demand: 2
  instead of 258 with a queue of 256 ([#195](https://github.com/ValerioDolci/capy-flash/pull/195)).
- capy-app: a guided setup, a live monitor, three themes, Spanish and Simplified Chinese
  ([#201](https://github.com/ValerioDolci/capy-flash/pull/201)).
- A second tarball for Ubuntu 24.04 and the distributions made from it: the first one runs only on Ubuntu 26.04 and
  distributions as recent.
- NemoChonk Nano's experts in VRAM read only the weights of the neurons that are on, about one in seven, as the CPU does
  since v0.22.0: 2.9 % less time per round on two GPUs, about 2 % on one. Same precision; the sums run in another
  order, so a text at temperature 0 can change where two tokens are nearly tied.

**v0.22.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.22.1)): NemoChonk Nano runs with
48 GB of RAM, Qwen4-35B-A3B on one card or beside other models
- NemoChonk Nano on two cards fits a machine with 48 GB of RAM
  ([#158](https://github.com/ValerioDolci/capy-flash/issues/158)): the launcher looks at the RAM that is free and keeps
  the experts of some layers in VRAM alone, 1.6 GiB less for each. With 44 GiB free it uses 40.5 GiB and decodes at 228
  tok/s instead of 237 ([less RAM](#nemochonk-nano)).
- NemoChonk Nano takes 8 to 21 % less time to read a long prompt on one card, 5 to 11 % on two: the passes over it are
  equal and as few as possible, and its experts read their weights half as often
  ([#193](https://github.com/ValerioDolci/capy-flash/pull/193), by [@Mici81](https://github.com/Mici81)).
- `--expert-host-layers N` keeps the experts of N layers of Qwen4-35B-A3B in RAM and copies the ones in use to the
  cards ([#179](https://github.com/ValerioDolci/capy-flash/issues/179)). Six layers leave 1.1 GB more on each of two
  cards for other models, at 276 tok/s instead of 487; with sixteen the model runs on one 16 GB card, at 96 tok/s. The
  text is the same ([numbers](#qwen4-35b-a3b)).
- `--prompt-lookup` writes CSV tables fast again: Qwen3.8-27B 427 tok/s (v0.22.0: 399, v0.21.0: 422).
- NemoChonk Nano on one card verifies one to three drafts per round, as on two: turns of agent sessions decode at 130
  tok/s instead of 125, prose as before.
- With the reasoning off, NemoChonk Nano and Muse Glimmer still think a little: the server now keeps part of
  `max_tokens` for the answer there too, so a hard question no longer ends without one.
- Qwen3.8-Flash-Next at temperature 0 no longer gives one of two texts depending on the start of the server: the request
  it warms up with is not sampled any more.
- `--no-tp-p2p` keeps two cards with peer-to-peer on the exchanges through host memory
  ([#180](https://github.com/ValerioDolci/capy-flash/pull/180), by [@chavdarb](https://github.com/chavdarb)), and
  capy-flash builds with FFmpeg 5.1 and 6.0 ([#196](https://github.com/ValerioDolci/capy-flash/pull/196), by
  [@bitdolg](https://github.com/bitdolg)).
- Every model takes 0.7 GiB less RAM per card: the kernels no longer carry the source lines a profiler reads.

**v0.22.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.22.0)): NemoChonk Nano writes
49 % faster, Muse Glimmer 1.5 is 8 to 9 % faster
- NemoChonk Nano on two RTX 5070 Ti: 159.1 → 237.6 tok/s with one request, 221 → 333 with
  three, and 79.9 → 124.0 on one card.
  - The CPU skips the neurons that are off: in an expert of this model about one neuron in seven is on, and now only
    those are read from RAM.
  - The output head reads the first 8 bits of each weight and computes in full only the tokens that can still make
    the best 20. The limit is certain, so tokens and probabilities do not change (idea of screening the head by
    [@Mici81](https://github.com/Mici81), [#183](https://github.com/ValerioDolci/capy-flash/pull/183)).
  - The BF16 matrices take 12 bits a weight without loss: a quarter less to read, and more experts fit the cards.
  - The kernels of a block's mixer and of its experts leave room for each other on the GPU.
- NemoChonk Nano, four changes by [@Mici81](https://github.com/Mici81): short prompts start sooner
  ([#187](https://github.com/ValerioDolci/capy-flash/pull/187)), experts reach the GPU without slowing the messages
  between the cards ([#186](https://github.com/ValerioDolci/capy-flash/pull/186)), fewer launches per round
  ([#182](https://github.com/ValerioDolci/capy-flash/pull/182)), and `--prompt-lookup` verifies up to 32 tokens at a
  time: a JSON list written again goes from 269 to 697 tok/s
  ([#188](https://github.com/ValerioDolci/capy-flash/pull/188)).
- Muse Glimmer 1.5, one request on two RTX 5070 Ti: 234.7 → 253.7 tok/s at temperature 0 and 216.8 → 235.8 at
  temperature 1 (57 requests of ten kinds), with the same text.
  - The drafter finds its candidates in a one-bit copy of the output head, 83 MiB of VRAM per card, and computes in full
    only the rows that can lead. A miss costs a draft, never a word of the answer.
  - The cards exchange the best tokens instead of the scores, and the number of drafts to verify follows how sure the
    drafter is of each one.
- Builds again with GCC 12 to 14 ([#181](https://github.com/ValerioDolci/capy-flash/issues/181), reported by
  [@noldevin](https://github.com/noldevin)).
- Four fixes by [@lupodevelop](https://github.com/lupodevelop): a failed start leaves nothing behind
  ([#189](https://github.com/ValerioDolci/capy-flash/pull/189),
  [#190](https://github.com/ValerioDolci/capy-flash/pull/190),
  [#191](https://github.com/ValerioDolci/capy-flash/pull/191)), and `--miss-split calibrate` logs the fit
  error of the costs in use ([#185](https://github.com/ValerioDolci/capy-flash/pull/185)).

**v0.21.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.21.0)): longer contexts in the
same VRAM, a faster NemoChonk Nano, LoRA adapters on Muse Glimmer 1.5
- Qwen4-35B-A3B and Qwen3.8-Flash-Next hold 1.46 times the context in the same KV memory with INT8 and 1.77 times with
  NVFP4: on two RTX 5070 Ti the 35B goes from 307,904 to 449,280 tokens and from 426,368 to 755,648 with
  `--kv-capacity auto`. The raw index records of the sparse attention no longer take room for every token, an idea and
  an analysis by [@imyago9](https://github.com/imyago9)
  ([#155](https://github.com/ValerioDolci/capy-flash/issues/155)).
- NemoChonk Nano, five changes by [@Mici81](https://github.com/Mici81): 2.7 % more tokens per second with one request
  and 3.3 % with three, a 255k-token prompt in 40.5 s instead of 44.0, and with `--kv-ram-active` 160 tok/s instead of
  142 at one million tokens of context ([#169](https://github.com/ValerioDolci/capy-flash/pull/169),
  [#170](https://github.com/ValerioDolci/capy-flash/pull/170),
  [#171](https://github.com/ValerioDolci/capy-flash/pull/171),
  [#174](https://github.com/ValerioDolci/capy-flash/pull/174),
  [#175](https://github.com/ValerioDolci/capy-flash/pull/175)).
- Muse Glimmer 1.5 with one million tokens of context: `--kv-dtype k8v4` keeps the full-context layers in 8-bit keys
  and 4-bit values: 3.7 GiB free per card instead of 0.2, 2.0 million tokens for four requests to share instead of
  0.8, a 255k-token prompt read in 54 s instead of 77, and 361 of 432 look-alike details found at 128k tokens where
  BF16 finds 360 (158 of 240 at one million, BF16 150). Reduced precision, off by default.
- Muse Glimmer 1.5 in long conversations: 64 new tokens on a 128k-token conversation start in 56 ms instead of 167.
- Muse Glimmer 1.5 takes a LoRA adapter at start (`--lora`), converted from PEFT with `tools/convert/glimmer_lora.py`,
  by [@bitdolg](https://github.com/bitdolg) ([#173](https://github.com/ValerioDolci/capy-flash/pull/173)). A rank-16
  adapter on every projection costs 18 % of the decode speed and 35 % of the prompt speed; without one nothing changes.
- Qwen3.8-27B: a round that verifies 9 to 16 tokens reads the K/V once: with 15 drafts and a 113k-token prompt it
  takes 9 % less time, with the same text ([#176](https://github.com/ValerioDolci/capy-flash/issues/176), measured
  by [@jemo19](https://github.com/jemo19)).
- Qwen4-35B-A3B decodes 3 % faster with one request.
- Two cards under WSL2: v0.20.0 stopped at startup with speculative decoding. Fixed, and checked on native Linux with
  one card held back; we have no WSL2 machine to try it on
  ([#178](https://github.com/ValerioDolci/capy-flash/issues/178)).

**v0.20.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.20.0)): faster on six models,
images on Muse Glimmer 1.5, structured output on every chat model
- Qwen4-35B-A3B: a decode round takes 13 % less time with one request, 10 % less with four or eight. Qwen3.8-Flash-Next
  decodes about 5 % faster, Qwen3.8-27B 2 %.
- NemoChonk Nano reads a 30k-token prompt 18 % faster and a 129k-token one 25 % faster; on one GPU the next turn of a long
  conversation resumes from the cache.
- Muse Glimmer 1.5 reads prompts 7-9 % faster, Inkling 2 Mini 4 %; on both, a prompt asked again answers at once.
- Muse Glimmer 1.5 decodes faster with one request: 12-18 % in agent sessions, 4-10 % on code, 3-5 % on prose. A round
  drafts 7 or 15 tokens and verifies the ones likely to pay, without changing the text; sampled answers gain more, because
  their candidates are now picked on the GPU.
- Muse Glimmer 1.5 reads images: `tools/capy_flash/add_vision.py` adds the image tower of Meta's BF16 release to the
  artifact you have, and `--vision --vision-device 1` serves them. The context stays 786,432 tokens.
- Structured output (`response_format`, `text.format`, `output_config.format`, `structured_outputs`) on Muse Glimmer 1.5,
  NemoChonk Nano and Inkling 2 Mini, with their drafters on: 600 constrained answers out of 600 valid for their schema.
- NemoChonk Nano follows the thinking budgets of the API, and its reasoning leaves room for the answer.
- Two GPUs with peer-to-peer access: decode keeps the faster exchange through host memory, 215.6 → 251.3 tok/s on
  Qwen4-35B-A3B, measured by [@chavdarb](https://github.com/chavdarb) on two RTX 5060 Ti
  ([#168](https://github.com/ValerioDolci/capy-flash/issues/168)).
- A context that does not fit in VRAM is refused with the largest one that does
  ([#166](https://github.com/ValerioDolci/capy-flash/issues/166)).
- One context cache for every model with experts in RAM, shared blocks for the image towers and the Q4-Q6 linears (the
  cleanup removed 25,000 lines), and a guide to [adding a model](docs/maintainer/adding-a-model.md).

**v0.19.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.19.1)): Muse Glimmer 1.5 with
several conversations and requests, NemoChonk Nano with images
- Muse Glimmer 1.5's context cache keeps several conversations instead of the last one
  ([#165](https://github.com/ValerioDolci/capy-flash/issues/165)): two conversations of about 81,000 tokens taking turns
  wait 0.09 s per turn instead of 15.
- Several requests at once on Muse Glimmer 1.5 (`--max-concurrency N`, up to 16) now work with the context cache, up to
  four of them draft together, and conversations that start with the same system message and tools share
  them: four requests decode 376-398 tok/s in all instead of 325, and the second conversation with 18,000 tokens of
  instructions in common waits 0.04 s instead of 2.6.
- Muse Glimmer 1.5 drafts at long contexts too: at 128k tokens 150.8 → 192.3 tok/s with the drafter in every step, at
  786k a round costs 27 ms instead of 66, and answers over a 523,000-token prompt decode at 114-207 tok/s instead of 66-87.
  With sampling, 2.1 % more tokens per round on recorded agent sessions.
- Muse Glimmer 1.5 decodes at 174.5 tok/s with one request on short prompts, in every start of the server; it was 166 to
  170, depending on the start.
- NemoChonk Nano reads images, with [a new artifact](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash)
  or the release's tower added to the one you have (`tools/capy_flash/add_vision.py`), by [@Mici81](https://github.com/Mici81) (#162).
- NemoChonk Nano on two GPUs: decode 144.3 → 151.5 tok/s, prefill 4-6 % faster, a 60-turn tool conversation read from
  nothing in 6.5 s instead of 25.1, by @Mici81 (#159, #161, #163); its launcher drafts one to three tokens per round, +3.5 %
  on recorded agent sessions.
- Qwen3.8-27B and Flash-Next: the VRAM set aside for CUDA graphs follows its measured use, so configurations that fit are
  no longer refused ([#166](https://github.com/ValerioDolci/capy-flash/issues/166)).

**v0.19.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.19.0)): Muse Glimmer 1.5
- A new model family, `src/models/glimmer/`: Muse Glimmer 1.5 (Meta, a dense 30B model) entirely on two 16 GB GPUs,
  from Meta's NVFP4 release and its NVFP4 DFlash2 drafter with nothing requantized: `install.sh --model muse-glimmer`,
  launcher `serve-muse-glimmer.sh` ([its section](#muse-glimmer-15)).
- Decode 167.0 tok/s with the launcher's flags (one request, 8 prose prompts, 256-token answers), where
  `--spec auto` takes a round of 7 drafts or an ordinary step for every step, from the accepted drafts and the costs the
  engine times; 98.2 tok/s without drafts. Prefill 7,430 tok/s on an 8,190-token prompt. GSM8K (first
  330 questions) 98.8 %, MMLU-Pro (first 252) 81.0 %.
- 786,432 tokens of context by default; the model's whole 1,048,576 fit two GPUs that run nothing else
  (`NINFER_MAX_CONTEXT=1048576`). Several requests at once with `--max-concurrency N --no-prefix-reuse`.
- New Ops for its sliding-window and global attention with an output gate, its NVFP4 token embedding and softcapped
  output head, its sandwich norms and the drafter's block attention; NVFP4 Linear routes for its shapes; the
  converter recipe `muse_glimmer_nvfp4`.

Older versions: [changelog](docs/changelog.md).

## License
Apache License 2.0 ([LICENSE](LICENSE)); attribution in [NOTICE](NOTICE). The original ninfer-tp2 README is the one of
[v0.4.9](https://github.com/ValerioDolci/capy-flash/blob/v0.4.9/README.md) (historical).
