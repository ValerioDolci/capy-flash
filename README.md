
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
  over a 2,048-token window with a cache of fixed size; only the other 13 layers' cache grows with the context. Text
  only ([what it does and does not do](#muse-glimmer-15)).
- For agents: a prefix cache across turns, idle conversations moved to RAM (and optionally to disk) instead of being
  recomputed, and the expert cache follows the conversation. For long contexts Flash-Next can also keep the KV cache
  of the conversations being generated in RAM (`--kv-ram-active`), with one request or several at once.

capy-flash started as ninfer-tp2, a fork that added two-GPU tensor parallelism to
[Neroued/ninfer](https://github.com/Neroued/ninfer) (v0.1-v0.4.9 under that name), and was renamed at v0.5.0. It has
since become its own engine: from the Qwen3.8-Flash-Next work onward it adds the routed-expert offload (the experts
that do not fit in VRAM kept in host RAM and computed on the CPU), and Inkling 2 Mini, Mistral 5 and Muse Glimmer as model families of their own.
GitHub still shows it as a fork. [NOTICE](NOTICE) lists every piece of prior work it builds on. Status: **v0.19.1**.
Built, tested and measured on one machine ([below](#benchmarks)); users report other setups. Not affiliated with Qwen,
NVIDIA, Thinking Machines, Mistral or Meta.

## Pick a model

**16 GB of VRAM per GPU is the minimum.** RAM matters for Flash-Next and NemoChonk Nano only.

| what you want to run | GPUs (RTX 50 series, sm_120) | RAM | decode, one request | download / free disk | `install.sh` |
|---|---|---|---|---|---|
| Qwen3.8-27B, 3-bit | **one** with 16 GB of VRAM (the minimum) | nothing special | 124.4 tok/s | 12.5 GB / 15 GB | `--model 27b-16gb` |
| Qwen3.8-27B, NVFP4 | two with 16 GB | nothing special (8 GiB of context cache) | 169.2 tok/s | 19.2 GB / 22 GB | `--model 27b` |
| Flash-Next, 64 GB edition | **one** or two with 16 GB | a **64 GB** machine (~56 GiB free) | 112.2 tok/s on one, 197.5 on two | 108.9 GB / 118 GB | `--model flash-next-64gb` |
| Flash-Next, NVIDIA NVFP4 (default) | two with 16 GB | a **96 GB** machine (~75 GiB free) | 158.8 tok/s | 126.6 GB / 135 GB | (default) |
| Qwen4-35B-A3B, NVFP4 experts | **two** with 16 GB | ~10 GB free; the artifact on an SSD | 447 tok/s (below) | 42.8 GB / 47 GB | `--model qwen4-35b` |
| Inkling 2 Mini, NVFP4 + MXFP8 (the checkpoint's own) | **two** with 16 GB | nothing special | 255.1 tok/s (205.0 with the DSpark drafter alone) | 20.3 GB / 23 GB | `--model inkling2-mini` |
| NemoChonk Nano, MXFP4 experts (the release's own) | **one** or two with 16 GB | a **96 GB** machine (~60 GiB free); one GPU: a **64 GB** machine | 75.1 tok/s on one, 151.5 on two | 58.7 GB / 62 GB | `--model nemochonk-nano` |
| Muse Glimmer 1.5, NVFP4 (the release's own) | **two** with 16 GB | nothing special | 174.5 tok/s (98.2 without the drafter) | 17.6 GB / 21 GB | `--model muse-glimmer` |

Decode on RTX 5070 Ti cards, as many as the GPUs column says, measured on v0.16.6 with the launchers' defaults
(Inkling 2 Mini with `--spec auto`, its launcher's default since v0.16.7): 8 prose prompts, 256-token answers,
temperature 0 ([benchmarks](#benchmarks)). Qwen4-35B-A3B, measured on v0.17.0 with its launcher's profile in another
way: the 60 short prompts of our greedy gate, 128-token answers, temperature 0 ([its section](#qwen4-35b-a3b)).
NemoChonk Nano, measured on v0.19.1 with its launcher's flags as the first rows ([its section](#nemochonk-nano)).
Muse Glimmer 1.5, measured on v0.19.1 with its launcher's flags as the first rows ([its section](#muse-glimmer-15)).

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
- **Qwen4-35B-A3B** needs two 16 GB cards and runs only at `--tp 2`: each card holds half of the routed experts
  (8.65 GiB). Its quantized experts and Q8 projections reduce precision against the BF16 release: KL divergence
  0.095 ([its section](#qwen4-35b-a3b)).

## What you need

- Linux x86_64 (tested on Ubuntu). Users run the 27B on WSL2 and on Windows with Docker; a native Windows build exists
  as a community port ([OmarxGx/capy-flash](https://github.com/OmarxGx/capy-flash)), not in the releases yet. The
  Inkling 2 Mini code has not been built with MSVC or on Windows.
- An NVIDIA driver with CUDA 13.1 support (R580 or newer). The release needs no CUDA toolkit; building does (CUDA 13.1).
- `sm_120` GPUs with 16 GB: RTX 5060 Ti 16 GB, 5070 Ti, 5080 and 5090 are reported to work; a mixed pair runs at the
  pace of the slower card. Peer-to-peer is not needed.
- **NemoChonk Nano:** a CPU with AVX-512 (F/BW/VL, BF16) or AVX2 + FMA, and about 60 GiB of free RAM (54 GiB on one
  GPU, whose launcher keeps smaller RAM caches): its MXFP4 routed experts are one page-locked host allocation of
  46 GiB.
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

Check the machine, then install a row of the table with its `--model`. Inkling 2 Mini, two 16 GB cards:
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
  the artifact loads it (its launcher then reserves a smaller context: [Inkling 2 Mini](#inkling-2-mini)).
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
model ends it. With thinking on, only the answer after `</think>` is constrained. Not on Inkling 2 Mini, which refuses
constrained requests.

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

- **What you need:** two `sm_120` GPUs with 16 GB, as for the other models; about 10 GB of free RAM
  (the expert banks reach the GPUs through the page cache while it starts); the artifact on an SSD (below). No expert runs on the CPU, so
  there is no CPU requirement.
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
  `capacity` names it): 14,187 / 14,273 MiB per card, ready in about 5 s with the artifact in the page cache and about
  8 s without. The expert banks are
  mapped from the artifact and copied to the cards through the page cache, not read into RAM first. The n-gram table is not loaded: it stays in the artifact file
  and its rows are read in place, so keep the artifact on an SSD; free RAM lets the page cache hold the rows in use.
  `NINFER_PORT`, `NINFER_DEVICES`, `NINFER_MAX_CONTEXT`, `NINFER_MODEL_ID` and `NINFER_CHAT_TEMPLATE` (a template file
  instead of the artifact's) change the launcher's flags; extra flags after the artifact win over the profile.
- **Images:** add `--vision --vision-device 1 --max-vision-tokens 4096` after the artifact. The tower and its
  workspace go on the second card (14,203 / 14,745 MiB per card); the text of a request without images is the same as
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
  12,747 / 12,835 MiB per card.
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
  the context cache with more than one request at a time; more than sixteen; one 16 GB card; structured
  output and grammars; `tool_choice` other than automatic; the RAM and disk tiers of the context cache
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

- **What you need:** two `sm_120` GPUs with 16 GB, a CPU with AVX-512 (F/BW/VL, BF16) or AVX2 + FMA, and about 60 GiB
  of free RAM (a 96 GB machine): the 46 GiB of MXFP4 routed experts stay page-locked in host RAM, each GPU keeps a
  cache of the hot experts of its half, and the CPU computes the others. One GPU also works, on a 64 GB machine: see
  **One GPU** below.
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
  tower adds 3.3 GiB of page-locked RAM. Images in user messages, up to 1540 px a side (55 x 55 merged tokens),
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
- **Several requests:** `NINFER_MAX_CONCURRENCY=3` with `--spec off` after the artifact decodes three requests
  together (up to 8); they share the K/V pool of `--kv-capacity` tokens (default the context).
- **One GPU:** with one id in `NINFER_DEVICES` the launcher serves on that GPU (`--tp 1`) with smaller RAM caches
  (`--host-kv-mib 1024 --host-state-slots 2`); the CPU then computes more of the experts, so the decode is about half
  as fast. Measured on one RTX 5070 Ti in a 64 GiB memory limit: 131,072 tokens of context, decode 73-74 tok/s (MTP,
  one draft; 69 tok/s without drafts), prefill about 3,200 tok/s on a 5,600-token prompt, 53.7 GiB of RAM in use.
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
  - v0.19.1, the launcher's flags: decode, one request, 8 prose prompts with 256-token answers at temperature 0: 151.5
    tok/s on two GPUs (v0.19.0: 144.3) and 75.1 on one (74.0); on 68 turns of recorded agent sessions one to three
    drafts per round decode 3.5 % faster than one (150.6 → 155.9 tok/s); prefill through the server, no cached prefix:
    5,390 tok/s on a 6,755-token prompt, 6,280 on a 48,463-token one (v0.19.0: 5,110 and 6,040), and 6.5 s for a tool
    conversation of 60 turns and 37,423 tokens (25.1);
  - the rest on v0.18.0. Decode, the same prompts, at 65,536 tokens of context: 144.2 tok/s (MTP, one draft, shortlist;
    55 % of the drafts accepted), 122.1 tok/s without drafts (`--spec off`);
  - three requests sent together (three of those prompts), `--spec off`, 131,072 tokens of context shared: 254 tok/s
    in all;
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
  subjects (252), 82.5 % (77.4-86.7). Mistral's model card reports neither benchmark.
- **Limits:** images only with the artifact that has the tower (**Images** above), no video; one or two GPUs; at
  temperature 0 the text can depend on the drafts per round (none, one, one to three) where two tokens are near a tie;
  no structured output, `tool_choice` automatic only; a preview; accuracy measured on the parts of GSM8K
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
  --max-concurrency 1 --embedding-host --prefill-chunk 2048`, and `--spec auto --draft-tokens 7` when the artifact
  has the drafter: for every decode step the engine takes a round of 7 drafts or an ordinary step, from the drafts the
  answer gets accepted and what a round and a step cost at its context, which it times at startup and while it runs
  (`NINFER_MAX_CONTEXT`, `NINFER_DEVICES`, `NINFER_PORT`, `NINFER_MODEL_ID` change them; extra flags after the artifact
  win: `--spec off` decodes without drafts, `--spec dflash2` drafts in every step, `--draft-tokens N` takes 1 to 7, or
  1 to 15 with `--spec dflash2`). The drafter leaves the greedy text as it is without it: a verified position computes
  the same bits as a decode step. The 39 windowed layers keep a ring of K/V of fixed size; the 13 global layers keep
  BF16 K/V pages, 6,656 bytes per token on each GPU.
- **Long context:** the launcher's 786,432 tokens leave about 1.5 GiB free on each card. The model's whole 1,048,576
  tokens fit two cards that run nothing else, with about 0.2 GiB free on each:
  ```bash
  NINFER_MAX_CONTEXT=1048576 ~/capy-flash/current/serve-muse-glimmer.sh \
    ~/capy-flash/models/muse-glimmer/muse-glimmer-1.5-nvfp4.ninfer
  ```
  A round of 7 drafts costs 1.5 to 1.6 ordinary steps at every context up to 786k tokens, so drafting pays at long
  contexts as at short ones.
- **Several requests:** `--max-concurrency N` (N up to 16) after the artifact decodes N requests together; they share a
  K/V pool of `--kv-capacity` tokens (default the context) with the conversations the context cache keeps, and up to
  four of them draft together (7 drafts each for one or two, 4 for three, 3 for four); five or more decode without
  drafts:
  ```bash
  ~/capy-flash/current/serve-muse-glimmer.sh ~/capy-flash/models/muse-glimmer/muse-glimmer-1.5-nvfp4.ninfer \
    --max-concurrency 3
  ```
- **Reasoning:** `reasoning_effort` takes `low`, `medium`, `high` and `xhigh`, the template's default; the server maps
  `none`, `minimal` and `off` to `low` and `max` to `xhigh`. Requests that set no sampling get the checkpoint's
  temperature 1.0, top_p 0.95 and top_k 64. The chat template is the checkpoint's own, carried in the artifact: the
  model writes its reasoning, its answer and each tool call as messages of their own, and the server returns them as
  reasoning, content and tool calls, streamed or not, over the OpenAI and Anthropic endpoints.
- **Measured** on our machine (Ryzen 9 9900X, 2x RTX 5070 Ti 16 GB without P2P), v0.19.0 with the launcher's flags:
  - decode, one request, 8 prose prompts with 256-token answers at temperature 0 (the default effort, `xhigh`; the
    server's answer reserve ends the reasoning at 128 of the 256 tokens): on v0.19.1, 174.5 tok/s with `--spec auto`,
    the default (174.4 to 174.6 in three starts), and 173.2 with `--spec dflash2` (a round of 7 drafts in every step,
    1.53 accepted per round); 98.2 without drafts (`--spec off`); the same texts in all three. v0.19.0 gave 166 to
    170, depending on the start;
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
- **Limits:** text only (the release reads images and video; its vision tower is not served); two 16 GB GPUs; BF16 KV
  only; one request at a time in the profile; the context cache keeps several conversations on the GPUs while they fit
  ([details](docs/serving/capy-flash.md#on-muse-glimmer-15)) and has no Host or disk tier; no structured output,
  `tool_choice` automatic only; accuracy measured on the parts of GSM8K and MMLU-Pro above and on our
  [agentic bench](docs/reports/agentic-bench.md);
  the whole 1,048,576 tokens of context only on two cards that run nothing else.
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
git clone https://github.com/ValerioDolci/capy-flash && cd capy-flash
app/launch/capy-app             # opens the window
app/launch/capy-app --install   # adds an icon (macOS: ~/Applications, Linux: the applications menu)
```

It is not in the release tarball yet; network access from other machines, unloading when idle and starting at login
are not there yet. Problems: [open an issue](https://github.com/ValerioDolci/capy-flash/issues) with what the app
showed and its engine log. Everything else: [app/README.md](app/README.md).

## Run it other ways

### Build
```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DNINFER_BUILD_APPS=ON -DNINFER_BUILD_BENCHMARKS=OFF -DBUILD_TESTING=ON \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc
ninja -C build apps/ninfer-serve
build/apps/ninfer-serve <dir>/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer --profile flash-next --model-id capy-flash \
  --chat-template tools/chat_templates/qwen3_8.jinja
```
Or take the prebuilt tarball of a [release](https://github.com/ValerioDolci/capy-flash/releases) (Ubuntu, `sm_120a`),
which has the launchers ([tools/release](tools/release/README-release.md)).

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
taken as the conversations grow (about 2.5 GiB per GPU for 262k tokens, 4.2 GiB on one GPU), and the VRAM it frees
goes to expert slots. Same tokens; within a few per cent of the default speed
([costs](docs/maintainer/active-kv-in-ram.md#cost)). For several long conversations at once add
`--max-concurrency N --kv-capacity T` (T tokens for all of them together; the RAM follows what they use). Prompts are
prefilled one at a time: a request waits at most `--pending-timeout-ms` (default 10 minutes) for the others.

Past the native 262,144 tokens, `--rope-yarn-factor F` (1 to 4) raises the accepted `--max-context` to 262,144 × F
and applies YaRN as Hugging Face does (`rope_type: "yarn"`) to every text RoPE on every GPU, the Flash-Next QSA
indexer and MTP layer included. Off by default; experimental: it costs perplexity, and its quality past the native
window is not measured ([docs/serving/options.md](docs/serving/options.md)).

### Docker
[docker/Dockerfile.release](docker/Dockerfile.release) packs a release tarball (builds in about a minute; the root
[Dockerfile](Dockerfile) compiles from source instead). It needs the NVIDIA Container Toolkit:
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

### Optional speed switches (off by default)

Three server options make prefill faster at the price of a small change in the numbers: two for Flash-Next,
one for the 27B on long prompts. All three are **off by default**. Pass them to the server, e.g.
`ninfer-serve ... --attn-pv-f16acc`; the environment variable in each row sets the same switch.

| Option (variable) | Applies to | What it changes | Prefill gain (2x RTX 5070 Ti, fresh prompts) | Loss, our measurements |
|---|---|---|---|---|
| `--tp-ar-payload int8` (`NINFER_TP_AR_PAYLOAD=int8`) | Flash-Next (no effect on the 27B) | the prefill exchange between the GPUs carries int8 codes with an FP16 scale per 32 rows instead of FP16 | +7-8 % | perplexity −0.22 % (NVFP4), −0.26 % (GSQ-RCO): within noise |
| `--q8-a8 128` or `32` (`NINFER_Q8_A8`) | Flash-Next | the dense Q8 projections of the prefill run with int8 activations on the int8 tensor cores | +7-8 % | perplexity +0.21 % (NVFP4), +0.004 % (GSQ-RCO): within noise |
| `--attn-pv-f16acc` (`NINFER_ATTN_PV_F16ACC=1`) | the 27B (Flash-Next unchanged) | the INT8-KV prefill attention sums P x V of each 64-key tile in FP16 before adding it to the FP32 accumulator (GeForce Blackwell runs FP16 accumulation at twice the rate) | +6 % at 16k, +18 % at 64k, +25 % at 128k | perplexity +1.1 % on the full 64k corpus (p 0.29, all of it from one English domain); GSM8K (1,319) 0.9629 vs 0.9666 (p 0.23); MMLU-Pro (504) 0.8095 = 0.8095; long-context retrieval at 64k and 126k unchanged |

The lossy switches change individual tokens, so they stay opt-in. On Flash-Next the loss is negligible in our tests;
`--attn-pv-f16acc` moves the 27B's perplexity more, but its answers and long-context retrieval held. The two
Flash-Next switches together on Flash-Next NVFP4, with the lossless kernel receive of the prefill exchange (on by default
without P2P since v0.11.1): prefill +13.8 % at 30k and +14.3 % at 100k tokens over the v0.11.0 defaults, GPU clocks locked
at 2.1 GHz; GSM8K (1,319 questions) 0.9788, against 0.9811
for vLLM on a GB300 (McNemar p 0.38); MMLU-Pro (504 questions) 0.8472, against 0.8492 for the default under the same
conditions (paired, p 1.0). Details in [docs/capy-flash/diagnostics.md](docs/capy-flash/diagnostics.md).

## Benchmarks

Every speed measurement of v0.16.6 on our machine (AMD Ryzen 9 9900X, 96 GB DDR5-5600, 2x RTX 5070 Ti 16 GB on PCIe 5.0
x8 + x8 without P2P, free clocks) is in the [speed report](docs/reports/capy-flash-v0.16.6-speed-report.pdf) (PDF) and its
[interactive guide](https://valeriodolci.github.io/capy-flash/), by engine part: the measured ceilings of the machine and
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
| Muse Glimmer 1.5 | 2 | 98.2 → 174.5 (`--spec auto`); 173.2 with DFlash2 7 in every step | | 5,810 at 63,283 tokens (10.9 s) |

One request: 8 prose prompts, 256-token answers, temperature 0, total tokens over total decode time. Concurrent
clients: each sends its next prompt as soon as its answer ends, throughput over a 40 s window; with more clients the
best draft window gets narrower (report §7). Prefill: cold source-code prompts, the launcher's flags. Empty cells were
not measured in that configuration. Muse Glimmer 1.5 was measured in the same way, its decode with the drafter on
v0.19.1 and the rest on v0.19.0.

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
- Inkling 2 Mini: images need its tower added to the published artifact; up to sixteen requests at a time (no context cache above one), no structured output, two
  16 GB GPUs (one 32 GB card not
  verified), quality not measured with benchmarks; a drafter can decode slower than none when few of its drafts are
  accepted; `--spec auto`, the launcher's default, stays a few per cent below the better of the two drafters on
  answers about long documents (at worst 11 %); with LoopCD both drafters fit 229,376 tokens of context, not 253,952;
  the full list is in [its section](#inkling-2-mini).
- NemoChonk Nano: images only with [the artifact that has the tower](https://huggingface.co/Feyd89/NemoChonk-Nano-95B-A7B-Preview-Vision-capy-flash), two 16 GB GPUs and
  about 60 GiB of free RAM (one GPU: a 64 GB machine, half the decode speed), no structured output, accuracy measured
  on the first 330 GSM8K and 252 MMLU-Pro questions and on our agentic bench only; at temperature 0 the
  text can depend on the drafts per round at near-ties; past about 350,000 tokens a single instruction at
  the start of the prompt is followed less and less often (repeat it at the end); the full list is in
  [its section](#nemochonk-nano).
- Muse Glimmer 1.5: text only (the release's vision tower is not served), two 16 GB GPUs only, one request at a time in
  its profile (several with `--max-concurrency`), BF16 KV only, no structured output, no Host or disk tier for idle
  conversations, accuracy measured on the first 330 GSM8K and 252 MMLU-Pro questions and on our agentic bench only; the
  whole 1,048,576 tokens of context only on two cards that run nothing else; the full list is in [its section](#muse-glimmer-15).
- Qwen4-35B-A3B: two 16 GB GPUs only, one request at a time in its profile; its experts and projections are
  quantized from the BF16 release (KL divergence 0.095); the routed experts cannot run on the CPU, so it does not
  start on one 16 GB card.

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
`NINFER_TEST_GLIMMER_ARTIFACT`, `NINFER_TEST_GLIMMER_SYNTH_ARTIFACT` with `NINFER_TEST_GLIMMER_SYNTH_IDS`, and
`NINFER_TEST_GLIMMER_TOKENIZER_DIR` ([validating a change](docs/maintainer/glimmer-model.md#validating-a-change)). `ctest -j4` is supported; tests that need a model too
large for one 16 GB board skip with the sizes. For the 27B, `tools/tp2/gate.sh` is the reference run: it sets the
artifacts, runs the integration tests (`GATE_CTEST_EXCLUDE` excludes more), then checks golden ids, perplexity and
greedy texts against a recorded reference ([tools/tp2/README.md](tools/tp2/README.md)).
The app's tests run without a GPU: `cd app && python3 -m unittest discover -s tests`.

## What's new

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

**v0.18.1** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.18.1)): NemoChonk Nano on one
GPU, faster decode on two
- NemoChonk Nano on one 16 GB GPU and a 64 GB machine: `NINFER_DEVICES=0` makes its launcher serve on that GPU with
  smaller RAM caches; decode about 74 tok/s, 53.7 GiB of RAM in use at 131,072 tokens of context. `install.sh` and
  the app accept one GPU for it ([One GPU](#nemochonk-nano)).
- Two GPUs: the decode exchanges now prefetch the next weights into L2 while they wait, 141.8 → 143.9 tok/s (+1.5 %)
  with the launcher's flags, the same texts.

**v0.18.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.18.0)): NemoChonk Nano (Mistral 5
Nano)
- A new model family, `src/models/mistral5/`: NemoChonk Nano, Mistral 5 Nano (preview, 95.2B parameters, 6.7B active), on
  two 16 GB GPUs from the release's own weights, nothing requantized: `install.sh --model nemochonk-nano`, launcher
  `serve-nemochonk-nano.sh` ([its section](#nemochonk-nano)). The MXFP4 routed experts stay page-locked in RAM with a VRAM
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
  a round would pass N, every request verifies fewer drafts, never less than one ([options](docs/serving/options.md)).
  `--profile 35b-a3b` sets 8, so with `--max-concurrency` raised three to eight requests verify one draft each instead of
  three.
- Past eight tokens per round, the 35B's Q8 projections and hyper-connections now stay on fast kernels instead of falling
  back to slow general ones.
- On two RTX 5070 Ti with `--max-concurrency 8`: four requests 479 → 765 tok/s, eight 506 → 964
  ([measured](docs/serving/capy-flash.md#profiles)). One request at a time, the profile's default, runs as in v0.17.5;
  with three or more requests greedy replies can differ where two tokens are almost tied (no loss on MMLU-Pro).
- A prompt resumed from the disk tier of the context cache now counts as reused, in `usage.cached_tokens` and as
  `disk_resumed_tokens` in the request log ([execution behavior](docs/serving/execution.md)).

**v0.17.5** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.5)): a system prompt built in
layers is reused layer by layer, a repeated request decodes at full speed again, a full KV pool no longer stops the engine
- The end of each leading system/developer message is now a shared prefix of its own, and a cache breakpoint on a part
  before the last part of its message stays where it is instead of moving to the end of the turn, for OpenAI and
  Anthropic alike ([prompt caching](docs/serving/prompt-caching.md)). Qwen4-35B-A3B on two RTX 5070 Ti, layers of 2k, 7k
  and 31k tokens with the shared slots full: a second chat with the first two layers in their own system messages
  starts after 0.06 s instead of 1.45 s. Storing a shared prefix when the slots are full no longer pauses the other
  requests for up to 2 s.
- The same request sent again decodes as fast as the first time (#147): v0.17.4 lost 5–6 % on the repetitions of short
  answers.
- When the GPU's KV pool runs out, the engine keeps running: new requests wait in the queue, and a text request whose
  pages were taken before its first token goes back to its place in the queue. Requests with images or video, or that
  cannot get their pages, fail alone with HTTP 429 `kv_cache_full` (Anthropic: 529); answers already running can still
  end early (`length`) ([execution behavior](docs/serving/execution.md)).
- Requests with more than one leading system message or with a breakpoint inside a message now split their prefill
  at those points: same precision, different rounding (no loss on GSM8K and MMLU-Pro in our paired checks). Other
  requests run exactly as in v0.17.4.

**v0.17.4** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.4)): a new conversation
reuses the system prompt and tools another conversation already prefilled
- With the OpenAI APIs and no cache options, the engine now keeps the end of the leading system/developer messages and
  of the tool definitions as a shared prefix, so the next conversation that starts the same way skips that prefill
  ([prompt caching](docs/serving/prompt-caching.md)). Qwen4-35B-A3B on two RTX 5070 Ti, a 42,903-token system prompt:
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
  ([masked scripts](docs/serving/options.md#masked-scripts)). No measurable cost on any of the four production models;
  not for users who write those languages.
- DFlash2 runs with `--no-cuda-graph` (it stopped at warmup); a `--max-concurrency` whose KV does not fit names the
  concurrency and the context that do; a start at the planner's exact VRAM limit no longer dies in CUDA graph
  instantiation: the plan keeps a measured 24 MiB free and counts the draft-shortlist rows of the second GPU.
- The Qwen4 frontend oracle checks the order of tool results against the official encoder and chat template.

**7 December 2026** (no new engine): Qwen4-35B-A3B's MTP update
- Qwen retrained the MTP layer of Qwen4-35B-A3B and left the other weights unchanged. The artifact on Hugging Face
  carries the new layer: decode 362 → 421 tok/s on our greedy gate, and on ~4k-token prompts code 371 → 469 and JSON
  with a schema 406 → 508 tok/s, with the same text. `tools/capy_flash/update_mtp.py` updates a copy downloaded before in
  place, downloading only the MTP layer (0.48 GB) ([details](#qwen4-35b-a3b)).
- The repository also has the MTP draft head's token shortlist, which the engine reads from beside the artifact:
  decode 420 → 447 tok/s, the same text ([details](#qwen4-35b-a3b)).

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
  The rule holds for every Qwen model ([rules](docs/serving/chat-completions.md)).
- `install.sh --dir` with a relative path makes a working `current` link (#139, megakilo).
- Every model runs the same machine code as v0.17.0.

**v0.17.0** ([release notes](https://github.com/ValerioDolci/capy-flash/releases/tag/v0.17.0)): Qwen4-35B-A3B on two
16 GB GPUs, images included; dense Qwen4 ready for the 27B
- Qwen4-35B-A3B runs with every routed expert resident on the two GPUs (`--profile 35b-a3b`, `serve-qwen4-35b.sh`,
  `install.sh --model qwen4-35b`), from the artifact
  [`Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash`](https://huggingface.co/Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash) (42.8 GB), or
  the official BF16 weights converted on the CPU with the recipe `qwen3_8_flash_next_nvfp4_a16` (routed experts NVFP4
  with BF16 activations): 362 tok/s decode, KL divergence against BF16 0.095, images with `--vision`, up to
  1,048,576 tokens of context with `--kv-ram-active` ([details](#qwen4-35b-a3b)).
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
- [Agentic coding bench](docs/reports/agentic-bench.md): every result published so far on one page.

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
  the better of the two drafters, so the launcher keeps `--spec mtp` ([details](#inkling-2-mini)).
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
  `--loopcd-omega` changes it ([details](#inkling-2-mini)).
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
  dense weights in BF16 ([details](#inkling-2-mini)). Text only, up to sixteen requests decoded together.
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
- **The capy-flash app, in alpha** ([app/](app)): installs, starts, tunes and chats with the engine on Linux; a chat
  window for a remote server on a Mac.

Older releases: [GitHub releases](https://github.com/ValerioDolci/capy-flash/releases).

## License
Apache License 2.0 ([LICENSE](LICENSE)); attribution in [NOTICE](NOTICE). The original ninfer-tp2 README is the one of
[v0.4.9](https://github.com/ValerioDolci/capy-flash/blob/v0.4.9/README.md) (historical).
