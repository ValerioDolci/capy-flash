# capy-flash — prebuilt binaries

capy-flash (formerly ninfer-tp2) serves **Qwen3.8-Flash-Next** (MoE, NVFP4 experts, CPU offload) and **Qwen3.8-27B**
on two 16 GB Blackwell GeForce boards; since v0.7 also Flash-Next on 64 GB of RAM and the 27B (3-bit) on one board;
since v0.16 also **Inkling 2 Mini** on two 16 GB boards; since v0.17 also **Qwen4-35B-A3B** on two 16 GB
boards; since v0.19 also **Muse Glimmer 1.5** on two 16 GB boards.
Source and documentation: https://github.com/ValerioDolci/capy-flash.
`COMMIT` records the exact commit.

## Contents

| Path | What |
|---|---|
| `bin/ninfer-serve` | OpenAI- and Anthropic-compatible server |
| `bin/ninfer` | command-line generation |
| `bin/ninfer-perplexity` | perplexity evaluator |
| `bin/capy-serve`, `bin/capy`, `bin/capy-perplexity` | the same three programs under their capy-flash names (scripts that also put `lib/` on the library path) |
| `lib/libcudart.so.13` | the CUDA runtime the binaries link (NVIDIA redistributable) |
| `serve-flash-next.sh` | launcher with the Qwen3.8-Flash-Next profile |
| `serve-tp2.sh` | launcher with the Qwen3.8-27B two-GPU production profile (as in ninfer-tp2) |
| `serve-27b-16gb.sh` | launcher for the 3-bit Qwen3.8-27B on one 16 GB board (`--profile 27b-16gb`) |
| `serve-qwen4-35b.sh` | launcher for Qwen4-35B-A3B on two 16 GB boards (`--profile 35b-a3b`: every routed expert resident on the GPUs) |
| `capy-serve-inkling2-mini.sh` | launcher for Inkling 2 Mini on two 16 GB boards (one request at a time, 253,952-token context with 4096-token prefill blocks, both of its drafters (`--spec auto`); `NINFER_DRAFTER=1` uses the DSpark drafter alone; `NINFER_LOOPCD=1` adds LoopCD; `--vision --vision-device 1` after an artifact with its tower serves images and reserves less context, 221,184 tokens with both drafters) |
| `serve-nemochonk-nano.sh` | launcher for NemoChonk Nano (Mistral 5 Nano) on two 16 GB boards, or one with `NINFER_DEVICES=0` (64 GB of RAM) (one request at a time, 131,072-token context, MTP with one to three drafts per round over the draft shortlist beside the artifact; the MXFP4 routed experts in page-locked RAM, fitted to the RAM that is free at startup: below 55 GiB free (one board: 55) it keeps the experts of some layers in VRAM alone, and it starts with 38 GiB free on two boards, 52 on one; `NINFER_MAX_CONCURRENCY=3` with `--spec off` for three requests; `--kv-capacity 1048576 --kv-ram-active` with `NINFER_MAX_CONTEXT=1048576` for the whole context) |
| `serve-muse-glimmer.sh` | launcher for Muse Glimmer 1.5 on two 16 GB boards (`--profile muse-glimmer`: BF16 KV, one request at a time, the token embedding in pinned host memory, and with the artifact's DFlash2 drafter a round of 7 drafts or an ordinary step, chosen for every step (`--spec auto`); `--spec off` decodes without it, `--spec dflash2` drafts in every step; `NINFER_MAX_CONTEXT=1048576` for the model's whole context on two GPUs that run nothing else; `--max-concurrency N` for several requests) |
| `chat_templates/` | `qwen3_8.jinja` (NInfer's Qwen3.8 chat template, which the launchers pass with `--chat-template`; it accepts the `developer` role and Responses `instructions`, needed by Codex CLI) and its `LICENSE` |
| `LICENSE`, `NOTICE`, `third_party/` | the licences of this software (Apache 2.0), of the projects it takes code from and of the libraries inside the binaries |
| `SHA256SUMS` | digests of every file above; check with `sha256sum -c SHA256SUMS` |

## Requirements

- Linux x86_64 with the distribution named in the tarball (the binaries link its FFmpeg and libcurl:
  `libavcodec`, `libavformat`, `libavutil`, `libswscale`, `libcurl4`). On another distribution
  build from source or use the Dockerfile.
- An NVIDIA driver that supports CUDA 13.1 (R580 or newer). No CUDA toolkit is needed.
- Two `sm_120` boards with 16 GB for `--tp 2` (one for the 3-bit 27B or the 64 GB edition of Flash-Next) (validated on 2x RTX 5070 Ti without P2P; with P2P, for example through
  a PCIe switch, the prefill exchanges use the direct copy automatically).
- **Qwen3.8-Flash-Next** also needs a CPU with AVX-512 (F/BW/VL, VNNI) or AVX2 + FMA + F16C (the expert kernels of
  both give the same results bit for bit) and about **75 GiB of free RAM**: the routed
  experts that stay on the host are one 64.6 GiB page-locked allocation, `--profile flash-next` keeps the token
  embedding and up to 4 GiB of idle conversations' KV in RAM as well, and the server refuses to start without room for
  the experts plus a reserve (`NINFER_RAM_GUARD=0` skips the check) or for the RAM caches plus a reserve
  (`NINFER_HOST_TIER_RAM_GUARD=0`); `install.sh` warns below 75 GiB free. In practice a 96 GB machine; the 64 GB edition (GSQ-RCO
  experts, 48 GiB) needs about 56 GiB and fits a 64 GB machine.
- **NemoChonk Nano** needs a CPU with AVX-512 (F/BW/VL, BF16) or AVX2 + FMA and, for its full speed on two boards,
  **55 GiB of free RAM**: its MXFP4 routed experts are one 46 GiB page-locked allocation. With less the launcher keeps
  the experts of some layers in VRAM alone, a little slower: two boards start with 38 GiB free (a 48 GB machine), one
  board with 52 (a 64 GB machine).

## Run

```bash
tar -xzf capy-flash-*.tar.gz && cd capy-flash-*/
sha256sum -c SHA256SUMS
./serve-flash-next.sh /path/to/qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer          # Qwen3.8-Flash-Next
./serve-flash-next.sh /path/to/vision-artifact.ninfer --vision                    # Flash-Next with images (opt-in)
./serve-flash-next.sh /path/to/qwen3_8_flash_next_gsqrco_mtpB.ninfer --host-kv-mib 1024 --host-state-slots 2   # 64 GB edition
NINFER_DEVICES=0 ./serve-flash-next.sh /path/to/qwen3_8_flash_next_gsqrco_mtpB.ninfer                           # 64 GB edition, one GPU
./serve-tp2.sh /path/to/qwen3_8_27b_quasar_nvfp4_dflash2.ninfer                   # Qwen3.8-27B
./serve-27b-16gb.sh /path/to/qwen3_8_27b_gsq3.ninfer                              # Qwen3.8-27B 3-bit, one GPU
./serve-qwen4-35b.sh /path/to/qwen4_35b_a3b_nvfp4_a16_vision.ninfer               # Qwen4-35B-A3B, two GPUs (images: add --vision --vision-device 1)
./capy-serve-inkling2-mini.sh /path/to/capy-flash-inkling2-mini-nvfp4.ninfer       # Inkling 2 Mini, two GPUs
NINFER_DRAFTER=1 ./capy-serve-inkling2-mini.sh /path/to/capy-flash-inkling2-mini-nvfp4.ninfer                 # the DSpark drafter alone
NINFER_DRAFTER=0 ./capy-serve-inkling2-mini.sh /path/to/capy-flash-inkling2-mini-nvfp4.ninfer                 # without a drafter
NINFER_LOOPCD=1 ./capy-serve-inkling2-mini.sh /path/to/capy-flash-inkling2-mini-nvfp4.ninfer                  # with LoopCD (opt-in)
./serve-nemochonk-nano.sh /path/to/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer                            # NemoChonk Nano, two GPUs
NINFER_DEVICES=0 ./serve-nemochonk-nano.sh /path/to/nemochonk_nano_95b_a7b_mxfp4_a16.ninfer           # NemoChonk Nano, one GPU
./serve-muse-glimmer.sh /path/to/muse-glimmer-1.5-nvfp4.ninfer                                       # Muse Glimmer 1.5, two GPUs
NINFER_PORT=8099 ./serve-flash-next.sh /path/to/model.ninfer --api-key secret      # extra flags are appended
```
The launchers add `--chat-template chat_templates/qwen3_8.jinja`, the model id and the profile; extra flags win
over the profile (the Inkling launcher passes no template or profile: its artifact carries its own template; the
Qwen4-35B-A3B launcher passes its profile and the artifact's template unless `NINFER_CHAT_TEMPLATE` names a file). The
Inkling launcher passes `--spec auto --draft-tokens 3`: both drafters of the published artifact
(`--components text,mtp,dflash2`) and, at every step, the one that proposes or none, with the same text as without a
drafter; faster than the DSpark drafter alone on prose, code and long writing, up to 4 % slower on some answers about
long documents (the release notes have the numbers). On an artifact that declares no `dflash2` component the
launcher passes `--spec mtp` instead and says so; an artifact without the selected drafter decodes without it. With
`NINFER_LOOPCD=1` it reserves 229,376 tokens of context instead of 253,952 unless `NINFER_MAX_CONTEXT` is set.
`NINFER_DRAFTER=1` (or `mtp`) uses the DSpark drafter alone (`--spec mtp --draft-tokens 3`), `NINFER_DRAFTER=dflash2`
the DFlash2 drafter alone. The Muse Glimmer launcher passes `--profile muse-glimmer` and no template (the artifact
carries the checkpoint's own); with the artifact's DFlash2 drafter it decodes with `--spec auto --draft-tokens 7`.
Requests name the model `capy-flash` (Flash-Next), `qwen3.8-27b` (27B), `inkling-2-mini`, `nemochonk-nano` or
`muse-glimmer-1.5`; `NINFER_MODEL_ID` or `--model-id` changes it:
```bash
curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"capy-flash","messages":[{"role":"user","content":"What is 17*23?"}]}'
```

Artifacts: `install.sh --model NAME` downloads one Hugging Face repository; the models, their sizes and the RAM and
disk they need are in the main README (https://github.com/ValerioDolci/capy-flash#pick-a-model).

Vision: the two 27B artifacts contain the vision tower and `serve-tp2.sh` / `serve-27b-16gb.sh` load it by default
(it takes VRAM from the KV pool); `NINFER_VISION=0` before the launcher, or `--no-vision` after the artifact, turns it
off. Flash-Next loads no tower unless `--vision` is given with the Vision artifact. The Muse Glimmer 1.5 artifact
is text only: `tools/capy_flash/add_vision.py` of the source repository adds its tower, and `--vision --vision-device 1`
after that artifact serves images.

Clients: Claude Code with `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`; Codex CLI, OpenCode and other OpenAI clients
with base URL `http://127.0.0.1:8080/v1` and the model id above (Codex: a custom provider with the `responses` wire
API). Details: `docs/serving/capy-flash.md` in the source repository.

`GET /health` answers 200 while the Engine accepts work and 503 after an Engine-wide failure; the
server then exits with status 2, so run it under a supervisor that restarts on a non-zero exit
(`Restart=on-failure`, or llama-swap, which reloads the model on the next request).
