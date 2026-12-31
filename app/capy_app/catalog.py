"""The capy-flash releases and models the app can install: the facts of install.sh and the README, in one place.

Nothing here comes from the page or from the settings: what is downloaded, from where, and which launcher runs it is
fixed in this file.
"""

import re
from typing import Any, Dict, List, Optional

GITHUB_REPO = "ValerioDolci/capy-flash"
# The release is packed on two distributions, and a tarball needs the glibc and the FFmpeg of its own.
TARBALL = "capy-flash-{version}-linux-x86_64-sm120a-{distro}.tar.gz"
DISTRO = "ubuntu26.04"
MIN_GLIBC = "2.43"  # DISTRO's: that tarball runs from there on
OLDER_DISTROS = {"noble": "ubuntu24.04"}  # below it, by UBUNTU_CODENAME: Linux Mint and the like have it too
VERSION_RE = re.compile(r"^v\d+\.\d+\.\d+(?:[.-][A-Za-z0-9.]{1,24})?$")
ENGINE_BINARY = "bin/ninfer-serve"
DEFAULT_PORT = 8080  # NINFER_PORT's default

# Requirements as install.sh checks them (need_*), sizes as the Hugging Face repositories report them.
# gpus: the GPU counts the launcher supports; flags_2gpu / flags: what install.sh prints after the artifact path;
# need_ram_gib_2gpu: need_ram_gib on two GPUs, where it differs.
MODELS: List[Dict[str, Any]] = [
    {
        "key": "flash-next",
        "family": "flash-next",
        "title": "Qwen3.8-Flash-Next",
        "edition": "NVFP4",
        "hf_repo": "Feyd89/Qwen3.8-Flash-Next-NVFP4-capy-flash",
        "artifact": "qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer",
        "launcher": "serve-flash-next.sh",
        "model_id": "capy-flash",
        "experts": "nvfp4",
        "need_gpus": 2,
        "gpus": [2],
        "need_ram_gib": 75,
        "need_disk_gb": 135,
        "need_simd": True,
        "size_gb": 126.6,
        "context": 262144,
        "vision": False,
        "flags": [],
        "flags_2gpu": [],
    },
    {
        "key": "flash-next-64gb",
        "family": "flash-next",
        "title": "Qwen3.8-Flash-Next",
        "edition": "64 GB",
        "hf_repo": "Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash",
        "artifact": "qwen3_8_flash_next_gsqrco_mtpB.ninfer",
        "launcher": "serve-flash-next.sh",
        "model_id": "capy-flash",
        "experts": "gguf",
        "need_gpus": 1,
        "gpus": [1, 2],
        "need_ram_gib": 56,
        "need_disk_gb": 118,
        "need_simd": True,
        "size_gb": 108.9,
        "context": 262144,
        "vision": False,
        "flags": [],
        "flags_2gpu": ["--host-kv-mib", "1024", "--host-state-slots", "2"],
    },
    {
        "key": "27b",
        "family": "27b",
        "title": "Qwen3.8-27B",
        "edition": "NVFP4",
        "hf_repo": "Feyd89/Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer",
        "artifact": "qwen3_8_27b_quasar_nvfp4_dflash2.ninfer",
        "launcher": "serve-tp2.sh",
        "model_id": "qwen3.8-27b",
        "experts": "",
        "need_gpus": 2,
        "gpus": [2],
        "need_ram_gib": 16,
        "need_disk_gb": 22,
        "need_simd": False,
        "size_gb": 19.2,
        "context": 196608,
        "vision": True,
        "flags": [],
        "flags_2gpu": [],
    },
    {
        "key": "27b-16gb",
        "family": "27b",
        "title": "Qwen3.8-27B",
        "edition": "3-bit",
        "hf_repo": "Feyd89/Qwen3.8-27B-GSQ-3bit-capy-flash",
        "artifact": "qwen3_8_27b_gsq3.ninfer",
        "launcher": "serve-27b-16gb.sh",
        "model_id": "qwen3.8-27b",
        "experts": "",
        "need_gpus": 1,
        "gpus": [1],
        "need_ram_gib": 12,
        "need_disk_gb": 15,
        "need_simd": False,
        "size_gb": 12.5,
        "context": 65536,
        "vision": True,
        "flags": [],
        "flags_2gpu": [],
    },
    {
        # Two 16 GB GPUs, every routed expert resident on them; the artifact carries the vision tower, which the flags
        # turn on (the text of a request without images stays the same). The expert banks are mapped from the
        # artifact and pass through the page cache while it loads. Its launcher ships only in the releases that
        # serve it.
        "key": "qwen4-35b",
        "family": "qwen4-35b",
        "title": "Qwen4-35B-A3B",
        "edition": "NVFP4",
        "hf_repo": "Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash",
        "artifact": "qwen4_35b_a3b_nvfp4_a16_vision.ninfer",
        "launcher": "serve-qwen4-35b.sh",
        "model_id": "qwen4-35b-a3b",
        "experts": "",
        "need_gpus": 2,
        "gpus": [2],
        "need_ram_gib": 12,
        "need_disk_gb": 47,
        "need_simd": False,
        "size_gb": 42.8,
        "context": 262144,
        "vision": True,
        "flags": ["--vision", "--vision-device", "1", "--max-vision-tokens", "4096"],
        "flags_2gpu": [],
        "optional": True,
    },
    {
        # The NVFP4 Flash-Next plus the Q8 vision tower. install.sh never fetches it; the README serves it with
        # `serve-flash-next.sh <vision artifact> --vision`. Requirements: those of flash-next (same weights).
        "key": "flash-next-vision",
        "family": "flash-next",
        "title": "Qwen3.8-Flash-Next",
        "edition": "NVFP4 + Vision",
        "hf_repo": "Feyd89/Qwen3.8-Flash-Next-NVFP4-Vision-capy-flash",
        "artifact": "qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer",
        "launcher": "serve-flash-next.sh",
        "model_id": "capy-flash",
        "experts": "nvfp4",
        "need_gpus": 2,
        "gpus": [2],
        "need_ram_gib": 75,
        "need_disk_gb": 136,
        "need_simd": True,
        "size_gb": 127.1,
        "context": 262144,
        "vision": True,
        "flags": ["--vision"],
        "flags_2gpu": [],
        "optional": True,
    },
    {
        # Text only, one request at a time; verified on two 16 GB GPUs (one 32 GB GPU is not verified, so the app
        # offers two). The artifact holds the text model and two drafters (DSpark and DFlash2, which the launcher uses
        # together; same text as without them): the released weights repackaged without requantizing. Its launcher
        # ships only in the releases that serve Inkling, so a release without it still verifies
        # (Installer._verify_release).
        "key": "inkling2-mini",
        "family": "inkling2",
        "title": "Inkling 2 Mini",
        "edition": "NVFP4",
        "hf_repo": "Feyd89/Inkling-2-Mini-NVFP4-capy-flash",
        "artifact": "capy-flash-inkling2-mini-nvfp4.ninfer",
        "launcher": "capy-serve-inkling2-mini.sh",
        "model_id": "inkling-2-mini",
        "experts": "",
        "need_gpus": 2,
        "gpus": [2],
        "need_ram_gib": 8,
        "need_disk_gb": 23,
        "need_simd": False,
        "size_gb": 20.3,
        "context": 253952,
        "vision": False,
        "flags": [],
        "flags_2gpu": [],
        "optional": True,
    },
    {
        # NemoChonk Nano (Mistral 5 Nano), preview: text only, one request at a time on one or two 16 GB GPUs (one
        # GPU: 64 GB of RAM), MTP with one to three drafts over the draft token shortlist shipped next
        # to the artifact. The MXFP4 routed experts stay in RAM (page-locked, about 48 GiB) with a VRAM cache of the
        # hot ones; the CPU computes the others, so the expert CPU threads are this model's setting to tune. On two
        # GPUs or one the launcher keeps the experts of some layers in VRAM alone when they do not fit the free RAM.
        # Its launcher ships only in the releases that serve it.
        "key": "nemochonk-nano",
        "family": "mistral5",
        "title": "NemoChonk Nano",
        "edition": "MXFP4 preview",
        "hf_repo": "Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash",
        "artifact": "nemochonk_nano_95b_a7b_mxfp4_a16.ninfer",
        "launcher": "serve-nemochonk-nano.sh",
        "model_id": "nemochonk-nano",
        "experts": "mxfp4",
        "need_gpus": 1,
        "gpus": [1, 2],
        "need_ram_gib": 52,
        "need_ram_gib_2gpu": 38,
        "need_disk_gb": 62,
        "need_simd": True,
        "size_gb": 58.7,
        "context": 131072,
        "vision": False,
        "flags": [],
        "flags_2gpu": [],
        "optional": True,
    },
    {
        # Muse Glimmer 1.5 (Meta): text only, one request at a time on two 16 GB GPUs (its launcher refuses one). The
        # artifact holds the released NVFP4 weights and the released NVFP4 DFlash2 drafter, which the launcher uses;
        # nothing is requantized and nothing runs on the CPU. Its launcher ships only in the releases that serve it.
        "key": "muse-glimmer",
        "family": "glimmer",
        "title": "Muse Glimmer 1.5",
        "edition": "NVFP4",
        "hf_repo": "Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash",
        "artifact": "muse-glimmer-1.5-nvfp4.ninfer",
        "launcher": "serve-muse-glimmer.sh",
        "model_id": "muse-glimmer-1.5",
        "experts": "",
        "need_gpus": 2,
        "gpus": [2],
        "need_ram_gib": 8,
        "need_disk_gb": 21,
        "need_simd": False,
        "size_gb": 17.6,
        "context": 786432,
        "vision": False,
        "flags": [],
        "flags_2gpu": [],
        "optional": True,
    },
]

# "Pick a model" in the README, as an order of preference for each number of usable GPUs.
PREFERENCE = {2: ["flash-next", "flash-next-64gb", "27b", "27b-16gb"], 1: ["flash-next-64gb", "27b-16gb"]}

# The speed switches that lower a precision (README, "Optional speed switches"). The app never sets them and
# removes them from the engine's environment; the page shows this table under "Advanced".
LOSSY_SWITCHES = [
    {
        "env": "NINFER_TP_AR_PAYLOAD",
        "value": "int8",
        "applies": "flash-next",
        "gain": "+7-8 % prefill",
        "loss": "perplexity -0.22 % (NVFP4), -0.26 % (64 GB edition)",
    },
    {
        "env": "NINFER_Q8_A8",
        "value": "128",
        "applies": "flash-next",
        "gain": "+7-8 % prefill",
        "loss": "perplexity +0.21 % (NVFP4), +0.004 % (64 GB edition)",
    },
    {
        "env": "NINFER_ATTN_PV_F16ACC",
        "value": "1",
        "applies": "27b",
        "gain": "+6 % prefill at 16k, +25 % at 128k",
        "loss": "perplexity +1.1 % at 64k; GSM8K 0.9629 vs 0.9666",
    },
]
LOSSY_ENV = tuple(s["env"] for s in LOSSY_SWITCHES)

# The settings that keep the precision of the weights and of every operation (the output's bits can change only
# through the order of the operations or where they run, as with one or two GPUs): the only ones the tuner tries
# and a profile (tuning.json) may hold,
# in the order they are tried. key: the profile's field; flag: the engine's (None: the GPU count, which goes into
# NINFER_DEVICES); range or choices: the values a profile may hold (choices None: the model's GPU counts); tries:
# what the tuner measures (None: worked out from the machine); family (one or a tuple), experts: the models it
# applies to (None: any); metric: the number it is judged on; runs: the most engine starts its step takes.
LOSSLESS_SETTINGS = [
    {
        "id": "threads",
        "key": "expert_cpu_threads",
        "flag": "--expert-cpu-threads",
        "range": (1, 64),
        "tries": None,
        "family": ("flash-next", "mistral5"),
        "experts": None,
        "metric": "decode_tps",
        "runs": 3,
    },
    # NVFP4 experts only: the GGUF expert banks of the 64 GB edition force it off
    {
        "id": "miss_split",
        "key": "miss_split",
        "flag": "--miss-split",
        "choices": ("auto", "calibrate", "off"),
        "tries": ("auto", "calibrate"),
        "family": "flash-next",
        "experts": "nvfp4",
        "metric": "decode_tps",
        "runs": 2,
    },
    {
        "id": "stream",
        "key": "stream_min_tokens",
        "flag": "--stream-min-tokens",
        "range": (0, 65536),
        "tries": (128, 512),
        "family": "flash-next",
        "experts": None,
        "metric": "short_ms",
        "runs": 2,
    },
    {
        "id": "gpus",
        "key": "gpus",
        "flag": None,
        "choices": None,
        "tries": None,
        "family": None,
        "experts": None,
        "metric": "decode_tps",
        "runs": 1,
    },
    {
        "id": "kv_ram",
        "key": "kv_ram_active",
        "flag": "--kv-ram-active",
        "choices": (True,),
        "tries": (True,),
        "family": "flash-next",
        "experts": None,
        "metric": "long_decode_tps",
        "runs": 1,
    },
]


def applies(setting: Dict[str, Any], model: Dict[str, Any]) -> bool:
    family = setting["family"]
    families = family if isinstance(family, tuple) else (family,)
    return (family is None or model["family"] in families) and setting["experts"] in (None, model["experts"])


def model(key: str) -> Optional[Dict[str, Any]]:
    for m in MODELS:
        if m["key"] == key:
            return m
    return None


def tarball_name(version: str, distro: str = DISTRO) -> str:
    if not VERSION_RE.match(version or ""):
        raise ValueError("not a release tag: %r" % (version,))
    return TARBALL.format(version=version, distro=distro)
