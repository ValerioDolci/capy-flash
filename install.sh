#!/usr/bin/env bash
# capy-flash installer: checks this machine, downloads a release and a model, verifies both and prints
# the command that serves it. Nothing is installed system-wide; everything goes under --dir.
#
#   curl -fsSL https://raw.githubusercontent.com/ValerioDolci/capy-flash/main/install.sh | bash -s -- [options]
#
#   --dir DIR          where the release and the model go (default ~/capy-flash)
#   --model NAME       flash-next (default, Qwen3.8-Flash-Next, 126.6 GB), flash-next-64gb (64 GB of RAM,
#                      108.9 GB), 27b (Qwen3.8-27B, two GPUs, 19.2 GB), 27b-16gb (one GPU, 3-bit, 12.5 GB),
#                      qwen4-35b (Qwen4-35B-A3B, two GPUs, 42.8 GB, text and images),
#                      inkling2-mini (Inkling 2 Mini, two GPUs, 20.3 GB, text only)
#                      nemochonk-nano (Mistral 5 Nano, two GPUs and 48 GB of RAM or one and 64 GB, 58.7 GB, text only)
#                      or muse-glimmer (Muse Glimmer 1.5, two GPUs, 17.6 GB, text only)
#   --version vX.Y.Z   release tag (default: the latest release)
#   --check            only check the machine, download nothing
#   --no-model         download the release only
#   --verify-model     also check the model's SHA-256 digests (reads every byte: minutes for Flash-Next)
set -euo pipefail

usage() {
  cat <<'EOF'
usage: install.sh [--dir DIR] [--model flash-next|flash-next-64gb|27b|27b-16gb|qwen4-35b|inkling2-mini|nemochonk-nano|muse-glimmer] [--version vX.Y.Z] [--check] [--no-model] [--verify-model]
  --dir DIR          where the release and the model go (default ~/capy-flash)
  --model NAME       flash-next (default, Qwen3.8-Flash-Next, 126.6 GB), flash-next-64gb (64 GB of RAM,
                     108.9 GB), 27b (Qwen3.8-27B, two GPUs, 19.2 GB), 27b-16gb (one GPU, 3-bit, 12.5 GB),
                     qwen4-35b (Qwen4-35B-A3B, two GPUs, 42.8 GB, text and images),
                     inkling2-mini (Inkling 2 Mini, two GPUs, 20.3 GB, text only)
                     nemochonk-nano (Mistral 5 Nano, two GPUs and 48 GB of RAM or one and 64 GB, 58.7 GB, text only)
                     or muse-glimmer (Muse Glimmer 1.5, two GPUs, 17.6 GB, text only)
  --version vX.Y.Z   release tag (default: the latest release)
  --check            only check the machine, download nothing
  --no-model         download the release only
  --verify-model     also check the model's SHA-256 digests (reads every byte: minutes for Flash-Next)
EOF
}

repo=ValerioDolci/capy-flash
dir=$HOME/capy-flash
model=flash-next
launcher_flags=""
version=
check_only=0
fetch_model=1
verify_model=0
while [ $# -gt 0 ]; do
  case $1 in
    --dir) dir=$2; shift 2 ;;
    --model) model=$2; shift 2 ;;
    --version) version=$2; shift 2 ;;
    --check) check_only=1; shift ;;
    --no-model) fetch_model=0; shift ;;
    --verify-model) verify_model=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "install.sh: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done

case $model in
  flash-next)
    hf_repo=Feyd89/Qwen3.8-Flash-Next-NVFP4-capy-flash
    artifact=qwen3_8_flash_next_nvfp4_idxgdnq8.ninfer
    launcher=serve-flash-next.sh
    model_id=capy-flash
    need_ram_gib=75 need_disk_gb=135 need_simd=1 need_gpus=2 ;;
  flash-next-64gb)
    # v0.7: GSQ-RCO i-quant experts (48 GiB page-locked instead of 65); small RAM caches for 64 GB.
    hf_repo=Feyd89/Qwen3.8-Flash-Next-GSQ-RCO-capy-flash
    artifact=qwen3_8_flash_next_gsqrco_mtpB.ninfer
    launcher=serve-flash-next.sh
    launcher_flags=" --host-kv-mib 1024 --host-state-slots 2"
    model_id=capy-flash
    need_ram_gib=56 need_disk_gb=118 need_simd=1 need_gpus=1 ;;
  27b-16gb)
    # v0.7: ISTA-DASLab's 3-bit GSQ weights on ONE 16 GB GPU (MMLU-Pro below the NVFP4 27B: see the README).
    # RAM: 5.1 GiB page-locked at startup for idle conversations, where the server wants at least 4 GiB more free.
    hf_repo=Feyd89/Qwen3.8-27B-GSQ-3bit-capy-flash
    artifact=qwen3_8_27b_gsq3.ninfer
    launcher=serve-27b-16gb.sh
    model_id=qwen3.8-27b
    need_ram_gib=12 need_disk_gb=15 need_simd=0 need_gpus=1 ;;
  27b)
    hf_repo=Feyd89/Qwen3.8-27B-QUASAR-QAT-nvfp4-NInfer
    # The artifact holds the DFlash2 drafter: --profile 27b decodes with DFlash2.
    # RAM: 9.5 GiB page-locked at startup for idle conversations, where the server wants at least 4 GiB more free.
    artifact=qwen3_8_27b_quasar_nvfp4_dflash2.ninfer
    launcher=serve-tp2.sh
    model_id=qwen3.8-27b
    need_ram_gib=16 need_disk_gb=22 need_simd=0 need_gpus=2 ;;
  qwen4-35b)
    # Every routed expert resident on the two GPUs: the expert banks are mapped from the artifact file and pass
    # through the page cache while loading, and the n-gram table is read in place from it (keep it on an SSD).
    # RAM: 6.5 GiB in use, 4.5 of them page-locked at startup, where the server wants at least 4 GiB more free.
    hf_repo=Feyd89/Qwen4-35B-A3B-NVFP4-capy-flash
    artifact=qwen4_35b_a3b_nvfp4_a16_vision.ninfer
    launcher=serve-qwen4-35b.sh
    model_id=qwen4-35b-a3b
    need_ram_gib=12 need_disk_gb=47 need_simd=0 need_gpus=2 ;;
  inkling2-mini)
    # The artifact holds the text model and both drafters (DSpark, DFlash2): the released weights, not requantized.
    hf_repo=Feyd89/Inkling-2-Mini-NVFP4-capy-flash
    artifact=capy-flash-inkling2-mini-nvfp4.ninfer
    launcher=capy-serve-inkling2-mini.sh
    model_id=inkling-2-mini
    need_ram_gib=8 need_disk_gb=23 need_simd=0 need_gpus=2 ;;
  nemochonk-nano)
    # Mistral 5 Nano, text only: the release's MXFP4 routed experts stay page-locked in RAM (46 GiB) with a VRAM cache
    # of the hot ones, and the CPU computes the others (AVX-512 BF16 or AVX2 + FMA). With less free RAM the launcher
    # keeps the experts of some layers in VRAM alone: these are the least it starts with, on one GPU and on two.
    hf_repo=Feyd89/NemoChonk-Nano-95B-A7B-Preview-capy-flash
    artifact=nemochonk_nano_95b_a7b_mxfp4_a16.ninfer
    launcher=serve-nemochonk-nano.sh
    model_id=nemochonk-nano
    need_ram_gib=52 need_ram_gib_2gpu=38 need_disk_gb=62 need_simd=2 need_gpus=1 ;;
  muse-glimmer)
    # Muse Glimmer 1.5, text only, on two GPUs: the release's NVFP4 weights and its NVFP4 DFlash2 drafter, copied
    # without requantizing; everything runs on the GPUs.
    hf_repo=Feyd89/Muse-Glimmer-1.5-30B-NVFP4-capy-flash
    artifact=muse-glimmer-1.5-nvfp4.ninfer
    launcher=serve-muse-glimmer.sh
    model_id=muse-glimmer-1.5
    need_ram_gib=8 need_disk_gb=21 need_simd=0 need_gpus=2 ;;
  *) echo "install.sh: --model must be flash-next, flash-next-64gb, 27b, 27b-16gb, qwen4-35b, inkling2-mini, nemochonk-nano or muse-glimmer" >&2; exit 2 ;;
esac
convert_model=0
if [ -z "$hf_repo" ] && [ "$fetch_model" = 1 ]; then fetch_model=0; convert_model=1; fi

failed=0
ok()   { printf '  ok    %s\n' "$*"; }
warn() { printf '  WARN  %s\n' "$*"; }
fail() { printf '  FAIL  %s\n' "$*"; failed=1; }

echo "capy-flash: checking this machine for $model"
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] && ok "Linux x86_64" \
  || fail "Linux x86_64 is required (this is $(uname -s) $(uname -m))"

# The release is packed on two distributions, and a tarball needs the glibc and the FFmpeg of its own.
glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}' || true)
if [ -z "$glibc" ] || [ "$(printf '%s\n' 2.43 "$glibc" | sort -V | head -n 1)" = 2.43 ]; then distro=ubuntu26.04
elif grep -qs '^UBUNTU_CODENAME="\{0,1\}noble' /etc/os-release; then distro=ubuntu24.04
else distro=""; fi
if [ -n "$distro" ]; then ok "glibc ${glibc:-unknown}: the $distro tarball"
else fail "the release runs on Ubuntu 24.04, or with glibc 2.43 or newer (Ubuntu 26.04), and this system has $glibc: use the Dockerfile"; fi

if command -v nvidia-smi > /dev/null 2>&1; then
  gpus=$(nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader,nounits 2>/dev/null || true)
  driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  usable=$(printf '%s\n' "$gpus" | awk -F', ' '$3 >= 15000 && $4 == "12.0"' | wc -l)
  if [ "$usable" -ge "$need_gpus" ]; then
    ok "$usable sm_120 GPUs with 16 GB ($(printf '%s\n' "$gpus" | head -1 | cut -d, -f2 | sed 's/^ //'))"
  else
    fail "$need_gpus sm_120 GPU(s) (RTX 50 series) with 16 GB are needed; found:"
    printf '%s\n' "$gpus" | sed 's/^/          /'
  fi
  if [ "${driver%%.*}" -ge 580 ] 2>/dev/null; then ok "NVIDIA driver $driver"
  else fail "NVIDIA driver $driver is too old: CUDA 13.1 needs R580 or newer"; fi
else
  fail "nvidia-smi not found: install the NVIDIA driver (R580 or newer)"
fi

if [ "$need_simd" = 1 ]; then
  # The experts outside VRAM run on the CPU: AVX-512 VNNI kernels, or AVX2 + FMA + F16C ones (same
  # results bit for bit), picked at startup.
  flags=$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null || true)
  lacks() { for f in "$@"; do case " $flags " in *" $f "*) ;; *) printf ' %s' "$f" ;; esac; done; }
  missing512=$(lacks avx512f avx512bw avx512vl avx512_vnni avx2 fma f16c)
  missing2=$(lacks avx2 fma f16c)
  if [ -z "$missing512" ]; then ok "CPU has AVX-512 F/BW/VL/VNNI"
  elif [ -z "$missing2" ]; then ok "CPU has AVX2/FMA/F16C (no AVX-512 VNNI: the AVX2 expert kernels run)"
  else fail "the CPU lacks$missing2: Flash-Next computes the experts outside VRAM with AVX2 or AVX-512"; fi
elif [ "$need_simd" = 2 ]; then
  # NemoChonk Nano's experts outside VRAM run on the CPU: AVX-512 BF16 kernels, or AVX2 + FMA ones.
  flags=$(grep -m1 '^flags' /proc/cpuinfo 2>/dev/null || true)
  lacks() { for f in "$@"; do case " $flags " in *" $f "*) ;; *) printf ' %s' "$f" ;; esac; done; }
  missing512=$(lacks avx512f avx512bw avx512vl avx512_bf16 avx2 fma)
  missing2=$(lacks avx2 fma)
  if [ -z "$missing512" ]; then ok "CPU has AVX-512 F/BW/VL/BF16"
  elif [ -z "$missing2" ]; then ok "CPU has AVX2/FMA (no AVX-512 BF16: the AVX2 expert kernels run)"
  else fail "the CPU lacks$missing2: NemoChonk Nano computes the experts outside VRAM with AVX2 or AVX-512"; fi
fi

total_gib=$(awk '/^MemTotal:/ {printf "%d", $2 / 1048576}' /proc/meminfo)
avail_gib=$(awk '/^MemAvailable:/ {printf "%d", $2 / 1048576}' /proc/meminfo)
if [ "${usable:-0}" -ge 2 ]; then need_ram_gib=${need_ram_gib_2gpu:-$need_ram_gib}; fi
if [ "$total_gib" -lt "$need_ram_gib" ]; then
  fail "about $need_ram_gib GiB of free RAM are needed, the machine has $total_gib GiB in total"
elif [ "$avail_gib" -lt "$need_ram_gib" ]; then
  warn "$avail_gib GiB of RAM free now, $need_ram_gib GiB needed at startup: stop other models before serving"
else
  ok "RAM: $avail_gib GiB free of $total_gib GiB"
fi

probe=$dir
while [ ! -d "$probe" ]; do probe=$(dirname "$probe"); done # --check creates nothing
free_gb=$(df -P -B1000000000 "$probe" | awk 'NR == 2 {print $4}')
if [ "$fetch_model" = 1 ] && [ ! -e "$dir/models/$model/$artifact" ] && [ "$free_gb" -lt "$need_disk_gb" ]; then
  fail "$need_disk_gb GB of disk are needed in $dir, $free_gb GB free (choose another --dir)"
else
  ok "disk: $free_gb GB free in $dir"
fi

if [ "$fetch_model" = 1 ]; then
  if command -v hf > /dev/null 2>&1; then ok "Hugging Face CLI (hf)"
  else fail "the Hugging Face CLI is missing: pip install -U 'huggingface_hub[cli]' (or pipx install huggingface_hub)"; fi
fi
command -v curl > /dev/null 2>&1 || fail "curl is missing"

if [ "$failed" = 1 ]; then echo "capy-flash: fix the FAIL lines above and run again."; exit 1; fi
[ "$check_only" = 1 ] && { echo "capy-flash: this machine can serve $model."; exit 0; }
mkdir -p "$dir"

if [ -z "$version" ]; then
  version=$(curl -fsSL "https://api.github.com/repos/$repo/releases/latest" | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -1)
  [ -n "$version" ] || { echo "capy-flash: cannot find the latest release; pass --version" >&2; exit 1; }
fi
tarball=capy-flash-$version-linux-x86_64-sm120a-$distro.tar.gz
release=$dir/capy-flash-$version
if [ ! -x "$release/bin/ninfer-serve" ]; then
  echo "capy-flash: downloading release $version"
  url=https://github.com/$repo/releases/download/$version
  curl -fL --retry 3 -C - --progress-bar -o "$dir/$tarball" "$url/$tarball" || {
    echo "capy-flash: cannot download $url/$tarball" >&2
    [ "$distro" = ubuntu26.04 ] || echo "            (the releases before v0.22.2 have no $distro tarball)" >&2
    exit 1
  }
  curl -fsSL -o "$dir/$tarball.sha256" "$url/$tarball.sha256"
  (cd "$dir" && sha256sum -c "$tarball.sha256") || { echo "capy-flash: the release download is corrupt; delete $dir/$tarball and retry" >&2; exit 1; }
  unpack=$(mktemp -d "$dir/.unpack.XXXXXX")
  tar -xzf "$dir/$tarball" -C "$unpack"
  rm -rf "$release"
  mv "$unpack"/*/ "$release" # the tarball holds one top directory
  rmdir "$unpack"
  rm -f "$dir/$tarball" "$dir/$tarball.sha256"
fi
(cd "$release" && sha256sum --quiet -c SHA256SUMS) || {
  echo "capy-flash: release verification failed in $release; installation stopped" >&2
  exit 1
}
ok "release $version verified ($release)"
ln -sfn "$(basename "$release")" "$dir/current" # relative so $dir can be moved; stable path for units and llama-swap (examples/serving)
missing_libs=$(LD_LIBRARY_PATH="$release/lib" ldd "$release/bin/ninfer-serve" | awk '/not found/ {print $1}' | tr '\n' ' ')
if [ -n "$missing_libs" ]; then
  warn "missing libraries: $missing_libs"
  echo "        on Ubuntu/Debian: sudo apt install libavcodec-dev libavformat-dev libswscale-dev libcurl4"
  echo "        (the tarball is built on $distro; on another distribution use the Dockerfile)"
fi

if [ "$fetch_model" = 1 ]; then
  echo "capy-flash: downloading $hf_repo (resumable: run again if it stops)"
  hf download "$hf_repo" --local-dir "$dir/models/$model"
  if [ "$verify_model" = 1 ]; then
    (cd "$dir/models/$model" && sha256sum -c SHA256SUMS) || {
      echo "capy-flash: model verification failed in $dir/models/$model; installation stopped" >&2
      exit 1
    }
    ok "model verified"
  fi
fi

port=8080
if [ "$convert_model" = 1 ]; then
  cat <<EOF

The $model artifact is not published yet: convert it from the checkpoint (Python 3.11 with PyTorch and
NumPy; about half a minute on the CPU; 20.2 GB of checkpoint plus 19.7 GB), in a checkout of
https://github.com/$repo at $version (docs/weight-conversion.md):

  hf download thinkingmachines/Inkling-2-Mini --local-dir $dir/checkpoints/Inkling-2-Mini
  python3 -m tools.convert --model $dir/checkpoints/Inkling-2-Mini --recipe inkling2_mini \\
    --components text,mtp --device cpu --name inkling-2-mini --out $dir/models/$model/$artifact
EOF
fi
cat <<EOF

capy-flash $version is ready. Serve $model with:

  $dir/current/$launcher $dir/models/$model/$artifact$launcher_flags
$( [ "$model" = flash-next-64gb ] && echo "
(one GPU: NINFER_DEVICES=0 $dir/current/$launcher $dir/models/$model/$artifact)" )
$( case "$model" in 27b|27b-16gb) echo "
(text only, more room for the KV: NINFER_VISION=0 $dir/current/$launcher $dir/models/$model/$artifact)" ;;
  qwen4-35b) echo "
(images: $dir/current/$launcher $dir/models/$model/$artifact --vision --vision-device 1 --max-vision-tokens 4096)
(up to 1,048,576 tokens with the KV cache in RAM: NINFER_MAX_CONTEXT=1048576 $dir/current/$launcher $dir/models/$model/$artifact --kv-capacity 1048576 --kv-ram-active)" ;;
  inkling2-mini) echo "
(both drafters are on, same text; the DSpark drafter alone: NINFER_DRAFTER=1 $dir/current/$launcher $dir/models/$model/$artifact)
(no drafter: NINFER_DRAFTER=0 $dir/current/$launcher $dir/models/$model/$artifact)
(LoopCD, opt-in for agentic coding, 229,376 tokens of context: NINFER_LOOPCD=1 $dir/current/$launcher $dir/models/$model/$artifact)
(one 32 GB GPU, not verified: NINFER_DEVICES=0 $dir/current/$launcher $dir/models/$model/$artifact)" ;;
  nemochonk-nano) echo "
(one GPU and 64 GB of RAM: NINFER_DEVICES=0 $dir/current/$launcher $dir/models/$model/$artifact)
(three requests at once: NINFER_MAX_CONCURRENCY=3 $dir/current/$launcher $dir/models/$model/$artifact --spec off)
(up to 1,048,576 tokens with the KV cache in RAM: NINFER_MAX_CONTEXT=1048576 $dir/current/$launcher $dir/models/$model/$artifact --kv-capacity 1048576 --kv-ram-active)" ;;
  muse-glimmer) echo "
(without the DFlash2 drafter: $dir/current/$launcher $dir/models/$model/$artifact --spec off)" ;; esac )

then, from another shell (the first start takes a minute or two):

  curl -s http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' \\
    -d '{"model":"$model_id","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":512}'

NINFER_PORT=9000 changes the port; extra ninfer-serve flags go after the model path.
To run it as a service: examples/serving in https://github.com/$repo (systemd unit, llama-swap entry).
EOF
