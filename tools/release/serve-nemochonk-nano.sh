#!/usr/bin/env bash
# NemoChonk Nano (Mistral 5 Nano) launcher for the release tarball: serve-nemochonk-nano.sh <artifact.ninfer> [ninfer-serve flags...]
# Two 16 GB sm_120 boards (no P2P), the MXFP4 routed experts in page-locked RAM with a VRAM cache of the hot ones and
# the CPU computing the others; 131,072-token context, MTP with one to three draft tokens per round, as many as pay
# (--adaptive-draft 3), over the draft token shortlist next to the artifact (<stem>.draft_shortlist.txt), one request
# at a time. Several requests at once: NINFER_MAX_CONCURRENCY=3 with --spec off --draft-tokens 0 (MTP verifies more
# columns per round there and serves less).
# RAM: the experts take 46 GiB of it, and the launcher fits them to the RAM that is free when it starts, less the 4 GiB
# (5 % of a machine above 80 GB) that the server leaves free. It keeps up to 4 GiB of idle conversations there where they
# fit (two GPUs), else 1 GiB; what is still missing it takes from the experts, 1.6 GiB a layer: those of the first
# layers live in VRAM alone (--expert-exclusive-layers), at most 11 layers on two GPUs and 2 on one, which leaves fewer VRAM
# slots for the others. It says what it chose, and --host-kv-mib and --expert-exclusive-layers after the artifact win.
# The expert CPU threads follow the machine (logged at startup); --expert-cpu-threads N sets them (the app's tuning).
# One GPU (one id in NINFER_DEVICES): --tp 1, for 64 GB of RAM. The 8 host states (27 MiB each) hold the turn checkpoints
# of the retained conversations: with fewer, a new conversation finds them all taken and its next turn reads its whole
# prompt again.
# Environment overrides:
#   NINFER_HOST (127.0.0.1)  NINFER_PORT (8080)  NINFER_DEVICES (0,1; one id = one GPU)  NINFER_MAX_CONTEXT (131072)
#   NINFER_MAX_CONCURRENCY (1)  NINFER_MODEL_ID (nemochonk-nano: the `model` name requests must use)
# Extra flags are appended and win over these (--spec or --draft-tokens also drop --adaptive-draft). Run it under a supervisor that restarts on a
# non-zero exit: ninfer-serve exits with status 2 once the Engine fails (docs/serving/endpoints.md).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 1 ] || { echo "usage: $0 <artifact.ninfer> [ninfer-serve flags...]" >&2; exit 2; }
artifact=$1; shift
export LD_LIBRARY_PATH="$here/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
devices=${NINFER_DEVICES:-0,1}
# need: MiB of RAM the server has taken, with every expert there, when it pins its caches; images: what the images' tower
# adds; kv: the most MiB of idle conversations; most: the most layers in VRAM alone.
if [ "${devices#*,}" = "$devices" ]; then
  placement=(--tp 1 --devices "$devices")
  need=50700 images=3456 kv=1024 most=2
else
  placement=(--tp 2 --devices "$devices")
  need=51350 images=3072 kv=4096 most=11
fi
drafts=(--adaptive-draft 3) tower=0
for flag in "$@"; do
  case $flag in
    --spec | --draft-tokens) drafts=() ;;
    --vision) tower=$images ;;
    --no-vision) tower=0 ;;
  esac
done
# MiB left for the idle conversations; free CMA memory cannot be page-locked.
read -r free room < <(awk -v need=$((need + tower)) '
  /^MemTotal:/ { total = $2 } /^MemAvailable:/ { free = $2 } /^CmaFree:/ { cma = $2 }
  END { keep = total / 20 > 4194304 ? total / 20 : 4194304; free -= cma; printf "%d %d\n", free / 1024, (free - keep) / 1024 - need }
' /proc/meminfo)
[ "$room" -ge "$kv" ] || kv=1024
layers=$((room >= kv ? 0 : (kv - room + 1631) / 1632))
[ "$layers" -le "$most" ] || layers=$most
echo "$0: $(((free + 512) / 1024)) GiB of RAM free: the experts of $layers layers in VRAM alone, $((kv / 1024)) GiB of idle conversations" >&2
exec "$here/bin/ninfer-serve" "$artifact" "${placement[@]}" \
  --host-kv-mib "$kv" --host-state-slots 8 --expert-exclusive-layers "$layers" \
  --host "${NINFER_HOST:-127.0.0.1}" --port "${NINFER_PORT:-8080}" \
  --max-context "${NINFER_MAX_CONTEXT:-131072}" --max-concurrency "${NINFER_MAX_CONCURRENCY:-1}" \
  --spec mtp --draft-tokens 1 "${drafts[@]}" --embedding-host \
  --model-id "${NINFER_MODEL_ID:-nemochonk-nano}" "$@"
